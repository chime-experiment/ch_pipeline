"""Tasks for transforming HFB data.

This covers combining the frequency axes, flattening the sub-frequency band
shape, removing systematics, and shifting data in RA or frequency.

Tasks
=====
- :py:class:`Average`
- :py:class:`StackDays`
- :py:class:`MakeHighFreqRes`
- :py:class:`MakeHighFreqResRingMap`
- :py:class:`FlattenPFB`
- :py:class:`FlattenRingMapPFB`
- :py:class:`DividePFB`
- :py:class:`DivideByTemplate`
- :py:class:`Difference`
- :py:class:`OnOffDifference`
- :py:class:`MedianSubtraction`
- :py:class:`AlignEWBeams`
- :py:class:`DopplerShift`
"""

import numpy as np
from caput import config, mpiarray
from caput.algorithms import median
from caput.containers import empty_like
from caput.pipeline import tasklib
from caput.util import mpitools
from caput.util.pfb import DeconvolvePFB
from ch_ephem.coord import bmxy_to_hadec, hadec_to_bmxy
from ch_util.hfbcat import HFBCatalog, get_doppler_shifted_freq
from draco.util import tools
from scipy.ndimage import correlate1d
from skyfield.positionlib import Angle
from skyfield.starlib import Star

from . import containers
from .util import (
    MostAccurateCompositeBeamModel,
    ensure_list,
    interpolation_linear,
    source_beam_offset,
    source_position,
    source_sensitivity,
)


class Average(tasklib.base.ContainerTask):
    """Take average of HFB data over any axis.

    Used for making sub-frequency band shape template and general time averaging,
    and for taking the average of HFB data over beam axis.

    Attributes
    ----------
    axis: str (default: "time")
        Axis over which to take average.
        Options are `freq`, `subfreq`, `beam`, and `time`.
    weighting: str (default: "inverse_variance")
        The weighting to use in the stack.
        Either `uniform` or `inverse_variance`.
    """

    axis = config.enum(["freq", "subfreq", "beam", "beam_ew", "time"], default="time")
    weighting = config.enum(["uniform", "inverse_variance"], default="inverse_variance")

    def process(self, stream):
        """Take average over time axis.

        Parameters
        ----------
        stream : HFBData, HFBHighResData
            Container with HFB data and weights.

        Returns
        -------
        out : HFBTimeAverage, HFBHighResTimeAverage
            Average of stream over time axis.
        """
        contmap = {
            "freq": {},
            "subfreq": {},
            "beam": {
                containers.HFBHighResTimeAverage: containers.HFBHighResSpectrum,
            },
            "beam_ew": {
                containers.HFBHighResRingMap: containers.HFBHighResBeamAvgRingMap,
            },
            "time": {
                containers.HFBData: containers.HFBTimeAverage,
                containers.HFBHighResData: containers.HFBHighResTimeAverage,
            },
        }

        # Check if necessary output container exists
        if stream.__class__ not in contmap[self.axis]:
            raise NotImplementedError(
                f"Averaging {stream.__class__} over {self.axis} is not implemented."
            )

        # Find index of axis over which to average
        axis_index = stream._dataset_spec["hfb"]["axes"].index(self.axis)

        # Extract hfb and weight datasets from input container
        data = stream.hfb[:]
        weight = stream.weight[:]

        # Average the data and compute the weight of the averaged data
        if self.weighting == "uniform":
            # Binary weights for uniform weighting
            binary_weight = np.zeros(weight.shape)
            binary_weight[weight != 0] = 1

            # Number of samples with non-zero weight in each time bin
            nsamples = np.sum(binary_weight, axis=axis_index)

            # For uniform weighting, the variance of averaged data is
            # sum( variance ) / nsamples**2,
            # and the weight is the inverse of that
            variance = tools.invert_no_zero(weight)
            avg_weight = nsamples**2 * tools.invert_no_zero(
                np.sum(variance, axis=axis_index)
            )

            # For uniform weighting, the averaged data is the average of all
            # non-zero data
            avg_data = np.sum(
                binary_weight * data, axis=axis_index
            ) * tools.invert_no_zero(nsamples)

        else:
            # For inverse-variance weighting, the averaged weight turns out to
            # be equal to the sum of the weights
            avg_weight = np.sum(weight, axis=axis_index)

            # For inverse-variance weighting, the averaged data is the weighted
            # sum of the data, normalized by the sum of the weights
            avg_data = np.sum(weight * data, axis=axis_index) * tools.invert_no_zero(
                avg_weight
            )

        # Get the output container
        out_cont_type = contmap[self.axis][stream.__class__]

        # Create container to hold output
        out = out_cont_type(axes_from=stream, attrs_from=stream)

        # Save data and weights to output container
        out.hfb[:] = avg_data
        out.weight[:] = avg_weight

        # Add index map of axis that was averaged over to attributes
        out.attrs[self.axis] = stream._data["index_map"][self.axis][:]

        return out


class StackDays(tasklib.base.ContainerTask):
    """Combine HFB data of multiple days.

    Attributes
    ----------
    tag : str (default: "stack")
        The tag to give the stack.
    weighting: str (default: "inverse_variance")
        The weighting to use in the stack.
        Either `uniform` or `inverse_variance`.
    """

    stack = None

    weighting = config.enum(["uniform", "inverse_variance"], default="inverse_variance")

    def process(self, sdata):
        """Add weights and data of one day to stack.

        Parameters
        ----------
        sdata : any HFB data container
            Individual (time-averaged) day to add to stack.
        """
        sdata.redistribute("freq")

        # Get the LSD (or CSD) label out of the input's attributes.
        # If there is no label, use a placeholder.
        if "lsd" in sdata.attrs:
            input_lsd = sdata.attrs["lsd"]
        elif "csd" in sdata.attrs:
            input_lsd = sdata.attrs["csd"]
        else:
            input_lsd = -1

        input_lsd = ensure_list(input_lsd)

        # If this is our first sidereal day, then initialize the
        # container that will hold the stack.
        if self.stack is None:
            self.stack = empty_like(sdata)
            self.stack.hfb[:] = 0.0
            self.stack.weight[:] = 0.0

            # Add stack-specific dataset: count of samples, to be used as weight
            # for the uniform weighting case. Initialize this dataset to zero.
            if "nsample" not in self.stack.datasets:
                self.stack.add_dataset("nsample")
                self.stack.nsample[:] = 0

            self.stack.redistribute("freq")

            self.lsd_list = []

        # Accumulate
        self.log.info(f"Adding to stack LSD(s): {input_lsd}")

        self.lsd_list += input_lsd

        if "nsample" in sdata.datasets:
            # The input sidereal stream is already a stack
            # over multiple sidereal days. Use the nsample
            # dataset as the weight for the uniform case.
            count = sdata.nsample[:]
        else:
            # The input sidereal stream contains a single
            # sidereal day.  Use a boolean array that
            # indicates a non-zero weight dataset as
            # the weight for the uniform case.
            dtype = self.stack.nsample.dtype
            count = (sdata.weight[:] > 0.0).astype(dtype)

        # Accumulate the total number of samples.
        self.stack.nsample[:] += count

        # Accumulate variances or inverse variances
        if self.weighting == "uniform":
            # Accumulate the variances in the stack.weight dataset.
            self.stack.weight[:] += tools.invert_no_zero(sdata.weight[:])
        else:
            # We are using inverse variance weights.  In this case,
            # we accumulate the inverse variances in the stack.weight
            # dataset.
            self.stack.weight[:] += sdata.weight[:]

        # Accumulate data
        if self.weighting == "uniform":
            self.stack.hfb[:] += sdata.hfb[:]
        else:
            self.stack.hfb[:] += sdata.weight[:] * sdata.hfb[:]

    def process_finish(self):
        """Normalize and return stacked weights and data.

        Returns
        -------
        stack : same as sdata
            Stack of sidereal days.
        """
        self.stack.attrs["tag"] = self.tag
        self.stack.attrs["lsd"] = np.array(self.lsd_list)

        # Compute weights and data
        if self.weighting == "uniform":
            # Number of days with non-zero weight
            norm = self.stack.nsample[:].astype(np.float32)

            # For uniform weighting, invert the accumulated variances and
            # multiply by number of days squared to finalize stack.weight.
            self.stack.weight[:] = norm**2 * tools.invert_no_zero(self.stack.weight[:])

            # For uniform weighting, simply normalize accumulated data by number
            # of days to finalize stack.hfb.
            self.stack.hfb[:] *= tools.invert_no_zero(norm)

        else:
            # For inverse variance weighting, the weight dataset doesn't have to
            # be normalized (it is simply the sum of the weights). The accumulated
            # data have to be normalized by the sum of the weights.
            self.stack.hfb[:] *= tools.invert_no_zero(self.stack.weight[:])

        return self.stack


class MakeHighFreqRes(tasklib.base.ContainerTask):
    """Combine frequency and sub-frequency axes."""

    def process(self, stream):
        """Convert HFBData to HFBHighResData container.

        Parameters
        ----------
        stream : HFBData, HFBTimeAverage
            Data with frequency and subfrequency axis

        Returns
        -------
        out : HFBHighResData, HFBHighResTimeAverage
            Data with single high-resolution frequency axis
        """
        contmap = {
            containers.HFBData: containers.HFBHighResData,
            containers.HFBTimeAverage: containers.HFBHighResTimeAverage,
        }

        # Retrieve data and weights
        data = stream.hfb[:]
        weight = stream.weight[:]

        # Change data and weights to numpy array, so that it can be reshaped
        if isinstance(data, mpiarray.MPIArray):
            data = data.local_array
            weight = weight.local_array

        # Make combined frequency axis
        cfreq = stream._data["index_map"]["freq"]["centre"]
        subfreq = stream._data["index_map"]["subfreq"][:]
        freq = (cfreq[:, np.newaxis] + subfreq).flatten()

        # Retrieve beam and time axes, if available
        beam = stream._data["index_map"]["beam"][:]
        time = stream.time if hasattr(stream, "time") else None

        # Determine new shape of data with combined frequency axis
        nfreq = len(cfreq)
        nsubfreq = len(subfreq)
        old_shape = data.shape
        new_shape = (nfreq * nsubfreq, *old_shape[2:])

        # Combine frequency and sub-frequency axes
        data = data.reshape(new_shape)
        weight = weight.reshape(new_shape)

        # Get the output container
        out_cont_type = contmap[stream.__class__]

        # Create container to hold output
        out = out_cont_type(freq=freq, beam=beam, time=time, attrs_from=stream)

        # Record sub-frequencies per coarse channel so downstream tasks can
        # recover the coarse-channel structure of the combined freq axis.
        out.attrs["nsubfreq"] = nsubfreq

        # Save data to output container
        out.hfb[:] = data
        out.weight[:] = weight

        # Return output container
        return out


class MakeHighFreqResRingMap(tasklib.base.ContainerTask):
    """Combine frequency and sub-frequency axes and reorder axes for HFB ringmaps."""

    def process(self, stream):
        """Convert HFBRingMap to HFBHighResRingMap container.

        Parameters
        ----------
        stream : HFBRingMap
            Ringmap with frequency and subfrequency axis

        Returns
        -------
        out : HFBHighResRingMap
            Ringmap with single high-resolution frequency axis
        """
        # Change distributed axis from freq to el
        stream.redistribute("el")

        # Retrieve data and weights
        data = stream.hfb[:]
        weight = stream.weight[:]

        # Make combined frequency axis
        cfreq = stream.index_map["freq"]["centre"]
        subfreq = stream.index_map["subfreq"]
        freq = (cfreq[:, np.newaxis] + subfreq).flatten()

        # Retrieve beam and RA axes
        beam = stream.beam_ew
        ra = stream.ra

        # Move frequency and subfrequency axes to the back
        axes = (2, 3, 4, 0, 1)
        data = data.transpose(axes)
        weight = weight.transpose(axes)

        # Determine new shape of data with combined frequency axis,
        # giving a length of None to the (distributed) el axis
        nbeam = len(beam)
        nra = len(ra)
        nfreq = len(cfreq)
        nsubfreq = len(subfreq)
        new_shape = (nbeam, None, nra, nfreq * nsubfreq)

        # Combine frequency and sub-frequency axes
        data = data.reshape(new_shape)
        weight = weight.reshape(new_shape)

        # Create container to hold output
        out = containers.HFBHighResRingMap(
            axes_from=stream, attrs_from=stream, freq=freq
        )

        # Record sub-frequencies per coarse channel so downstream tasks can
        # recover the coarse-channel structure of the combined freq axis.
        out.attrs["nsubfreq"] = nsubfreq

        # Save data to output container
        out.hfb[:] = data
        out.weight[:] = weight

        # HACK: If the `el` axis is contains fewer elements than there are MPI processes,
        # redistribute along new (longer) `freq` axis to avoid write-out bug
        if len(out.el) < mpitools.size:
            out.redistribute("freq")

        # Return output container
        return out


class FlattenPFB(tasklib.base.ContainerTask):
    """Flatten HFB data using PFB deconvolution."""

    def process(self, stream):
        """Flatten HFB data.

        Parameters
        ----------
        stream : containers.HFBData
            Container with HFB data.

        Returns
        -------
        out : containers.HFBData
            Container with flattened HFB data.
        """
        # Extract data and weight from container
        data = stream.hfb
        weight = stream.weight

        # Mask out DC bin (subfrequency bin 64) by setting weight to zero
        weight[:, 64, :, :] = 0

        # Instantiate PFB-deconvolution class with default parameters
        pfb_deconvolve = DeconvolvePFB()

        # Create output container
        out = containers.HFBData(axes_from=stream, attrs_from=stream)

        # Flatten one beam at a time
        for ibeam, _ in enumerate(stream._data["index_map"]["beam"][:]):
            # Select data and weights for beam
            data_beam = data[:, :, ibeam, :]
            weight_beam = weight[:, :, ibeam, :]

            # Apply PFB deconvolution
            flat_data, flat_weight = pfb_deconvolve.flatten(
                data_beam, weight_beam, centered=True
            )

            # Add flattened data and weights to output container
            out.hfb[:, :, ibeam, :] = flat_data
            out.weight[:, :, ibeam, :] = flat_weight

        return out


class FlattenRingMapPFB(tasklib.base.ContainerTask):
    """Flatten HFB ringmap using PFB deconvolution."""

    def process(self, stream):
        """Flatten HFB ringmap.

        Parameters
        ----------
        stream : containers.HFBRingMap
            Container with HFB ringmap.

        Returns
        -------
        out : containers.HFBRingMap
            Container with flattened HFB ringmap.
        """
        # Extract data and weight from container
        data = stream.hfb[:].local_array
        weight = stream.weight[:].local_array

        # Mask out DC bin (subfrequency bin 64) by setting weight to zero
        weight[:, 64, :, :] = 0

        # Instantiate PFB-deconvolution class with default parameters
        pfb_deconvolve = DeconvolvePFB()

        # Create output container
        out = containers.HFBRingMap(axes_from=stream, attrs_from=stream)

        # Flatten one EW beam and one elevation at a time
        for ibeam, _ in enumerate(stream.beam_ew):
            for iel, _ in enumerate(stream.el):
                # Select data and weights for beam
                data_beam = data[:, :, ibeam, iel, :]
                weight_beam = weight[:, :, ibeam, iel, :]

                # Apply PFB deconvolution
                flat_data, flat_weight = pfb_deconvolve.flatten(
                    data_beam, weight_beam, centered=True
                )

                # Add flattened data and weights to output container
                out.hfb[:, :, ibeam, iel, :] = flat_data
                out.weight[:, :, ibeam, iel, :] = flat_weight

        return out


class DividePFB(tasklib.base.ContainerTask):
    """Flatten HFB data by dividing out the PFB shape."""

    def process(self, stream):
        """Flatten HFB data.

        Parameters
        ----------
        stream : containers.HFBTimeAverage or containers.HFBRingMap
            Container with time-averaged HFB data.

        Returns
        -------
        out : same as stream
            Container with flattened time-averaged HFB data.
        """
        # Extract data and weight from container
        data = stream.hfb[:].local_array
        weight = stream.weight[:].local_array

        # Mask out DC bin (subfrequency bin 64) by setting weight to zero
        weight[:, 64, ...] = 0

        # Get PFB shape, instantiating PFB-deconvolution class with default parameters
        pfb_shape = DeconvolvePFB().Wt2.sum(axis=1)
        pfb_shape = np.roll(pfb_shape, 64)

        # Prepare pfb_shape for broadcasting
        if isinstance(stream, containers.HFBTimeAverage):
            pfb_shape = pfb_shape[:, np.newaxis]
        elif isinstance(stream, containers.HFBRingMap):
            pfb_shape = pfb_shape[:, np.newaxis, np.newaxis, np.newaxis]
        else:
            raise TypeError(
                "Task DividePFB expects HFBTimeAverage or HFBRingMap. "
                f"Got container of type {type(stream)}"
            )

        # Create container to hold output
        out = empty_like(stream)

        # Divide data by PFB shape and place in output container
        out.hfb[:] = data / pfb_shape

        # Divide uncertainties by PFB shape, hence multiply weights by square
        # of PFB shape, and place in output container.
        out.weight[:] = weight * pfb_shape**2

        return out


class DivideByTemplate(tasklib.base.ContainerTask):
    """Divide HFB data by template of time-averaged HFB data.

    Used for flattening sub-frequency band shape by dividing on-source data by a
    template.
    """

    def process(self, stream, template):
        """Divide data by template and place in HFBData container.

        Parameters
        ----------
        stream : containers.HFBData
            Container with HFB data and weights; the numerator in the division.

        template : containers.HFBTimeAverage
            Container with time-averaged HFB data and weights; the denominator in the
            division.

        Returns
        -------
        out : containers.HFBData
            Container with HFB data and weights; the result of the division.
        """
        template_array = template.hfb[:]

        # Divide data by template
        data = stream.hfb[:] * tools.invert_no_zero(template_array[:, :, :, np.newaxis])

        # Divide variance by square of template, which means to
        # multiply weight by square of template
        weight = stream.weight[:] * template_array[:, :, :, np.newaxis] ** 2

        # Create container to hold output
        out = containers.HFBData(axes_from=stream, attrs_from=stream)

        # Save data and weights to output container
        out.hfb[:] = data
        out.weight[:] = weight

        return out


class Difference(tasklib.base.ContainerTask):
    """Take the difference of two sets of HFB data.

    Used for flattening sub-frequency band shape by differencing on-source and
    off-source data.
    """

    def process(self, minuend, subtrahend):
        """Take difference and place in container.

        Parameters
        ----------
        minuend : HFBData or HFBTimeAverage
            Container with HFB data and weights; the data being subtracted from.

        subtrahend : HFBData or HFBTimeAverage
            Container with HFB data and weights; the data being subtracted.

        Returns
        -------
        out : HFBData or HFBTimeAverage
            Container with HFB data and weights; the result of the subtraction.
        """
        # Difference data
        data = minuend.hfb[:] - subtrahend.hfb[:]

        # Add standard deviations in quadrature, hence add variances, hence
        # take inverse of sum of reciprocals of weights
        weight = tools.invert_no_zero(
            tools.invert_no_zero(minuend.weight[:])
            + tools.invert_no_zero(subtrahend.weight[:])
        )

        # Create container to hold output
        out = empty_like(minuend)

        # Save data and weights to output container
        out.hfb[:] = data
        out.weight[:] = weight

        return out


class OnOffDifference(tasklib.base.ContainerTask):
    """Computes on-off differencing.

    Used for flattening sub-frequency band shape by differencing on-source and
    off-source data. The weighted mean of the off-source samples is subtracted.
    How they are chosen is set by `mode`:

    - 'pixel': for each RA sample, the samples at the distances (in RA samples)
      in `off_pixels` on either side of it, or, if `off_pixels` is not given,
      the `nsamples` samples on either side after skipping `offset` samples.
    - 'degree': for each RA sample, the samples on either side whose angular
      distance from it on the sky, at the Dec of the source, is between the two
      values of `off_window_deg`. The width of the beams in RA grows as
      1 / cos(Dec), so this keeps the same distance on the sky at any Dec.
    - 'sens': the samples where the beam sensitivity toward the source is
      below `off_source_sens_ceiling` times its peak in the main lobe (within
      one EW half-width of the beam centre), the `nsamples` nearest to the beam
      centre on either side.

    Attributes
    ----------
    mode : str
        How the off-source samples are chosen: 'pixel', 'degree' or 'sens'.
        Default is 'pixel'.
    offset : int
        Number of samples on either side of the on-source sample to be ignored.
        Used in the 'pixel' mode without `off_pixels`. Default is 5.
    nsamples : int
        Number of off-source samples on either side of the on-source sample to
        be averaged. Used in the 'pixel' mode without `off_pixels` and in the
        'sens' mode. Default is 5.
    off_pixels : list of int, optional
        Distances (in RA samples) of the off-source samples from each RA sample,
        used on both sides, e.g. [6, 7, 8] for r +- 6, 7 and 8. Used in the
        'pixel' mode instead of `offset` and `nsamples`.
    off_window_deg : list of float
        [inner, outer] angular distance on the sky (deg) of the off-source
        samples from each RA sample, inner < distance <= outer, on both sides.
        Required in the 'degree' mode.
    wrap : bool
        Whether off-source samples can come from across 0/360. Default is
        False.
    off_source_sens_ceiling : float
        Fraction of the main-lobe peak sensitivity below which samples are
        off-source. Used in the 'sens' mode. Default is 0.01.
    source_name : str, optional
        Name of the source. If not given, the 'object_id' or 'source_name'
        attribute of the stream is used.
    source_ra, source_dec : float, optional
        Position of the source in degrees, used if no catalog is given.
    """

    mode = config.enum(["pixel", "degree", "sens"], default="pixel")
    offset = config.Property(proptype=int, default=5)
    nsamples = config.Property(proptype=int, default=5)
    off_pixels = config.Property(proptype=list, default=None)
    off_window_deg = config.Property(proptype=list, default=None)
    wrap = config.Property(proptype=bool, default=False)
    off_source_sens_ceiling = config.Property(proptype=float, default=0.01)
    source_name = config.Property(proptype=str, default=None)
    source_ra = config.Property(proptype=float, default=None)
    source_dec = config.Property(proptype=float, default=None)

    _catalog = None
    _beam_mdl = None

    def setup(self, catalog=None):
        """Take the catalog of sources, if given.

        Parameters
        ----------
        catalog : containers.HFBAbsorberCatalog, optional
            Catalog with the source positions. Used in the 'degree' and 'sens'
            modes.
        """
        if self.mode == "degree" and (
            self.off_window_deg is None or len(self.off_window_deg) != 2
        ):
            raise config.CaputConfigError(
                "The 'degree' mode needs off_window_deg = [inner, outer] (deg)."
            )
        if catalog is not None:
            catalog.validate()
        self._catalog = catalog

        self._beam_mdl = MostAccurateCompositeBeamModel(interpolate_bad_freq=True)

    def process(self, stream):
        """Subtract the mean of the off-source data from the on-source data.

        Parameters
        ----------
        stream : HFBHighResRingMap
            Container for HFB data and weights with a single high-resolution frequency
            axis.

        Returns
        -------
        out : HFBHighResRingMap
            Container with HFB data and weights; the result of the on-off differencing.
        """
        # The off-source samples are along ra, so every rank needs the whole ra
        # axis. Distribute over el instead.
        stream.redistribute("el")

        # Load data and weights
        data = stream.hfb[:]
        weight = stream.weight[:]

        # Change data and weights to numpy array, so that it can be reshaped
        el0 = 0
        if isinstance(data, mpiarray.MPIArray):
            el0 = data.local_offset[1]
            data = data.local_array
            weight = weight.local_array

        ra = stream.ra[:]
        nra = len(ra)

        # RA step (deg), and whether the RA axis covers the whole circle (a
        # full-day ring map) rather than a cutout
        dra = np.median(np.abs(np.diff(np.unwrap(ra, period=360.0))))
        full_circle = np.isclose(nra * dra, 360.0, rtol=1e-3)

        if self.mode in ("pixel", "degree"):
            # Distances k (in RA samples) of the off-source samples from each RA
            # sample r, used on both sides: s = r - k and s = r + k
            if self.mode == "degree":
                # Angular distance on the sky between two RA samples k apart, at
                # the Dec of the source: theta = 2 arcsin(cos(Dec) sin(k dra / 2)),
                # with dra the RA step. Keep the k with inner < theta <= outer.
                _, src_dec = source_position(
                    stream,
                    self._catalog,
                    self.source_name,
                    self.source_ra,
                    self.source_dec,
                )
                k = np.arange(1, nra)
                theta = np.degrees(
                    2
                    * np.arcsin(
                        np.cos(np.radians(src_dec)) * np.sin(np.radians(k * dra / 2))
                    )
                )
                inner, outer = self.off_window_deg
                dist = k[(theta > inner) & (theta <= outer)]
            elif self.off_pixels is not None:
                dist = np.asarray(self.off_pixels, dtype=int)
            else:
                dist = np.arange(self.offset + 1, self.offset + self.nsamples + 1)

            dist = np.unique(np.abs(dist[dist != 0]))
            if dist.size == 0:
                raise ValueError("No off-source samples: the window is empty.")

            if self.wrap and full_circle:
                # On a full ring, k and nra - k are the same samples: reduce the
                # distances modulo the ring
                dist = dist % nra
                dist = np.unique(np.minimum(dist, nra - dist))
                dist = dist[dist != 0]
                if dist.size == 0:
                    raise ValueError("No off-source samples: the window is empty.")

            # Kernel over the distances -K ... K: 1 at -k and +k for every k
            kmax = dist.max()
            kernel = np.zeros(2 * kmax + 1)
            kernel[kmax + dist] = 1.0
            kernel[kmax - dist] = 1.0
            if self.wrap and full_circle and nra % 2 == 0 and kmax == nra // 2:
                # Half a ring away, r + k and r - k are the same sample: count it once
                kernel[kmax - dist.max()] = 0.0

            # Weighted mean of the off-source samples of every RA sample r,
            #   off[r] = sum_k kernel[k] w[r + k] d[r + k] / sum_k kernel[k] w[r + k]
            if self.wrap:
                parts = [np.arange(nra)]
            else:
                parts = np.split(np.arange(nra), np.flatnonzero(np.diff(ra) < 0) + 1)

            sum_data = np.zeros(data.shape)
            sum_weight = np.zeros(data.shape)
            for p in parts:
                for out_sum, x in ((sum_data, data * weight), (sum_weight, weight)):
                    out_sum[:, :, p] = correlate1d(
                        x[:, :, p].astype(np.float64),
                        kernel,
                        axis=2,
                        mode="wrap" if self.wrap and full_circle else "constant",
                    )

        else:
            # Position of the source (catalog first, see `util.source_position`),
            # and its track in beam-model xy coordinates (deg) at every RA sample:
            # hour angle ha = ra - ra_source (wrapped to -180 ... 180), at the
            # source's Dec. Shape (ra, 2).
            src_ra, src_dec = source_position(
                stream, self._catalog, self.source_name, self.source_ra, self.source_dec
            )
            ha = (ra - src_ra + 180.0) % 360.0 - 180.0
            posxy = np.stack(hadec_to_bmxy(ha, np.full_like(ha, src_dec)), axis=-1)

            # Beams held by this rank in the beam-model format, EW * 1000 + NS,
            # for every (beam_ew, el) pair, flattened to one axis of beams
            beam_number = (
                1000 * stream.beam_ew[:, np.newaxis]
                + stream.beam_ns[np.newaxis, el0 : el0 + data.shape[1]]
            ).ravel()

            # For every (ra, beam, freq):
            #   offset = (x_source - x_beam centre) / (EW FWHM / 2), signed, so
            #            negative on one side of the beam centre, positive on the
            #            other
            #   sens   = beam sensitivity toward the source, and peak = its
            #            largest value in the main lobe (|offset| < 1)
            #   cand   = off-source candidates, sens < off_source_sens_ceiling * peak
            offset = source_beam_offset(self._beam_mdl, beam_number, posxy, stream.freq)
            sens, peak = source_sensitivity(
                self._beam_mdl, beam_number, posxy, stream.freq, np.abs(offset) < 1
            )
            cand = sens < self.off_source_sens_ceiling * peak

            shape = (nra, data.shape[0], data.shape[1], data.shape[3])
            offset = offset.reshape(shape).transpose(1, 2, 0, 3)
            cand = cand.reshape(shape).transpose(1, 2, 0, 3) & (weight > 0)

            # Without wrap, drop the candidates on the other side of 0/360
            if not self.wrap:
                same_side = (ra - src_ra >= -180.0) & (ra - src_ra < 180.0)
                cand &= same_side[np.newaxis, np.newaxis, :, np.newaxis]

            # On each side of the beam centre (offset < 0 and offset > 0), keep
            # the nsamples candidates nearest to it.
            off_mask = np.zeros_like(cand)
            for side in (offset < 0, offset > 0):
                dist = np.where(cand & side, np.abs(offset), np.inf)
                rank = np.argsort(np.argsort(dist, axis=2), axis=2)
                off_mask |= (rank < self.nsamples) & np.isfinite(dist)

            # Weighted sums of the off-source data and weights over ra,
            #   sum_data = sum_s w[s] d[s],  sum_weight = sum_s w[s]  (s off-source)
            # The off-source samples depend on the beam and freq but not on the
            # RA sample, so the sums are the same for every RA sample.
            sum_data = np.broadcast_to(
                np.sum(data * weight * off_mask, axis=2, keepdims=True), data.shape
            ).copy()
            sum_weight = np.broadcast_to(
                np.sum(weight * off_mask, axis=2, keepdims=True), data.shape
            ).copy()

            self.log.info(
                f"{100 * np.mean(sum_weight[:, :, 0] == 0):.1f}% of (beam, el, freq) "
                "have no off-source samples; their weights are set to zero."
            )

        # No on-off estimate where there is no on-source data
        sum_weight[weight == 0] = 0

        # Weighted average of off-source data
        off = sum_data * tools.invert_no_zero(sum_weight)

        # Weighted average of on-source data
        on = data * weight * tools.invert_no_zero(weight)

        # And on-off difference is:
        on_off = on - off

        # Now, evaluate the weight of on-off differenced data

        # Note that this only returns the weights corresponding to
        # inverse variance weighted data
        # TODO: Compute the weights corresponding to uniform average of data
        # On-source variance
        var = tools.invert_no_zero(weight)

        # The weight of the mean of the off-source data is the sum of their
        # weights, so its variance is 1 / sum_weight
        var_off = tools.invert_no_zero(sum_weight)

        # variance of on-off data
        var_diff = var + var_off
        var_diff[var == 0] = 0

        # Weight of on-off data.
        weight_diff = tools.invert_no_zero(var_diff)

        # Without off-source samples there is no on-off estimate
        weight_diff[sum_weight == 0] = 0

        # Create container to hold output
        out = containers.HFBHighResRingMap(axes_from=stream, attrs_from=stream)

        # Save data and weights to output container
        out.hfb[:] = on_off
        out.weight[:] = weight_diff

        return out


class MedianSubtraction(tasklib.base.ContainerTask):
    """Subtract weighted median along beam axis.

    This is to remove fluctuations in the data induced by temperature
    fluctuations in East and West receiver huts.
    """

    def process(self, stream):
        """Subtract weighted median of the data along beam axis from the data.

        A binary mask (0 when the weight is zero, and 1 for non-zero weights)
        is used in weighted median.

        Parameters
        ----------
        stream : containers.HFBData
            Container with HFB data and weights.

        Returns
        -------
        out : containers.HFBData
            Container with HFB data and weights.
        """
        # Extract data from container
        data = stream.hfb[:]
        weight = stream.weight[:]

        # Change data to numpy array, so that it can be reshaped
        if isinstance(data, mpiarray.MPIArray):
            data = data.local_array
            weight = weight.local_array

        # make a mask of non-zero weights
        mask = weight != 0

        # Generate binary weight
        binary_weight = mask.astype(np.float32)

        # Change the order of axes in data and mask arrays, as weighted median
        # is calculated along the last axis
        data_s = np.swapaxes(data, 2, 3)
        binary_weight = np.swapaxes(binary_weight, 2, 3)

        # Calculate weighted median (to exclude flagged data) along beam axis:
        med = median.weighted_median(data_s, binary_weight)

        # Sjubtract weighted median along all beams from the data
        diff = data - med[:, :, np.newaxis, :]

        # Create container to hold output
        out = containers.HFBData(stream)

        # Place diff in output container
        out.hfb[:] = diff
        out.weight[:] = weight

        return out


class AlignEWBeams(tasklib.base.ContainerTask):
    """Shift HFB ringmap data to true RA values in order to align EW beams."""

    def setup(self):
        """Load offsets and reference angles from CHIME/FRB beam model."""
        from beam_model.formed import FFTFormedActualBeamModel

        # Get the offsets in CHIME/FRB x coord (in deg) of the EW beams and the
        # reference zenith angles (CHIME/FRB y coord; in deg) of the NS beams
        # from the CHIME/FRB beam model
        beam_mdl = FFTFormedActualBeamModel()
        self.ew_beam_offset_deg = beam_mdl.config["ew_spacing"]
        self.ns_reference_angles_deg = beam_mdl.reference_angles

    def process(self, stream):
        """Align EW beams.

        Parameters
        ----------
        stream : containers.HFBHighResRingMap
            HFB ringmap container to align.

        Returns
        -------
        out : containers.HFBHighResRingMap
            HFB ringmap container with EW beams aligned in RA.
        """
        data = stream.hfb[:]
        weight = stream.weight[:]

        # Find CHIME/FRB XY coordinates of beams
        x_beam_list = self.ew_beam_offset_deg[stream.beam_ew]
        y_beam_list = self.ns_reference_angles_deg[stream.beam_ns]

        # Compute hour angles of beams
        x_beam_grid, y_beam_grid = np.meshgrid(x_beam_list, y_beam_list)
        ha_beam, _ = bmxy_to_hadec(x_beam_grid, y_beam_grid)

        # Initialize arrays to hold data and weights
        data_aligned = np.zeros_like(data)
        weight_aligned = np.zeros_like(weight)

        for insb, nsb in enumerate(stream.beam_ns):
            for iewb, ewb in enumerate(stream.beam_ew):
                # Compute actual RA of samples per beam
                ra_true = stream.ra - ha_beam[insb, ewb]

                # Do alignment by evaluating the data and weight at the RAs
                # given by the `ra` axis of the container. Do this using linear
                # interpolation with cyclic wrapping in RA, taking into account
                # uncertainties and flagged data.
                (
                    data_aligned[iewb, insb, :, :],
                    weight_aligned[iewb, insb, :, :],
                ) = interpolation_linear(
                    x=ra_true,
                    y=data[iewb, insb, :, :],
                    w=weight[iewb, insb, :, :],
                    xeval=stream.ra,
                    mode="wrap",
                    xperiod=360.0,
                )

        # Create output container; add data and weights
        out = containers.HFBHighResRingMap(copy_from=stream)
        out.data[:] = data_aligned
        out.weight[:] = weight_aligned

        return out


class DopplerShift(tasklib.base.ContainerTask):
    """Correct HFB data for Doppler shifts due to Earth's motion and rotation.

    Attributes
    ----------
    source_name : str
        Name of source, which should be in `ch_util.hfbcat.HFBCatalog`. If this is
        not provided, the task will look for it in the input container attributes.
    source_ra : float
        Right ascension of the source in degrees, in case the source is not in
        `ch_util.hfbcat.HFBCatalog`.
    source_dec : float
        Declination of the source in degrees, in case the source is not in
        `ch_util.hfbcat.HFBCatalog`.
    time_override : float
        Unix time used to calculate Doppler shift, to override the time calculated
    from the LSD and the RA of the source found in the container attributes.
    """

    source_name = config.Property(proptype=str, default=None)
    source_ra = config.Property(proptype=float, default=None)
    source_dec = config.Property(proptype=float, default=None)
    time_override = config.Property(proptype=float, default=None)

    source = None

    def setup(self, observer=None):
        """Setup the DopplerShift task.

        Parameters
        ----------
        observer : caput.time.Observer, optional
            Details of the observer, if not set default to CHIME.
        """
        # Set up the default Observer
        if observer is None:
            from ch_ephem.observers import chime as observer

        self.observer = observer

    def process(self, stream):
        """Doppler shift a container with high-resolution HFB data.

        Parameters
        ----------
        stream : HFBHighResData, HFBHighResTimeAverage, HFBHighResSpectrum
            Data with high-resolution frequency axis.

        Returns
        -------
        out : HFBHighResData, HFBHighResTimeAverage, HFBHighResSpectrum
            Doppler shifted data.
        """
        # On the first pass, obtain a skyfield Star object of the source. This can
        # either be retrieved from the HFB catalog (using the source name from the
        # container attributes, unless manually overridden via the task's source_name
        # attribute) or generated from the task's source_ra / source_dec attributes.
        if not self.source:
            if not self.source_ra and not self.source_dec:
                if not self.source_name:
                    self.source_name = stream.attrs["source_name"]
                self.source = HFBCatalog[self.source_name].skyfield
            elif self.source_ra and self.source_dec:
                self.source = Star(
                    ra=Angle(degrees=self.source_ra), dec=Angle(degrees=self.source_dec)
                )
            else:
                raise RuntimeError(
                    "Requires either a source name or both an RA and a Dec. "
                    f"Got source name {self.source_name}, RA {self.source_ra}, "
                    f"Dec {self.source_dec}"
                )

        # Obtain time used to compute Doppler correction from container LSD and source RA,
        # unless an override is provided.
        if self.time_override is not None:
            time = self.time_override
        else:
            if isinstance(stream.attrs["lsd"], list):
                raise TypeError(
                    f"Container includes multiple LSDs: {stream.attrs['lsd']} "
                    "Use time_override to force Doppler correction."
                )
            lsd_float = stream.attrs["lsd"] + self.source.ra.hours / 24.0
            time = self.observer.lsd_to_unix(lsd_float)

        # Extract frequencies, data, and weights from input container.
        freq_obs = stream.freq
        data_obs = stream.hfb[:]
        weight_obs = stream.weight[:]

        # Obtain Doppler shifted frequencies.
        freq_shifted = get_doppler_shifted_freq(
            source=self.source,
            date=time,
            freq_rest=freq_obs,
            obs=self.observer,
        ).squeeze()

        # Do Doppler shift by evaluating the data at the Doppler shifted frequencies
        # using linear interpolation and moving these to the observed frequencies.
        # Reverse frequency dimension, because the interpolation function requires
        # ascending x arrays. Zero out data points that need to be extrapolated.
        data_shifted, weight_shifted = interpolation_linear(
            x=freq_obs[::-1],
            y=data_obs[::-1, ...],
            w=weight_obs[::-1, ...],
            xeval=freq_shifted[::-1],
            mode="zero",
        )

        # Reverse back frequency dimension.
        data_shifted = data_shifted[::-1, ...]
        weight_shifted = weight_shifted[::-1, ...]

        # Create container to hold output.
        out = empty_like(stream)

        out.hfb[:] = data_shifted
        out.weight[:] = weight_shifted

        return out
