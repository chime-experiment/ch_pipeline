"""Tasks for analysing HFB data.

Tasks that prepare the data (flattening, averaging, stacking, etc.) are in
:py:mod:`ch_pipeline.hfb.process`, and tasks that select subsets of the data
are in :py:mod:`ch_pipeline.hfb.select`.

Tasks
=====
- :py:class:`MatchedFilterSearch`
"""

from itertools import pairwise

import numpy as np
from beam_model.formed import FFTFormedActualBeamModel
from caput import config
from caput.pipeline import tasklib
from draco.util import tools
from scipy.signal import fftconvolve

from . import containers
from .util import clamping_chunks


class MatchedFilterSearch(tasklib.base.ContainerTask):
    """Search spectra for absorption lines with a matched filter.

    The freq axis is split into chunks at the jumps of the NS beam position (see
    :func:`util.clamping_chunks`). In each chunk, every spectrum d is fit by
    weighted least squares with a polynomial background of order `poly_order`,
    with and without a Gaussian template t centred at each frequency x0:

        d(x) = c_0 + c_1 x (+ c_2 x^2) + A t(x - x0)

    The output is the amplitude A and

        ln Lambda = (chi2 without template - chi2 with template) / 2

    for each frequency x0 and template width. ln Lambda is large for absorption
    (A < 0) and emission (A > 0) alike; S/N = sign(A) sqrt(2 ln Lambda).

    Both are zero where less than `min_coverage` of the template (by t^2, within
    the chunk) is on samples with data, e.g. inside a flagged gap, where the fit
    would only be the tail of the template on a few samples at its edge.

    Attributes
    ----------
    width : list of float
        Standard deviations of the Gaussian templates, in freq channels.
    poly_order : int
        Order of the polynomial background, e.g. 1 (linear) or 2 (quadratic).
        Default 1.
    min_coverage : float
        Minimum fraction of the template on samples with data. Default 0.1.
    """

    width = config.Property(proptype=list)
    poly_order = config.Property(proptype=int, default=1)
    min_coverage = config.Property(proptype=float, default=0.1)

    def setup(self):
        """Load the CHIME/FRB beam model, used to find the chunks."""
        self.beam_mdl = FFTFormedActualBeamModel()

    def process(self, stream):
        """Search for absorption lines.

        Parameters
        ----------
        stream : containers.HFBHighResRingMap
            Container with on-off difference data and weights.

        Returns
        -------
        out : containers.HFBSearchResult
            Ln(likelihood ratio) and amplitudes.
        """
        # All frequencies on each rank
        stream.redistribute("el")

        # Create container to hold output
        out = containers.HFBSearchResult(
            axes_from=stream, attrs_from=stream, width=np.asarray(self.width)
        )
        out.redistribute("el")

        # Local data and weight with el first and freq last, and the outputs
        # with width, el and freq first, second and last.
        axes = list(stream.hfb.attrs["axis"])
        iax = [axes.index("el"), axes.index("freq")]
        data, weight = (
            np.moveaxis(x[:].local_array, iax, [0, -1])
            for x in (stream.hfb, stream.weight)
        )
        oaxes = list(out.ln_lambda.attrs["axis"])
        oiax = [oaxes.index(a) for a in ("width", "el", "freq")]
        ln_lambda, amplitude = (
            np.moveaxis(x[:].local_array, oiax, [0, 1, -1])
            for x in (out.ln_lambda, out.amplitude)
        )

        # NS beams on this rank
        el0 = stream.hfb[:].local_offset[iax[0]]
        beam_ns = stream.beam_ns[el0 : el0 + data.shape[0]]

        for iel, bns in enumerate(beam_ns):
            edges = clamping_chunks(
                self.beam_mdl,
                bns,
                stream.freq,
                nsub=int(stream.attrs.get("nsubfreq", 128)),
            )

            for f0, f1 in pairwise(edges):
                # Spectra of this chunk, one per row
                n = f1 - f0
                d = data[iel, ..., f0:f1].reshape(-1, n)
                w = weight[iel, ..., f0:f1].reshape(-1, n)

                # Background fit: x^k for each order k, the normal matrix
                # (row, k, k) and its (pseudo) inverse, and the coefficients
                xk = (np.arange(n) / n) ** np.arange(self.poly_order + 1)[:, None]
                m_inv = np.linalg.pinv(np.einsum("rf,jf,kf->rjk", w, xk, xk))
                coef = np.einsum("rjk,rkf,rf->rj", m_inv, xk[None] * w[:, None], d)

                for iw, std in enumerate(self.width):
                    # Sums of the template centred at every frequency of the
                    # chunk, times w d, w x^k and w (template squared)
                    t = np.exp(-0.5 * (np.arange(-n, n + 1) / std) ** 2)
                    t_d = fftconvolve(w * d, t[None], axes=-1)[:, n:-n]
                    t_x = fftconvolve(w[:, None] * xk, t[None, None], axes=-1)
                    t_x = t_x[..., n:-n]
                    t_t = fftconvolve(w, t[None] ** 2, axes=-1)[:, n:-n]

                    # Fraction of the template (within the chunk) on samples
                    # with data
                    cover = fftconvolve((w > 0).astype(float), t[None] ** 2, axes=-1)
                    cover = cover[:, n:-n] / fftconvolve(np.ones(n), t**2)[n:-n]

                    # Fit of the template after the background is fit out:
                    # ln Lambda = num**2 / den / 2 and A = num / den
                    num = t_d - np.einsum("rkf,rk->rf", t_x, coef)
                    den = t_t - np.einsum("rjf,rjk,rkf->rf", t_x, m_inv, t_x)
                    den[(cover < self.min_coverage) | (den <= 1e-12 * t_t)] = 0.0
                    amp = num * tools.invert_no_zero(den)

                    shape = ln_lambda[iw, iel, ..., f0:f1].shape
                    amplitude[iw, iel, ..., f0:f1] = amp.reshape(shape)
                    ln_lambda[iw, iel, ..., f0:f1] = (0.5 * amp * num).reshape(shape)

        return out
