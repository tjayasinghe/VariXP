"""Functions of wavelength that span everything a set of models can do to a recorded spectrum.

Models change a spectrum in many ways, but the results have much in common. A dozen or two functions
describe them all, and then a transit needs to be compared with those functions only once.
"""

from __future__ import annotations

import numpy as np

from ..core import BANDS, BandSpectrum, SteadySpectrum
from ..dispersion import design_matrix


class Functions:
    """Functions on a grid of ``n`` pseudo-wavelengths in BP, followed by ``n`` in RP.

    The first is one everywhere. The others follow after :meth:`span`. They end where the light
    falls to ``faintest`` times the peak of the photometer, and stay constant beyond.
    """

    def __init__(self, steady: SteadySpectrum, n: int, faintest: float = 0.02):
        self.n, self.edges, self.design = n, {}, []
        for band in BANDS:
            u = np.arange(0, 60.01, 0.25)
            light = design_matrix(band, u) @ steady.coefficients[band]
            dark = np.flatnonzero(light <= faintest * light.max())
            peak = light.argmax()  # beyond the first dark point the light may swing around zero
            first = dark[dark < peak].max(initial=-1) + 1
            last = dark[dark > peak].min(initial=len(u)) - 1
            self.edges[band] = np.linspace(u[first], u[last], n)
            self.design.append(design_matrix(band, self.edges[band]))

    def recorded(self, coefficients: np.ndarray) -> np.ndarray:
        """Spectra as recorded, BP then RP, from coefficients ``(..., 106)``."""
        parts = (coefficients[..., :51], coefficients[..., 51:])
        return np.concatenate([c @ d.T for c, d in zip(parts, self.design, strict=True)], axis=-1)

    def span(self, first: np.ndarray, library: np.ndarray, n_functions: int) -> None:
        """Choose functions that keep the space of ``first`` and describe ``library`` best."""
        q = np.linalg.qr(np.asarray(first).T)[0]
        rest = library - library @ q @ q.T
        more = np.linalg.svd(rest, full_matrices=False)[2][: n_functions - q.shape[1]]
        self.values = np.vstack([q.T * np.sign(q[0])[:, None], more]) * np.sqrt(2 * self.n)
        self.values[0] = 1.0
        self.inverse = np.linalg.pinv(self.values.T)  # onto the functions
        left = library - library @ self.inverse.T @ self.values
        self.error = float(np.abs(left).max())

    def coefficients(self, curves: np.ndarray) -> np.ndarray:
        """The mixture of functions closest to each curve."""
        return curves @ self.inverse.T

    def at(self, s: BandSpectrum) -> np.ndarray:
        """All functions at the pseudo-wavelengths of one transit."""
        part = self.values[:, : self.n] if s.band == "bp" else self.values[:, self.n :]
        return np.stack([np.interp(s.u, self.edges[s.band], v) for v in part], axis=1)
