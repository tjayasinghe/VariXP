"""Find changes that are too sharp in wavelength for the smooth ratio to describe."""

from __future__ import annotations

import numpy as np

from ..core import BANDS, BandSpectrum, RatioFit
from ..dispersion import to_wavelength

SHARP_SIGMA = 5.0  # 56 of 60 random stars stay below 3.4; a 5% deep band at G = 13 reaches 3.4
_GRID = np.arange(12.0, 51.0)  # pseudo-wavelength
_JOINED = 3  # neighbouring samples averaged before judging
_MIN_SAMPLES = 20
_MIN_TRANSITS = 5


def _smoothed_residual(s: BandSpectrum, fit: RatioFit) -> np.ndarray:
    """Data minus model in sigma, with a free brightness, on the common grid."""
    model = s.predict(fit.steady.coefficients[s.band], fit.ratio(s.u_wavelength, s.time)[0])
    good = s.good & (model > 0)
    flux, error = np.where(good, s.flux, 0.0), np.where(good, s.error, 1.0)
    scale = (good * flux).sum() / (good * model).sum()
    weight = good / (error**2 + (fit.steady.floor[s.band] * scale * model) ** 2)
    scale = (weight * model * flux).sum() / (weight * model**2).sum()
    z = (flux - scale * model) * np.sqrt(weight)
    count = np.convolve(good.astype(float), np.ones(_JOINED), "same")
    z = np.convolve(z, np.ones(_JOINED), "same") / np.sqrt(np.maximum(count, 1))
    order = np.argsort(s.pwl)
    return np.interp(_GRID, s.pwl[order], np.where(good, z, np.nan)[order])


def sharpest_misfit(spectra: list[BandSpectrum], fit: RatioFit) -> tuple[float, str, float]:
    """The worst wavelength region: its typical misfit in sigma, the band and the wavelength (nm).

    "Typical" is the median over transits, so one bad transit does not count, and neither does a
    feature that never changes.
    """
    used = set(fit.transit_id[fit.used].tolist())
    worst = (0.0, "", np.nan)
    for band in BANDS:
        rows = [
            _smoothed_residual(s, fit)
            for s in spectra
            if s.band == band and s.transit_id in used and s.good.sum() >= _MIN_SAMPLES
        ]
        if len(rows) < _MIN_TRANSITS:
            continue
        rows = np.array(rows)
        seen = np.isfinite(rows).sum(axis=0) >= _MIN_TRANSITS
        size = np.zeros(len(_GRID))
        size[seen] = 1.48 * np.nanmedian(np.abs(rows[:, seen]), axis=0)
        i = int(size.argmax())
        if size[i] > worst[0]:
            worst = (float(size[i]), band, float(to_wavelength(band, [_GRID[i]])[0]))
    return worst
