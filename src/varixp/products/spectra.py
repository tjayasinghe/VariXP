"""Calibrated spectra in physical units: steady, at one time or phase, and differences."""

from __future__ import annotations

from functools import lru_cache

import gaiaxpy as gx
import numpy as np
import pandas as pd

from ..core import (
    BANDS,
    WAVELENGTH_RANGE,
    RatioFit,
    Spectrum,
    SteadySpectrum,
    wavelength_basis,
)
from ..dispersion import RELEASE, design_matrix, known_release, to_wavelength

XP_COVERAGE = (336.0, 1020.0)  # nm, limits of the released wavelength calibration
FLUX_UNIT = "W m-2 nm-1"
_N_COEFFICIENTS = {"bp": 51, "rp": 55}
_GAIN = 1e8  # GaiaXPy rounds its output; large inputs keep the rounding below 1e-6


def default_wavelength() -> np.ndarray:
    """380 to 1000 nm in steps of 2 nm, the range over which a fitted ratio can vary."""
    return np.arange(WAVELENGTH_RANGE[0], WAVELENGTH_RANGE[1] + 1, 2.0)


@lru_cache(maxsize=16)
def _calibrated_bases(wavelength: tuple[float, ...]) -> np.ndarray:
    n = sum(_N_COEFFICIENTS.values())
    split = np.split(_GAIN * np.eye(n), [_N_COEFFICIENTS["bp"]], axis=1)
    columns: dict[str, object] = {"source_id": np.arange(n)}
    for band, unit in zip(BANDS, split, strict=True):
        k = _N_COEFFICIENTS[band]
        columns[f"{band}_coefficients"] = list(unit)
        columns[f"{band}_coefficient_covariances"] = [np.eye(k)] * n
        columns[f"{band}_n_parameters"] = k
        columns[f"{band}_standard_deviation"] = 1.0
    with known_release():
        table, _ = gx.calibrate(
            pd.DataFrame(columns),
            sampling=np.array(wavelength),
            truncation=False,
            save_file=False,
            disable_info=True,
            release=RELEASE,
        )
    return np.stack(table["flux"].to_numpy()) / _GAIN


def calibrated_bases(wavelength, limits=XP_COVERAGE) -> np.ndarray:
    """Flux in W m-2 nm-1 of each DR4 basis function, BP then RP: ``(106, n_wavelength)``.

    Comes from ``gaiaxpy.calibrate``, which is linear in the coefficients, and is cached so that
    many spectra on one grid cost one call.
    """
    w = np.atleast_1d(np.asarray(wavelength, float))
    lo, hi = limits
    if w.size == 0 or not np.all((w >= lo) & (w <= hi)):
        raise ValueError(f"wavelengths must lie within the XP coverage, {lo:g} to {hi:g} nm")
    order = np.argsort(w)
    out = np.empty((sum(_N_COEFFICIENTS.values()), len(w)))
    out[:, order] = _calibrated_bases(tuple(w[order].tolist()))
    return out


def _steady_value(steady: SteadySpectrum, wavelength) -> tuple[np.ndarray, np.ndarray]:
    """Flux and its standard error."""
    bases = np.split(calibrated_bases(wavelength), [_N_COEFFICIENTS["bp"]])
    pairs = list(zip(BANDS, bases, strict=True))
    flux, variance = 0.0, 0.0
    for band, f in pairs:
        coefficients, covariance = steady.official(band)
        flux = flux + coefficients @ f
        variance = variance + np.einsum("iw,ij,jw->w", f, covariance, f)
    return flux, np.sqrt(np.maximum(variance, 0))


def steady_flux(steady: SteadySpectrum, wavelength=None) -> Spectrum:
    """Calibrated steady spectrum in W m-2 nm-1, at the median brightness of the transits.

    ``wavelength`` in nm, from 336 to 1020 (default 380 to 1000 in steps of 2). The 68% interval
    is statistical. It leaves out the uncertainty of Gaia's absolute flux scale: averaged over 42
    stars, spectra agree with ESA's DR3 mean spectra to about 1% from 440 to 950 nm, but single
    red stars differ by 5 to 15% below 620 nm.
    """
    w = default_wavelength() if wavelength is None else np.atleast_1d(np.asarray(wavelength, float))
    flux, error = _steady_value(steady, w)
    return Spectrum(w, flux, flux - error, flux + error, FLUX_UNIT, "Steady spectrum")


@lru_cache(maxsize=2)
def _projector(band: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wavelengths of a fine sampling, the basis functions there, and their pseudo-inverse."""
    u = np.arange(0, 60.01, 0.25)
    design = design_matrix(band, u)
    return to_wavelength(band, u), design, np.linalg.pinv(design, rcond=1e-6)


def term_fluxes(fit: RatioFit, wavelength) -> np.ndarray:
    """Calibrated flux of the steady spectrum times each smooth function: ``(k, n_wavelength)``.

    The fitted change multiplies the spectrum as the photometer records it, blurred by the
    optics, so it is applied there and then calibrated. Multiplying the calibrated spectrum
    instead loses 10% of the BP-RP change of a very red star, whose blue samples hold red light.
    """
    bases = np.split(calibrated_bases(wavelength), [_N_COEFFICIENTS["bp"]])
    out = 0.0
    for band, f in zip(BANDS, bases, strict=True):
        w, design, inverse = _projector(band)
        recorded = design @ fit.steady.coefficients[band]
        c = inverse @ (recorded[:, None] * wavelength_basis(w, fit.n_wavelength))
        to_official = fit.steady.to_official.get(band)
        out = out + (c if to_official is None else to_official @ c).T @ f
    return out


def _changed(fit: RatioFit, wavelength, times, flux) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated flux at each time ``(n_time, n_w)``, and its draws ``(n_draws, n_time, n_w)``."""
    terms, h = term_fluxes(fit, wavelength), fit.timebasis.design(np.atleast_1d(times))
    value = flux + h @ fit.coefficients @ terms
    return value, flux + np.einsum("tk,dkm,mw->dtw", h, fit.draws, terms, optimize=True)


def _state_label(fit: RatioFit, coordinate: float) -> str:
    name = "Phase" if fit.timebasis.periodic else "Day"
    return f"{name} {coordinate:.2f}"


def _interval(value: np.ndarray, draws: np.ndarray, error: np.ndarray):
    """68% limits from the draws, widened in quadrature by an independent standard error."""
    low, high = np.percentile(draws, [16, 84], axis=0)
    below = np.hypot(np.maximum(value - low, 0), error)
    above = np.hypot(np.maximum(high - value, 0), error)
    return value - below, value + above


def _resolve_time(fit: RatioFit, time, phase) -> float:
    if (time is None) == (phase is None):
        raise ValueError("give either time or phase")
    if phase is None:
        return float(time)
    if not fit.timebasis.periodic:
        raise ValueError("this fit is not periodic, so give a time instead of a phase")
    return float(fit.timebasis.time_of(phase))


def spectrum_at(fit: RatioFit, time=None, phase=None, wavelength=None) -> Spectrum:
    """Calibrated spectrum in W m-2 nm-1 at one ``time`` (Gaia days) or one ``phase``.

    The 68% interval combines the resampled visits with the error of the steady spectrum.
    ``supported`` is False when the verdict finds no change of colour: the shape is then no
    better known than the steady spectrum.
    """
    t = _resolve_time(fit, time, phase)
    w = default_wavelength() if wavelength is None else np.atleast_1d(np.asarray(wavelength, float))
    flux, error = _steady_value(fit.steady, w)
    value, draws = _changed(fit, w, t, flux)
    value = value[0]
    low, high = _interval(value, draws[:, 0], error * np.abs(fit.ratio(w, t)[0]))
    x = float(fit.timebasis.coordinate(np.array([t]))[0])
    label = _state_label(fit, x)
    return Spectrum(w, value, low, high, FLUX_UNIT, label, x, fit.verdict.supported)


def difference_spectrum(fit: RatioFit, a, b, wavelength=None) -> Spectrum:
    """Change in flux from state ``a`` to state ``b`` (b minus a), in W m-2 nm-1.

    ``a`` and ``b`` are phases if the fit is periodic, otherwise times in Gaia days. Errors common
    to both states cancel, so the interval is narrower than that of either spectrum.
    """
    w = default_wavelength() if wavelength is None else np.atleast_1d(np.asarray(wavelength, float))
    times = fit.timebasis.time_of(np.array([a, b], float))
    flux, error = _steady_value(fit.steady, w)
    states, draws = _changed(fit, w, times, flux)
    value = states[1] - states[0]
    change = np.diff(fit.ratio(w, times), axis=0)[0]
    low, high = _interval(value, draws[:, 1] - draws[:, 0], error * np.abs(change))
    label = f"{_state_label(fit, b)} minus {_state_label(fit, a).lower()}"
    return Spectrum(w, value, low, high, FLUX_UNIT, label, float(b), fit.verdict.supported)
