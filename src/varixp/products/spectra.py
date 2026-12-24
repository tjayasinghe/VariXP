"""Calibrated spectra in physical units: steady, at one time or phase, and differences."""

from __future__ import annotations

from functools import lru_cache

import gaiaxpy as gx
import numpy as np
import pandas as pd
from gaiaxpy.core.generic_functions import correlation_to_covariance
from gaiaxpy.input_reader import input_correction

from ..core import (
    BANDS,
    TIME_ORIGIN_JD,
    WAVELENGTH_RANGE,
    RatioFit,
    Spectrum,
    SteadySpectrum,
    gaia_days,
)
from ..dispersion import RELEASE, known_release, times_smooth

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
    grid, place = np.unique(w, return_inverse=True)
    if len(grid) == 1:  # gaiaxpy.calibrate needs two
        grid = np.append(grid, grid + 1 if grid[0] < hi else grid - 1)
        order = np.argsort(grid)
        place = np.full(len(w), order.argmin())
        grid = grid[order]
    return _calibrated_bases(tuple(grid.tolist()))[:, place]


@lru_cache(maxsize=1)
def _corrections() -> dict:
    return input_correction.prepare_corrections()


def correct_coefficients(band: str, coefficients: np.ndarray) -> np.ndarray:
    """ESA's small offset for DR4 coefficients, which ``gaiaxpy.calibrate`` applies by default.

    It matters for faint stars: 0.9% below 450 nm at G = 15.5, and under 0.2% elsewhere.
    """
    return input_correction.correct_coefficients(coefficients, _corrections()[band], band)


def calibrated_coefficients(steady: SteadySpectrum) -> np.ndarray:
    """All 106 coefficients of a steady spectrum, BP then RP, as GaiaXPy expects them."""
    return np.concatenate([correct_coefficients(b, steady.official(b)[0]) for b in BANDS])


def mean_coefficients(table: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Corrected coefficients and covariance in each photometer of an ESA mean spectrum."""
    row, out = table.iloc[0], {}
    for band in BANDS:
        c, error, correlation = (
            np.asarray(row[f"{band}_{name}"], float)
            for name in ("coefficients", "coefficient_errors", "coefficient_correlations")
        )
        covariance = correlation_to_covariance(correlation, error, 1.0)
        out[band] = correct_coefficients(band, c), covariance
    return out


def _steady_value(steady: SteadySpectrum, wavelength) -> tuple[np.ndarray, np.ndarray]:
    """Flux and its standard error."""
    bases = np.split(calibrated_bases(wavelength), [_N_COEFFICIENTS["bp"]])
    pairs = list(zip(BANDS, bases, strict=True))
    flux, variance = 0.0, 0.0
    for band, f in pairs:
        coefficients, covariance = steady.official(band)
        flux = flux + correct_coefficients(band, coefficients) @ f
        variance = variance + np.einsum("iw,ij,jw->w", f, covariance, f)
    return flux, np.sqrt(np.maximum(variance, 0))


def steady_flux(steady: SteadySpectrum, wavelength=None) -> Spectrum:
    """Calibrated steady spectrum in W m-2 nm-1, at the median brightness of the transits.

    ``wavelength`` in nm, from 336 to 1020 (default 380 to 1000 in steps of 2). The 68% interval
    is statistical. It leaves out the uncertainty of Gaia's absolute flux scale. Against
    ESA's DR4 mean spectra the median difference of 97 stars is 0.9%, and 15 of them, mostly faint
    or red, differ by more than 2%. From 636 to 680 nm spectra are 1 to 2% high, or 6% near 640 nm
    in stars brighter than G = 11. See :func:`esa_mean_flux`.
    """
    w = default_wavelength() if wavelength is None else np.atleast_1d(np.asarray(wavelength, float))
    flux, error = _steady_value(steady, w)
    return Spectrum(w, flux, flux - error, flux + error, FLUX_UNIT, "Steady spectrum")


def esa_mean_flux(table: pd.DataFrame, wavelength=None) -> Spectrum:
    """ESA's DR4 mean spectrum in W m-2 nm-1, from :func:`varixp.io.fetch_mean_spectrum`.

    ESA averages all transits as they are, so it weights bright states more than
    :func:`steady_flux`, which gives every transit a free brightness. The two differ for stars
    that change colour.
    """
    w = default_wavelength() if wavelength is None else np.atleast_1d(np.asarray(wavelength, float))
    flux, variance, bands = 0.0, 0.0, mean_coefficients(table)
    for band, f in zip(BANDS, np.split(calibrated_bases(w), [_N_COEFFICIENTS["bp"]]), strict=True):
        c, covariance = bands[band]
        flux = flux + c @ f
        variance = variance + np.einsum("iw,ij,jw->w", f, covariance, f)
    error = np.sqrt(np.maximum(variance, 0))
    return Spectrum(w, flux, flux - error, flux + error, FLUX_UNIT, "ESA mean spectrum")


def term_fluxes(fit: RatioFit, wavelength) -> np.ndarray:
    """Calibrated flux of the steady spectrum times each smooth function: ``(k, n_wavelength)``.

    The fitted change multiplies the spectrum as the photometer records it, blurred by the
    optics, so it is applied there and then calibrated. Multiplying the calibrated spectrum
    instead loses 10% of the BP-RP change of a very red star, whose blue samples hold red light.
    """
    bases = np.split(calibrated_bases(wavelength), [_N_COEFFICIENTS["bp"]])
    out = 0.0
    for band, f in zip(BANDS, bases, strict=True):
        c = times_smooth(band, fit.steady.coefficients[band], fit.n_wavelength)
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
    basis = fit.timebasis
    if phase is None:
        gaia_days(time)
        ends = np.r_[basis.grid(2), fit.time]
        if not basis.periodic and not ends.min() - 1 <= time <= ends.max() + 1:
            raise ValueError(
                f"Day {time:g} is outside the data, which run from day {ends.min():.1f} to "
                f"{ends.max():.1f}. Days count from BJD {TIME_ORIGIN_JD}."
            )
        return float(time)
    if not basis.periodic:
        raise ValueError("this fit is not periodic, so give a time instead of a phase")
    if not np.isfinite(phase):
        raise ValueError("The phase must be a number.")
    return float(basis.time_of(phase))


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
