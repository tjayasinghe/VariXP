"""Synthetic light curves in wavelength windows and named filters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import BANDS, BandSpectrum, LightCurve, RatioFit, SteadySpectrum, wavelength_basis
from ..dispersion import to_wavelength
from .passbands import GRID, Passband, resolve_passbands
from .spectra import calibrated_bases, calibrated_coefficients, term_fluxes

HUBER = 4.0
MIN_COVERAGE = 0.5  # share of a passband that good samples must cover
POOR_FIT = 1.4  # misfit, relative to the star's typical one, from which errors are enlarged
SHAPE_TERMS = 3  # smooth terms of the free fit that finds spikes
UNITS = ("relative", "mag")

# Scatter beyond the formal errors in 33 quiet stars with 9.5 < G < 15, as a fraction of the flux.
# It does not depend on magnitude. Columns: wavelength (nm), floor (1e-3).
_FLOOR = np.array(
    [
        [380, 9.0], [400, 9.0], [420, 6.0], [440, 5.0], [460, 4.4], [480, 3.6], [500, 3.4],
        [540, 3.2], [580, 2.6], [600, 2.0], [620, 4.0], [640, 13.0], [660, 16.0], [680, 14.5],
        [700, 12.5], [720, 8.0], [740, 4.0], [780, 2.0], [840, 2.5], [880, 4.8], [920, 5.5],
        [960, 9.0], [1000, 12.0],
    ]
)  # fmt: skip


def systematic_floor(wavelength) -> np.ndarray:
    """Fractional repeatability of XP fluxes at each wavelength (nm), from quiet stars."""
    return np.interp(wavelength, _FLOOR[:, 0], _FLOOR[:, 1] * 1e-3)


@dataclass(eq=False)
class _Sampler:
    """How much of each passband each sample carries, and passband averages of the model."""

    mass: np.ndarray  # (n_passbands, n_grid), steady flux times passband weight, summing to one
    weight: np.ndarray  # (n_passbands, n_grid)
    total: np.ndarray  # (n_passbands,) steady flux in each passband

    @classmethod
    def build(cls, steady: SteadySpectrum, passbands: list[Passband]) -> _Sampler:
        bases = calibrated_bases(GRID)
        flux = np.concatenate([steady.official(b)[0] for b in BANDS]) @ bases
        weight = np.array([p.weight for p in passbands])
        mass = weight * np.maximum(flux, 0)
        total = mass.sum(axis=1, keepdims=True)
        if np.any(total <= 0):
            dark = [p.label for p, m in zip(passbands, total[:, 0], strict=True) if m <= 0]
            raise ValueError(f"the steady spectrum has no flux in {', '.join(dark)}")
        return cls(mass / total, weight, total[:, 0])

    def __post_init__(self):
        lo, hi = to_wavelength("rp", [0.0])[0], to_wavelength("bp", [0.0])[0]
        lo, hi = min(lo, hi), max(lo, hi)
        rp = np.clip((GRID - lo) / (hi - lo), 0, 1)  # GaiaXPy's hand-over from BP to RP
        edges = np.r_[GRID - 1, GRID[-1] + 1]
        fine = np.arange(-5.0, 65.0, 0.05)
        self._cumulative = {}
        for band, part in (("bp", 1 - rp), ("rp", rp)):
            total = np.pad(np.cumsum(self.mass * part, axis=1), ((0, 0), (1, 0)))
            at = to_wavelength(band, fine)
            self._cumulative[band] = fine, np.array([np.interp(at, edges, c) for c in total])

    def shares(self, s: BandSpectrum) -> np.ndarray:
        """``(n_passbands, n_samples)`` fraction of each passband's flux under each sample."""
        pwl, cumulative = self._cumulative[s.band]
        ends = [np.array([np.interp(s.pwl + d, pwl, c) for c in cumulative]) for d in (-0.5, 0.5)]
        return np.abs(ends[1] - ends[0])

    def average(self, values: np.ndarray) -> np.ndarray:
        """Flux-weighted passband averages of values on GRID: ``(..., n_passbands)``."""
        return values @ self.mass.T

    def model(self, fit: RatioFit, time) -> np.ndarray:
        """Flux in each passband relative to the steady spectrum: ``(n_time, n_passbands)``."""
        terms = term_fluxes(fit, GRID) @ self.weight.T / self.total
        return 1 + fit.timebasis.design(time) @ fit.coefficients @ terms


def _sample_quality(s: BandSpectrum, model: np.ndarray, sigma: np.ndarray, ok: np.ndarray):
    """Down-weighting of spikes, and the typical misfit in units of the errors.

    Judged against a free smooth fit, so that a change of colour is not mistaken for spikes.
    """
    shape = (model[:, None] * wavelength_basis(s.wavelength, SHAPE_TERMS) / sigma[:, None])[ok]
    y = (s.flux / sigma)[ok]
    weight = np.ones(len(y))
    spread = 1.0
    for _ in range(4):
        root = np.sqrt(weight)
        fit = np.linalg.lstsq(shape * root[:, None], y * root, rcond=1e-8)[0]
        z = np.abs(y - shape @ fit)
        spread = max(1.0, 1.48 * float(np.median(z)))
        weight = 1 / np.maximum(1, z / (HUBER * spread))
    full = np.zeros(len(ok))
    full[ok] = weight
    return full, spread


def _sums(s: BandSpectrum, model, floor: float, shares: np.ndarray):
    """Weighted ratio of data to model in each passband, its variance and coverage."""
    ok = s.good & np.isfinite(s.flux) & np.isfinite(s.error) & (model > 0)
    empty = np.zeros(len(shares))
    if ok.sum() < 2 * SHAPE_TERMS:
        return empty, empty, empty, np.nan
    sigma = np.sqrt(np.where(ok, s.error, 1.0) ** 2 + (floor * model) ** 2)
    quality, spread = _sample_quality(s, model, sigma, ok)
    weight = shares * quality
    relative = np.where(ok, s.flux / np.where(ok, model, 1.0), 0.0)
    noise = np.where(ok, sigma / np.where(ok, model, 1.0), 0.0)
    return weight @ relative, weight**2 @ noise**2, weight.sum(axis=1), spread


def _used(model: RatioFit | SteadySpectrum, transit_id: np.ndarray) -> np.ndarray:
    if isinstance(model, SteadySpectrum):
        return np.array([i not in model.rejected for i in transit_id.tolist()])
    kept = set(model.transit_id[model.used].tolist())
    return np.array([i in kept for i in transit_id.tolist()])


def light_curve(
    spectra: list[BandSpectrum],
    model: RatioFit | SteadySpectrum,
    passbands,
    *,
    unit: str = "relative",
    systematics: bool = True,
) -> LightCurve:
    """Flux of every transit in each passband, relative to the steady spectrum there.

    ``unit="mag"`` gives magnitudes instead: Vega magnitudes for Johnson, Cousins and Gaia filters,
    AB magnitudes for all others and for windows.
    ``passbands`` is a list of ``(lo, hi)`` windows in nm or filter names ("SDSS g", "Johnson V",
    "PS1 i"; see :func:`available_filters`). A filter that reaches beyond the XP coverage is
    refused, not truncated.

    Each flux is the average ratio of the measured samples to the predicted ones, every sample
    counting by its share of the light in the passband. The model supplies only the shape inside
    the passband and removes the instrument, so a light curve can disagree with the model. A
    transit gets NaN where good samples cover less than half of a passband.

    **Errors** are the quoted sample errors with the steady spectrum's error floor, enlarged for a
    transit whose misfit is well above what is typical for the star. A systematic term is then
    added in quadrature: the scatter of quiet stars beyond their formal errors, averaged over the
    passband. It is 2 to 5 mmag in most passbands and up to 16 mmag from 630 to 720 nm, where BP
    hands over to RP. ``systematics=False`` leaves it out, for simulations.
    """
    if unit not in UNITS:
        raise ValueError(f"unit must be {' or '.join(map(repr, UNITS))}, not {unit!r}.")
    bands = resolve_passbands(passbands)
    fit = model if isinstance(model, RatioFit) else None
    steady = fit.steady if fit else model
    sampler = _Sampler.build(steady, bands)
    times = {s.transit_id: s.time for s in spectra}
    transit_id = np.array(sorted(times, key=times.get), np.int64)
    time = np.array([times[i] for i in transit_id.tolist()])
    row = {i: k for k, i in enumerate(transit_id.tolist())}

    parts = np.zeros((2, 3, len(row), len(bands)))
    spread = np.full((2, len(row)), np.nan)
    for s in spectra:
        ratio = fit.ratio(s.u_wavelength, s.time)[0] if fit else None
        predicted = s.predict(steady.coefficients[s.band], ratio)
        b, i = BANDS.index(s.band), row[s.transit_id]
        *sums, spread[b, i] = _sums(s, predicted, steady.floor[s.band], sampler.shares(s))
        parts[b, :, i] = sums
    with np.errstate(invalid="ignore", divide="ignore"):
        excess = spread / np.nanmedian(spread, axis=1, keepdims=True)
        parts[:, 1] *= np.where(excess > POOR_FIT, excess, 1.0)[:, :, None] ** 2
        total, variance, coverage = parts.sum(axis=0)
        level = np.where(coverage >= MIN_COVERAGE, total / coverage, np.nan)
        formal = np.sqrt(variance) / coverage
    shape = sampler.model(fit, time) if fit else 1.0
    systematic = sampler.average(systematic_floor(GRID)[None]) if systematics else 0.0
    flux = shape * level
    error = np.where(np.isfinite(flux), np.hypot(shape * formal, np.abs(flux) * systematic), np.nan)

    curve = {}
    if fit:
        x = fit.timebasis.grid()
        smooth = sampler.model(fit, fit.timebasis.time_of(x))
        curve = {"timebasis": fit.timebasis, "model": smooth, "model_coordinate": x}
        curve["supported"] = fit.verdict.supported
    if unit == "mag":
        coefficients = calibrated_coefficients(steady)
        zero = np.array([band.magnitude(coefficients) for band in bands])
        with np.errstate(invalid="ignore", divide="ignore"):
            flux = np.where(flux > 0, flux, np.nan)
            error = 2.5 / np.log(10) * error / flux
            flux = zero - 2.5 * np.log10(flux)
            if fit:
                smooth = np.where(smooth > 0, smooth, np.nan)
                curve["model"] = zero - 2.5 * np.log10(smooth)
    return LightCurve(
        source_id=steady.source_id,
        passbands=[p.label for p in bands],
        windows=[p.window for p in bands],
        transit_id=transit_id,
        time=time,
        flux=flux,
        error=error,
        used=_used(model, transit_id),
        unit=unit,
        **curve,
    )
