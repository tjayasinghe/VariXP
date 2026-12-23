"""Calibrated spectra built only from transits near one time or phase.

:func:`spectrum_at` multiplies one steady spectrum by a smooth change of colour. It cannot follow
features that are sharp in wavelength, such as molecular bands and emission lines. Here the whole
spectrum is fitted again for each moment, with transits weighted by their distance in time or
phase. DPAC uses the same method in Appendix E of arXiv:2612.18888. The price is noise: only
nearby transits contribute.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import fields, replace

import numpy as np

from ..core import BANDS, BandSpectrum, Spectrum, SteadySpectrum, visit_labels
from ..steady import MIN_GOOD_SAMPLES, Stack, covariance_of, solve, stack
from .spectra import FLUX_UNIT, calibrated_bases, default_wavelength

DEFAULT_DAYS = 30.0
DEFAULT_CYCLES = 0.05
MIN_WEIGHT = 0.01  # transits with less weight than this are left out
MIN_EFFECTIVE = 3.0  # transits needed to constrain a spectrum


def _subset(d: Stack, keep: np.ndarray) -> Stack:
    parts = {f.name: getattr(d, f.name) for f in fields(d)}
    return replace(d, **{k: None if v is None else v[keep] for k, v in parts.items()})


def _distance(time: np.ndarray, at: float, period: float | None) -> np.ndarray:
    """Days from ``at``, or cycles if there is a period."""
    if period is None:
        return time - at
    cycles = (time - at) / period
    return cycles - np.round(cycles)


def _weights(distance: np.ndarray, width: float) -> np.ndarray:
    w = np.exp(-0.5 * (distance / width) ** 2)
    return np.where(w < MIN_WEIGHT, 0.0, w)


def _effective(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w**2).sum()) if w.any() else 0.0


def _brightness(time, scale, distance, weight, periodic: bool) -> float:
    """Brightness at the target: of the nearest visit, or a local line in phase."""
    if not periodic:
        labels = visit_labels(time)
        return float(np.mean(scale[labels == labels[np.abs(distance).argmin()]]))
    root = np.sqrt(weight)
    design = np.column_stack([np.ones(len(distance)), distance])
    return float(np.linalg.lstsq(design * root[:, None], scale * root, rcond=None)[0][0])


def local_spectra(
    spectra: list[BandSpectrum],
    steady: SteadySpectrum,
    times=None,
    width: float | None = None,
    *,
    period: float | None = None,
    wavelength=None,
    exclude=(),
) -> list[Spectrum]:
    """Calibrated spectra in W m-2 nm-1, each fitted to the transits around one moment.

    Parameters
    ----------
    times
        Moments in Gaia days. By default, one for each visit that has enough transits around it.
    width
        Standard deviation of the weights, in days, or in cycles if ``period`` is given. The
        default is 30 days or 0.05 cycles. Changes of shape that are faster than this are blurred.
    exclude
        Transit ids to leave out, in addition to those ``steady`` rejected.

    Brightness is that of the nearest visit. With ``period`` it follows a line through the nearby
    phases. The 68% intervals are statistical, and moments closer than ``width`` share transits,
    so their errors are correlated.
    """
    width = width or (DEFAULT_DAYS if period is None else DEFAULT_CYCLES)
    if width < 0:
        raise ValueError("width must be positive")
    w = default_wavelength() if wavelength is None else np.atleast_1d(np.asarray(wavelength, float))
    bases = dict(zip(BANDS, np.split(calibrated_bases(w), [51]), strict=True))
    out_of_use = {*steady.rejected, *exclude}
    fine = [s for s in spectra if s.good.sum() >= MIN_GOOD_SAMPLES and s.response.any()]
    counts = Counter(s.transit_id for s in fine if s.transit_id not in out_of_use)
    both = {t for t, n in counts.items() if n == len(BANDS)}
    if not both:
        raise ValueError("no transit has usable data in both BP and RP")
    chosen = {b: [s for s in fine if s.band == b and s.transit_id in both] for b in BANDS}
    for own in chosen.values():
        own.sort(key=lambda s: (s.time, s.transit_id))
    time = np.array([s.time for s in chosen["bp"]])
    stacks = {b: stack(own) for b, own in chosen.items()}

    automatic = times is None
    if automatic:
        labels = visit_labels(time)
        times = [time[labels == v].mean() for v in range(labels.max() + 1)]
    result = []
    for at in np.atleast_1d(np.asarray(times, float)):
        distance = _distance(time, at, period)
        weight = _weights(distance, width)
        if _effective(weight) < MIN_EFFECTIVE:
            if automatic:
                continue
            unit = "days" if period is None else "cycles"
            raise ValueError(
                f"too few transits near day {at:.2f} to fit a spectrum; "
                f"use a width above {width:g} {unit}"
            )
        near = weight > 0
        flux, variance = 0.0, 0.0
        for band, d in stacks.items():
            part = _subset(d, near)
            fit = solve(part, steady.floor[band], weight[near])
            level = _brightness(
                time[near], fit.scale, distance[near], weight[near], period is not None
            )
            covariance = covariance_of(part, fit, steady.floor[band], set(part.transit_id.tolist()))
            f = bases[band]
            if band in steady.to_official:
                f = steady.to_official[band].T @ f
            flux = flux + level * (fit.coefficients @ f)
            variance = variance + level**2 * np.einsum("iw,ij,jw->w", f, covariance, f)
        error = np.sqrt(np.maximum(variance, 0))
        result.append(
            Spectrum(w, flux, flux - error, flux + error, FLUX_UNIT, f"Day {at:.0f}", float(at))
        )
    return result
