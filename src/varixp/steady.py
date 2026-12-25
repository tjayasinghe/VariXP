"""The steady spectrum of a star, fitted to all of its transits at once.

The model for transit ``e`` is ``flux = s_e M_e c``: one brightness scale, the known instrument
``M_e`` and the DR4 basis coefficients ``c``. It is linear in ``c`` for given scales and in the
scales for given ``c``, so the two are solved in turn.

Which transits are rejected
---------------------------
A star that changes colour does not fit this model in eclipse, and those transits must survive.
Rejection therefore never looks at the misfit to the steady spectrum. Each transit is first
allowed any smooth change with wavelength, separately in BP and RP, and is rejected only if

* no smooth change describes it (misfit far above that of the star's other transits), or
* BP and RP disagree near 655 nm, where both photometers see the same light. A real change of any
  colour is continuous there. A flux error in one photometer is not.

Neither test uses time or brightness, so a single flare or a single deep eclipse is kept.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .core import BANDS, WAVELENGTH_RANGE, BandSpectrum, SteadySpectrum, wavelength_basis
from .instrument import measured

MIN_GOOD_SAMPLES = 20
SMOOTH_TERMS = 5  # smooth change allowed in each photometer before its misfit is judged
JOIN_TERMS = 3  # the same, for reading the change near JOIN_WAVELENGTH
JOIN_WAVELENGTH = 655.0  # nm, seen by both photometers
MISFIT_FACTOR = 5.0  # times the star's median misfit
JOIN_SIGMA = 6.0
JOIN_MINIMUM = 0.05  # smallest BP to RP disagreement that is called a fault
HUBER = 3.0
RIDGE = 1e-9

Ratio = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(eq=False)
class Stack:
    """All transits of one photometer as arrays. ``design`` maps coefficients to samples."""

    transit_id: np.ndarray  # (n_t,)
    flux: np.ndarray  # (n_t, n_s), zero where not good
    error: np.ndarray
    good: np.ndarray
    design: np.ndarray  # (n_t, n_s, n_c)
    response: np.ndarray  # (n_t, n_s, n_u), including the ratio if one was given
    basis: np.ndarray  # (n_t, n_u, n_c)
    u_wavelength: np.ndarray  # (n_t, n_u) nm
    official: np.ndarray | None  # as design, for the released response; None if they are the same


@dataclass(eq=False)
class Solution:
    """Result of :func:`solve`."""

    coefficients: np.ndarray
    covariance: np.ndarray
    scale: np.ndarray  # (n_t,), median of one over the transits used
    model: np.ndarray  # (n_t, n_s), at the fitted scale
    weight: np.ndarray  # (n_t, n_s), inverse variance times robust weight


def stack(spectra: list[BandSpectrum], ratio: Ratio | None = None) -> Stack:
    """Collect transits of one photometer, optionally multiplied by a known ``ratio``."""
    good = np.array([s.good for s in spectra])
    response = np.array([s.response for s in spectra])
    basis = np.array([s.basis for s in spectra])
    changing = basis
    if ratio is not None:
        r = [np.ravel(ratio(s.u_wavelength, np.array([s.time]))) for s in spectra]
        response = response * np.array(r)[:, None, :]
        changing = basis * np.array(r)[:, :, None]
    official = None
    if any(s.released_response is not None for s in spectra):
        released = [
            s.response if s.released_response is None else s.released_response for s in spectra
        ]
        official = np.array(released) @ changing
    return Stack(
        transit_id=np.array([s.transit_id for s in spectra], np.int64),
        flux=np.where(good, [s.flux for s in spectra], 0.0),
        error=np.where(good, [s.error for s in spectra], 1.0),
        good=good,
        design=response @ basis,
        response=response,
        basis=basis,
        u_wavelength=np.array([s.u_wavelength for s in spectra]),
        official=official,
    )


def _band_basis(d: Stack, wavelength, terms: int) -> np.ndarray:
    """:func:`wavelength_basis` stretched over the wavelengths of one photometer."""
    ends = np.log([d.u_wavelength.min(), d.u_wavelength.max()])
    stretched = np.interp(np.log(wavelength), ends, np.log(WAVELENGTH_RANGE))
    return wavelength_basis(np.exp(stretched), terms)


def smooth_change(d: Stack, coefficients, weight, terms: int = SMOOTH_TERMS):
    """Best smooth change of the steady spectrum for each transit.

    Returns the model, its parameters ``(n_t, terms)`` and their covariances.
    """
    h = d.basis @ coefficients
    smooth = _band_basis(d, d.u_wavelength.ravel(), terms).reshape(*h.shape, terms)
    g = d.response @ (h[:, :, None] * smooth)
    gw = g * weight[:, :, None]
    n = np.swapaxes(gw, 1, 2) @ g
    k = np.arange(terms)
    n[:, k, k] *= 1 + 1e-6
    n[:, k, k] += 1e-12 * np.trace(n, axis1=1, axis2=2)[:, None] + 1e-30
    covariance = np.linalg.inv(n)
    a = np.einsum("tkl,til,ti->tk", covariance, gw, d.flux)
    return np.einsum("tik,tk->ti", g, a), a, covariance


def solve(d: Stack, floor: float, prior=None, *, smooth: bool = True, iterations: int = 40):
    """Alternate between coefficients and scales until both settle.

    ``prior`` holds a weight for each transit, zero for transits that must not influence the
    coefficients. With ``smooth``, spikes are recognised relative to a smooth change of each
    transit, so a colour change is not mistaken for a set of spikes.
    """
    m, y, good = d.design, d.flux, d.good
    prior = np.ones(len(y)) if prior is None else np.asarray(prior, float)
    use = prior > 0
    typical = np.median(np.where(good, y, np.nan)[use].sum(axis=1, where=good[use]))
    scale = np.maximum((y * good).sum(axis=1) / typical, 1e-3)
    scale /= np.median(scale[use])
    weight = good / d.error**2
    for _ in range(iterations):
        previous = scale
        w = weight * (prior * scale**2)[:, None]
        normal = np.einsum("tip,ti,tiq->pq", m, w, m, optimize=True)
        right = np.einsum("tip,ti->p", m, weight * (prior * scale)[:, None] * y, optimize=True)
        unit = 1 / np.sqrt(np.maximum(np.diag(normal), 1e-300))
        scaled = normal * np.outer(unit, unit) + RIDGE * np.eye(len(unit))
        coefficients = unit * np.linalg.solve(scaled, right * unit)
        shape = m @ coefficients
        scale = (weight * shape * y).sum(axis=1) / np.maximum(
            (weight * shape**2).sum(axis=1), 1e-300
        )
        middle = np.median(scale[use])
        scale, coefficients = scale / middle, coefficients * middle
        model = scale[:, None] * shape * middle
        variance = d.error**2 + (floor * model) ** 2
        reference = smooth_change(d, coefficients, good / variance)[0] if smooth else model
        z = np.abs(y - reference) / np.sqrt(variance)
        spread = 1.48 * np.nanmedian(np.where(good, z, np.nan), axis=1, keepdims=True)
        z /= np.maximum(spread, 1.0)  # a line that changes misses many samples, a spike only a few
        weight = good / variance * np.minimum(1, (HUBER / np.maximum(z, 1e-9)) ** 2)
        if np.max(np.abs(scale - previous)[use]) < 1e-7:
            break
    covariance = np.linalg.inv(scaled) * np.outer(unit, unit)
    return Solution(coefficients, covariance, scale, model, weight)


def _judge(d: Stack, fit: Solution, floor: float, use: np.ndarray):
    """Misfit per sample after any smooth change, and that change near 655 nm.

    The error of the latter includes its dependence on how flexible the smooth change is.
    """
    variance = d.error**2 + (floor * fit.model) ** 2
    model, fine, _ = smooth_change(d, fit.coefficients, fit.weight)
    a, covariance = smooth_change(d, fit.coefficients, fit.weight, JOIN_TERMS)[1:]
    z = np.abs(d.flux - model) / np.sqrt(variance)
    loss = np.where(z < HUBER, z**2, 2 * HUBER * z - HUBER**2) * d.good
    misfit = loss.sum(axis=1) / np.maximum(d.good.sum(axis=1) - SMOOTH_TERMS, 1)
    at_join = _band_basis(d, JOIN_WAVELENGTH, JOIN_TERMS)[0]
    value = a @ at_join
    curvature = value - fine @ _band_basis(d, JOIN_WAVELENGTH, SMOOTH_TERMS)[0]
    error = np.sqrt(np.einsum("k,tkl,l->t", at_join, covariance, at_join) + curvature**2)
    return misfit / max(np.median(misfit[use]), 1.0), value, error


def _faults(stacks, fits, floors, used) -> dict[int, str]:
    """Transits with an instrumental fault, and why."""
    reasons: dict[int, str] = {}
    join = {}
    for band, d in stacks.items():
        use = np.array([t in used for t in d.transit_id.tolist()])
        misfit, value, error = _judge(d, fits[band], floors[band], use)
        for t, m in zip(d.transit_id.tolist(), misfit, strict=True):
            if m > MISFIT_FACTOR:
                reasons[t] = f"no smooth change fits {band.upper()} (misfit {m:.0f} times typical)"
        with np.errstate(divide="ignore", invalid="ignore"):
            pairs = np.stack([np.log(value), error / value], axis=1)
        join[band] = dict(zip(d.transit_id.tolist(), pairs, strict=True))
    if len(join) == 2:
        both = [t for t in join["bp"] if t in join["rp"]]
        jump = np.array([join["bp"][t][0] - join["rp"][t][0] for t in both])
        error = np.array([np.hypot(join["bp"][t][1], join["rp"][t][1]) for t in both])
        fine = np.array([t in used and t not in reasons for t in both], bool) & np.isfinite(jump)
        if fine.sum() >= 5:
            jump = jump - np.median(jump[fine])
            spread = 1.4826 * np.median(np.abs(jump[fine]))
            limit = np.maximum(JOIN_SIGMA * np.hypot(spread, error), JOIN_MINIMUM)
            for t, j, big in zip(both, jump, ~(np.abs(jump) <= limit), strict=True):
                if big and t not in reasons:
                    size = (
                        f"{100 * abs(np.expm1(j)):.0f}%" if np.isfinite(j) else "an unknown amount"
                    )
                    reasons[t] = f"BP and RP disagree by {size} where they overlap"
    return reasons


def _why_unusable(s: BandSpectrum) -> str:
    if s.fault:
        return s.fault
    if not s.response.any():
        return f"DR4 has no {s.band.upper()} calibration for it"
    if s.dpac_masked.all():
        return f"DPAC masked every {s.band.upper()} sample"
    return f"fewer than {MIN_GOOD_SAMPLES} good samples in {s.band.upper()}"


def _floors(floor) -> dict[str, float]:
    if floor is None:
        return {b: measured()["floor"][b]["value"] for b in BANDS}
    return dict(floor) if isinstance(floor, dict) else dict.fromkeys(BANDS, float(floor))


def fit_steady(
    spectra: list[BandSpectrum],
    *,
    ratio: Ratio | None = None,
    weights: dict[int, float] | None = None,
    floor: dict[str, float] | float | None = None,
    source_id: int = 0,
) -> SteadySpectrum:
    """Fit the steady spectrum of one star to all of its transits.

    Parameters
    ----------
    spectra
        Transits from :func:`varixp.instrument.build_spectra`.
    ratio
        Known change of the spectrum, called as ``ratio(wavelength, time)``, for example
        ``RatioFit.ratio``. The steady spectrum is then the one that this change multiplies.
    weights
        Weight of each transit by transit id, one if absent. Zero leaves a transit out.
    floor
        Fractional error added in quadrature. By default the value measured in quiet stars.
    source_id
        Copied to the result.

    ``scales`` covers rejected transits too, so that they can be plotted. Covariances include the
    floor, and are raised by the reduced chi-square where that exceeds one.
    """
    floors = _floors(floor)
    weights = weights or {}
    counts = [(s, int(s.good.sum())) for s in spectra]
    few = {s.transit_id: _why_unusable(s) for s, n in counts if n < MIN_GOOD_SAMPLES}
    stacks = {}
    for band in BANDS:
        enough = [s for s, n in counts if s.band == band and n >= MIN_GOOD_SAMPLES]
        if enough:
            stacks[band] = stack(enough, ratio)
    faults: dict[int, str] = {}
    for _ in range(6):
        out = {**few, **faults}
        fits, used = {}, set()
        for band, d in stacks.items():
            prior = np.array(
                [0.0 if t in out else weights.get(t, 1.0) for t in d.transit_id.tolist()]
            )
            if not (prior > 0).any():
                raise ValueError(
                    f"No usable {band.upper()} transits: {'; '.join(set(out.values()))}"
                )
            fits[band] = solve(d, floors[band], prior)
            used |= set(d.transit_id[prior > 0].tolist())
        found = _faults(stacks, fits, floors, used)
        if found.keys() == faults.keys():
            break
        faults = found
    if not fits:
        raise ValueError("No transit has enough good samples to fit.")
    return SteadySpectrum(
        source_id=source_id,
        coefficients={b: f.coefficients for b, f in fits.items()},
        covariances={b: covariance_of(stacks[b], fits[b], floors[b], used) for b in fits},
        floor=floors,
        scales={
            b: dict(zip(stacks[b].transit_id.tolist(), f.scale.tolist(), strict=True))
            for b, f in fits.items()
        },
        rejected={**faults, **few},
        to_official={
            b: _to_official(stacks[b], f, used)
            for b, f in fits.items()
            if stacks[b].official is not None
        },
    )


def _to_official(d: Stack, fit: Solution, used: set[int]) -> np.ndarray:
    """Matrix from coefficients for the corrected response to those for the released one.

    It gives the coefficients that would best reproduce the same transits, with the same weights,
    through the released response.
    """
    use = np.array([t in used for t in d.transit_id.tolist()])
    w = fit.weight * (use * fit.scale**2)[:, None]
    normal = np.einsum("tip,ti,tiq->pq", d.official, w, d.official, optimize=True)
    right = np.einsum("tip,ti,tiq->pq", d.official, w, d.design, optimize=True)
    unit = 1 / np.sqrt(np.maximum(np.diag(normal), 1e-300))
    scaled = normal * np.outer(unit, unit) + RIDGE * np.eye(len(unit))
    return unit[:, None] * np.linalg.solve(scaled, right * unit[:, None])


def covariance_of(d: Stack, fit: Solution, floor: float, used: set[int]) -> np.ndarray:
    """Formal covariance, raised where the typical transit misfits by more than its errors."""
    use = np.array([t in used for t in d.transit_id.tolist()])
    variance = d.error**2 + (floor * fit.model) ** 2
    chi2 = np.where(d.good, (d.flux - fit.model) ** 2 / variance, 0).sum(axis=1)
    return fit.covariance * max(1.0, float(np.median((chi2 / d.good.sum(axis=1))[use])))
