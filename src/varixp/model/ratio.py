"""Fit the ratio of the changing spectrum to the steady one.

    y = s * A h0 [1 + H(t) r S(wavelength)^T] + noise

BP and RP share one brightness scale ``s`` per transit, so a change of colour cannot hide in two
separate scales.

What is and is not determined
-----------------------------
``s`` can absorb any change that is equal at all wavelengths. Colour change is therefore measured
directly, but the total depth of an eclipse is only the part of the brightness that repeats with
the time pattern. The width of the distribution of ``s`` is estimated from the data. Without an
``anchor``, brightness comes from XP itself, whose flux scale varies by about a percent between
transits. With one, it comes from Gaia's G photometry.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np

from ..core import (
    WAVELENGTH_RANGE,
    BandSpectrum,
    RatioFit,
    SteadySpectrum,
    TimeBasis,
    visit_labels,
    wavelength_basis,
)
from .nulls import judge
from .reduction import Reduced, reduce_transits, unit_ratio
from .select import (
    BRIGHTNESS_TAU,
    CAUCHY,
    CONSTANT_TAU,
    HARMONIC_CHOICES,
    N_WAVELENGTH_CHOICES,
    TAU_CHOICES,
    Search,
    choose_brightness_harmonics,
    colour_directions,
    excess_scatter,
)
from .sharp import SHARP_SIGMA, sharpest_misfit

CHOICE_SPREAD = 1.1  # choosing settings from the same data adds error (measured: 1.11 +- 0.04)
SLOPE_TAU = 0.3  # prior width of the colour slope, wide enough not to shrink it
REJECT_SIGMA = 5.0
REJECT_CHANGE = 0.03  # smallest colour error worth rejecting
MAX_REJECTED = 0.1  # above this fraction the model is at fault, not the transits
NEIGHBOURS = 4
CLOSE = 0.15  # neighbours are closer than this fraction of the largest pattern distance
MIN_TRANSITS = 8
BP_SEAM, RP_SEAM = 636.0, 645.0  # nm, where BP ends and RP begins, both hard to calibrate
MISSED = 0.3  # brightness error of the time pattern, as a fraction, that deserves a warning
ALONE = 0.9  # share of the information on some term above which a visit cannot be left out
LARGE_CORRECTION = 0.1  # colour error of the input steady spectrum that deserves a warning


def fit_ratio(
    spectra: list[BandSpectrum],
    steady: SteadySpectrum,
    timebasis: TimeBasis,
    *,
    n_wavelength: int | str = "auto",
    tau: float | str = "auto",
    anchor: Mapping[int, tuple[float, float]] | None = None,
    n_draws: int = 200,
    n_null: int = 99,
    seed: int = 0,
) -> RatioFit:
    """Fit how the spectrum changes with ``timebasis`` and judge whether its colour changes.

    Parameters
    ----------
    spectra, steady
        Transits and their steady spectrum. Only transits seen by both photometers are used.
    n_wavelength, tau
        Number of smooth wavelength terms, and prior width of the colour coefficients. ``"auto"``
        chooses them by predicting visits left out of the fit. The chosen width then limits only
        the departure from a straight slope, because the width that predicts best also shrinks
        the slope. A width that you give applies to every colour coefficient.
    anchor
        ``{transit_id: (relative G flux, error)}``. Sets the brightness of those transits from G
        photometry instead of XP. Any constant factor is allowed.
    n_draws, n_null, seed
        Resampled fits for intervals, shuffles for the null test, and the random seed.

    Returns
    -------
    RatioFit
        Its ``steady`` is the input spectrum corrected so that the ratio is one when the time
        pattern is zero: the phase average for :class:`Periodic`, the light outside eclipse for
        :class:`Eclipses`. If no colour change is supported and the settings are automatic, the
        fit has a colour slope with a wide prior, so that its intervals work as upper limits.
        ``scale`` compares XP with the model. A large value alone never rejects a transit.
    """
    if n_wavelength != "auto" and not int(n_wavelength) >= 1:
        raise ValueError(f'n_wavelength must be "auto" or at least 1, not {n_wavelength}.')
    if tau != "auto" and not 0 < tau < np.inf:
        raise ValueError(f'tau must be "auto" or a positive number, not {tau}.')
    terms = N_WAVELENGTH_CHOICES if n_wavelength == "auto" else (max(2, int(n_wavelength)),)
    taus = TAU_CHOICES if tau == "auto" else (float(tau),)
    reduced = reduce_transits(spectra, steady, terms)
    if len(reduced.time) < MIN_TRANSITS:
        raise ValueError(
            f"only {len(reduced.time)} usable transits; at least {MIN_TRANSITS} are needed"
        )
    bases = _candidates(timebasis, reduced.time)
    if not np.any(np.ptp(bases[0].design(reduced.time), axis=0) > 1e-6):
        raise ValueError(
            f"This pattern does not change between the {len(reduced.time)} transits, which lie "
            f"between day {reduced.time.min():.1f} and {reduced.time.max():.1f}."
        )
    search = Search.build(reduced, bases, terms, taus)
    choice = search.best()
    verdict = judge(search, choice, n_null=n_null, seed=seed)

    brightness = _Measured.build(reduced, terms[0], anchor).brightness
    index = choose_brightness_harmonics(brightness, reduced.time, bases)
    basis = bases[max(index, choice.design) if verdict.supported else index]
    k = choice.n_wavelength if verdict.supported else 2
    k = k if n_wavelength == "auto" else int(n_wavelength)
    slope_tau = SLOPE_TAU if tau == "auto" else float(tau)
    if tau == "auto":
        tau = choice.tau if verdict.supported else SLOPE_TAU
    if anchor is None:
        verdict.warnings.append("Total depth relies on XP brightness: no G-band anchor was given.")

    scale_factor, correction = 1.0, np.zeros(k)
    for _ in range(3):
        reduced = reduce_transits(spectra, steady, (k,))
        data = _Measured.build(reduced, k, anchor)
        solution, rejected = _solve_and_reject(data, basis, float(tau), slope_tau)
        constant = solution.theta[0]
        steady = _shift_steady(steady, spectra, constant)
        scale_factor *= 1 + constant @ reduced.g_band[k]
        correction += constant
    tilt = np.ptp(wavelength_basis([400.0, 550.0, 700.0, 950.0], k) @ correction)
    if tilt > LARGE_CORRECTION:
        verdict.warnings.append(
            f"The input steady spectrum was wrong by {100 * tilt:.0f}% in colour: check it."
        )
    steady = replace(
        steady,
        scales={
            band: {t: s / scale_factor for t, s in values.items()}
            for band, values in steady.scales.items()
        },
    )
    if hasattr(basis, "settle"):
        basis = basis.settle(
            lambda t: basis.design(t) @ solution.theta[1:] @ data.g_band  # without the constant
        )
    draws = solution.draws(n_draws, np.random.default_rng(seed))
    if len(terms) > 1 or len(taus) > 1 or len(bases) > 1:
        best = solution.theta.ravel()
        draws = best + CHOICE_SPREAD * (draws - best)
    p = 1 + basis.n_terms
    table = _transit_table(reduced, data, solution, rejected)
    fit = RatioFit(
        source_id=steady.source_id,
        steady=steady,
        timebasis=basis,
        coefficients=solution.theta[1:],
        covariance=np.linalg.inv(solution.N)[k:, k:],
        draws=draws.reshape(n_draws, p, k)[:, 1:],
        tau=float(tau),
        verdict=verdict,
        **table,
    )
    for part in getattr(basis, "unseen", lambda time: [])(reduced.time):
        verdict.warnings.append(f"No transit falls in {part}, so nothing is known about it.")
    missed = _missed_visits(data, solution, rejected)
    if missed:
        advice = {
            "smooth": "try a shorter timescale, Template or States",
            "states": "check the states of those times",
        }.get(basis.name, "check the period and the epoch, or try Smooth")
        verdict.warnings.append(
            f"The time pattern misses the brightness of {missed} visit{'s' * (missed > 1)} by over "
            f"{100 * MISSED:.0f}%: {advice}."
        )
    size, band, near = sharpest_misfit(spectra, fit)
    verdict.sharp = size > SHARP_SIGMA
    if verdict.sharp:
        seam = near > BP_SEAM if band == "bp" else near < RP_SEAM
        advice = (
            "BP and RP meet there, where the calibration is weakest, so it may not be the star."
            if seam
            else "Look at `result.local_spectra()`."
        )
        verdict.warnings.append(
            f"{band.upper()} also changes near {near:.0f} nm in a way that is not smooth "
            f"({size:.0f} times the errors). {advice}"
        )
    return fit


def _missed_visits(data: _Measured, solution: _Solution, rejected) -> int:
    """Visits whose measured brightness is far from the model in every accepted transit."""
    model = (unit_ratio(data.k) + solution.X @ solution.theta) @ data.g_band
    off = np.abs(np.log(np.maximum(data.brightness, 1e-3) / np.maximum(model, 1e-3)))
    off[list(rejected)] = np.nan
    labels = solution.visits
    smallest = [np.nanmin(off[labels == v]) for v in np.unique(labels[np.isfinite(off)])]
    return int(np.sum(np.array(smallest) > np.log1p(MISSED)))


def _candidates(timebasis: TimeBasis, time: np.ndarray) -> list[TimeBasis]:
    """The time patterns to choose between, simplest first."""
    if hasattr(timebasis, "bind"):
        timebasis = timebasis.bind(time)
    if getattr(timebasis, "days", None) == "auto":
        return timebasis.choices(len(np.unique(visit_labels(time))))
    if getattr(timebasis, "harmonics", None) != "auto":
        return [timebasis]
    limit = len(np.unique(visit_labels(time))) / 2
    allowed = [h for h in HARMONIC_CHOICES if h == 1 or 2 * h + 1 <= limit]
    return [timebasis.with_harmonics(h) for h in allowed]


@dataclass(eq=False)
class _Measured:
    """Free wavelength coefficients of each transit, ``a = s (g + r^T H)``, and their noise."""

    a: np.ndarray  # (n, K)
    noise: np.ndarray  # (n, K, K)
    g_band: np.ndarray  # (K,)
    brightness: np.ndarray  # (n,) G-band flux relative to the steady spectrum
    time: np.ndarray
    k: int

    @classmethod
    def build(cls, reduced: Reduced, k: int, anchor) -> _Measured:
        noise = np.linalg.pinv(reduced.P[k], rcond=1e-10, hermitian=True)
        a = np.einsum("nkl,nl->nk", noise, reduced.b[k])
        brightness = a @ reduced.g_band[k]
        factor = _anchor_factor(reduced.transit_id, brightness, anchor)
        return cls(
            a * factor[:, None],
            noise * factor[:, None, None] ** 2,
            reduced.g_band[k],
            brightness * factor,
            reduced.time,
            k,
        )


def _anchor_factor(transit_id, brightness, anchor) -> np.ndarray:
    """Factor per transit that moves XP brightness to G brightness, weighted by their errors."""
    factor = np.ones(len(transit_id))
    if not anchor:
        return factor
    pairs = np.array([anchor.get(int(t), (np.nan, np.nan)) for t in transit_id], float)
    flux, error = pairs.T
    ok = np.isfinite(flux) & (flux > 0) & np.isfinite(error) & (brightness > 0)
    if ok.sum() < 3:
        raise ValueError("the anchor covers fewer than 3 usable transits")
    offset = np.log(flux[ok] / brightness[ok])
    offset -= np.median(offset)
    relative = error[ok] / flux[ok]
    xp_variance = max((1.48 * np.median(np.abs(offset))) ** 2 - np.median(relative**2), 1e-6)
    factor[ok] = np.exp(offset * xp_variance / (xp_variance + relative**2))
    return factor


@dataclass(eq=False)
class _Solution:
    """A fit of all transits with the constant in row 0 of ``theta``."""

    theta: np.ndarray  # (1 + n_terms, K)
    N: np.ndarray  # normal matrix including the prior
    prior: np.ndarray  # its prior part
    X: np.ndarray  # (n, 1 + n_terms)
    weight: np.ndarray  # (n,)
    precision: np.ndarray  # (n, K, K)
    target: np.ndarray  # (n, K)
    colour_error: np.ndarray  # (n, K) measured minus model, at the best scale
    colour_sigma: np.ndarray  # (n,) its size in sigma
    visits: np.ndarray  # (n,)

    def draws(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """``(n, size)`` plausible fits, from leaving out one whole visit at a time.

        Each draw adds the change caused by every visit with a random sign and size. This keeps
        correlated errors within a visit together and stays reliable when a few visits hold most
        of the transits. Random prior centres add the uncertainty the prior would otherwise hide.

        A visit that alone determines a term, such as the only one inside a dip, cannot be left
        out. Its error is drawn from its own noise, raised to the scatter of the other visits.
        """
        theta = self.theta.ravel()
        half = np.linalg.inv(np.linalg.cholesky(self.N))
        change, alone, spread, rank = [], [], 0.0, 0
        for v in np.unique(self.visits[self.weight > 0]):
            m = self.visits == v
            normal = self._normal(m)
            score = self._right(m) - normal @ theta
            if np.linalg.eigvalsh(half @ normal @ half.T)[-1] > ALONE:
                alone.append(normal)
                continue
            change.append(np.linalg.solve(self.N - normal, score))
            value, vector = np.linalg.eigh(normal)
            known = value > 1e-6 * value[-1]
            spread += float(np.sum((vector[:, known].T @ score) ** 2 / value[known]))
            rank += int(known.sum())
        change = np.array(change).reshape(-1, len(theta))
        root = np.linalg.solve(self.N, np.linalg.cholesky(self.prior))
        noise = rng.standard_normal((n, len(change))) @ change
        out = theta + noise + rng.standard_normal((n, len(theta))) @ root.T
        raised = max(1.0, spread / max(rank, 1))
        for normal in alone:
            value, vector = np.linalg.eigh(normal)
            own = vector * np.sqrt(np.maximum(value, 0) * raised)
            out += np.linalg.solve(self.N, own @ rng.standard_normal((len(theta), n))).T
        return out

    def _normal(self, m) -> np.ndarray:
        return _normal(self.X[m], self.weight[m], self.precision[m])

    def _right(self, m) -> np.ndarray:
        return _right(self.X[m], self.weight[m], self.precision[m], self.target[m])


def _normal(X, w, C) -> np.ndarray:
    p, k = X.shape[1], C.shape[1]
    XX = (X[:, :, None] * X[:, None, :]).reshape(len(X), -1) * w[:, None]
    N = (XX.T @ C.reshape(len(X), -1)).reshape(p, p, k, k)
    return N.transpose(0, 2, 1, 3).reshape(p * k, p * k)


def _right(X, w, C, d) -> np.ndarray:
    return ((X * w[:, None]).T @ np.einsum("nkl,nl->nk", C, d)).ravel()


def _prior_precision(k: int, scale: np.ndarray, tau: float, slope_tau: float) -> np.ndarray:
    """A colour slope has width ``slope_tau`` and all other colour has width ``tau``.

    Grey change is wide, so that neither can shrink depths.
    """
    g, B = unit_ratio(k), colour_directions(k)
    grey, colour = np.outer(g, g) / (g @ g) ** 2, B @ B.T
    constant = (grey + colour) / CONSTANT_TAU**2
    change = grey / BRIGHTNESS_TAU**2
    if k > 1:
        nm = np.geomspace(*WAVELENGTH_RANGE, 50)
        straight = wavelength_basis(nm, 2)[:, 1]
        slope = np.linalg.lstsq(wavelength_basis(nm, k), straight, rcond=None)[0]
        slope = B @ (B.T @ slope)
        along = np.outer(slope, slope) / (slope @ slope)
        change = change + along / slope_tau**2 + (colour - along) / tau**2
    blocks = [constant, *(change / s**2 for s in scale)]
    out = np.zeros((len(blocks) * k,) * 2)
    for i, block in enumerate(blocks):
        out[i * k : (i + 1) * k, i * k : (i + 1) * k] = block
    return out


def _solve(
    data: _Measured, basis: TimeBasis, tau: float, slope_tau: float, use: np.ndarray
) -> _Solution:
    """Solve for the ratio, with brightness and colour of each transit as separate measurements.

    Brightness is the measured one, with a scatter ``grey``. Colour is compared at the brightness
    of the model from the previous round. It must not be compared at a free scale: a model of zero
    flux then has no colour error, and poorly fitting colours pull the whole fit towards zero.
    The widths of the brightness and colour scatter are re-estimated from the residuals.
    """
    g, B, k = unit_ratio(data.k), colour_directions(data.k), data.k
    X = np.column_stack([np.ones(len(data.time)), basis.design(data.time)])
    # In an outburst both brightness and colour change by more than in any ordinary star.
    reach = max(1.0, np.abs(data.brightness[use] - 1).max() / BRIGHTNESS_TAU)
    prior = _prior_precision(k, reach * basis.prior_scale(), tau, slope_tau)
    measured = np.where(np.abs(data.brightness) > 0.01, data.brightness, 0.01)
    shape = data.a / measured[:, None]
    shape_noise = data.noise / measured[:, None, None] ** 2
    brightness_noise = np.einsum("k,nkl,l->n", data.g_band, data.noise, data.g_band)
    along = np.outer(data.g_band, data.g_band)
    expected = np.ones(len(X))
    grey, colour = 0.03, 1e-5 * np.eye(k)
    weight = use.astype(float)
    dof = min(X.shape[1], use.sum() / 2)
    for _ in range(8):
        inverse = np.linalg.inv(B.T @ (shape_noise + colour) @ B)
        by_colour = B @ inverse @ B.T
        by_brightness = 1 / (brightness_noise + (grey * expected) ** 2)
        precision = by_brightness[:, None, None] * along
        precision = precision + by_colour / expected[:, None, None] ** 2
        tint = expected[:, None] * (shape @ B) @ B.T
        target = tint + np.outer(data.brightness - tint @ data.g_band, g) - g
        N = _normal(X, weight, precision) + prior
        theta = np.linalg.solve(N, _right(X, weight, precision, target)).reshape(-1, k)
        mu = g + X @ theta
        expected = np.maximum(mu @ data.g_band, 0.05)
        error = shape * expected[:, None] - mu
        chi2 = np.einsum("nk,nkl,nl->n", error, by_colour, error) / expected**2
        inflate = np.sqrt(use.sum() / (use.sum() - dof))
        off = np.abs(np.log(np.maximum(data.brightness / expected, 1e-3)))
        grey = max(1.48 * np.median(off[use]) * inflate, 0.002)
        if k > 1:
            relative = error / expected[:, None]
            colour = excess_scatter(relative[use], shape_noise[use], dof)
        total = np.einsum("nk,nkl,nl->n", target - X @ theta, precision, target - X @ theta)
        weight = use / (1 + total / k / CAUCHY**2)
    return _Solution(
        theta, N, prior, X, weight, precision, target, error, np.sqrt(chi2), visit_labels(data.time)
    )


def _solve_and_reject(data: _Measured, basis: TimeBasis, tau: float, slope_tau: float):
    """Fit, set aside transits whose colour disagrees, and fit again. Returns the reasons too."""
    n = len(data.time)
    solution = _solve(data, basis, tau, slope_tau, np.ones(n, bool))
    if data.k == 1:
        return solution, {}
    reasons = _disagreeing(solution, basis, data.k)
    if len(reasons) > MAX_REJECTED * n:
        return solution, {}
    if reasons:
        use = np.ones(n, bool)
        use[list(reasons)] = False
        solution = _solve(data, basis, tau, slope_tau, use)
    return solution, reasons


def _disagreeing(solution: _Solution, basis: TimeBasis, k: int) -> dict[int, str]:
    """Transits whose colour is far from the model while others at the same phase agree with it.

    When a neighbour shows the same difference, or no neighbour exists, the change may be real
    and the transit is kept.
    """
    error = solution.colour_error @ wavelength_basis(np.geomspace(400, 950, 30), k).T
    size = np.sqrt(np.mean(error**2, axis=1))
    far = (
        (size > REJECT_SIGMA * 1.48 * np.median(size))
        & (size > REJECT_CHANGE)
        & (solution.colour_sigma > REJECT_SIGMA)
    )
    pattern = solution.X[:, 1:] * basis.prior_scale()
    distance = np.linalg.norm(pattern[:, None] - pattern[None], axis=2)
    np.fill_diagonal(distance, np.inf)
    limit = CLOSE * distance[np.isfinite(distance)].max()
    reasons = {}
    for i in np.flatnonzero(far):
        near = np.argsort(distance[i])[:NEIGHBOURS]
        near = near[distance[i, near] <= limit]
        same = error[near] @ error[i] > 0.5 * size[i] ** 2 * error.shape[1]
        if len(near) and not same.any():
            blue = error[i, 0] - error[i, -1]
            side = "bluer" if blue > 0 else "redder"
            reasons[int(i)] = (
                f"{100 * abs(blue):.0f}% {side} than the model, "
                "unlike other transits at a similar phase or time"
            )
    return reasons


def _shift_steady(steady: SteadySpectrum, spectra, constant: np.ndarray) -> SteadySpectrum:
    """Multiply the steady spectrum by ``1 + constant . S(wavelength)``."""
    coefficients = {}
    for band, c in steady.coefficients.items():
        some = [s for s in spectra if s.band == band][:8]
        D = np.concatenate([s.basis for s in some])
        change = np.concatenate(
            [
                (s.basis @ c) * (wavelength_basis(s.u_wavelength, len(constant)) @ constant)
                for s in some
            ]
        )
        coefficients[band] = c + np.linalg.lstsq(D, change, rcond=1e-6)[0]
    return replace(steady, coefficients=coefficients)


def _transit_table(reduced: Reduced, data: _Measured, solution: _Solution, rejected) -> dict:
    """Per-transit columns of the result, in time order, including transits never fitted."""
    mu = unit_ratio(data.k) + solution.X @ solution.theta
    b, P = reduced.b[data.k], reduced.P[data.k]
    scale = np.einsum("nk,nk->n", mu, b) / np.einsum("nk,nkl,nl->n", mu, P, mu)
    rows = [
        (t, int(tid), s, i not in rejected, rejected.get(i, ""))
        for i, (tid, t, s) in enumerate(zip(reduced.transit_id, reduced.time, scale, strict=True))
    ]
    rows += [(t, tid, np.nan, False, why) for tid, (t, why) in reduced.dropped.items()]
    time, transit_id, scale, used, reason = zip(*sorted(rows), strict=True)
    return {
        "time": np.array(time),
        "transit_id": np.array(transit_id, np.int64),
        "scale": np.array(scale),
        "used": np.array(used),
        "reason": list(reason),
    }
