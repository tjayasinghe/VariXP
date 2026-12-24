"""Light lost in eclipses and minima, or gained in outbursts, against wavelength."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import numpy as np
from scipy.optimize import minimize

from ..core import BandSpectrum, RatioFit, Spectrum, SteadySpectrum, gaia_days
from ..model.timebases import Eclipses
from .periodogram import brightness
from .spectra import default_wavelength

_LEVEL = np.linspace(400.0, 950.0, 56)  # nm, where the minima of the model are looked for


def model_extremes(fit: RatioFit, n: int = 2) -> tuple[list[float], bool]:
    """Phases (or times) of the ``n`` strongest minima, strongest first, and False.

    If the pattern does not repeat and rises further above the reference state than it falls
    below, as in an outburst, these are its maxima instead, and True.
    """
    x = moments(fit.timebasis, 401)
    periodic = fit.timebasis.periodic
    if periodic:
        x = x[:-1]
    level = fit.ratio(_LEVEL, fit.timebasis.time_of(x)).mean(axis=1)
    level = level - fit.reference_ratio(_LEVEL).mean()
    rises = not periodic and level.max() > -level.min()
    level = -level if rises else level
    ends = {"mode": "wrap"} if periodic else {"mode": "constant", "constant_values": np.inf}
    padded = np.pad(level, 1, **ends)
    lowest = (level <= padded[:-2]) & (level < padded[2:]) & (level < 0)
    found = np.flatnonzero(lowest)
    return [_middle(x, level, i) for i in found[np.argsort(level[found])][:n]], rises


def moments(timebasis, n: int) -> np.ndarray:
    """Where to look at a pattern: at the labelled times of states, else on an even grid."""
    return timebasis._time if hasattr(timebasis, "state") else timebasis.grid(n)


def _middle(x: np.ndarray, level: np.ndarray, i: int) -> float:
    """Middle of the flat stretch that ends at ``i``, as for a state that lasts."""
    first = i
    while first > 0 and level[first - 1] == level[i]:
        first -= 1
    return float(x[(first + i) // 2])


def _centres(fit: RatioFit) -> list[tuple[str, float, bool]]:
    """Name, phase or time, and whether the star is brighter then."""
    basis = fit.timebasis
    if hasattr(basis, "secondary_phase"):
        named = [("Primary eclipse", getattr(basis, "primary_phase", 0.0), False)]
        if basis.secondary_phase is not None:
            named.append(("Secondary eclipse", basis.secondary_phase, False))
        return named
    found, rises = model_extremes(fit)
    if basis.periodic:
        return [(f"Minimum at phase {round(x, 2) + 0.0:.2f}", x, False) for x in found]
    kind = "Maximum" if rises else "Minimum"
    return [(f"{kind} on {_date(x)}", x, rises) for x in found]


def _date(time: float) -> str:
    day = datetime(2010, 1, 1) + timedelta(days=float(time))  # times count from BJD 2455197.5
    return f"{day.day} {day:%b %Y}"


FAINTEST = 0.01  # least light in the reference state, relative to the steady spectrum


def depth_spectra(fit: RatioFit, centres=None) -> list[Spectrum]:
    """Fraction of light lost at each eclipse against wavelength, with 68% intervals.

    Depth is measured from the reference state of the time basis (outside eclipse). ``centres``
    are phases, or times if the fit is not periodic. By default they are the eclipses the time
    basis describes, otherwise the two deepest minima of the model. For an outburst they are its
    two highest maxima, and the unit is then "fraction gained".

    This is the light lost, not the spectrum of one star. A partial eclipse hides part of one star
    while the rest of it, and all of the other, still shine. Light from a third star makes
    eclipses shallower, by an amount that changes with wavelength.
    """
    if centres is None:
        named = _centres(fit)
    else:
        kind = "Phase" if fit.timebasis.periodic else "Day"
        named = [(f"{kind} {x:.2f}", float(x), False) for x in np.atleast_1d(centres)]
        if not fit.timebasis.periodic:
            gaia_days([x for _, x, _ in named])
    if not named:
        return []
    w = default_wavelength()
    times = fit.timebasis.time_of(np.array([x for _, x, _ in named]))
    reference = np.maximum(fit.reference_ratio(w), FAINTEST)
    depth = 1 - np.maximum(fit.ratio(w, times), 0) / reference  # there is no negative light
    reference = np.maximum(fit.reference_ratio(w, draws=True), FAINTEST)[:, None]
    draws = 1 - np.maximum(fit.ratio_draws(w, times), 0) / reference
    low, high = np.percentile(draws, [16, 84], axis=0)
    out = []
    for i, (label, x, gained) in enumerate(named):
        lost, unit = (depth[i], low[i], high[i]), "fraction"
        if gained:
            lost, unit = (-depth[i], -high[i], -low[i]), "fraction gained"
        out.append(Spectrum(w, *lost, unit, label, x, fit.verdict.supported))
    return out


DURATIONS = np.geomspace(0.02, 0.4, 16)  # full widths of an eclipse, in cycles
SECONDARY_PHASES = np.arange(0.02, 0.981, 0.01)
GAP = 1.2  # least distance between the two eclipses, in widths
JITTERS = np.geomspace(0.01, 0.5, 6)  # scatter beyond the errors, relative to that of the data
# How much better a pattern must fit than two eclipses half a cycle apart, in log probability.
# With these, the phases of 239 known binaries agree with Gaia's most often.
MARGINS = {"one eclipse": 3.0, "eccentric": 20.0}


def find_eclipses(
    spectra: list[BandSpectrum],
    steady: SteadySpectrum,
    period: float,
    epoch: float,
    duration: float | None = None,
    secondary_phase: float | None = None,
    fixed_epoch: bool = False,
) -> Eclipses:
    """The eclipses at a known period, from the brightness of all transits.

    ``epoch`` is near the middle of the primary eclipse, and is improved unless ``fixed_epoch``.
    What is not given is searched for: the duration, the secondary eclipse and its phase.
    """
    curve = _Brightness(*brightness(spectra, steady))
    return search_eclipses(curve, period, epoch, duration, secondary_phase, fixed_epoch)


class _Brightness:
    """A light curve that says how probable it is for a given pattern of eclipses."""

    def __init__(self, time: np.ndarray, value: np.ndarray, variance: np.ndarray):
        self.time, self.value, self.variance = time, value, variance
        self.scatter = np.std(value)

    def chance(self, basis: Eclipses, jitter: float) -> float:
        """Log probability of the data, whatever the depths."""
        design = np.column_stack([np.ones(len(self.time)), basis.design(self.time)])
        weight = 1 / (self.variance + (jitter * self.scatter) ** 2)
        size = self.scatter * np.r_[10.0, 3 * basis.prior_scale()]
        normal = design.T @ (design * weight[:, None]) + np.diag(size**-2.0)
        rest = self.value - np.median(self.value)
        right = design.T @ (weight * rest)
        volume = np.linalg.slogdet(normal)[1] + 2 * np.log(size).sum()
        fit = right @ np.linalg.solve(normal, right) - weight @ rest**2
        return 0.5 * (fit - volume + np.log(weight).sum())


def search_eclipses(
    curve: _Brightness,
    period: float,
    epoch: float,
    duration: float | None = None,
    secondary_phase: float | None = None,
    fixed_epoch: bool = False,
) -> Eclipses:
    """The most probable eclipses. See :func:`find_eclipses`."""
    widths = DURATIONS if duration is None else [duration]
    shifts = [0.0] if fixed_epoch else np.linspace(-0.1, 0.1, 21)

    def best(options: list[Eclipses], free: bool = False) -> tuple[float, Eclipses]:
        """The most probable of these patterns, once the leading ones are at their peaks."""
        chances = np.max([[curve.chance(b, j) for b in options] for j in JITTERS[1::2]], axis=0)
        top = [options[k] for k in np.argsort(chances)[::-1][:6]]
        return max((polish(basis, free) for basis in top), key=lambda found: found[0])

    def polish(start: Eclipses, free: bool) -> tuple[float, Eclipses]:
        """Improve the epoch, the duration, the jitter and, if ``free``, the secondary phase."""
        moves = np.array([not fixed_epoch, duration is None, True, free])
        phase = start.secondary_phase
        first = np.array([0.0, np.log(start.duration), np.log(0.05), phase if free else 0.0])
        steps = np.array([0.1 * start.duration, 0.15, 1.0, 0.2 * start.duration])[moves]

        def pattern(x: np.ndarray) -> tuple[Eclipses | None, float]:
            full = first.copy()
            full[moves] = x
            width, jitter = np.exp(full[1:3])
            width = width if duration is None else duration
            second = full[3] if free else phase
            apart = not free or GAP * width < second < 1 - GAP * width
            if not (0.8 * min(widths) <= width < 0.45 and apart):
                return None, jitter
            if not JITTERS[0] <= jitter <= JITTERS[-1]:
                return None, jitter
            changed = {"epoch": float(start.epoch + full[0] * period), "duration": float(width)}
            return replace(start, **changed, secondary_phase=second), jitter

        def cost(x: np.ndarray) -> float:
            basis, jitter = pattern(x)
            return 1e9 if basis is None else -curve.chance(basis, jitter)

        x = first[moves]
        for _ in range(3):  # from a fresh simplex, as the last may have collapsed
            simplex = np.vstack([x, x + np.diag(steps)])
            options = {"initial_simplex": simplex, "xatol": 1e-4, "fatol": 0.05, "maxiter": 250}
            x = minimize(cost, x, method="Nelder-Mead", options=options).x
        return -cost(x), pattern(x)[0] or start

    def near(phase: float | None) -> list[Eclipses]:
        return [
            Eclipses(period, float(epoch + shift * period), float(width), phase)
            for shift in shifts
            for width in widths
        ]

    if secondary_phase is not None:
        return best(near(secondary_phase % 1))[1]
    circular, single = best(near(0.5)), best(near(None))
    eccentric = [
        replace(basis, duration=float(width), secondary_phase=float(phase))
        for basis in (circular[1], single[1])
        for width in widths[::2]
        for phase in SECONDARY_PHASES
        if GAP * width < phase < 1 - GAP * width
    ]
    found = [circular, (single[0] - MARGINS["one eclipse"], single[1])]
    if eccentric:
        value, basis = best(eccentric, free=True)
        found.append((value - MARGINS["eccentric"], basis))
    return max(found, key=lambda one: one[0])[1]
