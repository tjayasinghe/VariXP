"""Search for periods in brightness and in colour."""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np

from ..core import BandSpectrum, Periodogram, SteadySpectrum, visit_labels
from ..model.reduction import Reduced, reduce_transits
from ..model.timebases import Periodic

MAXIMUM_FREQUENCY = 12.0  # 1/day, default upper end
OVERSAMPLING = 5  # grid points per 1/baseline
N_SHUFFLES = 40
THREADS = min(4, os.cpu_count() or 1)  # more are no faster
SPIN_FREQUENCY = 3.9974  # 1/day, one turn of the satellite in 6.004 h
PRECESSION_DAYS = 62.97
BRIGHTNESS_FLOOR = 0.005  # repeatability of a quiet star, in ln flux
COLOUR_FLOOR = 0.006  # the same for the colour slope
_CHUNK = 4096
REFINE_HARMONICS = 8
WIDEST_DRIFT = 300.0  # cycles over the baseline that a search for the digits left out may cover
NEARBY = 0.05  # largest change of a period whose digits are sufficient, as a fraction
CLEARLY_BETTER = 12.0  # in log likelihood, before a period counts as too coarse


def _series(spectra: list[BandSpectrum], steady: SteadySpectrum):
    """Time, and ``(value, variance)`` of ln brightness and of colour slope, for each transit."""
    return series_of(reduce_transits(spectra, steady, [2]))


def series_of(r: Reduced):
    """As :func:`_series`, for transits reduced with two wavelength terms.

    Brightness is taken at the wavelength where its error is independent of the slope.
    """
    covariance = np.linalg.inv(r.P[2])
    level, slope = np.einsum("nij,nj->ni", covariance, r.b[2]).T
    pivot = -np.median(covariance[:, 0, 1] / covariance[:, 1, 1])
    variance = np.einsum("i,nij,j->n", [1, pivot], covariance, [1, pivot])
    level = level + pivot * slope
    good = level > 0
    level, slope, variance = level[good], slope[good], variance[good]
    brightness = np.log(level), variance / level**2 + BRIGHTNESS_FLOOR**2
    colour = slope / level, covariance[good, 1, 1] / level**2 + COLOUR_FLOOR**2
    return r.time[good], brightness, colour


def brightness(spectra: list[BandSpectrum], steady: SteadySpectrum):
    """Time of each transit, relative flux of the whole spectrum, and its variance."""
    time, (value, variance), _ = _series(spectra, steady)
    flux = np.exp(value)
    return time, flux, variance * flux**2


class Series:
    """Weighted data for the least-squares periodogram with a free mean."""

    def __init__(self, value: np.ndarray, variance: np.ndarray):
        self.weight = (1 / variance) / np.sum(1 / variance)
        self.scale = np.sum(1 / variance)
        self.value = value - self.weight @ value
        self.chi2 = self.scale * (self.weight @ self.value**2)


def scan(time: np.ndarray, frequency: np.ndarray, series: list[Series]) -> np.ndarray:
    """Drop in chi-squared from adding a sine wave: ``(n_series, n_frequency)``, regular grid."""
    weight = np.array([s.weight for s in series], np.float32).T
    both = np.hstack([weight, weight * np.array([s.value for s in series], np.float32).T])
    scale = np.array([s.scale for s in series])
    k = len(series)
    out = np.empty((k, len(frequency)))
    n = min(_CHUNK, len(frequency))
    step = frequency[1] - frequency[0]
    wave = np.exp(2j * np.pi * np.outer(step * np.arange(n), time)).astype(np.complex64)
    for start in range(0, len(frequency), n):
        first = np.exp(2j * np.pi * frequency[start] * time).astype(np.complex64)
        turned = wave[: len(frequency) - start] * first
        cos, sin = turned.real.copy(), turned.imag.copy()
        c, yc = np.split(cos @ both, [k], axis=1)
        s, ys = np.split(sin @ both, [k], axis=1)
        cc = (cos * cos) @ weight
        ss = 1 - cc - s * s
        cc -= c * c
        cs = (cos * sin) @ weight - c * s
        det = np.maximum(cc * ss - cs * cs, 1e-5)
        drop = scale * (ss * yc**2 + cc * ys**2 - 2 * cs * yc * ys) / det
        out[:, start : start + n] = drop.T
    return out


def _window(time: np.ndarray, frequency: np.ndarray) -> np.ndarray:
    out = np.empty(len(frequency))
    for start in range(0, len(frequency), _CHUNK):
        f = frequency[start : start + _CHUNK]
        out[start : start + _CHUNK] = np.abs(np.exp(2j * np.pi * np.outer(f, time)).mean(axis=1))
    return out**2


def search_grid(time, minimum_frequency=None, maximum_frequency=None) -> np.ndarray:
    """Every frequency (1/day) to try, five per resolution element."""
    baseline = np.ptp(time)
    lo = 1 / baseline if minimum_frequency is None else float(minimum_frequency)
    hi = MAXIMUM_FREQUENCY if maximum_frequency is None else float(maximum_frequency)
    if not 0 < lo < hi:
        raise ValueError("frequencies must satisfy 0 < minimum < maximum")
    step = 1 / (OVERSAMPLING * baseline)
    return np.arange(lo, hi + step, step)


def _refine(time, frequency: float, step: float, series: list[Series], lowest: float) -> float:
    fine = frequency + step * np.linspace(-1, 1, 81)
    fine = fine[fine >= lowest]
    return float(fine[scan(time, fine, series).sum(axis=0).argmax()])


class Shuffled:
    """The highest peaks after exchanging the dates of whole visits, hours between transits kept.

    A wave at a transit is its value at the start of the visit times its value at the delay since
    then. The sums over each visit are therefore made once and serve every shuffle.
    """

    def __init__(self, time: np.ndarray, frequency: np.ndarray):
        visit = visit_labels(time)
        self.n_visits = int(visit.max()) + 1
        self.order = np.argsort(visit, kind="stable")
        self.first = np.flatnonzero(np.diff(visit[self.order], prepend=-1))
        self.start = np.array([time[visit == v].min() for v in range(self.n_visits)])
        self.delay = (time - self.start[visit])[self.order]
        self.frequency = frequency
        rng = np.random.default_rng(0)
        self.shuffles = [rng.permutation(self.n_visits) for _ in range(N_SHUFFLES)]

    def peaks(self, series: list[Series]) -> np.ndarray:
        """Highest drop in chi-squared of each series and of their sum: ``(n_shuffles, k + 1)``."""
        chunks = [self.frequency[i : i + _CHUNK] for i in range(0, len(self.frequency), _CHUNK)]
        with ThreadPoolExecutor(THREADS) as pool:
            return np.max(list(pool.map(lambda f: self._peaks(series, f), chunks)), axis=0)

    def _peaks(self, series, frequency) -> np.ndarray:
        def waves(times):
            return np.exp(2j * np.pi * np.outer(times, frequency)).astype(np.complex64)

        def per_visit(wave, weight):
            return np.add.reduceat(wave * weight.astype(np.float32)[:, None], self.first, axis=0)

        delay, start = waves(self.delay), waves(self.start)
        twice, start_twice = delay * delay, start * start
        sums = []
        for s in series:
            weight, value = s.weight[self.order], s.value[self.order]
            one, two = per_visit(delay, weight), per_visit(twice, weight)
            sums.append((one, per_visit(delay, weight * value), two))
        out = np.empty((len(self.shuffles), len(series) + 1))
        for i, shuffle in enumerate(self.shuffles):
            at, at_twice, total = start[shuffle], start_twice[shuffle], 0.0
            for k, (s, (one, value, two)) in enumerate(zip(series, sums, strict=True)):
                wave, y = (np.einsum("vf,vf->f", part, at) for part in (one, value))
                double = np.einsum("vf,vf->f", two, at_twice)
                cc = (1 + double.real) / 2 - wave.real**2
                ss = (1 - double.real) / 2 - wave.imag**2
                cs = double.imag / 2 - wave.real * wave.imag
                det = np.maximum(cc * ss - cs * cs, 1e-5)
                drop = ss * y.real**2 + cc * y.imag**2 - 2 * cs * y.real * y.imag
                drop = s.scale * drop / det
                out[i, k] = drop.max()
                total = total + drop
            out[i, -1] = total.max()
        return out


class Chance(NamedTuple):
    """How high the highest peak gets if visits hold no common period.

    A Gumbel law fitted to the highest peaks of shuffled data extends the estimate below one over
    the number of shuffles. Peaks are fractions of the variance.
    """

    centre: float
    scale: float
    freedom: int

    @classmethod
    def fit(cls, peaks: np.ndarray, n_visits: int, n_series: int) -> Chance:
        freedom = max(n_visits - 3 * n_series, 2)
        strength = cls._strength(peaks, freedom)
        scale = max(np.std(strength, ddof=1) * np.sqrt(6) / np.pi, 1e-9)
        return cls(float(strength.mean() - np.euler_gamma * scale), float(scale), freedom)

    @staticmethod
    def _strength(fraction, freedom):
        return -0.5 * freedom * np.log1p(-np.minimum(fraction, 1 - 1e-12))

    def false_alarm(self, fraction: float) -> float:
        """Chance of a peak as high as this."""
        strength = self._strength(fraction, self.freedom)
        return float(-np.expm1(-np.exp(-(strength - self.centre) / self.scale)))

    def needed(self, false_alarm: float) -> float:
        """Height of the peak that has this chance."""
        strength = self.centre - self.scale * np.log(-np.log1p(-false_alarm))
        return float(-np.expm1(-2 * strength / self.freedom))


def _peak_near(frequency, power, target: float, width: float) -> tuple[float, float]:
    near = np.flatnonzero(np.abs(frequency - target) <= width)
    if len(near) == 0:
        return target, 0.0
    best = near[power[near].argmax()]
    return float(frequency[best]), float(power[best])


def _alternation(time, frequency: float, series: list[Series]) -> float:
    """Drop in chi-squared per term when successive cycles may differ.

    Compares a wave at ``frequency`` with one that also holds terms at one half and three halves
    of it, as two unequal eclipses per orbit require.
    """
    angle = np.pi * frequency * np.outer(time, [1, 2, 3])
    even = np.column_stack([np.ones(len(time)), np.cos(angle[:, 1]), np.sin(angle[:, 1])])
    both = np.column_stack([even, np.cos(angle[:, [0, 2]]), np.sin(angle[:, [0, 2]])])
    left = np.zeros(2)
    for s in series:
        root = np.sqrt(s.weight * s.scale)
        for i, design in enumerate((even, both)):
            a = design * root[:, None]
            y = s.value * root
            left[i] += np.sum((y - a @ np.linalg.lstsq(a, y, rcond=None)[0]) ** 2)
    freedom = len(series) * (len(time) - both.shape[1])
    return (left[0] - left[1]) / (4 * len(series)) / (left[1] / freedom)


def _aliases(time, frequency, total, window, best: float, alternation: float):
    """Frequencies to check against ``best``, most important first."""
    width = 1.5 / np.ptp(time)
    top = _peak_near(frequency, total, best, width)[1]
    differ = (
        "successive cycles differ, as for unequal eclipses, so this is probably the true one"
        if alternation > 5
        else "the true one if this is a binary with two similar eclipses"
    )
    half = [(best / 2, f"half the frequency: {differ}")]
    out = [
        *(half if best / 2 * np.ptp(time) >= 1 else []),  # not longer than the data
        (2 * best, "double the frequency: the true one if each cycle here holds two equal minima"),
    ]
    spin = [
        (_peak_near(frequency, window, k * SPIN_FREQUENCY, 0.05)[0], f"{4 * k} per day")
        for k in (1, 2, 3)
    ]
    slow = [(k / PRECESSION_DAYS, f"{PRECESSION_DAYS / k:.0f} days") for k in (1, 2)]
    for shift, name in [*spin, *slow]:
        source = "Gaia's 6 h spin" if (shift, name) in spin else "Gaia's 63-day precession"
        if abs(best - shift) < 2 * width:
            out.insert(0, (best, f"the best peak itself lies at {name}, set by {source}"))
        for target in {abs(best - shift), best + shift}:
            f, power = _peak_near(frequency, total, target, width)
            if power > 0.7 * top and abs(f - best) > 2 * width:
                out.append((f, f"offset by {name}, {source}, and nearly as strong"))
    return out


def chromatic_periodogram(
    spectra: list[BandSpectrum],
    steady: SteadySpectrum,
    minimum_frequency: float | None = None,
    maximum_frequency: float | None = None,
) -> Periodogram:
    """Search for periods in brightness and in colour at once. Frequencies are in 1/day.

    Every transit is reduced to a brightness and a colour slope (linear in log wavelength), and a
    sine wave with a free mean is fitted to both at each frequency. ``total`` is the fraction of
    the weighted variance that the two waves explain together. ``colour`` is the fraction of the
    variance of colour alone, which any error in the brightness of a transit leaves untouched.

    The grid runs from one cycle per baseline to 12 per day, five points per resolution element.
    ``false_alarm`` belongs to the highest peak of ``total``, ``colour_false_alarm`` to that of
    ``colour``. They come from exchanging the dates of whole visits, so that transits hours apart
    do not count as independent evidence, and are extrapolated from 40 exchanges. So take values
    below about 0.01 as orders of magnitude.

    An eclipsing binary usually peaks at *half* its orbital period, because it fades twice per
    orbit. ``best_frequency`` stays at the highest peak, and the first alias is half of it, with a
    note on whether alternate cycles differ. Later aliases come from Gaia's scanning.
    """
    time, brightness, colour = _series(spectra, steady)
    if len(time) < 10:
        raise ValueError(f"{len(time)} usable transits are too few for a period search")
    frequency = search_grid(time, minimum_frequency, maximum_frequency)
    lo, step = frequency[0], frequency[1] - frequency[0]
    series = [Series(*brightness), Series(*colour)]
    drop = scan(time, frequency, series)
    chi2 = sum(s.chi2 for s in series)
    total = drop.sum(axis=0) / chi2
    window = _window(time, frequency)
    best = _refine(time, frequency[total.argmax()], step, series, lo)
    best_colour = _refine(time, frequency[drop[1].argmax()], step, series[1:], lo)
    alternation = _alternation(time, best, series)
    shuffled = Shuffled(time, frequency)
    _, tint, both = shuffled.peaks(series).T
    chance = Chance.fit(both / chi2, shuffled.n_visits, 2)
    colour_chance = Chance.fit(tint / series[1].chi2, shuffled.n_visits, 1)
    return Periodogram(
        frequency=frequency,
        total=total,
        colour=drop[1] / series[1].chi2,
        window=window,
        best_frequency=best,
        best_colour_frequency=best_colour,
        false_alarm=chance.false_alarm(total.max()),
        aliases=_aliases(time, frequency, total, window, best, alternation),
        baseline=float(np.ptp(time)),
        colour_false_alarm=colour_chance.false_alarm(drop[1].max() / series[1].chi2),
    )


class RefinedPeriod(NamedTuple):
    """The best period near a given one, in days."""

    period: float
    error: float
    found: bool  # the brightness does repeat with it
    coarse: bool  # the given period fits clearly worse
    covered: bool = True  # the search spanned all that the digits left open
    rounded: bool = True  # the best period agrees with the given one within its digits


def refine_period(
    spectra: list[BandSpectrum], steady: SteadySpectrum, period: float
) -> RefinedPeriod:
    """The best period near ``period``, from the brightness of all transits.

    The search covers the rounding of the given number, up to 300 cycles of drift over the data.
    Beyond that the true period may lie elsewhere, and ``covered`` is False. It also covers a drift
    of 1.5 cycles, or 5% of the period if that is less, because a published period can be a little
    off. The error comes from repeating the search with whole visits drawn at random.
    """
    Periodic(period)  # checks the number
    time, (value, variance), _ = _series(spectra, steady)
    baseline, visit = np.ptp(time), visit_labels(time)
    digits = np.format_float_positional(period, trim="-").partition(".")[2]
    rounding = 0.6 * 10.0 ** -len(digits) / period**2  # in frequency
    nearby = min(1.5, NEARBY * baseline / period)
    reach = np.clip(rounding * baseline, nearby, WIDEST_DRIFT)
    time = time - np.median(time)
    given = 1 / period

    def search(centre, reach, weights, step=0.02):
        frequency = centre + np.arange(-reach, reach + step / 2, step) / baseline
        frequency = frequency[frequency > 0]
        evidence = _evidence(time, value, weights, frequency)
        return float(frequency[evidence.argmax()]), float(evidence.max())

    # The scatter that neither the noise nor the period explains, and the period, in turns.
    weights = [1 / (variance + (s * np.std(value)) ** 2) for s in np.geomspace(0.01, 1, 15)]
    weight = weights[7]
    for _ in range(3):
        best, _ = search(given, reach, weight)
        fits = [_evidence(time, value, w, np.array([best]))[0] for w in weights]
        weight = weights[int(np.argmax(fits))]
    without = max(_evidence(time, value, w, None)[0] for w in weights)
    best, highest = search(best, 0.03, weight, 0.001)
    as_given = _evidence(time, value, weight, np.array([given]))[0]
    found = highest > CLEARLY_BETTER + without
    coarse = found and highest > CLEARLY_BETTER + as_given

    rng, again, n = np.random.default_rng(0), [], visit.max() + 1
    for _ in range(40):
        drawn = weight * np.bincount(rng.integers(n, size=n), minlength=n)[visit]
        rough, _ = search(best, 0.5, drawn)
        again.append(search(rough, 0.02, drawn, 0.002)[0])
    low, high = np.percentile(again, [16, 84])
    error = max((high - low) / 2, 0.001 / baseline)
    covered = bool(rounding * baseline <= WIDEST_DRIFT)
    rounded = bool(abs(best - given) <= rounding + 1e-3 / baseline)
    return RefinedPeriod(
        1 / best, float(error / best**2), bool(found), bool(coarse), covered, rounded
    )


def _waves(time: np.ndarray, frequency: np.ndarray) -> np.ndarray:
    """A constant and the harmonics of each frequency: ``(n_frequency, n, 1 + 2 h)``."""
    order = np.arange(1, REFINE_HARMONICS + 1)
    angle = 2 * np.pi * frequency[:, None, None] * time[:, None] * order
    one = np.ones((len(frequency), len(time), 1))
    return np.concatenate([one, np.cos(angle), np.sin(angle)], axis=2)


def _system(time, value, weight, frequency):
    """Waves, and the normal equations with a prior that favours smooth light curves."""
    level = np.average(value, weights=weight)
    spread = np.sqrt(np.average((value - level) ** 2, weights=weight))
    size = spread / np.tile(np.arange(1, REFINE_HARMONICS + 1), 2)
    prior = np.diag(1 / np.r_[10 * spread, size] ** 2)
    waves = _waves(time, np.zeros(1) if frequency is None else frequency)
    if frequency is None:
        waves[..., 1:] = 0
    weighted = waves * weight[:, None]
    normal = weighted.transpose(0, 2, 1) @ waves + prior
    right = weighted.transpose(0, 2, 1) @ (value - level)
    return level, normal, right


def _evidence(time, value, weight, frequency) -> np.ndarray:
    """Log marginal likelihood of each frequency, or of no period for ``frequency=None``."""
    if not np.all(weight > 0):  # visits that were not drawn
        keep = weight > 0
        time, value, weight = time[keep], value[keep], weight[keep]
    out = []
    parts = [None] if frequency is None else np.array_split(frequency, len(frequency) // 500 + 1)
    for part in parts:
        level, normal, right = _system(time, value, weight, part)
        fit = np.linalg.solve(normal, right[..., None])[..., 0]
        out.append(np.sum(fit * right, axis=1) - np.linalg.slogdet(normal)[1])
    noise = np.sum(np.log(weight)) - np.sum(weight * (value - level) ** 2)
    return 0.5 * (np.concatenate(out) + noise)
