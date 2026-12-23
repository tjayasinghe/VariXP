"""Search for periods in brightness and in colour."""

from __future__ import annotations

import numpy as np

from ..core import BandSpectrum, Periodogram, SteadySpectrum, visit_labels
from ..model.reduction import reduce_transits

MAXIMUM_FREQUENCY = 12.0  # 1/day, default upper end
OVERSAMPLING = 5  # grid points per 1/baseline
N_SHUFFLES = 40
SPIN_FREQUENCY = 3.9974  # 1/day, one turn of the satellite in 6.004 h
PRECESSION_DAYS = 62.97
BRIGHTNESS_FLOOR = 0.005  # repeatability of a quiet star, in ln flux
COLOUR_FLOOR = 0.006  # the same for the colour slope
_CHUNK = 4096


def _series(spectra: list[BandSpectrum], steady: SteadySpectrum):
    """Time, and ``(value, variance)`` of ln brightness and of colour slope, for each transit.

    Brightness is taken at the wavelength where its error is independent of the slope.
    """
    r = reduce_transits(spectra, steady, [2])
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


class _Series:
    """Weighted data for the least-squares periodogram with a free mean."""

    def __init__(self, value: np.ndarray, variance: np.ndarray):
        self.weight = (1 / variance) / np.sum(1 / variance)
        self.scale = np.sum(1 / variance)
        self.value = value - self.weight @ value
        self.chi2 = self.scale * (self.weight @ self.value**2)


def _scan(time: np.ndarray, frequency: np.ndarray, series: list[_Series]) -> np.ndarray:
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


def _refine(time, frequency: float, step: float, series: list[_Series]) -> float:
    fine = frequency + step * np.linspace(-1, 1, 81)
    fine = fine[fine > 0]
    return float(fine[_scan(time, fine, series).sum(axis=0).argmax()])


def _shuffle_visits(time: np.ndarray, visit: np.ndarray, rng) -> np.ndarray:
    """Exchange the dates of whole visits, keeping the hours between transits of a visit."""
    start = np.array([time[visit == v].min() for v in range(visit.max() + 1)])
    return rng.permutation(start)[visit] + time - start[visit]


def _false_alarm(time, frequency, series, best: float) -> float:
    """Chance of a peak as high as ``best`` if visits held no common period.

    A Gumbel law fitted to the highest peaks of shuffled data extends the estimate below one over
    the number of shuffles.
    """
    rng = np.random.default_rng(0)
    visit = visit_labels(time)
    chi2 = sum(s.chi2 for s in series)
    freedom = max(visit.max() + 1 - 3 * len(series), 2)

    def strength(drop):
        return -0.5 * freedom * np.log1p(-np.minimum(drop / chi2, 1 - 1e-12))

    peaks = np.array(
        [
            strength(_scan(_shuffle_visits(time, visit, rng), frequency, series).sum(0).max())
            for _ in range(N_SHUFFLES)
        ]
    )
    scale = max(np.std(peaks, ddof=1) * np.sqrt(6) / np.pi, 1e-9)
    centre = peaks.mean() - np.euler_gamma * scale
    return float(-np.expm1(-np.exp(-(strength(best) - centre) / scale)))


def _peak_near(frequency, power, target: float, width: float) -> tuple[float, float]:
    near = np.flatnonzero(np.abs(frequency - target) <= width)
    if len(near) == 0:
        return target, 0.0
    best = near[power[near].argmax()]
    return float(frequency[best]), float(power[best])


def _alternation(time, frequency: float, series: list[_Series]) -> float:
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
    out = [
        (best / 2, f"half the frequency: {differ}"),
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
    ``false_alarm`` comes from exchanging the dates of whole visits, so that transits hours apart
    do not count as independent evidence. It is extrapolated from 40 such exchanges, so take values
    below about 0.01 as orders of magnitude.

    An eclipsing binary usually peaks at *half* its orbital period, because it fades twice per
    orbit. ``best_frequency`` stays at the highest peak, and the first alias is half of it, with a
    note on whether alternate cycles differ. Later aliases come from Gaia's scanning.
    """
    time, brightness, colour = _series(spectra, steady)
    if len(time) < 10:
        raise ValueError(f"{len(time)} usable transits are too few for a period search")
    baseline = np.ptp(time)
    lo = 1 / baseline if minimum_frequency is None else float(minimum_frequency)
    hi = MAXIMUM_FREQUENCY if maximum_frequency is None else float(maximum_frequency)
    if not 0 < lo < hi:
        raise ValueError("frequencies must satisfy 0 < minimum < maximum")
    step = 1 / (OVERSAMPLING * baseline)
    frequency = np.arange(lo, hi + step, step)
    series = [_Series(*brightness), _Series(*colour)]
    drop = _scan(time, frequency, series)
    total = drop.sum(axis=0) / sum(s.chi2 for s in series)
    window = _window(time, frequency)
    best = _refine(time, frequency[total.argmax()], step, series)
    best_colour = _refine(time, frequency[drop[1].argmax()], step, series[1:])
    alternation = _alternation(time, best, series)
    return Periodogram(
        frequency=frequency,
        total=total,
        colour=drop[1] / series[1].chi2,
        window=window,
        best_frequency=best,
        best_colour_frequency=best_colour,
        false_alarm=_false_alarm(time, frequency, series, drop.sum(axis=0).max()),
        aliases=_aliases(time, frequency, total, window, best, alternation),
    )
