"""What change of colour would have been found, had it been there?

Changes of known size are added to the star's own transits, and the usual test is repeated on each.
The size from which nearly all of them are found is the limit that a quiet star deserves.

The added change is a straight slope in log wavelength. Its size is how much blue light (400-500 nm)
gains on red light (750-900 nm) between the two extremes of the change, as a fraction.

* If the pattern in time is known, the test is the one behind the verdict of a fit.
* If no period is known, it is the highest colour peak of the periodogram.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.stats import binom

from ..core import BandSpectrum, Result, SteadySpectrum, TimeBasis, visit_labels, wavelength_basis
from ..model.nulls import MAX_P_VALUE, MIN_VISITS, is_stable, shuffled_rows
from ..model.ratio import MIN_TRANSITS, candidates
from ..model.reduction import Reduced, reduce_transits
from ..model.select import N_WAVELENGTH_CHOICES, TAU_CHOICES, Search
from ..model.timebases import Eclipses, Periodic
from .periodogram import Chance, Series, Shuffled, scan, search_grid, series_of

BLUE, RED = (400.0, 500.0), (750.0, 900.0)  # nm, as in the light curves of a fit
SMALLEST, LARGEST = 0.0005, 1.0  # sizes that are tried
N_NULL = 99  # shuffles, as in a fit
N_KNOWN, N_ANY = 100, 2000  # tries with a known pattern, and with any period
STEP = 1.2  # between the sizes that get the full test
FINE = 4  # halvings of that step, with the bar of the full test
N_PILOTS = 24  # periods at which the height that a peak needs is worked out
SETTLED = 0.1  # change of a size, in ln, below which that height is not worked out again
N_SIZES = 40
FEWEST = 10  # tries in a range of periods that has a limit of its own


class PeriodLimit(NamedTuple):
    """The limit for periods from ``shortest`` to ``longest``, in days."""

    shortest: float
    longest: float
    limit: float
    half: float


@dataclass(eq=False, repr=False)
class Sensitivity(Result):
    """Which changes of colour would have been found in this star.

    A size of 0.01 means that blue light (400-500 nm) gains 1% on red light (750-900 nm) between
    the extremes of the change.
    """

    source_id: int
    smallest: np.ndarray  # (n,) smallest change that was found in each try, inf if none was
    level: float  # share of the tries that ``limit`` stands for
    p_value: float  # of the star as it is
    changes: bool  # the test finds a change in the star as it is, so there is no limit
    period: np.ndarray | None = None  # (n,) days, the period of each try if none was given
    timebasis: TimeBasis | None = None  # the pattern of the changes if one was given
    warnings: list[str] = field(default_factory=list)

    @property
    def limit(self) -> float:
        """Smallest size from which a share ``level`` of all changes is found. Can be infinite."""
        return self._size(self.level)

    @property
    def interval(self) -> tuple[float, float]:
        """68% interval of ``limit``, because the number of tries is finite."""
        ranks = binom.ppf([0.16, 0.84], len(self.smallest), self.level).astype(int)
        padded = np.r_[np.sort(self.smallest), np.inf]
        return float(padded[max(ranks[0] - 1, 0)]), float(padded[ranks[1]])

    @property
    def half(self) -> float:
        """Size from which half of all changes are found."""
        return self._size(0.5)

    def _size(self, share: float, chosen=slice(None)) -> float:
        found = np.sort(self.smallest[chosen])
        return float(found[int(np.ceil(share * len(found) - 1e-9)) - 1])

    def found(self, size) -> np.ndarray:
        """Share of the changes of this size that is found."""
        return np.searchsorted(np.sort(self.smallest), size, side="right") / len(self.smallest)

    def by_period(self, n: int = 20) -> list[PeriodLimit]:
        """The limit in ``n`` ranges of period, if no pattern was given."""
        if self.period is None:
            return []
        edges = np.geomspace(self.period.min(), self.period.max() * (1 + 1e-9), n + 1)
        place = np.searchsorted(edges, self.period, side="right") - 1
        return [
            PeriodLimit(
                float(edges[i]),
                float(edges[i + 1]),
                self._size(self.level, place == i),
                self._size(0.5, place == i),
            )
            for i in range(n)
            if np.sum(place == i) >= FEWEST
        ]

    @property
    def pattern(self) -> str:
        """The kind of change that was added, in words."""
        if self.period is not None:
            return f"any period from {self.period.min():.2g} to {self.period.max():.0f} d"
        period = getattr(self.timebasis, "period", None)
        name = {
            "eclipses": "in the eclipses",
            "smooth": "that is slow",
            "states": "between the states",
            "template": "that follows the template",
        }.get(self.timebasis.name, "")
        return " ".join(filter(None, [name, f"with a period of {period:.7g} d" if period else ""]))

    def __repr__(self) -> str:
        return f"<varixp.Sensitivity Gaia DR4 {self.source_id}: {self}>"

    def __str__(self) -> str:
        kind = self.pattern if self.period is None else f"with {self.pattern}"
        share, half = f"{100 * self.level:.0f}%", self.half
        if np.isfinite(self.limit):
            low, high = (f"{100 * x:.2g}" for x in self.interval)
            about = f" ({low} to {high}%)" if low != high else ""
            about = f" ({low}% or more)" if high == "inf" else about
            text = [
                f"A change of colour of {100 * self.limit:.2g}%{about} {kind} would have been "
                f"found in {share} of cases, and one of {100 * half:.2g}% in half of them."
            ]
        else:
            most = 100 * self.found(LARGEST)
            text = [
                f"There is no limit: of changes {kind}, only {most:.0f}% are found, however large."
            ]
            if np.isfinite(half):
                text.append(f"Half of them are found from {100 * half:.2g}%.")
        return " ".join([*text, *self.warnings])


def sensitivity(
    spectra: list[BandSpectrum],
    steady: SteadySpectrum,
    timebasis: TimeBasis | None = None,
    *,
    level: float = 0.95,
    periods: tuple[float, float] | None = None,
    n: int | None = None,
    seed: int = 0,
) -> Sensitivity:
    """Add changes of colour to a star's own transits and see which of them are found.

    Parameters
    ----------
    timebasis
        The pattern of the changes, as for :func:`~varixp.model.fit_ratio`. Each try has another
        phase, or another mixture of the parts of the pattern: depths of the two eclipses, states,
        or slow curves. A change counts as found if a fit with this pattern would call it
        supported. Without a pattern, the changes are sine waves of any period and phase. They
        count as found if the colour peak of the periodogram has a false-alarm probability of at
        most 1%.
    level
        Share of the changes that must be found.
    periods
        Shortest and longest period (days) to add and to search, if there is no pattern.
    n
        Number of tries: by default 100 with a pattern and 2000 without.
    """
    if not 0 < level < 1:
        raise ValueError(f"level must lie between 0 and 1, not {level}.")
    n = n or (N_ANY if timebasis is None else N_KNOWN)
    if n * (1 - level) < 1:
        raise ValueError(f"{n} tries are too few for a level of {level}. Use a larger n.")
    if timebasis is not None and periods is not None:
        raise ValueError("Give a pattern or a range of periods, not both.")
    terms = [2] if timebasis is None else N_WAVELENGTH_CHOICES
    reduced = reduce_transits(spectra, steady, terms)
    fewest = 10 if timebasis is None else MIN_TRANSITS
    if len(reduced.time) < fewest:
        raise ValueError(f"only {len(reduced.time)} usable transits; at least {fewest} are needed")
    rng = np.random.default_rng(seed)
    if timebasis is None:
        found = _any_period(reduced, periods, n, rng)
    else:
        found = _known_pattern(reduced, timebasis, n, rng)
    result = Sensitivity(source_id=steady.source_id, level=level, **found)
    if result.changes:
        result.warnings.insert(
            0,
            "The colour of this star does seem to change "
            f"(p = {result.p_value:.2g}), so these numbers are no limits.",
        )
    return result


def unit_slope() -> np.ndarray:
    """The slope of size one: half a unit up in blue light and half a unit down in red."""
    blue, red = (
        wavelength_basis(np.linspace(*window, 101), 2)[:, 1].mean() for window in (BLUE, RED)
    )
    return np.array([-(blue + red) / 2, 1.0]) / (blue - red)


# ------------------------------------------------------------------------------- a known pattern


class _Verdict:
    """The test of :func:`varixp.model.nulls.judge`, for many versions of the same transits.

    It gives up at the first shuffle that does as well, so changes that are too small cost little.
    """

    def __init__(self, reduced: Reduced, bases: list[TimeBasis]):
        rng = np.random.default_rng(0)
        self.reduced, self.bases = reduced, bases
        self.shuffles = [shuffled_rows(reduced.time, rng) for _ in range(N_NULL)]

    def search(self, change: np.ndarray) -> tuple[Search, float, bool]:
        """The search for the best settings, its gain, and whether that gain is stable."""
        tinted = self.reduced.tinted(unit_slope(), change)
        search = Search.build(tinted, self.bases, N_WAVELENGTH_CHOICES, TAU_CHOICES)
        choice = search.best()
        return search, choice.gain, choice.gain > 0 and is_stable(search, choice)

    def bar(self, change: np.ndarray) -> float | None:
        """The gain of the best shuffle if this change is found, otherwise ``None``."""
        search, gain, stable = self.search(change)
        if not stable:
            return None
        bar = 0.0
        for i, rows in enumerate(self.shuffles):
            bar = max(bar, search.best(rows).gain)
            if bar >= gain:
                self.shuffles.insert(0, self.shuffles.pop(i))  # likely to beat the next one too
                return None
        return bar

    def smallest(self, shape: np.ndarray, start: float) -> float:
        """Smallest size at which a change of this shape is found."""
        size, bar = start, self.bar(start * shape)
        if bar is not None:
            while size > SMALLEST and (lower := self.bar(size / STEP * shape)) is not None:
                size, bar = size / STEP, lower
        else:
            while bar is None:
                size *= STEP
                if size > LARGEST:
                    return np.inf
                bar = self.bar(size * shape)
        # The bar hardly moves within one step, so only the gain is worked out again.
        low, high = size / STEP, size
        for _ in range(FINE):
            middle = np.sqrt(low * high)
            _, gain, stable = self.search(middle * shape)
            low, high = (low, middle) if stable and gain > bar else (middle, high)
        return float(high)


def _known_pattern(reduced: Reduced, timebasis: TimeBasis, n: int, rng) -> dict:
    bases = candidates(timebasis, reduced.time)
    n_visits, warnings = len(np.unique(visit_labels(reduced.time))), []
    test = _Verdict(reduced, bases)
    if n_visits < MIN_VISITS:
        warnings.append(
            f"Gaia saw this star in {n_visits} visits only. With fewer than {MIN_VISITS}, VariXP "
            "never calls a change of colour supported."
        )
        smallest = np.full(n, np.inf)
    else:
        smallest, start = np.empty(n), 0.01
        shape = _shapes(bases[0], reduced.time)
        for i in range(n):
            smallest[i] = test.smallest(shape(rng), start)
            if np.isfinite(smallest[: i + 1]).any():  # from below, because misses cost least
                start = np.quantile(smallest[: i + 1], 0.3, method="lower")
                start = min(start, LARGEST) / STEP
    search, gain, stable = test.search(np.zeros(len(reduced.time)))
    beaten = sum(search.best(rows).gain >= gain for rows in test.shuffles)
    p_value = (1 + beaten) / (1 + N_NULL)
    return {
        "smallest": smallest,
        "p_value": p_value,
        "changes": bool(stable and p_value <= MAX_P_VALUE and n_visits >= MIN_VISITS),
        "timebasis": bases[0] if len(bases) == 1 else timebasis,
        "warnings": warnings,
    }


def _shapes(basis: TimeBasis, time: np.ndarray) -> Callable[..., np.ndarray]:
    """Random changes that follow a pattern, from -0.5 to 0.5 between their extremes.

    The extremes are those of the whole pattern, whether or not a transit has seen them.
    """
    if isinstance(basis, Periodic):
        design = basis.with_harmonics(1).design  # a sine wave
    elif isinstance(basis, Eclipses):

        def design(t):
            return basis.design(t)[:, :-4:2]  # one depth for each eclipse and nothing outside
    else:
        design = basis.design
    seen, everywhere = design(time), design(np.r_[time, basis.time_of(basis.grid(2000))])

    def draw(rng) -> np.ndarray:
        weight = rng.standard_normal(seen.shape[1])
        low, high = (f(everywhere @ weight) for f in (np.min, np.max))
        return (seen @ weight - (low + high) / 2) / (high - low)

    return draw


# ------------------------------------------------------------------------------------ any period


class _Peak:
    """The height of the colour peak at the period of an added sine wave."""

    def __init__(self, reduced: Reduced, frequency: np.ndarray):
        self.reduced, self.frequency = reduced, frequency
        self.time, _, (self.colour, self.variance) = series_of(reduced)
        # A small tint changes the colour of a transit in proportion, almost.
        full = [
            series_of(reduced.tinted(unit_slope(), np.full(len(reduced.time), x))) for x in _TINTS
        ]
        self.tinted = np.array([colour for _, _, (colour, _) in full])

    def series(self, change: np.ndarray) -> Series:
        """The colours of all transits after a ``change``."""
        at = np.interp(change, _TINTS, np.arange(len(_TINTS)))
        low = np.minimum(at.astype(int), len(_TINTS) - 2)
        column, part = np.arange(len(at)), at - low
        colour = (1 - part) * self.tinted[low, column] + part * self.tinted[low + 1, column]
        return Series(colour, self.variance)

    def heights(self, shape: np.ndarray, period: float) -> np.ndarray:
        """Share of the variance in the peak next to this period, for each of ``_SIZES``."""
        i = np.searchsorted(self.frequency, 1 / period)
        near = self.frequency[np.clip(i, 1, len(self.frequency) - 1) + np.array([-1, 0])]
        series = [self.series(size * shape) for size in _SIZES]
        drop = scan(self.time, near, series).max(axis=1)
        return drop / np.array([s.chi2 for s in series])


_SIZES = np.geomspace(SMALLEST, LARGEST, N_SIZES)
_TINTS = np.linspace(-0.5, 0.5, 21)


def _crossing(heights: np.ndarray, needed: float) -> float:
    """Size from which all larger changes have a peak of the height that is needed."""
    below = np.flatnonzero(heights < needed)
    if not len(below):
        return SMALLEST
    i = below[-1]
    if i == len(_SIZES) - 1:
        return np.inf
    part = (needed - heights[i]) / (heights[i + 1] - heights[i])
    return float(_SIZES[i] * (_SIZES[i + 1] / _SIZES[i]) ** part)


def _any_period(reduced: Reduced, periods, n: int, rng) -> dict:
    time = reduced.time
    if periods is None:
        frequency = search_grid(time)
    else:
        shortest, longest = periods
        if not 0 < shortest < longest < np.inf:
            raise ValueError(f"periods must be (shortest, longest) in days, not {periods}.")
        frequency = search_grid(time, 1 / longest, 1 / shortest)
    peak, shuffled = _Peak(reduced, frequency), Shuffled(time, frequency)

    def chance(series: Series) -> Chance:
        return Chance.fit(shuffled.peaks([series])[:, 0] / series.chi2, shuffled.n_visits, 1)

    def wave(period: float) -> np.ndarray:
        return 0.5 * np.cos(2 * np.pi * (time / period + rng.uniform()))

    star = peak.series(np.zeros(len(time)))
    quiet = chance(star)
    p_value = quiet.false_alarm(scan(time, frequency, [star]).max() / star.chi2)

    # A real change is shared by all transits of a visit, so shuffled visits show higher peaks than
    # noise does. The height that a peak needs is therefore worked out with the change in place.
    ends = np.log([1 / frequency[-1], 1 / frequency[0]])
    edges = np.linspace(*ends, N_PILOTS + 1)
    pilots = rng.uniform(edges[:-1], edges[1:])
    needed, height = np.empty(N_PILOTS), quiet.needed(MAX_P_VALUE)
    for i, period in enumerate(np.exp(pilots)):
        shape = wave(period)
        heights = peak.heights(shape, period)
        size = min(_crossing(heights, height), LARGEST)
        for _ in range(3):
            height = chance(peak.series(size * shape)).needed(MAX_P_VALUE)
            last, size = size, min(_crossing(heights, height), LARGEST)
            if abs(np.log(size / last)) < SETTLED:
                break
        needed[i] = height
    padded = np.pad(needed, 2, mode="edge")
    needed = np.median([padded[i : i + N_PILOTS] for i in range(5)], axis=0)

    tried = np.exp(rng.uniform(*ends, n))
    height = np.interp(np.log(tried), pilots, needed)
    smallest = [_crossing(peak.heights(wave(p), p), h) for p, h in zip(tried, height, strict=True)]
    return {
        "smallest": np.array(smallest),
        "p_value": p_value,
        "changes": bool(p_value <= MAX_P_VALUE),
        "period": tried,
    }
