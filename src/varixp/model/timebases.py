"""Patterns of change in time. Each satisfies :class:`varixp.core.TimeBasis`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import BSpline

from ..core import gaia_days

MAX_SMOOTH_TERMS = 60
SMOOTH_INTERVALS = (1, 2, 4, 8, 16, 32)  # pieces of the time range tried by days="auto"


def _wrap(phase) -> np.ndarray:
    """Phase in [-0.5, 0.5)."""
    return (np.asarray(phase, float) + 0.5) % 1.0 - 0.5


def _fourier(phase, harmonics: int) -> np.ndarray:
    a = 2 * np.pi * np.outer(phase, np.arange(1, harmonics + 1))
    return np.stack([np.cos(a), np.sin(a)], axis=-1).reshape(len(a), -1)


def _check_ephemeris(period, epoch) -> None:
    if not 0 < period < np.inf:
        raise ValueError(f"The period must be a positive number of days, not {period}.")
    if epoch is not None:
        gaia_days(epoch, "The epoch")


class _Phased:
    """Shared phase arithmetic. Subclasses set ``period`` and ``epoch``."""

    period: float
    epoch: float

    def phase(self, time) -> np.ndarray:
        return ((np.atleast_1d(np.asarray(time, float)) - (self.epoch or 0.0)) / self.period) % 1.0

    def coordinate(self, time) -> np.ndarray:
        return (self.phase(time) + 0.25) % 1.0 - 0.25

    def time_of(self, coordinate) -> np.ndarray:
        return (self.epoch or 0.0) + np.asarray(coordinate, float) * self.period

    def grid(self, n: int = 200) -> np.ndarray:
        return np.linspace(-0.25, 0.75, n)


class _InTime:
    """Shared plotting behaviour of patterns that do not repeat."""

    def coordinate(self, time) -> np.ndarray:
        return np.atleast_1d(np.asarray(time, float))

    def time_of(self, coordinate) -> np.ndarray:
        return np.asarray(coordinate, float)


@dataclass(eq=False)
class Periodic(_Phased):
    """Fourier series in phase, for pulsation, rotation and contact binaries.

    ``period`` is in days and needs enough digits: an error of ``0.05 * period**2 / 2000`` moves
    the phase by 0.05 cycles over Gaia's five years. ``epoch`` is the time of phase zero in Gaia
    days (BJD - 2455197.5). Left out, :meth:`varixp.Source.fit` puts phase zero at the deepest
    minimum. ``harmonics="auto"`` lets :func:`~varixp.model.fit_ratio` choose the number by
    cross-validation; until then the pattern behaves as if it had four. The reference state is the
    average over ``reference_phases``, by default halfway between the minima at phases 0 and 0.5.
    """

    period: float
    epoch: float | None = None
    harmonics: int | str = 4
    reference_phases: tuple[tuple[float, float], ...] = ((0.2, 0.3), (0.7, 0.8))
    name: str = field(default="periodic", init=False)
    periodic: bool = field(default=True, init=False)
    coordinate_label: str = "Phase"

    def __post_init__(self):
        _check_ephemeris(self.period, self.epoch)
        if self.harmonics != "auto" and int(self.harmonics) < 1:
            raise ValueError('harmonics must be at least 1, or "auto"')

    @property
    def _order(self) -> int:
        return 4 if self.harmonics == "auto" else int(self.harmonics)

    @property
    def n_terms(self) -> int:
        return 2 * self._order

    def bind(self, time) -> Periodic:
        """The same pattern with an epoch. Without one, only the average can be the reference."""
        if self.epoch is not None:
            return self
        return replace(self, epoch=0.0, reference_phases=((0.0, 1.0),))

    def with_harmonics(self, harmonics: int) -> Periodic:
        """The same pattern with a fixed number of harmonics."""
        return replace(self, harmonics=harmonics)

    def design(self, time) -> np.ndarray:
        return _fourier(self.phase(time), self._order)

    def prior_scale(self) -> np.ndarray:
        return np.repeat(1.0 / np.arange(1, self._order + 1), 2)

    def reference_times(self) -> np.ndarray:
        middle = (np.arange(64) + 0.5) / 64  # no phase counts twice, and no harmonic is missed
        phases = np.concatenate([a + (b - a) * middle for a, b in self.reference_phases])
        return self.time_of(phases)


@dataclass(eq=False)
class Eclipses(_Phased):
    """Two localised eclipses on top of slow out-of-eclipse variation.

    ``period`` is in days. ``epoch`` is the middle of the primary eclipse, which is phase zero, in
    Gaia days (BJD - 2455197.5). Durations are full widths in units of the period. Each eclipse
    has a broad and a narrow shape, so its profile can be flat or pointed. Two harmonics describe
    reflection, ellipsoidal variation and spots. The reference state is the light outside both
    eclipses. Use ``secondary_phase=None`` when there is no secondary.
    """

    period: float
    epoch: float
    duration: float
    secondary_phase: float | None = 0.5
    secondary_duration: float | None = None
    name: str = field(default="eclipses", init=False)
    periodic: bool = field(default=True, init=False)
    coordinate_label: str = "Orbital phase"

    def __post_init__(self):
        if self.secondary_duration is None:
            self.secondary_duration = self.duration
        _check_ephemeris(self.period, self.epoch)
        if not 0 < self.duration < 1 or not 0 < self.secondary_duration < 1:
            raise ValueError("Durations are fractions of the period, between 0 and 1.")
        if self.secondary_phase is not None and not np.isfinite(self.secondary_phase):
            raise ValueError("secondary_phase must be a number, or None without a second eclipse.")

    @classmethod
    def from_gaia(
        cls,
        reference_time: float,
        frequency: float,
        derived_primary_ecl_phase: float,
        derived_primary_ecl_duration: float,
        derived_secondary_ecl_phase: float | None = None,
        derived_secondary_ecl_duration: float | None = None,
        **_unused,
    ) -> Eclipses:
        """Build from a row of ``gaiadr4.vari_eclipsing_binary``: ``from_gaia(**row)``."""
        second = derived_secondary_ecl_phase
        has_second = second is not None and np.isfinite(second)
        width = derived_secondary_ecl_duration if has_second else None
        return cls(
            period=1.0 / frequency,
            epoch=reference_time + derived_primary_ecl_phase / frequency,
            duration=float(derived_primary_ecl_duration),
            secondary_phase=float((second - derived_primary_ecl_phase) % 1) if has_second else None,
            secondary_duration=float(width) if width is not None and np.isfinite(width) else None,
        )

    def doubled(self) -> Eclipses:
        """The same eclipses at twice the period, so that every other one is of the other star.

        Gaia lists half the true period for some binaries whose two eclipses look alike.
        """
        return Eclipses(2 * self.period, self.epoch, self.duration / 2)

    @property
    def _windows(self) -> list[tuple[float, float]]:
        windows = [(0.0, self.duration)]
        if self.secondary_phase is not None:
            windows.append((self.secondary_phase, self.secondary_duration))
        return windows

    def unseen(self, time) -> list[str]:
        """Parts of the pattern that hold none of these times."""
        phase, names = self.phase(time), ("the primary eclipse", "the secondary eclipse")
        return [
            name
            for name, (centre, width) in zip(names, self._windows, strict=False)
            if not np.any(np.abs(_wrap(phase - centre)) < 0.5 * width)
        ]

    @property
    def n_terms(self) -> int:
        return 2 * len(self._windows) + 4

    def design(self, time) -> np.ndarray:
        phase = self.phase(time)
        columns = []
        for centre, width in self._windows:
            x = np.clip(2 * _wrap(phase - centre) / width, -1, 1)
            shape = np.cos(0.5 * np.pi * x) ** 2
            columns += [shape, shape**3]
        return np.column_stack([*columns, _fourier(phase, 2)])

    def prior_scale(self) -> np.ndarray:
        return np.r_[np.ones(2 * len(self._windows)), [0.5, 0.5, 0.5, 0.5]]

    def reference_times(self) -> np.ndarray:
        phase = np.linspace(0, 1, 200, endpoint=False)
        depth = np.max(
            [1 - np.abs(2 * _wrap(phase - c) / w) for c, w in self._windows], axis=0
        )  # positive inside an eclipse
        outside = phase[depth < 0]
        if len(outside) < 10:
            outside = phase[np.argsort(depth)[:10]]
        return self.time_of(outside)


@dataclass(eq=False)
class Template(_InTime):
    """A constant source plus one variable source whose light curve is already known.

    ``amplitude`` is the light curve of the variable source, zero when it contributes nothing.
    It is interpolated in time and divided by its largest value, so the fitted ratio reads as
    "variable source at its peak divided by the constant source".
    """

    template_time: np.ndarray
    amplitude: np.ndarray
    name: str = field(default="template", init=False)
    periodic: bool = field(default=False, init=False)
    coordinate_label: str = "Time (BJD − 2455197.5)"
    n_terms: int = field(default=1, init=False)

    def __post_init__(self):
        time, amplitude = (np.asarray(v, float) for v in (self.template_time, self.amplitude))
        ok = np.isfinite(time) & np.isfinite(amplitude)
        order = np.argsort(time[ok])
        self.template_time, self.amplitude = time[ok][order], amplitude[ok][order]
        if len(self.amplitude) < 2 or np.ptp(self.amplitude) == 0:
            raise ValueError("the template must vary")
        gaia_days(self.template_time, "The time of the template")

    def design(self, time) -> np.ndarray:
        value = np.interp(self.coordinate(time), self.template_time, self.amplitude)
        return (value / np.abs(self.amplitude).max())[:, None]

    def prior_scale(self) -> np.ndarray:
        return np.ones(1)

    def grid(self, n: int = 200) -> np.ndarray:
        return np.linspace(self.template_time[0], self.template_time[-1], n)

    def reference_times(self) -> np.ndarray:
        size = np.abs(self.amplitude)
        return self.template_time[size <= np.quantile(size, 0.2)]


@dataclass(eq=False)
class Smooth(_InTime):
    """Free, smooth change on a timescale of ``days``, for dips, outbursts and slow trends.

    ``days="auto"`` lets :func:`~varixp.model.fit_ratio` choose the timescale by predicting visits
    left out of the fit. A timescale shorter than the gaps between visits cannot predict them.

    The time range is taken from the data unless ``start`` and ``stop`` are given, in Gaia days
    (BJD - 2455197.5). The reference state is the usual one: the third of the time range in which
    the brightness is nearest to its median. ``quiescence=(start, stop)`` chooses another.
    """

    days: float | str = "auto"
    start: float | None = None
    stop: float | None = None
    quiescence: tuple[float, float] | None = None
    usual: np.ndarray | None = field(default=None, repr=False)  # times, set by fit_ratio
    name: str = field(default="smooth", init=False)
    periodic: bool = field(default=False, init=False)
    coordinate_label: str = "Time (BJD − 2455197.5)"

    def __post_init__(self):
        if self.days != "auto" and not 0 < self.days < np.inf:
            raise ValueError(f'days must be a positive number or "auto", not {self.days}.')
        given = [t for t in (self.start, self.stop, *(self.quiescence or ())) if t is not None]
        gaia_days(np.array(given), "The time")
        for pair in ((self.start, self.stop), self.quiescence or (None, None)):
            if None not in pair and not pair[0] < pair[1]:
                raise ValueError(f"The start of a time range must come before its end: {pair}.")

    def bind(self, time) -> Smooth:
        """The same pattern with its time range taken from ``time`` where not already set."""
        time = np.asarray(time, float)
        start = time.min() if self.start is None else self.start
        stop = time.max() if self.stop is None else self.stop
        return replace(self, start=float(start), stop=float(stop))

    def settle(self, level) -> Smooth:
        """The same pattern with its usual state, from ``level(time)``, the fitted brightness."""
        if self.quiescence:
            return self
        time = np.linspace(self.start, self.stop, 300)
        value = level(time)
        near = np.argsort(np.abs(value - np.median(value)), kind="stable")[:100]
        return replace(self, usual=np.sort(time[near]))

    def choices(self, n_visits: int) -> list[Smooth]:
        """Timescales to choose from, slowest first. Needs the time range."""
        span = self.stop - self.start
        most = min(MAX_SMOOTH_TERMS, n_visits / 2)
        pieces = [n for n in SMOOTH_INTERVALS if n == 1 or n + 3 <= most]
        return [replace(self, days=span / n * (1 + 1e-9)) for n in pieces]

    def _knots(self) -> np.ndarray:
        if self.days == "auto":
            raise ValueError('days="auto" is resolved by fit_ratio; give a number of days here')
        if self.start is None or self.stop is None:
            raise ValueError("Smooth needs a time range: call bind(time) or give start and stop")
        intervals = max(1, int(np.ceil((self.stop - self.start) / self.days)))
        if intervals + 3 > MAX_SMOOTH_TERMS:
            raise ValueError(
                f"days={self.days:g} needs {intervals + 3} terms over this range; "
                f"use a longer timescale or a shorter range (at most {MAX_SMOOTH_TERMS} terms)"
            )
        return np.r_[
            [self.start] * 3, np.linspace(self.start, self.stop, intervals + 1), [self.stop] * 3
        ]

    @property
    def n_terms(self) -> int:
        return len(self._knots()) - 4

    def design(self, time) -> np.ndarray:
        knots = self._knots()
        inside = np.clip(self.coordinate(time), self.start, np.nextafter(self.stop, -np.inf))
        return BSpline.design_matrix(inside, knots, 3).toarray()

    def prior_scale(self) -> np.ndarray:
        return np.ones(self.n_terms)

    def grid(self, n: int = 200) -> np.ndarray:
        self._knots()
        return np.linspace(self.start, self.stop, n)

    def reference_times(self) -> np.ndarray:
        self._knots()
        if self.usual is not None:
            return self.usual
        return np.linspace(*(self.quiescence or (self.start, self.stop)), 50)


@dataclass(eq=False)
class States(_InTime):
    """States assigned by the user, for example "high" and "low".

    ``labels`` maps a time to a state name. Any other time takes the state of the nearest
    labelled time. Times are Gaia days (BJD - 2455197.5). ``reference`` is the state the others are
    compared with. It can be left out if one state has more labels than any other.
    """

    labels: Mapping[float, str]
    reference: str | None = None
    name: str = field(default="states", init=False)
    periodic: bool = field(default=False, init=False)
    coordinate_label: str = "Time (BJD − 2455197.5)"

    def __post_init__(self):
        pairs = sorted((float(t), str(s)) for t, s in self.labels.items())
        self._time = np.array([t for t, _ in pairs])
        self._state = np.array([s for _, s in pairs])
        names, counts = np.unique(self._state, return_counts=True)
        if len(names) < 2:
            raise ValueError("at least two different states are needed")
        gaia_days(self._time, "The labelled time")
        if self.reference is None:
            if np.sum(counts == counts.max()) > 1:
                raise ValueError(
                    "Say which state the others are compared with, such as "
                    f"States(labels, reference={str(names[0])!r}). The states are "
                    f"{', '.join(names)}."
                )
            self.reference = str(names[np.argmax(counts)])
        if self.reference not in names:
            raise ValueError(f"no time is labelled {self.reference!r}")
        self.states = [str(n) for n in names if n != self.reference]

    def state(self, time) -> np.ndarray:
        """Name of the state at each time."""
        nearest = np.abs(self.coordinate(time)[:, None] - self._time).argmin(axis=1)
        return self._state[nearest]

    def unseen(self, time) -> list[str]:
        """Parts of the pattern that hold none of these times."""
        seen = set(self.state(time))
        return [f"the state {s!r}" for s in [self.reference, *self.states] if s not in seen]

    @property
    def n_terms(self) -> int:
        return len(self.states)

    def design(self, time) -> np.ndarray:
        return (self.state(time)[:, None] == np.array(self.states)).astype(float)

    def prior_scale(self) -> np.ndarray:
        return np.ones(self.n_terms)

    def grid(self, n: int = 200) -> np.ndarray:
        return np.linspace(self._time[0], self._time[-1], n)

    def reference_times(self) -> np.ndarray:
        return self._time[self._state == self.reference]
