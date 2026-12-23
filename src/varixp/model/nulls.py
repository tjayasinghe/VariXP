"""Is a colour change real? Repeat the whole analysis with the times of visits shuffled."""

from __future__ import annotations

import numpy as np

from ..core import Verdict, visit_labels
from .select import Choice, Search

MAX_P_VALUE = 0.01
MIN_VISITS = 10


def shuffled_rows(time: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each transit, the transit whose time it takes when whole visits are shuffled.

    A visit takes the times of one other visit. Within it, each transit is matched to the donor
    transit at the most similar delay since the start of the visit, so transits hours apart stay
    hours apart and correlated errors keep their full effect.
    """
    labels = visit_labels(time)
    members = [np.flatnonzero(labels == v) for v in range(labels.max() + 1)]
    delay = [time[m] - time[m].min() for m in members]
    rows = np.empty(len(time), int)
    for v, donor in enumerate(rng.permutation(len(members))):
        nearest = np.abs(delay[v][:, None] - delay[donor]).argmin(axis=1)
        rows[members[v]] = members[donor][nearest]
    return rows


def null_gains(search: Search, n_null: int, seed: int) -> np.ndarray:
    """Best held-out gain in each shuffle, with every setting chosen again."""
    rng = np.random.default_rng(seed)
    time = search.data[0].reduced.time
    return np.array([search.best(shuffled_rows(time, rng)).gain for _ in range(n_null)])


def is_stable(search: Search, choice: Choice) -> bool:
    """True if the gain stays positive when any one CCD strip is left out and the rest refitted.

    A strip is one CCD row in one field of view, whatever its gate or window class.
    """
    strip = search.data[0].reduced.strip
    for one in np.unique(strip, axis=0):
        drop = np.all(strip == one, axis=1)
        if drop.all() or search.without(drop, choice).best().gain <= 0:
            return False
    return True


def judge(search: Search, choice: Choice, *, n_null: int, seed: int) -> Verdict:
    """The verdict on ``choice``, which must come from ``search.best()``."""
    time = search.data[0].reduced.time
    nulls = null_gains(search, n_null, seed)
    p = float((1 + np.sum(nulls >= choice.gain)) / (1 + n_null))
    significant = choice.gain > 0 and p <= MAX_P_VALUE
    stable = is_stable(search, choice)
    n_visits = len(np.unique(visit_labels(time)))
    warnings = []
    if n_visits < MIN_VISITS:
        warnings.append(f"Only {n_visits} visits: a claim needs at least {MIN_VISITS}.")
    if 1 / (1 + n_null) > MAX_P_VALUE:
        warnings.append(f"{n_null} shuffles are too few to reach p = {MAX_P_VALUE}.")
    if significant and not stable:
        warnings.append("The gain depends on a single CCD strip.")
    return Verdict(
        supported=significant and stable and n_visits >= MIN_VISITS,
        gain=choice.gain,
        null_gains=nulls,
        p_value=p,
        n_wavelength=choice.n_wavelength,
        n_transits=len(time),
        n_visits=n_visits,
        stable=stable,
        warnings=warnings,
    )
