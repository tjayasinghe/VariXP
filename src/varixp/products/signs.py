"""Does a star change colour? One score that needs no period.

Four signs speak for a change:

* **scatter**: the colour varies by more than its errors allow,
* **visits**: spectra taken within hours of each other agree better than others,
* **drift**: neighbouring visits agree, as they do when the colour changes over months,
* **brightness**: the colour differs when the star is clearly brighter or fainter than usual.

Shuffling the star's own transits would not be a fair test of the first three. Faults of the
instrument make the colour follow the brightness a little in every star, which such a test takes for
a change. So they are measured in units of their spread among constant stars of the same brightness
and colour, and added in quadrature where they are above average. ``data/screen.json`` holds these
spreads, and how often constant stars reach each sum. The last sign is a test of its own, for stars
that change by more than 2% in several visits, which few constant stars do.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np
from scipy.stats import t as student

from ..core import visit_labels
from ..model.reduction import Reduced
from .limits import unit_slope

COMPARED = ("scatter", "visits", "drift")  # with constant stars
FLOOR = 0.006  # scatter of the colour in constant stars beyond the errors, a fraction
GHOST = 3.0  # in ln: 20 times brighter or fainter than usual, so another star or an artefact
SOFT = 3.0  # sigma, from which single transits count less and less
NEIGHBOURS = 60.0  # days, the longest gap between visits that are compared for a drift
CALM = 0.02  # change of brightness, in ln, that says nothing about the colour
FEWEST_CALM = 10  # transits that define the usual colour
FEWEST_CHANGED = 3.0  # visits, by their weight, that must differ in brightness
FEWEST_TRANSITS, FEWEST_VISITS = 12, 10
NO_TEST = 1.0  # chance for a star whose brightness changes too little to compare with
CLEAR = 3.0  # sigma from which a sign is named
HIGHEST = 15.0  # a larger score than this means nothing


@dataclass(frozen=True)
class Signs:
    """The signs of a change of colour in one star, as measured, and what they rest on."""

    scatter: float  # ln of the scatter in units of the errors
    visits: float  # inverse hyperbolic sine of the agreement within visits, in sigma
    drift: float  # the same for the agreement of neighbouring visits
    brightness: float  # chance that the colour follows the brightness this well by accident
    colour_scatter: float  # robust scatter of blue against red light beyond the errors, a fraction
    brightness_range: float  # mag, holds 90% of the transits
    n_transits: int
    n_visits: int
    n_ghosts: int  # transits left out because their brightness is far off


def colour_series(reduced: Reduced):
    """``(brightness, colour, error)`` per transit, from a fit of a straight slope in wavelength.

    The colour is how much more blue light (400-500 nm) than red light (750-900 nm) there is
    compared with the steady spectrum, as a fraction. The brightness is free in each transit.
    """
    scale = 1 / unit_slope()[1]
    inverse = np.linalg.pinv(reduced.P[2], rcond=1e-10, hermitian=True)
    a = np.einsum("nkl,nl->nk", inverse, reduced.b[2])
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.einsum("nk,nk->n", a, reduced.b[2]) / reduced.b[2][:, 0]
        colour = scale * a[:, 1] / s
        error = abs(scale) * np.sqrt(np.maximum(inverse[:, 1, 1], 0.0)) / s
    return s, colour, error


def measure(reduced: Reduced) -> Signs | None:
    """The signs of a change in one star, or None if there are too few transits."""
    s, colour, error = colour_series(reduced)
    good = (s > 0) & np.isfinite(colour) & np.isfinite(error)
    if not good.any():
        return None
    level = np.log(np.where(good, s, 1.0))
    ghost = good & (np.abs(level - np.median(level[good])) > GHOST)
    keep = good & ~ghost
    order = np.flatnonzero(keep)[np.argsort(reduced.time[keep], kind="stable")]
    time, level, error = reduced.time[order], level[order], error[order]
    visit = visit_labels(time)
    if len(order) < FEWEST_TRANSITS or visit[-1] + 1 < FEWEST_VISITS:
        return None
    level, colour = level - np.median(level), colour[order] - np.median(colour[order])
    z = SOFT * np.arcsinh(colour / np.hypot(error, FLOOR) / SOFT)
    scatter, visits, drift = _agreement(z - z.mean(), visit, time)
    spread = 1.4826 * np.median(np.abs(colour))
    low, high = np.percentile(level, [5, 95])
    return Signs(
        scatter=scatter,
        visits=visits,
        drift=drift,
        brightness=_follows_brightness(z, level, visit),
        colour_scatter=float(np.sqrt(max(spread**2 - np.median(error) ** 2, 0.0))),
        brightness_range=float(2.5 / np.log(10) * (high - low)),
        n_transits=len(order),
        n_visits=int(visit[-1]) + 1,
        n_ghosts=int(ghost.sum()),
    )


def _agreement(z: np.ndarray, visit: np.ndarray, time: np.ndarray) -> tuple[float, float, float]:
    """Scatter of ``z``, and how well it agrees within visits and between neighbouring ones."""
    count, total = np.bincount(visit), np.bincount(visit, z)
    pairs = max(float(np.sum(count * (count - 1))), 1.0)
    within = (np.sum(total**2) - np.sum(z**2)) / np.sqrt(2 * pairs)
    mean, when = total / np.sqrt(count), np.bincount(visit, time) / count
    near = np.diff(when) < NEIGHBOURS
    between = np.sum((mean[1:] * mean[:-1])[near]) / np.sqrt(max(near.sum(), 1))
    scatter = np.log(np.sqrt(z.var() + 1e-9))
    return float(scatter), float(np.arcsinh(within)), float(np.arcsinh(between))


def _follows_brightness(z: np.ndarray, level: np.ndarray, visit: np.ndarray) -> float:
    """Chance of a link this strong between colour and large changes of brightness.

    The error comes from the differences between whole visits. It is never smaller than what the
    transits at the usual brightness ask for.
    """
    size = np.abs(level)
    calm = size < CALM
    if calm.sum() < FEWEST_CALM:
        calm = size <= np.sort(size)[min(max(len(size) // 3, FEWEST_CALM), len(size)) - 1]
    z = z - np.median(z[calm])
    x = np.sign(level) * np.clip(size - CALM, 0, 1)
    along, weight = np.bincount(visit, x * z), np.bincount(visit, x**2)
    total = weight.sum()
    n = total**2 / np.sum(weight**2) if total > 0 else 0.0
    if n < FEWEST_CHANGED:
        return NO_TEST
    slope = along.sum() / total
    between = np.sum((along - slope * weight) ** 2) * n / (n - 1)
    error = np.sqrt(max(between, total * max(np.mean(z[calm] ** 2), 0.1)))
    return float(min(2 * student.sf(abs(slope) * total / error, n - 1), 1.0))


# -------------------------------------------------------------- comparison with constant stars


@lru_cache(maxsize=1)
def constant_stars() -> dict:
    """The signs in constant stars, and the sums they reach."""
    return json.loads(files("varixp").joinpath("data/screen.json").read_text("utf-8"))


def in_sigma(name: str, value, g_mag, bp_rp, table: dict | None = None):
    """A sign in units of its spread among constant stars of the same brightness and colour."""
    table = table or constant_stars()
    for axis, x in (("g_mag", g_mag), ("bp_rp", bp_rp)):
        own = table[axis]
        low, middle, high = (np.interp(x, own["at"], own[name][k]) for k in range(3))
        value = value - middle
        value = np.where(value > 0, value / (high - middle), value / (middle - low))
    return value


def share_of_constant_stars(sigmas, table: dict | None = None):
    """Share of constant stars whose three signs, along the first axis, add up to as much."""
    tail = (table or constant_stars())["chance"]
    total = np.sqrt(np.sum(np.maximum(sigmas, 0.0) ** 2, axis=0))
    inside = np.exp(np.interp(total, tail["total"], np.log(tail["share"])))
    beyond = tail["share"][-1] * np.exp((tail["total"][-1] - total) / tail["scale"])
    return np.where(total > tail["total"][-1], beyond, inside)


def score(signs: Signs, g_mag: float, bp_rp: float) -> tuple[float, list[str]]:
    """``(score, names of the clear signs)``. A score of 3 is reached by 1 constant star in 1000.

    The score is minus the decimal logarithm of that share. In a star that changes its brightness
    enough for the second test, the better of the two counts, and the share is doubled for having
    had two chances.
    """
    sigmas = {name: float(in_sigma(name, getattr(signs, name), g_mag, bp_rp)) for name in COMPARED}
    compared = float(share_of_constant_stars(np.array(list(sigmas.values()))))
    best = max(min(compared, signs.brightness), 10**-HIGHEST)
    tests = 1 if signs.brightness == NO_TEST else 2
    chance = 1 - (1 - best) ** tests if best > 1e-6 else tests * best
    clear = [name for name, value in sigmas.items() if value > CLEAR]
    clear += ["brightness"] if signs.brightness < 2 * student.sf(CLEAR, 1e6) else []
    return float(-np.log10(chance)), clear
