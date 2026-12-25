"""What makes a star change: its temperature, its size, dust, spots, extra hot light or a line?

Each cause changes the spectrum in its own way. Model atmospheres, the extinction curve and black
bodies say how, and ESA's model of the instrument says what Gaia records of it. The causes then
compete: each predicts the colour of visits that it has not seen, and the best prediction wins.

* A cause that works alone also fixes how much light is gained or lost. The brightness of a transit
  then gives its colour, with nothing left to adjust from transit to transit. This tells causes
  apart far better than the shape of the change does, because most shapes look alike.
* Pulsating stars change temperature and size at the same time, each with its own rhythm. Such a
  change of temperature follows the time pattern of the fit, and the brightness is left free.

Only colours are compared, and the brightness of each transit has no weight of its own. H alpha and
H beta are left out, because emission lines come and go for reasons of their own.

A cause whose models end before the change that it would need was not really tried. It is then never
ruled out, so a cool star seldom gets a single answer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from ..core import BANDS, BandSpectrum, RatioFit, Result, visit_labels, wavelength_basis
from ..dispersion import to_wavelength
from ..model.ratio import _Measured
from ..model.reduction import _g_integrals, reduce_transits
from ..model.select import (
    CAUCHY,
    CONSTANT_TAU,
    N_FOLDS,
    excess_scatter,
    folds_of,
    robust_loss,
)
from ..model.timebases import Eclipses
from ..products import lines as spectral_lines  # as a module, because it imports this package
from .atmospheres import OPTICAL
from .dust import extinction_curve
from .fit import N_OPTICAL, StarModel, StarParameters
from .functions import Functions

CAUSES = ("temperature", "size", "dust", "spots", "hot light", "line")
NOTHING = "size"  # the cause without a change of colour

RULED_OUT = 2.5  # errors, by which the best cause must predict better
WORTH = 9.0  # difference of the total loss below which no cause is ruled out
SECOND_CHANGE = 1.0  # errors, by which a second change must improve on a change of size alone
UNEXPLAINED = 3.0  # errors, by which a free change must predict better than the best cause
MOST = 0.85  # share of the change that a cause must explain if a free change predicts better
STRONG_LINES = ("H alpha", "H beta")
CLOSE = 0.3  # smallest share that makes a cause the closest one, if none is enough
LINE_P = 0.005  # p-value below which one of them is said to change

N_GRID, N_FUNCTIONS, N_SMOOTH = 90, 22, 5
BESIDE = (0.0, -6.0, 6.0)  # nm from each line. Together they follow its width as well
FAINTEST = 0.003  # of the peak of BP and RP. H alpha lies near the end of BP, in faint light
SPAN = (0.3, 3.0)  # changes of brightness that the functions of wavelength must describe
STARS = (0.05, 0.3, 0.7, 0.95)  # places in the order of temperature of other possible stars
RV = (2.0, 2.3, 2.7, 3.1, 3.6, 4.3, 5.2, 6.5)
SPOTS = (0.65, 0.7, 0.75, 0.8, 0.85)  # temperature of the spots, relative to the star
HOT = (4500, 5000, 5600, 6300, 7100, 8000, 9000, 10500, 12500, 15000, 19000, 25000, 40000, 100000)
BLUE, RED = (400, 500), (750, 900)  # nm, as in the light curves of a fit
HOTTER = 1.25  # how much hotter than the star the extra light must be
SPOTS_MOST = 0.5  # largest change of the area that spots cover
SPOTS_USUAL = 0.75  # without models as cool as these, spots were not really tried
WARMER = 0.7  # largest change of ln(temperature) either way
SIZE_MOST = 1.5  # largest change of radius beside a change of temperature
TAUS = (0.03, 0.1, 0.3, 1.0)  # prior widths of a change that follows the time pattern
N_CONSTANTS = 4  # smooth corrections of the steady colour, the same for all causes
LINE_FREEDOM = 1e2  # variance along a line that is left out
COOL = 4000.0  # K, below which the models are poor
ROUGH = 0.1  # model error of the star from which the answer deserves a warning
FEW_VISITS = 10


@dataclass
class Cause:
    """How well one cause predicts the changes of a star."""

    name: str
    loss: np.ndarray | None = None  # (n,) held-out loss of each transit
    possible: bool = True  # not ruled out
    behind: float = 0.0  # errors, how much worse than the best cause it predicts
    share: float = np.nan  # of the change of colour that it explains, if there is one
    size_change: float = 1.0  # largest radius over the smallest
    swing: float = 0.0  # change of the cause between the extremes, in units of its own
    kind: float | None = None  # Rv, relative temperature of the spots, or K of the hot light
    track: tuple[np.ndarray, np.ndarray] | None = None  # brightness, and blue over red
    why: str = ""  # it is ruled out, if not by its predictions, or which line changes
    tried: bool = True  # whether the models reach far enough to judge it
    limit: str = ""  # why they do not

    @property
    def detail(self) -> str:
        """The change that this cause needs, in words."""
        if not self.tried:
            return self.limit
        if self.loss is None:
            return self.why if self.possible else ""
        size = f"size by a factor of {self.size_change:.2f}"
        if self.name == "temperature":
            text = f"temperature by {100 * np.expm1(self.swing):.1f}%"
            return f"{text} and {size}" if self.size_change > 1 else text
        if self.name == "dust":
            return f"extinction A0 by {self.swing:.2g} mag with Rv = {self.kind:g}"
        if self.name == "spots":
            return f"cover by {100 * self.swing:.0f}% of the star, with spots at {self.kind:g} T"
        if self.name == "hot light":
            share = 100 * self.swing
            share = f"{share:.0f}" if share >= 10 else f"{share:.2g}"
            return f"light of {self.kind:.0f} K by {share}% of the star's own"
        return size

    @property
    def state(self) -> str:
        """Whether it is possible, in words."""
        if self.possible:
            return "possible" if self.tried else "not tried"
        return f"ruled out ({self.why or f'{self.behind:.1f} sigma'})"


@dataclass(eq=False, repr=False)
class Explanation(Result):
    """The possible causes of a change, best first. ``answer`` is ``None`` if one cannot tell."""

    source_id: int
    causes: list[Cause]
    unexplained: bool  # a free change predicts far better than any cause that was tried
    supported: bool  # whether the fit supports a change of colour
    lines: dict[str, float]  # p-value that each line keeps its strength
    transit_id: np.ndarray
    brightness: np.ndarray  # (n,) in G, relative to the steady spectrum
    colour: np.ndarray  # (n,) 400-500 nm over 750-900 nm, relative to the steady spectrum
    colour_error: np.ndarray
    warnings: list[str] = field(default_factory=list)

    def __getitem__(self, name: str) -> Cause:
        for cause in self.causes:
            if cause.name == name:
                return cause
        raise KeyError(f"{name!r} is not one of {', '.join(c.name for c in self.causes)}.")

    @property
    def possible(self) -> list[str]:
        """The causes that are not ruled out, best first. Those that were not tried come last."""
        return [c.name for c in self.causes if c.possible]

    @property
    def answer(self) -> str | None:
        """The only cause that is left, or ``None`` if there are several or none is enough."""
        left = self.possible
        return left[0] if len(left) == 1 and not self.unexplained else None

    @property
    def headline(self) -> str:
        """The answer in a few words."""
        left = self.possible
        if self.unexplained:
            tried = [name for name in left if self[name].tried]
            which = "these causes" if tried == left else "the causes that could be tried"
            text = f"None of {which} explains the change"
            close = self.causes[0].share > CLOSE
            return f"{text}. Closest: {_either(tried)}" if close else text
        if self.answer:
            line = f" ({self.causes[0].why})" if self.answer == "line" else ""
            return f"Most likely cause: {_NAMES[self.answer]}{line}"
        return f"Cannot tell: {_either(left)}"

    def state(self, cause: Cause) -> str:
        """Whether a cause is possible, in words."""
        enough = not (self.unexplained and cause.possible and cause.tried)
        return cause.state if enough else "not enough"

    def __repr__(self) -> str:
        return f"<varixp.Explanation Gaia DR4 {self.source_id}: {self.headline}>"

    def __str__(self) -> str:
        rows = []
        for c in self.causes:
            share = "" if np.isnan(c.share) else f"explains {100 * np.clip(c.share, 0, 1):3.0f}%"
            rows.append(f"  {c.name:<12}{share:<15}{self.state(c):<24}{c.detail}".rstrip())
        return "\n".join([f"{self.headline}.", *rows, *self.warnings])


_NAMES = {
    "temperature": "temperature",
    "size": "size, or anything else that changes all colours alike",
    "dust": "dust",
    "spots": "cool spots",
    "hot light": "extra hot light",
    "line": "a spectral line",
}


def _either(names: list[str]) -> str:
    names = [n if n == "size" else _NAMES[n] for n in names]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} or {names[-1]}"


# ------------------------------------------------------------------------------ what causes do


def black_body(teff: float) -> np.ndarray:
    """Spectrum in any unit at the optical wavelengths of the models."""
    return OPTICAL**-5.0 / np.expm1(1.4388e7 / OPTICAL / teff)


class _Track(NamedTuple):
    """What one version of a cause does to the spectrum as its strength ``x`` grows."""

    kind: float | None
    x: np.ndarray  # (m,), zero in the steady state
    curves: np.ndarray  # (m, 2 n) recorded spectrum over the steady one
    brightness: np.ndarray  # (m,) in G, relative to the steady state
    ends: tuple[str, str] = "", ""  # why the first and the last ``x`` are no larger


def _as_fitted(coefficients: np.ndarray, fit: RatioFit) -> np.ndarray:
    """DR4 coefficients ``(..., 106)`` on the system of the steady spectrum that was fitted."""
    out = []
    for band, part in zip(BANDS, np.split(coefficients, [51], axis=-1), strict=True):
        to_official = fit.steady.to_official.get(band)
        out.append(part if to_official is None else np.linalg.solve(to_official, part.T).T)
    return np.concatenate(out, axis=-1)


def _tracks(star: StarParameters, fit: RatioFit, functions: Functions) -> dict[str, list[_Track]]:
    """Every version of every cause that the models reach."""
    model = StarModel(star.data, rv=star.rv, grid=star.grid)
    see, g = model.operator[:106], np.concatenate([_g_integrals()[b] for b in BANDS])

    def recorded(flux):  # and its brightness in G
        c = flux @ see.T
        return functions.recorded(_as_fitted(c, fit)), c @ g

    def track(kind, x, flux, base, ends=("", "")):
        (light, total), (light0, total0) = recorded(flux), recorded(base)
        return _Track(kind, x, light / light0, total / total0, ends)

    stars = _plausible(star)
    lowest, highest = model.low[0], model.high[0]
    out = {"temperature": [], "dust": [], "spots": [], "hot light": []}

    warmer = np.linspace(-WARMER, WARMER, 141)
    covered = np.linspace(-0.8, 0.8, 81)
    for i, p in enumerate(stars):
        base = model.flux(p)[0]
        known = (p[0] + warmer >= lowest) & (p[0] + warmer <= highest)
        x = warmer[known]
        states = np.repeat(p[None], len(x), axis=0)
        states[:, 0] += x
        ends = tuple(
            "" if known[side] else _the_end(end) for side, end in ((0, lowest), (-1, highest))
        )
        out["temperature"].append(track(None, x, model.flux(states), base, ends))
        for ratio in SPOTS if i in (0, 1, len(stars) - 1) else ():
            cooler = p.copy()
            cooler[0] += np.log(ratio)
            if cooler[0] >= lowest:
                part = covered[:, None]
                flux = base * (1 - part) + part * model.flux(cooler)[0]
                out["spots"].append(track(ratio, covered, flux, base))

    p, base = stars[0], model.flux(stars[0])[0]
    mag = np.linspace(-3, 8, 221)
    for rv in RV:
        dimming = -0.4 * np.log(10) * extinction_curve(model.grid.wavelength, rv)
        out["dust"].append(track(rv, mag, base * np.exp(mag[:, None] * dimming), base))

    # Extra light is compared with the star as it is seen, not with its model.
    seen = np.concatenate([fit.steady.official(b)[0] for b in BANDS]) @ g
    steady = np.concatenate([fit.steady.coefficients[b] for b in BANDS])
    share = np.r_[np.linspace(-0.9, 1, 96), np.geomspace(1.05, 100, 80)]
    for teff in HOT:
        if teff >= HOTTER * np.exp(p[0]):
            flux = np.r_[black_body(teff), np.zeros(len(base) - N_OPTICAL)]
            light, total = recorded(flux * np.exp(p[3] * model.dimming))
            added = share[:, None] * light / functions.recorded(steady) * seen / total
            out["hot light"].append(_Track(teff, share, 1 + added, 1 + share))
    return out


def _plausible(star: StarParameters) -> list[np.ndarray]:
    """The best star, and others from cool to hot that its spectrum allows."""
    order = np.argsort(star.chain[:, 0])
    others = [star.chain[order[int(place * len(order))]] for place in STARS]
    return [p[:5].copy() for p in (star.best, *others)]


def _the_end(log_teff: float) -> str:
    return f"the models end at {np.exp(log_teff):.0f} K"


def _no_spots(star: StarParameters) -> str:
    """Why cool spots cannot be judged, if the models are not cool enough for them."""
    lowest = np.log(star.grid.limits()[0, 0])
    coolest = min(p[0] for p in _plausible(star))
    return _the_end(lowest) if coolest + np.log(SPOTS_USUAL) < lowest else ""


def _lines(functions: Functions, fit: RatioFit) -> np.ndarray:
    """What H alpha and H beta, and lines right beside them, do to the recorded spectrum."""
    steady = np.concatenate([fit.steady.coefficients[b] for b in BANDS])
    places = [w + d for name in STRONG_LINES for w in spectral_lines.LINES[name] for d in BESIDE]
    parts = [spectral_lines.recorded_line({w: 1.0}) for w in places]
    light = _as_fitted(np.array([np.concatenate([p[b] for b in BANDS]) for p in parts]), fit)
    curves = functions.recorded(light) / functions.recorded(steady)
    return curves / np.abs(curves).max(axis=1, keepdims=True)


def _describe(functions: Functions, tracks: dict[str, list[_Track]], lines: np.ndarray) -> None:
    """Choose functions of wavelength that can follow all causes, and both lines exactly."""
    nm = np.concatenate([to_wavelength(b, functions.edges[b]) for b in BANDS])
    library = []
    for track in (t for versions in tracks.values() for t in versions):
        inside = np.flatnonzero((track.brightness > SPAN[0]) & (track.brightness < SPAN[1]))
        curves = track.curves[inside[:: max(1, len(inside) // 8)]]
        library.append(curves / curves.mean(axis=1, keepdims=True) - 1)
    first = np.vstack([np.ones(len(nm)), wavelength_basis(nm, N_SMOOTH).T[1:], lines])
    functions.span(first, np.concatenate(library), N_FUNCTIONS)


# ------------------------------------------------------------------------------ what Gaia saw


class _Colours:
    """The colour of every transit, and how badly any other colour fits it.

    A colour ``c`` holds the strengths of all functions of wavelength but the first, in units of
    the first. Its misfit is ``c W c + 2 v c + k``, after scaling the transit to fit it best.
    """

    def __init__(self, spectra, fit: RatioFit, functions: Functions, lines: np.ndarray, anchor):
        reduced = reduce_transits(spectra, fit.steady, (N_SMOOTH,), own=functions.at)
        used = np.isin(reduced.transit_id, fit.transit_id[fit.used])
        self.reduced = reduced = reduced.subset(used)
        self.time, self.folds = reduced.time, folds_of(reduced.time)
        self.visits = visit_labels(self.time)
        # The constant comes first: the parameters of the star need not hold where the pattern is 0.
        self.pattern = np.column_stack([np.ones(len(self.time)), fit.timebasis.design(self.time)])
        self.prior_scale = np.r_[1.0, fit.timebasis.prior_scale()]
        self.brightness = _Measured.build(reduced, N_SMOOTH, anchor).brightness
        noise = np.linalg.pinv(reduced.P["own"], rcond=1e-11, hermitian=True)
        a = np.einsum("nkl,nl->nk", noise, reduced.b["own"])
        self.ratio = a / a[:, :1]
        self.noise = noise / a[:, :1, None] ** 2
        self.freedom = a.shape[1] - 1 - len(lines)
        self.weight = np.ones(len(self.time))
        self._weigh(LINE_FREEDOM * lines.T @ lines)

    def _weigh(self, free: np.ndarray) -> None:
        """Errors that include the scatter between transits, as a free fit leaves it.

        ``free`` is the extra variance along the lines, which takes them out of the comparison.
        """
        self._adopt(free + 1e-5 * np.eye(len(free)))
        for _ in range(4):
            fitted = self.free_fit(0.3)
            left = self.ratio[:, 1:] - fitted
            terms = min(self.pattern.shape[1], len(left) / 2)
            self._adopt(excess_scatter(left, self.noise[:, 1:, 1:], terms) + free)
            self.weight = 1 / (1 + self.misfit(fitted) / self.freedom / CAUCHY**2)

    def _adopt(self, scatter: np.ndarray) -> None:
        total = self.noise.copy()
        total[:, 1:, 1:] += scatter
        inverse = np.linalg.inv(total)
        along = np.einsum("nkl,nl->nk", inverse, self.ratio)
        size = np.einsum("nk,nk->n", self.ratio, along)
        W = inverse - along[:, :, None] * along[:, None, :] / size[:, None, None]
        self.W, self.v, self.k = W[:, 1:, 1:], W[:, 1:, 0], W[:, 0, 0]

    def misfit(self, colour: np.ndarray) -> np.ndarray:
        square = np.einsum("nk,nkl,nl->n", colour, self.W, colour)
        return square + 2 * np.einsum("nk,nk->n", self.v, colour) + self.k

    def loss(self, colour: np.ndarray) -> np.ndarray:
        return self.freedom * robust_loss(self.misfit(colour) / self.freedom)

    def free_fit(self, tau: float, held_out: bool = False) -> np.ndarray:
        """Colours if every function follows the time pattern in its own way."""
        X, width = self.pattern, tau * self.prior_scale
        width[0] = CONSTANT_TAU
        n, k = X.shape[1], self.W.shape[1]
        ridge = np.kron(np.diag(width**-2.0), np.eye(k))
        out = np.empty((len(X), k))
        for fold in range(N_FOLDS if held_out else 1):
            m = self.folds != fold if held_out else np.ones(len(X), bool)
            w = X[m] * self.weight[m, None]
            normal = np.einsum("np,nq,nkl->pkql", w, X[m], self.W[m], optimize=True)
            right = -np.einsum("np,nk->pk", w, self.v[m]).ravel()
            theta = np.linalg.solve(normal.reshape(n * k, n * k) + ridge, right).reshape(n, k)
            rest = ~m if held_out else m
            out[rest] = X[rest] @ theta
        return out


class _Rival:
    """One version of a cause, as colours along its track."""

    def __init__(self, track: _Track, functions: Functions):
        self.track, self.x = track, track.x
        c = functions.coefficients(track.curves)
        colour = c[:, 1:] / c[:, :1]
        i = np.abs(self.x).argmin()
        self.colours = colour - colour[i]
        i = np.clip(i, 1, len(self.x) - 2)  # the star itself may be at the end of the models
        change = np.linalg.norm((colour[i + 1] - colour[i - 1])[:N_CONSTANTS])
        self.unit = (self.x[i + 1] - self.x[i - 1]) / max(change, 1e-9)  # changes a colour by one

    def at(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Colours and their derivatives."""
        x = np.clip(x, self.x[0], self.x[-1])
        i = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, len(self.x) - 2)
        slope = (self.colours[i + 1] - self.colours[i]) / (self.x[i + 1] - self.x[i])[:, None]
        return self.colours[i] + (x - self.x[i])[:, None] * slope, slope

    def of_brightness(self, brightness: np.ndarray) -> np.ndarray:
        """The strength that gives this brightness, if the cause works alone."""
        g = self.track.brightness
        sign = np.sign(g[-1] - g[0])
        return np.interp(sign * brightness, sign * g, self.x)

    def beyond(self, x: np.ndarray) -> str:
        """Why the models cannot follow these strengths, if they cannot."""
        low, high = _range(x)
        first, last = self.track.ends
        return (first if low <= self.x[0] else "") or (last if high >= self.x[-1] else "")


def _predict(data: _Colours, rival: _Rival | None, x=None, tau=None):
    """Colours of each fold from the others, and the strengths ``x`` of the cause.

    The strengths are either given or follow the time pattern, with a prior of width ``tau``. The
    steady colour may be a little wrong, so a few smooth constants are always free.
    """
    n, k = data.v.shape
    c = np.arange(N_CONSTANTS)
    free = x is None and rival is not None
    X = data.pattern if free else np.empty((n, 0))
    prior = np.full(N_CONSTANTS, CONSTANT_TAU**-2)
    if free:
        prior = np.r_[prior, (tau * rival.unit * data.prior_scale) ** -2.0]
    out, strengths = np.zeros((n, k)), np.zeros((N_FOLDS, n))

    def colours(theta, m):
        if rival is None:
            colour, slope = np.zeros((m.sum(), k)), None
        else:
            colour, slope = rival.at(X[m] @ theta[N_CONSTANTS:] if free else x[m])
        colour[:, c] += theta[:N_CONSTANTS]
        return colour, slope

    for fold in range(N_FOLDS):
        m = data.folds != fold
        W, v, w, H = data.W[m], data.v[m], data.weight[m], X[m]
        theta = np.zeros(len(prior))
        for _ in range(10 if free else 1):
            colour, slope = colours(theta, m)
            pull = np.einsum("nkl,nl->nk", W, colour) + v
            normal, right = np.zeros((len(prior),) * 2), np.zeros(len(prior))
            normal[np.ix_(c, c)] = np.einsum("n,nij->ij", w, W[:, c][:, :, c])
            right[c] = -(w @ pull[:, c])
            if free:
                along = np.einsum("nkl,nl->nk", W, slope)
                size = w * np.einsum("nk,nk->n", slope, along)
                normal[N_CONSTANTS:, N_CONSTANTS:] = (H.T * size) @ H
                cross = (along[:, c] * w[:, None]).T @ H
                normal[:N_CONSTANTS, N_CONSTANTS:] = cross
                normal[N_CONSTANTS:, :N_CONSTANTS] = cross.T
                right[N_CONSTANTS:] = -H.T @ (w * np.einsum("nk,nk->n", slope, pull))
            step = np.linalg.solve(normal + np.diag(prior), right - prior * theta)
            theta = theta + step
            if np.abs(step).max() < 1e-4:
                break
        out[~m] = colours(theta, ~m)[0]
        if free:
            strengths[fold] = X @ theta[N_CONSTANTS:]
    return out, strengths.mean(axis=0) if free else x


# ---------------------------------------------------------------------------------- the ranking


def _range(x: np.ndarray) -> tuple[float, float]:
    """Nearly the extremes, without the odd transit."""
    low, high = np.percentile(x, [3, 97])
    return float(low), float(high)


def _alone(data: _Colours, name: str, rivals: list[_Rival]) -> tuple[Cause, _Rival] | None:
    """The best version of a cause whose strength follows from the brightness."""
    best, limit = None, ""
    for rival in rivals:
        x = rival.of_brightness(data.brightness)
        limit = limit or rival.beyond(x)
        low, high = _range(x)
        if name == "spots" and high - low > SPOTS_MOST:
            continue
        loss = data.loss(_predict(data, rival, x)[0])
        if best is None or loss.mean() < best[0].loss.mean():
            cause = Cause(name, loss, swing=high - low, kind=rival.track.kind)
            best = cause, rival
    if best:
        best[0].limit = limit
    return best


def _with_size(data: _Colours, name: str, rivals: list[_Rival]) -> tuple[Cause, _Rival] | None:
    """The best version of a cause that follows the time pattern while the size changes too."""
    best, limit = None, ""
    for rival in rivals:
        for tau in TAUS:
            colour, x = _predict(data, rival, tau=tau)
            limit = limit or rival.beyond(x)
            other = np.maximum(data.brightness, 1e-3)
            other = other / np.interp(x, rival.x, rival.track.brightness)
            low, high = _range(np.sqrt(other))
            if high > SIZE_MOST * low:
                continue
            loss = data.loss(colour)
            if best is None or loss.mean() < best[0].loss.mean():
                a, b = _range(x)
                best = Cause(name, loss, size_change=high / low, swing=b - a), rival
    if best:
        best[0].limit = limit
    return best


def _behind(loss: np.ndarray, best: np.ndarray, visits: np.ndarray) -> tuple[float, float]:
    """How much more one prediction loses than another, in all and in errors, over the visits."""
    more = np.bincount(visits, loss - best)
    error = more.std(ddof=1) * np.sqrt(len(more))
    return float(more.sum()), float(more.sum() / max(error, 1e-9))


def _far(loss, best, visits, errors: float) -> bool:
    total, sigma = _behind(loss, best, visits)
    return total > WORTH and sigma > errors


def check_pattern(fit: RatioFit) -> None:
    """Refuse eclipses, which are a cause of their own."""
    if isinstance(fit.timebasis, Eclipses):
        raise ValueError(
            "The eclipses already explain this change: one star hides the other. Use "
            "`binary_parameters()` for the temperatures and radii of both."
        )


def explain_change(
    spectra: list[BandSpectrum],
    fit: RatioFit,
    star: StarParameters,
    anchor: Mapping[int, tuple[float, float]] | None = None,
) -> Explanation:
    """Rank the possible causes of the change that ``fit`` describes.

    ``star`` holds the steady parameters of the star, and ``anchor`` its G photometry as for
    :func:`~varixp.model.fit_ratio`. A cause is ruled out if another one predicts visits better by
    2.5 errors, unless its models end before the change that it needs. Without a supported change of
    colour, a change of size is never ruled out.
    """
    check_pattern(fit)
    functions = Functions(fit.steady, N_GRID, FAINTEST)
    tracks, lines = _tracks(star, fit, functions), _lines(functions, fit)
    _describe(functions, tracks, lines)
    data = _Colours(spectra, fit, functions, functions.coefficients(lines)[:, 1:], anchor)

    causes = _compete(data, functions, tracks, _no_spots(star))
    size = next(c for c in causes if c.name == NOTHING)
    free = [data.loss(data.free_fit(tau, held_out=True)) for tau in TAUS]
    free = min(free, key=np.mean)
    unexplained = _rank(causes, size, free, data.visits, fit.verdict.supported)
    causes.sort(key=lambda c: not c.tried)
    steady = size.possible and not unexplained  # the smooth colour may well be constant
    if not fit.verdict.supported:
        size.possible = True
    lines = {name: _p_value(spectra, fit, name) for name in STRONG_LINES}
    changed = [name for name, p in lines.items() if p < LINE_P]
    warnings = _cautions(fit, star, data.visits)
    if changed and steady:
        for cause in causes:
            cause.possible, cause.why = False, "a line changes, the rest does not"
        causes.insert(0, Cause("line", why=min(changed, key=lines.get)))
    elif changed:
        warnings.append(
            f"{' and '.join(changed)} {'changes' if len(changed) == 1 else 'change'} as well, "
            "against the light next to the line. The ranking leaves this out."
        )
    return Explanation(
        source_id=fit.source_id,
        causes=causes,
        unexplained=unexplained,
        supported=fit.verdict.supported,
        lines=lines,
        transit_id=data.reduced.transit_id,
        **_seen(data, functions),
        warnings=warnings,
    )


def _compete(data: _Colours, functions: Functions, tracks: dict, no_spots: str) -> list[Cause]:
    """The best version of every cause, best cause first."""
    nm = np.concatenate([to_wavelength(b, functions.edges[b]) for b in BANDS])
    low, high = _range(np.sqrt(np.maximum(data.brightness, 0)))
    size = Cause(NOTHING, data.loss(_predict(data, None)[0]), size_change=high / low)
    size.track = np.array([1e-3, 1e3]), np.ones(2)
    too_deep = low**2 < (1 - SPOTS_MOST) * high**2  # even for spots without any light
    out = [size]
    for name, versions in tracks.items():
        rivals = [_Rival(t, functions) for t in versions]
        best = _alone(data, name, rivals)
        if name == "temperature":
            both = _with_size(data, name, rivals)
            needed = both and _behind(size.loss, both[0].loss, data.visits)[1] >= SECOND_CHANGE
            limit = best[0].limit or (both[0].limit if both else "")
            if needed and both[0].loss.mean() < best[0].loss.mean():
                best = both
            best[0].limit = limit
        if name == "spots" and best:
            best[0].limit = no_spots
        if best:
            cause, rival = best
            cause.track = rival.track.brightness, _blue_over_red(rival.track.curves, nm)
            out.append(cause)
        elif no_spots and not too_deep:  # only spots can be missing
            out.append(Cause(name, tried=False, limit=no_spots))
        else:
            why = f"more than {100 * SPOTS_MOST:.0f}% of the star"
            out.append(Cause(name, possible=False, why=why))
    return sorted(out, key=lambda c: np.inf if c.loss is None else c.loss.mean())


def _rank(causes: list[Cause], size: Cause, free: np.ndarray, visits, supported: bool) -> bool:
    """Judge every cause against the best one. True if a free change is better than all of them."""
    best = causes[0]
    ideal = min(free, best.loss, key=np.mean)
    changes = supported and _far(size.loss, ideal, visits, RULED_OUT)
    for cause in causes:
        if cause.loss is None:
            continue
        cause.behind = _behind(cause.loss, best.loss, visits)[1]
        cause.possible = not _far(cause.loss, best.loss, visits, RULED_OUT)
        if not cause.possible and cause.limit:
            cause.possible, cause.tried, cause.track = True, False, None
        elif changes:
            cause.share = float((size.loss - cause.loss).sum() / (size.loss - ideal).sum())
    return bool(supported and _far(best.loss, free, visits, UNEXPLAINED) and best.share < MOST)


def _p_value(spectra, fit: RatioFit, line: str) -> float:
    try:
        return spectral_lines.line_curve(spectra, fit, line).p_value
    except ValueError:  # too few transits show it
        return np.nan


def _cautions(fit: RatioFit, star: StarParameters, visits: np.ndarray) -> list[str]:
    """Why the answer may be worth less than it seems."""
    out, n = [], visits.max() + 1
    if not fit.verdict.supported:
        out.append("The fit supports no change of colour, so a change of size cannot be ruled out.")
    if star["teff"] < COOL:
        out.append(f"Models are poor for stars below {COOL:.0f} K, so the ranking may be wrong.")
    elif star.model_error > ROUGH:
        out.append(
            f"The best model misses the spectrum by {100 * star.model_error:.0f}%, so the ranking "
            "may be wrong."
        )
    if n < FEW_VISITS:
        out.append(f"Gaia saw this star in {n} visits only, too few for a reliable ranking.")
    return out


def _blue_over_red(curves: np.ndarray, nm: np.ndarray) -> np.ndarray:
    blue, red = (curves[..., (nm > a) & (nm < b)].mean(axis=-1) for a, b in (BLUE, RED))
    return blue / red


def _seen(data: _Colours, functions: Functions) -> dict:
    """Brightness and colour of each transit."""
    nm = np.concatenate([to_wavelength(b, functions.edges[b]) for b in BANDS])
    colour = _blue_over_red(data.ratio @ functions.values, nm)
    step = 1e-4  # the colour hardly bends, so a difference is as good as a derivative
    moved = data.ratio[:, None] + step * np.eye(data.ratio.shape[1])
    slope = (_blue_over_red(moved @ functions.values, nm) - colour[:, None]) / step
    error = np.sqrt(np.einsum("nk,nkl,nl->n", slope, data.noise, slope))
    return {"brightness": data.brightness, "colour": colour, "colour_error": error}
