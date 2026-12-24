"""Temperature, extinction, radius and luminosity of a star from its calibrated spectrum."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import expit

from ..core import BANDS, Result, SteadySpectrum
from ..products.spectra import correct_coefficients, mean_coefficients
from .atmospheres import INFRARED_END, OPTICAL, AtmosphereGrid, load_grid
from .dust import extinction_curve
from .dustmap import MapExtinction
from .infrared import ZERO_FLUX, InfraredData, filter_matrix
from .response import response

N_OPTICAL = len(OPTICAL)
SUN_TEFF, SUN_LOGG = 5772.0, 4.438
R_SUN, PARSEC = 6.957e8, 3.0856776e16  # m
NAMES = ("teff", "logg", "metallicity", "a0", "angular_radius", "distance")
METALLICITY_PRIOR = (-0.1, 0.35)
MASS_SPREAD = 0.3  # dex, how far a mass may lie from what is usual at that brightness
ERROR_LENGTHS = (8.0, 100.0)  # nm, over which model errors are alike: lines, and the overall slope
# Mismatch between GaiaXPy's simulator and real spectra, as a fraction of the largest coefficient,
# and the order over which it fades. Measured on 27 bright stars with well-known models.
INSTRUMENT_FLOOR = {"bp": (0.0015, 40), "rp": (0.0011, 35)}
OVERLAP, OVERLAP_ERROR = (625.0, 690.0), 0.3  # nm, and the error of VariXP's spectra there
MIN_PARALLAX_SNR = 5.0
NO_RADIUS = (
    "No radius or luminosity: they need a parallax of at least 5 times its error. Pass "
    "`parallax=(value, error)` in mas if you know the distance."
)
RIVAL_LIMIT = 8.0  # in log probability, how much worse a second solution may be
DUST_NEARBY, DUST_PER_KPC = 0.03, 1.5  # mag, typical A0 without other knowledge
DUSTY = 1.0  # mag, A0 in the dust map above which it may be far too low
COOL, COOL_WIDTH = 4300.0, 50.0  # K, below this the models misfit, and A0 hides part of it
STEPS = np.array([1e-3, 0.02, 0.02, 5e-3, 1e-3, 1e-3])  # for derivatives
STARTS = ((4200.0, 0.2), (5800.0, 0.3), (5800.0, 2.0), (9000.0, 0.5), (15000.0, 2.0))  # K, mag
MOST_DUST = 30.0  # mag of A0
SCAN = (24, np.r_[np.linspace(0, 6, 13), np.arange(7.0, 19)])  # temperatures, and A0 in mag
N_SCANNED = 3  # starts taken from each scan


def measured(name: str, pair, low: float = -np.inf, high: float = np.inf):
    """``pair`` as ``(value, error)``, checked. ``name`` is the option it was given as."""
    if pair is None or isinstance(pair, MapExtinction):
        return pair
    try:
        value, error = (float(x) for x in pair)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be (value, error), not {pair!r}.") from None
    if not np.isfinite(value) or not 0 < error < np.inf:
        raise ValueError(
            f"{name} must be (value, error) with an error above zero, not ({value:g}, {error:g}). "
            "Use a small error, such as 0.001, to hold it fixed."
        )
    if not low <= value <= high:
        raise ValueError(f"{name} must lie between {low:g} and {high:g}, not {value:g}.")
    return value, error


def usable_parallax(pair) -> tuple[float, float] | None:
    """The parallax if it gives a distance, otherwise None."""
    pair = measured("parallax", pair)
    return None if pair is None or pair[0] < MIN_PARALLAX_SNR * pair[1] else pair


@dataclass
class CoefficientData:
    """A mean spectrum as DR4 coefficients on the released system, BP then RP."""

    coefficients: np.ndarray  # (106,)
    covariance: np.ndarray  # (106, 106)
    averages_transits: bool = True  # ESA's mean does. VariXP's steady spectrum does not
    overlap_error: float = 0.0  # fractional error where BP meets RP

    @classmethod
    def from_esa(cls, table) -> CoefficientData:
        """From the table of :func:`varixp.io.fetch_mean_spectrum`."""
        return cls._join(mean_coefficients(table))

    @classmethod
    def from_steady(cls, steady: SteadySpectrum) -> CoefficientData:
        """From VariXP's own steady spectrum, which is less certain from 625 to 690 nm."""
        bands = {
            band: (correct_coefficients(band, c), v)
            for band, (c, v) in ((band, steady.official(band)) for band in BANDS)
        }
        out = cls._join(bands)
        out.averages_transits, out.overlap_error = False, OVERLAP_ERROR
        return out

    @classmethod
    def _join(cls, bands: dict) -> CoefficientData:
        return cls(
            np.concatenate([bands[b][0] for b in BANDS]),
            block_diag(*(bands[b][1] for b in BANDS)),
        )


@dataclass(repr=False)
class StarParameters(Result):
    """Posterior of a star's parameters. ``summary`` holds medians and 68% limits."""

    samples: dict[str, np.ndarray]
    summary: dict[str, tuple[float, float, float]]  # name -> median, low, high
    best: np.ndarray  # best fit: ln T, log g, [M/H], A0, ln(R/d), and ln d with a parallax
    chain: np.ndarray  # samples in the same order
    model_error: float  # fractional mismatch between model and star that the fit adopted
    data: CoefficientData
    infrared: InfraredData | None
    rv: float
    grid: AtmosphereGrid
    warnings: list[str] = field(default_factory=list)
    dust_map: MapExtinction | None = None  # what the dust map gave, if the fit used it

    def __getitem__(self, name: str) -> float:
        return self.summary[name][0]

    def __str__(self) -> str:
        labels = {
            "teff": ("Temperature", "K", 0),
            "radius": ("Radius", "Rsun", 3),
            "luminosity": ("Luminosity", "Lsun", 3),
            "a0": ("Extinction A0", "mag", 3),
            "logg": ("log g", "", 2),
            "metallicity": ("[M/H]", "", 2),
        }
        lines = [
            f"{label:<14}{with_limits(self.summary[name], digits)} {unit}"
            for name, (label, unit, digits) in labels.items()
            if name in self.summary
        ]
        if self.dust_map is not None:
            lines.append(f"{'Dust map A0':<14}{self.dust_map}, used in the fit")
        return "\n".join([*lines, *self.warnings]).rstrip()

    __repr__ = __str__


def with_limits(limits: tuple[float, float, float], digits: int) -> str:
    """Median, upper and lower error. Large errors need fewer decimals."""
    middle, low, high = limits
    error = max(min(high - middle, middle - low), 1e-9)
    digits = int(np.clip(1 - np.floor(np.log10(error)), 0, digits))
    return f"{middle:.{digits}f} +{high - middle:.{digits}f} -{middle - low:.{digits}f}"


@lru_cache(maxsize=2)
def _observable(grid: AtmosphereGrid) -> AtmosphereGrid:
    """Models at the optical wavelengths, then averaged over each infrared filter."""
    optical = np.eye(N_OPTICAL, len(grid.wavelength))
    if grid.wavelength[-1] < INFRARED_END:  # these columns are not used then
        return grid.averaged(np.vstack([optical, np.repeat(optical[-1:], len(ZERO_FLUX), axis=0)]))
    return grid.averaged(np.vstack([optical, filter_matrix(tuple(ZERO_FLUX), grid.wavelength)]))


@lru_cache(maxsize=2)
def _error_factor(lengths: tuple[float, ...]) -> np.ndarray:
    """Square root of the correlation between model errors at two wavelengths."""
    step = OPTICAL[:, None] - OPTICAL
    kernel = sum(np.exp(-0.5 * (step / s) ** 2) for s in lengths)
    values, vectors = np.linalg.eigh(kernel)
    keep = values > 1e-6 * values[-1]
    return vectors[:, keep] * np.sqrt(values[keep])


def _usual_mass(log_teff: np.ndarray, log_radius: np.ndarray) -> np.ndarray:
    """Log mass in suns: hot stars by temperature, bright giants by luminosity, others 1."""
    warmth = log_teff - np.log10(SUN_TEFF)
    luminosity = 2 * log_radius + 4 * warmth
    return np.maximum.reduce([1.8 * warmth, 0.28 * (luminosity - 2), 0 * warmth])


def _instrument_floor(coefficients: np.ndarray) -> np.ndarray:
    parts = np.split(coefficients, [51])
    out = []
    for c, (size, order) in zip(parts, INSTRUMENT_FLOOR.values(), strict=True):
        out.append(size * np.abs(c).max() * np.exp(-((np.arange(len(c)) / order) ** 2)))
    return np.concatenate(out)


class StarModel:
    """Predicts coefficients and infrared fluxes, with priors. Works on many stars at once."""

    def __init__(
        self,
        data: CoefficientData,
        parallax: tuple[float, float] | None = None,
        infrared: InfraredData | None = None,
        extinction: tuple[float, float] | None = None,
        metallicity: tuple[float, float] = METALLICITY_PRIOR,
        rv: float = 3.1,
        grid: AtmosphereGrid | None = None,
    ):
        grid = grid or load_grid()
        lo, hi = grid.limits().T
        if infrared is not None and grid.wavelength[-1] < INFRARED_END:
            raise ValueError(
                f"These models end at {grid.wavelength[-1]:g} nm. Infrared data need models up to "
                f"{INFRARED_END:g} nm, or pass infrared={{}} to leave them out."
            )
        self.data, self.infrared = data, infrared
        self.parallax = measured("parallax", parallax)
        self.extinction = measured("extinction", extinction, 0.0, MOST_DUST)
        self.metallicity = measured("metallicity", metallicity, lo[2], hi[2])
        gaia = response()
        self.grid = _observable(grid)
        self.modes = gaia.modes
        self.floor = _instrument_floor(data.coefficients)
        self.dimming = -0.4 * np.log(10) * extinction_curve(self.grid.wavelength, rv)
        operator = np.hstack([gaia.matrix, np.zeros((106, len(ZERO_FLUX)))])
        self.y = data.coefficients
        if infrared is not None:
            row = [N_OPTICAL + list(ZERO_FLUX).index(name) for name in infrared.names]
            operator = np.vstack([operator, np.eye(operator.shape[1])[row]])
            self.y = np.r_[self.y, infrared.flux]
        self.operator = operator
        self.low = np.r_[np.log(lo[0]), lo[1], lo[2], 0.0, -60.0]
        self.high = np.r_[np.log(hi[0]), hi[1], hi[2], MOST_DUST, 0.0]
        if parallax is not None:
            self.low, self.high = np.r_[self.low, np.log(0.5)], np.r_[self.high, np.log(2e5)]
        self.model_error, self.whiten = 0.02, None

    def flux(self, p: np.ndarray) -> np.ndarray:
        """Flux at Earth in W m-2 nm-1. Rows of ``p``: ln T, log g, [M/H], A0, ln(R/d), ln d.

        Hot stars of low gravity have no models. They get the lowest gravity there is, because a
        gap would stop the fit at its edge.
        """
        p = np.atleast_2d(p)
        surface = self.grid.flux(np.exp(p[:, 0]), p[:, 1], p[:, 2], extend=True)
        return surface.astype(float) * np.exp(2 * p[:, 4:5] + p[:, 3:4] * self.dimming)

    def covariance(self, flux: np.ndarray, model_error: float) -> np.ndarray:
        """Noise, ESA's instrument uncertainty, and the mismatch of the model atmosphere."""
        n, change = N_OPTICAL, self.modes @ flux[:N_OPTICAL]
        out = np.zeros((len(self.y),) * 2)
        out[:106, :106] = self.data.covariance + change.T @ change + np.diag(self.floor**2)
        if self.data.overlap_error:
            size = self.data.overlap_error * ((OPTICAL > OVERLAP[0]) & (OPTICAL < OVERLAP[1]))
            for band in (slice(0, 51), slice(51, 106)):  # wrong in each photometer on its own
                part = (self.operator[band, :n] * flux[:n] * size) @ _error_factor(
                    ERROR_LENGTHS[:1]
                )
                out[band, band] += part @ part.T
        shaped = (self.operator[:106, :n] * flux[:n]) @ _error_factor(ERROR_LENGTHS)
        out[:106, :106] += model_error**2 * shaped @ shaped.T
        if self.infrared is not None:
            k = np.arange(106, len(self.y))
            out[k, k] = self.infrared.error**2 + (model_error * (self.operator[106:] @ flux)) ** 2
        return out

    def set_errors(self, p: np.ndarray) -> None:
        """Choose the model error that makes the residuals of ``p`` most likely, and keep it."""
        self.adopt(self.flux(p)[0])

    def adopt(self, flux: np.ndarray) -> None:
        """The same for any predicted flux."""
        r = self.y - self.operator @ flux
        base, unit = self.covariance(flux, 0.0), self.covariance(flux, 1.0)
        scale = np.sqrt(np.diag(unit))
        base, unit, r = base / np.outer(scale, scale), unit / np.outer(scale, scale), r / scale
        unit = unit - base

        def cost(log_error: float) -> float:
            c = base + np.exp(2 * log_error) * unit
            sign, logdet = np.linalg.slogdet(c)
            return logdet + r @ np.linalg.solve(c, r) if sign > 0 else np.inf

        found = minimize_scalar(cost, bounds=np.log([1e-3, 0.5]), method="bounded")
        self.model_error = float(np.exp(found.x))
        c = self.covariance(flux, self.model_error)
        s = np.sqrt(np.diag(c))
        self.whiten = np.linalg.inv(np.linalg.cholesky(c / np.outer(s, s))) / s
        self._white_operator, self._white_y = self.whiten @ self.operator, self.whiten @ self.y

    def priors(self, p: np.ndarray) -> np.ndarray:
        """Normalised distances from every prior, ``(n, n_prior)``."""
        out = [(p[:, 2] - self.metallicity[0]) / self.metallicity[1]]
        if self.extinction is not None:
            out.append(self.off_known_dust(p[:, 3], p[:, 0]))
        elif self.parallax is not None:  # exponential, written as a square
            usual = DUST_NEARBY + DUST_PER_KPC * np.exp(p[:, 5]) / 1000
            out.append(np.sqrt(2 * (np.maximum(p[:, 3], 0) + 0.02) / usual))
        if self.parallax is not None:
            out.append((1000 * np.exp(-p[:, 5]) - self.parallax[0]) / self.parallax[1])
            radius = np.exp(p[:, 4] + p[:, 5]) * PARSEC / R_SUN
            mass = p[:, 1] - SUN_LOGG + 2 * np.log10(radius)
            out.append((mass - _usual_mass(p[:, 0] / np.log(10), np.log10(radius))) / MASS_SPREAD)
        else:
            out.append((p[:, 1] - 4.0) / 1.0)
        return np.stack(out, axis=1)

    def off_known_dust(self, a0: np.ndarray, log_teff: np.ndarray) -> np.ndarray:
        """Normalised distance from the given extinction, for stars of ``log_teff`` (natural log).

        A clear spectrum may overrule the dust map in two cases. The map can miss half of the dust
        where there is much. And in cool stars this parameter also makes up for faults of the
        models: held to the map, the radii of 26 red dwarfs scattered by 12% instead of 3%.
        """
        value, error = self.extinction
        off = (a0 - value) / error
        if not isinstance(self.extinction, MapExtinction):
            return off
        loose = 1.0 if value > DUSTY else expit((COOL - np.exp(log_teff)) / COOL_WIDTH)
        square = loose * 4 * np.log1p(off**2 / 4) + (1 - loose) * off**2
        return np.sign(off) * np.sqrt(square)

    def residuals(self, p: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(p)
        inside = np.all((p >= self.low) & (p <= self.high), axis=1)
        out = np.full((len(p), len(self.y) + self.priors(p[:1]).shape[1]), np.inf)
        if inside.any():
            q = p[inside]
            misfit = self._white_y - self.flux(q) @ self._white_operator.T
            out[inside] = np.hstack([misfit, self.priors(q)])
        return np.where(np.isfinite(out), out, 1e6)

    def log_probability(self, p: np.ndarray) -> np.ndarray:
        cost = 0.5 * np.sum(self.residuals(p) ** 2, axis=1)
        return np.where(cost < 1e11, -cost, -np.inf)

    def optimise(self) -> list[np.ndarray]:
        """Best fit first, then any other solution that the data cannot rule out.

        A hot star behind dust can look like a cooler one, so a few starts are followed by a scan
        of all temperatures and extinctions, with the errors of the best fit so far. The errors
        end up as those of the best fit.
        """

        def follow(p: np.ndarray) -> tuple[float, np.ndarray]:
            for _ in range(3):
                self.set_errors(p)
                p = self._least_squares(p)
            return self._score(p), p

        found = [follow(self._start(teff, a0)) for teff, a0 in STARTS]
        for _ in range(3):
            score, best = min(found, key=lambda item: item[0])
            self.set_errors(best)
            found += [follow(p) for p in self._scan()]
            if min(score for score, _ in found) > score - 1:
                break
        for _ in range(3):  # with the errors of the best fit, another may turn out better
            self.set_errors(min(found, key=lambda item: item[0])[1])
            again = [self._least_squares(p) for _, p in found]
            chance = [self.log_probability(p)[0] for p in again]
            order = np.argsort(chance)[::-1]
            found = [(self._score(again[k]), again[k]) for k in order]
            if found[0][0] == min(score for score, _ in found):
                break
        best = min(found, key=lambda item: item[0])[1]
        self.set_errors(best)
        best = self._least_squares(best)
        out, limit = [best], self.log_probability(best)[0] - RIVAL_LIMIT
        for _, p in found:
            p = self._least_squares(p)
            distinct = all(abs(p[0] - q[0]) > 0.03 for q in out)
            if distinct and self.log_probability(p)[0] > limit:
                out.append(p)
        return out

    def _scan(self) -> list[np.ndarray]:
        """Starts at the best temperatures of a coarse map, each with its best extinction."""
        n_teff, a0 = SCAN
        low, high = self.grid.limits()[0]
        teff = np.geomspace(1.01 * low, 0.99 * high, n_teff)
        p = np.zeros((n_teff * len(a0), len(self.low)))
        p[:, 0], p[:, 3] = np.repeat(np.log(teff), len(a0)), np.tile(a0, n_teff)
        p[:, 1], p[:, 2] = np.clip(4.0, self.low[1], self.high[1]), self.metallicity[0]
        if self.parallax is not None:
            p[:, 5] = np.log(1000 / self.parallax[0])
        for _ in range(2):
            self._resize(p)
        cost = np.sum(self.residuals(p) ** 2, axis=1).reshape(n_teff, len(a0))
        p = p[np.arange(n_teff) * len(a0) + cost.argmin(axis=1)]
        step = STEPS[3]
        for _ in range(4):  # the steps in extinction are far wider than its error
            moved = p.copy()
            moved[:, 3] += step
            self._resize(moved)
            rest, after = self.residuals(p), self.residuals(moved)
            slope = (after - rest) / step
            change = -np.sum(slope * rest, axis=1) / np.sum(slope**2, axis=1)
            p[:, 3] = np.clip(p[:, 3] + np.clip(change, -0.5, 0.5), 0.0, self.high[3] - 1)
            self._resize(p)
        lowest = np.sum(self.residuals(p) ** 2, axis=1)
        padded = np.pad(lowest, 1, constant_values=np.inf)
        dips = np.flatnonzero((lowest <= padded[:-2]) & (lowest <= padded[2:]))
        return list(p[dips[np.argsort(lowest[dips])][:N_SCANNED]])

    def _resize(self, p: np.ndarray) -> None:
        """Give each row its best size, and the gravity of an ordinary star of that size."""
        model = self.flux(p) @ self._white_operator.T
        scale = np.maximum(model @ self._white_y, 1e-9) / np.sum(model**2, axis=1)
        p[:, 4] = np.clip(p[:, 4] + 0.5 * np.log(scale), self.low[4] + 0.01, self.high[4] - 0.01)
        if self.parallax is not None:
            radius = (p[:, 4] + p[:, 5] + np.log(PARSEC / R_SUN)) / np.log(10)
            mass = _usual_mass(p[:, 0] / np.log(10), radius)
            p[:, 1] = np.clip(SUN_LOGG + mass - 2 * radius, self.low[1], self.high[1])

    def _score(self, p: np.ndarray) -> float:
        """Minus twice the log likelihood, with the errors chosen for ``p``."""
        self.set_errors(p)
        logdet = -2 * np.linalg.slogdet(self.whiten)[1]
        return float(np.sum(self.residuals(p) ** 2) + logdet)

    def _start(self, teff: float, a0: float) -> np.ndarray:
        distance = None if self.parallax is None else np.log(1000 / self.parallax[0])
        coolest, hottest = self.grid.limits()[0]
        teff = np.clip(teff, 1.02 * coolest, 0.98 * hottest)
        p = np.r_[np.log(teff), 4.0, self.metallicity[0], a0, 0.0]
        p = p if distance is None else np.r_[p, distance]
        model = self.operator[:106] @ self.flux(p)[0]
        first = np.array([0, 51])  # the coefficients that carry the brightness of BP and RP
        p[4] = 0.5 * np.log(np.median(self.y[first] / model[first]))
        return p

    def _least_squares(self, p: np.ndarray) -> np.ndarray:
        steps = STEPS[: len(p)]
        lo, hi = self.low + 1.01 * steps, self.high - 1.01 * steps
        shift = np.diag(steps)

        def jacobian(q: np.ndarray) -> np.ndarray:
            both = self.residuals(np.vstack([q + shift, q - shift]))
            return ((both[: len(q)] - both[len(q) :]) / (2 * steps[:, None])).T

        return least_squares(
            lambda q: self.residuals(q)[0],
            np.clip(p, lo, hi),
            jac=jacobian,
            bounds=(lo, hi),
            x_scale=np.r_[0.03, 0.3, 0.2, 0.1, 0.03, 0.02][: len(p)],
            max_nfev=60,
        ).x


class _Jumps:
    """Proposals anywhere near the known solutions, so that walkers can change from one to another.

    Walkers that only stretch between each other stay with the solution they started at, however
    unlikely it is. These proposals are drawn from a Student t distribution around each solution,
    with the shape that the walkers near it have found.
    """

    freedom = 4

    def __init__(self, history: np.ndarray, solutions: np.ndarray, spread: np.ndarray):
        n = history.shape[1]
        away = [np.sum(((history - s) / spread) ** 2, axis=1) for s in solutions]
        nearest, self.centre, root = np.argmin(away, axis=0), [], []
        for k in range(len(solutions)):
            near = history[nearest == k]
            if len(np.unique(near[:, 0])) > 5 * n:
                self.centre.append(np.median(near, axis=0))
                shape = 1.3 * np.cov(near.T) + 1e-10 * np.diag(spread**2)
                root.append(np.linalg.cholesky(shape))
        self.centre, self.root = np.array(self.centre), np.array(root)

    def draw(self, size: int, rng) -> np.ndarray:
        k = rng.integers(len(self.centre), size=size)
        normal = rng.standard_normal((size, self.centre.shape[1]))
        wide = np.sqrt(self.freedom / rng.chisquare(self.freedom, size))
        return self.centre[k] + wide[:, None] * np.einsum("nij,nj->ni", self.root[k], normal)

    def log_density(self, p: np.ndarray) -> np.ndarray:
        parts, power = [], 0.5 * (self.freedom + p.shape[1])
        for centre, root in zip(self.centre, self.root, strict=True):
            square = np.sum(np.linalg.solve(root, (p - centre).T) ** 2, axis=0)
            size = np.log(np.diag(root)).sum()
            parts.append(-power * np.log1p(square / self.freedom) - size)
        return np.logaddexp.reduce(parts, axis=0)


def sample(
    log_probability, starts: list[np.ndarray], spread, n_steps: int, rng, solutions=None
) -> np.ndarray:
    """Chain of an ensemble of walkers: ``(n_steps, n_walkers, n)``.

    Walkers stretch between each other (Goodman & Weare 2010). Every third step they jump to a
    place near any of the ``solutions`` (default: ``starts``), so that each solution gets the share
    of the walkers that its probability deserves. Drop at least the first sixth of the chain.
    """
    n = len(starts[0])
    solutions, jumps, learned = np.array(solutions or starts), None, max(n_steps // 6, 2)
    size = max(48, 8 * n)
    start = np.array([starts[k % len(starts)] for k in range(size)])
    walkers = start + spread * rng.standard_normal((size, n))
    value = log_probability(walkers)
    for _ in range(20):
        bad = ~np.isfinite(value)
        if not bad.any():
            break
        walkers[bad] = start[bad] + 0.3 * spread * rng.standard_normal((bad.sum(), n))
        value[bad] = log_probability(walkers[bad])
    walkers = np.where(np.isfinite(value)[:, None], walkers, start)
    value = log_probability(walkers)
    half, chain = size // 2, []
    for step in range(n_steps):
        if step == learned:
            history = np.concatenate(chain[learned // 2 :])
            jumps = _Jumps(history, solutions, np.asarray(spread) * np.ones(n))
        if jumps is not None and len(jumps.centre) and step % 3 == 0:
            trial = jumps.draw(size, rng)
            new = log_probability(trial)
            back = jumps.log_density(walkers) - jumps.log_density(trial)
            accept = np.log(rng.random(size)) < new - value + back
            walkers = np.where(accept[:, None], trial, walkers)
            value = np.where(accept, new, value)
            chain.append(walkers.copy())
            continue
        # Mix the two halves, so that walkers meet those from every solution.
        order = rng.permutation(size)
        walkers, value = walkers[order], value[order]
        for a, b in ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half))):
            z = (1 + rng.random(half)) ** 2 / 2
            other = walkers[b][rng.integers(half, size=half)]
            trial = other + z[:, None] * (walkers[a] - other)
            new = log_probability(trial)
            accept = np.log(rng.random(half)) < (n - 1) * np.log(z) + new - value[a]
            walkers[a] = np.where(accept[:, None], trial, walkers[a])
            value[a] = np.where(accept, new, value[a])
        chain.append(walkers.copy())
    return np.stack(chain)


def fit_star(
    data: CoefficientData,
    parallax: tuple[float, float] | None = None,
    infrared: InfraredData | None = None,
    extinction: tuple[float, float] | None = None,
    metallicity: tuple[float, float] = METALLICITY_PRIOR,
    rv: float = 3.1,
    grid: AtmosphereGrid | None = None,
    n_steps: int = 1500,
    seed: int = 0,
) -> StarParameters:
    """Fit a model atmosphere behind dust to one mean spectrum.

    ``parallax``, ``extinction`` (A0) and ``metallicity`` are ``(value, error)``. Without a
    parallax of at least 5 times its error, the radius and luminosity are left out, and only R/d
    is measured.
    """
    parallax = usable_parallax(parallax)
    grid = grid or load_grid()
    model = StarModel(data, parallax, infrared, extinction, metallicity, rv, grid)
    solutions = model.optimise()
    best = solutions[0]
    spread = np.r_[0.01, 0.1, 0.1, 0.05, 0.01, 0.01][: len(best)]
    chain = sample(model.log_probability, solutions, spread, n_steps, np.random.default_rng(seed))
    flat = chain[n_steps // 3 :: 5].reshape(-1, len(best))
    samples = {
        "teff": np.exp(flat[:, 0]),
        "logg": flat[:, 1],
        "metallicity": flat[:, 2],
        "a0": flat[:, 3],
        "angular_radius": np.exp(flat[:, 4]),
    }
    if parallax is not None:
        samples["distance"] = np.exp(flat[:, 5])
        samples["radius"] = np.exp(flat[:, 4] + flat[:, 5]) * PARSEC / R_SUN
        samples["luminosity"] = samples["radius"] ** 2 * (samples["teff"] / SUN_TEFF) ** 4
    summary = {}
    for name, values in samples.items():
        low, middle, high = np.percentile(values, [16, 50, 84])
        summary[name] = (float(middle), float(low), float(high))
    out = StarParameters(samples, summary, best, flat, model.model_error, data, infrared, rv, grid)
    out.warnings += _warnings(out, model)
    return out


def _warnings(fit: StarParameters, model: StarModel) -> list[str]:
    out = []
    if model.parallax is None:
        out.append(NO_RADIUS)
    low, high = model.grid.limits()[0]
    if np.mean(fit.samples["teff"] < 1.01 * low) > 0.1:
        out.append(f"The star may be cooler than the models, which start at {low:.0f} K.")
    if np.mean(fit.samples["teff"] > 0.99 * high) > 0.1:
        out.append(f"The star may be hotter than the models, which end at {high:.0f} K.")
    lowest = np.interp(fit.chain[:, 0], np.log(fit.grid.teff), fit.grid.lowest_logg.max(axis=1))
    if np.mean(fit.samples["logg"] < lowest - 0.1) > 0.5:
        out.append(
            f"There are no models of such a low gravity at {fit['teff']:.0f} K. VariXP used those "
            "of the lowest gravity there is."
        )
    if model.infrared is None and model.extinction is None:
        out.append(
            "Neither infrared magnitudes nor the dust map were used. The spectrum alone can take a "
            "cool star for a hot one behind dust, so the true error may be far larger than given."
        )
    middle, cool, hot = fit.summary["teff"]
    if hot - cool > 0.3 * middle:
        map_left = "" if model.extinction else ", or let VariXP use its dust map"
        out.append(
            "The spectrum allows very different temperatures, each with its own extinction. Give "
            f"`extinction`{map_left}."
        )
    if fit.model_error > 0.08:
        out.append(
            f"The best model misses the spectrum by about {100 * fit.model_error:.0f}%, "
            "so the parameters may be wrong. The star may be a binary or outside the grid."
        )
    return out
