"""Temperatures and radii of both stars of an eclipsing binary.

Two model atmospheres at one distance, behind the same dust, move on one orbit as spheres. The
model has to explain four things at once:

* the mean spectrum and the infrared brightness, which add up both stars,
* the brightness in G at every transit, which gives the depths and shapes of the eclipses,
* the change of colour at every transit, which shows whose light is missing,
* the parallax.

At the same distance from mid-eclipse both eclipses of a circular orbit hide the same area, so the
light lost in one compared with the other gives the surface brightness of the two stars, colour by
colour, whatever their sizes are. Sizes need the shapes of the eclipses as well.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from ..core import BANDS, BandSpectrum, RatioFit, Result
from ..dispersion import design_matrix
from ..model.reduction import _g_integrals, reduce_transits
from ..products.eclipses import depth_spectra
from .atmospheres import OPTICAL, AtmosphereGrid, load_grid
from .dustmap import MapExtinction
from .fit import (
    DUST_NEARBY,
    DUST_PER_KPC,
    METALLICITY_PRIOR,
    N_OPTICAL,
    PARSEC,
    R_SUN,
    RIVAL_LIMIT,
    SUN_LOGG,
    SUN_TEFF,
    CoefficientData,
    StarModel,
    sample,
    usable_parallax,
    with_limits,
)
from .infrared import InfraredData
from .orbit import hidden, limb_darkening, separation

NAMES = (
    "ln_teff1",
    "ln_teff2",
    "ln_radius1",
    "ln_radius2",
    "ln_mass1",
    "ln_mass2",
    "metallicity",
    "a0",
    "ln_distance",
    "cos_i",
    "e_cos",
    "e_sin",
    "shift",  # of the eclipses, in thousandths of a period
    "drift",  # of the eclipses over half the data, in the same unit
)
STEPS = np.r_[[1e-3] * 4, 5e-3, 5e-3, 0.02, 5e-3, 1e-3, [1e-4] * 3, 0.02, 0.02]  # for derivatives
UNITS = np.r_[[0.03] * 4, 0.05, 0.05, 0.2, 0.1, 0.03, 0.01, 0.005, 0.01, 0.5, 0.5]  # usual errors
# Log mass in suns from w = log(T / 5772 K) and r = log(R / Rsun): 1, w, w2, w3, r, r2, w r.
# From both stars of the binaries of Eker et al. (2014), which scatter by 0.03 dex around it.
MASS_RELATION = np.array([0.001, 0.693, 0.471, 0.108, 0.582, -0.309, 0.234])
MASS_SPREAD = 0.06  # dex, wide enough for all but a few percent of those stars
ORBIT = 4.2083  # Rsun, semi-major axis for one solar mass and a period of one day
BIN = 3  # nm, step of the model spectra, finer than what the prisms resolve
N_FUNCTIONS = 18  # functions of wavelength that describe what an eclipse can do to a spectrum
RADIUS_RATIOS = (0.35, 0.6, 0.85, 1.0, 1.2, 1.7)  # of star 2 to star 1, to start from
NOT_SEEN = 0.01  # depth of an eclipse without spectra
N_KEPT = 6  # starts of each kind that are followed to the end
ECLIPSE_MISFIT = 0.025  # of the G light, more than in any well-behaved binary
NEARLY_AS_GOOD = 4.5  # in log probability, 3 sigma: a separate solution this close is reported
CLOSE = 0.25  # radius over semi-major axis above which a star is no longer a sphere
COOLEST, HOTTEST = 4_000, 20_000  # K, where the temperatures were tested on known binaries
UNUSUAL_MASS = 0.1  # dex. 3 of 95 test binaries lay beyond it, all 3 with fits wrong by over 10%

# Errors, as fractions of the light.
G_FLOOR = 0.002
WAVES = 0.01  # of the light outside eclipse, at one and two cycles per orbit
XP_SCALE = {True: 0.05, False: 0.012}  # of the brightness of a transit, with and without G
XP_COLOUR = 0.004  # of the colour of a transit, beyond its noise
XP_OTHER = 0.002  # of every other function
STEADY = 0.03  # of the spectrum outside eclipse
SURFACE = 0.01  # of the surface brightness of one model star relative to the other

# Errors that a fit cannot know: models, dust and stars that are not spheres. With these, 68% of 95
# published binaries agree. Both temperatures are off together, so their ratio needs nothing more.
TEFF_UNKNOWN = 0.036
SIZE_UNKNOWN = 0.025  # of both radii at once
RATIO_UNKNOWN = 0.013  # of the ratio of the radii


@dataclass(repr=False)
class BinaryParameters(Result):
    """Posterior of both stars. ``summary`` holds medians and 68% limits.

    Star 1 is the one behind in the primary eclipse. In a circular orbit it is the hotter one.
    """

    samples: dict[str, np.ndarray]
    summary: dict[str, tuple[float, float, float]]  # name -> median, low, high
    best: np.ndarray  # the solution nearest to the medians, in the order of NAMES
    model: BinaryModel
    fit: RatioFit
    warnings: list[str] = field(default_factory=list)
    dust_map: MapExtinction | None = None  # what the dust map gave, if the fit used it

    def __getitem__(self, name: str) -> float:
        return self.summary[name][0]

    def __str__(self) -> str:
        both = (
            ("Temperature", "teff", 0, "K"),
            ("Radius", "radius", 3, "Rsun"),
            ("Luminosity", "luminosity", 3, "Lsun"),
            ("log g", "logg", 2, ""),
        )
        cells = [["", "Star 1", "Star 2", ""]]
        for label, name, digits, unit in both:
            cells.append([label, *(self._text(f"{name}{k}", digits) for k in (1, 2)), unit])
        wide = 2 + max(len(text) for row in cells for text in row[1:3])
        rows = [f"{a:<14}{b:<{wide}}{c:<{wide}}{d}".rstrip() for a, b, c, d in cells]
        single = (
            ("Extinction A0", "a0", 3, "mag"),
            ("[M/H]", "metallicity", 2, ""),
            ("Distance", "distance", 0, "pc"),
            ("Inclination", "inclination", 2, "deg"),
            ("Eccentricity", "eccentricity", 3, ""),
        )
        rows += [f"{a:<14}{self._text(n, d)} {u}".rstrip() for a, n, d, u in single]
        if self.dust_map is not None:
            rows.append(f"{'Dust map A0':<14}{self.dust_map}, used in the fit")
        return "\n".join([*rows, *self.warnings])

    __repr__ = __str__

    def _text(self, name: str, digits: int) -> str:
        return with_limits(self.summary[name], digits)


class _Functions:
    """A few functions of wavelength, for BP and RP apart, that span what eclipses can do."""

    def __init__(self, fit: RatioFit, single: StarModel, a0: float):
        self.edges, self.design = {}, []
        for band in BANDS:
            u = np.arange(0, 60.01, 0.25)
            light = design_matrix(band, u) @ fit.steady.coefficients[band]
            seen = u[light > 0.02 * light.max()]
            self.edges[band] = np.linspace(seen[0], seen[-1], 80)
            self.design.append(design_matrix(band, self.edges[band]))
        teff = np.geomspace(*np.clip([3500, 40000], *single.grid.limits()[0]), 14)
        surface = single.grid.flux(teff, 4.3, 0.0, extend=True)[:, :N_OPTICAL]
        surface = surface * np.exp(a0 * single.dimming[:N_OPTICAL])
        weights = limb_weights(np.log(teff), np.full(14, 4.3), OPTICAL)
        parts = np.einsum("nw,nlw,cw->nlc", surface, weights, single.operator[:106, :N_OPTICAL])
        whole = surface @ single.operator[:106, :N_OPTICAL].T
        seen, part = self.recorded(whole), self.recorded(parts)
        size = seen.mean(axis=1, keepdims=True)
        seen, part = seen / size, part / size[:, None]
        pairs = [(i, j, x) for i in range(14) for j in range(14) for x in (0.1, 1, 10)]
        library = np.concatenate([part[i] / (seen[i] + x * seen[j]) for i, j, x in pairs])
        half = library.shape[1] // 2
        x = np.linspace(-1, 1, half)
        first = [np.ones(2 * half), np.r_[x - 1, x + 1] / 2, np.r_[-np.ones(half), np.ones(half)]]
        first.append(np.r_[x**2, x**2] - 1 / 3)
        q = np.linalg.qr(np.array(first).T)[0]
        rest = library - library @ q @ q.T
        more = np.linalg.svd(rest, full_matrices=False)[2][: N_FUNCTIONS - q.shape[1]]
        self.values = np.vstack([q.T * np.sign(q[0])[:, None], more]) * np.sqrt(2 * half)
        self.values[0] = 1.0
        self.inverse = np.linalg.pinv(self.values.T)  # onto the functions
        left = library - library @ self.inverse.T @ self.values
        self.error = float(np.abs(left).max())

    def recorded(self, coefficients: np.ndarray) -> np.ndarray:
        """Spectra as recorded, BP then RP, from coefficients ``(..., 106)``."""
        parts = (coefficients[..., :51], coefficients[..., 51:])
        return np.concatenate([c @ d.T for c, d in zip(parts, self.design, strict=True)], axis=-1)

    def at(self, s: BandSpectrum) -> np.ndarray:
        """All functions at the pseudo-wavelengths of one transit."""
        half = self.values.shape[1] // 2
        part = self.values[:, :half] if s.band == "bp" else self.values[:, half:]
        return np.stack([np.interp(s.u, self.edges[s.band], v) for v in part], axis=1)


def limb_weights(ln_teff, logg, wavelength) -> np.ndarray:
    """Light lost per hidden 1, 1 - mu and (1 - mu)^2: ``(n, 3, n_wavelength)``."""
    ab = limb_darkening(ln_teff, logg, wavelength)
    whole = 1 - ab[:, 0] / 3 - ab[:, 1] / 6
    return np.stack([1 / whole, -ab[:, 0] / whole, -ab[:, 1] / whole], axis=1)


def usual_mass(log_teff: np.ndarray, log_radius: np.ndarray) -> np.ndarray:
    """Log mass in suns of a star that has not exchanged mass with its companion."""
    w, r = log_teff - np.log10(SUN_TEFF), log_radius
    return MASS_RELATION @ np.stack([np.ones_like(w), w, w**2, w**3, r, r**2, w * r])


def roche_lobe(ln_mass: np.ndarray) -> np.ndarray:
    """Largest radius of each star of a pair in separations (Eggleton 1983): ``(n, 2)``."""
    q = np.exp((ln_mass - ln_mass[:, ::-1]) / 3)  # cube root of the mass ratio
    return 0.49 * q**2 / (0.6 * q**2 + np.log1p(q))


class BinaryModel:
    """Predicts everything that is measured for both stars. Works on many binaries at once."""

    def __init__(
        self,
        spectra: list[BandSpectrum],
        fit: RatioFit,
        data: CoefficientData,
        g_flux: Mapping[int, tuple[float, float]] | None,
        parallax,
        infrared,
        extinction,
        metallicity,
        rv: float,
        grid: AtmosphereGrid,
    ):
        basis = fit.timebasis
        self.period, self.epoch = basis.period, basis.epoch
        self.duration = basis.duration
        self.secondary = basis.secondary_phase
        self.single = StarModel(data, parallax, infrared, extinction, metallicity, rv, grid)
        self.alone = self.single.optimise()  # single stars that come close, the best one first
        self.first = self.alone[0]
        if extinction is not None:  # with two stars the best answer may need other dust
            free = StarModel(data, parallax, infrared, None, metallicity, rv, grid).optimise()
            self.alone += [p for p in free if all(abs(p[0] - q[0]) > 0.03 for q in self.alone)]
        self._coarse()
        self.functions = _Functions(fit, self.single, self.first[3])
        reduced = reduce_transits(spectra, fit.steady, (2,), own=self.functions.at)
        self.time, self.transit_id = reduced.time, reduced.transit_id
        self._P, self._b = reduced.P["own"], reduced.b["own"]
        self.brightness = reduced.b[2][:, 0] / reduced.P[2][:, 0, 0]
        self._g_photometry(spectra, g_flux)
        self.middle = 0.5 * (self.time.min() + self.time.max())
        self.half = 0.5 * np.ptp(self.time)
        self.xp_inflation = np.ones(len(self.time))
        self.g_error = np.hypot(self.g_noise, G_FLOOR * self.g)
        lo, hi = self.single.grid.limits().T
        self.low = np.r_[np.log([lo[0], lo[0], 0.05, 0.05, 0.05, 0.05]), lo[2], 0, np.log(0.5)]
        self.high = np.r_[np.log([hi[0], hi[0], 300, 300, 100, 100]), hi[2], 30, np.log(2e5)]
        self.low = np.r_[self.low, 0, -0.7, -0.7, -40, -40]
        self.high = np.r_[self.high, 0.9, 0.7, 0.7, 40, 40]

    def _coarse(self) -> None:
        """Models and instrument in wider steps, which is faster and changes nothing seen."""
        full, n = self.single.grid.wavelength, N_OPTICAL // BIN * BIN
        average = np.zeros((n // BIN, len(full)))
        average[np.repeat(np.arange(n // BIN), BIN), np.arange(n)] = 1 / BIN
        rest = np.eye(len(full))[N_OPTICAL:]
        self.grid = self.single.grid.averaged(np.vstack([average, rest]))
        self.n = n // BIN
        self.wavelength = self.grid.wavelength[: self.n]
        self.dimming = average @ self.single.dimming
        self.dimming = np.r_[self.dimming, self.single.dimming[N_OPTICAL:]]
        self.see = self.single.operator[:106, :n].reshape(106, -1, BIN).sum(axis=-1)
        self.see_infrared = self.single.operator[106:, N_OPTICAL:]

    def _g_photometry(self, spectra, g_flux) -> None:
        times = {s.transit_id: s.time for s in spectra}
        rows = [(times[i], *v) for i, v in (g_flux or {}).items() if i in times]
        rows = np.array([r for r in rows if np.all(np.isfinite(r))]).reshape(-1, 3)
        self.g_time, self.g, self.g_noise = rows[np.argsort(rows[:, 0])].T
        if len(self.g):
            outside = self._depth(self.g_time) < 0
            level = np.median(self.g[outside]) if outside.sum() > 3 else np.quantile(self.g, 0.8)
            self.g, self.g_noise = self.g / level, self.g_noise / level

    def _depth(self, time) -> np.ndarray:
        """Positive inside an eclipse, one in its middle."""
        phase = (time - self.epoch) / self.period
        centres = [0.0] if self.secondary is None else [0.0, self.secondary]
        away = [np.abs((phase - c + 0.5) % 1 - 0.5) for c in centres]
        return 1 - 2 * np.min(away, axis=0) / self.duration

    # ----------------------------------------------------------------------- prediction

    def geometry(self, p: np.ndarray, time: np.ndarray) -> np.ndarray:
        """Hidden part of each star at each time: ``(n, 2, n_time, 3)``."""
        shift = 1e-3 * (p[:, 12:13] + p[:, 13:14] * (time - self.middle) / self.half)
        phase = (time - self.epoch) / self.period - shift
        distance, second_in_front = separation(phase, p[:, 9], p[:, 10], p[:, 11])
        size = np.exp(p[:, 2:4]) / self.axis(p)[:, None]
        out = np.zeros((len(p), 2, len(time), 3))
        for k in (0, 1):
            behind = second_in_front if k == 0 else ~second_in_front
            z = np.where(behind, distance / size[:, k : k + 1], np.inf)
            out[:, k] = hidden(z, size[:, 1 - k : 2 - k] / size[:, k : k + 1])
        return out

    def axis(self, p: np.ndarray) -> np.ndarray:
        """Semi-major axis in Rsun, from Kepler's law."""
        return ORBIT * (np.exp(p[:, 4:6]).sum(axis=1) * self.period**2) ** (1 / 3)

    def flux(self, p: np.ndarray) -> np.ndarray:
        """Flux of each star at Earth, ``(n, 2, n_wavelength)``, on the wide steps."""
        n = len(p)
        surface = self.grid.flux(
            np.exp(p[:, :2]).ravel(),
            np.clip(self.logg(p).ravel(), self.single.low[1], self.single.high[1]),
            np.repeat(p[:, 6], 2),
            extend=True,
        ).reshape(n, 2, -1)
        size = 2 * (p[:, 2:4] - p[:, 8:9] + np.log(R_SUN / PARSEC))
        return surface * np.exp(size[:, :, None] + p[:, 7, None, None] * self.dimming)

    @staticmethod
    def logg(p: np.ndarray) -> np.ndarray:
        return SUN_LOGG + (p[:, 4:6] - 2 * p[:, 2:4]) / np.log(10)

    def predict(self, p: np.ndarray, time=None, g_time=None) -> dict[str, np.ndarray]:
        """Mean coefficients, infrared fluxes, G brightness and colour functions of transits."""
        p = np.atleast_2d(p)
        n = len(p)
        flux = self.flux(p)
        optical = flux[:, :, : self.n]
        weights = limb_weights(p[:, :2].ravel(), self.logg(p).ravel(), self.wavelength).reshape(
            n, 2, 3, -1
        )
        parts = (optical[:, :, None] * weights).reshape(-1, self.n) @ self.see.T
        parts = parts.reshape(n, 6, 106)
        whole = optical.sum(axis=1) @ self.see.T
        lost = self.geometry(p, self.time if time is None else time)
        n_time = lost.shape[2]
        lost = lost.transpose(0, 2, 1, 3).reshape(n, n_time, 6)
        g_lost = self.geometry(p, self.g_time if g_time is None else g_time)
        g_lost = g_lost.transpose(0, 2, 1, 3).reshape(n, g_lost.shape[2], 6)
        recorded = self.functions.recorded(whole)[:, None]
        shares = self.functions.recorded(parts) / recorded @ self.functions.inverse.T
        ratio = -(lost @ shares)
        ratio[..., 0] += 1
        g = _g_integrals()
        g = np.concatenate([g[b] for b in BANDS])
        return {
            "mean": whole - np.einsum("nl,nlc->nc", lost.mean(axis=1), parts)
            if self.single.data.averages_transits
            else whole,
            "infrared": flux[:, :, self.n :].sum(axis=1) @ self.see_infrared.T,
            "ratio": ratio,
            "g": 1 - (g_lost @ (parts @ g / (whole @ g)[:, None])[..., None])[..., 0],
            "shares": shares,
            "lost": lost,
            "g_lost": g_lost,
        }

    # --------------------------------------------------------------------------- errors

    def set_errors(self, p: np.ndarray) -> None:
        """Fix all errors at what they are for ``p``."""
        self._mean_errors(p)
        self._transit_errors(p)

    def _mean_errors(self, p: np.ndarray) -> None:
        flux = self.flux(p[None])[0].sum(axis=0)
        lost = self.geometry(p[None], self.time).mean(axis=2)[0, :, 0]
        fine = np.interp(OPTICAL, self.wavelength, flux[: self.n]) * (1 - lost.mean())
        self.single.adopt(np.r_[fine, flux[self.n :]])

    def _transit_errors(self, p: np.ndarray) -> None:
        k, n = N_FUNCTIONS, len(self.time)
        spread = np.full(k, XP_OTHER)
        spread[1:4] = XP_COLOUR
        spread[0] = XP_SCALE[len(self.g) > 0]
        size = self.xp_inflation * np.maximum(self.brightness, 0.05) ** 2
        inner = size[:, None] ** -1 * spread**-2  # (n, k), inverse variance
        noise = self._P / self.xp_inflation[:, None, None]
        b = self._b / self.xp_inflation[:, None]
        both = np.linalg.inv(noise + inner[:, :, None] * np.eye(k))
        precision = inner[:, :, None] * np.eye(k) - inner[:, :, None] * both * inner[:, None]
        scale = 1 / np.sqrt(np.einsum("nkk->nk", precision))
        unit = precision * scale[:, :, None] * scale[:, None] + 1e-10 * np.eye(k)
        root = np.linalg.cholesky(unit) / scale[:, :, None]
        target = inner * np.einsum("nkl,nl->nk", both, b)
        self._root = root
        self._target = np.linalg.solve(root, target[..., None])[..., 0]

        # What is wrong in the same way in every transit: the spectrum outside eclipse, the
        # surface brightness of one star relative to the other, and slow waves outside eclipse.
        now = self.predict(p)
        x = np.linspace(-1, 1, self.functions.values.shape[1] // 2)
        x = np.r_[x - 1, x + 1] / 2
        shape = self.functions.values.T
        both_stars = now["shares"][0][[0, 3]] @ self.functions.values
        product = both_stars[0] * both_stars[1]
        errors = product * np.stack([x**0, x, x**2 - 1 / 3, x**3 - 0.6 * x])
        errors = errors @ np.linalg.pinv(shape).T  # (4, k)
        swing = now["lost"][0][:, 3] - now["lost"][0][:, 0]
        parts = [np.broadcast_to(np.eye(k), (n, k, k)), swing[:, None, None] * errors.T]
        design = np.einsum("nkl,nkm->nlm", root, np.concatenate(parts, axis=2)).reshape(n * k, -1)
        size = np.r_[np.full(k, STEADY), np.full(4, SURFACE)]
        size[0] = 0.1
        m = len(self.g)
        full = np.zeros((n * k + m, len(size) + 5))
        full[: n * k, : len(size)] = design
        if m:
            g = _g_integrals()
            weight = self._g_weight(p, g)
            swing = now["g_lost"][0][:, 3] - now["g_lost"][0][:, 0]
            angle = 2 * np.pi * (self.g_time - self.epoch) / self.period
            waves = np.stack([f(m * angle) for m in (0, 1, 2) for f in (np.cos, np.sin)])[
                [0, 2, 3, 4, 5]
            ]
            full[n * k :, k : k + 4] = swing[:, None] * (weight @ shape @ errors.T)
            full[n * k :, k + 4 :] = now["g"][0][:, None] * waves.T
            full[n * k :] /= self.g_error[:, None]
        size = np.r_[size, 0.05, np.full(4, WAVES)]
        self._common = full * size
        inverse = np.linalg.inv(self._common.T @ self._common + np.eye(len(size)))
        self._solve = inverse @ self._common.T

    def _g_weight(self, p: np.ndarray, g: dict) -> np.ndarray:
        """Share of the G light at each point of the recorded spectra."""
        whole = self.flux(p[None])[0, :, : self.n].sum(axis=0) @ self.see.T
        light = self.functions.recorded(whole)
        half = len(light) // 2
        blue, red = light[:half], light[half:]
        blue = blue / blue.sum() * (g["bp"] @ whole[:51])
        red = red / red.sum() * (g["rp"] @ whole[51:])
        return np.r_[blue, red] / (blue.sum() + red.sum())

    # ---------------------------------------------------------------------- probability

    def residuals(self, p: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(p)
        inside = np.all((p >= self.low) & (p <= self.high), axis=1)
        size = np.exp(p[:, 2:4]) / self.axis(p)[:, None]
        closest = 1 - np.hypot(p[:, 10], p[:, 11])
        inside &= np.all(size < closest[:, None] * roche_lobe(p[:, 4:6]), axis=1)
        width = len(self.single.y) + sum(self._common.shape) + self.priors(p[:1]).shape[1]
        out = np.full((len(p), width), 1e6)
        if inside.any():
            q = p[inside]
            rows = np.hstack([self.misfit(q), self.priors(q)])
            out[inside] = np.where(np.isfinite(rows), rows, 1e6)
        return out

    def misfit(self, p: np.ndarray) -> np.ndarray:
        now = self.predict(p)
        mean = self.single.y - np.hstack([now["mean"], now["infrared"]])
        return np.hstack([mean @ self.single.whiten.T, self.transit_misfit(now)])

    def transit_misfit(self, now: dict) -> np.ndarray:
        """Normalised misfit of every transit once the common errors have taken their share."""
        colour = np.einsum("nkl,ank->anl", self._root, now["ratio"]) - self._target
        g = (now["g"] - self.g) / self.g_error
        raw = np.hstack([colour.reshape(len(g), -1), g])
        common = raw @ self._solve.T
        return np.hstack([raw - common @ self._common.T, common])

    def steady_g(self, p: np.ndarray) -> np.ndarray:
        """G brightness of every transit without the slow waves found next to binary ``p``."""
        now = self.predict(p)
        common = self.transit_misfit(now)[0, -self._common.shape[1] :]
        return self.g + self.g_error * (self._common @ common)[-len(self.g) :]

    def priors(self, p: np.ndarray) -> np.ndarray:
        """Normalised distances from every prior, ``(n, n_prior)``."""
        one = self.single
        out = [(p[:, 6] - one.metallicity[0]) / one.metallicity[1]]
        if one.extinction is not None:
            out.append(one.off_known_dust(p[:, 7], np.maximum(p[:, 0], p[:, 1])))
        else:  # exponential, written as a square
            usual = DUST_NEARBY + DUST_PER_KPC * np.exp(p[:, 8]) / 1000
            out.append(np.sqrt(2 * (np.maximum(p[:, 7], 0) + 0.02) / usual))
        if one.parallax is not None:
            out.append((1000 * np.exp(-p[:, 8]) - one.parallax[0]) / one.parallax[1])
        for k in (0, 1):
            usual = usual_mass(p[:, k] / np.log(10), p[:, 2 + k] / np.log(10))
            off = (p[:, 4 + k] / np.log(10) - usual) / MASS_SPREAD
            out.append(np.sqrt(4 * np.log1p(off**2 / 4)) * np.sign(off))  # allows odd stars
        # Any orientation is as likely as any other, so e sin w is usually no larger than e cos w.
        out.append(np.sqrt(2 * np.log1p(p[:, 11] ** 2 / (p[:, 10] ** 2 + 0.003**2))))
        # Tides have made most short orbits round.
        out.append(np.hypot(p[:, 10], p[:, 11]) / (0.03 + 0.4 / (1 + (5 / self.period) ** 2)))
        out += [p[:, k] / (1e3 * self.duration / 4) for k in (12, 13)]
        return np.stack(out, axis=1)

    def log_probability(self, p: np.ndarray) -> np.ndarray:
        cost = 0.5 * np.sum(self.residuals(p) ** 2, axis=1)
        return np.where(cost < 1e10, -cost, -np.inf)

    # ----------------------------------------------------------------------------- search

    def optimise(self) -> list[np.ndarray]:
        """Best fit first, then any other solution that the data cannot rule out."""
        orbits = [self.secondary]
        if self.secondary is not None and abs(self.secondary - 0.5) > 0.1 * self.duration:
            orbits.append(0.5)  # the listed phase may be the edge of an eclipse half an orbit away
        starts = [
            [self._start(k, j, one, c) for j in self._ratios(c) for k in RADIUS_RATIOS]
            for one in self.alone
            for c in orbits
        ]
        self.set_errors(starts[0][len(RADIUS_RATIOS) // 2])
        found = []
        for group in starts:
            tried = [self._least_squares(p, 25) for p in group]
            found += sorted(tried, key=lambda p: -self.log_probability(p)[0])[:N_KEPT]
        for _ in range(3):
            best = max(found, key=lambda p: self.log_probability(p)[0])
            self._mean_errors(best)
            self._measure_noise(best)
            self._transit_errors(best)
            found = [self._least_squares(p, 25) for p in found]
        found.sort(key=lambda p: -self.log_probability(p)[0])
        for p in found[:1] + [q for q in found[1:] if self._ratio(q) * self._ratio(found[0]) < 0]:
            found = found + self._valley(p)
        value = np.array([self.log_probability(p)[0] for p in found])
        order = np.argsort(-value)
        return [found[k] for k in order if value[k] > value.max() - RIVAL_LIMIT]

    @staticmethod
    def _ratio(p: np.ndarray) -> float:
        return p[3] - p[2]

    def _valley(self, p: np.ndarray) -> list[np.ndarray]:
        """Best fits at other ratios of the radii.

        Partial eclipses look alike for a range of ratios, a curved valley that a sampler started
        at its lowest point would explore only slowly.
        """
        out, limit = [], self.log_probability(p)[0] - RIVAL_LIMIT
        for step in (0.08, -0.08):
            q = p
            for k in range(1, 16):
                q = self._least_squares(q, 12, self._ratio(p) + k * step)
                if self.log_probability(q)[0] < limit:
                    break
                out.append(q)
        return out

    def _measure_noise(self, p: np.ndarray) -> None:
        """Raise the errors of transits to their scatter, apart for those inside eclipse."""
        rest = self.transit_misfit(self.predict(p))[0]
        n, k = len(self.time), N_FUNCTIONS
        colour = np.mean(rest[: n * k].reshape(n, k) ** 2, axis=1)
        self.xp_inflation = self.xp_inflation * _inflation(colour, self._depth(self.time) > 0, 0.9)
        if len(self.g):
            g = rest[n * k : n * k + len(self.g)] ** 2
            size = _inflation(g, self._depth(self.g_time) > 0, 0.455)
            self.g_error = self.g_error * np.sqrt(size)

    def _ratios(self, secondary: float | None) -> tuple[float, ...]:
        """Ratios of surface brightness to start from, if star 2 hides at this phase."""
        first, second = self._depths(secondary)
        if second <= NOT_SEEN:
            return 0.05, 0.4, 0.9
        measured = min(second / first, 1.0)
        return measured, measured**0.5, 0.9  # few spectra may hit the middle of an eclipse

    def _start(
        self, k: float, ratio: float, one: np.ndarray, secondary: float | None
    ) -> np.ndarray:
        """A binary that has about the light of ``one`` star, for given ratios of the two.

        ``k`` is the radius of star 2 divided by that of star 1, and ``ratio`` the same for their
        surface brightness. Star 2 hides at the phase ``secondary``.
        """
        ln_teff, _, z, a0, ln_angle = one[:5]
        nodes = np.linspace(*self.single.grid.limits()[0] * [1.001, 0.999], 400)
        light = self.grid.flux(nodes, 4.3, z, extend=True)[:, : self.n].mean(axis=1)
        t1 = np.exp(ln_teff)
        for _ in range(8):
            t2 = np.interp(ratio * np.interp(t1, nodes, light), light, nodes)
            share = k**2 * ratio / (1 + k**2 * ratio)
            t1 = np.clip(np.exp(ln_teff) + share * (t1 - t2), nodes[0], nodes[-1])
        brightness = np.interp([np.exp(ln_teff), t1, t2], nodes, light)
        angle = ln_angle + 0.5 * np.log(brightness[0] / (brightness[1] + k**2 * brightness[2]))
        if self.single.parallax is not None:
            ln_d = one[5]
        else:  # an ordinary star of this temperature
            ln_d = np.log((t1 / SUN_TEFF) ** 1.1 * R_SUN / PARSEC) - angle
        radius = angle + ln_d + np.log(PARSEC / R_SUN)
        p = np.zeros(len(NAMES))
        p[:4] = np.log(t1), np.log(t2), radius, radius + np.log(k)
        p[4:6] = usual_mass(p[:2] / np.log(10), p[2:4] / np.log(10)) * np.log(10)
        p[6:9] = z, a0, ln_d
        if secondary is not None:
            p[10] = np.clip((secondary - 0.5) * np.pi / 2, -0.6, 0.6)
        sum_radii = np.exp(p[2:4]).sum() / self.axis(p[None])[0]
        room = np.min(roche_lobe(p[None, 4:6])[0] * self.axis(p[None]) / np.exp(p[2:4]))
        room *= 0.9 * (1 - np.hypot(p[10], p[11]))
        if room < 1:  # the parallax or the mass is far off: make the stars fit
            p[[2, 3, 8]] += np.log(room)
            sum_radii *= room
        trial = np.repeat(p[None], 40, axis=0)
        trial[:, 9] = np.linspace(0, 0.98 * min(sum_radii, 0.9), 40)
        now = self.predict(trial)
        misfit = now["g"] - self.g if len(self.g) else now["ratio"][..., 0] - self.brightness
        return trial[np.minimum(np.abs(misfit), 0.1).sum(axis=1).argmin()]

    def _depths(self, secondary: float | None) -> tuple[float, float]:
        """Rough depths of both eclipses in G, or in XP without it."""
        time, light = (self.g_time, self.g) if len(self.g) else (self.time, self.brightness)
        phase = (time - self.epoch) / self.period
        level = np.median(light[self._depth(time) < 0]) if (self._depth(time) < 0).any() else 1.0
        out = []
        for centre in (0.0, secondary):
            if centre is None:
                out.append(NOT_SEEN)
                continue
            near = np.abs((phase - centre + 0.5) % 1 - 0.5) < 0.3 * self.duration
            out.append(max(1 - light[near].min() / level, 0.003) if near.any() else NOT_SEEN)
        return out[0], out[1]

    def _least_squares(self, p: np.ndarray, n: int = 60, ratio: float | None = None) -> np.ndarray:
        """Best fit near ``p``, if wanted with a fixed log ratio of the radii."""
        lo, hi = self.low + 1.01 * STEPS, self.high - 1.01 * STEPS

        def rows(q: np.ndarray) -> np.ndarray:
            out = self.residuals(q)
            if ratio is None:
                return out
            q = np.atleast_2d(q)
            return np.hstack([out, (q[:, 3:4] - q[:, 2:3] - ratio) / 0.003])

        def jacobian(q: np.ndarray) -> np.ndarray:
            shift = np.diag(STEPS)
            both = rows(np.vstack([q + shift, q - shift]))
            return ((both[: len(q)] - both[len(q) :]) / (2 * STEPS[:, None])).T

        if ratio is not None:  # keep the light of both stars together
            p, change = p.copy(), ratio - (p[3] - p[2])
            p[2:4] += np.array([-0.5, 0.5]) * change
        return least_squares(
            lambda q: rows(q)[0],
            np.clip(p, lo, hi),
            jac=jacobian,
            bounds=(lo, hi),
            x_scale=UNITS,
            max_nfev=n,
        ).x

    def spread(self, p: np.ndarray) -> np.ndarray:
        """Square root of the covariance near a solution, ``(n, n)``."""
        shift = np.diag(STEPS)
        both = self.residuals(np.vstack([p + shift, p - shift]))
        slope = (both[: len(p)] - both[len(p) :]) / (2 * STEPS[:, None])
        slope = np.where(np.abs(slope) < 1e5, slope, 0) * UNITS[:, None]
        values, vectors = np.linalg.eigh(slope @ slope.T + 0.1 * np.eye(len(p)))
        return UNITS[:, None] * vectors / np.sqrt(values)


def _inflation(square: np.ndarray, inside: np.ndarray, usual: float) -> np.ndarray:
    """Factors for the variance. ``usual`` is the median square of good data.

    The model bends to fit the few transits inside eclipses, so these never count as better than
    the others. A single outlier is weakened on its own.
    """
    usual_size = max(np.median(square[~inside]) / usual, 0.3) if (~inside).sum() > 5 else 1.0
    size = np.full(len(square), usual_size)
    if inside.sum() > 3:
        size[inside] = max(usual_size, np.median(square[inside]) / usual)
    return size * np.maximum(1, square / (9 * usual * size))


def fit_binary(
    spectra: list[BandSpectrum],
    fit: RatioFit,
    data: CoefficientData,
    g_flux: Mapping[int, tuple[float, float]] | None = None,
    parallax: tuple[float, float] | None = None,
    infrared: InfraredData | None = None,
    extinction: tuple[float, float] | None = None,
    metallicity: tuple[float, float] = METALLICITY_PRIOR,
    rv: float = 3.1,
    grid: AtmosphereGrid | None = None,
    n_steps: int = 1200,
    seed: int = 0,
) -> BinaryParameters:
    """Fit both stars of an eclipsing binary. ``fit`` must use :class:`varixp.Eclipses`.

    ``g_flux`` is ``{transit_id: (relative G flux, error)}``. The other options are those of
    :func:`varixp.sed.fit_star`.
    """
    if not hasattr(fit.timebasis, "secondary_phase"):
        raise ValueError("fit the star with varixp.Eclipses first, so that both eclipses are known")
    parallax = usable_parallax(parallax)
    model = BinaryModel(
        spectra,
        fit,
        data,
        g_flux,
        parallax,
        infrared,
        extinction,
        metallicity,
        rv,
        grid or load_grid(),
    )
    solutions = model.optimise()
    rng = np.random.default_rng(seed)
    size = max(48, 8 * len(NAMES))
    around = [(p, 0.5 * model.spread(p)) for p in solutions]
    starts = []
    for k in range(size):
        p, root = around[k % len(around)]
        near = p + root @ rng.standard_normal(len(p))
        near = np.clip(near, model.low + STEPS, model.high - STEPS)
        possible = np.isfinite(model.log_probability(near)[0])
        starts.append(near if possible else p)
    chain = sample(model.log_probability, starts, 0.01 * UNITS, n_steps, rng, solutions)
    flat = chain[n_steps // 3 :: 5].reshape(-1, len(NAMES))
    low, middle, high = np.percentile(flat, [16, 50, 84], axis=0)
    away = np.sum(((flat - middle) / np.maximum(high - low, 1e-9)) ** 2, axis=1)
    typical = flat[away.argmin()]  # one solution for the figure, the same as in the table
    samples = _physical(model, _widened(flat, rng))
    summary = {}
    for name, values in samples.items():
        low, middle, high = np.percentile(values, [16, 50, 84])
        summary[name] = (float(middle), float(low), float(high))
    out = BinaryParameters(samples, summary, typical, model, fit)
    out.warnings += _warnings(out)
    ratio = solutions[0][3] - solutions[0][2]
    if not np.ptp(flat[:, 3] - flat[:, 2]) > 0 or not _within(ratio, flat[:, 3] - flat[:, 2]):
        out.warnings.append(
            f"The single best fit has a ratio of radii of {np.exp(ratio):.2f}, outside the range "
            "above, so the stars may be the other way round."
        )
    if (rival := _rival(model, solutions, flat)) is not None:
        other = _physical(model, rival[None])
        less = np.exp(model.log_probability(solutions[0])[0] - model.log_probability(rival)[0])
        out.warnings.append(
            f"Another solution is only {less:.0f} times less likely: {other['teff1'][0]:.0f} and "
            f"{other['teff2'][0]:.0f} K, {other['radius1'][0]:.2f} and {other['radius2'][0]:.2f} "
            "Rsun. The ranges above leave it out, but no model is perfect. Velocities can decide."
        )
    return out


def _rival(model: BinaryModel, solutions: list[np.ndarray], flat: np.ndarray) -> np.ndarray | None:
    """The best solution far outside the printed ratios of radii, if it is nearly as good."""
    low, high = np.percentile(flat[:, 3] - flat[:, 2], [16, 84])
    far = max(high - low, 0.25)
    enough = model.log_probability(solutions[0])[0] - NEARLY_AS_GOOD
    for p in solutions[1:]:
        ratio = p[3] - p[2]
        if max(low - ratio, ratio - high) > far and model.log_probability(p)[0] > enough:
            return p
    return None


def _within(value: float, samples: np.ndarray) -> bool:
    low, high = np.percentile(samples, [0.5, 99.5])
    return low <= value <= high


def _warnings(pair: BinaryParameters) -> list[str]:
    out, model = [], pair.model
    if min(pair["teff1"], pair["teff2"]) < COOLEST:
        out.append(f"A star is below {COOLEST:,} K, where the model atmospheres are off.")
    if max(pair["teff1"], pair["teff2"]) > HOTTEST:
        out.append(f"A star is above {HOTTEST:,} K, where Gaia's spectra say less about it.")
    first, second = model._depths(model.secondary)
    middle = model.predict(pair.best, g_time=np.array([model.epoch]))["g"][0, 0]
    first = max(first, 1 - middle)  # there may be no spectrum in the middle
    phase = (model.time - model.epoch) / model.period
    opposite = np.abs(phase % 1 - 0.5) < 0.35 * model.duration
    if model.secondary is None and not opposite.any():
        out.append("No spectrum was taken half an orbit after the eclipse, where star 2 may hide.")
    elif first > 0.15 and second < 0.1 * first:
        out.append(
            "Only one deep eclipse is seen. If the stars are alike, the true period is twice as "
            f"long, {2 * model.period:.6g} days: fit again with `source.timebasis().doubled()` or "
            "`varixp binary --double-period`."
        )
    centres = {"primary": 0.0, "secondary": model.secondary}
    for name, centre in centres.items():
        if centre is None:
            out.append(
                "No secondary eclipse was found, so star 2 rests on the mean spectrum and the "
                "shape of the other eclipse."
            )
        elif np.sum(np.abs((phase - centre + 0.5) % 1 - 0.5) < 0.35 * model.duration) < 2:
            out.append(f"Fewer than two spectra lie well inside the {name} eclipse.")
    size = max(pair["relative_radius1"], pair["relative_radius2"])
    if size > CLOSE:
        out.append(
            f"The stars are close (a radius of {size:.2f} separations), so they are not spheres "
            "and heat each other. Treat the values as rough."
        )
    _, low, high = pair.summary["radius_ratio"]
    if high > 1.3 * low:
        out.append(
            f"The eclipses allow a ratio of radii from {low:.2f} to {high:.2f}, so the single "
            "radii are uncertain. The temperatures depend on this much less."
        )
    if _third_light(pair.fit, model.secondary):
        out.append(
            "Both eclipses are much deeper in blue than in red. Two stars alone cannot do that. "
            "A cool third star can, and then the values of both stars are wrong."
        )
    inside = model._depth(model.g_time) > 0
    miss = np.median(model.g_error[inside]) if inside.sum() > 3 else 0.0
    if miss > ECLIPSE_MISFIT:
        out.append(
            f"The model misses the brightness inside the eclipses by about {100 * miss:.0f}%. "
            "Stars that nearly touch, spots or a third star would do this."
        )
    if abs(excess := mass_excess(pair)) > UNUSUAL_MASS:
        more = "heavier" if excess > 0 else "lighter"
        out.append(
            f"The orbit needs stars that are {abs(10**excess - 1):.0%} {more} than usual for their "
            "temperatures and radii. Either they have exchanged mass, or some of the values, the "
            "parallax or the period are wrong."
        )
    if model.single.model_error > 0.08:
        out.append(
            f"The best model misses the spectrum by about {100 * model.single.model_error:.0f}%, "
            "so the parameters may be wrong. A third star would do this."
        )
    return out


def mass_excess(pair: BinaryParameters) -> float:
    """Total mass that the orbit needs, relative to what such stars usually weigh, in dex."""
    masses = [usual_mass(np.log10(pair[f"teff{k}"]), np.log10(pair[f"radius{k}"])) for k in (1, 2)]
    return float(np.log10((pair["mass1"] + pair["mass2"]) / np.sum(10 ** np.array(masses))))


def _third_light(fit: RatioFit, secondary: float | None) -> bool:
    """True if both eclipses are clearly deeper in blue, which light from two stars forbids.

    The hotter star has a larger share of the blue light and the cooler one of the red light, so
    only one eclipse can be deeper in blue. Limb darkening changes this by less than 5%.
    """
    if secondary is None:
        return False
    for eclipse in depth_spectra(fit, [0.0, secondary]):
        blue, red = (int(np.abs(eclipse.wavelength - w).argmin()) for w in (450, 900))
        value, error = eclipse.value, (eclipse.high - eclipse.low) / 2
        excess = value[blue] - value[red]
        noise = np.hypot(error[blue], error[red])
        if excess < max(0.1 * value[red], 3 * noise):
            return False
    return True


def _widened(p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Samples that also scatter by the errors that the fit cannot know."""
    p = p.copy()
    teff, size, ratio = rng.standard_normal((3, len(p), 1))
    p[:, :2] += TEFF_UNKNOWN * teff
    p[:, 2:4] += SIZE_UNKNOWN * size + RATIO_UNKNOWN / 2 * ratio * [-1, 1]
    return p


def _physical(model: BinaryModel, p: np.ndarray) -> dict[str, np.ndarray]:
    out, axis = {}, model.axis(p)
    for k in (0, 1):
        teff, radius = np.exp(p[:, k]), np.exp(p[:, 2 + k])
        out[f"teff{k + 1}"], out[f"radius{k + 1}"] = teff, radius
        out[f"luminosity{k + 1}"] = radius**2 * (teff / SUN_TEFF) ** 4
        out[f"logg{k + 1}"] = model.logg(p)[:, k]
        out[f"mass{k + 1}"] = np.exp(p[:, 4 + k])
        out[f"relative_radius{k + 1}"] = radius / axis
    out["teff_ratio"] = out["teff2"] / out["teff1"]
    out["radius_ratio"] = out["radius2"] / out["radius1"]
    out["metallicity"], out["a0"], out["distance"] = p[:, 6], p[:, 7], np.exp(p[:, 8])
    out["inclination"] = np.degrees(np.arccos(p[:, 9]))
    out["eccentricity"] = np.hypot(p[:, 10], p[:, 11])
    return out
