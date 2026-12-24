"""Temperature, radius and luminosity through a cycle or through time."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..core import RatioFit, Result
from ..products.spectra import calibrated_bases, steady_flux, term_fluxes
from .fit import PARSEC, R_SUN, SUN_TEFF, StarModel, StarParameters

# nm. Leaves out 625 to 690 nm, where BP meets RP and bright stars show a false spike.
WAVELENGTH = np.r_[np.arange(400.0, 625, 4), np.arange(692.0, 985, 4)]
RATIO_FLOOR = 0.003  # fractional error of a ratio between two states
# Scatter left when known changes are added to real stars, as a fraction: a smooth curve does not
# follow every line. Added to the errors of temperature and radius at each phase.
CURVE_ERROR = {"teff": 0.001, "radius": 0.0035}
N_PAIRS = 100  # fitted curves, each paired with one possible star
MANY = 0.16  # share of the pairs, enough to move a 68% limit


@dataclass(repr=False)
class CycleParameters(Result):
    """Parameters at each phase or time. Arrays hold median, low and high: ``(3, n)``.

    The ``_shape`` limits leave out what shifts the whole curve, such as extinction and distance.
    Without a good parallax ``radius`` is relative to its mean and ``luminosity`` is missing.
    """

    coordinate: np.ndarray
    time: np.ndarray
    teff: np.ndarray
    teff_shape: np.ndarray
    radius: np.ndarray
    radius_shape: np.ndarray
    luminosity: np.ndarray | None
    amplitude: dict[str, tuple[float, float, float]]  # "teff" in K, "radius" as a fraction
    star: StarParameters
    fit: RatioFit
    radius_unit: str = "Rsun"
    warnings: list[str] = field(default_factory=list)

    def __str__(self) -> str:
        t, r = self.teff[0], self.radius[0]
        (dt, tl, th), (dr, rl, rh) = self.amplitude["teff"], self.amplitude["radius"]
        lines = [
            f"Temperature   {t.min():.0f} to {t.max():.0f} K, "
            f"change {dt:.0f} +{th - dt:.0f} -{dt - tl:.0f} K",
            f"Radius        {r.min():.3g} to {r.max():.3g} {self.radius_unit}, "
            f"change {100 * dr:.1f} +{100 * (rh - dr):.1f} -{100 * (dr - rl):.1f} %",
        ]
        if self.luminosity is not None:
            low, high = self.luminosity[0].min(), self.luminosity[0].max()
            lines.append(f"Luminosity    {low:.3g} to {high:.3g} Lsun")
        return "\n".join([*lines, *self.warnings])

    __repr__ = __str__


def fit_cycle(fit: RatioFit, star: StarParameters, n: int = 60, seed: int = 0) -> CycleParameters:
    """Follow one star through its changes, with its extinction, metallicity and mass fixed.

    The steady parameters come from ``star``. Only the change in the spectrum is used here, so
    errors of the calibration and of the models that stay the same cancel.
    """
    basis = fit.timebasis
    x = basis.grid(n)
    times = basis.time_of(x) if basis.periodic else x
    w = WAVELENGTH
    steady = steady_flux(fit.steady, w)
    error = np.hypot((steady.high - steady.low) / 2 / np.abs(steady.value), RATIO_FLOOR)
    rng = np.random.default_rng(seed)
    curves = fit.draws[rng.permutation(len(fit.draws))[:N_PAIRS]]
    terms = term_fluxes(fit, w)
    states = steady.value + np.einsum("tk,dkm,mw->dtw", basis.design(times), curves, terms)
    if star.data.averages_transits:
        usual = basis.design(fit.time[fit.used]).mean(axis=0)
        mean = steady.value + np.einsum("k,dkm,mw->dw", usual, curves, terms)
    else:
        mean = np.broadcast_to(steady.value, (len(curves), len(w)))
    change = np.log(np.maximum(states, 1e-3 * steady.value) / mean[:, None])

    stars = star.chain[rng.integers(len(star.chain), size=len(curves))]
    model = StarModel(star.data, rv=star.rv, grid=star.grid)
    ln_teff, ln_size, cooler, hotter = _follow(model, stars, change, w, error)

    teff = np.exp(ln_teff)
    size = np.exp(ln_size)  # relative to the star's mean state
    has_distance = stars.shape[1] > 5
    radius, unit, luminosity = size / size.mean(axis=1, keepdims=True), "of the mean", None
    if has_distance:
        radius = size * np.exp(stars[:, 4:5] + stars[:, 5:6]) * PARSEC / R_SUN
        unit, luminosity = "Rsun", _limits(radius**2 * (teff / SUN_TEFF) ** 4)
    level = teff.mean(axis=1, keepdims=True)
    scale = radius.mean(axis=1, keepdims=True)
    t_error = CURVE_ERROR["teff"] * np.median(level)
    r_error = CURVE_ERROR["radius"] * np.median(scale)
    out = CycleParameters(
        coordinate=x,
        time=times,
        teff=_limits(teff, t_error),
        teff_shape=_limits(teff - level + np.median(level), t_error),
        radius=_limits(radius, r_error),
        radius_shape=_limits(radius / scale * np.median(scale), r_error),
        luminosity=luminosity,
        amplitude={
            "teff": tuple(map(float, _limits(np.ptp(teff, axis=1), 2**0.5 * t_error))),
            "radius": tuple(
                map(float, _limits(np.ptp(radius / scale, axis=1), 2**0.5 * CURVE_ERROR["radius"]))
            ),
        },
        star=star,
        fit=fit,
        radius_unit=unit,
    )
    for outside, limit, word, kind in (
        (cooler, star.grid.limits()[0, 0], "cooler", "an upper"),
        (hotter, star.grid.limits()[0, 1], "hotter", "a lower"),
    ):
        if outside.any():
            out.warnings.append(
                f"The star may be {word} than the models ({limit:.0f} K) at {outside.sum()} of "
                f"{len(x)} points. The temperature there is {kind} limit, and the change too small."
            )
    if not fit.verdict.supported:
        out.warnings.append("The data do not support a colour change, so neither a change here.")
    if fit.verdict.sharp:
        out.warnings.append(
            "Part of the change is not smooth in wavelength, for example a line or a neighbouring "
            "star, so the temperature and radius changes may be wrong."
        )
    if "eclipse" in basis.name.lower():
        out.warnings.append(
            "This star is eclipsing: these are the values of one star with the same total light. "
            "Use `binary_parameters` for its two stars."
        )
    return out


def _follow(model: StarModel, stars, change, w, error) -> tuple[np.ndarray, ...]:
    """Log temperature and log relative size that reproduce ``change``: ``(n_star, n_time)``.

    Also the times when many of the stars leave the models, on the cool and on the hot side.
    """
    recorded = calibrated_bases(w).T @ model.operator[:106]
    n_star, n_time, _ = change.shape
    weight = error**-2 / np.sum(error**-2)

    def log_flux(ln_teff: np.ndarray, ln_size: np.ndarray) -> np.ndarray:
        p = np.repeat(stars[:, :5], ln_teff.shape[1], axis=0)
        p[:, 0] = np.clip(ln_teff.ravel(), model.low[0], model.high[0])
        gravity = p[:, 1] - 2 * ln_size.ravel() / np.log(10)  # the mass stays the same
        p[:, 1] = np.clip(gravity, model.low[1], model.high[1])
        return np.log(model.flux(p) @ recorded.T).reshape(n_star, -1, len(w))

    ln_teff = np.repeat(stars[:, :1], n_time, axis=1)
    ln_size = np.zeros_like(ln_teff)
    start = log_flux(ln_teff[:, :1], ln_size[:, :1])
    step = 2e-3
    coolest, hottest = model.low[0] + 1e-6, model.high[0] - step  # inside, despite rounding
    for _ in range(6):
        now = log_flux(ln_teff, ln_size)
        slope = (log_flux(ln_teff + step, ln_size) - now) / step
        rest = change - (now - start) - 2 * ln_size[..., None]
        a, b = (slope * weight).sum(-1), (rest * weight).sum(-1)
        centred = slope - a[..., None]
        dt = (centred * (rest - b[..., None]) * weight).sum(-1) / (centred**2 * weight).sum(-1)
        dt = np.clip(ln_teff + np.clip(dt, -0.1, 0.1), coolest, hottest) - ln_teff
        ln_teff, ln_size = ln_teff + dt, ln_size + (b - a * dt) / 2
        if np.abs(dt).max() < 1e-5:
            break
    cooler, hotter = ln_teff <= coolest + 1e-9, ln_teff >= hottest - 1e-9
    return ln_teff, ln_size, *(np.mean(out, axis=0) > MANY for out in (cooler, hotter))


def _limits(values: np.ndarray, extra: float = 0.0) -> np.ndarray:
    """Median and 68% limits, widened by an independent error."""
    middle, low, high = np.percentile(values, [50, 16, 84], axis=0)
    return np.stack(
        [middle, middle - np.hypot(middle - low, extra), middle + np.hypot(high - middle, extra)]
    )
