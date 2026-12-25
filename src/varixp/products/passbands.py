"""Wavelength windows and named filters.

GaiaXPy ships each filter as the integral of every basis function through it, not as a response
curve. The curve is recovered here from those 106 integrals as the smoothest non-negative one that
reproduces them, which gives it at about the resolution of the XP spectra themselves.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import gaiaxpy as gx
import numpy as np
from gaiaxpy.core.config import load_xpmerge_from_file, load_xpsampling_from_file
from scipy.optimize import nnls

from ..core import SteadySpectrum
from .spectra import XP_COVERAGE, calibrated_bases, calibrated_coefficients

SYSTEMS = {  # spoken name -> (GaiaXPy system, label)
    "sdss": ("DR4_SDSS", "SDSS"),
    "ps1": ("DR4_PanSTARRS1", "PS1"),
    "panstarrs": ("DR4_PanSTARRS1", "PS1"),
    "panstarrs1": ("DR4_PanSTARRS1", "PS1"),
    "lsst": ("DR4_LSST", "LSST"),
    "rubin": ("DR4_LSST", "LSST"),
    "johnson": ("DR4_JKC", "Johnson-Cousins"),
    "cousins": ("DR4_JKC", "Johnson-Cousins"),
    "johnson-cousins": ("DR4_JKC", "Johnson-Cousins"),
    "gaia": ("DR4_Gaia_Vega", "Gaia"),
    "des": ("DR4_DES", "DES"),
    "skymapper": ("DR4_Sky_Mapper", "SkyMapper"),
}
MAX_OUTSIDE = 0.01  # largest share of a filter's response allowed beyond the XP coverage
GRID = np.arange(XP_COVERAGE[0], XP_COVERAGE[1] + 1, 2.0)  # nm
LIGHT_SPEED = 2.99792458e17  # nm/s
AB_ZERO = 3.6307805e-23  # W m-2 Hz-1, flux of a star of AB magnitude zero
_LIMITS = (330.0, 1050.0)  # nm, widest range gaiaxpy.calibrate accepts
_KNOTS = np.arange(_LIMITS[0], _LIMITS[1] + 1, 8.0)
_SMOOTH = 0.01


@dataclass(frozen=True, eq=False)
class Passband:
    """``weight`` multiplies flux per nm on :data:`GRID` when averaging over the passband."""

    label: str
    window: tuple[float, float]
    weight: np.ndarray
    integrals: np.ndarray | None = None  # of the basis functions through a filter, by GaiaXPy
    zero_point: float = 0.0

    def magnitude(self, coefficients: np.ndarray) -> float:
        """Magnitude of a spectrum, from its 106 coefficients on ESA's flux scale.

        Filters keep the convention of their system: Vega for Johnson-Cousins and Gaia, AB for the
        others and for windows.
        """
        if self.integrals is not None:
            return float(self.zero_point - 2.5 * np.log10(coefficients @ self.integrals))
        flux = self.weight @ (coefficients @ calibrated_bases(GRID))
        return float(-2.5 * np.log10(flux / (LIGHT_SPEED * self.weight @ GRID**-2.0) / AB_ZERO))


def _window(lo: float, hi: float) -> Passband:
    lo, hi = float(lo), float(hi)
    if not XP_COVERAGE[0] <= lo < hi <= XP_COVERAGE[1]:
        raise ValueError(
            f"the window {lo:g}-{hi:g} nm must be increasing and lie within the XP coverage, "
            f"{XP_COVERAGE[0]:g} to {XP_COVERAGE[1]:g} nm"
        )
    step = GRID[1] - GRID[0]
    inside = np.minimum(GRID + step / 2, hi) - np.maximum(GRID - step / 2, lo)
    return Passband(f"{lo:g}–{hi:g} nm", (lo, hi), np.clip(inside / step, 0, 1))


@lru_cache(maxsize=16)
def _integrals(system: str) -> np.ndarray:
    """Every basis function through every filter of a system: one row each for BP, then RP."""
    sampled = load_xpsampling_from_file(gx.PhotometricSystem[system].value.get_system_file())
    return np.vstack([sampled["bp"], sampled["rp"]])


@lru_cache(maxsize=64)
def _response(system: str, index: int) -> tuple[np.ndarray, float]:
    """Photon response on ``_KNOTS`` and the share of it that lies beyond the XP coverage."""
    file = gx.PhotometricSystem[system].value.get_system_file()
    target = _integrals(system)[:, index]
    target = target / np.abs(target).max()
    fine = np.arange(_LIMITS[0], _LIMITS[1] + 1, 2.0)
    hat = np.clip(1 - np.abs(fine[:, None] - _KNOTS) / (_KNOTS[1] - _KNOTS[0]), 0, None)
    a = (calibrated_bases(fine, _LIMITS) * fine) @ hat
    a /= np.abs(a).max()
    a *= np.abs(np.linalg.lstsq(a, target, rcond=1e-2)[0]).max()
    bend = _SMOOTH * np.diff(np.eye(len(_KNOTS)), 2, axis=0)
    curve, _ = nnls(np.r_[a, bend], np.r_[target, np.zeros(len(bend))], maxiter=20000)
    outside = (_KNOTS < XP_COVERAGE[0]) | (_KNOTS > XP_COVERAGE[1])
    mean, quoted = np.average(_KNOTS, weights=curve), load_xpmerge_from_file(file)[0][index]
    beyond = _LIMITS[1] + 25 if quoted > mean else _LIMITS[0] - 25
    lost = (quoted - mean) / (beyond - mean)  # response past what GaiaXPy itself integrates
    return curve / curve.max(), float(curve[outside].sum() / curve.sum() + lost)


def _short(system: str, band: str) -> str:
    """GaiaXPy writes the Pan-STARRS bands as gp, rp, ip, zp and yp."""
    return band.removesuffix("p") if system == "DR4_PanSTARRS1" else band


def _label(system_label: str, band: str) -> str:
    if system_label == "Johnson-Cousins":
        system_label = "Cousins" if band in "RI" else "Johnson"
    return f"{system_label} {band}"


def _find(name: str) -> tuple[str, int, str]:
    words = re.split(r"[\s_.]+", name.strip().replace("Pan-STARRS", "PanSTARRS"))
    system, label = SYSTEMS.get(words[0].lower(), (None, None))
    if system is None or len(words) != 2:
        raise ValueError(
            f"unknown filter {name!r}. Write a system and a band, such as 'SDSS g' or 'Johnson V'. "
            f"Systems: {', '.join(dict.fromkeys(v[1] for v in SYSTEMS.values()))}"
        )
    bands = list(gx.PhotometricSystem[system].get_bands())
    short = [_short(system, b) for b in bands]
    match = [b for b, s in zip(bands, short, strict=True) if s == words[1]]
    if not match:
        raise ValueError(f"{label} has no band {words[1]!r}. GaiaXPy ships {', '.join(short)}")
    return system, bands.index(match[0]), _label(label, _short(system, match[0]))


def _filter(name: str) -> Passband:
    system, index, label = _find(name)
    curve, outside = _response(system, index)
    if outside > MAX_OUTSIDE:
        raise ValueError(
            f"{label} is not available: about {100 * outside:.0f}% of its response lies beyond the "
            f"XP coverage ({XP_COVERAGE[0]:g} to {XP_COVERAGE[1]:g} nm), and truncating it would "
            "give a different filter"
        )
    share = np.cumsum(curve) / curve.sum()
    window = tuple(float(np.interp(q, share, _KNOTS)) for q in (0.01, 0.99))
    weight = np.interp(GRID, _KNOTS, curve) * GRID
    zero_point = float(gx.PhotometricSystem[system].get_zero_points()[index])
    return Passband(label, window, weight, _integrals(system)[:, index], zero_point)


def resolve_passband(passband) -> Passband:
    """A ``(lo, hi)`` window in nm, or a filter name such as "SDSS g", "Johnson V" or "PS1 i".

    A window averages flux per nm. A filter weights by its photon response. Filters that reach
    beyond the XP coverage raise ValueError.
    """
    if isinstance(passband, str):
        return _filter(passband)
    try:
        lo, hi = passband
    except (TypeError, ValueError):
        raise ValueError(
            f"{passband!r} is not a passband. Write (lo, hi) in nm, or a filter such as 'SDSS g'."
        ) from None
    return _window(lo, hi)


def resolve_passbands(passbands) -> list[Passband]:
    """A list of passbands. A single filter name or window counts as a list of one."""
    try:
        single = isinstance(passbands, str) or (np.ndim(passbands) == 1 and np.size(passbands) == 2)
        single = single and (isinstance(passbands, str) or not isinstance(passbands[0], str))
    except ValueError:  # names and windows together
        single = False
    listed = [passbands] if single else list(passbands)
    if not listed:
        raise ValueError("Name at least one passband, such as (400, 500) or 'SDSS g'.")
    return [resolve_passband(p) for p in listed]


def steady_magnitude(steady: SteadySpectrum, filter_name: str) -> float:
    """Magnitude of the steady spectrum in a filter, or NaN where it has no light."""
    with np.errstate(invalid="ignore"):
        return float(resolve_passband(filter_name).magnitude(calibrated_coefficients(steady)))


def available_filters() -> dict[str, bool]:
    """Every named filter and whether XP covers it."""
    out = {}
    for system, label in dict.fromkeys(SYSTEMS.values()):
        for index, band in enumerate(gx.PhotometricSystem[system].get_bands()):
            out[_label(label, _short(system, band))] = _response(system, index)[1] <= MAX_OUTSIDE
    return out
