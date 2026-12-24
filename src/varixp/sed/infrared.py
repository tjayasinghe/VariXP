"""Infrared photometry from 2MASS and WISE, which the DR4 spectra do not reach."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files

import numpy as np

# Flux of a star of magnitude zero in W m-2 nm-1: Cohen et al. (2003), Jarrett et al. (2011).
ZERO_FLUX = {"J": 3.129e-12, "H": 1.133e-12, "Ks": 4.283e-13, "W1": 8.1787e-14, "W2": 2.4150e-14}
MAG_FLOOR = 0.03  # added to the quoted errors, for zero points and filter curves


@lru_cache(maxsize=1)
def _filters() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    table = np.genfromtxt(
        files("varixp.data").joinpath("infrared_filters.csv"),
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
    )
    return {
        str(name): (
            table["nm"][table["filter"] == name],
            table["response"][table["filter"] == name],
        )
        for name in np.unique(table["filter"])
    }


@dataclass
class InfraredData:
    """Magnitudes in some of J, H, Ks, W1 and W2 (Vega)."""

    names: tuple[str, ...]
    mag: np.ndarray
    mag_error: np.ndarray

    @classmethod
    def from_magnitudes(cls, magnitudes: dict[str, tuple[float, float]]) -> InfraredData | None:
        """``{"J": (magnitude, error), ...}``. Missing values are skipped."""
        good = {}
        for name, pair in magnitudes.items():
            name = "Ks" if name == "K" else name
            if name not in ZERO_FLUX:
                raise ValueError(
                    f"infrared has no filter {name!r}. Choose from {', '.join(ZERO_FLUX)}."
                )
            try:
                mag, error = (float(x) for x in pair)
            except (TypeError, ValueError):
                raise ValueError(
                    f"infrared[{name!r}] must be (magnitude, error), not {pair!r}."
                ) from None
            if np.isfinite(mag + error):
                good[name] = mag, max(error, 0.0)
        if not good:
            return None
        mag, error = np.array(list(good.values()), float).T
        return cls(tuple(good), mag, error)

    @property
    def flux(self) -> np.ndarray:
        zero = np.array([ZERO_FLUX[name] for name in self.names])
        return zero * 10 ** (-0.4 * self.mag)

    @property
    def error(self) -> np.ndarray:
        return self.flux * 0.4 * np.log(10) * np.hypot(self.mag_error, MAG_FLOOR)

    @property
    def wavelength(self) -> np.ndarray:
        """Mean wavelength of each filter in nm."""
        return np.array([np.average(w, weights=r) for w, r in (_filters()[n] for n in self.names)])


def filter_matrix(names: tuple[str, ...], wavelength: np.ndarray) -> np.ndarray:
    """Mean flux in each filter as a matrix on ``wavelength`` (nm), weighted by photons."""
    rows, n = [], len(wavelength)
    for name in names:
        w, r = _filters()[name]
        fine = np.linspace(w[0], w[-1], 2000)
        weight = np.interp(fine, w, r) * fine
        k = np.clip(np.searchsorted(wavelength, fine) - 1, 0, n - 2)
        t = (fine - wavelength[k]) / (wavelength[k + 1] - wavelength[k])
        row = np.bincount(k, weight * (1 - t), n) + np.bincount(k + 1, weight * t, n)
        rows.append(row / row.sum())
    return np.array(rows)
