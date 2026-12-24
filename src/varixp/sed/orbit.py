"""Where two stars are on their orbit, and how much light one hides of the other."""

from __future__ import annotations

from functools import lru_cache
from importlib.resources import files

import numpy as np

# Mean wavelength in nm of the filters U, B, V, R, I and J of the limb-darkening table.
LIMB_WAVELENGTH = np.array([366.0, 436.0, 545.0, 641.0, 798.0, 1220.0])
_ANGLE, _WEIGHT = (0.5 * np.pi * a for a in np.polynomial.legendre.leggauss(24))


def separation(phase, cos_i, e_cos, e_sin) -> tuple[np.ndarray, np.ndarray]:
    """Distance between the centres on the sky, in semi-major axes, and which star is in front.

    ``phase`` is ``(n, n_time)`` with zero at the primary eclipse, when star 2 is in front of
    star 1. The orbit is ``(n,)`` each. The second result is True where star 2 is in front.
    """
    cos_i, e_cos, e_sin = (np.atleast_1d(v)[:, None] for v in (cos_i, e_cos, e_sin))
    e, omega = np.hypot(e_cos, e_sin), np.arctan2(e_sin, e_cos)
    root = np.sqrt((1 - e) / (1 + e))

    def mean_anomaly(true):
        eccentric = 2 * np.arctan2(root * np.sin(true / 2), np.cos(true / 2))
        return eccentric - e * np.sin(eccentric)

    mean = 2 * np.pi * phase + mean_anomaly(np.pi / 2 - omega)
    mean = (mean + np.pi) % (2 * np.pi) - np.pi
    x = mean + 0.85 * e * np.sign(mean)
    for _ in range(8):
        x = x - (x - e * np.sin(x) - mean) / (1 - e * np.cos(x))
    true = 2 * np.arctan2(np.sin(x / 2), root * np.cos(x / 2))
    towards = np.sin(true + omega)
    distance = 1 - e * np.cos(x)
    return distance * np.sqrt(np.maximum(1 - towards**2 * (1 - cos_i**2), 0)), towards > 0


def hidden(z: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Part of a disc of radius 1 behind a disc of radius ``k`` at distance ``z``: ``(..., 3)``.

    The three numbers are averages over the whole disc of 1, 1 - mu and (1 - mu)^2 in the hidden
    part, where mu is the cosine of the angle to the surface. A disc of even brightness loses the
    first. A disc with quadratic limb darkening a, b loses ``(h0 - a h1 - b h2)`` of its light
    divided by ``1 - a / 3 - b / 6``.
    """
    z, k = np.broadcast_arrays(z, k)
    out = np.zeros((*z.shape, 3))
    m = z < 1 + k
    z, k = np.maximum(z[m], 1e-9), k[m]
    # Rings closer to the centre than k - z are hidden as a whole.
    c = np.sqrt(1 - np.clip(k - z, 0, 1) ** 2)
    full = np.stack([1 - c**2, 1 - c**2 - 2 / 3 * (1 - c**3)], -1)
    full = np.concatenate(
        [full, (1 - c**2 - 4 / 3 * (1 - c**3) + (1 - c**4) / 2)[:, None]], axis=-1
    )
    low, high = np.minimum(np.abs(z - k), 1), np.minimum(z + k, 1)
    # The sine removes the square roots at both ends, so 24 points are enough.
    half = (high - low)[:, None] / 2
    r = (high + low)[:, None] / 2 + half * np.sin(_ANGLE)
    cosine = (r**2 + (z**2 - k**2)[:, None]) / np.maximum(2 * r * z[:, None], 1e-12)
    share = np.arccos(np.clip(cosine, -1, 1)) / np.pi
    weight = 2 * r * share * half * np.cos(_ANGLE) * _WEIGHT
    edge = 1 - np.sqrt(np.maximum(1 - r**2, 0))
    ring = np.stack([weight.sum(-1), (weight * edge).sum(-1), (weight * edge**2).sum(-1)], -1)
    out[m] = full + ring
    return out


@lru_cache(maxsize=1)
def _limb_table() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Log temperatures, gravities and coefficients ``(teff, logg, 2, filter)``."""
    path = files("varixp.data").joinpath("limb_darkening.csv")
    table = np.genfromtxt(path, delimiter=",", names=True)
    teff, logg = np.unique(table["teff"]), np.unique(table["logg"])
    names = [f"{c}_{f}" for c in "ab" for f in "UBVRIJ"]
    values = np.stack([table[n] for n in names], axis=-1)
    return np.log(teff), logg, values.reshape(len(teff), len(logg), 2, len(LIMB_WAVELENGTH))


def limb_darkening(ln_teff, logg, wavelength) -> np.ndarray:
    """Quadratic coefficients a and b of stars at each wavelength: ``(n, 2, n_wavelength)``."""
    teffs, loggs, table = _limb_table()
    i, s = _place(teffs, np.atleast_1d(ln_teff))
    j, t = _place(loggs, np.atleast_1d(logg))
    s, t = s[:, None, None], t[:, None, None]
    values = (1 - s) * ((1 - t) * table[i, j] + t * table[i, j + 1])
    values = values + s * ((1 - t) * table[i + 1, j] + t * table[i + 1, j + 1])
    k, u = _place(LIMB_WAVELENGTH, np.asarray(wavelength, float))
    return values[..., k] * (1 - u) + values[..., k + 1] * u


def _place(nodes: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.clip(x, nodes[0], nodes[-1])
    k = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    return k, (x - nodes[k]) / (nodes[k + 1] - nodes[k])
