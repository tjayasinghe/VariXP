"""Interstellar extinction: Fitzpatrick (1999, PASP 111, 63)."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

REFERENCE = 541.4  # nm, where Gaia defines A0


def extinction_curve(wavelength, rv: float = 3.1) -> np.ndarray:
    """Extinction in magnitudes at ``wavelength`` (nm) for A0 = 1 mag, from 270 nm to infinity.

    A0 is the extinction at 541.4 nm, as in Gaia's own parameters. ``rv`` is the usual
    ratio of total to selective extinction.
    """
    w = np.asarray(wavelength, float)
    if np.any(w < 270):
        raise ValueError("the extinction curve starts at 270 nm")
    return _curve(w, rv) / _curve(np.array(REFERENCE), rv)


def _curve(w: np.ndarray, rv: float) -> np.ndarray:
    """A(w) / E(B-V): the paper's cubic spline through its anchor points."""
    x = 1000.0 / np.array([np.inf, 2650, 1220, 600, 547, 467, 411, 270, 260])
    c2 = -0.824 + 4.717 / rv
    c1 = 2.030 - 3.007 * c2
    uv = x[-2:] ** 2
    bump = uv / ((uv - 4.596**2) ** 2 + uv * 0.99**2)
    y = [
        0.0,
        0.26469 * rv / 3.1,
        0.82925 * rv / 3.1,
        np.polyval([2.13572e-4, 1.00270, -0.422809], rv),
        np.polyval([-7.35778e-5, 1.00216, -5.13540e-2], rv),
        np.polyval([-3.32598e-5, 1.00184, 0.700127], rv),
        np.polyval([-4.45636e-5, 7.97809e-4, -5.46959e-3, 1.01707, 1.19456], rv),
        *(rv + c1 + c2 * x[-2:] + 3.23 * bump),
    ]
    return CubicSpline(x, y, bc_type="natural")(1000.0 / w)
