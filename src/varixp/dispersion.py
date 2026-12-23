"""Wavelength scale and basis functions of the DR4 mean instrument, taken from GaiaXPy."""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
from unittest.mock import patch

import gaiaxpy as gx
import numpy as np
import pandas as pd
from gaiaxpy.xp_epoch_spectra import evaluate_design

from .core import wavelength_basis

RELEASE = "dr4"


@contextmanager
def known_release():
    """Silence GaiaXPy's printed note about a missing ``solution_id``: the release is known."""
    with patch("gaiaxpy.core.release_resolution._warning", lambda message: None):
        yield


def to_wavelength(band: str, pwl) -> np.ndarray:
    """Pseudo-wavelength to nm. Values beyond the calibrated range are clipped to its ends."""
    lo, hi = sorted(gx.pwl_range(band, RELEASE))
    return np.asarray(gx.pwl_to_wl(band, np.clip(np.atleast_1d(pwl), lo, hi), RELEASE), float)


def to_pwl(band: str, wavelength) -> np.ndarray:
    """nm to pseudo-wavelength, clipped to the calibrated range."""
    lo, hi = sorted(to_wavelength(band, gx.pwl_range(band, RELEASE)))
    x = np.clip(np.atleast_1d(np.asarray(wavelength, float)), lo, hi)
    return np.asarray(gx.wl_to_pwl(band, x, RELEASE), float)


def design_matrix(band: str, u) -> np.ndarray:
    """DR4 basis functions at pseudo-wavelengths ``u``: ``(n_u, 51)`` for BP, ``(n_u, 55)`` RP."""
    u = np.asarray(u, float)
    other = "rp" if band == "bp" else "bp"
    frame = pd.DataFrame(
        {
            "source_id": [0],
            "transit_id": [0],
            f"{band}_pwl_neighbour": [u],
            f"{other}_pwl_neighbour": [None],
        }
    )
    return np.asarray(evaluate_design(frame, disable_info=True)[f"{band}_design"].iloc[0])


@lru_cache(maxsize=2)
def _projector(band: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Wavelengths of a fine sampling, the basis functions there, and their pseudo-inverse."""
    u = np.arange(0, 60.01, 0.25)
    design = design_matrix(band, u)
    return to_wavelength(band, u), design, np.linalg.pinv(design, rcond=1e-6)


def times_smooth(band: str, coefficients: np.ndarray, k: int) -> np.ndarray:
    """Coefficients of a spectrum times each of ``k`` smooth functions: ``(n_c, k)``.

    The product is taken on the spectrum as recorded, already blurred by the optics.
    """
    wavelength, design, inverse = _projector(band)
    recorded = design @ coefficients
    return inverse @ (recorded[:, None] * wavelength_basis(wavelength, k))
