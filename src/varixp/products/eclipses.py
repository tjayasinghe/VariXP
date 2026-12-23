"""Eclipse depth against wavelength."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np

from ..core import RatioFit, Spectrum
from .spectra import default_wavelength

_LEVEL = np.linspace(400.0, 950.0, 56)  # nm, where the minima of the model are looked for


def model_minima(fit: RatioFit, n: int = 2) -> list[float]:
    """Phases (or times) of the ``n`` deepest minima of the model, deepest first.

    Only minima fainter than the reference state count.
    """
    x = fit.timebasis.grid(401)
    periodic = fit.timebasis.periodic
    if periodic:
        x = x[:-1]
    level = fit.ratio(_LEVEL, fit.timebasis.time_of(x)).mean(axis=1)
    padded = np.pad(level, 1, mode="wrap" if periodic else "edge")
    lowest = (level <= padded[:-2]) & (level < padded[2:])
    lowest &= level < fit.reference_ratio(_LEVEL).mean()
    found = np.flatnonzero(lowest)
    return [float(x[i]) for i in found[np.argsort(level[found])][:n]]


def _centres(fit: RatioFit) -> list[tuple[str, float]]:
    basis = fit.timebasis
    if hasattr(basis, "secondary_phase"):
        named = [("Primary eclipse", getattr(basis, "primary_phase", 0.0))]
        if basis.secondary_phase is not None:
            named.append(("Secondary eclipse", basis.secondary_phase))
        return named
    minima = model_minima(fit)
    if basis.periodic:
        return [(f"Minimum at phase {round(x, 2) + 0.0:.2f}", x) for x in minima]
    return [(f"Minimum on {_date(x)}", x) for x in minima]


def _date(time: float) -> str:
    day = datetime(2010, 1, 1) + timedelta(days=float(time))  # times count from BJD 2455197.5
    return f"{day.day} {day:%b %Y}"


def depth_spectra(fit: RatioFit, centres=None) -> list[Spectrum]:
    """Fraction of light lost at each eclipse against wavelength, with 68% intervals.

    Depth is measured from the reference state of the time basis (outside eclipse). ``centres``
    are phases, or times if the fit is not periodic. By default they are the eclipses the time
    basis describes, otherwise the two deepest minima of the model.

    This is the light lost, not the spectrum of one star. A partial eclipse hides part of one star
    while the rest of it, and all of the other, still shine. Light from a third star makes
    eclipses shallower, by an amount that changes with wavelength.
    """
    if centres is None:
        named = _centres(fit)
    else:
        kind = "Phase" if fit.timebasis.periodic else "Day"
        named = [(f"{kind} {x:.2f}", float(x)) for x in np.atleast_1d(centres)]
    if not named:
        return []
    w = default_wavelength()
    times = fit.timebasis.time_of(np.array([x for _, x in named]))
    depth = 1 - fit.ratio(w, times) / fit.reference_ratio(w)
    draws = 1 - fit.ratio_draws(w, times) / fit.reference_ratio(w, draws=True)[:, None]
    low, high = np.percentile(draws, [16, 84], axis=0)
    return [
        Spectrum(w, depth[i], low[i], high[i], "fraction", label, x, fit.verdict.supported)
        for i, (label, x) in enumerate(named)
    ]
