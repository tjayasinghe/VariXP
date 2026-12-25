"""Reduce every transit to a few small matrices, once, so that refitting is cheap.

A transit with samples ``y`` is described by ``y = G a``, where column ``m`` of ``G`` is the
steady spectrum times smooth wavelength function ``m``, seen through the instrument. The ratio
model says ``a = s (g + r^T H(t))``: ``s`` is the brightness scale and ``g`` the vector that gives
a ratio of one. Everything later needs only ``G^T W G``, ``G^T W y`` and ``y^T W y``.

The weights ``W`` come from a free smooth fit to each transit. They never look at time, so
shuffling times later cannot change them. They are scaled so that a typical transit has a misfit
of one per sample, because quoted errors can be several times too small for bright stars.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import pairwise

import gaiaxpy as gx
import numpy as np
from gaiaxpy.core.config import load_xpsampling_from_file

from ..core import BANDS, WAVELENGTH_RANGE, BandSpectrum, SteadySpectrum, wavelength_basis
from ..dispersion import times_smooth

MIN_GOOD_SAMPLES = 30
HUBER = 3.0
SPIKE = 10.0  # samples this many sigma from a smooth spectrum are ignored
MAX_SPIKES = 0.2  # a transit with a larger fraction of them is unusable
WEIGHT_TERMS = 8  # wavelength terms of the free fit that sets sample weights
MISFIT_FACTOR = 5.0  # a transit this many times worse than the median is unusable


@dataclass(eq=False)
class Reduced:
    """All transits seen by both photometers. ``P``, ``b`` and ``g_band`` are keyed by the
    number of wavelength terms, or by ``"own"`` for functions given by the caller."""

    transit_id: np.ndarray  # (n,)
    time: np.ndarray  # (n,)
    strip: np.ndarray  # (n, 2) field of view and CCD row
    n_samples: np.ndarray  # (n,)
    misfit: np.ndarray  # (n,) robust misfit per sample of the free smooth fit
    yy: np.ndarray  # (n,)
    P: dict[int, np.ndarray]  # (n, K, K)
    b: dict[int, np.ndarray]  # (n, K)
    g_band: dict[int, np.ndarray]  # (K,), G-band average of each wavelength function
    dropped: dict[int, tuple[float, str]]  # transit_id -> (time, reason)

    def subset(self, keep: np.ndarray) -> Reduced:
        return Reduced(
            self.transit_id[keep],
            self.time[keep],
            self.strip[keep],
            self.n_samples[keep],
            self.misfit[keep],
            self.yy[keep],
            {k: v[keep] for k, v in self.P.items()},
            {k: v[keep] for k, v in self.b.items()},
            self.g_band,
            self.dropped,
        )

    def tinted(self, line, change: np.ndarray) -> Reduced:
        """The same transits after a further change of colour.

        The spectrum of each transit becomes ``1 + change * line . wavelength_basis(nm, 2)`` times
        what it was. This is what the same change of the measured samples would give: their weights
        stay as they are, because the smooth fit that sets them follows any straight slope.
        """
        k = min(self.P)
        inverse = np.linalg.pinv(self.P[k], rcond=1e-10, hermitian=True)
        brightness = np.einsum("nkl,nl,k->n", inverse, self.b[k], self.g_band[k])
        nm = np.geomspace(*WAVELENGTH_RANGE, 50)
        target = wavelength_basis(nm, 2) @ np.asarray(line, float)
        yy, b = self.yy, {}
        for k, P in self.P.items():
            along = np.linalg.lstsq(wavelength_basis(nm, k), target, rcond=None)[0]
            added = np.outer(brightness * change, along)
            moved = np.einsum("nkl,nl->nk", P, added)
            yy = self.yy + np.sum(added * (2 * self.b[k] + moved), axis=1)
            b[k] = self.b[k] + moved
        return replace(self, yy=yy, b=b)


def unit_ratio(k: int) -> np.ndarray:
    """Coefficients ``g`` for which the wavelength basis sums to one."""
    return np.eye(k)[0] if k <= 3 else np.ones(k)


def _band_block(s: BandSpectrum, steady: SteadySpectrum, terms: list):
    """Unweighted design for every basis, data and inverse error."""
    h0 = s.basis @ steady.coefficients[s.band]
    basis = np.hstack([k(s) if callable(k) else wavelength_basis(s.u_wavelength, k) for k in terms])
    design = s.response @ (h0[:, None] * basis)
    model = s.response @ h0
    variance = s.error**2 + (steady.floor[s.band] * model) ** 2
    ok = s.good & np.isfinite(s.flux) & np.isfinite(variance) & (variance > 0)
    return design[ok], s.flux[ok], 1 / np.sqrt(variance[ok])


@lru_cache(maxsize=1)
def _g_integrals() -> dict[str, np.ndarray]:
    """Gaia G flux of every basis function, from GaiaXPy."""
    system = gx.PhotometricSystem.DR4_Gaia_Vega
    sampled = load_xpsampling_from_file(system.value.get_system_file())
    column = list(system.get_bands()).index("G")
    return {band: sampled[band][:, column] for band in BANDS}


def g_band_average(steady: SteadySpectrum, k: int) -> np.ndarray:
    """G flux of the steady spectrum times each smooth function, relative to its own G flux.

    BP and RP counts cannot stand in for G: RP detectors are more sensitive to red light than the
    G detectors. In a very red star that made every change of brightness 5% too large.
    """
    flux = 0.0
    for band, g in _g_integrals().items():
        c = times_smooth(band, steady.coefficients[band], k)
        to_official = steady.to_official.get(band)
        flux = flux + g @ (c if to_official is None else to_official @ c)
    return flux / (flux @ unit_ratio(k))


def _robust_weights(G: np.ndarray, y: np.ndarray, band: np.ndarray):
    """Weights of the samples of one transit, from a free smooth fit.

    Returns square-root weights, the misfit per sample before weighting, and after. Outliers count
    less, spikes count nothing, and a photometer whose misfit exceeds its quoted errors is weakened
    as a whole.
    """
    model = G @ unit_ratio(G.shape[1])
    typical = np.array([np.median(y[band == i] / model[band == i]) for i in (0, 1)])[band]
    z = np.abs(y - typical * model)
    for _ in range(6):
        spread = np.array([max(1.0, 1.48 * np.median(z[band == i])) for i in (0, 1)])[band]
        w = np.sqrt(1 / np.maximum(1, z / spread / HUBER)) / spread
        coefficients = np.linalg.lstsq(G * w[:, None], y * w, rcond=1e-8)[0]
        z = np.abs(y - G @ coefficients)
    w[z > SPIKE * spread] = 0
    kept = z[w > 0]
    raw = np.mean(np.where(kept < HUBER, kept**2, 2 * HUBER * kept - HUBER**2))
    return w, float(raw), float(np.sum((w * z) ** 2) / len(kept))


def reduce_transits(
    spectra: list[BandSpectrum], steady: SteadySpectrum, terms, own=None
) -> Reduced:
    """Reduce transits for every number of wavelength terms in ``terms``.

    ``own`` maps a transit to other functions of wavelength at its ``u``, ``(n_u, K)``. Their
    matrices are kept under the key ``"own"``.

    Transits are judged afresh here, not taken from ``steady.rejected``: a few spikes are removed
    from a transit that is otherwise good, which matters when it is one of few in an eclipse.
    """
    terms = sorted(set(terms))
    every = [*terms, *([own] if own else []), WEIGHT_TERMS]
    keys = [*terms, *(["own"] if own else [])]
    pairs: dict[int, dict[str, BandSpectrum]] = defaultdict(dict)
    for s in spectra:
        pairs[s.transit_id][s.band] = s
    rows, remaining, dropped = [], [], {}
    for tid, pair in sorted(pairs.items(), key=lambda kv: next(iter(kv[1].values())).time):
        time = next(iter(pair.values())).time
        if len(pair) < 2:
            dropped[tid] = (time, f"only {next(iter(pair)).upper()} was observed")
            continue
        if fault := pair["bp"].fault or pair["rp"].fault:
            dropped[tid] = (time, fault)
            continue
        blocks = [_band_block(pair[band], steady, every) for band in BANDS]
        few = [
            b.upper() for b, x in zip(BANDS, blocks, strict=True) if len(x[1]) < MIN_GOOD_SAMPLES
        ]
        if few:
            dropped[tid] = (time, f"fewer than {MIN_GOOD_SAMPLES} good samples in {few[0]}")
            continue
        sizes = [own(pair["bp"]).shape[1] if k is own else k for k in every]
        edges = np.cumsum([0, *sizes])
        inverse_error = np.concatenate([x[2] for x in blocks])
        G = np.concatenate([x[0] for x in blocks]) * inverse_error[:, None]
        y = np.concatenate([x[1] for x in blocks]) * inverse_error
        band = np.repeat([0, 1], [len(x[1]) for x in blocks])
        w, misfit, left = _robust_weights(G[:, edges[-2] :], y, band)
        spikes = np.mean(w == 0)
        if spikes > MAX_SPIKES:
            dropped[tid] = (
                time,
                f"{100 * spikes:.0f}% of its samples are far from any smooth spectrum",
            )
            continue
        G, y = G * w[:, None], y * w
        c = pair["bp"].config
        parts = [G[:, i:j] for i, j in pairwise(edges[:-1])]
        P = [part.T @ part for part in parts]
        b = [part.T @ y for part in parts]
        rows.append((tid, time, (c.fov, c.row), np.sum(w > 0), misfit, y @ y, P, b))
        remaining.append(left)
    if not rows:
        raise ValueError("no transit has usable samples in both BP and RP")
    tid, time, strip, n, misfit, yy, P, b = zip(*rows, strict=True)
    unit = np.median(remaining)
    reduced = Reduced(
        transit_id=np.array(tid, np.int64),
        time=np.array(time),
        strip=np.array(strip),
        n_samples=np.array(n, float),
        misfit=np.array(misfit),
        yy=np.array(yy) / unit,
        P={k: np.array([p[i] for p in P]) / unit for i, k in enumerate(keys)},
        b={k: np.array([v[i] for v in b]) / unit for i, k in enumerate(keys)},
        g_band={k: g_band_average(steady, k) for k in terms},
        dropped=dropped,
    )
    typical = np.median(reduced.misfit)
    bad = reduced.misfit > MISFIT_FACTOR * typical
    for i in np.flatnonzero(bad):
        times = f"misfit {reduced.misfit[i] / typical:.0f} times the typical value"
        reason = f"no smooth change of the steady spectrum fits its shape ({times})"
        dropped[int(reduced.transit_id[i])] = (float(reduced.time[i]), reason)
    return reduced.subset(~bad)
