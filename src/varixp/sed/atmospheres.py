"""Model stellar atmospheres: Castelli & Kurucz (2004), as distributed by STScI."""

from __future__ import annotations

import hashlib
import re
import tarfile
import tempfile
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
from astropy.io import fits

from ..io import cache
from ..io.transfer import download, one_at_a_time

NAME = "hlsp_reference-atlases_hst_multi_castelli-kurucz-2004-atlas_multi_v2_synphot3.tar"
URL = f"https://archive.stsci.edu/hlsps/reference-atlases/{NAME}"
SHA256 = "8f7a220bc9480900c372015847057b06a2c218ae8b2dbf8020e6a1dd2990b42c"
FLAM = 1e-2  # erg s-1 cm-2 A-1 in W m-2 nm-1
OPTICAL = np.arange(310.0, 1201.0)  # nm, the range that Gaia's photometers can see
INFRARED_END = 5500.0  # nm, how far models must reach for 2MASS and WISE
INFRARED_LIMIT = 6000.0  # nm


@dataclass(frozen=True, eq=False)
class AtmosphereGrid:
    """Surface flux of model stars, interpolated in temperature, gravity and metallicity.

    To use other models, build one with :meth:`from_models`. ``wavelength`` must start with
    :data:`OPTICAL` (310 to 1200 nm in steps of 1 nm) and, for infrared data, reach 5500 nm.
    """

    wavelength: np.ndarray  # nm
    teff: np.ndarray  # K
    logg: np.ndarray  # log10 of cm s-2
    metallicity: np.ndarray  # [M/H]
    log_flux: np.ndarray  # (teff, logg, metallicity, wavelength)
    lowest_logg: np.ndarray  # (teff, metallicity). Below it, models repeat the lowest gravity
    name: str = "Castelli & Kurucz 2004"

    def limits(self) -> np.ndarray:
        """Lowest and highest temperature, gravity and metallicity: ``(3, 2)``."""
        return np.array([(a[0], a[-1]) for a in (self.teff, self.logg, self.metallicity)])

    @classmethod
    def from_models(cls, wavelength, teff, logg, metallicity, log_flux, **options):
        """A grid whose missing models are NaN. They must be missing from low gravity upwards."""
        wavelength, teff, logg, metallicity = (
            np.asarray(a, float) for a in (wavelength, teff, logg, metallicity)
        )
        log_flux = np.array(log_flux, np.float32)
        if not np.array_equal(wavelength[: len(OPTICAL)], OPTICAL):
            raise ValueError("wavelength must start with varixp.sed.atmospheres.OPTICAL, in nm")
        shape = (len(teff), len(logg), len(metallicity), len(wavelength))
        if log_flux.shape != shape:
            raise ValueError(f"log_flux must have the shape {shape}, not {log_flux.shape}")
        if len(teff) < 4 or len(logg) < 2 or len(metallicity) < 2:
            raise ValueError("models need at least 4 temperatures, 2 gravities, 2 metallicities")
        missing = np.isnan(log_flux).any(axis=-1)
        for k in range(len(logg) - 2, -1, -1):
            log_flux[:, k][missing[:, k]] = log_flux[:, k + 1][missing[:, k]]
        if np.isnan(log_flux).any():
            raise ValueError("the grid has no model at the highest gravity of some temperature")
        first = np.argmin(missing, axis=1)
        return cls(wavelength, teff, logg, metallicity, log_flux, logg[first], **options)

    def flux(self, teff, logg, metallicity, extend: bool = False) -> np.ndarray:
        """Surface flux in W m-2 nm-1, ``(n_star, n_wavelength)``. NaN outside the grid.

        ``extend`` allows gravities below the lowest model, whose spectrum is then used. The
        interpolation is cubic in log temperature and linear in the other two, all in log flux.
        """
        teff, logg, z = np.broadcast_arrays(*map(np.atleast_1d, (teff, logg, metallicity)))
        (it, wt), (ig, wg), (iz, wz) = (
            _cubic(np.log(self.teff), np.log(teff)),
            _linear(self.logg, logg),
            _linear(self.metallicity, z),
        )
        weight = np.einsum("ni,nj,nk->nijk", wt, wg, wz).reshape(len(teff), -1)
        corners = (it[:, :, None, None], ig[:, None, :, None], iz[:, None, None, :])
        part = self.log_flux[corners].reshape(*weight.shape, -1)
        log_flux = np.einsum("nc,ncw->nw", weight.astype(np.float32), part, dtype=np.float64)
        inside = np.ones(len(teff), bool)
        for value, (low, high) in zip((teff, logg, z), self.limits(), strict=True):
            inside &= (value >= low) & (value <= high)
        if not extend:
            near = self.lowest_logg[it[:, 1:3, None], iz[:, None, :]].reshape(len(teff), -1)
            inside &= logg >= near.max(axis=1)
        return np.where(inside[:, None], np.exp(log_flux), np.nan)

    def averaged(self, matrix: np.ndarray) -> AtmosphereGrid:
        """The same models averaged over wavelength. Each row of ``matrix`` must sum to one."""
        blocks = [np.log(np.exp(t.astype(float)) @ matrix.T) for t in self.log_flux]
        return replace(
            self,
            wavelength=matrix @ self.wavelength,
            log_flux=np.stack(blocks).astype(np.float32),
        )


def _linear(nodes: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices and weights of the two nodes around each ``x``: ``(n, 2)`` each."""
    k = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    t = (x - nodes[k]) / (nodes[k + 1] - nodes[k])
    return np.stack([k, k + 1], axis=1), np.stack([1 - t, t], axis=1)


def _cubic(nodes: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Four-point Lagrange indices and weights, shifted inwards at the ends of the grid."""
    k = np.clip(np.searchsorted(nodes, x, side="right") - 2, 0, len(nodes) - 4)
    k = k[:, None] + np.arange(4)
    at, weights = nodes[k], []
    for j in range(4):
        others = [m for m in range(4) if m != j]
        weights.append(np.prod([(x - at[:, m]) / (at[:, j] - at[:, m]) for m in others], axis=0))
    return k, np.stack(weights, axis=1)


def fetch_grid(refresh: bool = False) -> Path:
    """Download the grid once (43 MB, from STScI) and keep a compact copy in the cache."""
    path = cache.entry("models", "ck04.npz")
    if refresh or not path.exists():
        with one_at_a_time(path.with_suffix(".lock")):
            if refresh or not path.exists():  # another process may have made it in the meantime
                with tempfile.TemporaryDirectory(dir=path.parent) as folder:
                    archive = Path(folder) / NAME
                    download(URL, archive, "Model atmospheres")
                    build_grid(archive, path)
    return path


def build_grid(archive: str | Path, path: Path) -> None:
    """Turn STScI's tar file into one compact file, after checking that it is the right one."""
    with open(archive, "rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
            raise ValueError(f"{archive} is not the file VariXP was tested with ({NAME})")
    tables, wave = {}, None
    with tarfile.open(archive) as tar:
        for member in tar:
            found = re.search(r"ck([mp])(\d\d)_(\d+)\.fits$", member.name)
            if not found:
                continue
            sign, z, teff = found.groups()
            with fits.open(tar.extractfile(member)) as hdus:
                table = hdus[1].data
                wave = np.asarray(table["WAVELENGTH"], float) / 10
                flux = np.stack([np.asarray(table[f"g{g:02d}"], float) for g in range(0, 51, 5)])
            tables[int(teff), (-1 if sign == "m" else 1) * int(z) / 10] = flux * FLAM
    teff, z = (np.array(sorted({key[k] for key in tables}), float) for k in (0, 1))
    red = wave[(wave > OPTICAL[-1]) & (wave < INFRARED_LIMIT)]
    w = np.r_[OPTICAL, red]
    log_flux = np.full((len(teff), 11, len(z), len(w)), np.nan, np.float32)
    for (t, m), flux in tables.items():
        for g, f in enumerate(flux):
            if f.any():
                log_flux[np.searchsorted(teff, t), g, np.searchsorted(z, m)] = np.log(
                    np.maximum(np.interp(w, wave, f), 1e-30)
                )
    arrays = {"wavelength": w, "teff": teff, "logg": np.arange(0, 5.01, 0.5), "metallicity": z}

    def write(temporary: Path) -> None:
        with temporary.open("wb") as file:
            np.savez_compressed(file, log_flux=log_flux, **arrays)

    cache.replace(path, write)


@lru_cache(maxsize=2)
def load_grid(path: str | Path | None = None) -> AtmosphereGrid:
    """The model grid. The first call downloads 43 MB from STScI."""

    def read(file: Path) -> AtmosphereGrid:
        return AtmosphereGrid.from_models(**cache.read_arrays(file))

    if path is not None:
        return read(Path(path))
    return cache.keep(fetch_grid(), lambda: fetch_grid(refresh=True), read)
