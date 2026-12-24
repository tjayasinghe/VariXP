"""Extinction towards a star, from the 3D dust map of Wang et al. (2025, ApJS 280, 15).

The map gives the reddening E(B-V) along 3 million lines of sight over the whole sky, each as a
smooth layer of dust plus up to four clouds. It was made from the spectra of LAMOST and Gaia and
reaches 3 to 5 kpc near the Galactic plane and further elsewhere. The authors publish it under the
MIT licence at https://github.com/Grapeknight/dustmaps3d, and the formulas here are theirs.

The first lookup downloads the map.
"""

from __future__ import annotations

import gzip
import hashlib
import shutil
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy_healpix import HEALPix
from requests.exceptions import ChunkedEncodingError
from scipy.special import expit
from tqdm.auto import tqdm

from .. import calibration
from ..io import cache
from ..io.bulk import _http
from .dust import extinction_curve

# The first 29 bits of a Gaia source_id name a pixel of 0.9 arcmin on the sky, in equatorial order.
GAIA_PIXELS, GAIA_SHIFT = HEALPix(nside=4096, order="nested"), 2**35

NAME = "data_v3.fits.gz"
URL = f"https://github.com/Grapeknight/dustmaps3d/releases/download/v3/{NAME}"
SHA256 = "2baa6d2529b880c84800ef64718abbcc44bdbe4fd8a8261beeb2e9b129a14f01"
FILE_NAME = "dust_map_wang2025_v3.h5"
DISK = 1.8e9  # bytes needed while the map is unpacked
BLOCK = 1 << 20  # bytes
WORK = "dust_map_setup_"  # start of the name of the temporary folder
NOTICE = (
    "VariXP is setting up the 3D dust map of Wang et al. (2025). This happens once: 421 MB from "
    "GitHub, of which 0.2 GB stays in {}. To do without it, use `extinction=None` or "
    "`--no-dust-map`."
)
_problem: str | None = None  # why the map could not be set up, so that later stars do not wait
CLOUDS = range(1, 5)
COLUMNS = (
    "b_lim",  # degrees, latitude of the line of sight
    "bubble",  # kpc, where the dust begins
    "h",  # kpc, thickness of the smooth layer
    "diffuse_dust_rho",  # mag per kpc
    *(f"{name}_{k}" for name in ("Cum_EBV", "span", "distance") for k in CLOUDS),
    "sigma",  # mag, scatter of single stars around the map: all, then by distance in kpc
    "sigma_0_2",
    "sigma_1_4",
    "sigma_2_max",
    "max_distance",  # kpc, the farthest star used
)
WALL = 0.01  # kpc, thickness of the wall of the local bubble
N_DRAWS = 200
ZERO_ERROR = 0.01  # mag in E(B-V), offsets between the surveys behind the map
SCALE_ERROR = 0.06  # R_V differs by about 0.18 from one line of sight to another


@dataclass(frozen=True)
class MapExtinction:
    """Extinction A0 in magnitudes from the dust map.

    The error adds the scatter of single stars around the map, the error of the distance, 0.01 mag
    in E(B-V) and 6% for differences in the dust itself.
    """

    value: float
    error: float
    beyond: bool  # the star may lie behind the last star of the map, so dust may be missing

    def __iter__(self):
        return iter((self.value, self.error))

    def __str__(self) -> str:
        return f"{self.value:.3f} +- {self.error:.3f} mag"


class NoDustMap(OSError):
    """The dust map is not on this computer and could not be set up."""


def dust_map_path() -> Path:
    """Where VariXP keeps its copy of the dust map. The file may not exist yet."""
    return calibration.HOME / FILE_NAME


def download_dust_map(source: str | Path = URL) -> Path:
    """Fetch the dust map (421 MB, from the authors' GitHub page) and keep a compact copy.

    The first lookup does this by itself, so call it only to be ready before going offline, or
    with the path of ``data_v3.fits.gz`` as ``source`` if you have that file.
    """
    path = dust_map_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if (free := shutil.disk_usage(path.parent).free) < DISK:
        raise OSError(
            f"the dust map needs {DISK / 1e9:.1f} GB of free disk space for a minute, "
            f"and {path.parent} has {free / 1e9:.1f} GB"
        )
    with tempfile.TemporaryDirectory(prefix=WORK, dir=path.parent) as folder:
        packed, table = Path(folder) / NAME, Path(folder) / "map.fits"
        if str(source).startswith("http"):
            _fetch(str(source), packed)
        else:
            packed = Path(source)
        with packed.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != SHA256:
                raise ValueError(f"{source} is not the file VariXP was tested with ({NAME}, v3)")
        with gzip.open(packed) as file, table.open("wb") as out:
            shutil.copyfileobj(file, out, 1 << 22)
        write_map(lambda: _blocks(table), path)
    return path


def _fetch(url: str, path: Path) -> None:
    """Download with a progress bar. After a broken connection, go on from where it stopped."""
    bar = tqdm(desc="Dust map", unit="B", unit_scale=True, mininterval=1)
    with path.open("wb") as file, bar:
        while True:
            start = file.tell()
            try:
                headers = {"Range": f"bytes={start}-"} if start else {}
                with _http().get(url, headers=headers, stream=True, timeout=(15, 60)) as reply:
                    reply.raise_for_status()
                    if start and reply.status_code != 206:
                        raise OSError(f"{url} cannot continue a broken download")
                    bar.total = start + int(reply.headers.get("Content-Length", 0)) or None
                    for block in reply.iter_content(BLOCK):
                        file.write(block)
                        bar.update(len(block))
                return
            except (requests.ConnectionError, requests.Timeout, ChunkedEncodingError):
                if file.tell() == start:
                    raise


def _blocks(table: Path) -> Iterator[np.ndarray]:
    """The rows of the authors' table, a million at a time, to need little memory."""
    with fits.open(table) as hdus:
        names, start = hdus[1].columns.names, hdus[1].fileinfo()["datLoc"]
        size = hdus[1].header["NAXIS2"] * len(names)  # every column holds one 4-byte number
    order = [names.index(name) for name in COLUMNS]
    with table.open("rb") as file:
        file.seek(start)
        while size:
            block = np.fromfile(file, ">f4", min(size, len(names) << 20))
            size -= len(block)
            yield block.reshape(-1, len(names))[:, order].astype("<f4")


def write_map(blocks: Callable[[], Iterable[np.ndarray]], path: Path) -> None:
    """Save the map, storing equal rows once: it merges pixels, so three in four are copies.

    ``blocks()`` gives the rows of :data:`COLUMNS`, one per sky pixel in ring order.
    """
    key = np.concatenate([_fingerprint(block) for block in blocks()])
    _, first, sightline = np.unique(key, return_index=True, return_inverse=True)
    rows, start = np.empty((len(first), len(COLUMNS)), "<f4"), 0
    for block in blocks():
        here = sightline[start : start + len(block)]
        new = first[here] == np.arange(start, start + len(block))
        rows[here[new]] = block[new]
        if not np.array_equal(rows[here], block):
            raise ValueError("two different lines of sight were taken for one")
        start += len(block)

    def write(temporary: Path) -> None:
        packing = {"chunks": True, "shuffle": True, "compression": "gzip", "compression_opts": 1}
        with h5py.File(temporary, "w") as file:
            file.create_dataset("sightline", data=sightline.astype(np.int32), **packing)
            file.create_dataset("rows", data=rows, **packing)
            file.attrs["source"], file.attrs["sha256"] = URL, SHA256

    cache.replace(path, write)


def _fingerprint(rows: np.ndarray) -> np.ndarray:
    odd = np.random.default_rng(1).integers(1, 2**63, rows.shape[1], dtype=np.uint64) | 1
    key = np.zeros(len(rows), np.uint64)
    for bits, factor in zip(rows.view(np.uint32).T, odd, strict=True):
        key += bits * factor
        key ^= key >> np.uint64(29)
    return key


def _ready_map() -> Path:
    """The map, set up first if this computer has no copy. After a failure, no second attempt."""
    global _problem
    path = dust_map_path()
    if path.is_file():
        return path
    if _problem:
        raise NoDustMap(_problem)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _one_at_a_time(path.with_suffix(".lock")):
            if not path.is_file():  # another process may have made it in the meantime
                for left_over in path.parent.glob(f"{WORK}*"):  # its process was killed
                    shutil.rmtree(left_over, ignore_errors=True)
                print(NOTICE.format(path.parent), file=sys.stderr)
                download_dust_map()
    except (OSError, ValueError) as error:
        failed = isinstance(error, requests.RequestException)
        _problem = (
            f"The dust map could not be set up: {'the download failed' if failed else error}. "
            "`varixp dust-map --download` tries again."
        )
        raise NoDustMap(_problem) from error
    return path


@contextmanager
def _one_at_a_time(path: Path) -> Iterator[None]:
    """Make other processes wait. The system frees the lock if this process dies."""
    with path.open("ab") as file:
        if sys.platform == "win32":
            import msvcrt

            while True:
                try:
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except PermissionError:  # another process has it
                    time.sleep(0.5)
        else:
            import fcntl

            with suppress(OSError):  # some network drives have no locks
                fcntl.flock(file, fcntl.LOCK_EX)
        yield


def _sightlines(ra, dec) -> dict[str, np.ndarray]:
    """The map's description of each line of sight, one value per position."""
    place = SkyCoord(np.atleast_1d(ra) * u.deg, np.atleast_1d(dec) * u.deg).galactic
    with h5py.File(_ready_map()) as file:
        pixels = HEALPix(nside=round(np.sqrt(len(file["sightline"]) / 12)), order="ring")
        pixel, back = np.unique(pixels.lonlat_to_healpix(place.l, place.b), return_inverse=True)
        row, again = np.unique(file["sightline"][pixel], return_inverse=True)
        values = file["rows"][row][again][back]
    return dict(zip(COLUMNS, values.T.astype(float), strict=True))


def position(source_id: int) -> tuple[float, float]:
    """Right ascension and declination in degrees that a Gaia source_id holds, to about 1 arcmin."""
    lon, lat = GAIA_PIXELS.healpix_to_lonlat(int(source_id) // GAIA_SHIFT)
    return float(lon.deg), float(lat.deg)


def reddening(ra, dec, distance) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """E(B-V) from the map, the scatter of single stars around it, and the map's reach in kpc.

    ``ra`` and ``dec`` are in degrees and ``distance`` in kpc.
    """
    s, x = _sightlines(ra, dec), np.atleast_1d(np.asarray(distance, float))
    return _along(s, x), _scatter(s, x), s["max_distance"]


def _along(s: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """E(B-V) at distance ``x``: the bubble's wall, the smooth layer and the clouds."""
    bubble = s["bubble"]
    length = s["h"] / np.sin(np.radians(np.abs(s["b_lim"])))
    total = length * s["diffuse_dust_rho"]
    smooth = total * (np.exp(-bubble / length) - np.exp(-np.maximum(x, bubble) / length))
    wall = 2 * total * -np.expm1(-bubble / length) * expit(5 * (x - bubble) / WALL)
    out = smooth + wall
    for k in CLOUDS:
        span = s[f"span_{k}"]
        middle = s[f"distance_{k}"] + 2 * span + bubble
        start = expit(-5 * middle / span)
        out = out + s[f"Cum_EBV_{k}"] * (expit(5 * (x - middle) / span) - start) / (1 - start)
    return np.maximum(out, 0)


def _scatter(s: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    near = np.minimum(s["sigma"], s["sigma_0_2"])
    middle, far = s["sigma_1_4"], s["sigma_2_max"]
    choices = [near, np.minimum(near, middle), np.minimum(middle, far)]
    return np.select([x < 1, x < 2, x < 4], choices, far)


def a0_per_reddening(rv: float = 3.1) -> float:
    """A0 for E(B-V) = 1 mag. The map's E(B-V) is the reddening between 440 and 550 nm."""
    blue, visual = extinction_curve([440.0, 550.0], rv)
    return float(1 / (blue - visual))


def map_extinction(
    ra: float, dec: float, parallax: tuple[float, float], rv: float = 3.1
) -> MapExtinction:
    """A0 at a star's position and distance. ``parallax`` is ``(value, error)`` in mas."""
    rng = np.random.default_rng(0)
    draws = parallax[0] + parallax[1] * np.r_[0, rng.standard_normal(N_DRAWS)]
    distance = 1 / np.maximum(draws, 0.1 * parallax[0])
    s = {name: np.repeat(v, len(distance)) for name, v in _sightlines(ra, dec).items()}
    value = _along(s, distance)
    parts = value[1:].std(), _scatter(s, distance)[0], ZERO_ERROR, SCALE_ERROR * value[0]
    error = np.linalg.norm(parts)
    scale = a0_per_reddening(rv)
    return MapExtinction(
        float(scale * value[0]), float(scale * error), bool(distance[0] > s["max_distance"][0])
    )
