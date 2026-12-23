"""Find, fetch and identify the DR4 epoch calibration file.

The file is 2 GB, is published by ESA and is needed to turn raw transits into predictions.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from functools import lru_cache
from pathlib import Path

import gaiaxpy as gx
import requests

FILE_NAME = "xp_epoch_calibration_dr4.h5"
URL = "https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/gaia-dr4-gaiaxpy.zip"
ENVIRONMENT = "VARIXP_CALIBRATION"
HOME = Path.home() / ".varixp"


def _config() -> dict:
    path = HOME / "config.json"
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}


def _remember(key: str, value) -> None:
    HOME.mkdir(parents=True, exist_ok=True)
    text = json.dumps({**_config(), key: value}, indent=2)
    temporary = HOME / f"config.{os.getpid()}.tmp"
    temporary.write_text(text, "utf-8")
    temporary.replace(HOME / "config.json")


def find_calibration(path: str | Path | None = None) -> Path:
    """Location of the calibration file.

    Looks at ``path``, then the environment variable ``VARIXP_CALIBRATION``, then the location given
    to :func:`set_calibration`, then ``~/.varixp``. A location that was given explicitly but does
    not exist is an error, never skipped.
    """
    named = ((path, "path"), (os.environ.get(ENVIRONMENT), ENVIRONMENT))
    for value, origin in (*named, (_config().get("calibration"), "set_calibration")):
        if value:
            if not Path(value).is_file():
                raise FileNotFoundError(f"No calibration file at {value} (from {origin}).")
            return Path(value)
    default = HOME / FILE_NAME
    if default.is_file():
        return default
    raise FileNotFoundError(
        "The Gaia DR4 epoch calibration file was not found. If you have it, call "
        f"varixp.calibration.set_calibration(path) once. If not, download_calibration() fetches "
        f"it (1.88 GB) into {HOME}."
    )


def set_calibration(path: str | Path) -> Path:
    """Remember where the calibration file is, for this and later sessions."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No calibration file at {path}.")
    _remember("calibration", str(path))
    return path


def download_calibration(url: str = URL) -> Path:
    """Download the official file (1.88 GB) into ``~/.varixp``. Never called automatically."""
    HOME.mkdir(parents=True, exist_ok=True)
    archive, partial = HOME / "gaiaxpy.zip.part", HOME / f"{FILE_NAME}.part"
    try:
        with requests.get(url, stream=True, timeout=60) as reply:
            reply.raise_for_status()
            with archive.open("wb") as out:
                for block in reply.iter_content(1 << 20):
                    out.write(block)
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if Path(n).name == FILE_NAME]
            if not names:
                raise ValueError(f"{url} does not contain {FILE_NAME}.")
            with z.open(names[0]) as source, partial.open("wb") as out:
                shutil.copyfileobj(source, out, 1 << 20)
        return partial.replace(HOME / FILE_NAME)
    finally:
        archive.unlink(missing_ok=True)
        partial.unlink(missing_ok=True)


@lru_cache(maxsize=4)
def _open(path: str, size: int, modified: int):
    return gx.load_calibration_libraries(path)


def load_calibration(calibration: dict | str | Path | None = None) -> dict:
    """Open calibration libraries. Accepts a path, libraries already open, or None to search."""
    if isinstance(calibration, dict):
        return calibration
    path = find_calibration(calibration).resolve()
    stat = path.stat()
    return _open(str(path), stat.st_size, stat.st_mtime_ns)


def provenance(path: str | Path | None = None) -> dict:
    """Name, size and SHA-256 of the calibration file, to record with every result.

    The checksum takes a few seconds the first time and is remembered until the file changes.
    """
    path = find_calibration(path).resolve()
    stat = path.stat()
    known = _config().get("checksums", {})
    entry = known.get(str(path), {})
    if (entry.get("size"), entry.get("modified")) != (stat.st_size, stat.st_mtime_ns):
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        entry = {"size": stat.st_size, "modified": stat.st_mtime_ns, "sha256": digest}
        _remember("checksums", {**known, str(path): entry})
    return {"name": path.name, "size": stat.st_size, "sha256": entry["sha256"]}
