"""Find, fetch and identify the DR4 epoch calibration file.

The file is 2 GB, is published by ESA and is needed to turn raw transits into predictions.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from contextlib import suppress
from functools import lru_cache
from pathlib import Path

import gaiaxpy as gx

from .io import cache
from .io.transfer import download, one_at_a_time

FILE_NAME = "xp_epoch_calibration_dr4.h5"
URL = "https://anonftp.cosmos.esa.int/pub/GAIA_PUBLIC_DATA/Gaia_DR4/gaia-dr4-gaiaxpy.zip"
ENVIRONMENT = "VARIXP_CALIBRATION"
DISK = 4.1e9  # bytes needed while the file is unpacked
HDF5 = b"\x89HDF\r\n\x1a\n"  # how every HDF5 file begins


def _config() -> dict:
    path = cache.home() / "config.json"
    if not path.is_file():
        return {}
    try:
        return dict(json.loads(path.read_text("utf-8-sig")))
    except (ValueError, TypeError):
        raise ValueError(
            f"The settings file {path} is damaged. Delete it, then run "
            "`varixp calibration --set PATH` again."
        ) from None


def _remember(key: str, value) -> None:
    text = json.dumps({**_config(), key: value}, indent=2)
    path = cache.folder(cache.home()) / "config.json"
    try:
        cache.replace(path, lambda temporary: temporary.write_text(text, "utf-8"))
    except PermissionError as error:
        raise cache.not_writable(path.parent, error) from error


def find_calibration(path: str | Path | None = None) -> Path:
    """Location of the calibration file.

    Looks at ``path``, then the environment variable ``VARIXP_CALIBRATION``, then the location given
    to :func:`set_calibration`, then ``~/.varixp`` (or ``$VARIXP_HOME``). A location that was given
    explicitly but does not exist is an error, never skipped.
    """
    named = ((path, "path"), (os.environ.get(ENVIRONMENT), ENVIRONMENT))
    for value, origin in (*named, (_config().get("calibration"), "set_calibration")):
        if value:
            found = Path(value).expanduser()
            if not found.is_file():
                raise FileNotFoundError(f"No calibration file at {value} (from {origin}). {REMEDY}")
            return found
    default = cache.home() / FILE_NAME
    if default.is_file():
        return default
    raise FileNotFoundError(
        f"VariXP needs ESA's epoch calibration file for this and has not found it. {REMEDY}"
    )


REMEDY = (
    "Run `varixp calibration --download` once to fetch it (1.88 GB), or tell VariXP where your "
    f"copy of {FILE_NAME} is with `varixp calibration --set PATH`. In Python: "
    "vx.download_calibration() or vx.set_calibration(path)."
)


def set_calibration(path: str | Path) -> Path:
    """Remember where the calibration file is, for this and later sessions."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"No calibration file at {path}.")
    with path.open("rb") as file:
        start = file.read(len(HDF5))
    if start.startswith(b"PK"):
        raise ValueError(f"{path} is a zip file. Unzip it and give the path of {FILE_NAME}.")
    if start != HDF5:
        raise ValueError(f"{path} is not ESA's calibration file ({FILE_NAME}).")
    _remember("calibration", str(path))
    return path


def download_calibration(url: str = URL) -> Path:
    """Download the official file (1.88 GB) into ``~/.varixp`` and use it from now on.

    A download that broke off goes on from where it stopped. It is never started automatically.
    """
    home = cache.folder(cache.home())
    path, archive = home / FILE_NAME, home / "calibration.zip.part"
    with one_at_a_time(home / "calibration.lock"):
        have = archive.stat().st_size if archive.exists() else 0
        if (free := shutil.disk_usage(home).free + have) < DISK:
            raise OSError(
                f"The calibration file needs {DISK / 1e9:.1f} GB of free disk space while it is "
                f"unpacked, and {home} has {free / 1e9:.1f} GB. Set {cache.HOME} to another folder."
            )
        download(url, archive, "Calibration file")
        try:
            with zipfile.ZipFile(archive) as z:  # unpacking also checks every byte
                names = [n for n in z.namelist() if Path(n).name == FILE_NAME]
                if not names:
                    raise ValueError(f"{url} does not contain {FILE_NAME}.")

                def write(temporary: Path) -> None:
                    with z.open(names[0]) as source, temporary.open("wb") as out:
                        shutil.copyfileobj(source, out, 1 << 22)

                cache.replace(path, write)
        except zipfile.BadZipFile as error:
            raise ValueError(f"The download from {url} is damaged. Try again.") from error
        finally:
            archive.unlink(missing_ok=True)
    _remember("calibration", str(path.resolve()))
    return path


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
        with suppress(OSError):  # without it, the next session only takes a little longer
            _remember("checksums", {**known, str(path): entry})
    return {"name": path.name, "size": stat.st_size, "sha256": entry["sha256"]}
