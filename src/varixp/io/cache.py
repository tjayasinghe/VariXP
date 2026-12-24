"""Downloaded tables kept on disk, with their provenance."""

from __future__ import annotations

import io
import json
import os
import time
import tokenize
import uuid
import warnings
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ATTRS_KEY = b"varixp.attrs"
HOME, CACHE = "VARIXP_HOME", "VARIXP_CACHE"  # environment variables
BLOCKED = 5.0  # s, how long to wait for a file that another process has open


def home() -> Path:
    """Folder for settings and large files: ``$VARIXP_HOME`` if set, else ``~/.varixp``."""
    given = os.environ.get(HOME)
    if given:
        return Path(given).expanduser()
    try:
        return Path.home() / ".varixp"
    except RuntimeError:
        raise OSError(f"This user has no home folder. Set {HOME} to a folder to use.") from None


def cache_dir() -> Path:
    """Folder for downloads: ``$VARIXP_CACHE`` if set, else ``cache`` in :func:`home`.

    It is safe to delete.
    """
    given = os.environ.get(CACHE)
    return folder(Path(given).expanduser() if given else home() / "cache")


def folder(path: Path) -> Path:
    """Create a folder if needed, and say what to do if that is not allowed."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise not_writable(path, error) from error
    return path


def not_writable(path: Path, error: OSError) -> OSError:
    """The error to raise when VariXP may not write to a folder of its own."""
    return OSError(
        f"VariXP cannot write to {path} ({error.strerror}). Set the environment variable "
        f"{HOME} to a folder where it can."
    )


def entry(*parts: str) -> Path:
    """Path of one cached file. Its folder is created, the file is not."""
    path = cache_dir().joinpath(*parts)
    folder(path.parent)
    return path


def replace(path: Path, write) -> None:
    """Call ``write(temporary_path)``, then move the result into place in one step."""
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        write(temporary)
        _patiently(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)


def _patiently(action: Callable):
    """Try again for a while. Windows refuses to replace a file that another process reads."""
    deadline = time.monotonic() + BLOCKED
    while True:
        try:
            return action()
        except PermissionError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.05)


def keep(path: Path, make: Callable[[], None], read: Callable, refresh: bool = False):
    """``read(path)``, after ``make()`` has created the file if it is absent or damaged."""
    if refresh or not path.exists():
        make()
        return _patiently(lambda: read(path))
    try:
        return _patiently(lambda: read(path))
    except (ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as error:
        warnings.warn(
            f"{path} is damaged ({type(error).__name__}), so VariXP makes it again.", stacklevel=2
        )
        path.unlink(missing_ok=True)
        make()
        return read(path)


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    """Write a table and its ``attrs`` to Parquet."""
    columns = {name: _to_arrow(frame[name]) for name in frame.columns}
    table = pa.table(columns).replace_schema_metadata({ATTRS_KEY: json.dumps(frame.attrs).encode()})
    replace(path, lambda temporary: pq.write_table(table, temporary, write_page_checksum=True))


def read_frame(path: Path) -> pd.DataFrame:
    """Read a table written by :func:`write_frame`, with writable array cells.

    Damaged contents are a ValueError, unlike a file that cannot be opened.
    """
    data = pa.BufferReader(path.read_bytes())
    try:
        table = pq.read_table(data, page_checksum_verification=True)
    except OSError as error:
        raise ValueError(f"{path} is damaged ({error})") from error
    frame = table.to_pandas()
    for name in frame.columns:
        if pa.types.is_list(table.schema.field(name).type):
            frame[name] = pd.Series([np.array(cell) for cell in frame[name]], dtype=object)
    frame.attrs = json.loads(table.schema.metadata[ATTRS_KEY])
    return frame


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    """All arrays of an .npz file. It is not left open, so a damaged one can be replaced.

    Damaged contents are a ValueError, unlike a file that cannot be opened.
    """
    contents = io.BytesIO(path.read_bytes())
    try:
        with np.load(contents) as data:
            return {name: data[name] for name in data.files}
    except (zipfile.BadZipFile, zlib.error, tokenize.TokenError, SyntaxError) as error:
        raise ValueError(f"{path} is damaged ({error})") from error


def _to_arrow(column: pd.Series) -> pa.Array:
    if len(column) and isinstance(column.iloc[0], np.ndarray):
        return pa.array(list(column), type=pa.list_(pa.from_numpy_dtype(column.iloc[0].dtype)))
    return pa.array(column)
