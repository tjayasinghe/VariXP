"""Downloaded tables kept on disk, with their provenance."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ATTRS_KEY = b"varixp.attrs"


def cache_dir() -> Path:
    """Folder for downloads: ``$VARIXP_CACHE`` if set, else ``~/.varixp/cache``. Safe to delete."""
    path = Path(os.environ.get("VARIXP_CACHE") or Path.home() / ".varixp" / "cache").expanduser()
    path.mkdir(parents=True, exist_ok=True)
    return path


def entry(*parts: str) -> Path:
    """Path of one cached file. Its folder is created, the file is not."""
    path = cache_dir().joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def replace(path: Path, write) -> None:
    """Call ``write(temporary_path)``, then move the result into place in one step."""
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.part")
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    """Write a table and its ``attrs`` to Parquet."""
    columns = {name: _to_arrow(frame[name]) for name in frame.columns}
    table = pa.table(columns).replace_schema_metadata({ATTRS_KEY: json.dumps(frame.attrs).encode()})
    replace(path, lambda temporary: pq.write_table(table, temporary))


def read_frame(path: Path) -> pd.DataFrame:
    """Read a table written by :func:`write_frame`, with writable array cells."""
    table = pq.read_table(path)
    frame = table.to_pandas()
    for name in frame.columns:
        if pa.types.is_list(table.schema.field(name).type):
            frame[name] = pd.Series([np.array(cell) for cell in frame[name]], dtype=object)
    frame.attrs = json.loads(table.schema.metadata[ATTRS_KEY])
    return frame


def _to_arrow(column: pd.Series) -> pa.Array:
    if len(column) and isinstance(column.iloc[0], np.ndarray):
        return pa.array(list(column), type=pa.list_(pa.from_numpy_dtype(column.iloc[0].dtype)))
    return pa.array(column)
