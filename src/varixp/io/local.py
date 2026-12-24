"""Read epoch-spectrum files, in every format the Gaia Archive and ESA's bulk server deliver."""

from __future__ import annotations

import gzip
import io
import warnings
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import schema
from .schema import source_number


def read_epochs(path: str | Path, source_ids: Iterable[int] | int | None = None) -> pd.DataFrame:
    """Read epoch BP/RP spectra from a file you already have.

    Accepts Parquet, CSV, ECSV, FITS and VOTable, also gzipped or inside a zip, exactly as the
    Gaia Archive delivers them. The table must follow ``DATAMODEL_GAIA``.

    ``source_ids`` keeps only these sources and raises ``KeyError`` if any is absent. Use it for
    ESA bulk files, which hold thousands of sources each.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"No file at {path}. Give the path of an epoch-spectrum file, "
            'or use "archive" or "bulk" to download one.'
        )
    if source_ids is not None:
        source_ids = [source_number(s) for s in np.atleast_1d(np.asarray(source_ids, object))]
    try:
        raw = read_table(path, source_ids)
        frame = schema.normalise(raw, schema.provenance("local", str(path.resolve())))
    except (zipfile.BadZipFile, EOFError) as error:
        raise ValueError(f"{path} is damaged or incomplete. Download it again.") from error
    except (ValueError, OSError) as error:
        raise ValueError(f"Could not read {path}. {error}") from error
    absent = sorted(set(source_ids or []) - set(frame["source_id"]))
    if absent:
        raise KeyError(f"{path} has no epoch spectra for source {absent[0]}.")
    return frame


def read_table(
    data: Path | bytes, source_ids: list[int] | None = None, required: str = "bp_pseudo_wavelength"
) -> pd.DataFrame:
    """Raw table from a file or its contents. The format is recognised from the first bytes.

    Zip archives can hold several products: members with no ``required`` column are skipped.
    """
    with io.BytesIO(data) if isinstance(data, bytes) else data.open("rb") as stream:
        head = stream.read(4096)
        stream.seek(0)
        if head.startswith(b"PK"):
            return _read_zip(stream, source_ids, required)
        if head.startswith(b"\x1f\x8b"):
            return read_table(gzip.decompress(stream.read()), source_ids, required)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*did not parse as.*unit")
            frame = _reader(head)(stream, source_ids)
    if source_ids is not None and "source_id" in frame:
        frame = frame[schema.identifiers(frame["source_id"]).isin(source_ids)]
    return frame


def _read_zip(stream, source_ids, required) -> pd.DataFrame:
    frames, problems = [], {}
    with zipfile.ZipFile(stream) as archive:
        names = [n for n in archive.namelist() if not _is_clutter(n)]
        for name in names:
            try:
                frame = read_table(archive.read(name), source_ids, required)
            except (ValueError, OSError, EOFError) as error:  # a picture or an empty product
                problems[name] = str(error)
            else:
                frames += [frame] if required in frame else []
    if not frames:
        raise ValueError(
            f"No table in the zip has a {required} column. "
            f"It contains: {', '.join(names[:5]) or 'nothing'}."
            + "".join(f" {name} is not readable: {why}" for name, why in [*problems.items()][:2])
        )
    broken = [n for n in problems if n.lower().endswith(TABLES)]
    if broken:
        raise ValueError(f"{broken[0]} in the zip is not readable: {problems[broken[0]]}")
    return pd.concat(frames, ignore_index=True)


TABLES = (".csv", ".parquet", ".fits", ".ecsv", ".vot", ".xml", ".gz")


def _is_clutter(name: str) -> bool:
    """Folders, and the hidden files that a Mac adds."""
    return name.endswith("/") or name.startswith("__MACOSX/") or Path(name).name.startswith(".")


def _reader(head: bytes):
    start = head.lstrip()
    if start.startswith(b"PAR1"):
        return _read_parquet
    if start.startswith(b"SIMPLE"):
        return _read_fits
    if start.startswith(b"# %ECSV"):
        return _read_ecsv
    if b"<VOTABLE" in head:
        return _read_votable
    if start.startswith(b"<"):
        raise ValueError("It is a web page or an XML message, not a table. Download it again.")
    return _read_csv


def _read_parquet(stream, source_ids) -> pd.DataFrame:
    filters = None if source_ids is None else [("source_id", "in", source_ids)]
    return pq.read_table(stream, filters=filters).to_pandas()


def _read_csv(stream, source_ids) -> pd.DataFrame:
    frame = pd.read_csv(stream, low_memory=False)
    for name in frame.columns:
        # Released in single precision. Rounding makes text agree with the binary formats.
        if name.endswith(("_ac_window_centre", "_ac_ce", "_ac_rate")):
            frame[name] = pd.to_numeric(frame[name]).astype("float32")
    return frame


def _read_fits(stream, source_ids) -> pd.DataFrame:
    from astropy.table import Table

    return _from_astropy(Table.read(stream, format="fits"))


def _read_ecsv(stream, source_ids) -> pd.DataFrame:
    from astropy.table import Table

    return _from_astropy(Table.read(stream.read().decode("utf-8"), format="ascii.ecsv"))


def _read_votable(stream, source_ids) -> pd.DataFrame:
    from astropy.io import votable

    tables = [t.to_table(use_names_over_ids=True) for t in votable.parse(stream).iter_tables()]
    return pd.concat([_from_astropy(t) for t in tables], ignore_index=True)


def _from_astropy(table) -> pd.DataFrame:
    return pd.DataFrame({name: _astropy_column(table[name]) for name in table.colnames})


def _astropy_column(column) -> pd.Series:
    if column.ndim > 1 or column.dtype.kind == "O":
        return pd.Series(list(column), dtype=object)
    values = np.ma.asarray(column)
    if values.dtype.kind in "SU":
        filled = values.filled(b"" if values.dtype.kind == "S" else "")
        return pd.Series(filled.astype(str))
    if values.dtype.kind in "iuf" and np.ma.is_masked(values):
        return pd.Series(values.astype("float64").filled(np.nan))
    data = np.ma.getdata(values)
    return pd.Series(data.astype(data.dtype.newbyteorder("=")))
