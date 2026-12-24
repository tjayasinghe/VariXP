"""The epoch-spectrum table that every route returns.

One row per transit, sorted by ``source_id`` and ``transit_id``, ``DATAMODEL_GAIA`` names.

* ``source_id``, ``transit_id``: int64.
* ``*_pseudo_wavelength``, ``*_flux``, ``*_flux_error``: float64 arrays. All three are empty
  when that photometer has no spectrum for the transit. Missing samples are NaN.
* ``*_masked_samples``: int64 arrays, empty when nothing is masked.
* other columns: numbers. Missing values are NaN, which turns an integer column into float.
* ``frame.attrs["provenance"]``: route, url or path, retrieved (UTC), varixp_version.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime

import numpy as np
import pandas as pd

IDS = ("source_id", "transit_id")
_PER_BAND = (
    "obs_time",
    "pseudo_wavelength",
    "flux",
    "flux_error",
    "gate",
    "ac_window_centre",
    "ac_ce",
    "ac_rate",
    "masked_samples",
)
_FLAGS = ("ccd_info_flags", "ccd_proc_flags")
BANDS = ("bp", "rp")
COLUMNS = (
    *IDS,
    *(f"{band}_{name}" for band in BANDS for name in _PER_BAND),
    "window_class",
    *(f"{band}_{name}" for band in BANDS for name in _FLAGS),
)
SAMPLES = tuple(f"{b}_{n}" for b in BANDS for n in ("pseudo_wavelength", "flux", "flux_error"))
MEAN_COLUMNS = ("coefficients", "coefficient_errors", "coefficient_correlations")
MASKS = tuple(f"{b}_masked_samples" for b in BANDS)

_MISSING = {"", "null", "none", "nan", "--"}
_NUMBER = re.compile(r"\s*(?:gaia\s*dr4\s*)?(\d{1,20})\s*", re.IGNORECASE)


class ArchiveError(OSError):
    """ESA's servers could not answer. The message says what to try next."""


class NoConnection(ArchiveError):
    """This computer has no internet connection, so no other server will answer either."""


def source_number(value) -> int:
    """A DR4 ``source_id`` as an integer, from a number or from text such as "Gaia DR4 123456".

    Floating-point numbers are refused. They cannot hold all 19 digits, and the wrong last digits
    often name another real star.
    """
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    if isinstance(value, (float, np.floating)):
        raise ValueError(
            f"{value!r} is a floating-point number, which cannot hold all digits of a Gaia number. "
            "Read the column as 64-bit integers or as text. In a loop over a pandas table, use "
            "itertuples(), because iterrows() turns integers into floats."
        )
    if isinstance(value, str) and (match := _NUMBER.fullmatch(value)):
        value = int(match.group(1))
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{value!r} is not a star. Pass its Gaia DR4 source_id.")
    if not 0 < int(value) < 2**63:
        raise ValueError(f"{value} is not a Gaia DR4 source_id: those have up to 19 digits.")
    return int(value)


def provenance(route: str, where: str) -> dict:
    """Record of where a table came from. ``where`` is a URL or a path."""
    from .. import __version__

    return {
        "route": route,
        "path" if route == "local" else "url": where,
        "retrieved": datetime.now(UTC).isoformat(timespec="seconds"),
        "varixp_version": __version__,
    }


def normalise(raw: pd.DataFrame, origin: dict) -> pd.DataFrame:
    """Turn a raw ``DATAMODEL_GAIA`` table into the form described in this module."""
    missing = [name for name in COLUMNS if name not in raw.columns]
    if missing:
        raise ValueError(
            f"This is not a DATAMODEL_GAIA epoch-spectrum table. Missing: {', '.join(missing[:5])}"
            f"{', ...' if len(missing) > 5 else ''}. Download it again from the Gaia Archive "
            "with retrieval type EPOCH_SPECTRUM_XP and data structure DATAMODEL_GAIA."
        )
    frame = pd.DataFrame(index=range(len(raw)))
    for name in (*(["solution_id"] if "solution_id" in raw.columns else []), *COLUMNS):
        frame[name] = _column(name, raw[name].reset_index(drop=True))
    _check_bands(frame)
    frame = frame.sort_values(list(IDS), kind="stable", ignore_index=True)
    repeated = frame.duplicated(list(IDS))
    if repeated.any():
        raise ValueError(
            f"{repeated.sum()} transits appear more than once, first "
            f"{frame.transit_id[repeated].iloc[0]}. Remove the repeated rows or files and retry."
        )
    frame.attrs["provenance"] = origin
    return frame


def identifiers(column: pd.Series) -> pd.Series:
    """A column of 64-bit identifiers as int64, refusing values that went through a float."""
    if pd.api.types.is_float_dtype(column) or column.isna().any():
        raise ValueError(
            f"Column {column.name} holds missing or floating-point values, so its last digits "
            "cannot be trusted. Read or save it as a 64-bit integer."
        )
    return column.astype("int64")


def number_array(cell, dtype=np.float64) -> np.ndarray:
    """One array cell from any file format. A missing cell becomes an empty array.

    Text such as ``"(1.0, null)"`` is read at the single precision of the released data, so it
    matches the binary formats exactly.
    """
    if isinstance(cell, str):
        cell = parse_text(cell).astype(np.float32)
    elif cell is None or cell is pd.NA or (np.ndim(cell) == 0 and pd.isna(cell)):
        cell = []
    if isinstance(cell, np.ma.MaskedArray):
        integer = np.issubdtype(dtype, np.integer)
        cell = cell.compressed() if integer else cell.astype(float).filled(np.nan)
    values = np.array(cell, dtype=np.float64).ravel()
    if not np.issubdtype(dtype, np.integer):
        return values
    if not np.array_equal(values, np.trunc(values)):
        raise ValueError(f"Expected whole sample numbers, found {values}.")
    return values.astype(dtype)


def parse_text(text: str) -> np.ndarray:
    """Numbers from text such as ``"(1.0, null)"`` or ``"[1 2]"``, with gaps as NaN."""
    body = text.strip().strip("()[]{}")
    if body.strip().lower() in _MISSING:
        return np.empty(0)
    parts = body.split(",") if "," in body else body.split()
    if not parts[-1].strip():  # "(59,)"
        parts.pop()
    try:
        numbers = [np.nan if p.strip().lower() in _MISSING else float(p) for p in parts]
    except ValueError as error:
        raise ValueError(f"Cannot read this array: {text[:60]!r}. ({error})") from None
    return np.array(numbers, dtype=np.float64)


def _column(name: str, column: pd.Series) -> pd.Series:
    if name in IDS:
        return identifiers(column)
    if name in SAMPLES:
        return pd.Series([number_array(c) for c in column], dtype=object)
    if name in MASKS:
        return pd.Series([number_array(c, np.int64) for c in column], dtype=object)
    numbers = pd.to_numeric(column)
    return numbers.astype("int64" if pd.api.types.is_integer_dtype(numbers) else "float64")


def _check_bands(frame: pd.DataFrame) -> None:
    """Give each spectrum three arrays of one length, or three empty ones if it is absent."""
    for band in BANDS:
        names = [f"{band}_{n}" for n in ("pseudo_wavelength", "flux", "flux_error")]
        for i, cells in enumerate(zip(*(frame[n] for n in names), strict=True)):
            if all(np.isnan(c).all() for c in cells):
                filled = [np.empty(0)] * 3
            else:
                filled = [c if len(c) else np.full(len(cells[0]), np.nan) for c in cells]
            if len({len(c) for c in filled}) > 1:
                raise ValueError(
                    f"Transit {frame.transit_id[i]}: {', '.join(names)} have different lengths "
                    f"({', '.join(str(len(c)) for c in cells)}). The file may be truncated."
                )
            for name, cell in zip(names, filled, strict=True):
                frame.at[i, name] = cell
