"""Find, download and read Gaia DR4 epoch spectra.

Every route returns the same table: one row per transit, ``DATAMODEL_GAIA`` column names,
sorted by ``transit_id``. See :mod:`varixp.io.schema` for the exact types.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import archive, bulk
from .archive import (
    fetch_esa_parameters,
    fetch_infrared,
    fetch_neighbours,
    fetch_photometry,
    fetch_source,
    fetch_variability,
)
from .cache import cache_dir
from .local import read_epochs
from .names import resolve
from .schema import ArchiveError, source_number

__all__ = [
    "ArchiveError",
    "cache_dir",
    "fetch_esa_parameters",
    "fetch_infrared",
    "fetch_mean_spectrum",
    "fetch_neighbours",
    "fetch_photometry",
    "fetch_source",
    "fetch_variability",
    "load_epochs",
    "read_epochs",
    "resolve",
    "source_number",
]


def load_epochs(source_id: int, source: str | Path = "auto", refresh: bool = False) -> pd.DataFrame:
    """Epoch BP/RP spectra of one source, one row per transit.

    ``source`` says where to look:

    * ``"auto"`` uses a copy you already have, then the Archive, then the bulk files if the
      Archive does not answer within 45 s.
    * ``"archive"`` downloads this source from the Gaia Archive (about 0.1 MB, any magnitude).
      The Archive can be slow or refuse requests when busy, so this retries for a few minutes.
    * ``"bulk"`` reads ESA's bulk files. They only hold sources brighter than G = 16, and the
      smallest readable block is about 130 MB, so expect 10 to 30 s for the first load.
    * anything else is the path of a file you already have.

    Downloads are kept in :func:`cache_dir` as one small Parquet file per source.
    ``refresh=True`` downloads again.
    """
    source_id = source_number(source_id)
    if source not in ("auto", "archive", "bulk"):
        return read_epochs(source, source_ids=[source_id])
    routes = {
        "archive": lambda patience: archive.fetch_epochs(source_id, patience),
        "bulk": lambda patience: bulk.fetch_epochs(source_id, patience),
    }
    return archive.by_route(f"{source_id}_xp.parquet", routes, source, refresh)


def fetch_mean_spectrum(source_id: int, refresh: bool = False) -> pd.DataFrame:
    """ESA's own DR4 mean spectrum of one source: one row of coefficients, errors, correlations.

    It comes from the Archive (about 20 kB), or from the bulk files if the Archive does not answer
    within 45 s, which transfers up to about 130 MB. It is kept in :func:`cache_dir`.
    """
    source_id = source_number(source_id)
    routes = {
        "archive": lambda patience: archive.fetch_mean_spectrum(source_id, patience),
        "bulk": lambda patience: bulk.fetch_mean_spectrum(source_id, patience),
    }
    return archive.by_route(f"{source_id}_xp_mean.parquet", routes, "auto", refresh)
