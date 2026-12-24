"""Find, download and read Gaia DR4 epoch spectra.

Every route returns the same table: one row per transit, ``DATAMODEL_GAIA`` column names,
sorted by ``transit_id``. See :mod:`varixp.io.schema` for the exact types.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd

from . import archive, bulk, cache
from .archive import (
    ArchiveError,
    fetch_esa_parameters,
    fetch_infrared,
    fetch_photometry,
    fetch_source,
    fetch_variability,
)
from .cache import cache_dir
from .local import read_epochs

__all__ = [
    "ArchiveError",
    "cache_dir",
    "fetch_esa_parameters",
    "fetch_infrared",
    "fetch_mean_spectrum",
    "fetch_photometry",
    "fetch_source",
    "fetch_variability",
    "load_epochs",
    "read_epochs",
]

ROUTES = {"archive": archive.fetch_epochs, "bulk": bulk.fetch_epochs}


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
    source_id = int(source_id)
    if source == "auto":
        return _load_auto(source_id, refresh)
    if source not in ROUTES:
        return read_epochs(source, source_ids=[source_id])
    path = cache.entry(source, f"{source_id}_xp.parquet")
    if refresh or not path.exists():
        cache.write_frame(ROUTES[source](source_id), path)
    return cache.read_frame(path)


def fetch_mean_spectrum(source_id: int, refresh: bool = False) -> pd.DataFrame:
    """ESA's own DR4 mean spectrum of one source: one row of coefficients, errors, correlations.

    It comes from the Archive (about 20 kB), or from the bulk files if the Archive does not answer
    within 45 s, which transfers up to about 130 MB. It is kept in :func:`cache_dir`.
    """
    source_id = int(source_id)
    paths = {route: cache.entry(route, f"{source_id}_xp_mean.parquet") for route in ROUTES}
    have = [path for path in paths.values() if path.exists()]
    if have and not refresh:
        return cache.read_frame(have[0])
    try:
        frame = archive.fetch_mean_spectrum(source_id, archive.SHORT_PATIENCE)
        route = "archive"
    except ArchiveError as error:
        warnings.warn(f"{error} Reading ESA's bulk files instead.", stacklevel=2)
        frame, route = bulk.fetch_mean_spectrum(source_id), "bulk"
    cache.write_frame(frame, paths[route])
    return cache.read_frame(paths[route])


def _load_auto(source_id: int, refresh: bool) -> pd.DataFrame:
    paths = {route: cache.entry(route, f"{source_id}_xp.parquet") for route in ROUTES}
    if not refresh:
        for path in paths.values():
            if path.exists():
                return cache.read_frame(path)
    try:
        frame, route = archive.fetch_epochs(source_id, archive.SHORT_PATIENCE), "archive"
    except ArchiveError as error:
        warnings.warn(f"{error} Reading ESA's bulk files instead.", stacklevel=3)
        try:
            frame, route = bulk.fetch_epochs(source_id), "bulk"
        except KeyError as missing:
            raise ArchiveError(f"{error} {missing.args[0]}") from missing
    cache.write_frame(frame, paths[route])
    return cache.read_frame(paths[route])
