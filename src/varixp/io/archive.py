"""Single-source downloads from the Gaia Archive: DataLink products and catalogue tables."""

from __future__ import annotations

import io
import json
import re
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from html import unescape

import numpy as np
import pandas as pd
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy_healpix import HEALPix

from . import bulk, cache, local, schema
from .schema import ArchiveError, NoConnection, source_number
from .transfer import BROKEN

DATALINK_URL = "https://gea.esac.esa.int/data-server/data"
TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
BUSY = {429, 502, 503, 504}
OFFLINE = re.compile("NameResolution|Failed to resolve|getaddrinfo|ProxyError|unreachable")
OFFLINE_TIME = 60.0  # s, how long to believe that this computer has no connection
PATIENCE = 300.0  # s, how long to keep asking a busy server
SHORT_PATIENCE = 45.0  # s, the same where another route exists or the answer is optional

SOURCE_COLUMNS = (
    "source_id",
    "ra",
    "dec",
    "phot_g_mean_mag",
    "phot_bp_mean_mag",
    "phot_rp_mean_mag",
    "bp_rp",
    "parallax",
    "parallax_error",
    "tentative_parallax_bias",  # to subtract, see Source.parallax
    "ruwe",
)


_offline_until = 0.0  # so that one analysis does not find out about it six times


# ------------------------------------------------------------------------------- requests


def _ask(url: str, form: dict, patience: float | None = None) -> bytes:
    """POST until the Archive answers. A busy Archive drops connections, so keep trying."""
    global _offline_until
    started = time.monotonic()
    deadline = started + (PATIENCE if patience is None else patience)
    if started < _offline_until:
        raise NoConnection(NO_CONNECTION)
    failed = 0
    while True:
        left = max(deadline - time.monotonic(), 1.0)
        try:
            reply = requests.post(url, data=form, timeout=(min(15, left), min(90, left)))
        except BROKEN as error:
            failed += bool(OFFLINE.search(f"{error!r}"))
            if failed > 1:
                _offline_until = time.monotonic() + OFFLINE_TIME
                raise NoConnection(NO_CONNECTION) from error
            late = isinstance(error, requests.Timeout)
            problem = "it did not answer" if late else "it closed the connection"
        else:
            if reply.ok:
                return reply.content
            problem = _error_text(reply)
            if reply.status_code not in BUSY:
                raise ArchiveError(f"The Gaia Archive refused the request: {problem}")
        if time.monotonic() > deadline - 2:
            raise ArchiveError(
                f"The Gaia Archive is too busy: {problem}. VariXP kept trying for "
                f"{time.monotonic() - started:.0f} s. Try again later. For spectra or photometry, "
                'source="bulk" avoids the Archive.'
            )
        time.sleep(2)


NOT_DATA = "The Gaia Archive sent something that is not data, perhaps a notice. Try again later."
NO_CONNECTION = (
    "This computer cannot reach the Gaia Archive. Check the internet connection. Stars that were "
    "downloaded before, and files of your own, work without one."
)


def _error_text(reply: requests.Response) -> str:
    text = unescape(re.sub(r"<style.*?</style>|<[^>]*>", " ", reply.text, flags=re.S))
    found = re.search(r"Message:(.+?)(?:\n\s*\n|$)", text, flags=re.S)
    message = " ".join((found.group(1) if found else text).split())
    return f"{message[:300]} (HTTP {reply.status_code})"


def datalink(
    source_id: int, retrieval_type: str, required: str, patience: float | None = None
) -> pd.DataFrame | None:
    """Raw table of one DataLink product for one source, or ``None`` if the source has none."""
    form = {
        "ID": str(source_id),
        "RETRIEVAL_TYPE": retrieval_type,
        "DATA_STRUCTURE": "DATAMODEL_GAIA",
        "RELEASE": "Gaia DR4",
        "FORMAT": "csv",
        "VALID_DATA": "false",  # do not let the server leave out rejected measurements
        "USE_ZIP_ALWAYS": "true",
    }
    content = _ask(DATALINK_URL, form, patience)
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            if not archive.namelist():
                return None
    except zipfile.BadZipFile as error:
        raise ArchiveError(NOT_DATA) from error
    return local.read_table(content, [source_id], required)


def tap(query: str) -> pd.DataFrame:
    """Result of one ADQL query."""
    form = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    content = _ask(TAP_URL, form, SHORT_PATIENCE)
    if content.lstrip().startswith(b"<"):  # a web page, not a table without rows
        raise ArchiveError(NOT_DATA)
    return pd.read_csv(io.BytesIO(content))


def _origin(source_id: int, retrieval_type: str) -> dict:
    query = f"ID={source_id}&RETRIEVAL_TYPE={retrieval_type}&DATA_STRUCTURE=DATAMODEL_GAIA"
    return schema.provenance("archive", f"{DATALINK_URL}?{query}&RELEASE=Gaia+DR4")


# -------------------------------------------------------------------------------- spectra


def fetch_epochs(source_id: int, patience: float | None = None) -> pd.DataFrame:
    """Epoch spectra of one source from the Archive's DataLink service."""
    raw = datalink(source_id, "EPOCH_SPECTRUM_XP", "bp_pseudo_wavelength", patience)
    if raw is None:
        raise KeyError(
            f"The Gaia Archive has no epoch BP/RP spectra for source {source_id}. Check that this "
            "is a DR4 source_id (they can differ from DR3) and that has_epoch_xp is true in "
            "gaiadr4.all_source_flags."
        )
    return schema.normalise(raw, _origin(source_id, "EPOCH_SPECTRUM_XP"))


def fetch_mean_spectrum(source_id: int, patience: float | None = None) -> pd.DataFrame:
    """ESA's mean spectrum of one source, as one row of coefficients, errors and correlations."""
    raw = datalink(source_id, "MEAN_SPECTRUM_XP", "bp_coefficients", patience)
    if raw is None or raw.empty:
        raise KeyError(f"Gaia DR4 has no mean BP/RP spectrum of source {source_id}.")
    names = [f"{b}_{x}" for b in ("bp", "rp") for x in schema.MEAN_COLUMNS]
    # The coefficients have double precision, unlike most arrays that ESA releases.
    cells = {name: [schema.parse_text(raw[name].iloc[0])] for name in names}
    return pd.DataFrame({"source_id": [int(source_id)]} | cells)


# ----------------------------------------------------------------------------- photometry


def fetch_photometry(source_id: int, source: str = "auto", refresh: bool = False) -> pd.DataFrame:
    """G, BP and RP brightness of one source at each transit, three rows per transit.

    Columns: ``source_id``, ``transit_id`` (matches the spectra), ``band`` ("g", "bp", "rp"),
    ``time`` (days, as in the spectra), ``flux`` and ``flux_error`` (e-/s), ``mag`` (Vega) and
    ``rejected``. Missing measurements stay in the table as NaN with ``rejected`` True.

    ``rejected`` is True where Gaia released no flux. From the Archive it is also True where
    Gaia's variability analysis left the measurement out. ``attrs["rejected_by"]`` says which
    tests were applied. ESA lists a known issue with the released flux errors in DR4.

    ``source="bulk"`` avoids the Archive, covers all magnitudes and transfers up to 120 MB.
    ``"auto"`` uses a copy you already have, then the Archive, then the bulk files.
    """
    routes = {
        route: lambda patience, route=route: _download_photometry(source_id, route, patience)
        for route in ("archive", "bulk")
    }
    source_id = source_number(source_id)
    frame = by_route(f"{source_id}_photometry.parquet", routes, source, refresh)
    if FLAGS_FAILED in frame.attrs["rejected_by"]:
        path = cache.entry("archive", f"{source_id}_photometry.parquet")
        try:
            flags = _rejection_flags(source_id, SHORT_PATIENCE)
        except ArchiveError as error:
            warnings.warn(f"The photometry has no rejection flags. {error}", stacklevel=2)
        else:
            cache.write_frame(_with_flags(frame, flags), path)
            frame = cache.read_frame(path)
    return frame


def by_route(name: str, routes: dict, source: str, refresh: bool = False) -> pd.DataFrame:
    """One table from the Archive or the bulk files, whichever ``source`` asks for.

    ``routes`` holds a function for each, which takes a patience in seconds. "auto" uses the copy
    downloaded last, then the Archive, then the bulk files.
    """
    if source not in ("auto", *routes):
        raise ValueError(f'source must be "auto", "archive" or "bulk", not {source!r}.')
    paths = {route: cache.entry(route, name) for route in routes}

    def get(route: str, patience: float | None = None, again: bool = refresh) -> pd.DataFrame:
        def make() -> None:
            cache.write_frame(routes[route](patience), paths[route])

        return cache.keep(paths[route], make, cache.read_frame, again)

    if source != "auto":
        return get(source)
    have = sorted((p.stat().st_mtime, route) for route, p in paths.items() if p.exists())
    if have and not refresh:
        return get(have[-1][1])
    try:
        return get("archive", SHORT_PATIENCE, True)
    except NoConnection:
        raise
    except ArchiveError as error:
        try:
            frame = get("bulk", None, True)
        except (KeyError, ArchiveError) as also:
            raise ArchiveError(f"{error} {also.args[0]}") from also
        warnings.warn(f"{error} VariXP read ESA's bulk files instead.", stacklevel=3)
        return frame


FLAGS_FAILED = "photometry only, flags failed"


def _download_photometry(source_id: int, source: str, patience: float | None) -> pd.DataFrame:
    if source == "bulk":
        names = [f"{b}_{n}" for b in ("g", "bp", "rp") for n in _PHOTOMETRY]
        table, url = bulk.fetch_rows(
            bulk.PHOTOMETRY, source_id, ["source_id", "transit_id", *names]
        )
        raw = table.to_pandas() if table.num_rows else None
        origin = schema.provenance("bulk", url)
    else:
        raw = datalink(source_id, "EPOCH_PHOTOMETRY", "g_obs_time", patience)
        origin = _origin(source_id, "EPOCH_PHOTOMETRY")
    if raw is None:
        raise KeyError(f"Gaia DR4 has no epoch photometry for source {source_id}.")
    frame = tidy_photometry(raw)
    waiting = [FLAGS_FAILED] if source == "archive" else []
    frame.attrs = {"provenance": origin, "rejected_by": ["photometry", *waiting]}
    return frame


def _rejection_flags(source_id: int, patience: float | None) -> pd.DataFrame | None:
    return datalink(source_id, "EPOCH_FLAGS_VARI", "g_rfov_ccd_used", patience)


def _with_flags(frame: pd.DataFrame, flags: pd.DataFrame | None) -> pd.DataFrame:
    """The photometry, also rejecting what the variability analysis left out."""
    frame = frame.copy()
    frame.attrs["rejected_by"] = ["photometry"]
    if flags is not None:
        frame.attrs["rejected_by"].append("variability")
        for band in ("g", "bp", "rp"):
            unused = flags["transit_id"][~_used(flags, band)]
            frame.loc[(frame["band"] == band) & frame["transit_id"].isin(unused), "rejected"] = True
    return frame


_PHOTOMETRY = {"obs_time": "time", "flux": "flux", "flux_error": "flux_error", "mag": "mag"}


def tidy_photometry(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per transit and band from the wide ``EPOCH_PHOTOMETRY`` table."""
    parts = []
    for band in ("g", "bp", "rp"):
        part = pd.DataFrame({n: schema.identifiers(raw[n]) for n in schema.IDS})
        part["band"] = band
        for name, short in _PHOTOMETRY.items():
            values = pd.to_numeric(raw[f"{band}_{name}"])
            single = values if short == "time" else values.astype("float32")
            part[short] = single.astype("float64")
        part["rejected"] = part["flux"].isna()
        parts.append(part)
    return pd.concat(parts).sort_values(["transit_id"], kind="stable", ignore_index=True)


def _used(flags: pd.DataFrame, band: str) -> pd.Series:
    """Did the variability analysis use this band? G counts if any of its CCDs was used."""
    name = "g_rfov_ccd_used" if band == "g" else f"{band}_used"
    return flags[name].astype(str).str.lower().str.contains("true")


# ------------------------------------------------------------------------------ catalogue


def fetch_source(source_id: int, refresh: bool = False) -> dict:
    """Position, magnitudes, parallax and ``ruwe`` from ``gaiadr4.gaia_source``.

    Keys are the catalogue's column names. Missing values are NaN.
    """
    source_id = source_number(source_id)

    def download() -> dict:
        columns = ", ".join(SOURCE_COLUMNS)
        found = tap(f"SELECT {columns} FROM gaiadr4.gaia_source WHERE source_id = {source_id}")
        if found.empty:
            raise KeyError(
                f"Source {source_id} is not in gaiadr4.gaia_source. DR3 identifiers can change "
                "in DR4: look yours up in gaiadr4.dr3_neighbourhood."
            )
        return {name: found[name].iloc[0].item() for name in SOURCE_COLUMNS}

    name = f"{source_id}_source.json"
    found = _cached_json(name, download, refresh)
    if set(SOURCE_COLUMNS) - set(found):  # saved by an older version
        found = _cached_json(name, download, True)
    return found


NEARBY = 5.0  # arcsec
_NEARBY = """SELECT source_id, phot_g_mean_mag,
DISTANCE(POINT({ra!r}, {dec!r}), POINT(ra, dec)) * 3600 AS separation FROM gaiadr4.gaia_source
WHERE DISTANCE(POINT({ra!r}, {dec!r}), POINT(ra, dec)) < {radius} / 3600.0"""


def fetch_neighbours(source_id: int, refresh: bool = False) -> list[dict]:
    """Other stars of ``gaiadr4.gaia_source`` within 5 arcsec, the nearest first.

    Each has a ``source_id``, a ``separation`` in arcsec and a ``flux_ratio``: its G flux divided
    by that of the star itself. Stars without a G magnitude are left out.
    """
    source_id = source_number(source_id)

    def download() -> list[dict]:
        star = fetch_source(source_id)
        found = tap(_NEARBY.format(ra=star["ra"], dec=star["dec"], radius=NEARBY))
        found = found.dropna(subset="phot_g_mean_mag").sort_values("separation")
        itself = found["source_id"] == source_id
        if not itself.any():
            return []
        own, near = float(found["phot_g_mean_mag"][itself].iloc[0]), found[~itself]
        rows = zip(near["source_id"], near["separation"], near["phot_g_mean_mag"], strict=True)
        return [
            {"source_id": int(i), "separation": float(s), "flux_ratio": 10 ** (0.4 * (own - g))}
            for i, s, g in rows
        ]

    # Not "_neighbours.json", which lacks close stars that have a magnitude but no flux.
    return _cached_json(f"{source_id}_close_stars.json", download, refresh)


CLOSE = 3.0  # arcsec, the reach of the search around many stars
STARS_PER_QUERY, CELLS_PER_QUERY = 500, 130
_CELLS = HEALPix(nside=4096, order="nested")  # the first bits of a source_id
_FACTS = "SELECT source_id, ra, dec, phot_g_mean_mag FROM gaiadr4.gaia_source WHERE "
_CLASSES = """SELECT source_id, classifier_best_class_name, classifier_best_class_prob
FROM gaiadr4.vari_classifier_result WHERE source_id IN ({})"""


def look_up(source_ids) -> pd.DataFrame:
    """What the catalogue says about many stars, with a few questions in all.

    The table has the index ``source_id`` and the columns ``ra`` and ``dec`` (deg), ``g_mag``,
    ``class`` (the most probable in ``vari_classifier_result``, or an empty text) and
    ``neighbours``, a list of the stars within 3 arcsec as :func:`fetch_neighbours` gives it. Stars
    that are not in the catalogue are left out. Nothing is cached.
    """
    ids = [source_number(s) for s in source_ids]
    if not ids:
        return pd.DataFrame(columns=["ra", "dec", "g_mag", "class", "neighbours"])

    def ask(query: str, values: list, n: int, between: str = ",") -> pd.DataFrame:
        parts = [values[k : k + n] for k in range(0, len(values), n)]
        return pd.concat(
            [tap(query.format(between.join(map(str, part)))) for part in parts], ignore_index=True
        )

    stars = ask(_FACTS + "source_id IN ({})", ids, STARS_PER_QUERY)
    classes = ask(_CLASSES, ids, STARS_PER_QUERY).dropna(subset="classifier_best_class_name")
    classes = classes.sort_values("classifier_best_class_prob", na_position="first")
    best = classes.groupby("source_id")["classifier_best_class_name"].last()

    # A search around every position takes the Archive minutes. Ranges of source_id are quick.
    turn, reach = np.arange(0, 2 * np.pi, np.pi / 6), np.radians(CLOSE / 3600)
    ra, dec = (np.radians(stars[name].to_numpy(float))[:, None] for name in ("ra", "dec"))
    ring = ra + reach * np.cos(turn) / np.cos(dec), dec + reach * np.sin(turn)
    cells = sorted(set(_CELLS.lonlat_to_healpix(*(x * u.rad for x in ring)).ravel().tolist()))
    ranges = [f"source_id BETWEEN {c << 35} AND {(c + 1 << 35) - 1}" for c in cells]
    others = ask(_FACTS + "{}", ranges, CELLS_PER_QUERY, " OR ")
    others = others.dropna(subset="phot_g_mean_mag").reset_index(drop=True)

    near: dict[int, list[dict]] = {star: [] for star in stars["source_id"].tolist()}
    here, there = (
        SkyCoord(d["ra"].to_numpy(float), d["dec"].to_numpy(float), unit="deg")
        for d in (stars, others)
    )
    i, j, separation, _ = there.search_around_sky(here, CLOSE * u.arcsec)
    g, g_other = (d["phot_g_mean_mag"].to_numpy(float) for d in (stars, others))
    ratio = 10 ** (0.4 * (g[i] - g_other[j]))
    for k in np.argsort(separation):
        star, other = int(stars["source_id"][i[k]]), int(others["source_id"][j[k]])
        if star != other and np.isfinite(ratio[k]):
            near[star].append(
                {
                    "source_id": other,
                    "separation": float(separation[k].arcsec),
                    "flux_ratio": float(ratio[k]),
                }
            )
    stars["class"] = stars["source_id"].map(best).fillna("")
    stars["neighbours"] = [near[star] for star in stars["source_id"].tolist()]
    stars["g_mag"] = g
    return stars.set_index("source_id")[["ra", "dec", "g_mag", "class", "neighbours"]]


# In steps, because the Archive gives up on one query that joins all of it.
_IN_DR3 = """SELECT dr3_source_id, angular_distance FROM gaiadr4.dr3_neighbourhood
WHERE source_id = {source_id} ORDER BY angular_distance"""
_INFRARED = """SELECT {columns} FROM gaiadr3.{match} AS x
JOIN gaiadr1.{table} AS t ON t.designation = x.original_ext_source_id WHERE x.source_id = {dr3}"""
SAME_STAR = 300.0  # mas, between the positions of one star in DR3 and DR4
_SURVEYS = (  # crossmatch, table, acceptable quality flags, {filter: (magnitude, error)}
    (
        "tmass_psc_xsc_best_neighbour",
        "tmass_original_valid",
        "ABCD",
        {"J": ("j_m", "j_msigcom"), "H": ("h_m", "h_msigcom"), "Ks": ("ks_m", "ks_msigcom")},
    ),
    (
        "allwise_best_neighbour",
        "allwise_original_valid",
        "ABC",
        {"W1": ("w1mpro", "w1mpro_error"), "W2": ("w2mpro", "w2mpro_error")},
    ),
)


def fetch_infrared(source_id: int, refresh: bool = False) -> dict[str, list[float]]:
    """2MASS and WISE photometry: ``{"J": [magnitude, error], ...}``, only good measurements.

    Uses ESA's crossmatches for the same star in DR3, because DR4 has none. Empty if there is no
    match.
    """
    source_id = source_number(source_id)

    def survey(
        dr3: int, match: str, table: str, good: str, filters: dict
    ) -> dict[str, list[float]]:
        columns = [f"t.{name}" for pair in filters.values() for name in pair]
        wise = "t.cc_flags" if match.startswith("allwise") else "'0000' AS cc_flags"
        query = _INFRARED.format(
            columns=", ".join([*columns, "t.ph_qual", wise]),
            match=match,
            table=table,
            dr3=dr3,
        )
        found, out = tap(query), {}
        if found.empty or pd.isna(found["ph_qual"].iloc[0]):
            return out
        row = found.iloc[0]
        flags = str(row["cc_flags"]).zfill(4)  # a CSV reader may turn "0000" into 0
        for k, (name, (mag, error)) in enumerate(filters.items()):
            ok = str(row["ph_qual"])[k] in good and flags[k] == "0"
            if ok and np.isfinite(row[mag]) and np.isfinite(row[error]):
                out[name] = [float(row[mag]), float(row[error])]
        return out

    def download() -> dict[str, list[float]]:
        near = tap(_IN_DR3.format(source_id=source_id))  # other stars too, so distance matters
        if near.empty or not near["angular_distance"].iloc[0] < SAME_STAR:
            return {}
        dr3 = int(near["dr3_source_id"].iloc[0])
        with ThreadPoolExecutor(len(_SURVEYS)) as pool:
            parts = list(pool.map(lambda survey_: survey(dr3, *survey_), _SURVEYS))
        return {name: value for part in parts for name, value in part.items()}

    return _cached_json(f"{source_id}_2mass_wise.json", download, refresh)


ESA_PARAMETERS = {
    "teff": "teff_gspphot",
    "logg": "logg_gspphot",
    "metallicity": "mh_gspphot",
    "a0": "azero_gspphot",
    "radius": "radius_gspphot",
    "distance": "distance_gspphot",
    "luminosity": "lum_flame",
}


def fetch_esa_parameters(source_id: int, refresh: bool = False) -> dict[str, float]:
    """ESA's own parameters from ``gaiadr4.ap_xp``, to compare with. Empty if there are none."""
    source_id = source_number(source_id)

    def download() -> dict[str, float]:
        columns = ", ".join(ESA_PARAMETERS.values())
        found = tap(f"SELECT {columns} FROM gaiadr4.ap_xp WHERE source_id = {source_id}")
        if found.empty:
            return {}
        row = {name: float(found[column].iloc[0]) for name, column in ESA_PARAMETERS.items()}
        return {name: value for name, value in row.items() if np.isfinite(value)}

    return _cached_json(f"{source_id}_parameters.json", download, refresh)


def fetch_variability(source_id: int, refresh: bool = False) -> list[dict]:
    """What Gaia DR4's variability tables say about a source. Empty if they do not list it.

    One dict per table in which ``gaiadr4.vari_summary`` places the source, with:

    * ``table`` and ``kind`` (plain words), ``class`` (Gaia's label, or None);
    * ``period`` and ``period_error`` in days, or None;
    * ``reference_time`` in the same time system as the spectra, or None, and
      ``reference`` saying what happens then;
    * for eclipsing binaries, ``primary_phase``, ``primary_duration`` and ``primary_depth``, the
      same for ``secondary``, and each with ``_error``. Phases count from ``reference_time``,
      durations are fractions of the period and depths are in G mag.

    Tables with a period come first. Tables that only hold classifier inputs are left out.
    """
    source_id = source_number(source_id)

    def download() -> list[dict]:
        flags = ", ".join(f"in_{table}" for table in _TABLES)
        summary = tap(f"SELECT {flags} FROM gaiadr4.vari_summary WHERE source_id = {source_id}")
        listed = [t for t in _TABLES if _true(summary, f"in_{t}")]
        found = [_describe(table, source_id) for table in listed]
        return sorted(found, key=lambda entry: entry["period"] is None)

    return _cached_json(f"{source_id}_variability.json", download, refresh)


def _cached_json(name: str, download, refresh: bool):
    path = cache.entry("archive", name)

    def make() -> None:
        text = json.dumps(download())
        cache.replace(path, lambda temporary: temporary.write_text(text, "utf-8"))

    return cache.keep(path, make, lambda p: json.loads(p.read_text("utf-8")), refresh)


def _true(frame: pd.DataFrame, name: str) -> bool:
    return bool(len(frame)) and str(frame[name].iloc[0]).lower() == "true"


# table: (kind, class column, period or frequency column, reference-time column, its meaning)
_TABLES = {
    "vari_eclipsing_binary": (
        "eclipsing binary",
        "sample_classification",
        "frequency",
        "reference_time",
        "phase zero of the eclipse model",
    ),
    "vari_cepheid": (
        "Cepheid",
        "type_best_classification",
        "fund_freq1",
        "epoch_g",
        "maximum G brightness",
    ),
    "vari_rrlyrae": (
        "RR Lyrae star",
        "best_classification",
        "fund_freq1",
        "epoch_g",
        "maximum G brightness",
    ),
    "vari_long_period_variable": (
        "long-period variable",
        "chemical_type",
        "model_phot_frequency",
        "model_reference_time",
        "phase zero of the Fourier model",
    ),
    "vari_planetary_transit": (
        "planetary transit candidate",
        None,
        "transit_period",
        "transit_reference_time",
        "middle of a transit",
    ),
    "vari_compact_companion": (
        "compact companion candidate",
        None,
        "period",
        "t0_g",
        "phase zero of the ellipsoidal model in G",
    ),
    "vari_rotation_modulation": (
        "rotational modulation",
        None,
        "best_rotation_period",
        None,
        None,
    ),
    "vari_short_timescale": ("short-timescale variable", None, "frequency", None, None),
    "vari_pms_oscillator": (
        "pre-main-sequence oscillator",
        "membership_pms_osc",
        "pms_frequencies_g",
        None,
        None,
    ),
    "vari_microlensing": (
        "microlensing event",
        None,
        None,
        "paczynski0_tmax",
        "maximum amplification",
    ),
    "vari_classifier_result": (
        "classifier result",
        "classifier_best_class_name",
        None,
        None,
        None,
    ),
    "vari_flaring_star": ("flaring star", None, None, None, None),
    "vari_yso": ("young stellar object", None, None, None, None),
    "vari_agn": ("active galactic nucleus", None, None, None, None),
}


def _describe(table: str, source_id: int) -> dict:
    kind, label, rate, reference, meaning = _TABLES[table]
    entry = {
        "table": f"gaiadr4.{table}",
        "kind": kind,
        "class": None,
        "period": None,
        "period_error": None,
        "reference_time": None,
        "reference": None,
    }
    if not (label or rate or reference):
        return entry
    rows = tap(f"SELECT * FROM gaiadr4.{table} WHERE source_id = {source_id}")
    if table == "vari_classifier_result":
        return entry | _best_class(rows)
    row = rows.iloc[0]
    if label and isinstance(row[label], str):
        entry["class"] = row[label]
    if rate:
        entry["period"], entry["period_error"] = _period(row, rate)
    if reference and pd.notna(row[reference]):
        entry["reference_time"], entry["reference"] = float(row[reference]), meaning
    if table == "vari_eclipsing_binary":
        entry |= _eclipses(row)
    return entry


def _best_class(rows: pd.DataFrame) -> dict:
    """Most probable class. A source has one row per classifier."""
    rows = rows.dropna(subset="classifier_best_class_name")
    if rows.empty:
        return {}
    best = rows.sort_values("classifier_best_class_prob", na_position="first").iloc[-1]
    return {
        "class": best["classifier_best_class_name"],
        "probability": _number(best["classifier_best_class_prob"]),
        "classifier": best["classifier_name"],
    }


def _period(row: pd.Series, name: str) -> tuple[float | None, float | None]:
    """Period and error in days. Frequencies are inverted; a list gives its first entry."""
    value, error = (_first(row.get(n)) for n in (name, f"{name}_error"))
    if not value > 0:
        return None, None
    if "freq" in name:
        value, error = 1 / value, error / value**2
    return float(value), _number(error)


def _first(cell) -> float:
    if isinstance(cell, str):
        return next(iter(schema.parse_text(cell)), np.nan)
    return np.nan if cell is None else float(cell)


def _eclipses(row: pd.Series) -> dict:
    return {
        f"{which}_{quantity}{suffix}": _number(row[f"derived_{which}_ecl_{quantity}{suffix}"])
        for which in ("primary", "secondary")
        for quantity in ("phase", "duration", "depth")
        for suffix in ("", "_error")
    }


def _number(value) -> float | None:
    return None if pd.isna(value) else float(value)
