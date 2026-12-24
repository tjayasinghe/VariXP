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

from . import bulk, cache, local, schema

DATALINK_URL = "https://gea.esac.esa.int/data-server/data"
TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"
BUSY = {429, 502, 503, 504}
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


class ArchiveError(RuntimeError):
    """The Gaia Archive could not answer. The message says what to try next."""


# ------------------------------------------------------------------------------- requests


def _ask(url: str, form: dict, patience: float | None = None) -> bytes:
    """POST until the Archive answers. A busy Archive drops connections, so keep trying."""
    patience = PATIENCE if patience is None else patience
    deadline = time.monotonic() + patience
    while True:
        try:
            reply = requests.post(url, data=form, timeout=(15, 90))
        except (requests.ConnectionError, requests.Timeout) as error:
            problem = f"it closed the connection ({type(error).__name__})"
        else:
            if reply.ok:
                return reply.content
            problem = _error_text(reply)
            if reply.status_code not in BUSY:
                raise ArchiveError(f"The Gaia Archive refused the request: {problem}")
        if time.monotonic() > deadline:
            raise ArchiveError(
                f"The Gaia Archive is too busy: {problem}. I kept trying for {patience:.0f} s. "
                'Try again later. For spectra or photometry, source="bulk" avoids the Archive.'
            )
        time.sleep(2)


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
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        if not archive.namelist():
            return None
    return local.read_table(content, [source_id], required)


def tap(query: str) -> pd.DataFrame:
    """Result of one ADQL query."""
    form = {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": query}
    return pd.read_csv(io.BytesIO(_ask(TAP_URL, form, SHORT_PATIENCE)))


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
    source_id = int(source_id)
    if source not in ("auto", "archive", "bulk"):
        raise ValueError(f'source must be "auto", "archive" or "bulk", not {source!r}.')
    patience = None
    if source == "auto":
        have = [
            r
            for r in ("archive", "bulk")
            if cache.entry(r, f"{source_id}_photometry.parquet").exists()
        ]
        source, patience = (have[0] if have and not refresh else "archive"), SHORT_PATIENCE
    path = cache.entry(source, f"{source_id}_photometry.parquet")
    if refresh or not path.exists():
        try:
            frame = _download_photometry(source_id, source, patience)
        except ArchiveError as error:
            if patience is None:
                raise
            warnings.warn(f"{error} Reading ESA's bulk files instead.", stacklevel=2)
            return fetch_photometry(source_id, "bulk", refresh)
        cache.write_frame(frame, path)
    return cache.read_frame(path)


def _download_photometry(source_id: int, source: str, patience: float | None) -> pd.DataFrame:
    flags, tests = None, ["photometry"]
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
    if source == "archive":
        try:
            flags = datalink(source_id, "EPOCH_FLAGS_VARI", "g_rfov_ccd_used", patience)
        except ArchiveError as error:
            warnings.warn(
                f"Photometry was downloaded without the variability rejection flags. {error} "
                "Use refresh=True to try again.",
                stacklevel=3,
            )
        if flags is not None:
            tests.append("variability")
    frame = tidy_photometry(raw, flags)
    frame.attrs = {"provenance": origin, "rejected_by": tests}
    return frame


_PHOTOMETRY = {"obs_time": "time", "flux": "flux", "flux_error": "flux_error", "mag": "mag"}


def tidy_photometry(raw: pd.DataFrame, flags: pd.DataFrame | None = None) -> pd.DataFrame:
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
        if flags is not None:
            unused = set(flags["transit_id"][~_used(flags, band)])
            part["rejected"] |= part["transit_id"].isin(unused)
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
    source_id = int(source_id)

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


_INFRARED = """SELECT {columns} FROM gaiadr4.dr3_neighbourhood AS n
JOIN gaiadr3.{match} AS x ON x.source_id = n.dr3_source_id
JOIN gaiadr1.{table} AS t ON t.designation = x.original_ext_source_id
WHERE n.source_id = {source_id} ORDER BY n.angular_distance"""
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

    Uses ESA's DR3 crossmatches, because DR4 has none. Empty if there is no match.
    """
    source_id = int(source_id)

    def survey(match: str, table: str, good: str, filters: dict) -> dict[str, list[float]]:
        columns = [f"t.{name}" for pair in filters.values() for name in pair]
        wise = "t.cc_flags" if match.startswith("allwise") else "'0000' AS cc_flags"
        query = _INFRARED.format(
            columns=", ".join([*columns, "t.ph_qual", wise]),
            match=match,
            table=table,
            source_id=source_id,
        )
        found, out = tap(query), {}
        if found.empty:
            return out
        row = found.iloc[0]
        flags = str(row["cc_flags"]).zfill(4)  # a CSV reader may turn "0000" into 0
        for k, (name, (mag, error)) in enumerate(filters.items()):
            ok = str(row["ph_qual"])[k] in good and flags[k] == "0"
            if ok and np.isfinite(row[mag]) and np.isfinite(row[error]):
                out[name] = [float(row[mag]), float(row[error])]
        return out

    def download() -> dict[str, list[float]]:
        with ThreadPoolExecutor(len(_SURVEYS)) as pool:
            parts = list(pool.map(lambda survey_: survey(*survey_), _SURVEYS))
        return {name: value for part in parts for name, value in part.items()}

    return _cached_json(f"{source_id}_infrared.json", download, refresh)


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
    source_id = int(source_id)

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
    source_id = int(source_id)

    def download() -> list[dict]:
        flags = ", ".join(f"in_{table}" for table in _TABLES)
        summary = tap(f"SELECT {flags} FROM gaiadr4.vari_summary WHERE source_id = {source_id}")
        listed = [t for t in _TABLES if _true(summary, f"in_{t}")]
        found = [_describe(table, source_id) for table in listed]
        return sorted(found, key=lambda entry: entry["period"] is None)

    return _cached_json(f"{source_id}_variability.json", download, refresh)


def _cached_json(name: str, download, refresh: bool):
    path = cache.entry("archive", name)
    if refresh or not path.exists():
        text = json.dumps(download())
        cache.replace(path, lambda temporary: temporary.write_text(text))
    return json.loads(path.read_text())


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
