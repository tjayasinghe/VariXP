"""Data access: file formats, the cache, both download routes and catalogue lookups."""

import io
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from astropy import units as u
from astropy.table import Table
from astropy_healpix import HEALPix
from servers import busy_server, file_server

from varixp import io as vio
from varixp.io import archive, bulk, cache, schema, transfer
from varixp.samples import FOLDER

STAR = 203551385701760
SHOWCASE = FOLDER / "eclipsing_binary_spectra.parquet"


@pytest.fixture(autouse=True)
def private_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("VARIXP_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(archive.time, "sleep", lambda seconds: None)


@pytest.fixture(scope="module")
def reference():
    return vio.read_epochs(SHOWCASE)


def largest_difference(a, b):
    """Largest absolute difference in any sample array. Identifiers and masks must be equal."""
    assert a.transit_id.tolist() == b.transit_id.tolist()
    for name in schema.MASKS:
        assert all(np.array_equal(x, y) for x, y in zip(a[name], b[name], strict=True))
    worst = 0.0
    for name in schema.SAMPLES:
        x, y = np.concatenate(list(a[name])), np.concatenate(list(b[name]))
        assert np.array_equal(np.isnan(x), np.isnan(y))
        worst = max(worst, np.nanmax(np.abs(x - y)))
    return worst


def as_text(frame):
    """The showcase table as the Archive writes it: arrays as text at single precision."""
    text = frame.copy()
    for name in schema.SAMPLES:
        text[name] = [
            "(" + ", ".join("NaN" if np.isnan(v) else str(np.float32(v)) for v in c) + ")"
            if len(c)
            else None
            for c in frame[name]
        ]
    for name in schema.MASKS:
        text[name] = ["(" + ", ".join(map(str, c)) + ")" if len(c) else None for c in frame[name]]
    return text


def zipped(**members):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, content in members.items():
            z.writestr(f"{name}.csv", content)
    return buffer.getvalue()


# ----------------------------------------------------------------------------- the table


def test_table_layout(reference):
    assert len(reference) == 79
    assert reference.transit_id.is_monotonic_increasing
    for name in schema.IDS:
        assert reference[name].dtype == np.int64
    for name in schema.SAMPLES:
        assert all(c.dtype == np.float64 for c in reference[name])
    for name in schema.MASKS:
        assert all(c.dtype == np.int64 for c in reference[name])
    assert set(reference.attrs["provenance"]) == {"route", "path", "retrieved", "varixp_version"}


def test_absent_band_is_kept_and_empty(reference):
    absent = reference.bp_obs_time.isna()
    assert absent.sum() == 1
    row = reference[absent].iloc[0]
    assert len(row.bp_flux) == len(row.bp_flux_error) == len(row.bp_pseudo_wavelength) == 0
    assert len(row.bp_masked_samples) == 0


def test_missing_flux_with_wavelengths_becomes_nan(reference):
    raw = reference.copy()
    raw["bp_flux"] = [None, *raw["bp_flux"][1:]]
    raw["bp_flux_error"] = [None, *raw["bp_flux_error"][1:]]
    flux = schema.normalise(raw, {}).bp_flux[0]
    assert len(flux) == len(raw.bp_pseudo_wavelength[0]) and np.isnan(flux).all()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("(1.5, null, NaN, -2)", [1.5, np.nan, np.nan, -2]),
        ("[1.5,,2]", [1.5, np.nan, 2]),
        ("[1.5 2.5]", [1.5, 2.5]),
        ("(59,)", [59]),
        ("()", []),
        ("null", []),
        (None, []),
        (np.nan, []),
    ],
)
def test_array_cells(text, expected):
    np.testing.assert_array_equal(schema.number_array(text), expected)


def test_unreadable_array_is_an_error():
    with pytest.raises(ValueError, match="Cannot read this array"):
        schema.number_array("[1.0 2.0 ... 3.0]")


def test_identifiers_never_pass_through_float(reference):
    with pytest.raises(ValueError, match="64-bit integer"):
        schema.normalise(reference.assign(transit_id=reference.transit_id.astype(float)), {})
    exact = pd.Series(["6275814115655025025"], name="source_id")
    assert schema.identifiers(exact)[0] == 6275814115655025025


def test_bad_tables_are_refused(reference):
    with pytest.raises(ValueError, match="DATAMODEL_GAIA"):
        schema.normalise(reference.drop(columns="bp_flux"), {})
    with pytest.raises(ValueError, match="more than once"):
        schema.normalise(pd.concat([reference, reference[:2]]), {})
    short = reference.copy()
    short.at[0, "rp_flux"] = short.at[0, "rp_flux"][:-1]
    with pytest.raises(ValueError, match="different lengths"):
        schema.normalise(short, {})


# ----------------------------------------------------------------------------- local files


def write(frame, path):
    if path.name.endswith((".csv", ".csv.gz")):
        as_text(frame).to_csv(path, index=False)
    elif path.suffix == ".zip":
        path.write_bytes(
            zipped(
                other_product="source_id,g_flux\n1,2.0\n",
                spectra=as_text(frame).to_csv(index=False),
            )
        )
    elif path.suffix == ".parquet":
        cache.write_frame(frame, path)
    else:
        columns = {}
        for name in frame:
            if name in schema.SAMPLES:
                longest = max(map(len, frame[name]))
                columns[name] = np.full((len(frame), longest), np.nan, "f4")
                for i, cell in enumerate(frame[name]):
                    columns[name][i, : len(cell)] = cell
            elif name in schema.MASKS:
                columns[name] = np.empty(len(frame), object)
                columns[name][:] = [c.astype("i4") for c in frame[name]]
            else:
                columns[name] = frame[name].to_numpy()
        formats = {".fits": "fits", ".vot": "votable", ".ecsv": "ascii.ecsv"}
        Table(columns).write(path, format=formats[path.suffix])


@pytest.mark.parametrize("name", ["x.parquet", "x.csv", "x.csv.gz", "x.zip", "x.vot", "x.fits"])
def test_formats_agree(reference, tmp_path, name):
    write(reference, tmp_path / name)
    assert largest_difference(reference, vio.read_epochs(tmp_path / name)) == 0


def test_ecsv_as_the_archive_writes_it(reference, tmp_path):
    text = as_text(reference)
    header = ["# %ECSV 1.0", "# ---", "# delimiter: ','", "# datatype:"]
    kinds = {"i": "int64", "f": "float64"}
    for name in text:
        header.append(
            f"# - {{name: {name}, datatype: {kinds.get(text[name].dtype.kind, 'string')}}}"
        )
    path = tmp_path / "x.ecsv"
    path.write_text("\n".join(header) + "\n" + text.to_csv(index=False), encoding="utf-8")
    assert largest_difference(reference, vio.read_epochs(path)) == 0


def test_choosing_sources(reference, tmp_path):
    other = reference.assign(source_id=STAR + 1)
    write(pd.concat([other, reference], ignore_index=True), tmp_path / "two.parquet")
    assert len(vio.read_epochs(tmp_path / "two.parquet")) == 158
    one = vio.load_epochs(STAR, source=tmp_path / "two.parquet")
    assert set(one.source_id) == {STAR}
    with pytest.raises(KeyError, match="no epoch spectra for source 7"):
        vio.read_epochs(tmp_path / "two.parquet", source_ids=[7])


def test_helpful_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="archive"):
        vio.read_epochs(tmp_path / "absent.csv")
    (tmp_path / "page.csv").write_text("<html>Service error</html>")
    with pytest.raises(ValueError, match="web page"):
        vio.read_epochs(tmp_path / "page.csv")


# ----------------------------------------------------------------------------------- cache


def test_cache_round_trip(reference, tmp_path):
    cache.write_frame(reference, tmp_path / "c.parquet")
    back = cache.read_frame(tmp_path / "c.parquet")
    assert back.attrs == reference.attrs
    assert list(back.columns) == list(reference.columns)
    assert largest_difference(reference, back) == 0
    scalars = [c for c in reference if c not in schema.SAMPLES + schema.MASKS]
    pd.testing.assert_frame_equal(back[scalars], reference[scalars])
    assert all(c.dtype == np.int64 for c in back.bp_masked_samples)
    back.bp_flux[0][:] = 0
    assert not list(tmp_path.glob("*.part"))


def test_cache_dir_default(monkeypatch, tmp_path):
    monkeypatch.delenv("VARIXP_CACHE")
    monkeypatch.delenv("VARIXP_HOME")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert vio.cache_dir() == tmp_path / ".varixp" / "cache"


# --------------------------------------------------------------------------------- archive


class Reply:
    def __init__(self, content=b"", status=200, headers=None):
        self.content, self.status_code, self.headers = content, status, headers or {}
        self.ok, self.text = status < 400, content.decode("latin-1")

    def raise_for_status(self):
        assert self.ok


@pytest.fixture
def server(monkeypatch):
    """Answers POSTs from a list. Exceptions in the list are raised."""
    replies, forms = [], []

    def post(url, data, timeout):
        forms.append(data)
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(archive.requests, "post", post)
    return replies, forms


def test_archive_retries_then_caches(reference, server):
    replies, forms = server
    content = zipped(EPOCH_SPECTRUM_XP=as_text(reference).to_csv(index=False))
    replies += [requests.ConnectionError(), Reply(b"busy", 503), Reply(content)]
    first = vio.load_epochs(STAR)
    assert forms[0]["DATA_STRUCTURE"] == "DATAMODEL_GAIA"
    assert largest_difference(reference, first) == 0
    again = vio.load_epochs(STAR)  # no replies left, so this must come from the cache
    assert again.attrs == first.attrs and again.attrs["provenance"]["route"] == "archive"


def test_archive_failures_are_explained(server, monkeypatch):
    replies, _ = server
    replies.append(Reply(zipped()))
    with pytest.raises(KeyError, match="has_epoch_xp"):
        vio.load_epochs(STAR, source="archive")
    replies.append(Reply(b"<li><b>Message: </b>Unknown thing\n\n</li>", 500))
    with pytest.raises(archive.ArchiveError, match=r"Unknown thing \(HTTP 500\)"):
        vio.load_epochs(STAR, source="archive")
    monkeypatch.setattr(archive, "PATIENCE", -1)
    replies.append(requests.ConnectionError())
    with pytest.raises(archive.ArchiveError, match="bulk"):
        vio.load_epochs(STAR, source="archive")


PHOTOMETRY = """source_id,transit_id,g_obs_time,g_flux,g_flux_error,g_mag,bp_obs_time,bp_flux,\
bp_flux_error,bp_mag,rp_obs_time,rp_flux,rp_flux_error,rp_mag
203551385701760,23469681159598678,1.5,10,1,20,1.6,5,1,21,1.7,6,1,19
203551385701760,17295164787540121,0.5,11,1,20,,,,,0.7,6,1,19
"""
FLAGS = """source_id,transit_id,g_rfov_ccd_used,bp_used,rp_used
203551385701760,23469681159598678,"(false, false)",true,true
203551385701760,17295164787540121,"(false, true)",false,true
"""


def test_photometry(server):
    server[0].extend([Reply(zipped(p=PHOTOMETRY)), Reply(zipped(f=FLAGS))])
    table = vio.fetch_photometry(STAR)
    assert table.transit_id.tolist() == [17295164787540121] * 3 + [23469681159598678] * 3
    assert table.band.tolist() == ["g", "bp", "rp"] * 2
    assert table.rejected.tolist() == [False, True, False, True, False, False]
    assert np.isnan(table.flux[1])
    assert table.attrs["rejected_by"] == ["photometry", "variability"]


def test_photometry_without_flags(server):
    server[0].extend([Reply(zipped(p=PHOTOMETRY)), Reply(zipped())])
    table = vio.fetch_photometry(STAR)
    assert table.rejected.sum() == 1
    assert table.attrs["rejected_by"] == ["photometry"]


def test_variability(monkeypatch):
    eclipses = {
        f"derived_{w}_ecl_{q}{s}": [0.1]
        for w in ("primary", "secondary")
        for q in ("phase", "duration", "depth")
        for s in ("", "_error")
    }
    answers = {
        "vari_summary": {"in_vari_eclipsing_binary": ["true"], "in_vari_pms_oscillator": ["true"]},
        "vari_eclipsing_binary": {
            "sample_classification": ["2GE-B"],
            "frequency": [4.0],
            "frequency_error": [0.16],
            "reference_time": [2984.4],
            **eclipses,
        },
        "vari_pms_oscillator": {
            "membership_pms_osc": ["Hybrid"],
            "pms_frequencies_g": ["(0.5, 2.0)"],
        },
    }
    answers["vari_summary"] |= {
        f"in_{t}": ["false"] for t in archive._TABLES if f"in_{t}" not in answers["vari_summary"]
    }

    def tap(query):
        return pd.DataFrame(answers[query.split("gaiadr4.")[1].split()[0]])

    monkeypatch.setattr(archive, "tap", tap)
    binary, star = vio.fetch_variability(STAR)
    assert (binary["period"], binary["period_error"]) == (0.25, pytest.approx(0.01))
    assert binary["reference_time"] == 2984.4 and binary["secondary_depth_error"] == 0.1
    assert (star["class"], star["period"], star["period_error"]) == ("Hybrid", 2.0, None)


def test_neighbours_are_compared_with_the_star_itself(monkeypatch):
    asked = []
    place = pd.DataFrame({name: [1.0] for name in archive.SOURCE_COLUMNS} | {"dec": [-2.5e-05]})
    around = pd.DataFrame(
        {
            "source_id": [STAR + 3, STAR, STAR + 1, STAR + 2],
            "phot_g_mean_mag": [12.5, 10.0, np.nan, 14.0],
            "separation": [2.4, 0.0, 0.3, 0.7],
        }
    )

    def tap(query):
        asked.append(query)
        return around if "separation" in query else place

    monkeypatch.setattr(archive, "tap", tap)
    near = vio.fetch_neighbours(STAR)
    assert near == [
        {"source_id": STAR + 2, "separation": 0.7, "flux_ratio": pytest.approx(10**-1.6)},
        {"source_id": STAR + 3, "separation": 2.4, "flux_ratio": pytest.approx(0.1)},
    ]
    assert "POINT(1.0, -2.5e-05)" in asked[1] and "< 5.0 / 3600.0" in asked[1]
    assert vio.fetch_neighbours(STAR) == near and len(asked) == 2  # from the cache
    around = around[around.source_id != STAR]
    assert vio.fetch_neighbours(STAR, refresh=True) == []


def test_many_stars_are_looked_up_with_few_questions(monkeypatch):
    """The Archive answers ranges of source_id. Distances are worked out here."""
    pixels = HEALPix(nside=4096, order="nested")
    places = {0: (10.0, 60.0), 1: (10.0, 60.0 + 1.2 / 3600), 2: (200.0, -30.0), 3: (10.01, 60.0)}
    sky = pd.DataFrame(
        [
            {
                "source_id": (int(pixels.lonlat_to_healpix(ra * u.deg, dec * u.deg)) << 35) + k,
                "ra": ra,
                "dec": dec,
                "phot_g_mean_mag": {0: 12.0, 1: 14.5, 2: 13.0, 3: 9.0}[k],
            }
            for k, (ra, dec) in places.items()
        ]
    )
    ids, asked = sky["source_id"].tolist(), []

    def tap(query):
        asked.append(query)
        if "vari_classifier_result" in query:
            names = ["source_id", *(f"classifier_best_class_{x}" for x in ("name", "prob"))]
            return pd.DataFrame([[ids[0], "RR", 0.4], [ids[0], "ECL", 0.6]], columns=names)
        if " IN (" in query:
            return sky[[str(i) in query for i in ids]].reset_index(drop=True)
        ranges = [map(int, r) for r in re.findall(r"BETWEEN (\d+) AND (\d+)", query)]
        ranges = [tuple(r) for r in ranges]
        return sky[[any(a <= i <= b for a, b in ranges) for i in ids]].reset_index(drop=True)

    monkeypatch.setattr(archive, "tap", tap)
    known = archive.look_up([ids[0], ids[2], 77])
    assert known.index.tolist() == [ids[0], ids[2]] and known["class"].tolist() == ["ECL", ""]
    assert known["g_mag"].tolist() == [12.0, 13.0]
    ((near,), nothing) = known["neighbours"]
    assert nothing == [] and near["source_id"] == ids[1] and len(asked) == 3
    assert near["separation"] == pytest.approx(1.2, abs=1e-3)
    assert near["flux_ratio"] == pytest.approx(0.1)
    assert archive.look_up([]).empty and len(asked) == 3


# ------------------------------------------------------------------------------------ bulk


def test_blocks_around_a_place(monkeypatch):
    """A star can continue in the next block, so both blocks say so."""
    first = 5 << 35
    index = [
        {"url": "a", "group": 0, "min": first, "max": first + 9},
        {"url": "a", "group": 1, "min": first + 9, "max": (7 << 35) + 1},
        {"url": "b", "group": 0, "min": (7 << 35) + 2, "max": (8 << 35) + 5},
    ]
    monkeypatch.setattr(bulk, "_files", lambda product, refresh: ["data/region=000/x.parquet"])
    monkeypatch.setattr(bulk, "_region_index", lambda *args: (index[::-1], False))
    found = bulk.blocks_with(bulk.SPECTRA, [5])
    assert [(b["url"], b["group"], b["split"]) for b in found] == [
        ("a", 0, [first + 9]),
        ("a", 1, [first + 9]),
    ]
    assert [b["split"] for b in bulk.blocks_with(bulk.SPECTRA, [8])] == [[]]
    assert len(bulk.blocks_with(bulk.SPECTRA, np.arange(4, 10))) == 3
    assert bulk.blocks_with(bulk.SPECTRA, [9]) == []
    assert bulk.blocks_with(bulk.SPECTRA, [1 << 24]) == []  # another part of the sky


def test_regions():
    names = {"000", "0010", "A02301", "A02302", "5010", "9123"}
    assert bulk.region_of(STAR, names) == "000"
    assert bulk.region_of(5864589315139029376, names) == "A02301"
    assert bulk.region_of(2922320766392083968, names) == "5010"
    assert bulk.region_of(STAR, {"5010"}) is None


def test_bulk_route(reference, tmp_path, monkeypatch):
    """The whole bulk route, with a fake server that answers HTTP range requests."""
    path = "data/region=000/sector_001/F_000_001_001.parquet"
    other = reference.assign(source_id=STAR + 1)
    write(pd.concat([reference, other], ignore_index=True), tmp_path / "f.parquet")
    stored = (tmp_path / "f.parquet").read_bytes()

    class Session:
        def get(self, url, headers=None, timeout=None):
            if url.endswith("_data_file_sizes.txt"):
                return Reply(f"./{path}\t{len(stored)}\n".encode())
            assert url.endswith(path)
            first, last = headers["Range"].removeprefix("bytes=").split("-")
            part = stored[int(first) : int(last) + 1] if first else stored[-int(last) :]
            return Reply(part, 206, {"Content-Range": f"bytes x/{len(stored)}"})

    monkeypatch.setattr(bulk, "_http", Session)
    monkeypatch.setattr(bulk, "FOOTER_BYTES", 20000)
    assert largest_difference(reference, vio.load_epochs(STAR, source="bulk")) == 0
    with pytest.raises(KeyError, match="brighter than G = 16"):
        vio.load_epochs(STAR + 2, source="bulk")


# --------------------------------------------------------------------------------- network


@pytest.mark.network
@pytest.mark.parametrize("route", ["archive", "bulk"])
def test_download_routes_agree(reference, route):
    downloaded = vio.load_epochs(STAR, source=route)
    assert largest_difference(reference, downloaded) == 0


@pytest.mark.network
def test_photometry_matches_spectra(reference):
    table = vio.fetch_photometry(STAR)
    assert set(table.transit_id) == set(reference.transit_id)
    both = table[table.band == "bp"].merge(reference, on="transit_id").dropna(subset="time")
    assert np.abs(both.time - both.bp_obs_time).max() < 5 / 86400  # released times differ by 2 s


@pytest.mark.network
def test_catalogue():
    assert vio.fetch_source(STAR)["phot_g_mean_mag"] == pytest.approx(13.4, abs=0.1)
    binary = next(v for v in vio.fetch_variability(STAR) if v["kind"] == "eclipsing binary")
    assert binary["period"] == pytest.approx(0.24046, abs=1e-5)


@pytest.mark.network
def test_neighbours_in_the_archive():
    near = vio.fetch_neighbours(246797724301643904)  # IQ Per
    assert [n["source_id"] for n in near] == [246797724302717824]
    assert near[0]["separation"] == pytest.approx(1.95, abs=0.01)
    assert near[0]["flux_ratio"] == pytest.approx(0.0049, abs=0.0002)


MEAN = pd.DataFrame(
    {"source_id": [STAR]}
    | {f"{b}_coefficients": ["(1234.567890123456, -2.0)"] for b in ("bp", "rp")}
    | {f"{b}_coefficient_errors": ["(1.5, 0.5)"] for b in ("bp", "rp")}
    | {f"{b}_coefficient_correlations": ["(0.25,)"] for b in ("bp", "rp")}
).to_csv(index=False)


def test_mean_spectrum_from_the_archive_then_bulk(server, monkeypatch):
    server[0].append(Reply(zipped(MEAN_SPECTRUM_XP=MEAN)))
    first = vio.fetch_mean_spectrum(STAR)
    assert first.bp_coefficients[0].tolist() == [1234.567890123456, -2.0]  # not rounded
    assert first.rp_coefficient_correlations[0].tolist() == [0.25]
    vio.fetch_mean_spectrum(STAR)  # no replies left, so this must come from the cache
    server[0].append(Reply(zipped()))
    with pytest.raises(KeyError, match="no mean BP/RP spectrum"):
        vio.fetch_mean_spectrum(STAR + 1)

    monkeypatch.setattr(archive, "SHORT_PATIENCE", -1)
    monkeypatch.setattr(bulk, "fetch_mean_spectrum", lambda source_id, patience: first)
    server[0].append(requests.ConnectionError())
    with pytest.warns(UserWarning, match="bulk files instead"):
        second = vio.fetch_mean_spectrum(STAR, refresh=True)
    assert second.bp_coefficients[0].tolist() == first.bp_coefficients[0].tolist()


def test_auto_falls_back_to_bulk_and_reuses_the_copy(monkeypatch):
    frame = vio.read_epochs(SHOWCASE)
    calls = []

    def busy(source_id, patience=None):
        calls.append("archive")
        raise vio.ArchiveError("The Gaia Archive is too busy.")

    def bulk_copy(source_id, patience=None):
        calls.append("bulk")
        return frame

    monkeypatch.setattr(archive, "fetch_epochs", busy)
    monkeypatch.setattr(bulk, "fetch_epochs", bulk_copy)
    source_id = int(frame["source_id"].iloc[0])
    with pytest.warns(UserWarning, match="bulk files instead"):
        first = vio.load_epochs(source_id)
    second = vio.load_epochs(source_id)
    assert calls == ["archive", "bulk"]
    assert len(first) == len(second) == len(frame)


# ------------------------------------------------------------------------------ when things fail


def test_a_break_in_the_answer_is_retried(reference, server):
    content = zipped(EPOCH_SPECTRUM_XP=as_text(reference).to_csv(index=False))
    server[0].extend([requests.exceptions.ChunkedEncodingError("broken"), Reply(content)])
    assert len(vio.load_epochs(STAR, source="archive")) == len(reference)


def test_no_connection_is_found_out_once(server, monkeypatch):
    monkeypatch.setattr(archive, "_offline_until", 0.0)
    error = requests.ConnectionError("Failed to resolve 'gea.esac.esa.int'")
    server[0].extend([error, error])
    for _ in range(3):  # two requests are enough for all of them
        with pytest.raises(vio.ArchiveError, match="internet connection"):
            vio.fetch_source(STAR)
    assert len(server[1]) == 2
    assert isinstance(error, OSError) and issubclass(vio.ArchiveError, OSError)
    monkeypatch.setattr(bulk, "fetch_epochs", lambda *args: pytest.fail("there is no connection"))
    with pytest.raises(vio.ArchiveError, match="internet connection"):
        vio.load_epochs(STAR)


def test_waiting_ends_on_time(monkeypatch):
    """No request may last longer than the time that is left."""
    clock, limits = [1000.0], []

    def post(url, data, timeout):
        limits.append(timeout[1])
        clock[0] += timeout[1]
        raise requests.ReadTimeout()

    monkeypatch.setattr(archive.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(archive.requests, "post", post)
    with pytest.raises(vio.ArchiveError, match=r"did not answer\. VariXP kept trying for 45 s"):
        archive.tap("SELECT 1")
    assert clock[0] == 1045 and limits == [45]


def test_a_notice_in_place_of_data(server, monkeypatch, reference):
    page = Reply(b"<html>Maintenance today</html>")
    server[0].append(page)
    with pytest.raises(vio.ArchiveError, match="not data"):
        vio.load_epochs(STAR, source="archive")
    monkeypatch.setattr(bulk, "fetch_epochs", lambda source_id, patience: reference)
    server[0].append(page)
    with pytest.warns(UserWarning, match="bulk files instead"):
        assert len(vio.load_epochs(STAR)) == len(reference)


def test_flags_that_failed_are_asked_for_again(server, monkeypatch):
    monkeypatch.setattr(archive, "SHORT_PATIENCE", -1)
    server[0].extend([Reply(zipped(p=PHOTOMETRY)), requests.ConnectionError()])
    with pytest.warns(UserWarning, match="no rejection flags"):
        first = vio.fetch_photometry(STAR)
    assert first.rejected.sum() == 1
    server[0].append(Reply(zipped(f=FLAGS)))
    assert vio.fetch_photometry(STAR).rejected.sum() == 2
    assert vio.fetch_photometry(STAR).attrs["rejected_by"] == ["photometry", "variability"]


def test_infrared_belongs_to_the_star_itself(monkeypatch):
    """A neighbour within 2 arcsec may have a match where the star has none."""
    row = {"j_m": 12.0, "j_msigcom": 0.02, "h_m": 12.0, "h_msigcom": 0.02, "ks_m": 12.0}
    row |= {"ks_msigcom": 0.02, "w1mpro": 12.0, "w1mpro_error": 0.02, "w2mpro": 12.0}
    row |= {"w2mpro_error": 0.02, "ph_qual": "AAA", "cc_flags": "0000"}
    asked = []

    def infrared(neighbours, matched):
        def tap(query):
            asked.append(query)
            if "dr3_neighbourhood" in query:
                return pd.DataFrame(neighbours, columns=["dr3_source_id", "angular_distance"])
            dr3 = int(query.rsplit("=", 1)[1])
            return pd.DataFrame([row] if dr3 in matched else [], columns=list(row))

        monkeypatch.setattr(archive, "tap", tap)
        return vio.fetch_infrared(STAR, refresh=True)

    star, other = 203551385701760, 203551385701761
    assert infrared([[star, 0.4], [other, 1214.5]], {other}) == {}
    assert infrared([[other, 1214.5]], {other}) == {}
    assert infrared([], {other}) == {}
    found = infrared([[star, 0.4], [other, 900.0]], {star})
    assert set(found) == {"J", "H", "Ks", "W1", "W2"}
    assert not any("LEFT JOIN" in query for query in asked)  # the Archive gives up on those


@pytest.mark.parametrize(
    ("star", "message"),
    [(2.0355138570176e14, "floating-point"), (2**63, "19 digits"), (0, "19 digits"), ("x", "star")],
)
def test_untrustworthy_star_numbers(star, message):
    downloads = (vio.fetch_photometry, vio.fetch_source, vio.fetch_infrared, vio.fetch_neighbours)
    for function in (vio.load_epochs, *downloads):
        with pytest.raises(ValueError, match=message):
            function(star)
    assert schema.source_number(np.int64(STAR)) == schema.source_number(f"Gaia DR4 {STAR}") == STAR


def test_the_last_download_is_used(reference, monkeypatch):
    old = reference.iloc[:40].copy()
    old.attrs = reference.attrs
    monkeypatch.setattr(archive, "fetch_epochs", lambda source_id, patience: old)
    monkeypatch.setattr(bulk, "fetch_epochs", lambda source_id, patience: reference)
    assert len(vio.load_epochs(STAR)) == 40

    def busy(source_id, patience):
        raise vio.ArchiveError("The Gaia Archive is too busy.")

    monkeypatch.setattr(archive, "fetch_epochs", busy)
    past = cache.entry("archive", f"{STAR}_xp.parquet")
    os.utime(past, (1e9, 1e9))
    with pytest.warns(UserWarning, match="bulk files instead"):
        vio.load_epochs(STAR, refresh=True)
    assert len(vio.load_epochs(STAR)) == len(reference)


def test_damaged_copies_are_made_again(reference, monkeypatch):
    monkeypatch.setattr(archive, "fetch_epochs", lambda source_id, patience: reference)
    vio.load_epochs(STAR)
    path = cache.entry("archive", f"{STAR}_xp.parquet")
    path.write_bytes(path.read_bytes()[:500])
    with pytest.warns(UserWarning, match="damaged"):
        assert len(vio.load_epochs(STAR)) == len(reference)
    contents = bytearray(path.read_bytes())  # a few wrong bytes, in the middle of the values
    contents[len(contents) // 3 : len(contents) // 3 + 64] = bytes(64)
    path.write_bytes(contents)
    with pytest.warns(UserWarning, match="damaged"):
        pd.testing.assert_frame_equal(vio.load_epochs(STAR), reference)
    table = pd.DataFrame({name: [1.0] for name in archive.SOURCE_COLUMNS})
    monkeypatch.setattr(archive, "tap", lambda query: table)
    vio.fetch_source(STAR)
    path = cache.entry("archive", f"{STAR}_source.json")
    path.write_text('{"ra": ')
    with pytest.warns(UserWarning, match="damaged"):
        assert vio.fetch_source(STAR)["ra"] == 1.0


def test_a_file_in_use_is_replaced_a_moment_later(tmp_path, monkeypatch):
    path, tries, replace = tmp_path / "x", [], os.replace

    def busy(*names):
        tries.append(names)
        if len(tries) < 3:
            raise PermissionError("in use")
        replace(*names)

    monkeypatch.setattr(cache.os, "replace", busy)
    cache.replace(path, lambda temporary: temporary.write_text("new"))
    assert path.read_text() == "new" and len(tries) == 3


def test_a_folder_without_write_access_is_explained(tmp_path, monkeypatch):
    (tmp_path / "file").write_text("")
    monkeypatch.setenv("VARIXP_CACHE", str(tmp_path / "file" / "cache"))
    with pytest.raises(OSError, match="VARIXP_HOME"):
        vio.cache_dir()


def test_a_bulk_server_that_stays_busy_costs_only_the_extra(monkeypatch):
    """Four retries, and then an ArchiveError, which the analysis can do without."""
    adapter = transfer.http().get_adapter("https://server")
    quick = adapter.max_retries.new(backoff_factor=0)
    with busy_server() as (url, asked):
        session = requests.Session()
        session.mount("http://", type(adapter)(max_retries=quick))
        monkeypatch.setattr(bulk, "_http", lambda: session)
        with pytest.raises(archive.ArchiveError, match="answered HTTP 503"):
            bulk._get(url)
    assert len(asked) == 5


def test_a_web_page_is_not_an_empty_table(server):
    """Or the star would have no period from then on, because the cache keeps what it finds."""
    replies, _ = server
    replies.append(Reply(b"\n<html><body><h1>Down for maintenance</h1></body></html>"))
    with pytest.raises(archive.ArchiveError, match="perhaps a notice"):
        vio.fetch_variability(STAR)
    assert not list(vio.cache_dir().rglob(f"*{STAR}*"))


def test_damaged_arrays_are_a_value_error(tmp_path):
    path, rng = tmp_path / "grid.npz", np.random.default_rng(0)
    values = np.round(rng.normal(size=(200, 300)), 2)
    np.savez_compressed(path, values=values)
    np.testing.assert_array_equal(cache.read_arrays(path)["values"], values)
    good = path.read_bytes()
    for start in rng.integers(0, len(good) - 4096, 20):
        path.write_bytes(good[:start] + bytes(4096) + good[start + 4096 :])
        with pytest.raises(ValueError, match=r"grid\.npz is damaged"):
            cache.read_arrays(path)


def test_bulk_files_that_changed(reference, tmp_path, monkeypatch):
    """First a notice in place of the file list, then a file that ESA has replaced."""
    path = "data/region=000/sector_001/F_000_001_001.parquet"
    write(reference, tmp_path / "new.parquet")
    write(reference.assign(source_id=STAR + 5), tmp_path / "old.parquet")
    server = {"list": b"<html>Notice</html>", "file": (tmp_path / "old.parquet").read_bytes()}
    broken = []

    class Session:
        def get(self, url, headers=None, timeout=None):
            if url.endswith("_data_file_sizes.txt"):
                return Reply(server["list"])
            if not broken:
                broken.append(url)
                raise requests.exceptions.ChunkedEncodingError("broken")
            first, last = headers["Range"].removeprefix("bytes=").split("-")
            data = server["file"]
            part = data[int(first) : int(last) + 1] if first else data[-int(last) :]
            return Reply(part, 206, {"Content-Range": f"bytes x/{len(data)}"})

    monkeypatch.setattr(bulk, "_http", Session)
    monkeypatch.setattr(bulk, "FOOTER_BYTES", 20000)
    with pytest.raises(vio.ArchiveError, match="notice"):
        vio.load_epochs(STAR, source="bulk")
    server["list"] = f"./{path}\t1\n".encode()
    assert len(vio.load_epochs(STAR + 5, source="bulk")) == len(reference)
    server["file"] = (tmp_path / "new.parquet").read_bytes()
    assert len(vio.load_epochs(STAR, source="bulk")) == len(reference)


def test_a_bulk_server_that_is_down(monkeypatch):
    class Session:
        def get(self, url, headers=None, timeout=None):
            raise requests.ConnectionError("no route")

    monkeypatch.setattr(bulk, "_http", Session)
    with pytest.raises(vio.ArchiveError, match="internet connection"):
        vio.load_epochs(STAR, source="bulk")


def test_zip_files_with_other_things_inside(reference, tmp_path):
    good = as_text(reference).to_csv(index=False)
    path = tmp_path / "all.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("__MACOSX/._x.csv", b"\x00\x05\x16\xb0")
        z.writestr("plot.png", b"\x89PNG\r\n\x1a\n\x00\xff")
        z.writestr("readme.txt", "hello")
        z.writestr("x.csv", good)
    assert len(vio.read_epochs(path)) == len(reference)
    path.write_bytes(path.read_bytes()[:2000])
    with pytest.raises(ValueError, match="incomplete"):
        vio.read_epochs(path)


def test_downloads_go_on_after_a_break(tmp_path, monkeypatch):
    monkeypatch.setattr(transfer, "WAIT", 0)
    monkeypatch.setattr(transfer, "BLOCK", 64)
    content = bytes(range(256)) * 50
    for ranges, requests_made in ((True, 3), (False, 3)):
        asked, path = [], tmp_path / f"{ranges}"
        with file_server(content, asked, breaks=2, ranges=ranges) as url:
            transfer.download(url, path, "Test")
            transfer.download(url, path, "Test")  # nothing is left to do
        assert path.read_bytes() == content
        assert len(asked) == requests_made + 1
        assert bool(asked[1])  # it asked for the rest only
    monkeypatch.setattr(transfer, "TRIES", 1)
    with pytest.raises(vio.ArchiveError, match="broke off"):
        transfer.download(url, tmp_path / "x", "Test")  # the server is gone


def test_locks(tmp_path):
    path, inside = tmp_path / "lock", []

    def work(k):
        with transfer.one_at_a_time(path), transfer.one_at_a_time(path):  # twice in one thread
            inside.append(k)
            assert len(inside) == 1
            inside.pop()

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(work, range(6)))
