"""Data access: file formats, the cache, both download routes and catalogue lookups."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests
from astropy.table import Table

from varixp import io as vio
from varixp.io import archive, bulk, cache, schema

STAR = 203551385701760
SHOWCASE = Path(__file__).parent / "data" / "showcase.parquet"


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


# ------------------------------------------------------------------------------------ bulk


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
    monkeypatch.setattr(bulk, "fetch_mean_spectrum", lambda source_id: first)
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

    def bulk_copy(source_id):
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
