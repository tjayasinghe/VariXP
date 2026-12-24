"""Many stars at once, offline: stars are files, and processes are real where it matters."""

import _thread
import json
import os
import shutil
import threading
import time
import warnings
from importlib import import_module
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import requests
from astropy import units as u
from astropy.table import Table

from varixp import io
from varixp.samples import FOLDER
from varixp.source import Analysis, Source

module = import_module("varixp.batches")
batch = module.batch

SHOWCASE = FOLDER / "eclipsing_binary_spectra.parquet"
QUIET = FOLDER / "quiet_star_spectra.parquet"
LOCAL = {"calibration": FOLDER / "calibration.h5"}
STAR, CALM = 203551385701760, 288832256435328
BIG = 6275814115655025025  # odd, so a float cannot hold it


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    def refuse(*_, **__):
        raise AssertionError("a test asked the internet")

    monkeypatch.setattr(requests.Session, "request", refuse)
    monkeypatch.setenv("VARIXP_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def quick(monkeypatch):
    """Stars given as numbers, with an analysis that takes no time. Returns the stars it did."""
    done = []

    def measure(job, folder, row, notes, lost):
        done.append(job["source_id"])
        folder.mkdir(parents=True, exist_ok=True)
        row.update(transits=40, gain=0.5)

    monkeypatch.setattr(module, "_measure", measure)
    return done


def numbers(entries):
    return [entry["star"] for entry in module.read_stars(entries)]


# ------------------------------------------------------------------------------------ real stars


def test_two_real_stars_in_two_processes(tmp_path):
    """The whole way: a table of files with one period, two new Pythons and a summary."""
    stars = pd.DataFrame({"name": [str(SHOWCASE), str(QUIET)], "period": [0.24045815, None]})
    table = batch(stars, tmp_path, workers=2, **LOCAL)
    assert table["problem"].tolist() == ["", ""]
    assert table["source_id"].tolist() == [STAR, CALM]  # the order given
    binary, quiet = table.iloc[0], table.iloc[1]

    assert binary["colour_change"] and binary["p_value"] == 0.01 and binary["gain"] > 0.2
    assert binary["pattern"] == "periodic" and binary["period"] == 0.24045815
    assert binary["transits"] + binary["rejected"] == 78 and binary["visits"] == 35
    assert binary["amplitude_blue"] == pytest.approx(0.63, abs=0.05)
    assert binary["amplitude_red"] == pytest.approx(0.42, abs=0.04)

    assert quiet["pattern"] == "" and pd.isna(quiet["colour_change"])
    assert "No period is known" in quiet["warnings"]
    assert quiet["amplitude_blue"] < 4 * quiet["error_blue"] < 0.05  # only noise

    curve = Table.read(tmp_path / f"gaia_dr4_{STAR}" / "lightcurve.ecsv")
    assert {"time", "phase", "flux", "flux_error", "used"} <= set(curve.colnames)
    assert np.sum(curve["used"]) == 2 * binary["transits"]
    assert (tmp_path / f"gaia_dr4_{CALM}" / "lightcurve.ecsv").is_file()

    written = pd.read_csv(tmp_path / "summary.csv")
    assert written["source_id"].tolist() == [STAR, CALM]
    assert list(written.columns) == list(table.columns)


def test_smooth_change_in_this_process(tmp_path):
    table = batch([QUIET], tmp_path, without_period="smooth", workers=1, **LOCAL)
    assert table["problem"][0] == ""
    assert table["pattern"][0] == "smooth"
    assert not table["colour_change"][0]


def test_figures_are_drawn_and_those_of_the_user_stay_open(tmp_path):
    mine = plt.figure()
    stars = pd.DataFrame({"name": [str(SHOWCASE), str(QUIET)], "period": [0.24045815, None]})
    batch(stars, tmp_path, workers=1, figures=True, **LOCAL)
    folder = tmp_path / f"gaia_dr4_{STAR}"
    assert (folder / "dashboard.png").stat().st_size > 1e5
    assert "Colour change supported" in (folder / "report.html").read_text("utf-8")
    assert (tmp_path / f"gaia_dr4_{CALM}" / "lightcurve.png").is_file()
    assert plt.get_fignums() == [mine.number]
    plt.close(mine)


def test_too_few_transits_for_a_fit_still_make_a_light_curve(tmp_path):
    pd.read_parquet(SHOWCASE).head(4).to_parquet(tmp_path / "short.parquet")
    stars = pd.DataFrame({"name": [str(tmp_path / "short.parquet")], "period": [0.24045815]})
    table = batch(stars, tmp_path / "out", workers=1, **LOCAL)
    assert "only 4 usable transits" in table["problem"][0]
    assert (table["transits"][0], table["visits"][0], table["rejected"][0]) == (4, 3, 0)
    curve = Table.read(tmp_path / "out" / f"gaia_dr4_{STAR}" / "lightcurve.ecsv")
    assert len(curve) == 8


def test_two_stars_for_binaries_and_one_for_the_others(monkeypatch, tmp_path):
    """Which fit each star gets, with the fits themselves replaced."""
    eclipses = {
        "kind": "eclipsing binary", "period": 0.24045815, "reference_time": 2984.62216,
        "primary_phase": 0.0, "primary_duration": 0.2,
        "secondary_phase": 0.5, "secondary_duration": 0.2,
    }  # fmt: skip
    label = {"kind": "classifier result", "class": "SYST", "period": None}
    known = {STAR: [eclipses, label], CALM: [label]}
    asked = []

    def opened(source_id, settings, n, lost):
        path = SHOWCASE if source_id == STAR else QUIET
        star = Source(io.read_epochs(path), use_archive=False, **settings["load"])
        star.variability = known[source_id]
        star.summary = {"phot_g_mean_mag": 13.4, "bp_rp": np.nan}
        return star, {"J": [11.0, 0.02]}

    def result(names):
        def fit(self, **options):
            asked.append(options)
            return SimpleNamespace(
                summary={n: (k + 2.0, k + 1.0, k + 3.0) for k, n in enumerate(names)},
                warnings=["Take care."],
            )

        return fit

    monkeypatch.setattr(module, "_open", opened)
    monkeypatch.setattr(module, "_set_up", lambda jobs: "No map today.")
    monkeypatch.setattr(Source, "parameters", result(("teff", "a0")))
    monkeypatch.setattr(Analysis, "binary_parameters", result(("teff1", "teff2", "a0")))
    options = {"workers": 1, "binary": True, "calibration": str(LOCAL["calibration"])}
    table = batch([STAR, CALM], tmp_path / "a", parameters=True, **options)
    pair, single = table.iloc[0], table.iloc[1]
    assert (pair["class"], single["class"]) == ("eclipsing binary", "SYST")
    assert pair["pattern"] == "eclipses" and pair["g_mag"] == 13.4 and pd.isna(pair["bp_rp"])
    assert pair["period"] == 0.24045815
    assert (pair["teff2"], pair["teff2_low"], pair["teff2_high"]) == (3, 2, 4)
    assert pd.isna(pair["teff"]) and pd.isna(single["teff1"])
    assert (single["teff"], single["a0"]) == (2, 3)
    assert pd.isna(single["radius"])  # no parallax
    assert all("Take care." in text and "No map today." in text for text in table["warnings"])
    assert asked == [{"infrared": {"J": [11.0, 0.02]}, "extinction": None}] * 2

    table = batch([CALM], tmp_path / "b", **options)
    assert "teff" not in table and "teff1" in table
    assert "needs the eclipses" in table["warnings"][0]


# ------------------------------------------------------------------------------ keeping results


def test_finished_stars_are_not_done_again(quick, tmp_path):
    batch([STAR, CALM], tmp_path, workers=1, **LOCAL)
    assert quick == [STAR, CALM]
    again = batch([BIG, STAR, CALM], tmp_path, workers=1, **LOCAL)
    assert quick[2:] == [BIG]
    assert again["source_id"].tolist() == [BIG, STAR, CALM]
    assert again["gain"].tolist() == [0.5] * 3
    batch([STAR], tmp_path, workers=1, dpac_masks=False, **LOCAL)
    batch([STAR], tmp_path, workers=1, dpac_masks=False, **LOCAL)
    assert quick[3:] == [STAR]  # other settings, once
    batch([STAR], tmp_path, workers=1, dpac_masks=False, refresh=True, **LOCAL)
    stars = pd.DataFrame({"source_id": [STAR], "period": [0.24]})
    batch(stars, tmp_path, workers=1, dpac_masks=False, **LOCAL)
    assert quick[4:] == [STAR, STAR]


def test_a_changed_file_is_done_again(quick, tmp_path):
    copy = tmp_path / "star.parquet"
    copy.write_bytes(QUIET.read_bytes())
    for _ in range(2):
        batch([copy], tmp_path / "out", workers=1, **LOCAL)
    assert quick == [CALM]
    os.utime(copy, (0, 0))
    batch([copy], tmp_path / "out", workers=1, **LOCAL)
    assert quick == [CALM, CALM]


@pytest.mark.parametrize("name", ["calibration", "source"])
def test_results_from_a_file_that_was_replaced_are_not_used(quick, tmp_path, name):
    copy = tmp_path / "copy"
    shutil.copy(LOCAL["calibration"], copy)  # what it holds does not matter here
    options = LOCAL | {name: copy}
    for _ in range(2):
        batch([STAR], tmp_path / "out", workers=1, **options)
    assert quick == [STAR]
    os.utime(copy, (0, 0))
    batch([STAR], tmp_path / "out", workers=1, **options)
    assert quick == [STAR, STAR]


@pytest.mark.parametrize("text", ['{"settings": ', "[]", "null", "{}"])
def test_a_damaged_result_is_done_again(quick, tmp_path, text):
    batch([STAR], tmp_path, workers=1, **LOCAL)
    (tmp_path / f"gaia_dr4_{STAR}" / "result.json").write_text(text)
    batch([STAR], tmp_path, workers=1, **LOCAL)
    assert quick == [STAR, STAR]


@pytest.mark.parametrize(
    ("error", "words"),
    [
        (KeyError("Gaia has no spectra."), "Gaia has no spectra."),
        (io.ArchiveError("It is too busy."), "It is too busy."),
        (requests.ConnectionError("HTTPSConnectionPool(...)"), "Check the connection"),
        (TypeError("a bug"), "TypeError: a bug. Please report"),
        (KeyError("bp_flux"), "KeyError: bp_flux. Please report"),
        (TimeoutError(), "failed with TimeoutError. Please report"),  # says nothing itself
        (MemoryError(), "Use fewer workers"),
    ],
)
def test_one_failure_stops_nothing_and_is_tried_again(monkeypatch, tmp_path, error, words):
    done, broken = [], True

    def measure(job, folder, row, notes, lost):
        done.append(job["source_id"])
        folder.mkdir(parents=True, exist_ok=True)
        row["transits"] = 40
        if job["source_id"] == CALM and broken:
            raise error

    monkeypatch.setattr(module, "_measure", measure)
    table = batch([STAR, CALM, BIG], tmp_path, workers=1, **LOCAL)
    assert [bool(text) for text in table["problem"]] == [False, True, False]
    assert words in table["problem"][1]
    assert table["transits"].tolist() == [40] * 3  # what was known before the failure stays
    broken = False
    table = batch([STAR, CALM, BIG], tmp_path, workers=1, **LOCAL)
    assert done == [STAR, CALM, BIG, CALM]
    assert set(table["problem"]) == {""}


def test_ctrl_c_keeps_what_is_done(monkeypatch, quick, tmp_path, capsys):
    ordinary = module._measure

    def interrupted(job, *rest):
        if job["source_id"] == CALM:
            raise KeyboardInterrupt
        ordinary(job, *rest)

    monkeypatch.setattr(module, "_measure", interrupted)
    with pytest.raises(KeyboardInterrupt):
        batch([STAR, CALM, BIG], tmp_path, workers=1, **LOCAL)
    assert "1 of 3 stars done" in capsys.readouterr().err
    assert pd.read_csv(tmp_path / "summary.csv")["source_id"].tolist() == [STAR]
    monkeypatch.setattr(module, "_measure", ordinary)
    assert len(batch([STAR, CALM, BIG], tmp_path, workers=1, **LOCAL)) == 3
    assert quick == [STAR, CALM, BIG]


def test_a_stopped_refresh_does_not_go_back_to_old_results(monkeypatch, quick, tmp_path, capsys):
    stars = [STAR, CALM, BIG]
    batch(stars, tmp_path, workers=1, **LOCAL)
    ordinary = module._measure

    def interrupted(job, *rest):
        if job["source_id"] == CALM:
            raise KeyboardInterrupt
        ordinary(job, *rest)

    monkeypatch.setattr(module, "_measure", interrupted)
    with pytest.raises(KeyboardInterrupt):
        batch(stars, tmp_path, workers=1, refresh=True, **LOCAL)
    assert "without refresh" in capsys.readouterr().err
    monkeypatch.setattr(module, "_measure", ordinary)
    batch(stars, tmp_path, workers=1, **LOCAL)
    assert quick[3:] == [STAR, CALM, BIG]  # each once more, BIG too


def test_summary_that_is_open_elsewhere_does_not_lose_the_table(monkeypatch, quick, tmp_path):
    def locked(path, write):
        if path.name == "summary.csv":
            raise PermissionError("in use")
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path)

    monkeypatch.setattr("varixp.io.cache.replace", locked)
    assert len(batch([STAR], tmp_path, workers=1, **LOCAL)) == 1


# ------------------------------------------------------------------------------------ processes


def fake_process(monkeypatch, body):
    """Replace the other Python by a tiny one. Returns the list of those that were made."""
    made = []

    class Fake(module._Process):
        COMMAND = f"import json, sys, time\n{body}"

        def __init__(self):
            super().__init__()
            made.append(self)

    monkeypatch.setattr(module, "_Process", Fake)
    return made


def test_processes_work_at_the_same_time(monkeypatch, tmp_path):
    """Each star waits until the other has begun, so one after the other would never end well."""
    body = f"""
from pathlib import Path
for line in sys.stdin:
    star = json.loads(line)["source_id"]
    Path({str(tmp_path)!r}, f"{{star}}.begun").touch()
    end = time.time() + 20
    while len(list(Path({str(tmp_path)!r}).glob("*.begun"))) < 2 and time.time() < end:
        time.sleep(0.01)
    seen = len(list(Path({str(tmp_path)!r}).glob("*.begun")))
    print(json.dumps({{"transits": seen, "seconds": star % 1000}}), flush=True)
"""
    made = fake_process(monkeypatch, body)
    table = batch([STAR, CALM], tmp_path / "out", workers=8, **LOCAL)
    assert len(made) == 2  # no more than there are stars
    assert table["transits"].tolist() == [2, 2]
    assert table["seconds"].tolist() == [STAR % 1000, CALM % 1000]  # to the right rows


def test_a_process_that_dies_costs_one_star(monkeypatch, tmp_path):
    body = f"""
for line in sys.stdin:
    if json.loads(line)["source_id"] == {CALM}:
        sys.exit(3)
    print(json.dumps({{"transits": 7}}), flush=True)
"""
    fake_process(monkeypatch, body)
    table = batch([CALM, STAR, BIG, STAR + 1], tmp_path, workers=2, **LOCAL)
    assert table["transits"].fillna(0).tolist() == [0, 7, 7, 7]
    assert "exit code 3" in table["problem"][0] and "fewer workers" in table["problem"][0]


def test_a_process_that_talks_nonsense_does_not_stop_the_run(monkeypatch, tmp_path):
    fake_process(monkeypatch, "for line in sys.stdin: print('hello', flush=True)")
    table = batch([CALM, STAR, BIG], tmp_path, workers=2, **LOCAL)
    assert all(table["problem"])
    monkeypatch.setattr(module.sys, "executable", str(tmp_path / "no_python"))
    table = batch([CALM, STAR, BIG], tmp_path, workers=2, **LOCAL)
    assert all(table["problem"])


def test_processes_use_one_thread_and_may_print(monkeypatch, tmp_path):
    """The real other end, but with an analysis that takes no time and prints to its output."""
    body = """
import os, types
from importlib import import_module
sys.path[:] = json.loads(sys.argv[1])
for name in ("varixp.export", "varixp.source"):  # slow to import, and not needed here
    sys.modules[name] = types.ModuleType(name)

def analyse(job):
    print("hello")
    os.write(1, b"hello\\n")
    names = {"transits": "OMP_NUM_THREADS", "visits": "OPENBLAS_NUM_THREADS"}
    return {column: int(os.environ[name]) for column, name in names.items()}

batch = import_module("varixp.batches")
batch._analyse = analyse
batch._serve()
"""
    fake_process(monkeypatch, body)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(name, "5")
    table = batch([STAR, CALM, BIG], tmp_path, workers=2, **LOCAL)
    assert table["problem"].tolist() == [""] * 3
    assert table["transits"].tolist() == table["visits"].tolist() == [1] * 3


def test_ctrl_c_stops_the_processes_at_once(monkeypatch, tmp_path):
    made, pressed = fake_process(monkeypatch, "time.sleep(60)"), []

    def press():
        while sum(process.process is not None for process in made) < 2:
            time.sleep(0.01)
        pressed.append(time.monotonic())
        _thread.interrupt_main()

    threading.Thread(target=press, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        batch([STAR, CALM, BIG], tmp_path, workers=2, **LOCAL)
    assert time.monotonic() - pressed[0] < 10
    assert len(made) == 2
    for process in made:
        assert process.process.wait(10) != 0


def test_a_process_that_starts_during_ctrl_c_is_stopped_too():
    class Late(module._Process):
        COMMAND = "import time; time.sleep(5)"

        def _start(self):
            started = super()._start()
            self.stop()  # by the main thread, which cannot see the new process yet
            return started

    process = Late()
    assert process.analyse({"source_id": STAR})["problem"]
    assert process.process.wait(10) != 0


# ------------------------------------------------------------------------------- the Gaia Archive


def test_archive_is_asked_politely(monkeypatch):
    """Never more requests at a time than allowed. What cannot be had is told from what is not."""
    lock, now, most = threading.Lock(), 0, 0

    def answer(value, requests=1):
        def fetch(source_id):
            nonlocal now, most
            with lock:
                now += requests
                most = max(most, now)
            time.sleep(0.03)
            with lock:
                now -= requests
            if isinstance(value, Exception):
                raise value
            return value

        return fetch

    busy = io.ArchiveError("It is too busy.")
    monkeypatch.setattr(io, "fetch_variability", answer([]))
    monkeypatch.setattr(io, "fetch_source", answer(busy))
    monkeypatch.setattr(io, "fetch_neighbours", answer([{"source_id": 1}]))
    monkeypatch.setattr(io, "fetch_photometry", answer(KeyError("none")))
    monkeypatch.setattr(io, "fetch_mean_spectrum", answer("table"))
    monkeypatch.setattr(io, "fetch_infrared", answer({"J": [9, 0.1]}, requests=2))
    monkeypatch.setattr(io, "fetch_esa_parameters", answer({}))
    settings = {"fit": True, "parameters": True, "binary": False, "figures": True, "period": None}
    lost = []
    found = module._ask_archive(STAR, settings, 3, lost)
    assert 2 <= most <= 3
    assert found["summary"] == {} and found["photometry"] is None
    assert found["infrared"] == {"J": [9, 0.1]}
    assert found["neighbours"] == []  # nobody can look around a star without a position
    assert lost == [
        "Continuing without the catalogue summary. It is too busy.",
        "Continuing without the check for close neighbours. It is too busy.",
    ]
    monkeypatch.setattr(io, "fetch_source", answer({"ra": 1.0}))
    for most_requests in (1, 3):  # with one at a time, nothing may wait for a request behind it
        found = module._ask_archive(STAR, settings, most_requests, [])
        assert found["neighbours"] == [{"source_id": 1}]

    monkeypatch.setattr(io, "fetch_variability", answer(busy))
    with pytest.raises(io.ArchiveError):  # or the star would pass for one without a period
        module._ask_archive(STAR, settings, 3, [])
    assert module._ask_archive(STAR, settings | {"period": 0.3}, 3, [])["variability"] == []


@pytest.mark.parametrize(("parameters", "each"), [(False, 1), (True, 2)])
def test_many_workers_do_not_ask_more_than_the_archive_can_bear(
    monkeypatch, tmp_path, parameters, each
):
    """``each`` is the fewest requests that a star makes at a time: 2MASS and WISE are two."""
    asked = []

    def analyse_all(jobs, workers):
        asked.append((workers, jobs[0]["requests"]))
        yield from ((k, {}) for k in range(len(jobs)))

    monkeypatch.setattr(module, "_analyse_all", analyse_all)
    monkeypatch.setattr(module, "_set_up", lambda jobs: None)
    for n in (1, 2, 3, 5, 6, 7, 40):
        batch(range(STAR, STAR + 40), tmp_path, workers=n, parameters=parameters, **LOCAL)
    assert max(workers * max(requests, each) for workers, requests in asked) == 12
    assert [workers for workers, _ in asked[:5]] == [1, 2, 3, 5, 6]


def test_result_with_missing_parts_is_tried_again(monkeypatch, tmp_path):
    done = []

    def measure(job, folder, row, notes, lost):
        done.append(job["requests"])
        lost.append("Continuing without G photometry.")

    monkeypatch.setattr(module, "_measure", measure)
    for _ in range(2):
        table = batch([STAR], tmp_path, workers=1, **LOCAL)
        assert table["warnings"][0] == "Continuing without G photometry."
        assert table["problem"][0] == ""
    assert done == [4, 4]


def test_missing_dust_map_is_noticed_once_before_the_start(monkeypatch):
    monkeypatch.setattr("varixp.sed.atmospheres.fetch_grid", lambda: None)
    monkeypatch.setattr("varixp.sed.response.response", lambda: None)
    star, file = ({"settings": {"file": f}} for f in (None, ["star.parquet", 1, 1]))
    assert "could not be set up" in module._set_up([file, star])
    assert module._set_up([file]) is None

    def fail():
        raise requests.ConnectionError("HTTPSConnectionPool(...)")

    monkeypatch.setattr("varixp.sed.atmospheres.fetch_grid", fail)
    with pytest.raises(OSError, match=r"no model atmospheres yet.*Check the connection"):
        module._set_up([star])


# ------------------------------------------------------------------------------ the list of stars


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_text_file(tmp_path, encoding):
    path = tmp_path / "stars.txt"
    lines = ["# my stars", "WX Cep", "", f"Gaia DR4 {BIG}  # a comment", "337.8158, 63.5227"]
    path.write_text("\n".join(lines), encoding)
    assert numbers(path) == ["WX Cep", f"Gaia DR4 {BIG}", "337.8158, 63.5227"]


@pytest.mark.parametrize("comma", [",", ";", "\t"])
def test_table_file_keeps_every_digit(quick, tmp_path, comma):
    path = tmp_path / "stars.csv"
    rows = f"# Mine\nSource_ID,name,Period,ra\n{BIG},My star,0.25,1.5\n{STAR},,,\n,,,\n"
    path.write_text(rows.replace(",", comma), "utf-8-sig")
    first, second = module.read_stars(path)
    assert (first["star"], first["input"], first["period"]) == (str(BIG), "My star", 0.25)
    assert (second["star"], second["input"], second["period"]) == (str(STAR), str(STAR), None)
    table = batch(path, tmp_path / "out", workers=1, **LOCAL)
    assert table["source_id"].tolist() == [BIG, STAR]
    assert table["input"].tolist() == ["My star", str(STAR)]
    assert f"My star,{BIG}," in (tmp_path / "out" / "summary.csv").read_text("utf-8")
    saved = json.loads((tmp_path / "out" / f"gaia_dr4_{BIG}" / "result.json").read_text("utf-8"))
    assert saved["settings"]["period"] == 0.25


def test_stars_with_the_same_label_are_not_mixed_up(quick, tmp_path):
    """Such as members of one cluster. Without a valid number, they still have a row each."""
    stars = pd.DataFrame({"source_id": [BIG, STAR, -1, 0], "name": "NGC 188"})
    table = batch(stars, tmp_path, workers=1, **LOCAL)
    assert table["source_id"].tolist() == [BIG, STAR, -1, -1]
    assert quick == [BIG, STAR]


def test_empty_cells_of_other_programs(tmp_path):
    rows = [f"{BIG},nan,NaN,null", f"{STAR},--,0.25,None"]
    (tmp_path / "stars.csv").write_text("\n".join(["source_id,name,period,epoch", *rows]))
    first, second = module.read_stars(tmp_path / "stars.csv")
    assert (first["input"], first["period"], first["epoch"]) == (str(BIG), None, None)
    assert (second["input"], second["period"], second["epoch"]) == (str(STAR), 0.25, None)


def test_astropy_table_with_units_bytes_and_arrays():
    """As read from a FITS file."""
    table = Table({"Name": [b"WX Cep"], "Period": [6.0] * u.hour, "flux": [[1.0, 2.0]]})
    assert list(module._to_frame(table)) == ["Name", "Period"]  # astropy 6 refuses arrays
    (entry,) = module.read_stars(table)
    assert (entry["star"], entry["period"]) == ("WX Cep", 0.25)
    assert table["Name"].dtype.kind == "S"  # the user's table is as it was
    frame = pd.DataFrame({"source_id": [BIG], "flux": [np.arange(3)]})
    assert module.read_stars(frame)[0]["star"] == BIG


def test_tables_in_memory_and_ecsv(tmp_path):
    table = Table({"source_id": [BIG, STAR], "period": [0.25, np.nan]})
    table.write(tmp_path / "stars.ecsv")
    gaps = pd.DataFrame({"source_id": pd.array([BIG, STAR, None], "Int64"), "name": ["", "", "A"]})
    for stars in (table, tmp_path / "stars.ecsv", gaps.assign(period=[0.25, None, None])):
        entries = module.read_stars(stars)
        assert [e["star"] for e in entries[:2]] == [BIG, STAR]
        assert [e["period"] for e in entries[:2]] == [0.25, None]
    assert entries[2]["star"] == "A"


def test_a_comma_too_many_does_not_shift_the_columns(tmp_path):
    (tmp_path / "stars.csv").write_text(f"source_id,name\n{BIG},One,\n{STAR},Two,\n")
    with warnings.catch_warnings():  # newer versions of pandas warn
        warnings.simplefilter("ignore", pd.errors.ParserWarning)
        entries = module.read_stars(tmp_path / "stars.csv")
    assert [(e["star"], e["input"]) for e in entries] == [(str(BIG), "One"), (str(STAR), "Two")]


def test_numbers_that_lost_digits_are_refused(quick, tmp_path):
    stars = [f"{BIG:.14E}", "6,27581E+18", "203551385701760.0", float(BIG), STAR]
    table = batch(stars, tmp_path, workers=1, **LOCAL)
    assert quick == [STAR]
    assert table["source_id"].tolist() == [-1, -1, -1, -1, STAR]
    assert all("digits" in text for text in table["problem"][:4])
    assert pd.read_csv(tmp_path / "summary.csv")["source_id"].tolist() == [-1, -1, -1, -1, STAR]


def test_impossible_numbers_do_not_cost_the_table(quick, tmp_path):
    table = batch([-5, 0, "99999999999999999999", STAR], tmp_path, workers=1, **LOCAL)
    assert quick == [STAR]
    assert table["source_id"].tolist() == [-1, -1, -1, STAR]
    assert all("is not a Gaia DR4 source_id" in text for text in table["problem"][:3])


def test_positions_have_readable_labels():
    ra, dec = np.array([337.8158]), np.array([63.5227])
    for stars in (list(zip(ra, dec, strict=True)), np.column_stack([ra, dec])):
        assert module.read_stars(stars)[0]["input"] == "337.8158 63.5227"


def test_a_star_with_two_names_is_done_once(monkeypatch, quick, tmp_path, capsys):
    """The second mention finishes first here, but the first one gives the place and the name."""

    def resolve(star):
        time.sleep(0.2 if star == "WX Cep" else 0)
        if star == "Nobody":
            raise KeyError("SIMBAD does not know it.")
        return BIG if star == "WX Cep" else int(star)

    monkeypatch.setattr("varixp.io.names.resolve", resolve)
    stars = ["WX Cep", str(STAR), "Nobody", BIG, STAR, "Nobody"]
    table = batch(stars, tmp_path, workers=1, **LOCAL)
    assert table["input"].tolist() == ["WX Cep", str(STAR), "Nobody"]
    assert sorted(quick) == sorted([BIG, STAR])
    assert table["problem"][2] == "SIMBAD does not know it."
    assert "given more than once" in capsys.readouterr().err


def test_a_file_must_hold_one_star(tmp_path):
    both = pd.concat([pd.read_parquet(SHOWCASE), pd.read_parquet(QUIET)])
    both.to_parquet(tmp_path / "both.parquet")
    table = batch(tmp_path / "both.parquet", tmp_path / "out", workers=1, **LOCAL)
    assert "holds 2 stars" in table["problem"][0]


def test_mistakes_are_told_before_the_start(tmp_path):
    with pytest.raises(FileNotFoundError, match="a list such as"):
        batch("WX Cep", tmp_path, **LOCAL)
    with pytest.raises(ValueError, match="empty"):
        batch([], tmp_path, **LOCAL)
    with pytest.raises(TypeError, match=rf"also for one star: \[{STAR}\]"):
        batch(STAR, tmp_path, **LOCAL)
    (tmp_path / "excel.csv").write_text("name\nHäder 1\n", "cp1252")
    with pytest.raises(ValueError, match="UTF-8"):
        batch(tmp_path / "excel.csv", tmp_path, **LOCAL)
    (tmp_path / "spaces.txt").write_text(f"source_id period\n{STAR} 0.24\n")
    with pytest.raises(ValueError, match="Use commas"):
        batch(tmp_path / "spaces.txt", tmp_path, **LOCAL)
    (tmp_path / "stars.csv").write_text("id,ra\n1,2\n")
    with pytest.raises(ValueError, match=r"`source_id` or `name`\. It has: id, ra"):
        batch(tmp_path / "stars.csv", tmp_path, **LOCAL)
    for period, words in (("long", "not a num"), ("inf", "not a num"), ("-1", "must be positive")):
        stars = pd.DataFrame({"name": ["WX Cep"], "period": [period]})
        with pytest.raises(ValueError, match=words):
            batch(stars, tmp_path, **LOCAL)
    with pytest.raises(FileNotFoundError, match="calibration"):
        batch([STAR], tmp_path, calibration=tmp_path / "none.h5")
    with pytest.raises(TypeError, match="sauce"):
        batch([STAR], tmp_path, sauce="bulk", **LOCAL)
    with pytest.raises(ValueError, match="needs the fit"):
        batch([STAR], tmp_path, fit=False, binary=True, **LOCAL)
    with pytest.raises(ValueError, match="without_period"):
        batch([STAR], tmp_path, without_period="spline", **LOCAL)
