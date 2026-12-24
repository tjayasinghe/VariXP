"""Every command on the stars that come with VariXP, offline."""

import os
import subprocess
import sys
import warnings
from dataclasses import replace

import matplotlib.pyplot as plt
import pandas as pd
import pytest

import varixp as vx
from varixp import cli

STAR = 203551385701760


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Two names that load the sample stars. Counts the figures that are left open."""
    stars = {"Showcase": "eclipsing binary", "Quiet": "quiet star"}

    def load(name, source="auto", dpac_masks=True):
        return vx.sample(stars[name])

    monkeypatch.setattr(vx, "load", load)
    before = plt.get_fignums()
    yield
    assert plt.get_fignums() == before


def run(capsys, *args):
    code = cli.main([str(a) for a in args])
    said = capsys.readouterr()
    assert code == 0, said.err
    return said.out


def refused(capsys, *args):
    with pytest.raises(SystemExit) as stopped:
        cli.main(list(args))
    assert stopped.value.code == 2
    return capsys.readouterr().err


def test_demo_writes_figure_report_and_tables(capsys, tmp_path):
    said = run(capsys, "demo", "--out", tmp_path, "--format", "svg")
    assert "Colour change supported" in said and "varixp report" in said
    names = {p.name for p in tmp_path.iterdir()}
    assert {f"gaia_dr4_{STAR}.svg", f"gaia_dr4_{STAR}.html", f"gaia_dr4_{STAR}"} <= names
    assert not list(tmp_path.glob("*.gif"))  # it is inside the report
    page = (tmp_path / f"gaia_dr4_{STAR}.html").read_text("utf-8")
    assert "data:image/gif" in page and vx.__version__ in page


def test_info(capsys):
    said = run(capsys, "info", "Showcase")
    for part in ("G = 13.42", "eclipsing binary (2GE-B), 0.2404581 d", "transits", "mas"):
        assert part in said


def test_report_with_a_period_that_is_given(capsys, tmp_path):
    options = ("--period", "0.24045815", "--epoch", "2984.622", "--no-animation")
    said = run(capsys, "report", "Showcase", *options, "--out", tmp_path)
    assert "Colour change supported" in said
    page = (tmp_path / f"gaia_dr4_{STAR}.html").read_text("utf-8")
    assert "2984.622" in page and "data:image/gif" not in page


def test_period_says_whether_it_is_convincing(capsys, tmp_path):
    said = run(capsys, "period", "Showcase", "--out", tmp_path)
    assert "false-alarm probability" in said and "No convincing" not in said
    assert "Gaia DR4 lists 0.2404581 d" in said  # twice the strongest period
    assert said.endswith('varixp report "Showcase"\n')
    said = run(capsys, "period", "Quiet", "--out", tmp_path)
    assert said.startswith("No convincing period") and "varixp report" not in said


def test_period_tells_what_to_type_next(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "_listed_period", lambda star: None)
    said = run(capsys, "period", "Showcase", "--out", tmp_path)
    period = float(said.rsplit("--period ", 1)[1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the period has all the digits it needs
        assert vx.sample().periodic(period).period == period
    slow = replace(vx.sample().periodogram(), best_frequency=1 / 1500)
    monkeypatch.setattr(vx.Source, "periodogram", lambda star: slow)
    said = run(capsys, "period", "Showcase", "--out", tmp_path)
    assert "trend or an outburst" in said and said.endswith('"Showcase" --smooth\n')


def test_line_writes_figure_and_table(capsys, tmp_path):
    said = run(capsys, "line", "Quiet", "--period", "0.7313", "--out", tmp_path)
    assert "H alpha does not change measurably" in said
    assert {p.suffix for p in tmp_path.glob("*_H_alpha.*")} == {".png", ".ecsv"}
    assert cli.main(["line", "Quiet", "--line", "Z omega"]) == 1
    assert "Unknown line 'Z omega'" in capsys.readouterr().err


def test_options_that_exclude_or_need_each_other(capsys):
    assert "not allowed" in refused(capsys, "report", "Quiet", "--period", "1", "--smooth")
    assert "only together" in refused(capsys, "report", "Quiet", "--epoch", "5")
    assert "only together" in refused(capsys, "binary", "Quiet", "--duration", "0.1")
    assert "not allowed" in refused(capsys, "binary", "Q", "--period", "1", "--double-period")
    assert "above zero" in refused(capsys, "report", "Quiet", "--period", "-1")
    assert "'auto' is not a number" in refused(capsys, "report", "Quiet", "--period", "auto")


def test_binary_needs_eclipses_or_a_period(capsys):
    assert cli.main(["binary", "Quiet"]) == 1
    assert "--period" in capsys.readouterr().err


def test_options_before_the_star_are_explained(capsys):
    for wrong in (("--smooth", "WX Cep"), ("--smooth", str(STAR)), ("--period", str(STAR))):
        assert "Put the star first" in refused(capsys, "report", *wrong)
    assert "not above zero" in refused(capsys, "binary", "Quiet", "--period", "-1")
    assert "not above zero" in refused(capsys, "report", "Quiet", "--smooth", "0")


def test_a_mistyped_list_of_stars_is_not_a_star(capsys, tmp_path):
    assert cli.main(["batch", str(tmp_path / "strs.txt"), "--out", str(tmp_path)]) == 1
    assert "strs.txt" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_letters_that_a_log_file_cannot_hold(tmp_path):
    code = "import sys; from varixp.cli import main; sys.exit(main(sys.argv[1:]))"
    options = [str(tmp_path / "no_żα.h5")]
    done = subprocess.run(
        [sys.executable, "-c", code, "calibration", "--set", *options],
        capture_output=True,
        env={**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1252"},
    )
    assert b"No calibration file" in done.stderr and b"charmap" not in done.stderr


def test_batch(capsys, tmp_path, monkeypatch):
    asked = {}

    def batch(stars, out, **options):
        asked.update(stars=stars, out=out, **options)
        return pd.DataFrame({"problem": ["", "no spectra"]})

    monkeypatch.setattr(vx, "batch", batch, raising=False)
    stars = tmp_path / "stars.txt"
    stars.write_text("WX Cep\n")
    said = run(capsys, "batch", stars, "--smooth", "--workers", "2", "--out", tmp_path / "r")
    assert "1 of 2 stars" in said and "summary.csv" in said
    assert asked["stars"] == str(stars) and asked["without_period"] == "smooth"
    assert asked["workers"] == 2 and asked["dpac_masks"] is True
    run(capsys, "batch", "WX Cep", "SS Cyg", "--out", tmp_path / "r")
    assert asked["stars"] == ["WX Cep", "SS Cyg"] and asked["without_period"] is None
