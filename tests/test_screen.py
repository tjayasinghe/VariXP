"""One score per star, without a period."""

import os
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from astropy.coordinates import SkyCoord

import varixp as vx
from varixp import batches, cli, screens
from varixp.io import ArchiveError, archive, bulk, cache, names
from varixp.model.reduction import reduce_transits
from varixp.products import signs as module
from varixp.products.limits import unit_slope
from varixp.samples import FOLDER

QUIET, BINARY = 288832256435328, 203551385701760
LOOK = "varixp.io.archive.look_up"


@pytest.fixture(scope="module")
def reduced():
    star = vx.sample("quiet star")
    return reduce_transits(star.spectra, star.steady, [2])


@pytest.fixture
def table():
    """Raw spectra of the two samples and of a copy of the quiet star, in the order of a block."""
    frames = [
        pq.read_table(FOLDER / f"{name}_spectra.parquet").to_pandas()
        for name in ("eclipsing_binary", "quiet_star")
    ]
    copy = frames[1].assign(source_id=QUIET + 7)
    return pa.Table.from_pandas(pd.concat([*frames, copy], ignore_index=True), preserve_index=False)


@pytest.fixture(autouse=True)
def alone(monkeypatch, tmp_path):
    """Two stars at a time in this process, a new cache, and an Archive without neighbours."""
    monkeypatch.setenv("VARIXP_CALIBRATION", str(FOLDER / "calibration.h5"))
    monkeypatch.setenv("VARIXP_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(screens, "CHUNK", 2)
    asked = []

    def look_up(ids):
        asked.append(list(ids))
        row = {"ra": 1.0, "dec": 2.0, "g_mag": 13.4, "class": "ECL", "neighbours": []}
        rows = {int(i): row for i in ids}
        return pd.DataFrame.from_dict(rows, orient="index")

    monkeypatch.setattr(LOOK, look_up)
    return asked


def greyer(reduced, factor):
    """The same transits, brighter by a factor at all wavelengths."""
    b = {k: v * factor[:, None] for k, v in reduced.b.items()}
    return replace(reduced, b=b, yy=reduced.yy * factor**2)


# -------------------------------------------------------------------------------- the signs


def test_colour_is_measured_as_blue_against_red(reduced):
    before, colour, error = module.colour_series(reduced)
    after, moved, _ = module.colour_series(reduced.tinted(unit_slope(), np.full(len(before), 0.1)))
    assert np.allclose(moved - colour, 0.1, atol=0.012)  # relative to the colour of the transit
    assert np.allclose(after / before, 1, atol=0.03)
    assert 0 < np.median(error) < 0.02


def test_each_sign_answers_to_its_own_kind_of_change(reduced):
    t, base = reduced.time, module.measure(reduced)
    fast = module.measure(reduced.tinted(unit_slope(), 0.05 * np.sin(2 * np.pi * t / 1.7321)))
    slow = module.measure(reduced.tinted(unit_slope(), 0.05 * np.sin(2 * np.pi * t / 1500)))
    assert min(fast.scatter, slow.scatter) > base.scatter + 0.5
    assert fast.visits > base.visits + 1 and slow.drift > max(base.drift, fast.drift) + 1
    assert base.brightness == fast.brightness == 1.0  # its brightness never changes by 2%
    assert fast.colour_scatter == pytest.approx(0.05, abs=0.025)
    assert (base.n_transits, base.n_ghosts) == (len(t), 0)


def test_grey_eclipses_are_no_change_of_colour(reduced):
    wave = np.sin(2 * np.pi * reduced.time / 1.7321)
    grey = greyer(reduced, 1 + 0.2 * wave)
    assert module.measure(grey).brightness > 0.01
    assert module.measure(grey.tinted(unit_slope(), 0.05 * wave)).brightness < 1e-4
    assert module.measure(grey).brightness_range == pytest.approx(0.43, abs=0.06)


def test_one_strange_visit_does_not_link_colour_and_brightness(reduced):
    odd = np.zeros(len(reduced.time))
    odd[10] = 1.0
    strange = greyer(reduced, 1 + odd).tinted(unit_slope(), 0.5 * odd)
    assert module.measure(strange).brightness == 1.0


def test_ghosts_are_left_out(reduced):
    """Some transits of bright stars are a hundred times too faint, and hold another object."""
    factor = np.ones(len(reduced.time))
    factor[[3, 30]] = 0.01
    ghosts = module.measure(greyer(reduced, factor))
    clean = module.measure(reduced.subset(factor == 1))
    assert ghosts.n_ghosts == 2 and clean.n_ghosts == 0
    assert ghosts.scatter == pytest.approx(clean.scatter)


def test_too_few_transits_have_no_score(reduced):
    few = np.arange(len(reduced.time)) < module.FEWEST_TRANSITS - 1
    assert module.measure(reduced.subset(few)) is None


def test_scores_count_constant_stars(reduced):
    """The table gives back the shares that it was made from, and goes on falling beyond them."""
    tail = module.constant_stars()["chance"]
    n = len(tail["share"])
    sums = np.zeros((3, n))
    sums[1] = tail["total"]
    assert np.allclose(module.share_of_constant_stars(sums), tail["share"])
    far = module.share_of_constant_stars(np.array([[8.0, 12.0, 30.0], [0.0] * 3, [-5.0] * 3]))
    assert tail["share"][-1] > far[0] > far[1] > far[2] > 0
    signs = module.measure(reduced)
    value, clear = module.score(signs, 13.7, 0.83)
    assert 0 <= value < 1.5 and clear == []
    sure, clear = module.score(replace(signs, brightness=5e-6), 13.7, 0.83)
    assert sure == pytest.approx(5, abs=0.01) and clear == ["brightness"]  # doubled: two tests
    assert module.score(replace(signs, brightness=0.0), 13.7, 0.83)[0] == pytest.approx(
        14.7, abs=0.1
    )
    assert "scatter" in module.score(replace(signs, scatter=signs.scatter + 2), 13.7, 0.83)[1]


@pytest.mark.parametrize("name", module.COMPARED)
def test_signs_are_judged_by_brightness_and_colour(name):
    table = module.constant_stars()
    by_g = table["g_mag"]
    middle = np.array(by_g[name][1])
    middle += np.interp(0.9, table["bp_rp"]["at"], table["bp_rp"][name][1]) * 0
    sigma = module.in_sigma(name, middle, np.array(by_g["at"]), 0.9)
    assert np.all(np.abs(sigma) < 0.5)
    assert module.in_sigma(name, 9.0, 15.0, 0.9) > 3 > -3 > module.in_sigma(name, -9.0, 15.0, 0.9)


# ------------------------------------------------------------------------------ the function


def check(found):
    """The binary changes colour, the quiet star and its copy do not."""
    rows = found.table.set_index("source_id")
    assert set(rows.index) == {BINARY, QUIET, QUIET + 7}
    assert rows.index[0] == BINARY
    assert rows.at[QUIET, "score"] == rows.at[QUIET + 7, "score"] < 1.5
    assert (rows["problem"] == "").all()
    return rows


def test_a_file_with_many_stars(table, tmp_path, alone, monkeypatch):
    path = tmp_path / "stars.parquet"
    pq.write_table(table, path, row_group_size=70)  # stars go on from one block to the next
    found = vx.screen(path, workers=1, limit=2)
    rows = check(found)
    star = vx.sample()
    assert rows.at[BINARY, "g_mag"] == pytest.approx(star.summary["phot_g_mean_mag"], abs=0.1)
    assert rows.at[BINARY, "bp_rp"] == pytest.approx(star.summary["bp_rp"], abs=0.03)
    assert rows.at[BINARY, "transits"] + rows.at[BINARY, "left_out"] <= star.n_transits
    assert (rows.at[BINARY, "class"], rows.at[BINARY, "ra"]) == ("ECL", 1.0)
    assert alone == [[BINARY]]  # only stars above the limit are looked up
    assert found.candidates["source_id"].tolist() == [BINARY]
    assert str(found).startswith("1 of 3 stars probably change colour (score of 2 or more).")

    monkeypatch.setattr(screens, "_examine_table", lambda *args: pytest.fail("it was done before"))
    again = vx.screen(path, workers=1, limit=2)
    pd.testing.assert_frame_equal(again.table, found.table)
    with pytest.raises(pytest.fail.Exception):
        vx.screen(path, workers=1, refresh=True)


def test_blocks_of_a_file_out_of_order(table, tmp_path):
    path = tmp_path / "stars.parquet"
    order = np.random.default_rng(1).permutation(table.num_rows)
    pq.write_table(table.take(order), path, row_group_size=70)
    check(vx.screen(str(path), workers=1, check=False))


def test_other_processes_give_the_same_answer(table, tmp_path):
    path = tmp_path / "stars.parquet"
    pq.write_table(table, path)
    left, busy = (cache.entry("screen", f"{name}.part") for name in ("left", "busy"))
    for part, age in ((left, 2 * 86400), (busy, 60)):  # a killed run, and one that goes on
        part.touch()
        os.utime(part, (time.time() - age,) * 2)
    check(vx.screen(path, workers=2, limit=2))
    assert list((tmp_path / "cache").rglob("*.part")) == [busy]


@pytest.fixture
def sky(table, monkeypatch):
    """ESA's bulk server with one block, and the blocks that were read."""
    numbers = table["source_id"].to_numpy()
    block = {"url": "https://esa/x.parquet", "group": 1, "split": []}
    block |= {"min": int(numbers.min()), "max": int(numbers.max())}
    read = []

    def blocks_with(product, pixels, refresh=False):
        inside = (np.asarray(pixels) >= block["min"] >> 35) & (
            np.asarray(pixels) <= block["max"] >> 35
        )
        return [block] if inside.any() else []

    def read_block(asked):
        read.append(asked)
        return table

    monkeypatch.setattr(bulk, "blocks_with", blocks_with)
    monkeypatch.setattr(bulk, "read_block", read_block)
    return block, read


def test_the_stars_around_a_place(sky, monkeypatch):
    monkeypatch.setattr(screens, "LIMIT", 2.0)
    found = vx.screen(QUIET, workers=1, limit=2)
    check(found)
    assert f"Gaia DR4 {QUIET}" in found.place and len(sky[1]) == 1
    kept = cache.entry("bulk", f"{BINARY}_xp.parquet")
    assert kept.exists() and not cache.entry("bulk", f"{QUIET}_xp.parquet").exists()
    monkeypatch.setattr(archive, "fetch_epochs", lambda *args: pytest.fail("it is here already"))
    assert vx.io.load_epochs(BINARY).attrs["provenance"]["route"] == "bulk"
    vx.screen(QUIET, workers=1)
    assert len(sky[1]) == 1  # the block is not read again


def test_a_name_and_a_position(sky, monkeypatch):
    centre, _ = screens._centre(QUIET)
    monkeypatch.setattr(names, "resolve", lambda name: {"My star": QUIET}[name])
    by_name = vx.screen("My star", workers=1, check=False)
    place = f"{centre.ra.deg:.6f} {centre.dec.deg:+.6f}"
    by_place = vx.screen(place, workers=1, check=False)
    pair = vx.screen((centre.ra.deg, centre.dec.deg), workers=1, check=False)
    pd.testing.assert_frame_equal(by_name.table, by_place.table)
    pd.testing.assert_frame_equal(by_name.table, pair.table)


def test_a_circle_leaves_out_the_other_stars(sky):
    centre, _ = screens._centre(BINARY)
    found = vx.screen(centre, radius=0.02, workers=1, check=False)
    assert found.table["source_id"].tolist() == [BINARY] and "0.02 deg around" in found.place


def test_a_star_that_is_split_between_blocks_says_so(sky):
    sky[0]["split"] = [QUIET + 7]
    found = vx.screen(QUIET, workers=1, check=False)
    rows = found.table.set_index("source_id")
    assert "split between two blocks" in rows.at[QUIET + 7, "problem"]
    assert np.isnan(rows.at[QUIET + 7, "score"]) and rows.index[-1] == QUIET + 7
    assert "of 2 stars" in str(found)


def test_files_that_were_replaced_are_found_again(sky, monkeypatch):
    """The index of the blocks is kept, and ESA may have new files since then."""
    old, new, asked = sky[0] | {"url": "https://esa/old.parquet"}, sky[0], []

    def blocks_with(product, pixels, refresh=False):
        asked.append(refresh)
        return [new if any(asked) else old]

    def read_block(block):
        if block is old:
            raise ArchiveError("ESA's bulk server answered HTTP 404.")
        return table_of(block)

    table_of = bulk.read_block
    monkeypatch.setattr(bulk, "blocks_with", blocks_with)
    monkeypatch.setattr(bulk, "read_block", read_block)
    assert len(vx.screen(QUIET, workers=1, check=False)) == 3
    asked.clear()
    new["url"] = old["url"] = "https://esa/older.parquet"  # nothing new: the server has a problem
    new = old
    with pytest.raises(ArchiveError, match="404"):
        vx.screen(QUIET, workers=1, check=False)


def test_large_downloads_need_a_yes(sky):
    with pytest.raises(ValueError, match=r"1 blocks? .* 0.1 GB to download.*most=1"):
        vx.screen(QUIET, workers=1, most=0.05)
    assert sky[1] == []


def test_a_place_without_stars(sky):
    with pytest.raises(KeyError, match="hold no stars"):
        vx.screen(SkyCoord(200.0, -40.0, unit="deg"), workers=1)


def test_a_list_of_stars(monkeypatch, tmp_path):
    def load(number, source):
        if number == 5:
            raise KeyError("The Gaia Archive has no epoch BP/RP spectra for source 5.")
        name = "eclipsing_binary" if number == BINARY else "quiet_star"
        return vx.io.read_epochs(FOLDER / f"{name}_spectra.parquet").assign(source_id=number)

    monkeypatch.setattr("varixp.io.load_epochs", load)
    given = tmp_path / "stars.txt"
    given.write_text(f"{QUIET}\n{BINARY}  # a binary\n5\n", encoding="utf-8")
    for stars in ([QUIET, BINARY, 5], given):
        found = vx.screen(stars, workers=1, limit=2)
        assert found.table["source_id"].tolist() == [BINARY, QUIET, 5]
        assert "no epoch BP/RP spectra" in found.table["problem"][2]


def test_close_neighbours_are_no_candidates(table, tmp_path, monkeypatch):
    path = tmp_path / "stars.parquet"
    pq.write_table(table, path)

    def look_up(ids):
        near = [{"source_id": 1, "separation": 0.4, "flux_ratio": 0.9}]
        row = {"ra": 1.0, "dec": 2.0, "g_mag": 13.4, "class": "", "neighbours": near}
        return pd.DataFrame.from_dict({BINARY: row}, orient="index")

    monkeypatch.setattr(LOOK, look_up)
    found = vx.screen(path, workers=1, limit=2)
    assert len(found.above) == 1 and found.candidates.empty
    assert found.table["neighbour"][0] == "0.4 arcsec away, with 90% of its light"
    assert "1 more pass, but the light of another star" in str(found)

    def busy(ids):
        raise ArchiveError("The Gaia Archive is too busy.")

    monkeypatch.setattr(LOOK, busy)
    found = vx.screen(path, workers=1, limit=2)
    assert found.table["neighbour"][0] == "not checked" and len(found.candidates) == 1
    assert "Nobody looked for close neighbours" in str(found) and "too busy" in str(found)


def test_light_that_is_not_the_stars(table, tmp_path, monkeypatch):
    """The catalogue lists no neighbour, but the spectra are too bright for the star."""
    path = tmp_path / "stars.parquet"
    pq.write_table(table, path)
    known = {"ra": 1.0, "dec": 2.0, "class": "", "neighbours": []}
    words = {}
    for g_mag in (13.4, 14.4, np.nan):
        answer = pd.DataFrame.from_dict({BINARY: known | {"g_mag": g_mag}}, orient="index")
        monkeypatch.setattr(LOOK, lambda ids, answer=answer: answer)
        words[g_mag] = vx.screen(path, workers=1, limit=2).table["neighbour"][0]
    assert words[13.4] == words.pop(np.nan, "") == ""
    assert words[14.4].startswith("none known, but the spectra hold 1")


def test_a_star_may_be_brighter_than_usual_when_it_changes():
    star = pd.Series({"brightness_range": 0.6})
    assert screens._extra_light(0.25, star) == 0 and screens._extra_light(-0.5, star) == 0
    assert screens._extra_light(0.5, star) == pytest.approx(0.585, abs=0.001)
    assert screens._extra_light(np.nan, star) == 0


def test_stars_that_cannot_be_judged(table, tmp_path, monkeypatch):
    path = tmp_path / "stars.parquet"
    few = table.slice(table.num_rows - 5)  # the last five transits of the copy
    pq.write_table(pa.concat_tables([table.slice(0, table.num_rows - 95), few]), path)
    monkeypatch.setattr(screens, "FAINTEST", 13.5)  # between the two samples
    rows = vx.screen(path, workers=1, check=False).table.set_index("source_id")
    assert "too few" in rows.at[QUIET + 7, "problem"] or "few" in rows.at[QUIET + 7, "problem"]
    assert "ends at G = 16" in rows.at[QUIET, "problem"]
    assert np.isfinite(rows.at[BINARY, "score"])


def test_a_block_with_lost_stars_is_done_again(table, tmp_path, monkeypatch):
    path = tmp_path / "stars.parquet"
    pq.write_table(table, path)
    with monkeypatch.context() as broken:
        broken.setattr(screens, "_examine", lambda job: {"problem": "Out of memory."})
        rows = vx.screen(path, workers=1, check=False).table
    assert (rows["problem"] == "Out of memory.").all()
    assert (vx.screen(path, workers=1, check=False).table["problem"] == "").all()


def test_a_process_that_dies_costs_only_its_stars(monkeypatch):
    class Dead(batches._Process):
        COMMAND = "raise SystemExit(3)"

    monkeypatch.setattr(batches, "_Process", Dead)
    team = screens._Workers(2)
    rows = team.run([{"stars": [1, 2], "source": "auto"}, {"stars": [3], "source": "auto"}])
    team.close()
    assert [row["source_id"] for row in rows] == [1, 2, 3]
    assert all("exit code 3" in row["problem"] for row in rows)


@pytest.mark.parametrize(
    ("given", "options", "words"),
    [
        (QUIET, {"limit": 0}, "limit"),
        (QUIET, {"workers": 0}, "workers"),
        (QUIET, {"source": "web"}, "source"),
        (QUIET, {"radius": 50}, "radius"),
        ([QUIET], {"radius": 1}, "radius needs a place"),
    ],
)
def test_options_are_checked_first(given, options, words):
    with pytest.raises(ValueError, match=words):
        vx.screen(given, **options)


def test_a_missing_file_is_not_a_star():
    with pytest.raises(FileNotFoundError, match=r"missing\.parquet"):
        vx.screen("missing.parquet")


# ---------------------------------------------------------------------------- what comes out


@pytest.fixture
def many():
    rng = np.random.default_rng(2)
    n = 60
    table = pd.DataFrame([screens.COLUMNS] * n).assign(
        source_id=np.arange(n) + 10**18, g_mag=rng.uniform(9, 16, n), score=rng.exponential(0.4, n)
    )
    table.loc[:3, "score"] = [9.0, 7.5, 4.0, 3.2]
    table.loc[0, "class"] = "DSCT|GDOR|SXPHE"
    table.loc[2, "neighbour"] = "0.3 arcsec away, with 90% of its light"
    table.loc[59, ["score", "problem"]] = [np.nan, "too few"]
    table = table.sort_values("score", ascending=False, ignore_index=True)
    return screens.Screen(table, 3.0, "a place", ["A note."])


def test_text_and_table(many, tmp_path):
    assert len(many) == 60 and len(many.above) == 4 and len(many.candidates) == 3
    assert "3 of 59 stars" in str(many) and str(many).endswith("A note.")
    assert repr(many).startswith("<varixp.Screen a place: 3 of 59")
    table = many.to_table()
    assert table["g_mag"].unit == "mag" and table.meta["limit"] == 3.0
    assert many.to_pandas()["source_id"].iloc[0] == 10**18
    for name in ("s.csv", "s.ecsv", "s.fits", "s.parquet"):
        assert many.save(tmp_path / name).stat().st_size > 0
    assert pd.read_csv(tmp_path / "s.csv")["source_id"].iloc[0] == 10**18


@pytest.mark.parametrize("width", ["single", "double"])
def test_figure(many, width):
    figure = many.plot(width=width)
    axes = figure.axes[0]
    text = " ".join(t.get_text() for t in [*axes.texts, *axes.get_legend().texts, *figure.texts])
    assert "3 of 59 stars probably change colour" in text and "1 in 1000 constant stars" in text
    assert ("DSCT" in text) == (width == "double") and "SXPHE" not in text


def test_figure_without_stars():
    empty = screens.Screen(pd.DataFrame(columns=list(screens.COLUMNS)), 3.0)
    assert "0 of 0" in str(empty)
    empty.plot()


def test_command(many, tmp_path, capsys, monkeypatch):
    asked = {}

    def screen(where, **options):
        asked.update(options, where=where)
        return many

    monkeypatch.setattr(screens, "screen", screen)
    out = ["--out", str(tmp_path)]
    assert cli.main(["screen", "IQ", "Per", "--radius", "0.5", "--no-check", *out]) == 0
    assert (asked["where"], asked["radius"], asked["check"]) == ("IQ Per", 0.5, False)
    shown = capsys.readouterr().out
    assert "3 of 59 stars" in shown and str(10**18) in shown
    assert {p.name for p in tmp_path.glob("screen*")} == {"screen_IQ_Per.csv", "screen_IQ_Per.png"}
