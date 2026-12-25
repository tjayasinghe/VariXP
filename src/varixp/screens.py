"""Search many stars for a change of colour, without a period.

A screen reads whole blocks of ESA's bulk files, a file that you already have, or a list of stars.
Each star gets one score (:mod:`varixp.products.signs`). The Archive is only asked about the stars
that stand out: whether another star is so close that its light explains the change, and what Gaia
takes the star for.

What is slow to import is imported inside the functions, because the command line starts here.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from collections.abc import Callable, Iterable
from contextlib import closing, suppress
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from queue import SimpleQueue

import numpy as np
import pandas as pd

from . import __version__, batches
from .core import Result

LIMIT = 3.0  # default score: 1 in 1000 constant stars
FAINTEST = 16.1  # G mag, the limit of the stars that the score was compared with
BLOCK_GB = 0.133  # size of a block of ESA's bulk files
MARGIN = 0.02  # deg, more than half the diagonal of a pixel of a source_id
CHUNK = 16  # stars that a process does at a time
ROWS = 1500  # transits that are read at a time from the copy of a block
LISTS = (".txt", ".lst", ".dat", ".tsv")  # suffixes of files that cannot hold spectra
COLUMNS = {
    "source_id": -1,
    **{"g_mag": np.nan, "bp_rp": np.nan, "score": np.nan, "signs": ""},
    **{"colour_scatter": np.nan, "brightness_range": np.nan},
    **{"transits": 0, "visits": 0, "left_out": 0},
    **{"ra": np.nan, "dec": np.nan, "class": "", "neighbour": "", "problem": ""},
}
NOT_CHECKED = "not checked"
EXTRA_LIGHT = 0.05  # mag, more than any of 5370 constant stars but two
DAY = 86400  # s


@dataclass(eq=False, repr=False)
class Screen(Result):
    """The stars of a screen, those with the highest score first.

    ``table`` is a pandas table with one row per star:

    * ``score``: how rare such a star is among constant stars of the same brightness and colour. A
      score of 2 is reached by 1 in 100 of them, 3 by 1 in 1000. Beyond about 3.5 it is an
      extrapolation. Empty if the star could not be judged, for the reason in ``problem``;
    * ``signs``: what speaks for a change (see :mod:`varixp.products.signs`);
    * ``colour_scatter``: scatter of blue against red light beyond the errors, as a fraction;
    * ``brightness_range``: the range in magnitudes that holds 90% of the transits;
    * ``left_out``: transits 20 times brighter or fainter than usual, which were not used;
    * ``ra``, ``dec`` (deg), ``class`` (Gaia's most probable class of variable star) and
      ``neighbour`` (another star whose light can fake the change), for stars above ``limit`` only.
      The spectra of some stars hold more light than Gaia's catalogue gives them, although no
      neighbour is known. ``neighbour`` says so as well.
    """

    table: pd.DataFrame
    limit: float
    place: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def above(self) -> pd.DataFrame:
        """All stars with a score of at least ``limit``."""
        return self.table[self.table["score"] >= self.limit]

    @property
    def candidates(self) -> pd.DataFrame:
        """Stars above the limit without a close neighbour, as far as that was checked."""
        above = self.above
        return above[above["neighbour"].isin(["", NOT_CHECKED])]

    def __len__(self) -> int:
        return len(self.table)

    def __repr__(self) -> str:
        return f"<varixp.Screen {self.place}: {self}>"

    def __str__(self) -> str:
        judged = int(self.table["score"].notna().sum())
        above, found = len(self.above), len(self.candidates)
        chance = judged * 10**-self.limit
        by_chance = f"about {chance:.0f}" if chance >= 1.5 else "one at most"
        text = [
            f"{found} of {judged} stars probably change colour (score of {self.limit:g} or more). "
            f"Chance alone would give {by_chance}."
        ]
        if above > found:
            text.append(
                f"{above - found} more pass, but the light of another star in their spectra can "
                "explain it."
            )
        return " ".join([*text, *self.warnings])


def screen(
    where,
    *,
    radius: float | None = None,
    limit: float = LIMIT,
    check: bool = True,
    workers: int = 4,
    source: str = "auto",
    most: float = 1.0,
    refresh: bool = False,
) -> Screen:
    """Find the stars that change colour, without knowing a period.

    Every star gets a score that says how rare it is among constant stars of the same brightness and
    colour. The score was calibrated on 5368 stars that Gaia calls constant.

    Parameters
    ----------
    where
        One of these:

        * a place in the sky: a position, a name or a DR4 number, as for :func:`varixp.load`. This
          reads the block of ESA's bulk files that covers it, with all its stars brighter than
          G = 16: one to three thousand stars, 130 MB to download;
        * a file of epoch spectra with many stars, such as one of ESA's bulk files;
        * a list of stars, or a text file or table of stars as for :func:`varixp.batch`. Each is
          loaded on its own, from ``source``.
    radius
        Screen all stars within this distance (deg) of the place instead, from as many blocks as
        that takes.
    limit
        Score from which a star counts as a candidate. The default 3 is reached by 1 constant star
        in 1000.
    check
        Ask the Gaia Archive about the stars above the limit: for close neighbours, which cause
        most of the high scores, and for the class of variable star.
    workers
        Processes that run side by side. Each needs up to 0.5 GB of memory and does one to two stars
        per second.
    source
        Where to load the stars of a list from: "auto", "archive" or "bulk", as for
        :func:`varixp.load`.
    most
        Refuse to download more than this many GB of bulk files.
    refresh
        Screen again what is already done.

    Notes
    -----
    The results of a block are kept in the cache, so that a stopped run goes on from there. The
    spectra of the stars with a score of 3 or more are kept as well: :func:`varixp.load` then opens
    them without another download.

    The score sees a change of the balance between blue and red light. It does not see a change that
    is limited to one line, nor one of brightness alone.
    """
    from .calibration import find_calibration

    if not 0 < limit <= 15:
        raise ValueError(f"limit must lie between 0 and 15, not {limit}.")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, not {workers}.")
    if source not in ("auto", "archive", "bulk"):
        raise ValueError(f'source must be "auto", "archive" or "bulk", not {source!r}.')
    kind, what = _kind(where)
    if radius is not None and kind != "place":
        raise ValueError("radius needs a place in the sky, not a list or a file.")
    if radius is not None and not 0 < radius <= 20:
        raise ValueError(f"radius must lie between 0 and 20 degrees, not {radius}.")
    calibration = find_calibration()  # a missing one is found before the downloads
    state = [__version__, _table_state(), batches._state(calibration)]
    with closing(_Workers(min(workers, batches.MOST_REQUESTS))) as team:
        if kind == "stars":
            rows, place, notes = _screen_list(what, source, team), "a list of stars", []
        elif kind == "file":
            rows, place, notes = _screen_file(what, state, team, refresh), what.name, []
        else:
            rows, place, notes = _screen_sky(what, radius, most, state, team, refresh)
    table = pd.DataFrame([COLUMNS | row for row in rows], columns=list(COLUMNS))
    table = table.sort_values("score", ascending=False, kind="stable", ignore_index=True)
    if check:
        notes += _check_above(table, limit)
    else:
        table.loc[table["score"] >= limit, "neighbour"] = NOT_CHECKED
        notes.append("Nobody looked for close neighbours, which cause most of the high scores.")
    return Screen(table, limit, place, notes)


# ------------------------------------------------------------------------------ what to screen


def _kind(where) -> tuple[str, object]:
    """``("place", position or number)``, ``("file", path)`` or ``("stars", what was given)``."""
    from .io import names

    if isinstance(where, (str, os.PathLike)):
        path = Path(where).expanduser()
        if path.is_file():
            return ("file", path) if _holds_spectra(path) else ("stars", path)
        if isinstance(where, os.PathLike) or path.suffix.lower() in (*LISTS, *batches.SPECTRA):
            raise FileNotFoundError(f"No file at {path}.")
    elif isinstance(where, tuple) and len(where) == 2 and all(abs(float(x)) <= 360 for x in where):
        return "place", names._as_position(where)
    elif isinstance(where, Iterable) and not hasattr(where, "ra"):
        return "stars", where
    position = names._as_position(where) if isinstance(where, str) or hasattr(where, "ra") else None
    return "place", position if position is not None else names.resolve(where)


def _holds_spectra(path: Path) -> bool:
    if path.suffix.lower() in LISTS:
        return False
    with path.open("rb") as stream:
        head = stream.read(65536)
    return path.suffix.lower() not in (".csv", ".ecsv") or b"bp_pseudo_wavelength" in head


def _screen_sky(where, radius, most: float, state: list, team: _Workers, refresh: bool):
    """``(rows, name of the place, notes)`` for the blocks around a place."""
    import pyarrow as pa

    from .io import ArchiveError

    centre, name = _centre(where)
    if radius is None:
        wanted = None
    else:
        from astropy import units as u

        wanted = np.sort(_pixels().cone_search_skycoord(centre, (radius + MARGIN) * u.deg))
        name = f"{radius:g} deg around {name}"
    for fresh in (False, True):  # ESA may have replaced the files since the index was made
        blocks = _blocks_at(centre, wanted, fresh)
        if not blocks:
            raise KeyError(f"ESA's bulk files hold no stars at {name}.")
        try:
            return _screen_blocks(blocks, centre, radius, most, state, team, refresh), name, []
        except (ArchiveError, pa.ArrowException):
            if fresh or blocks == _blocks_at(centre, wanted, True):
                raise
    raise AssertionError  # the second round returns or raises


def _screen_blocks(blocks, centre, radius, most, state, team, refresh) -> list[dict]:
    """The rows of the stars in these blocks, or only of those within ``radius``."""
    from .io import bulk

    circle = [round(centre.ra.deg, 5), round(centre.dec.deg, 5), radius] if radius else None

    def key(block: dict) -> list:
        return [*state, block["url"], block["group"], block["min"], block["max"], circle]

    todo = sum(refresh or not _kept(key(b)).exists() for b in blocks)
    if (size := todo * BLOCK_GB) > most:
        raise ValueError(
            f"This needs {todo} blocks of ESA's bulk files, {size:.1f} GB to download. Take a "
            f"smaller radius, or allow it with most={math.ceil(size)}."
        )
    if todo:
        batches._say(f"Reading {todo} block{'s' * (todo > 1)} of about 130 MB from ESA.")

    rows = []
    for block in blocks:

        def make(block=block) -> list[dict]:
            table = bulk.read_block(block)
            ids, halves = np.unique(table["source_id"].to_numpy()), np.array(block["split"], int)
            ids = ids[~np.isin(ids, halves)]
            if radius is not None:
                ids, halves = (x[_within(x, centre, radius)] for x in (ids, halves))
            problem = "Its spectra are split between two blocks. Screen it in a list of its own."
            return _examine_table(table, ids, block["url"], team) + [
                {"source_id": int(s), "problem": problem} for s in halves
            ]

        rows += _keep(key(block), make, team, refresh)
    # A star that is split appears once for each half.
    return list({row["source_id"]: row for row in rows}.values())


def _centre(where):
    """Position and name of a place, given as a position or a DR4 number."""
    from astropy.coordinates import SkyCoord

    if isinstance(where, SkyCoord):
        return where, where.to_string("decimal", precision=4)
    lon, lat = _pixels().healpix_to_lonlat(where >> 35)
    return SkyCoord(lon, lat, frame="icrs"), f"the surroundings of Gaia DR4 {where}"


def _pixels():
    from astropy_healpix import HEALPix

    return HEALPix(nside=4096, order="nested", frame="icrs")


def _within(ids, centre, radius: float) -> np.ndarray:
    """Which stars lie within ``radius``, to half an arcminute, from their numbers alone."""
    from astropy import units as u

    place = _pixels().healpix_to_skycoord(np.asarray(ids, np.int64) >> 35)
    return place.separation(centre) <= radius * u.deg


def _blocks_at(centre, wanted: np.ndarray | None, refresh: bool) -> list[dict]:
    """The blocks that hold the pixels ``wanted``, or the one that covers the position.

    Where no star lies at the position itself, that is the first block within the next larger pixel.
    """
    from .io import bulk

    if wanted is not None:
        return bulk.blocks_with(bulk.SPECTRA, wanted, refresh)
    pixel = int(_pixels().skycoord_to_healpix(centre))
    for level in range(8):
        first = pixel >> 2 * level << 2 * level
        around = np.arange(first, first + 4**level)
        if blocks := bulk.blocks_with(bulk.SPECTRA, around, refresh and not level):
            return blocks[:1]
    return []


def _screen_file(path: Path, state: list, team: _Workers, refresh: bool) -> list[dict]:
    """The rows of all stars in a file, one block of the file after the other."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from .io import local

    url = str(path.resolve())
    key = [*state, url, batches._state(path)]
    rows: list[dict] = []
    parquet = None
    if path.suffix.lower() == ".parquet":
        parquet = pq.ParquetFile(path)
    if parquet is None or not _in_order(parquet):
        table = pq.read_table(path) if parquet else pa.Table.from_pandas(local.read_table(path))
        ids = np.unique(table["source_id"].to_numpy())
        return _keep([*key, "all"], lambda: _examine_table(table, ids, url, team), team, refresh)
    rest = None  # the last star of a block may go on in the next one
    for k in range(parquet.num_row_groups):
        table = parquet.read_row_group(k)
        table = pa.concat_tables([rest, table]) if rest is not None else table
        last = pc.max(table["source_id"]).as_py()
        if k + 1 < parquet.num_row_groups:
            rest = table.filter(pc.equal(table["source_id"], last))
            table = table.filter(pc.not_equal(table["source_id"], last))
        ids = np.unique(table["source_id"].to_numpy())

        def make(table=table, ids=ids) -> list[dict]:
            return _examine_table(table, ids, url, team)

        rows += _keep([*key, k], make, team, refresh)
    return rows


def _in_order(parquet) -> bool:
    """Do the blocks of a file follow each other in ``source_id``?"""
    column = parquet.schema_arrow.names.index("source_id")
    groups = [parquet.metadata.row_group(k).column(column) for k in range(parquet.num_row_groups)]
    ranges = [g.statistics for g in groups]
    if any(r is None or not r.has_min_max for r in ranges):
        return False
    return all(a.max <= b.min for a, b in pairwise(ranges))


def _screen_list(stars, source: str, team: _Workers) -> list[dict]:
    entries = batches._identify(batches.read_stars(stars))
    rows = [{"problem": f"{e['input']}: {e['problem']}"} for e in entries if e["problem"]]
    ids = [e["source_id"] for e in entries if not e["problem"]]
    jobs = [{"stars": ids[k : k + 4], "source": source} for k in range(0, len(ids), 4)]
    return team.run(jobs) + rows


# ------------------------------------------------------------------------------ kept results


def _table_state() -> str:
    """Changes with the comparison stars, so that old scores are not used with a new table."""
    from .products.signs import constant_stars

    return hashlib.sha256(json.dumps(constant_stars()).encode()).hexdigest()[:12]


def _kept(key: list) -> Path:
    from .io import cache

    name = hashlib.sha256(json.dumps(key).encode()).hexdigest()[:24]
    return cache.entry("screen", f"{name}.json")


def _keep(key: list, make: Callable[[], list[dict]], team: _Workers, refresh: bool) -> list[dict]:
    """The rows of one block, from the cache if it was done before.

    A block with stars that a process lost, for example for lack of memory, is done again next time.
    """
    from .io import cache

    path = _kept(key)
    team.lost = False

    def write() -> None:
        text = json.dumps(make())
        cache.replace(path, lambda temporary: temporary.write_text(text, "utf-8"))

    rows = cache.keep(path, write, lambda p: json.loads(p.read_text("utf-8")), refresh)
    if team.lost:
        path.unlink(missing_ok=True)
    return rows


# ------------------------------------------------------------------------------ the processes


class _Workers:
    """Processes that examine stars, as many as asked for. With one, this process does the work."""

    def __init__(self, n: int):
        self.n = n
        self.lost = False  # whether a process failed as a whole
        self.idle: SimpleQueue = SimpleQueue()
        self.processes = [batches._Process("varixp.screens:_examine") for _ in range(n * (n > 1))]
        for process in self.processes:
            self.idle.put(process)

    def close(self) -> None:
        for process in self.processes:
            process.stop()

    def _elsewhere(self, job: dict) -> dict:
        process = self.idle.get()  # there are as many as threads, so one is always free
        try:
            return process.analyse(job)
        except Exception as error:  # it did not start, or gave an answer that makes no sense
            return {"problem": batches._in_words(error)}
        finally:
            self.idle.put(process)

    def run(self, jobs: list[dict]) -> list[dict]:
        """The rows of all jobs, in their order, with a progress bar."""
        from tqdm.auto import tqdm

        found: list[list[dict]] = [[] for _ in jobs]
        answers = batches._side_by_side(
            self._elsewhere if self.processes else _examine, jobs, self.n
        )
        total = sum(len(job["stars"]) for job in jobs)
        with (
            closing(answers),
            tqdm(desc="Stars", total=total, unit="star", disable=not jobs) as bar,
        ):
            for k, answer in answers:
                stars = jobs[k]["stars"]
                bar.update(len(stars))
                if "rows" in answer:
                    found[k] = answer["rows"]
                else:
                    self.lost = True
                    found[k] = [{"source_id": s, "problem": answer["problem"]} for s in stars]
        return [row for rows in found for row in rows]


def _examine_table(table, ids: np.ndarray, url: str, team: _Workers) -> list[dict]:
    """The rows of the stars ``ids`` in a table of spectra. The processes read it from a file."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    from .io import cache

    if not len(ids):
        return []
    order = pc.sort_indices(table["source_id"])
    path = cache.entry(
        "screen", f"{os.getpid()}_{hashlib.sha256(url.encode()).hexdigest()[:8]}.part"
    )
    for old in path.parent.glob("*.part"):  # from a run that was killed
        with suppress(OSError):
            if time.time() - old.stat().st_mtime > DAY:
                old.unlink()
    try:
        pq.write_table(table.take(order), path, row_group_size=ROWS)
        del table, order
        parts = [ids[k : k + CHUNK].tolist() for k in range(0, len(ids), CHUNK)]
        return team.run([{"stars": part, "path": str(path), "url": url} for part in parts])
    finally:
        path.unlink(missing_ok=True)


# ------------------------------------------------------------------------------------ one star


def _examine(job: dict) -> dict:
    """The rows of a few stars, from a block on disk or loaded one by one."""
    from .io import load_epochs

    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = _read_stars(job["path"], job["stars"]) if "path" in job else {}
        for star in job["stars"]:
            row = {"source_id": star}
            try:
                if "path" in job:
                    frame = _normal(raw[star], job["url"])
                else:
                    frame = load_epochs(star, job["source"])
                row |= _judge(star, frame)
                if "path" in job and row.get("score", 0) >= LIMIT:
                    _remember(star, frame)
            except Exception as error:
                row["problem"] = batches._in_words(error)
            rows.append({name: batches._plain(value) for name, value in row.items()})
    return {"rows": rows}


def _read_stars(path: str, stars: list[int]) -> dict[int, pd.DataFrame]:
    import pyarrow.parquet as pq

    filters = [("source_id", ">=", min(stars)), ("source_id", "<=", max(stars))]
    frame = pq.read_table(path, filters=filters).to_pandas()
    return {int(star): part for star, part in frame.groupby("source_id")}


def _normal(raw: pd.DataFrame, url: str) -> pd.DataFrame:
    from .io import schema

    route = "bulk" if url.startswith("http") else "local"
    return schema.normalise(raw, schema.provenance(route, url))


def _remember(star: int, frame: pd.DataFrame) -> None:
    """Keep the spectra where :func:`varixp.load` looks for them."""
    from .io import cache

    if frame.attrs["provenance"]["route"] == "bulk":
        cache.write_frame(frame, cache.entry("bulk", f"{star}_xp.parquet"))


def measure_star(star: int, frame: pd.DataFrame):
    """``(G, BP - RP, signs)`` of one star from its spectra. The signs are None if there are few."""
    from .instrument import build_spectra
    from .model.reduction import reduce_transits
    from .products.passbands import resolve_passband
    from .products.signs import measure
    from .steady import fit_steady

    spectra = build_spectra(frame, None)[star]
    steady = fit_steady(spectra, source_id=star)
    coefficients = np.concatenate([steady.official(band)[0] for band in ("bp", "rp")])
    with np.errstate(invalid="ignore"):
        g, bp, rp = (
            resolve_passband(f"Gaia {name}").magnitude(coefficients) for name in ("G", "BP", "RP")
        )
    return g, bp - rp, measure(reduce_transits(spectra, steady, [2]))


def _judge(star: int, frame: pd.DataFrame) -> dict:
    """The score of one star and what it rests on."""
    from .products.signs import FEWEST_TRANSITS, FEWEST_VISITS, score

    g, colour, signs = measure_star(star, frame)
    row = {"g_mag": round(g, 3), "bp_rp": round(colour, 3)}
    if signs is None:
        few = f"{FEWEST_TRANSITS} transits in {FEWEST_VISITS} visits"
        return row | {"problem": f"It has fewer than {few}, too few for a score."}
    row |= {
        "colour_scatter": round(signs.colour_scatter, 4),
        "brightness_range": round(signs.brightness_range, 3),
        "transits": signs.n_transits,
        "visits": signs.n_visits,
        "left_out": signs.n_ghosts,
    }
    if not (math.isfinite(g) and math.isfinite(colour)):
        return row | {"problem": "Its spectrum has no magnitude, so it cannot be compared."}
    if g > FAINTEST:
        return row | {"problem": f"Its spectra give G = {g:.1f}. The score ends at G = 16."}
    value, clear = score(signs, g, colour)
    return row | {"score": round(value, 2), "signs": ", ".join(clear)}


# ------------------------------------------------------------------- the stars that stand out


def _extra_light(excess: float, star: pd.Series) -> float:
    """Share of light in the spectra that is not the star's, or 0 if that is not certain.

    ``excess`` says by how many magnitudes the spectra are brighter than Gaia's catalogue. A star
    that changes by itself can be brighter on average, but not by more than half of its range.
    """
    if not excess > max(EXTRA_LIGHT, star["brightness_range"] / 2):
        return 0.0
    return 10 ** (0.4 * excess) - 1


def _check_above(table: pd.DataFrame, limit: float) -> list[str]:
    """Add position, class and close neighbours of the stars above the limit. Returns notes."""
    from .io import ArchiveError
    from .io.archive import look_up
    from .quality import disturbing

    above = table.index[table["score"] >= limit]
    if not len(above):
        return []
    try:
        known = look_up(table.loc[above, "source_id"])
    except (ArchiveError, OSError) as error:
        table.loc[above, "neighbour"] = NOT_CHECKED
        return [f"Nobody looked for close neighbours, which cause most of the high scores. {error}"]
    for k in above:
        star = table.at[k, "source_id"]
        if star not in known.index:
            table.at[k, "neighbour"] = NOT_CHECKED
            continue
        facts = known.loc[star]
        table.at[k, "ra"], table.at[k, "dec"] = facts["ra"], facts["dec"]
        table.at[k, "class"] = facts["class"]
        if close := disturbing(facts["neighbours"]):
            worst = max(close, key=lambda n: n["flux_ratio"])
            ratio = worst["flux_ratio"]
            light = f"{ratio:.0f} times" if ratio >= 2 else f"{100 * ratio:.0f}% of"
            away = f"{worst['separation']:.1f} arcsec away"
            table.at[k, "neighbour"] = f"{away}, with {light} its light"
        elif extra := _extra_light(facts["g_mag"] - table.at[k, "g_mag"], table.loc[k]):
            words = f"none known, but the spectra hold {100 * extra:.0f}% more light than the star"
            table.at[k, "neighbour"] = words
    return []
