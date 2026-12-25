"""Many stars at once: one folder for each star and one table for all of them.

Each process is a fresh Python that analyses one star after another and answers in JSON. Unlike the
processes of :mod:`multiprocessing`, it never runs the user's own script again, so a script needs no
``if __name__ == "__main__":``. A process that dies costs one star and not the whole run.

What is slow to import is imported inside the functions, because the command line starts here.
"""

from __future__ import annotations

import io as text_io
import json
import math
import os
import re
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, suppress
from importlib import import_module
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread

from . import __version__

MOST_REQUESTS = 12  # at the same time. With more, the Gaia Archive closes connections
MOST_PER_STAR = 4
SUMMARY, RESULT, CURVE = "summary.csv", "result.json", "lightcurve.ecsv"
FIGURES = ("lightcurve.png", "dashboard.png", "report.html", "parameters.png", "binary.png")
SPECTRA = (".parquet", ".csv", ".ecsv", ".fits", ".fit", ".vot", ".xml", ".gz", ".zip")
NOT_FOUND = -1  # as source_id. An empty cell would make readers turn the column into floats
ROUNDED = re.compile(r"\d([.,]\d+)?e\+?\d+|\d{5,}[.,]\d*", re.IGNORECASE)
EMPTY = ("", "nan", "null", "none", "--")  # an empty cell from pandas, the Gaia Archive or astropy
MAGNITUDE = 1.0857  # mag, 2.5 / ln 10
CHECK = 0.2  # s between looks for Ctrl-C, which Windows does not deliver during a wait
ONE_THREAD = dict.fromkeys(
    (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",  # Apple's Accelerate
        "NUMEXPR_NUM_THREADS",
    ),
    "1",
)

WHOLE = ("transits", "visits", "rejected")
TEXTS = ("input", "class", "pattern", "warnings", "problem")
FACTS = (
    *("input", "source_id", "g_mag", "bp_rp", "class", "period", "transits", "visits", "rejected"),
    *("pattern", "colour_change", "gain", "p_value"),
    *("amplitude_blue", "amplitude_red", "error_blue", "error_red"),
)
ONE_STAR = ("teff", "radius", "luminosity", "a0")
TWO_STARS = ("teff1", "teff2", "radius1", "radius2", "luminosity1", "luminosity2", "a0")
LAST = ("warnings", "problem", "seconds")

NO_PERIOD = (
    "No period is known for this star, so only its light curve was measured. Give one in a column "
    '`period`, or use without_period="smooth".'
)
NOT_ECLIPSING = (
    "A fit of two stars needs the eclipses in DR4's catalogue, and no period given for the star."
)
LOST = {  # what each request to the Archive is for
    "variability": "the catalogue class, period and eclipses",
    "summary": "the catalogue summary",
    "neighbours": "the check for close neighbours",
    "photometry": "G photometry",
    "mean_spectrum": "ESA's mean spectrum",
    "infrared": "2MASS and WISE",
    "esa_parameters": "ESA's parameters",
}


def batch(
    stars,
    out: str | Path,
    *,
    fit: bool = True,
    parameters: bool = False,
    binary: bool = False,
    figures: bool = False,
    without_period: str | None = None,
    workers: int = 4,
    refresh: bool = False,
    **options,
):
    """Analyse many stars and return one table, a pandas ``DataFrame`` with one row per star.

    The table is also written to ``out/summary.csv``, after Ctrl-C with the stars done so far. Each
    star gets a folder ``out/gaia_dr4_<source_id>`` with its light curve. A star that fails does not
    stop the others: the column ``problem`` says what went wrong.

    Finished stars are kept, so the same call goes on where a stopped run left off. A star is done
    again if it had a problem, if part of the Archive did not answer, if the settings, the files or
    the version of VariXP changed, or with ``refresh=True``.

    Parameters
    ----------
    stars
        A list of anything that :func:`varixp.io.names.resolve` accepts: DR4 numbers, names,
        positions. A file of epoch spectra also counts as a star. It is analysed offline, without
        catalogue values. ``stars`` can also be the path of a text file with one star per line
        (``#`` starts a comment), or a table with a column ``source_id`` or ``name``: a CSV or ECSV
        file, a ``DataFrame`` or an astropy ``Table``. Its optional column ``period`` replaces
        Gaia's period. It is in days, unless an astropy column has another unit. ``epoch`` is then
        the time of phase zero, as BJD(TCB) - 2455197.5 like all times in the Gaia tables. Without
        it, phase zero is the deepest minimum.
    out
        Folder for the results.
    fit
        Fit the period or the eclipses in the DR4 catalogue and test for a change of colour.
    parameters
        Add temperature, radius, luminosity and extinction from model atmospheres.
    binary
        Add both stars of each binary in Gaia's catalogue of eclipsing binaries. With
        ``parameters`` as well, all other stars are fitted as single stars.
    figures
        Draw a dashboard and write a report for each star, and draw its parameters.
    without_period
        What to do with stars that have no known period: ``None`` only measures the light curve,
        ``"smooth"`` fits a smooth change in time.
    workers
        Processes that run side by side. The Gaia Archive copes with about 12 requests at a time,
        so there are never more than 12 processes, or 6 with ``parameters`` or ``binary``, whose
        stars need two at once. Each needs up to 1 GB of memory. With 1, all work is done in this
        process.
    refresh
        Analyse every star again. Downloads are still taken from the cache.
    **options
        Passed to :func:`varixp.load`: ``source``, ``calibration``, ``dpac_masks``.

    Notes
    -----
    A star that is given twice has one row, at its first place. ``transits`` counts those used and
    ``rejected`` the others. The light curves are at 400 to 500 nm (``blue``) and 750 to 900 nm
    (``red``). An ``amplitude`` is in magnitudes, from the faintest to the brightest point of the
    fitted curve. Without a fit it is the range that holds 90% of the measurements, which noise
    makes larger. ``error`` is the typical error of one measurement. Limits ``_low`` and ``_high``
    are those of the 68% interval. Radius and luminosity are empty without a good parallax.
    ``source_id`` is -1 for a star that was not found.
    """
    if without_period not in (None, "smooth"):
        raise ValueError(f'without_period must be None or "smooth", not {without_period!r}.')
    if binary and not fit:
        raise ValueError("binary=True needs the fit of the eclipses. Leave out fit=False.")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, not {workers}.")
    entries = read_stars(stars)  # first, so that a misspelt file is found before a 1.9 GB download
    options, state = _load_options(options)
    out = Path(out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    entries = _identify(entries)
    settings = {
        "version": __version__,
        **{"fit": bool(fit), "parameters": bool(parameters), "binary": bool(binary)},
        **{"figures": bool(figures), "without_period": without_period, "load": options},
        "state": state,
    }
    jobs = [_job(entry, out, settings) for entry in entries]
    if refresh:  # all at once, or a stopped run would go on with the old results
        for job in jobs:
            Path(job["folder"], RESULT).unlink(missing_ok=True)
    rows = [_kept(job) for job in jobs]
    if done := sum(row is not None for row in rows):
        _say(f"{done} of {len(rows)} stars are already done.")
    for k, entry in enumerate(entries):
        if entry["problem"]:
            rows[k] = {"problem": entry["problem"]}
            _say(f"{entry['input']}: {entry['problem']}")
    todo = [k for k, row in enumerate(rows) if row is None]
    most = MOST_REQUESTS // 2 if parameters or binary else MOST_REQUESTS  # 2MASS and WISE at once
    workers = min(workers, most, max(len(todo), 1))
    common = {"requests": min(MOST_PER_STAR, MOST_REQUESTS // workers), "no_dust_map": None}
    if parameters or binary:
        common["no_dust_map"] = _set_up([jobs[k] for k in todo])

    try:
        with closing(_analyse_all([jobs[k] | common for k in todo], workers)) as finished:
            for k, row in finished:
                rows[todo[k]] = row
    except KeyboardInterrupt:
        done = sum(row is not None for row in rows)
        again = "Repeat the call without refresh" if refresh else "Repeat the call"
        _say(f"Stopped with {done} of {len(rows)} stars done. {again} to go on from here.")
        raise
    finally:
        done = [(e, row) for e, row in zip(entries, rows, strict=True) if row is not None]
        table = _table(done, parameters, binary)
        _write_summary(table, out / SUMMARY)
    return table


def _say(text: str) -> None:
    from tqdm.auto import tqdm

    tqdm.write(text, file=sys.stderr)


def _load_options(options: dict) -> tuple[dict, dict]:
    """The options for :func:`varixp.load`, checked now, and the state of the files they name."""
    import inspect

    from .calibration import find_calibration
    from .source import load

    inspect.signature(load).bind(0, **options)
    state = {"calibration": _state(find_calibration(options.get("calibration")))}
    if Path(options.get("source", "auto")).is_file():
        state["source"] = _state(options["source"])
    paths = {k: os.fspath(v) for k, v in options.items() if isinstance(v, os.PathLike)}
    return options | paths, state


def _state(path: str | Path) -> list[int]:
    """Changes when a file does, so that results from the old file are not used again."""
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


# ----------------------------------------------------------------------------- the list of stars


def read_stars(stars) -> list[dict]:
    """``star``, ``input`` (how to call it), ``period`` and ``epoch`` of every star in a list.

    Numbers in files are read as text, so that all 19 digits survive.
    """
    import pandas as pd
    from astropy.table import Table

    if isinstance(stars, (str, os.PathLike)):
        path = Path(stars).expanduser()
        if not path.is_file():
            raise FileNotFoundError(
                f"No file at {path}. Give the path of a list of stars, or a list such as "
                "['IQ Per', 203551385701760]."
            )
        if path.suffix.lower() == ".ecsv":
            stars = Table.read(path, format="ascii.ecsv")
        elif path.suffix.lower() == ".csv" or path.suffix.lower() not in SPECTRA:
            stars = _read_file(path)
        else:
            stars = [path]
    if isinstance(stars, Table):
        stars = _to_frame(stars)
    if isinstance(stars, pd.DataFrame):
        entries = _from_table(stars)
    else:
        try:
            stars = list(stars)
        except TypeError:
            raise TypeError(f"Give a list, also for one star: [{stars!r}].") from None
        entries = [_entry(star) for star in stars]
    if not entries:
        raise ValueError("The list of stars is empty.")
    return _once(entries, _as_given)


def _entry(star, name: str = "", period=None, epoch=None) -> dict:
    import numpy as np

    if hasattr(star, "to_string"):  # a SkyCoord, whose usual text is long
        name = name or star.to_string("decimal", precision=6)
    elif isinstance(star, (tuple, list, np.ndarray)):  # a position
        name = name or " ".join(map(str, star))
    name = name or str(star).strip()
    return {"star": star, "input": name, "period": period, "epoch": epoch, "problem": ""}


def _read_file(path: Path):
    """A table if the first line names a column ``source_id`` or ``name``, else a list of lines."""
    import pandas as pd

    raw = path.read_bytes()
    try:  # Windows PowerShell writes UTF-16, and Excel puts a mark before UTF-8
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError:
        raise ValueError(
            f"{path} is not text in UTF-8. Save the list of stars again, in Excel as the type "
            '"CSV UTF-8".'
        ) from None
    lines = [s for s in text.splitlines() if s.strip() and not s.lstrip().startswith("#")]
    first = lines[0] if lines else ""
    comma = max(",;\t", key=first.count)
    header = {cell.strip().strip("\"'").lower() for cell in first.split(comma)}
    if header & {"source_id", "name"} or path.suffix.lower() == ".csv":
        return pd.read_csv(
            text_io.StringIO("\n".join(lines) or "source_id"),
            sep=comma,
            dtype=str,
            keep_default_na=False,
            skipinitialspace=True,
            index_col=False,  # a comma too many must not shift the columns
        )
    if len(first.split()) > 1 and {"source_id", "name"} & set(first.lower().split()):
        raise ValueError(
            f"The columns of {path} are separated by spaces. Use commas, because names hold spaces."
        )
    return [star for line in lines if (star := line.split("#")[0].strip())]


def _to_frame(table):
    """The columns of an astropy table that hold one value per star, with times in days."""
    from astropy import units as u

    table = table[[name for name in table.colnames if table[name].ndim == 1]]  # a copy
    table.convert_bytestring_to_unicode()  # FITS has bytes
    frame = table.to_pandas()
    for name in table.colnames:
        if name.strip().lower() in ("period", "epoch") and table[name].unit is not None:
            frame[name] = frame[name] * table[name].unit.to(u.day)
    return frame


def _from_table(table) -> list[dict]:
    table = table.rename(columns=lambda name: str(name).strip().lower())
    if not {"source_id", "name"} & set(table.columns):
        raise ValueError(
            "The table of stars needs a column `source_id` or `name`. It has: "
            f"{', '.join(table.columns)}."
        )
    entries = []
    for row in table.to_dict("records"):  # keeps the 19 digits, as iterrows would not
        row = {key: None if _blank(value) else value for key, value in row.items()}
        if all(value is None for value in row.values()):
            continue  # spreadsheets leave such lines at the end
        name, number = row.get("name"), row.get("source_id")
        star = next((s for s in (number, name) if s is not None), "")
        label = str(name if name is not None else star).strip()
        days = (_days(row.get(key), key, label) for key in ("period", "epoch"))
        entries.append(_entry(star, label, *days))
    return entries


def _blank(value) -> bool:
    import numpy as np
    import pandas as pd

    return bool(np.all(pd.isna(value))) or str(value).strip().lower() in EMPTY


def _days(value, what: str, name: str) -> float | None:
    if value is None:
        return None
    try:
        days = float(value)
    except (TypeError, ValueError):
        days = math.nan
    if not math.isfinite(days):
        raise ValueError(f"The {what} of {name} is {value!r}, which is not a number.")
    if what == "period" and days <= 0:
        raise ValueError(f"The period of {name} is {days:g} days. It must be positive.")
    return days


def _as_given(entry: dict) -> tuple[str, str]:
    """Tells the entries of a list apart. Neither part is enough: labels can repeat."""
    return entry["input"], str(entry["star"])


def _once(entries: list[dict], key: Callable) -> list[dict]:
    """Every star once, at its first place."""
    first = {}
    for entry in entries:
        first.setdefault(key(entry), entry)
    if len(first) < len(entries):
        _say(f"Stars given more than once: {len(entries) - len(first)}. The first one counts.")
    return list(first.values())


def _identify(entries: list[dict]) -> list[dict]:
    """Add the ``source_id`` of each star, or the problem in words."""
    from tqdm.auto import tqdm

    found = list(entries)
    names = tqdm(desc="Names", total=len(entries), unit="star", delay=2)
    with names:
        for k, entry in _side_by_side(_find, entries, min(MOST_REQUESTS, len(entries))):
            found[k] = entry
            names.update()
    return _once(found, lambda e: _as_given(e) if e["problem"] else e["source_id"])


def _find(entry: dict) -> dict:
    star, file, number, problem = entry["star"], None, NOT_FOUND, ""
    try:
        if isinstance(star, (str, os.PathLike)) and Path(star).suffix.lower() in SPECTRA:
            path = Path(star).expanduser().resolve()
            number, file = _only_star(path), [str(path), *_state(path)]
        elif isinstance(star, str) and ROUNDED.fullmatch(star.strip()):
            raise ValueError(
                f"{star} has lost its last digits, perhaps in a spreadsheet. Save the Gaia numbers "
                "as text."
            )
        else:
            from .io.names import resolve

            number = resolve(star)
            if not 0 < number < 2**63:  # what Gaia's numbers can be, and what a table can hold
                raise ValueError(f"{star} is not a Gaia DR4 number.")
    except Exception as error:
        number, problem = NOT_FOUND, _in_words(error)
    return entry | {"source_id": number, "file": file, "problem": problem}


def _only_star(path: Path) -> int:
    from .io import read_epochs

    numbers = read_epochs(path)["source_id"].unique()
    if len(numbers) != 1:
        raise ValueError(
            f"{path.name} holds {len(numbers)} stars. Give their numbers as stars, and the file as "
            f"source={str(path)!r}."
        )
    return int(numbers[0])


# ------------------------------------------------------------------------------- jobs and results


def _job(entry: dict, out: Path, settings: dict) -> dict:
    """All that a process needs to know. The result is kept for as long as ``settings`` agree."""
    own = {name: entry[name] for name in ("file", "period", "epoch")}
    job = {
        "source_id": entry["source_id"],
        "folder": str(out / f"gaia_dr4_{entry['source_id']}"),
        "settings": settings | own,
    }
    return json.loads(json.dumps(job))  # as it will look when it is read again


def _kept(job: dict) -> dict | None:
    """The row of a star that is already done with the same settings."""
    with suppress(OSError, ValueError, KeyError, TypeError):  # there is none, or it is damaged
        saved = json.loads(Path(job["folder"], RESULT).read_text("utf-8"))
        if saved["settings"] == job["settings"]:
            return saved["row"]
    return None


def _set_up(jobs: list[dict]) -> str | None:
    """Download what all stars share, once. Returns why there is no dust map, if there is none."""
    import requests

    from .sed import atmospheres, dustmap
    from .sed.response import response

    if not jobs:
        return None
    try:
        atmospheres.fetch_grid()
    except requests.RequestException as error:
        raise OSError(f"There are no model atmospheres yet. {_in_words(error)}") from error
    response()
    if all(job["settings"]["file"] for job in jobs):
        return None  # without a parallax, nobody asks the map
    try:
        dustmap._ready_map()
    except dustmap.NoDustMap as problem:
        return str(problem)
    return None


def _table(done: list[tuple[dict, dict]], parameters: bool, binary: bool):
    import pandas as pd

    names = dict.fromkeys((*(ONE_STAR if parameters else ()), *(TWO_STARS if binary else ())))
    limits = [name + end for name in names for end in ("", "_low", "_high")]
    columns = [*FACTS, *limits, *LAST]
    rows = [row | {name: entry[name] for name in ("input", "source_id")} for entry, row in done]
    table = pd.DataFrame(rows, columns=columns)
    table[list(TEXTS)] = table[list(TEXTS)].astype(object).fillna("")
    kinds = {name: "float64" for name in columns if name not in TEXTS}
    kinds |= dict.fromkeys(WHOLE, "Int64") | {"source_id": "int64", "colour_change": "boolean"}
    return table.astype(kinds)


def _write_summary(table, path: Path) -> None:
    from .io import cache

    def write(temporary: Path) -> None:
        table.to_csv(temporary, index=False, lineterminator="\n", encoding="utf-8")

    try:
        cache.replace(path, write)
    except PermissionError:
        _say(
            f"Could not write {path}. Is it open in another program? Close it and repeat the call: "
            "finished stars are not done again."
        )


# ----------------------------------------------------------------------------- running side by side


def _side_by_side(function: Callable, jobs: Iterable, n: int) -> Iterator[tuple[int, object]]:
    """``(index, function(job))`` in the order in which they finish. ``function`` must not raise.

    The threads are daemons, so that nothing waits for them after Ctrl-C.
    """
    jobs = list(jobs)
    if n <= 1:
        for k, job in enumerate(jobs):
            yield k, function(job)
        return
    todo, done = SimpleQueue(), SimpleQueue()
    for item in enumerate(jobs):
        todo.put(item)

    def work() -> None:
        with suppress(Empty):
            while True:
                k, job = todo.get_nowait()
                done.put((k, function(job)))

    try:
        for _ in range(n):
            Thread(target=work, daemon=True).start()
        left = len(jobs)
        while left:
            with suppress(Empty):
                item = done.get(timeout=CHECK)
                left -= 1
                yield item
    finally:
        with suppress(Empty):
            while True:
                todo.get_nowait()


def _analyse_all(jobs: list[dict], workers: int) -> Iterator[tuple[int, dict]]:
    """``(index, row)`` of each job as it finishes, with a progress bar."""
    from tqdm.auto import tqdm

    idle, processes = SimpleQueue(), [_Process() for _ in range(workers if workers > 1 else 0)]
    for process in processes:
        idle.put(process)

    def elsewhere(job: dict) -> dict:
        process = idle.get()  # there are as many as threads, so one is always free
        try:
            return process.analyse(job)
        except Exception as error:  # it did not start, or gave an answer that makes no sense
            return {"problem": _in_words(error)}
        finally:
            idle.put(process)

    rows = _side_by_side(elsewhere if processes else _analyse, jobs, workers)
    try:
        with tqdm(desc="Stars", total=len(jobs), unit="star", disable=not jobs) as bar:
            for k, row in rows:
                bar.update()
                if row.get("problem"):
                    _say(f"Gaia DR4 {jobs[k]['source_id']}: {row['problem']}")
                yield k, row
    finally:
        rows.close()
        for process in processes:
            process.stop()


class _Process:
    """Another Python that analyses stars. It starts with the first one.

    ``task`` names the function that turns a job into an answer, as ``module:function``.
    """

    # sys.path is passed on, so that both use the same copy of VariXP.
    COMMAND = (
        "import json, sys; sys.path[:] = json.loads(sys.argv[1]); "
        "from varixp.batches import _serve; _serve(sys.argv[2])"
    )

    def __init__(self, task: str = "varixp.batches:_analyse"):
        self.task = task
        self.process: subprocess.Popen | None = None
        self.stopped = False

    def _start(self) -> subprocess.Popen:
        # In a group of its own, Ctrl-C reaches only the parent, which then stops this process.
        if sys.platform == "win32":
            group = {"creationflags": subprocess.CREATE_NO_WINDOW}
        else:
            group = {"process_group": 0}
        return subprocess.Popen(
            [sys.executable, "-c", self.COMMAND, json.dumps([str(p) for p in sys.path]), self.task],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env={**os.environ, **ONE_THREAD, "MPLBACKEND": "Agg"},
            text=True,
            **group,
        )

    def analyse(self, job: dict) -> dict:
        answer = ""
        if not self.stopped:
            if self.process is None or self.process.poll() is not None:
                self.process = self._start()
                if self.stopped:  # by Ctrl-C, while it was starting
                    self.process.kill()
            with suppress(OSError, ValueError):  # it died, or stop() closed the pipe
                self.process.stdin.write(json.dumps(job) + "\n")
                self.process.stdin.flush()
                answer = self.process.stdout.readline()
        if answer:
            return json.loads(answer)
        code = None if self.stopped else self.process.wait()
        return {
            "problem": f"The process that analysed this star ended (exit code {code}). The usual "
            "cause is too little memory: use fewer workers."
        }

    def stop(self) -> None:
        self.stopped = True
        if self.process is not None:
            self.process.kill()
            self.process.wait()


def _serve(task: str = "varixp.batches:_analyse") -> None:
    """The other end of :class:`_Process`: one job per line comes in, one row per line goes out."""
    from . import export, source  # noqa: F401  (slow, and not part of the first star's time)

    module, name = task.split(":")
    function = getattr(import_module(module), name)
    replies = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)  # what a library prints goes to stderr and does not mix with the rows
    with suppress(OSError):  # the parent is gone
        for line in sys.stdin:
            print(json.dumps(function(json.loads(line))), file=replies, flush=True)


# ---------------------------------------------------------------------------------------- one star


def _analyse(job: dict) -> dict:
    """The row of one star. It is kept on disk if nothing went wrong and nothing is missing."""
    from .io import cache
    from .plot import passing_figures

    begin, folder = time.perf_counter(), Path(job["folder"])
    row, notes, lost = {}, [], []
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        try:
            for name in (RESULT, CURVE, *FIGURES):  # from other settings
                (folder / name).unlink(missing_ok=True)
            with passing_figures():
                _measure(job, folder, row, notes, lost)
        except Exception as error:
            row["problem"] = _in_words(error)
    # VariXP's own warnings. Those of other packages have classes of their own.
    notes = [str(w.message) for w in raised if w.category is UserWarning] + lost + notes
    row["warnings"] = " ".join(dict.fromkeys(notes))
    row["seconds"] = round(time.perf_counter() - begin, 1)
    row = {name: _plain(value) for name, value in row.items()}
    if not row.get("problem") and not lost:
        text = json.dumps({"settings": job["settings"], "row": row}, indent=1)
        try:
            cache.replace(folder / RESULT, lambda temporary: temporary.write_text(text, "utf-8"))
        except OSError as error:
            row["problem"] = f"The result could not be kept. {_in_words(error)}"
    return row


def _plain(value):
    """A value that JSON can hold. Infinite and undefined numbers become None."""
    value = value.item() if hasattr(value, "item") else value
    return None if isinstance(value, float) and not abs(value) < float("inf") else value


def _in_words(error: Exception) -> str:
    import requests

    from .io import ArchiveError

    kind = type(error).__name__
    if isinstance(error, requests.RequestException):
        return f"A download failed ({kind}). Check the connection and try again."
    if isinstance(error, MemoryError):
        return "There was too little memory for this star. Use fewer workers."
    text = str(error.args[0] if isinstance(error, KeyError) and error.args else error)
    if isinstance(error, (KeyError, ValueError, OSError, ArchiveError)) and " " in text:
        return text  # a sentence, and not just the name of a missing column
    return f"VariXP failed with {kind}{': ' if text else ''}{text}. Please report this star."


def _measure(job: dict, folder: Path, row: dict, notes: list[str], lost: list[str]) -> None:
    """Fill ``row`` step by step, so that a problem in a late step leaves the earlier results."""
    from . import plot
    from .export import save
    from .model import Eclipses

    settings, source_id = job["settings"], job["source_id"]
    star, infrared = _open(source_id, settings, job["requests"], lost)
    row.update(_catalogue(star, settings["period"]))
    basis = result = failure = None
    try:
        basis = _pattern(star, settings, notes) if settings["fit"] else None
        result = star.fit(basis) if basis else None
    except ValueError as error:  # often too few transits, which still make a light curve
        failure = error
    curve = result.lightcurves() if result else star.lightcurves()
    save(curve, folder / CURVE)
    row.update(_brightness(curve, star.n_transits))
    if failure:
        raise failure
    if result:
        verdict = result.verdict
        row.update(pattern=basis.name, colour_change=verdict.supported)
        row.update(gain=round(float(verdict.gain), 5), p_value=float(verdict.p_value))
        notes += verdict.warnings
    if settings["figures"] and result:
        result.dashboard(folder / "dashboard.png")
        result.report(folder / "report.html", animation=False)
    elif settings["figures"]:
        plot.save(plot.plot_light_curve(curve), folder / "lightcurve.png")

    options = {"infrared": infrared}
    if job["no_dust_map"] and not settings["file"]:
        options["extinction"] = None
        lost.append(f"{job['no_dust_map']} The extinction comes from the spectrum alone.")
    if settings["binary"] and isinstance(basis, Eclipses):
        pair = result.binary_parameters(**options)
        row.update(_values(pair.summary, TWO_STARS))
        notes += pair.warnings
        if settings["figures"]:
            plot.save(plot.plot_binary(pair), folder / "binary.png")
    elif settings["parameters"]:
        found = star.parameters(**options)
        row.update(_values(found.summary, ONE_STAR))
        notes += found.warnings
        if settings["figures"]:
            figure = plot.plot_parameters(found, star.esa_parameters)
            plot.save(figure, folder / "parameters.png")
    elif settings["binary"]:
        notes.append(NOT_ECLIPSING)


def _open(source_id: int, settings: dict, requests: int, lost: list[str]):
    """The star with all that its analysis needs, and its infrared magnitudes."""
    from . import io
    from .source import Source, load

    if settings["file"]:
        options = {name: value for name, value in settings["load"].items() if name != "source"}
        epochs = io.read_epochs(settings["file"][0], [source_id])
        return Source(epochs, source_id, use_archive=False, **options), {}
    star = load(source_id, **settings["load"])
    found = _ask_archive(source_id, settings, requests, lost)
    for name, value in found.items():
        setattr(star, name, value)  # so that the star does not ask again
    return star, found.get("infrared", {})


def _ask_archive(source_id: int, settings: dict, requests: int, lost: list[str]) -> dict:
    """Everything else about a star, several requests at a time because each can take a minute.

    What the Archive does not have is empty. What it could not deliver is also listed in ``lost``.
    """
    from concurrent.futures import ThreadPoolExecutor

    from . import io

    answers = {}

    def near(source_id):
        answers["summary"].result()  # it holds the position, which must not be asked for twice
        return io.fetch_neighbours(source_id)

    asks = {"variability": (io.fetch_variability, []), "summary": (io.fetch_source, {})}
    if settings["fit"]:
        asks["photometry"] = (io.fetch_photometry, None)
        asks["neighbours"] = (near, [])
    if settings["parameters"] or settings["binary"]:
        asks["mean_spectrum"] = (io.fetch_mean_spectrum, None)
        asks["infrared"] = (io.fetch_infrared, {})
        if settings["parameters"] and settings["figures"]:
            asks["esa_parameters"] = (io.fetch_esa_parameters, {})
    if "infrared" in asks:
        requests -= 1  # that one makes two by itself
    with ThreadPoolExecutor(max(requests, 1)) as pool:
        for name, (ask, _) in asks.items():  # the summary before the neighbours
            answers[name] = pool.submit(ask, source_id)
    found = {}
    for name, answer in answers.items():
        found[name] = asks[name][1]
        try:
            found[name] = answer.result()
        except KeyError:
            pass  # Gaia has none
        except (io.ArchiveError, OSError) as error:
            if name == "variability" and settings["fit"] and not settings["period"]:
                raise  # without it, a star with a period would pass for one without
            lost.append(f"Continuing without {LOST[name]}. {_in_words(error)}")
    return found


def _catalogue(star, period: float | None) -> dict:
    """Brightness and colour, and what Gaia's variability tables say."""
    listed = star.variability
    kind = next((r["kind"] for r in listed if r["kind"] != "classifier result"), None)
    known = next((r["period"] for r in listed if r.get("period")), None)
    return {
        "g_mag": star.summary.get("phot_g_mean_mag"),
        "bp_rp": star.summary.get("bp_rp"),
        "class": kind or next((r["class"] for r in listed if r.get("class")), None),
        "period": period or known,
    }


def _pattern(star, settings: dict, notes: list[str]):
    """The pattern of change to fit, or None if no period is known."""
    from .model import Smooth

    if settings["period"]:
        return star.timebasis(settings["period"], settings["epoch"])
    try:
        return star.timebasis()
    except LookupError:
        if settings["without_period"] == "smooth":
            return Smooth("auto")
        notes.append(NO_PERIOD)
        return None


def _brightness(curve, n_transits: int) -> dict:
    """Transits and visits behind the light curve, its amplitudes and its errors."""
    import numpy as np

    from .core import visit_labels

    used = curve.used
    out = {
        "transits": int(used.sum()),
        "visits": len(np.unique(visit_labels(curve.time[used]))),
        "rejected": n_transits - int(used.sum()),
    }
    for k, colour in enumerate(("blue", "red")):
        flux, error = curve.flux[used, k], curve.error[used, k]
        seen = np.isfinite(flux) & (flux > 0)
        if not seen.any():
            continue
        if curve.model is None:
            low, high = np.percentile(flux[seen], [5, 95])
        else:
            low, high = curve.model[:, k].min(), curve.model[:, k].max()
        if low > 0:
            out[f"amplitude_{colour}"] = round(2.5 * float(np.log10(high / low)), 4)
        typical = MAGNITUDE * np.median(error[seen] / flux[seen])
        out[f"error_{colour}"] = round(float(typical), 4)
    return out


def _values(summary: dict, names: Iterable[str]) -> dict:
    """Median and limits of each quantity, to five digits."""
    return {
        name + end: float(f"{value:.5g}")
        for name in names
        if name in summary
        for value, end in zip(summary[name], ("", "_low", "_high"), strict=True)
    }
