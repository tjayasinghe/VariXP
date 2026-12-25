"""Measure how much the colour of constant stars seems to change, for ``varixp.screen``.

    python scripts/measure_screen.py WORKDIR EPOCHS.parquet [EPOCHS.parquet ...]

Each file holds the epoch spectra of many stars, such as a block of ESA's bulk files. The script

1. measures the signs of a change in every star (:mod:`varixp.products.signs`), kept in WORKDIR,
2. asks the Gaia Archive which of them its variability analysis calls constant (the column
   ``phot_variable_flag`` is NON_VARIABLE), and which have a disturbing neighbour, kept as well,
3. measures the spread of each sign among the constant stars without such a neighbour, by brightness
   and then by colour, and how often they reach each sum of the three signs,
4. does this on one half of the stars and prints how often the other half gets each score,
5. writes the table for all of them to ``src/varixp/data/screen.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from datetime import date
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from varixp.io import ArchiveError, schema
from varixp.io.archive import look_up, tap
from varixp.products.signs import COMPARED, in_sigma, share_of_constant_stars
from varixp.quality import disturbing
from varixp.screens import FAINTEST, measure_star

OUTPUT = Path(__file__).parents[1] / "src/varixp/data/screen.json"
G_EDGES = (0, 9.5, 11, 12, 13, 14, 14.8, 15.4, FAINTEST)
COLOUR_EDGES = (-9, 0.65, 0.8, 0.95, 1.15, 1.4, 1.75, 9)
SHARES = (1, 0.7, 0.5, 0.3, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01, 0.005, 0.003)
FEWEST_VISITS = 15
WORKERS, REQUESTS = 6, 3


def signs_of(job: tuple[str, int, int]) -> list[dict]:
    """The signs of the stars of a file whose numbers lie between two limits."""
    path, first, last = job
    warnings.simplefilter("ignore")
    filters = [("source_id", ">=", first), ("source_id", "<=", last)]
    frame = pq.read_table(path, filters=filters).to_pandas()
    rows = []
    for star, part in frame.groupby("source_id"):
        try:
            normal = schema.normalise(part, schema.provenance("local", path))
            g, colour, signs = measure_star(int(star), normal)
        except ValueError:  # no calibration, or no usable transits
            continue
        if signs is not None:
            rows.append({"source_id": int(star), "g_mag": g, "bp_rp": colour} | asdict(signs))
    return rows


def measure(paths: list[Path], work: Path) -> pd.DataFrame:
    """Step 1, for the files that are not done yet."""
    frames = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for path in paths:
            kept = work / f"signs_{path.stem}.parquet"
            if not kept.exists():
                ids = np.unique(pq.read_table(path, columns=["source_id"])["source_id"].to_numpy())
                parts = np.array_split(ids, max(len(ids) // 60, 1))
                jobs = [(str(path), int(p[0]), int(p[-1])) for p in parts]
                rows = [row for found in pool.map(signs_of, jobs) for row in found]
                pd.DataFrame(rows).to_parquet(kept)
                print(f"{path.name}: {len(rows)} of {len(ids)} stars", flush=True)
            frames.append(pd.read_parquet(kept))
    return pd.concat(frames, ignore_index=True).drop_duplicates("source_id", ignore_index=True)


def facts(stars: pd.DataFrame, work: Path) -> pd.DataFrame:
    """Step 2: ``constant`` and ``disturbed`` for each star."""

    def ask(part: np.ndarray) -> pd.DataFrame | None:
        kept = work / f"facts_{part[0]}_{part[-1]}.parquet"
        if kept.exists():
            return pd.read_parquet(kept)
        try:
            flags = tap(
                "SELECT source_id, phot_variable_flag FROM gaiadr4.gaia_source "
                f"WHERE source_id IN ({','.join(map(str, part))})"
            ).set_index("source_id")
            near = look_up(part)["neighbours"]
            found = pd.DataFrame({"constant": flags["phot_variable_flag"] == "NON_VARIABLE"})
            found["disturbed"] = near.map(lambda n: len(disturbing(n)) > 0).reindex(found.index)
        except ArchiveError as error:
            print(error, flush=True)
            return None
        found.reset_index().to_parquet(kept)
        return found.reset_index()

    ids = np.sort(stars["source_id"].to_numpy())
    with ThreadPoolExecutor(REQUESTS) as pool:
        found = list(pool.map(ask, np.array_split(ids, max(len(ids) // 130, 1))))
    if missing := sum(f is None for f in found):
        sys.exit(f"{missing} of {len(found)} questions to the Archive failed. Run this again.")
    return stars.merge(pd.concat(found, ignore_index=True), on="source_id")


def compare(stars: pd.DataFrame) -> dict:
    """Step 3: the table for ``varixp.products.signs``."""
    table: dict = {}
    left = {name: stars[name].to_numpy() for name in COMPARED}
    for axis, edges in (("g_mag", G_EDGES), ("bp_rp", COLOUR_EDGES)):
        x = stars[axis].to_numpy()
        bins = [(x > a) & (x <= b) for a, b in pairwise(edges)]
        own: dict = {"at": [round(float(np.median(x[b])), 3) for b in bins]}
        own["stars"] = [int(b.sum()) for b in bins]
        for name in COMPARED:
            spread = np.array([np.percentile(left[name][b], [16, 50, 84]) for b in bins]).T
            own[name] = spread.round(4).tolist()
            low, middle, high = (np.interp(x, own["at"], row) for row in own[name])
            v = left[name] - middle
            left[name] = np.where(v > 0, v / (high - middle), v / (middle - low))
        table[axis] = own
    total = np.sort(np.sqrt(sum(np.maximum(left[name], 0) ** 2 for name in COMPARED)))
    at = np.quantile(total, 1 - np.array(SHARES)) + 1e-6 * np.arange(len(SHARES))
    start = np.quantile(total, 0.99)
    table["chance"] = {
        "total": at.round(4).tolist(),
        "share": list(SHARES),
        "scale": round(float(np.mean(total[total > start] - start)), 4),
    }
    return table


def shares(stars: pd.DataFrame, table: dict) -> np.ndarray:
    g, colour = stars["g_mag"].to_numpy(), stars["bp_rp"].to_numpy()
    sigmas = [in_sigma(name, stars[name].to_numpy(), g, colour, table) for name in COMPARED]
    return share_of_constant_stars(np.array(sigmas), table)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workdir", type=Path)
    parser.add_argument("epochs", type=Path, nargs="+")
    args = parser.parse_args()
    args.workdir.mkdir(parents=True, exist_ok=True)

    stars = facts(measure(args.epochs, args.workdir), args.workdir)
    print(f"{len(stars)} stars, {int(stars['disturbed'].eq(True).sum())} with a close neighbour")
    chosen = stars[
        stars["constant"]
        & stars["disturbed"].eq(False)
        & stars["bp_rp"].notna()
        & (stars["g_mag"] <= FAINTEST)
        & (stars["n_visits"] >= FEWEST_VISITS)
    ].reset_index(drop=True)
    half = chosen["source_id"].to_numpy() // 7 % 2 == 0
    share = np.empty(len(chosen))
    for side in (half, ~half):
        share[side] = shares(chosen[side], compare(chosen[~side]))
    print(f"{len(chosen)} constant stars. Share of the other half that gets")
    for limit in (0.1, 0.03, 0.01, 0.003, 0.001):
        print(f"  a chance below {limit:g}: {np.mean(share < limit):.5f}")

    table = {
        "about": "Signs of a change of colour in constant stars, by scripts/measure_screen.py",
        "created": date.today().isoformat(),
        "stars": len(chosen),
        **compare(chosen),
    }
    OUTPUT.write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
