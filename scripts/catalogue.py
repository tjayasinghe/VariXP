"""Build VariXP's first catalogue of eclipsing binaries: both temperatures and radii of 141 systems.

    python scripts/catalogue.py [--workers 8] [--stars N]

Reads ``catalogue/stars.csv``, fits every system and writes ``catalogue/binaries.csv``. Each fit is
kept in ``out/catalogue``, so a stopped run goes on where it left off. Delete that folder to
fit everything again. ``catalogue/README.md`` explains the selection, the columns and the limits.

The rules below (cuts, flags, quality) were written before any of these systems was fitted, except
the flag ``mass``, whose limit comes from the test binaries of ``binaries.py``. A flag never removes
a system.
"""

import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # many stars run side by side
import numpy as np
import pandas as pd

import varixp as vx
from varixp.sed import load_grid
from varixp.sed.binary import usual_mass
from varixp.sed.dustmap import download_dust_map, dust_map_path
from varixp.sed.response import response

ROOT = Path(__file__).resolve().parents[1]
STARS, TABLE = ROOT / "catalogue" / "stars.csv", ROOT / "catalogue" / "binaries.csv"
FITS = ROOT / "out" / "catalogue"

HOT, COOL = 20_000, 4_000  # K, the range in which the model atmospheres were tested
MIN_PARALLAX_SNR = 10
MASS_LIMIT = 0.1  # dex. 3 of 95 test binaries lie beyond it, and all 3 fits are wrong by over 10%
MIN_CYCLES, MIN_OUTSIDE = 3, 10  # in the middle half of each eclipse, and outside both

# What VariXP's warnings mean for a system. Every warning must be listed here.
WARNINGS = {
    "The stars are close": "close",
    "Only one deep eclipse": "one_deep_eclipse",
    "Fewer than two spectra": "few_in_eclipse",
    "No spectrum was taken half": "few_in_eclipse",
    "No secondary eclipse was found": "few_in_eclipse",
    "Both eclipses are much deeper": "third_star",
    "The model misses the brightness": "misfit",
    "The best model misses the spectrum": "misfit",
    "Gaia's astrometry is disturbed": "astrometry",
    "The eclipses allow a ratio": "radius_ratio",
    "The spectrum does not fit the dust map": "dust",
    "The extinction comes from the spectrum alone": "dust",
    "The star may lie beyond the last star": "dust",
}
SEVERE = (
    "period",
    "close",
    "one_deep_eclipse",
    "few_in_eclipse",
    "third_star",
    "misfit",
    "astrometry",
    "hot",
    "cool",
    "parallax",
    "mass",
)
MILD = ("radius_ratio", "dust")  # these leave the temperatures, or most of the result, in order
VALUES = {  # name in the catalogue: digits
    "teff1": 0, "teff2": 0, "teff_ratio": 4, "radius1": 4, "radius2": 4, "radius_ratio": 4,
    "relative_radius1": 4, "relative_radius2": 4, "luminosity1": 4, "luminosity2": 4,
    "a0": 3, "distance": 1, "inclination": 2, "eccentricity": 4,
}  # fmt: skip


def cycles(star, epochs):
    """Different cycles seen in the middle half of each eclipse, and transits outside both."""
    times = epochs[["bp_obs_time", "rp_obs_time"]].to_numpy(float)
    times = times[np.isfinite(times).all(1)]
    outside, counts = np.ones(len(times), bool), []
    for name in ("primary", "secondary"):
        width = star[f"derived_{name}_ecl_duration"]
        offset = (times - star["reference_time"]) * star["frequency"]
        offset -= star[f"derived_{name}_ecl_phase"]
        cycle = np.rint(offset)
        distance = np.abs(offset - cycle)
        core = (distance <= width / 4).all(1)
        outside &= (distance > width / 2).all(1)
        counts.append(len(np.unique(cycle[core, 0])))
    return *counts, int(outside.sum())


def fit(star):
    path = FITS / f"{star['source_id']}.json"
    if path.exists():
        return json.loads(path.read_text())
    warnings.simplefilter("ignore")
    out = {"source_id": star["source_id"]}
    try:
        source = vx.load(star["source_id"])
        source.summary = {name: star[name] for name in ("ra", "dec", "ruwe")}
        out["cycles1"], out["cycles2"], out["outside"] = cycles(star, source.epochs)
        analysis = source.fit(vx.Eclipses.from_gaia(**star), n_null=19)
        infrared = {n: (star[n], star[f"{n}_error"]) for n in ("J", "H", "Ks", "W1", "W2")}
        infrared = {n: value for n, value in infrared.items() if np.isfinite(value).all()}
        known = np.isfinite(star["parallax"])
        parallax = (star["parallax"], star["parallax_error"]) if known else None
        pair = analysis.binary_parameters(parallax=parallax, infrared=infrared)
    except (LookupError, ValueError, OSError) as error:
        return out | {"problem": str(error)[:200]}  # not kept, so the next run tries again
    out["summary"] = {name: list(value) for name, value in pair.summary.items()}
    out["warnings"] = pair.warnings
    out["map_a0"] = None if pair.dust_map is None else pair.dust_map.value
    out["spectrum_misfit"] = float(pair.model.single.model_error)
    out["n_spectra"] = len(source.epochs)
    FITS.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(out))
    temporary.replace(path)
    return out


def mass_excess(summary):
    """Total mass that the orbit needs, relative to what such stars usually weigh, in dex."""
    usual = 0
    for k in (1, 2):
        usual += 10 ** usual_mass(*(np.log10(summary[f"{n}{k}"][0]) for n in ("teff", "radius")))
    return float(np.log10((summary["mass1"][0] + summary["mass2"][0]) / usual))


def flags(star, found):
    """True or False for each flag of a fitted system."""
    raised = dict.fromkeys((*SEVERE, *MILD), False)
    for text in found["warnings"]:
        names = [flag for phrase, flag in WARNINGS.items() if phrase in text]
        if not names:
            raise ValueError(f"No flag stands for this warning: {text}")
        raised[names[0]] = True
    teff = [found["summary"][f"teff{k}"][0] for k in (1, 2)]
    raised["hot"], raised["cool"] = max(teff) > HOT, min(teff) < COOL
    raised["parallax"] = not star["parallax"] > MIN_PARALLAX_SNR * star["parallax_error"]
    raised["astrometry"] |= not np.isfinite(star["ruwe"])
    raised["mass"] = abs(mass_excess(found["summary"])) > MASS_LIMIT
    raised["period"] = star["period_check"] in ("other", "unclear")
    return raised


def row(star, found):
    raised = flags(star, found)
    severe, mild = (any(raised[name] for name in names) for names in (SEVERE, MILD))
    out = {"source_id": star["source_id"], "name": star["name"]}
    out |= {name: star[name] for name in ("ra", "dec", "g", "bp_rp")}
    out["period"] = round(1 / star["frequency"], 7)
    out["quality"] = "C" if severe else "B" if mild else "A"
    for name, digits in VALUES.items():
        for value, end in zip(found["summary"][name], ("", "_low", "_high"), strict=True):
            out[name + end] = round(value, digits) if digits else round(value)
    out["map_a0"] = None if found["map_a0"] is None else round(found["map_a0"], 3)
    out["mass_excess"] = round(mass_excess(found["summary"]), 3)
    out |= {name: star[name] for name in ("parallax", "parallax_error", "ruwe")}
    out |= {name: found[name] for name in ("cycles1", "cycles2", "outside")}
    same = ("vsx_type", "vsx_period", "period_check", "outer_period", "outer_period_error")
    out |= {name: star[name] for name in same}
    return out | {f"flag_{name}": int(value) for name, value in raised.items()}


def report(table):
    print(f"\n{len(table)} systems: " + ", ".join(
        f"{(table.quality == q).sum()} of quality {q}" for q in "ABC"
    ))  # fmt: skip
    left = np.ones(len(table), bool)
    for name in (*SEVERE, *MILD):
        flag = table[f"flag_{name}"].to_numpy(bool)
        left &= ~flag
        print(f"  {name:17s} raised for {flag.sum():3d}, {left.sum():3d} left without any so far")
    shown = ["source_id", "g", "period", "quality", "teff1", "teff2", "radius1", "radius2", "a0"]
    good = table[table.quality != "C"]
    print(good[shown].round(3).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=8, help="each needs about 1 GB of memory")
    parser.add_argument("--stars", type=int, help="use only the first N, and write no table")
    args = parser.parse_args()
    stars = pd.read_csv(STARS).head(args.stars or None)
    load_grid(), response()  # once, before the processes start
    if not dust_map_path().is_file():
        download_dust_map()
    jobs = stars.to_dict("records")  # keeps the 19 digits of source_id, as iterrows would not
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for star, found in zip(jobs, pool.map(fit, jobs), strict=True):
            if "problem" in found:
                print(f"{star['source_id']}: {found['problem']}", flush=True)
                continue
            seen = found["cycles1"], found["cycles2"]
            if min(seen) < MIN_CYCLES or found["outside"] < MIN_OUTSIDE:
                print(f"{star['source_id']}: fails the timing cut, {seen}, {found['outside']}")
            rows.append(row(star, found))
    table = pd.DataFrame(rows)
    report(table)
    if args.stars is None and len(table) == len(stars):
        table.to_csv(TABLE, index=False, lineterminator="\n")
        print(TABLE)


if __name__ == "__main__":
    main()
