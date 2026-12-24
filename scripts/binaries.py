"""Test VariXP's two-star fit on 147 eclipsing binaries with published temperatures and radii.

    python scripts/binaries.py [--group first main LAMOST hot] [--dust map|published|spectrum]

The stars, in ``binaries.csv``, are well-separated double-lined binaries that Gaia DR4 also lists as
eclipsing, at the same period or at half of it (column ``double``), in four groups:

* ``first``: 50 of Eker et al. (2014, PASA 31, e024), used while VariXP was developed. More of that
  catalogue qualify, but rounded Gaia numbers lost them during the search, whatever their fit.
* ``main``: 63 others up to 20,000 K, from that catalogue, Eker et al. (2020, MNRAS 496, 3887),
  DEBCat (Southworth 2015) and Xiong et al. (2023, AJ 165, 30, table 2). They tested VariXP after
  its rules were fixed, and showed a fault in its search. Then both groups set its errors.
* ``LAMOST``: 28 of table 3 of Xiong et al., whose values all come from one survey.
* ``hot``: 6 above 20,000 K, where Gaia's spectra say little about the temperature.

Values come from Eker et al. (2020) where that catalogue has them. The figure shows the first two
groups. By default the dust comes from VariXP's dust map. ``--dust published`` takes the extinctions
of Eker et al. (2020), mostly from older maps, and leaves out stars without one, and ``--dust
spectrum`` uses neither. The table also holds Gaia's eclipse times, the parallax with ESA's
correction (from DR3 for the few without one in DR4), and 2MASS and WISE magnitudes, without those
taken during an eclipse. VariXP needs ESA's calibration file for this, see the README.
"""

import argparse
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")  # many stars run side by side
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import varixp as vx
from varixp.plot import style as st
from varixp.sed import load_grid
from varixp.sed.dustmap import download_dust_map, dust_map_path
from varixp.sed.response import response

NAMES = ("teff1", "teff2", "radius1", "radius2")
SWAPPED = ("teff2", "teff1", "radius2", "radius1")


def fit(job):
    star, dust_from = job
    warnings.simplefilter("ignore")
    try:
        source = vx.load(star["source_id"])
        source.summary = {"ruwe": star["ruwe"]}  # spares a slow query
        basis = vx.Eclipses.from_gaia(**star)
        result = source.fit(basis.doubled() if star["double"] else basis, n_null=19)
        dust = "map" if dust_from == "map" else None
        if dust_from == "published":
            dust = star["a0"], max(star["a0_error"], 0.02)
        infrared = {n: (star[n], star[f"{n}_error"]) for n in ("J", "H", "Ks", "W1", "W2")}
        known = np.isfinite(star["parallax"])
        parallax = (star["parallax"], star["parallax_error"]) if known else None
        pair = result.binary_parameters(extinction=dust, parallax=parallax, infrared=infrared)
    except (LookupError, ValueError, OSError) as error:
        return {"name": star["name"], "problem": str(error)[:80]}
    out = {"name": star["name"], "group": star["group"], "fitted_a0": pair["a0"]}
    out["flagged"] = any(
        "misses the" in w or "astrometry" in w or "third star" in w for w in pair.warnings
    )
    fitted = np.array([pair[n] for n in NAMES])
    error = [(pair.summary[n][2] - pair.summary[n][1]) / 2 for n in NAMES]

    def misses(names):  # the catalogue may number the stars the other way round
        return np.abs(np.log(fitted / [star[n] for n in names])) @ [2, 2, 1, 1]

    order = min((NAMES, SWAPPED), key=misses)
    for name, value, spread, known in zip(NAMES, fitted, error, order, strict=True):
        out |= {f"fit_{name}": value, f"fit_{name}_error": spread}
        out |= {name: star[known], f"{name}_error": star[f"{known}_error"]}
    return out


def collect(stars, name):
    """Published value, its error, fitted value and its error, for both stars of each binary."""
    columns = ("{}{}", "{}{}_error", "fit_{}{}", "fit_{}{}_error")
    return [np.concatenate([stars[c.format(name, k)] for k in (1, 2)]).astype(float)
            for c in columns]  # fmt: skip


def report(stars, label):
    print(f"\n{label}: {len(stars)} binaries")
    for name in ("teff", "radius"):
        known, known_error, value, error = collect(stars, name)
        miss = 100 * (value / known - 1)
        middle = np.median(miss)
        size = np.abs(value - known) / np.hypot(error, np.nan_to_num(known_error))
        print(
            f"  {name:7s} {middle:+.1f}% +- {1.48 * np.median(np.abs(miss - middle)):.1f}%, "
            f"within 5%: {np.mean(np.abs(miss) < 5):.0%}, "
            f"within 10%: {np.mean(np.abs(miss) < 10):.0%}, "
            f"within 1 and 2 errors: {np.mean(size < 1):.0%} and {np.mean(size < 2):.0%}"
        )
    ratio = stars.fit_teff2 / stars.fit_teff1 / (stars.teff2 / stars.teff1) - 1
    middle = np.median(ratio)
    print(
        f"  temperature ratio {100 * middle:+.1f}% "
        f"+- {148 * np.median(np.abs(ratio - middle)):.1f}%"
    )
    total = (stars.fit_radius1 + stars.fit_radius2) / (stars.radius1 + stars.radius2) - 1
    print(f"  sum of both radii within 10%: {np.mean(np.abs(total) < 0.1):.0%}")


def figure(stars, path):
    with st.style(8.5):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex="col", layout="constrained",
                                 height_ratios=(2.3, 1))  # fmt: skip
        for (top, low), name, label, unit in zip(
            axes.T, ("teff", "radius"), ("Temperature", "Radius"), ("K", r"R$_\odot$"), strict=True
        ):
            for flagged, color, text in (
                (False, st.BLUE, "No warning of a third star or a misfit"),
                (True, st.ORANGE, "With such a warning"),
            ):
                known, known_error, value, error = collect(stars[stars.flagged == flagged], name)
                look = {"fmt": "o", "ms": 4, "color": color, "mec": st.SURFACE, "mew": 0.6,
                        "elinewidth": 0.7}  # fmt: skip
                top.errorbar(known, value, error, known_error, label=text, **look)
                miss, total = 100 * (value / known - 1), 100 * np.hypot(error, known_error) / known
                near = np.abs(miss) < 35
                low.errorbar(known[near], miss[near], total[near], **look)
                for sign, marker in ((1, "^"), (-1, "v")):  # beyond the panel
                    far = ~near & (np.sign(miss) == sign)
                    low.plot(known[far], np.full(far.sum(), 31 * sign), marker, ms=5, color=color)
            known = collect(stars, name)[0]
            ends = np.array([0.85 * known.min(), 1.15 * known.max()])
            top.plot(ends, ends, color=st.MUTED, lw=0.9, zorder=0)
            low.axhline(0, color=st.MUTED, lw=0.9, zorder=0)
            ticks = (4000, 6000, 10000, 16000) if name == "teff" else (0.5, 1, 2, 4, 10, 20)
            top.set(xscale="log", yscale="log")
            for set_ticks in (low.set_xticks, top.set_yticks):
                set_ticks(ticks, [f"{t:,}" for t in ticks])
            top.minorticks_off(), low.minorticks_off()
            top.set(xlim=ends, ylim=ends, ylabel=f"VariXP ({unit})")
            low.set(ylim=(-35, 35), yticks=(-20, 0, 20), xlabel=f"Published ({unit})")
            low.set_ylabel("Difference (%)")
            top.set_title(label, loc="left", weight="bold")
            st.dress(top), st.dress(low)
        axes[0, 0].legend(frameon=False, loc="upper left", fontsize=7.5)
        fig.savefig(path, dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    groups = ("first", "main", "LAMOST", "hot")
    parser.add_argument("--group", nargs="+", choices=groups, default=groups)
    parser.add_argument("--stars", type=int, help="use only the first N")
    parser.add_argument("--dust", choices=("map", "published", "spectrum"), default="map")
    parser.add_argument("--workers", type=int, default=12, help="each needs about 1 GB of memory")
    parser.add_argument("--figure", type=Path, default=Path("binaries.png"))
    args = parser.parse_args()
    stars = pd.read_csv(Path(__file__).with_name("binaries.csv"))
    if args.dust == "published":
        stars = stars[stars.a0.notna()]
    stars = stars[stars.group.isin(args.group)].head(args.stars or None)
    load_grid(), response()  # once, before the processes start
    if args.dust == "map" and not dust_map_path().is_file():
        download_dust_map()
    jobs = [(star, args.dust) for star in stars.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as pool:
        found = pd.DataFrame(list(pool.map(fit, jobs)))
    if "problem" in found:
        print(found.loc[found.problem.notna(), ["name", "problem"]].to_string(index=False))
        found = found[found.problem.isna()]
    found["flagged"] = found.flagged.astype(bool)
    shown = ["name", *(c for n in NAMES for c in (n, f"fit_{n}", f"fit_{n}_error")), "flagged"]
    print(found[shown].round(2).to_string(index=False))
    for group in found.group.unique():
        few = found[found.group == group]
        report(few[~few.flagged], f"{group}, no warning of a third star or a misfit")
        report(few, f"{group}, all")
    shown = found[found.group.isin(("first", "main"))]
    if len(shown):
        report(shown[~shown.flagged], "first and main, no warning of a third star or a misfit")
        figure(shown, args.figure)
        print(args.figure)


if __name__ == "__main__":
    main()
