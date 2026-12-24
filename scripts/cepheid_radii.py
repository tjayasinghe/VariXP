"""Test VariXP's radii on 65 classical Cepheids, whose radii follow from their periods.

    python scripts/cepheid_radii.py [--stars N] [--dust map|spectrum] [--figure cepheid_radii.png]

The stars, in ``cepheids.csv``, are fundamental-mode Cepheids of Gaia DR4 with periods of 3 to 45
days and parallaxes better than 4%: 8 in each of 8 period bins, picked at random, and the Cepheid of
``benchmarks.py``. Parallaxes include ESA's correction. By default the fit uses VariXP's dust map,
where it reaches far enough. The first run reads about 6 GB from ESA's bulk files.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import varixp as vx
from varixp.plot import style as st
from varixp.sed import CoefficientData, InfraredData, fit_star, load_grid, map_extinction
from varixp.sed.dustmap import download_dust_map, dust_map_path, position
from varixp.sed.response import response

# Zero point at 1 day and slope of log(radius) against log(period), from pulsation parallaxes and
# interferometry, as listed in Table 1 of arXiv:2602.11994.
PUBLISHED = {
    "Moffett & Barnes 1987, constant": (1.110, 0.740),
    "Moffett & Barnes 1987, variable": (1.131, 0.734),
    "Rojo Arellano & Arellano Ferro 1994": (1.125, 0.744),
    "di Benedetto 1994": (1.139, 0.716),
    "Laney & Stobie 1995": (1.821 - 0.751, 0.751),
    "Gieren et al. 1999": (1.146, 0.680),
    "Turner & Burke 2002": (1.071, 0.747),
    "Kervella et al. 2004": (1.091, 0.767),
    "Groenewegen 2007": (1.134, 0.686),
    "Groenewegen 2013": (1.136, 0.651),
    "Gallenne et al. 2017": (1.489 - 0.684 * 0.517, 0.684),
    "Trahin et al. 2021": (1.763 - 0.653 * 0.9, 0.653),
    "Bailleul et al. 2026": (1.133, 0.688),
}
DUSTY = 5.5  # mag
WEAK = 0.25  # mag in G, peak to peak: Cepheids that pulse less may be blended or misclassified


def download(source_id):
    return vx.io.fetch_mean_spectrum(source_id), vx.io.fetch_infrared(source_id)


def fit(job):
    source_id, parallax, (spectrum, infrared), use_map = job
    dust = map_extinction(*position(source_id), parallax) if use_map else None
    star = fit_star(
        CoefficientData.from_esa(spectrum),
        parallax,
        InfraredData.from_magnitudes(infrared),
        None if dust is None or dust.beyond else dust,
        n_steps=600,
    )
    names = ("teff", "a0", "radius", "distance")
    return {n: star.summary[n][0] for n in names} | {
        "radius_error": (star.summary["radius"][2] - star.summary["radius"][1]) / 2,
        "warnings": len(star.warnings),
    }


def robust_line(x, y):
    """Coefficients of a line and the scatter around it, without outliers beyond 3 sigma."""
    keep = np.ones(len(x), bool)
    for _ in range(8):
        c = np.polyfit(x[keep], y[keep], 1)
        off = y - np.polyval(c, x)
        middle = np.median(off[keep])
        scatter = 1.48 * np.median(np.abs(off[keep] - middle))
        keep = np.abs(off - middle) < 3 * scatter
    return c, scatter


def figure(stars, line, path):
    x, radius = np.log10(stars.period), stars.radius
    weak = stars.amplitude < WEAK
    days = np.linspace(np.log10(3), np.log10(47), 50)
    lines = np.array([a + b * days for a, b in PUBLISHED.values()])
    expected = np.median([a + b * x for a, b in PUBLISHED.values()], axis=0)
    with st.style(8.5):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.5), layout="constrained")
        left.fill_between(10**days, 10 ** lines.min(0), 10 ** lines.max(0), color=st.MUTED,
                          alpha=0.3, lw=0, label="13 published relations")  # fmt: skip
        left.plot(10**days, 10 ** np.polyval(line, days - 1), color=st.INK, lw=1.2,
                  label="VariXP, fitted line")  # fmt: skip
        left.set(xscale="log", yscale="log", xlabel="Period (days)")
        left.set_ylabel(r"Radius (R$_\odot$)")
        left.set_xticks([3, 5, 10, 20, 40], ["3", "5", "10", "20", "40"])
        left.set_yticks([30, 50, 100, 200], ["30", "50", "100", "200"])
        left.minorticks_off()
        right.axhline(1, color=st.MUTED, lw=0.8)
        right.axvline(1, color=st.MUTED, lw=0.8)
        both = np.array([0.75, 1.9])
        right.plot(both, both, color=st.MUTED, lw=0.8, ls="--")
        right.annotate("radius wrong only\nbecause of distance", (1.72, 1.72), (-5, 2),
                       textcoords="offset points", ha="right", color=st.INK2)  # fmt: skip
        right.set(xlabel="Parallax distance / distance from brightness",
                  ylabel="Radius / published radius")  # fmt: skip
        for group, colour, label in (
            (~weak, st.BLUE, "Normal pulsation"),
            (weak, st.ORANGE, f"Weak pulsation (below {WEAK} mag)"),
        ):
            style = {"fmt": "o", "ms": 4.5, "color": colour, "mec": st.SURFACE, "mew": 0.6}
            left.errorbar(stars.period[group], radius[group], stars.radius_error[group],
                          elinewidth=0.8, label=label, **style)  # fmt: skip
            for dusty in (False, True):  # their brightness gives a poor distance
                k = group & ((stars.a0 > DUSTY) == dusty)
                right.errorbar(
                    stars.distance_ratio[k],
                    (radius / 10**expected)[k],
                    (stars.radius_error / 10**expected)[k],
                    elinewidth=0.8,
                    **style | ({"mfc": st.SURFACE, "mec": colour, "mew": 1} if dusty else {}),
                )
        right.plot([], [], "o", ms=4.5, mfc=st.SURFACE, mec=st.BLUE, label=f"A₀ above {DUSTY} mag")
        right.legend(frameon=False, loc="lower right", fontsize=7.5)
        for ax in (left, right):
            st.dress(ax)
        left.legend(frameon=False, loc="upper left", fontsize=7.5)
        left.set_title("Radius against period", loc="left", weight="bold")
        right.set_title("Why some stars miss", loc="left", weight="bold")
        fig.savefig(path, dpi=300)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--stars", type=int, help="use only the first N")
    parser.add_argument("--dust", choices=("map", "spectrum"), default="map")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--figure", type=Path, default=Path("cepheid_radii.png"))
    args = parser.parse_args()
    if args.dust == "map" and not dust_map_path().is_file():
        download_dust_map()
    stars = pd.read_csv(Path(__file__).with_name("cepheids.csv")).head(args.stars or None)
    load_grid(), response()  # once, before the processes start
    with ThreadPoolExecutor(3) as pool:
        inputs = list(pool.map(download, stars.source_id))
    parallax = zip(stars.parallax, stars.parallax_error, strict=True)
    use_map = [args.dust == "map"] * len(stars)
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = zip(stars.source_id, parallax, inputs, use_map, strict=True)
        results = list(pool.map(fit, jobs))
    stars = stars.join(pd.DataFrame(results))
    brightness = stars.g_mag - 1.9 * stars.bp_rp  # free of dust
    x = np.log10(stars.period) - 1
    slope, zero = -3.355, -5.969  # fitted to 474 Cepheids with the same parallaxes
    stars["distance_ratio"] = stars.distance / 10 ** ((brightness - zero - slope * x) / 5 + 1)
    print(stars.drop(columns=["g_mag", "bp_rp"]).round(2).to_string(index=False))
    good = stars[stars.warnings == 0]
    if len(good) < 10:
        return
    x, y = np.log10(good.period.to_numpy()) - 1, np.log10(good.radius.to_numpy())
    line, scatter = robust_line(x, y)
    rng = np.random.default_rng(0)
    picks = rng.integers(0, len(x), (1000, len(x)))
    error = np.std([robust_line(x[k], y[k])[0] for k in picks], axis=0)
    print(f"\n{len(good)} stars without a warning, scatter {230 * scatter:.0f}%")
    print(f"log R = {line[1]:.3f} +- {error[1]:.3f}", end=" ")
    print(f"+ ({line[0]:.3f} +- {error[0]:.3f}) (log P - 1)")
    for name, (a, b) in PUBLISHED.items():
        excess = 10 ** np.median(y - a - b * (x + 1)) - 1
        print(f"  over {name:36s} {100 * excess:+5.1f}%")
    figure(good.reset_index(drop=True), line, args.figure)
    print(args.figure)


if __name__ == "__main__":
    main()
