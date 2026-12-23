"""Measure what GaiaXPy's instrument model leaves behind, using quiet stars.

    python scripts/measure_instrument.py EPOCHS.parquet WORKDIR [--calibration FILE]

EPOCHS is an ESA bulk row group or any epoch table with hundreds of stars. The script

1. picks stars whose total flux hardly varies (colour is not looked at, so that the colour
   scatter of these stars stays an honest test) and caches their design matrices in WORKDIR,
2. learns the RP response correction on half of the bright stars,
3. measures the error that remains on a quarter of the stars, none of them used in step 2,
4. prints how well the result works on the last quarter,
5. learns the final correction from all stars and writes ``src/varixp/data/instrument.json``.

Correction parameters are shrunk towards the mean of their gate and window class, and that mean
towards zero, so a configuration with few transits falls back to the broader value.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from functools import partial
from pathlib import Path

import gaiaxpy
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from varixp.calibration import find_calibration, provenance
from varixp.core import BANDS, Config
from varixp.instrument import (
    build_spectra,
    calibration_group,
    correction_basis,
    local_level,
    response_derivative,
)
from varixp.steady import Stack, solve

OUTPUT = Path(__file__).parents[1] / "src/varixp/data/instrument.json"
KNOTS = [2, 5, 7, 9, 10.5, 12, 13.5, 16, 20, 26, 34, 42, 52]
N_BASIS = len(KNOTS) + 2
GROUPS = [(0, 4), (1, 1), (1, 2), (1, 3), (1, 4)]  # window class, gate
LEARN_LIMIT = 12.6  # stars brighter than this constrain the correction
GROUP_PRIOR, CONFIG_PRIOR = 0.3, 0.03
GAIN_LIMIT = 20  # no gain beyond this pseudo-wavelength, so BP to RP colours stay GaiaXPy's
TRAINING_ERROR = 0.01  # of the local level, so that the faint wings do not dominate
ERROR_BINS = [-3, 3, 5, 7, 9, 11, 13, 15, 17, 20, 24, 28, 32, 36, 40, 44, 48, 52, 63]
CORE = (18, 44)  # pseudo-wavelengths over which the floor is defined
FEW_STARS, FEW_TRANSITS = 5, 200
WORKERS = 6

# ---------------------------------------------------------------------- step 1: quiet stars


def choose(table: pa.Table) -> pd.Series:
    """Approximate G magnitude of quiet stars with at least 50 transits, by source id."""

    def total(name):
        column = table[name].combine_chunks()
        cumulative = np.r_[0, np.cumsum(np.nan_to_num(column.values.to_numpy().astype(float)))]
        offsets = column.offsets.to_numpy()
        return cumulative[offsets[1:]] - cumulative[offsets[:-1]]

    d = pd.DataFrame({"id": table["source_id"].to_numpy()})
    d["f"] = total("bp_flux") + total("rp_flux")
    d = d[d.f > 0]
    g = d.groupby("id").f
    scatter = g.agg(lambda x: 1.4826 * np.median(np.abs(x / np.median(x) - 1)))
    magnitude = 25.6 - 2.5 * np.log10(g.median())
    quiet = (g.size() >= 50) & (scatter < 0.05) & magnitude.between(6.5, 16)
    magnitude = magnitude[quiet].sample(frac=1, random_state=1)
    bright = magnitude[magnitude < 13]
    faint = [magnitude[magnitude.between(m, m + 1, "left")].head(60) for m in (13, 14, 15)]
    return pd.concat([bright, *faint])


def cache(work: Path, calibration: str, part: Path) -> None:
    """Design matrices, their derivatives and the data of every star in ``part``."""
    epochs = pd.read_parquet(part)
    for source_id, frame in epochs.groupby("source_id"):
        built = build_spectra(frame, calibration, quiet_star_corrections=False)
        spectra = next(iter(built.values()))
        for band in BANDS:
            keep = [s for s in spectra if s.band == band and s.good.sum() > 40]
            if len(keep) < 40:
                continue
            np.savez(
                work / f"{source_id}_{band}.npz",
                design=np.array([s.response @ s.basis for s in keep], "f4"),
                slope=np.array([response_derivative(s.response) @ s.basis for s in keep], "f4"),
                flux=[s.flux for s in keep],
                error=[s.error for s in keep],
                good=[s.good for s in keep],
                pwl=[s.pwl for s in keep],
                config=np.array([s.config for s in keep]),
            )


class Star:
    """Cached arrays of one star in one photometer."""

    def __init__(self, work: Path, source_id: int, band: str):
        with np.load(work / f"{source_id}_{band}.npz") as z:
            self.design, self.slope = z["design"].astype(float), z["slope"].astype(float)
            self.good, self.pwl, self.config = z["good"], z["pwl"], z["config"]
            self.flux = np.where(self.good, z["flux"], 0.0)
            self.error = np.where(self.good, z["error"], 1.0)
        group = [calibration_group(Config(*c)) for c in self.config.tolist()]
        known = [GROUPS.index(g) if g in GROUPS else 0 for g in group]
        self.group = np.array(known)
        self.slot = self.group * 14 + self.config[:, 0] * 7 + self.config[:, 1] - 1

    @property
    def basis(self):
        flat = correction_basis(KNOTS, self.pwl.ravel())
        return flat.reshape(*self.pwl.shape, N_BASIS)

    def level(self):
        return np.array([local_level(f, g) for f, g in zip(self.flux, self.good, strict=True)])

    def fit(self, theta=None, extra=0.0, floor=0.0, shift=None):
        """Steady fit after an optional correction. Returns solution and usable transits."""
        design = self.design
        if theta is not None:
            a = theta.reshape(-1, 2, N_BASIS)[self.slot]
            f = np.einsum("tib,tkb->kti", self.basis, a)
            design = design * (1 + f[0][..., None]) + self.slope * f[1][..., None]
        if shift is not None:
            design = design - self.slope * shift[:, None, None]
        error = np.hypot(self.error, extra)
        d = Stack(None, self.flux, error, self.good, design, None, None, None)
        s = solve(d, floor, smooth=False, iterations=15)
        rms = np.sqrt(np.mean(((self.flux - s.model) * self.good) ** 2, axis=1))
        rms /= s.model.max(axis=1)
        return s, (rms < 3 * np.median(rms)) & (np.abs(s.scale - 1) < 0.3)


def each(work, pairs, task, *shared):
    """Run ``task(star, *shared)`` for every (source, band), in parallel."""
    todo = [p for p in pairs if (work / f"{p[0]}_{p[1]}.npz").exists()]
    with ProcessPoolExecutor(WORKERS) as pool:
        return list(pool.map(partial(_run, work, task, shared), todo, chunksize=4))


def _run(work, task, shared, pair):
    return task(Star(work, *pair), *shared)


# ------------------------------------------------------------------- step 2: RP correction


def equations(star: Star, theta):
    """Normal equations for the correction.

    The star's own spectrum and the brightness of each transit are projected out, so that neither
    is mistaken for a property of the instrument.
    """
    s, usable = star.fit(theta, TRAINING_ERROR * star.level())
    w = s.weight * usable[:, None]
    scaled = star.design * s.scale[:, None, None]
    parts = [m * s.scale[:, None, None] @ s.coefficients for m in (star.design, star.slope)]
    x = np.concatenate([star.basis * p[..., None] for p in parts], axis=2)
    residual = (star.flux - parts[0]) * star.good
    norm = np.maximum((w * parts[0] ** 2).sum(axis=1), 1e-300)

    def without_brightness(v):
        along = np.einsum("ti,ti,ti...->t...", w, parts[0], v) / norm.reshape(
            -1, *[1] * (v.ndim - 2)
        )
        return v - np.einsum("ti,t...->ti...", parts[0], along)

    x, scaled = without_brightness(x), without_brightness(scaled)
    residual = without_brightness(residual)
    slots, k = np.unique(star.slot), x.shape[2]
    n = np.zeros((len(slots) * k,) * 2)
    cross, right = np.zeros((len(slots) * k, scaled.shape[2])), np.zeros(len(slots) * k)
    for j, slot in enumerate(slots):
        i, q = star.slot == slot, slice(j * k, j * k + k)
        n[q, q] = np.einsum("tia,ti,tib->ab", x[i], w[i], x[i], optimize=True)
        cross[q] = np.einsum("tia,ti,tib->ab", x[i], w[i], scaled[i], optimize=True)
        right[q] = np.einsum("tia,ti->a", x[i], w[i] * residual[i])
    own = np.einsum("tia,ti,tib->ab", scaled, w, scaled, optimize=True)
    own[np.diag_indices_from(own)] *= 1 + 1e-9
    own_right = np.einsum("tia,ti->a", scaled, w * residual)
    solved = np.linalg.solve(own, np.c_[cross.T, own_right])
    return slots, n - cross @ solved[:, :-1], right - cross @ solved[:, -1]


def learn(work, pairs) -> np.ndarray:
    k, n_slots = 2 * N_BASIS, 14 * len(GROUPS)
    shared = np.kron(np.eye(len(GROUPS)), np.full((14, 14), GROUP_PRIOR**2))
    prior = np.kron(np.linalg.inv(shared + CONFIG_PRIOR**2 * np.eye(n_slots)), np.eye(k))
    ends = np.r_[KNOTS[1:], [KNOTS[-1]] * 3]  # where each gain function falls to zero
    frozen = np.r_[ends > GAIN_LIMIT, np.zeros(N_BASIS, bool)]
    prior[np.diag_indices_from(prior)] += 1e12 * np.tile(frozen, n_slots)
    theta = None
    for _ in range(2):
        n, right = prior.copy(), np.zeros(n_slots * k)
        for slots, a, b in each(work, pairs, equations, theta):
            i = (slots[:, None] * k + np.arange(k)).ravel()
            n[np.ix_(i, i)] += a
            right[i] += b
        theta = np.linalg.solve(n, right)
    return theta


# --------------------------------------------------------- step 3: what the model leaves behind


def leftovers(star: Star, theta, table, floor):
    """Samples of usable transits: group, pwl, squared residual, variance, level, transit."""
    level = star.level()
    extra = 0.0 if table is None else profile(star, table) * level
    s, usable = star.fit(theta, extra, floor)
    keep = star.good & usable[:, None]
    group = np.broadcast_to(star.group[:, None], keep.shape)
    square = (star.flux - s.model) ** 2
    transit = np.broadcast_to(np.arange(len(level))[:, None], keep.shape)
    values = (group, star.pwl, square, star.error**2, level, transit)
    return np.array([v[keep] for v in values]), np.bincount(star.group[usable], minlength=5)


def profile(star: Star, table) -> np.ndarray:
    return np.array(
        [np.interp(p, middles(), table[g]) for p, g in zip(star.pwl, star.group, strict=True)]
    )


def middles() -> np.ndarray:
    return np.convolve(ERROR_BINS, [0.5, 0.5], "valid")


def fraction(square, variance, level) -> float:
    """Fraction of ``level`` that brings the clipped mean of chi-square to that of a Gaussian."""

    def excess(f):
        return np.mean(np.minimum(square / (variance + (f * level) ** 2), 9)) - 0.995

    low, high = 0.0, 0.5
    if len(square) < 50 or excess(0.0) <= 0:
        return 0.0
    for _ in range(25):
        f = (low + high) / 2
        low, high = (f, high) if excess(f) > 0 else (low, f)
    return f


def typical_factor(square, variance, extra, transit) -> float:
    """Factor on ``extra`` that gives the median transit a chi-square of one per sample.

    Only transits dominated by calibration error count. A minority of transits misfits by much
    more than the rest, so matching the mean would overstate the error of a typical transit.
    """
    n = np.maximum(np.bincount(transit), 1)
    dominated = np.bincount(transit, extra**2) > np.bincount(transit, variance)
    if dominated.sum() < 30:
        return 1.0
    low, high = 0.3, 2.0
    for _ in range(20):
        k = (low + high) / 2
        chi2 = np.bincount(transit, square / (variance + (k * extra) ** 2)) / n
        low, high = (k, high) if np.median(chi2[dominated]) > 1 else (low, k)
    return k


def error_table(work, pairs, theta):
    """Floor, extra error for each group and pseudo-wavelength bin, and star/transit counts."""
    table, floor = None, 0.006 if pairs[0][1] == "rp" else 0.001
    for _ in range(3):
        found = each(work, pairs, leftovers, theta, table, floor)
        for number, f in enumerate(found):
            f[0][5] += 1000 * number
        x = np.concatenate([f[0] for f in found], axis=1)
        counts = np.array([f[1] for f in found])
        stars, transits = (counts > 0).sum(axis=0), counts.sum(axis=0)
        where = np.digitize(x[1], ERROR_BINS) - 1

        def measure(groups, x=x, where=where):
            i = np.isin(x[0], groups)
            every = [i & (where == b) for b in range(len(ERROR_BINS) - 1)]
            total = np.array([fraction(x[2][k], x[3][k], x[4][k]) for k in every])
            extra = total[where[i]] * x[4][i]
            return total * typical_factor(x[2][i], x[3][i], extra, x[5][i].astype(int))

        two_d = list(range(1, len(GROUPS)))
        enough = (stars >= FEW_STARS) & (transits >= FEW_TRANSITS)
        broad = measure(two_d)
        total = np.array([measure([0])] + [measure([g]) if enough[g] else broad for g in two_d])
        core = (middles() > CORE[0]) & (middles() < CORE[1])
        floor = float(total[0][core].min())
        table = np.sqrt(np.maximum(total**2 - floor**2, 0))
        broad = np.sqrt(np.maximum(broad**2 - floor**2, 0))
    return floor, table, broad, stars, transits, enough


def shifts(star: Star, theta):
    """Shift of each transit left after the steady fit, with its configuration."""
    s, usable = star.fit(theta, floor=0.002)
    a = s.model
    b = -(star.slope @ s.coefficients) * s.scale[:, None]
    w = s.weight
    aa, ab, bb = ((w * p * q).sum(axis=1) for p, q in ((a, a), (a, b), (b, b)))
    ay, by = ((w * p * (star.flux - a)).sum(axis=1) for p in (a, b))
    value = (aa * by - ab * ay) / (aa * bb - ab**2)
    return np.c_[star.config[:, :3], value][usable]


def offset_table(work, pairs) -> list[dict]:
    rows = []
    for band in BANDS:
        x = np.concatenate(each(work, [p for p in pairs if p[1] == band], shifts, None))
        for gate in range(1, 5):
            of_gate = x[x[:, 2] == gate]
            for fov in (0, 1):
                for row in range(1, 8):
                    own = of_gate[(of_gate[:, 0] == fov) & (of_gate[:, 1] == row)]
                    v = (own if len(own) >= 30 else of_gate)[:, 3]
                    low, middle, high = np.percentile(v, [16, 50, 84])
                    error = 1.253 * (high - low) / 2 / np.sqrt(len(v))
                    rows.append(
                        {
                            **{"band": band, "fov": fov, "row": row, "gate": gate},
                            **{"p16": round(low, 4), "p50": round(middle, 4)},
                            **{"p84": round(high, 4), "sigma": round(error, 4), "n": len(v)},
                            "scope": "configuration" if len(own) >= 30 else "gate",
                        }
                    )
    return rows


# --------------------------------------------------------------------- steps 4 and 5


def judge(star: Star, theta, table, floor, offsets, band):
    """Median over transits of chi-square per sample, by group."""
    shift = None
    if offsets is not None:
        shift = np.array([offsets.get((band, *c[:3]), 0.0) for c in star.config.tolist()])
    extra = 0.0 if table is None else profile(star, table) * star.level()
    s, usable = star.fit(theta, extra, floor, shift)
    variance = star.error**2 + extra**2 + (floor * s.model) ** 2
    chi2 = np.sum(star.good * (star.flux - s.model) ** 2 / variance, axis=1) / star.good.sum(axis=1)
    return pd.DataFrame({"group": star.group, "chi2": chi2, "usable": usable})


def validate(work, ids, magnitude, band, **steps):
    """Print chi-square per sample on unseen stars after each step, by magnitude and group."""
    pairs = [(i, band) for i in ids if (work / f"{i}_{band}.npz").exists()]
    out = {}
    for name, step in steps.items():
        found = each(work, pairs, judge, *step, band)
        d = pd.concat(found, keys=[p[0] for p in pairs], names=["id", "t"]).reset_index()
        d["G"] = np.floor(magnitude.reindex(d.id).to_numpy())
        d["set"] = [f"{'12'[g[0]]}D gate {g[1]}" for g in np.array(GROUPS)[d.group]]
        out[name] = pd.concat([d.groupby(k).chi2.median() for k in ("G", "set")])
        out["transits"] = pd.concat([d.groupby(k).size() for k in ("G", "set")])
    print(f"\n{band.upper()}: median chi2 per sample, {len(pairs)} unseen stars")
    print(pd.DataFrame(out).round(2).to_string(), flush=True)


def listed(values) -> list[float]:
    return [round(float(v), 5) for v in values]


def correction_json(theta, counts) -> dict:
    a = theta.reshape(-1, 2, N_BASIS)
    configurations = {}
    for g, (window_class, gate) in enumerate(GROUPS):
        for fov in (0, 1):
            for row in range(1, 8):
                slot = g * 14 + fov * 7 + row - 1
                configurations[f"{window_class}/{gate}/{fov}/{row}"] = {
                    "stars": int(counts[0][slot]),
                    "transits": int(counts[1][slot]),
                    "gain": listed(a[slot, 0]),
                    "shift": listed(a[slot, 1]),
                }
    return {"knots": KNOTS, "configurations": configurations}


def slot_counts(star: Star):
    return np.bincount(star.slot, minlength=14 * len(GROUPS))


def errors_json(result) -> dict:
    _, table, broad, stars, transits, enough = result
    groups = {"1": {"fraction": listed(broad), "stars": int(stars[1:].sum())}}
    groups["1"]["transits"] = int(transits[1:].sum())
    for g, (window_class, gate) in enumerate(GROUPS):
        if g == 0 or enough[g]:
            groups[f"{window_class}/{gate}"] = {
                "fraction": listed(table[g]),
                "stars": int(stars[g]),
                "transits": int(transits[g]),
            }
    groups["0"] = groups["0/4"]
    return {"pwl": middles().tolist(), "groups": groups}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("epochs", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--step", choices=["cache", "measure"], action="append")
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    calibration = str(find_calibration(args.calibration))
    listing = args.work / "stars.csv"
    if not args.step or "cache" in args.step:
        table = pq.read_table(args.epochs)
        magnitude = choose(table)
        magnitude.rename("G").to_csv(listing)
        parts = []
        for k in range(WORKERS):
            wanted = pa.array(np.isin(table["source_id"].to_numpy(), magnitude.index[k::WORKERS]))
            parts.append(args.work / f"part{k}.parquet")
            pq.write_table(table.filter(wanted), parts[-1])
        del table
        with ProcessPoolExecutor(WORKERS) as pool:
            list(pool.map(partial(cache, args.work, calibration), parts))
    if not args.step or "measure" in args.step:
        magnitude = pd.read_csv(listing, index_col=0)["G"]
        measure_all(args.work, magnitude, calibration, args.epochs.name)


def measure_all(work, magnitude, calibration, epochs_name) -> None:
    ids = magnitude.sample(frac=1, random_state=2).index.tolist()
    bright = [i for i in ids if magnitude[i] < LEARN_LIMIT]
    learners = bright[::2]
    unseen = [i for i in ids if i not in set(learners)]
    calibrators, judges = unseen[::2], unseen[1::2]
    theta = learn(work, [(i, "rp") for i in learners])
    np.save(work / "half.npy", theta)  # learned without the unseen stars, for further tests
    pd.Series(judges).to_csv(work / "judges.csv")
    rows = offset_table(work, [(i, b) for i in learners for b in BANDS])
    offsets = {tuple(r[k] for k in ("band", "fov", "row", "gate")): r["p50"] for r in rows}
    results = {}
    for band in BANDS:
        t = theta if band == "rp" else None
        results[band] = r = error_table(work, [(i, band) for i in calibrators], t)
        steps = {"GaiaXPy": (None, None, 0.0, None), "offsets": (None, None, 0.0, offsets)}
        if band == "rp":
            steps["correction"] = (theta, None, 0.0, None)
        steps["errors"] = (t, r[1], r[0], None)
        validate(work, judges, magnitude, band, **steps)
        print(f"{band.upper()} floor {r[0]:.5f}, stars {r[3]}, transits {r[4]}")
    pairs = [(i, "rp") for i in bright]
    counts = np.array(each(work, pairs, slot_counts))
    final = learn(work, pairs)
    out = {
        "about": "Written by scripts/measure_instrument.py. Fractions are of the local flux level.",
        "date": date.today().isoformat(),
        "epochs": epochs_name,
        "gaiaxpy": gaiaxpy.__version__,
        "calibration": provenance(calibration),
        "floor": {
            b: {"value": round(r[0], 5), "stars": int(r[3][0]), "transits": int(r[4][0])}
            for b, r in results.items()
        },
        "calibration_error": {b: errors_json(r) for b, r in results.items()},
        "correction": {
            "rp": correction_json(final, [(counts > 0).sum(axis=0), counts.sum(axis=0)])
        },
        "offsets": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(out, indent=1)
    OUTPUT.write_text(compact(text) + "\n", "utf-8")


def compact(text: str) -> str:
    """Put arrays of numbers on one line."""
    return re.sub(r"\[[^\[\]{}]*\]", lambda m: " ".join(m.group().split()), text)


if __name__ == "__main__":
    main()
