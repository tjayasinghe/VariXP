"""Pack the stars of the "Tune a star" page, and check the page against VariXP.

    python scripts/tune.py [--only NAME ...] [--check]

Writes ``docs/extra/tune/stars.js``. The page repeats the calculation of
:func:`varixp.products.light_curve` in the browser for any passband, so this file holds everything
in that calculation that does not depend on the passband: the steady spectrum, the smooth terms of
the fit with their draws, and every sample relative to its prediction with its weight and error.
Nothing is fitted in the browser.

Three of the stars need the calibration file (see ``varixp calibration``). ``--check`` packs
nothing. It compares the page with VariXP in many passbands, and needs Node. ``--only`` packs or
checks some stars and keeps the others as they are.
"""

import argparse
import base64
import json
import subprocess
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import varixp as vx
from varixp.core import BANDS
from varixp.dispersion import to_wavelength
from varixp.products import lightcurves as lc
from varixp.products.passbands import GRID, resolve_passbands
from varixp.products.spectra import _steady_value, term_fluxes

PAGE = Path(__file__).resolve().parents[1] / "docs" / "extra" / "tune"
FILTERS = {  # as VariXP calls them -> as the page does
    "LSST g": "Rubin g", "LSST r": "Rubin r", "LSST i": "Rubin i", "LSST z": "Rubin z",
    "Johnson B": "Johnson B", "Johnson V": "Johnson V", "Cousins I": "Cousins I",
    "Gaia G": "Gaia G",
}  # fmt: skip
FINE = np.arange(-5.0, 65.0, 0.05)  # pseudo-wavelengths of the table in light_curve
RANGE = (380, 1000)  # nm, over which the fitted change can vary
DARK, NOISY = 0.02, 20  # least light in 20 nm, as a share of the peak and in units of its error
N_PHASE = 200
CREDIT = "ESA/Gaia/DPAC, licence CC BY-NC 3.0 IGO. Prepared with VariXP."

STARS = {
    "touching-pair": {
        "name": "Touching pair",
        "source_id": 203551385701760,
        "load": 'vx.sample()',
        "text": "Two cool stars so close that they almost touch. Each hides the other once per "
        "orbit.",
        "drawing": "A sketch, not to scale. The colour comes from the spectrum.",
    },
    "iq-persei": {
        "name": "IQ Persei",
        "source_id": 246797724301643904,
        "load": 'vx.load("IQ Per")',
        "text": "A hot blue star and a cooler, smaller one. The deep eclipse hides the hot star "
        "and is deeper in blue. The other one is deeper in red.",
        "drawing": "Sizes and orbit to scale, from VariXP's own fit to these eclipses.",
    },
    "rr-lyrae": {
        "name": "RR Lyrae star",
        "source_id": 6275814115655025024,
        "load": "vx.load(6275814115655025024)",
        "text": "An old star that swells and shrinks three times a day. It is hottest, and bluest, "
        "when it is bright.",
    },
    "cepheid": {
        "name": "Cepheid",
        "source_id": 2020938380858128896,
        "load": "vx.load(2020938380858128896)",
        "text": "A yellow supergiant that breathes once a week. Dust on the way makes it look red.",
    },
    "quiet-star": {
        "name": "Quiet star",
        "source_id": 288832256435328,
        "load": 'vx.sample("quiet star")',
        "text": "Nothing happens here. The period is made up, and the wiggle is what noise looks "
        "like. A good tool has to say so.",
        "drawing": "Steady. The colour comes from the spectrum.",
    },
}  # fmt: skip
QUIET_PERIOD = 0.7313  # days, made up
SWELLING = 8  # how much larger than life the page draws the change of radius


def analyse(key):
    """The star and its fit, as the page's line of Python makes them."""
    warnings.filterwarnings("ignore")
    known = STARS[key]
    if key == "touching-pair":
        star = vx.sample()
    elif key == "quiet-star":
        star = vx.sample("quiet star")
        return star, star.fit(star.periodic(QUIET_PERIOD, refine=False))
    else:
        star = vx.load(known["source_id"])
    return star, star.fit()


def code(key) -> str:
    """The Python that makes the fit. The page adds the light curve in its passband."""
    if key == "quiet-star":
        return f"star = {STARS[key]['load']}\nstar.fit(star.periodic({QUIET_PERIOD}, refine=False))"
    return f"{STARS[key]['load']}.fit()"


# ------------------------------------------------------------------------------ packing


def pack(values, log=False) -> dict:
    """An array as 16-bit integers with one scale, or their logarithms with a scale and a shift."""
    values = np.asarray(values, float)
    if not np.all(np.isfinite(values)):
        raise ValueError("only finite numbers can be packed")
    x, shift = (np.log(values), None) if log else (values, 0.0)
    if log:
        shift = float((x.max() + x.min()) / 2)
    scale = float(np.abs(x - shift).max() / 32767) or 1.0
    data = np.round((x - shift) / scale).astype("<i2").tobytes()
    out = {"shape": list(values.shape), "scale": scale, "data": base64.b64encode(data).decode()}
    return out | ({"log": True, "shift": shift} if log else {})


def samples(star, fit):
    """Every sample relative to its prediction: position, ratio, fractional error and weight.

    The first steps of ``light_curve``, up to the point where the passband enters.
    """
    steady = fit.steady
    times = {s.transit_id: s.time for s in star.spectra}
    transit_id = np.array(sorted(times, key=times.get), np.int64)
    row = {i: k for k, i in enumerate(transit_id.tolist())}
    n = max(len(s.pwl) for s in star.spectra)
    shape = (len(BANDS), len(row), n)
    pwl, ratio, noise, weight = np.zeros(shape), np.ones(shape), np.ones(shape), np.zeros(shape)
    spread = np.full(shape[:2], np.nan)
    for s in star.spectra:
        at = BANDS.index(s.band), row[s.transit_id]
        model = s.predict(steady.coefficients[s.band], fit.ratio(s.u_wavelength, s.time)[0])
        ok = s.good & np.isfinite(s.flux) & np.isfinite(s.error) & (model > 0)
        pwl[at][: len(s.pwl)] = s.pwl
        if ok.sum() < 2 * lc.SHAPE_TERMS:
            continue
        sigma = np.sqrt(np.where(ok, s.error, 1.0) ** 2 + (steady.floor[s.band] * model) ** 2)
        quality, spread[at] = lc._sample_quality(s, model, sigma, ok)
        safe = np.where(ok, model, 1.0)
        weight[at][: len(ok)] = quality
        ratio[at][: len(ok)] = np.where(ok, s.flux / safe, 1.0)
        noise[at][: len(ok)] = np.where(ok, sigma / safe, 1.0)
    with np.errstate(invalid="ignore"):
        excess = spread / np.nanmedian(spread, axis=1, keepdims=True)
        noise *= np.where(excess > lc.POOR_FIT, excess, 1.0)[:, :, None]
    time = np.array([times[i] for i in transit_id.tolist()])
    return transit_id, time, pwl, ratio, noise, weight


def usable(flux, error) -> list[int]:
    """The wavelengths (nm) between which every 20 nm window holds enough calibrated light.

    The samples of a very red star are no guide: its red light spills into the blue ones.
    """
    good = []
    for start in range(RANGE[0], RANGE[1], 20):
        m = (GRID >= start) & (GRID < start + 20)
        light = flux[m].mean()
        good.append(light > DARK * flux.max() and light > NOISY * np.sqrt(np.mean(error[m] ** 2)))
    dark, middle = np.flatnonzero(~np.array(good)), len(good) // 2
    first = max((k + 1 for k in dark if k < middle), default=0)
    last = min((k for k in dark if k >= middle), default=len(good))
    return [int(RANGE[0] + 20 * first), int(RANGE[0] + 20 * last)]


def orbit(pair, phase) -> dict:
    """Where star 2 is relative to star 1 at each phase, in separations: right, up and towards us.

    The geometry of :func:`varixp.sed.orbit.separation`, which gives only the distance.
    """
    from varixp.sed.binary import NAMES
    from varixp.sed.orbit import separation

    best = dict(zip(NAMES, pair.best, strict=True))
    cos_i, e_cos, e_sin = best["cos_i"], best["e_cos"], best["e_sin"]
    e, omega = np.hypot(e_cos, e_sin), np.arctan2(e_sin, e_cos)
    root = np.sqrt((1 - e) / (1 + e))

    def mean_anomaly(true):
        x = 2 * np.arctan2(root * np.sin(true / 2), np.cos(true / 2))
        return x - e * np.sin(x)

    mean = 2 * np.pi * np.asarray(phase) + mean_anomaly(np.pi / 2 - omega)
    x = mean.copy()
    for _ in range(30):
        x = x - (x - e * np.sin(x) - mean) / (1 - e * np.cos(x))
    angle = 2 * np.arctan2(np.sin(x / 2), root * np.cos(x / 2)) + omega
    distance = 1 - e * np.cos(x)
    place = distance * np.array(
        [-np.cos(angle), np.sin(angle) * cos_i, np.sin(angle) * np.sqrt(1 - cos_i**2)]
    )
    apart, front = separation(np.asarray(phase)[None], cos_i, e_cos, e_sin)
    if not np.allclose(np.hypot(*place[:2]), apart[0], atol=1e-6) or np.any(
        (place[2] > 0) != front[0]
    ):
        raise RuntimeError("the orbit disagrees with varixp.sed.orbit.separation")
    names = ("relative_radius1", "relative_radius2", "teff1", "teff2")
    radius1, radius2, teff1, teff2 = (pair[n] for n in names)
    share = pair["mass1"] / (pair["mass1"] + pair["mass2"])  # of the mass, in star 1
    return {
        "radii": [radius1, radius2],
        "teffs": [teff1, teff2],
        "share": share,
        "place": pack(place),
    }


def swelling(star, phase) -> dict:
    """Radius through a pulsation relative to its mean, from two harmonics.

    More harmonics give bumps that the data cannot settle: see the limits in the documentation.
    """
    cycle = star.fit(star.timebasis().with_harmonics(2)).parameters()
    order = np.argsort(np.asarray(cycle.coordinate) % 1)
    at, radius = (np.asarray(cycle.coordinate) % 1)[order], np.asarray(cycle.radius)[0][order]
    value = np.interp(np.asarray(phase) % 1, at, radius, period=1)
    return {
        "radius": pack(value / value.mean()),
        "change": 100 * float((value.max() - value.min()) / value.mean()),
        "factor": SWELLING,
    }


def build(key) -> dict:
    return pack_star(key, *analyse(key))


def pack_star(key, star, result) -> dict:
    """Everything the page needs for one star."""
    known, fit = STARS[key], result.fit
    basis, verdict = fit.timebasis, fit.verdict
    phase = basis.grid(N_PHASE)
    transit_id, time, pwl, ratio, noise, weight = samples(star, fit)
    flux, error = _steady_value(fit.steady, GRID)
    raw = np.concatenate([fit.steady.official(b)[0] for b in BANDS]) @ lc.calibrated_bases(GRID)
    out = {
        "key": key,
        "name": known["name"],
        "source_id": str(known["source_id"]),
        "text": known["text"],
        "drawing": known.get("drawing", ""),
        "g": round(float(star.summary["phot_g_mean_mag"]), 2),
        "period": float(basis.period),
        "epoch": float(basis.epoch),
        "real_period": key != "quiet-star",
        "coordinate": basis.coordinate_label,
        "code": code(key),
        "range": usable(flux, error),
        "verdict": {
            "supported": bool(verdict.supported),
            "p": round(float(verdict.p_value), 3),
            "visits": int(verdict.n_visits),
            "transits": int(fit.used.sum()),
        },
        "time": [round(float(t), 6) for t in time],
        "transit_id": [str(i) for i in transit_id.tolist()],
        "used": [int(u) for u in lc._used(fit, transit_id)],
        "arrays": {
            "seen": pack(basis.coordinate(time)),
            "mass": pack(np.maximum(raw, 0)),
            "flux": pack(flux),
            "flux_error": pack(error),
            "terms": pack(term_fluxes(fit, GRID)),
            "design": pack(basis.design(basis.time_of(phase))),
            "design_seen": pack(basis.design(time)),
            "coefficients": pack(fit.coefficients),
            "draws": pack(fit.draws),
            "pwl": pack(pwl),
            # Times the weight, which is small for wild samples, so that they seldom set the scale.
            "ratio": pack(weight * ratio),
            "noise": pack(np.where(weight > 0, weight * noise, noise.min()), log=True),
            "weight": pack(weight),
        },
    }
    if key == "iq-persei":
        out["orbit"] = orbit(result.binary_parameters(), phase)
    if key in ("rr-lyrae", "cepheid"):
        out["swelling"] = swelling(star, phase)
        change = out["swelling"]["change"]
        out["drawing"] = (
            f"Its size changes by only about {change:.0f}%, drawn {SWELLING} times larger here."
        )
    return out


def shared() -> dict:
    """What all stars have in common: the wavelength grid, the filters and the detectors."""
    ends = [float(to_wavelength(b, [0.0])[0]) for b in ("rp", "bp")]
    return {
        "credit": CREDIT,
        "version": vx.__version__,
        "grid": [float(GRID[0]), float(GRID[1] - GRID[0]), len(GRID)],
        "range": list(RANGE),
        "handover": [min(ends), max(ends)],
        "fine": [float(FINE[0]), 0.05, len(FINE)],
        "wavelength": pack(np.array([to_wavelength(b, FINE) for b in BANDS])),
        "floor": pack(lc.systematic_floor(GRID)),
        "coverage": lc.MIN_COVERAGE,
        "filters": [
            {
                "name": FILTERS[name],
                "varixp": name,
                "window": [round(w, 1) for w in p.window],
                "weight": pack(p.weight / p.weight.max()),
            }
            for name, p in zip(FILTERS, resolve_passbands(list(FILTERS)), strict=True)
        ],
    }


def write(stars: list[dict], path: Path) -> None:
    text = json.dumps(shared() | {"stars": stars}, separators=(",", ":"), ensure_ascii=False)
    path.write_text(f"// {CREDIT} Written by scripts/tune.py.\nvar TUNE_DATA = {text};\n", "utf-8")


def read(path: Path) -> dict:
    return json.loads(path.read_text("utf-8").split("var TUNE_DATA = ", 1)[1].rstrip().rstrip(";"))


# ------------------------------------------------------------------------------ checking

_NODE = """
const fs = require("fs"), Tune = require(process.argv[2]);
const [data, jobs] = [process.argv[3], process.argv[4]].map(f => fs.readFileSync(f, "utf8"));
const kit = Tune.open(new Function(data + "; return TUNE_DATA;")());
const plain = o => Object.fromEntries(Object.entries(o).map(([k, v]) =>
  [k, v?.length === undefined ? v : Array.from(v, x => Number.isFinite(x) ? x : null)]));
const out = JSON.parse(jobs).map(j => {
  const star = kit.star(j.star);
  if ("phase" in j) return plain(star.spectrumAt(j.phase));
  const band = Array.isArray(j.passband) ? kit.window(...j.passband) : kit.filter(j.passband);
  return { curve: plain(star.curve(band)), points: plain(star.points(band)) };
});
process.stdout.write(JSON.stringify(out));
"""


def in_browser(jobs: list[dict], data: Path) -> list[dict]:
    """What the page's own code answers, run with Node."""
    with tempfile.TemporaryDirectory() as folder:
        todo, script = Path(folder) / "jobs.json", Path(folder) / "run.js"
        todo.write_text(json.dumps(jobs), "utf-8")
        script.write_text(_NODE, "utf-8")
        command = ["node", str(script), str(PAGE / "tune.js"), str(data), str(todo)]
        done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if done.returncode:
        raise RuntimeError(done.stderr)
    return json.loads(done.stdout)


def differences(key, star, result, data: Path, passbands=None) -> dict[str, float]:
    """The largest differences between the page and VariXP, over many passbands and phases.

    Curves and points are compared as fractions of the flux, and errors as fractions of the error.
    """
    fit, basis = result.fit, result.fit.timebasis
    lo, hi = next(s["range"] for s in read(data)["stars"] if s["key"] == key)
    if passbands is None:
        edges = np.random.default_rng(1).uniform(lo, hi, (40, 2))
        passbands = [(float(min(e)), float(max(e))) for e in edges if np.ptp(e) >= 20]
        passbands += [(lo, lo + 20), (hi - 20, hi), *FILTERS]
    phases = np.linspace(-0.25, 0.75, 7)  # with both ends of the cycle
    names = [FILTERS.get(p, p) if isinstance(p, str) else list(p) for p in passbands]
    jobs = [{"star": key, "passband": p} for p in names]
    answers = in_browser(jobs + [{"star": key, "phase": float(p)} for p in phases], data)

    truth = lc.light_curve(star.spectra, fit, list(passbands))
    worst = dict.fromkeys(
        ("curve", "band", "points", "rejected", "errors", "spectrum", "interval"), 0.0
    )
    times = basis.time_of(basis.grid(N_PHASE))
    sampler = lc._Sampler.build(fit.steady, resolve_passbands(list(passbands)))
    terms = term_fluxes(fit, GRID) @ sampler.weight.T / sampler.total
    draws = 1 + np.einsum("tk,dkm,mp->dtp", basis.design(times), fit.draws, terms, optimize=True)
    low, high = np.percentile(draws, [16, 84], axis=0)
    coverage, row = (
        np.zeros(truth.flux.shape),
        {i: k for k, i in enumerate(truth.transit_id.tolist())},
    )
    for s in star.spectra:
        model = s.predict(fit.steady.coefficients[s.band], fit.ratio(s.u_wavelength, s.time)[0])
        sums = lc._sums(s, model, fit.steady.floor[s.band], sampler.shares(s))
        coverage[row[s.transit_id]] += sums[2]

    def note(name, a, b, scale, unsure=False):
        a = np.array([np.nan if x is None else x for x in a], float)
        if np.any((np.isfinite(a) != np.isfinite(b)) & ~np.asarray(unsure)):
            raise RuntimeError(f"{key}: the page and VariXP disagree about missing {name}")
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.any():
            worst[name] = max(worst[name], float(np.max(np.abs(a - b)[ok] / np.abs(scale)[ok])))

    for k, answer in enumerate(answers[: len(passbands)]):
        curve, points = answer["curve"], answer["points"]
        note("curve", curve["value"], truth.model[:, k], truth.model[:, k])
        for name, side in (("low", low), ("high", high)):
            note("band", curve[name], side[:, k], truth.model[:, k])
        # Rounding may move a transit across the least coverage, but nothing else may lose a point.
        edge = np.abs(coverage[:, k] - lc.MIN_COVERAGE) < 1e-3
        scale = np.maximum(truth.flux[:, k], 0.1)
        for name, those in (("points", truth.used), ("rejected", ~truth.used)):
            got = np.array(points["flux"], object)[those]
            note(name, got, truth.flux[those, k], scale[those], edge[those])
        note("errors", points["error"], truth.error[:, k], truth.error[:, k], edge)
    inside = (GRID >= lo) & (GRID <= hi)
    for phase, answer in zip(phases, answers[len(passbands) :], strict=True):
        there = result.spectrum(phase=phase, wavelength=GRID)
        peak = np.full(inside.sum(), there.value.max())
        for name, ours in (("value", "spectrum"), ("low", "interval"), ("high", "interval")):
            got = [answer[name][i] for i in np.flatnonzero(inside)]
            note(ours, got, getattr(there, name)[inside], peak)
    return worst


def check(key) -> tuple[str, dict[str, float]]:
    return key, differences(key, *analyse(key), PAGE / "stars.js")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=STARS, default=list(STARS), metavar="NAME")
    parser.add_argument("--check", action="store_true", help="compare the page with VariXP")
    given = parser.parse_args()
    path = PAGE / "stars.js"
    with ProcessPoolExecutor(min(5, len(given.only))) as pool:
        if given.check:
            for key, worst in pool.map(check, given.only):
                print(f"{key:14}", "  ".join(f"{k} {v:.1e}" for k, v in worst.items()))
            return
        new = dict(zip(given.only, pool.map(build, given.only), strict=True))
    old = {s["key"]: s for s in read(path)["stars"]} if path.is_file() else {}
    PAGE.mkdir(parents=True, exist_ok=True)
    write([(old | new)[k] for k in STARS if k in old | new], path)
    print(
        f"{path}: {path.stat().st_size / 1e6:.2f} MB, ranges",
        {k: s["range"] for k, s in new.items()},
    )


if __name__ == "__main__":
    main()
