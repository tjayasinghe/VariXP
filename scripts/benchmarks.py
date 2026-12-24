"""Compare VariXP with published Gaia DR4 results for three stars.

    python scripts/benchmarks.py [cepheid] [symbiotic] [dip]

Needs the calibration file and, on the first run, the Gaia Archive.

* Cepheid 2020938380858128896: brightness and colour through the cycle against Gaia's photometry.
* Symbiotic star 4285195248971297920 (Gaia18cji): spectra through the outburst against the recipe
  in Appendix E of arXiv:2612.18888, applied to GaiaXPy's own matrices.
* Dip of the M dwarf 420785642573832576: dust slope alpha against arXiv:2612.21476, where the
  transmitted light is exp(-c (wavelength / 675 nm) ** -alpha).
"""

import argparse

import numpy as np
from scipy.optimize import curve_fit

import varixp as vx
from varixp.products.passbands import GRID, resolve_passband
from varixp.products.spectra import calibrated_bases, term_fluxes

BANDS = ["g", "bp", "rp"]


def robust_line(x, y):
    """Slope, its error and the scatter of ``y`` against ``x``, ignoring outliers."""
    design, w = np.column_stack([np.ones(len(x)), x - x.mean()]), np.ones(len(x))
    for _ in range(30):
        normal = (design.T * w) @ design
        c = np.linalg.solve(normal, (design.T * w) @ y)
        residual = y - design @ c
        scatter = 1.48 * np.median(np.abs(residual))
        w = 1 / (1 + (residual / (2 * scatter)) ** 2)
    return c[1], scatter * np.sqrt(np.linalg.inv(normal)[1, 1]), scatter


def cepheid():
    star = vx.load(2020938380858128896)
    fit = star.fit().fit
    table = star.photometry[~star.photometry.rejected]
    time = table[table.band == "g"].set_index("transit_id").time
    mags = table.pivot_table(index="transit_id", columns="band", values="mag").join(time).dropna()
    flux = vx.products.steady_flux(fit.steady, GRID).value
    change = fit.timebasis.design(mags.time.values) @ fit.coefficients @ term_fluxes(fit, GRID)
    bands = {b: (flux + change) @ resolve_passband(f"Gaia {b.upper()}").weight for b in mags[BANDS]}
    model = {b: -2.5 * np.log10(f) for b, f in bands.items()}
    print(fit.verdict)
    for name, x, y in (
        *((b.upper(), model[b], mags[b]) for b in BANDS),
        ("BP-RP", model["bp"] - model["rp"], mags.bp - mags.rp),
    ):
        slope, error, scatter = robust_line(x, y.values)
        print(
            f"  measured {name} change / VariXP: {slope:.3f} +- {error:.3f}, "
            f"scatter {scatter:.4f} mag"
        )


def dpac_recipe(spectra, k: int, days: float = 30.0):
    """Coefficients of transit ``k``: all transits, weighted by distance in time, free scales."""
    time = np.array([s.time for s in spectra])
    near = np.exp(-0.5 * ((time - time[k]) / days) ** 2)
    normal, right = [], []
    for s in spectra:
        m, w = s.response @ s.basis, np.where(s.good, 1 / s.error**2, 0)
        normal.append((m.T * w) @ m)
        right.append((m.T * w) @ np.where(s.good, s.flux, 0))
    normal, right, scale = np.array(normal), np.array(right), np.ones(len(spectra))
    for _ in range(100):
        a = np.tensordot(near * scale**2, normal, 1)
        unit = 1 / np.sqrt(np.diag(a))
        c = unit * np.linalg.solve(a * np.outer(unit, unit), unit * ((near * scale) @ right))
        scale = np.clip(right @ c / np.einsum("i,eij,j->e", c, normal, c), 0, None)
        scale[k] = 1.0
    return c


def symbiotic():
    star = vx.load(4285195248971297920)
    w = np.arange(400, 1001, 2.0)
    local = star.local_spectra(width=30, wavelength=w)
    released = vx.instrument.build_spectra(star.epochs, quiet_star_corrections=False)
    good = [s for s in released[star.source_id] if s.good.sum() >= 20 and s.response.any()]
    good = [s for s in good if s.transit_id not in star.steady.rejected]
    bases = np.split(calibrated_bases(w), [51])
    recipe = []
    for spectrum in local:
        flux = 0.0
        for band, f in zip(("bp", "rp"), bases, strict=True):
            own = [s for s in good if s.band == band]
            k = int(np.argmin([abs(s.time - spectrum.coordinate) for s in own]))
            flux = flux + dpac_recipe(own, k) @ f
        recipe.append(flux)
    ours, theirs = np.array([s.value for s in local]), np.array(recipe)
    print(star.fit(vx.Smooth()).verdict)
    print(f"  {len(local)} visits with at least 3 transits within about 30 days")
    for lo, hi in ((550, 630), (680, 760), (760, 850), (850, 980)):
        x = np.log(np.maximum(ours, 1e-30) / np.maximum(theirs, 1e-30))[:, (w >= lo) & (w < hi)]
        middle = np.median(x)
        spread = 1.48 * np.median(np.abs(x - middle))
        print(f"  {lo}-{hi} nm: VariXP / DPAC recipe - 1 = {middle:+.3f}, scatter {spread:.3f}")
    for name, feature, sides in (
        ("H alpha / continuum", 656, (636, 678)),
        ("TiO 714 nm / continuum", 714, (702, 750)),
        ("TiO 768 nm / continuum", 768, (752, 812)),
    ):
        a, b = (
            np.array([np.interp(feature, w, f) / np.mean(np.interp(sides, w, f)) for f in flux])
            for flux in (ours, theirs)
        )
        limits = [f"{x.min():.2f} to {x.max():.2f}" for x in (a, b)]
        print(f"  {name}: VariXP {limits[0]}, DPAC recipe {limits[1]}")


def dip():
    dates = {"Oct 4": (3563, 3564), "Oct 20-21": (3579.5, 3580.3), "Oct 21, late": (3580.3, 3581)}
    dates |= {"Dec 11": (3631, 3632), "Jan 7": (3658, 3659)}
    published = {"Oct 4": "0.22 +- 0.19", "Dec 11": "1.33 +- 0.56"}
    published["Oct 20-21"] = "0.87 +- 0.28 (0.51 +- 0.24 with the red edge)"
    star = vx.load(420785642573832576, dpac_masks=False)
    states = {
        s.time: next((n for n, (a, b) in dates.items() if a <= s.time < b), "quiet")
        for s in star.spectra
    }
    fit = star.fit(vx.States(states, reference="quiet")).fit
    print(fit.verdict)
    w = np.arange(650, 1001, 10.0)

    def slope(transmitted):
        def model(x, c, alpha):
            return np.exp(-c * (x / 675) ** -alpha)

        return curve_fit(model, w, np.maximum(transmitted, 1e-4), [1.0, 0.5], maxfev=5000)[0][1]

    for name, paper in published.items():
        at = [t for t, n in states.items() if n == name][:1]
        value = slope(fit.ratio(w, at)[0] / fit.reference_ratio(w))
        draws = fit.ratio_draws(w, at)[:, 0] / fit.reference_ratio(w, draws=True)
        low, high = np.percentile([slope(d) for d in draws], [16, 84])
        print(f"  {name}: alpha {value:.2f} (68%: {low:.2f} to {high:.2f}); published {paper}")


if __name__ == "__main__":
    known = {f.__name__: f for f in (cepheid, symbiotic, dip)}
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("star", nargs="*", help=f"{', '.join(known)} (default: all)")
    args = parser.parse_args()
    if unknown := set(args.star) - set(known):
        parser.error(f"unknown: {', '.join(unknown)}")
    for name in args.star or known:
        print(f"\n{name}")
        known[name]()
