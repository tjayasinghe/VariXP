"""What was kept, what was dropped and why, in a table and in plain sentences."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .core import BANDS, NO_GATE, BandSpectrum, QualityReport, SteadySpectrum, visit_labels

MANY_MASKED = 4  # samples masked in one transit before it counts as masked
VARIABLE = 0.15  # range of raw log brightness (5th to 95th percentile) worth testing masks against
P_LIMIT = 0.01
BRIGHT = (
    "The star is so bright that Gaia shortened most exposures. Calibrated spectra of such stars "
    "show a false spike of 10% or more near 640 nm, where BP hands over to RP."
)

# A neighbour within this many arcsec matters from this share of the star's own light. Of 125 such
# stars that were not used to set these limits, 78 scattered in colour by more than twice their
# errors, against 5 of 260 others.
DISTURBING = ((1.0, 0.01), (2.0, 0.05), (3.0, 1.0))

EXTRA_LIGHT = 0.05  # mag, more than any of 5370 constant stars but two

DEPENDS_ON_SCAN = (
    "How much of it gets into a spectrum depends on the direction of Gaia's scan, which can look "
    "like a change of colour, often with a period near 63 days or one year."
)


def is_bright(gates) -> bool:
    """Whether most transits are gated: exposed for a shorter time, because the star is bright."""
    return len(gates) > 0 and bool(np.mean(np.asarray(gates) < NO_GATE.gate) > 0.5)


def quality_report(spectra: list[BandSpectrum], steady: SteadySpectrum) -> QualityReport:
    """Summarise every transit and compare it with the steady spectrum.

    ``chi2`` is per good sample, against the steady spectrum at the transit's own brightness. A
    real change of colour raises it, so a high value is not by itself a sign of bad data.
    """
    rows, residuals, pwl, notes = [], {}, {}, []
    for band in BANDS:
        own = sorted((s for s in spectra if s.band == band), key=lambda s: s.time)
        found = [_row(s, steady) for s in own]
        rows += [f[0] for f in found]
        if own:
            residuals[band] = np.array([f[1] for f in found])
            pwl[band] = np.array([s.pwl for s in own])
            notes.append(_mask_warning(own, band))
    table = pd.DataFrame(rows, columns=list(QualityReport.COLUMNS))
    notes = [n for n in notes if n]
    return QualityReport(steady.source_id, table, residuals, pwl, notes + _warnings(table))


def _row(s: BandSpectrum, steady: SteadySpectrum):
    scale = steady.scales.get(s.band, {}).get(s.transit_id, np.nan)
    residual = np.full(len(s.flux), np.nan)
    if np.isfinite(scale):
        model = scale * s.predict(steady.coefficients[s.band])
        sigma = np.hypot(s.error, steady.floor[s.band] * model)
        residual[s.good] = ((s.flux - model) / sigma)[s.good]
    readable = np.isfinite(s.flux) & np.isfinite(s.error) & (s.error > 0) & s.response.any(axis=1)
    reason = steady.rejected.get(s.transit_id, "")
    chi2 = float(np.mean(residual[s.good] ** 2)) if s.good.any() else np.nan
    row = (
        *(s.transit_id, s.band, s.time, *s.config),
        *(int(s.good.sum()), int(s.dpac_masked.sum())),
        0 if s.fault else int((readable & ~s.good & ~s.dpac_masked).sum()),
        *(scale, chi2, not reason and np.isfinite(scale), reason),
    )
    return row, residual


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _warnings(table: pd.DataFrame) -> list[str]:
    out = []
    transits = table.drop_duplicates("transit_id")
    used = table[table.used]
    visits = len(np.unique(visit_labels(used.drop_duplicates("transit_id").time)))
    if visits < 10:
        out.append(
            f"Only {_count(visits, 'visit', 'visits')} can be used. Tests have little power."
        )
    rejected = transits[transits.reason != ""]
    if len(rejected) > 0.15 * len(transits):
        common = rejected.reason.str.replace(r"\d+%?", "N", regex=True).mode()[0]
        out.append(
            f"{len(rejected)} of {_count(len(transits), 'transit', 'transits')} were rejected. "
            f"The most common reason: {common}."
        )
    single = int((table.groupby("transit_id").band.nunique() == 1).sum())
    if single:
        out.append(f"{_count(single, 'transit has', 'transits have')} only one of BP and RP.")
    hit = int((table.n_spikes > 0).sum())
    if hit:
        out.append(
            "Charge injections or particle hits that DR4 does not flag were masked in "
            f"{_count(hit, 'spectrum', 'spectra')}."
        )
    if is_bright(used.gate):
        out.append(BRIGHT)
    for band in BANDS:
        out += _band_warnings(used[used.band == band], band)
    return out


def _band_warnings(own: pd.DataFrame, band: str) -> list[str]:
    out = []
    typical = own.chi2.median() if len(own) else 0
    if typical > 2:
        out.append(
            f"The typical {band.upper()} transit differs from the steady spectrum by "
            f"{np.sqrt(typical):.1f} times its errors. Either the star changes colour in most "
            "transits, or the calibration is worse here than in quiet stars."
        )
    gates = own.gate.value_counts()
    if len(gates) > 1 and gates.iloc[1:].sum() >= 5:
        out.append(
            f"{band.upper()} transits use {len(gates)} different gates. Check that a colour "
            "change is not a difference between gates."
        )
    return out


def disturbing(neighbours: list[dict]) -> list[dict]:
    """Those of the neighbours that are close and bright enough to fake a change of colour."""
    return [
        n
        for n in neighbours
        if any(n["separation"] <= r and n["flux_ratio"] >= share for r, share in DISTURBING)
    ]


def neighbour_warning(neighbours: list[dict]) -> str | None:
    """Warn of another star so close and bright that it could fake a change of colour.

    ``neighbours`` is what :func:`varixp.io.fetch_neighbours` returns.
    """
    close = disturbing(neighbours)
    if not close:
        return None
    worst = max(close, key=lambda n: n["flux_ratio"])
    ratio = worst["flux_ratio"]
    light = f"{ratio:.1f} times" if ratio >= 1 else f"{100 * ratio:.0f}% of"
    more = f" (the brightest of {len(close)} close stars)" if len(close) > 1 else ""
    return (
        f"Another star lies {worst['separation']:.1f} arcsec away{more}, with {light} the light of "
        f"this one. {DEPENDS_ON_SCAN}"
    )


def extra_light(excess: float, brightness_range: float) -> float:
    """Share of light in the spectra that is not the star's, or 0 if that is not certain.

    ``excess`` says by how many magnitudes the spectra are brighter than Gaia's catalogue. A star
    that changes by itself can be brighter on average, but not by more than half of its range.
    """
    if not excess > max(EXTRA_LIGHT, brightness_range / 2):
        return 0.0
    return 10 ** (0.4 * excess) - 1


def extra_light_warning(steady: SteadySpectrum, g_spectra: float, g_catalogue: float) -> str | None:
    """Warn when the spectra hold more light than the star, or None.

    ``g_spectra`` is the G magnitude of the steady spectrum. Gaia measures the one in its
    catalogue with narrower windows, so another star or a nebula adds more to the spectra.
    """
    share = extra_light(g_catalogue - g_spectra, _brightness_range(steady))
    if not share:
        return None
    return (
        f"The spectra hold {100 * share:.0f}% more light than the star, whose G is "
        f"{g_catalogue:.2f} mag. Something else is in the window, perhaps a star that Gaia does "
        f"not list. {DEPENDS_ON_SCAN}"
    )


def _brightness_range(steady: SteadySpectrum) -> float:
    """Range in magnitudes that holds 90% of the transits, in the band where it is larger."""
    ranges = [0.0]
    for scales in steady.scales.values():
        used = [s for i, s in scales.items() if i not in steady.rejected and s > 0]
        if used:
            low, high = np.percentile(used, [5, 95])
            ranges.append(2.5 * float(np.log10(high / low)))
    return max(ranges)


def mask_warnings(spectra: list[BandSpectrum]) -> list[str]:
    """Signs that DPAC's outlier masks removed the event itself. Empty if there are none."""
    found = [_mask_warning([s for s in spectra if s.band == b], b) for b in BANDS]
    return [text for text in found if text]


def _mask_warning(own: list[BandSpectrum], band: str) -> str | None:
    """Warn when DPAC masked more samples in transits far from the usual brightness.

    Brightness is the raw sum of the samples, because DPAC may have masked a whole transit.
    """
    own = [s for s in own if not s.fault]
    total = np.array([np.nansum(s.flux) for s in own])
    masked = np.array([(s.dpac_masked & ~s.good).sum() >= MANY_MASKED for s in own])
    masked, total = masked[total > 0], total[total > 0]
    if len(total) < 20:
        return None
    level = np.log(total)
    low, high = np.percentile(level, [5, 95])
    if high - low < VARIABLE or not 3 <= masked.sum() < len(level):
        return None
    distance = np.abs(level - np.median(level))
    ranks = rankdata(distance)
    rng = np.random.default_rng(0)
    trials = np.array([rng.permutation(ranks)[masked].mean() for _ in range(1999)])
    p = (1 + np.sum(trials >= ranks[masked].mean())) / 2000
    if p > P_LIMIT:
        return None
    far = distance > np.percentile(distance, 80)
    return (
        f"DPAC masked {band.upper()} samples in {100 * masked[far].mean():.0f}% of the transits "
        f"farthest from the usual brightness and {100 * masked[~far].mean():.0f}% of the rest. "
        "Its outlier test assumes that a source changes only in brightness, so real colour "
        "changes may have been masked. Compare with varixp.load(source_id, dpac_masks=False)."
    )
