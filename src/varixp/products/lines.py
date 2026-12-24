"""Strength of one spectral line in every transit.

:func:`light_curve` measures broad bands and a smooth change of colour cannot follow a line. Here
each transit is fitted near the line, on the samples as measured, with

* the steady spectrum times a smooth change (brightness, slope and curvature),
* a small shift of the spectrum along the detector, and
* a line of free strength: what Gaia records, by ESA's own instrument model, for a line with a flux
  of 1 W m-2.

The last term is the change of the line against the steady spectrum. The steady line itself is
measured once, on the calibrated steady spectrum against a smooth continuum. Their sum is the
strength of the line in that transit.

Where one line does not describe the change, as in stars with molecular bands or with a neighbour
whose light enters at some scan angles, the same fit 20 nm to either side shows how much is
mistaken for a line. The errors then cover that too.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import f as f_distribution

from ..core import (
    BANDS,
    BandSpectrum,
    RatioFit,
    Result,
    SteadySpectrum,
    TimeBasis,
    visit_labels,
)
from ..dispersion import design_matrix
from ..instrument import response_derivative
from ..sed.atmospheres import OPTICAL
from ..sed.response import response
from .eclipses import _date
from .lightcurves import _used, systematic_floor
from .spectra import calibrated_bases, calibrated_coefficients

LINES: dict[str, dict[float, float]] = {  # wavelength in nm -> share of the flux
    "H alpha": {656.3: 1.0},
    "H beta": {486.1: 1.0},
    "H gamma": {434.0: 1.0},
    "H delta": {410.2: 1.0},
    "He I 587.6": {587.6: 1.0},
    "He I 667.8": {667.8: 1.0},
    "He I 706.5": {706.5: 1.0},
    "He II 468.6": {468.6: 1.0},
    "O I 777.4": {777.4: 1.0},
    "O I 844.6": {844.6: 1.0},
    "O III": {495.9: 0.25, 500.7: 0.75},  # fixed by atomic physics
    "Ca II triplet": {849.8: 1 / 3, 854.2: 1 / 3, 866.2: 1 / 3},  # equal in dense gas
}
LIMITS = (400.0, 960.0)  # nm, where quiet stars were tested
MAX_FWHM = 20.0  # nm. Broader lines cannot be told from the continuum

HALF_WIDTH = 12.0  # samples on either side of the line. 18 are no better, 8 up to a third noisier
SMOOTH_TERMS = 3  # brightness, slope and curvature near the line
HUBER = 3.0
SHIFT = 0.02  # samples, expected shift. A free one makes H alpha of quiet stars 15% noisier
PROFILE_ERROR = 0.1  # of the light of the line in each sample, from the bands of five M dwarfs
MIN_COVERAGE = 0.6  # share of the light of the line that good samples must cover
MIN_LEVEL = 0.05  # brightness, relative to the steady spectrum, below which there is no width
FAINT_BAND = 0.05  # a photometer that records less than this share of the line's peak is left out

STEADY_HALF_WIDTH = 50.0  # nm. 30 to 60 nm change the widths of model stars by 0.1 to 0.2 nm
STEADY_TERMS = 4  # cubic continuum
STEADY_ERROR = 0.15  # nm, for the choice of the continuum
MAX_LOST = 0.2  # share of transits without a width that is worth a warning
ROUGH = 0.5  # nm, width of the features near the line that are worth a warning
UNEVEN = 0.3  # error of the steady width as a share of the scatter of the line, from added lines

CLIP = 4.0  # errors. No transit counts for more unless another one of its visit agrees
SIGNIFICANT = 0.01  # p-value below which a line is said to change
HARMONICS = 2  # of the change with phase that is tested when the star has a period
MIN_TRANSITS = 3
CLEAR = 3.0  # errors from which the steady line is called emission or absorption
FALSE_EMISSION = 1.0  # nm. Bands beside He I 587.6 give quiet stars of G < 13 up to this much
POOR_FIT = 1.5  # misfit above which one line does not describe the change. 3% of quiet stars
ODD_TRANSIT = 2.0  # misfit against that of the star's other transits that widens an error
BESIDE = 20.0  # nm to either side, where poorly fitted stars show what is mistaken for a line
SHARED = (0.5, 7.0)  # samples between two lines that see the same change, from added lines

# Scatter of the width beyond the formal error (nm), at each wavelength (nm). From 218 quiet stars
# with 6 < G < 13.
_QUIET = np.array(
    [
        [400, 0.10], [415, 0.05], [434, 0.05], [450, 0.06], [500, 0.10], [540, 0.10], [560, 0.12],
        [588, 0.10], [600, 0.10], [610, 0.10], [620, 0.10], [630, 0.24], [635, 0.30], [640, 0.32],
        [645, 0.24], [650, 0.16], [656, 0.14], [662, 0.18], [668, 0.18], [674, 0.20], [680, 0.20],
        [690, 0.14], [700, 0.10], [706, 0.10], [720, 0.12], [740, 0.12], [760, 0.10], [777, 0.10],
        [800, 0.20], [820, 0.14], [845, 0.14], [857, 0.28], [870, 0.28], [890, 0.24], [910, 0.10],
        [930, 0.14], [950, 0.16], [960, 0.14],
    ]
)  # fmt: skip

# The false line (nm) that the steady spectrum shows if the transits are gated, every 5 nm from 590
# to 960 nm. It is VariXP minus ESA's mean spectrum in 22 such stars. There is none at 400 to 590.
_FALSE_LINE = np.array(
    [
        0.00, 0.80, 0.62, -0.04, -0.48, -0.87, -1.27, -1.27, -1.20, 0.45, 1.51, 1.23, 0.02, -0.78,
        -0.72, -0.08, 0.34, 0.13, -0.17, -0.20, 0.14, 0.20, -0.04, -0.15, -0.06, 0.12, 0.16, 0.06,
        -0.10, -0.16, -0.07, 0.08, 0.14, 0.07, -0.07, -0.14, -0.10, 0.05, 0.16, 0.16, 0.03, -0.11,
        -0.17, -0.07, 0.06, 0.17, 0.18, 0.05, -0.11, -0.20, -0.16, 0.03, 0.18, 0.22, 0.11, -0.08,
        -0.22, -0.26, -0.10, 0.15, 0.34, 0.35, 0.08, -0.23, -0.45, -0.46, -0.19, 0.30, 0.71, 0.83,
        0.42, -0.28, -0.81, -1.13, -0.82,
    ]
)  # fmt: skip
STAR_FREEDOM = 28.0  # degrees of freedom of the error of a single star, from the 218 stars
GATED_SHARE = 0.3  # share of gated transits from which a star shows the false line in full
GATED_ERROR = 0.2  # nm, error of that correction


@dataclass(eq=False, repr=False)
class LineCurve(Result):
    """Strength of one line in each transit, in the order of time.

    ``flux`` is the light of the line alone, ``width`` the same divided by the continuum next to
    it (the pseudo-equivalent width). Both are positive for emission and negative for absorption.
    The errors are those of one transit against another. The error of ``steady_width`` moves the
    widths of all transits together, so it is not in them.
    """

    source_id: int
    centre: float  # nm
    name: str
    transit_id: np.ndarray
    time: np.ndarray
    flux: np.ndarray  # W m-2
    error: np.ndarray
    width: np.ndarray  # nm
    width_error: np.ndarray
    used: np.ndarray  # bool
    steady_width: float  # nm, of the steady spectrum
    steady_width_error: float
    p_value: float  # that a constant line scatters this much
    timebasis: TimeBasis | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def changes(self) -> bool:
        """Whether the width changes, at the 1% level."""
        return self.p_value < SIGNIFICANT

    def __repr__(self) -> str:
        return f"<varixp.LineCurve Gaia DR4 {self.source_id}: {self}>"

    def __str__(self) -> str:
        width, error = self.width[self.used], self.width_error[self.used]
        visits = visit_labels(self.time[self.used]).max() + 1
        verb = "changes" if self.changes else "does not change measurably"
        clear = CLEAR * self.steady_width_error
        kind = "no clear line"
        if self.steady_width > max(clear, FALSE_EMISSION):
            kind = "emission"
        elif self.steady_width < -clear:
            kind = "absorption"
        low, high = np.percentile(width, [5, 95])
        text = [
            f"{self.name} {verb} against the continuum (p = {self.p_value:.2g}, {len(width)} "
            f"transits in {visits} visits).",
            f"Steady width {self.steady_width:+.2f} ± {self.steady_width_error:.2f} nm ({kind}).",
            f"90% of transits lie between {low:+.2f} and {high:+.2f} nm." if self.changes else "",
            f"Typical error of one transit {np.median(error):.2f} nm.",
        ]
        return " ".join([*filter(None, text), *self.warnings])


# --------------------------------------------------------------------------------- the line


def _key(name: str) -> str:
    for letter, word in zip("αβγδ", ("alpha", "beta", "gamma", "delta"), strict=True):
        name = name.replace(letter, word)
    key = re.sub(r"[^a-z0-9.]", "", name.lower())
    return {"ha": "halpha", "hb": "hbeta", "hg": "hgamma", "hd": "hdelta"}.get(key, key)


def find_line(centre: float | str) -> tuple[str, dict[float, float]]:
    """Name of a line, and the share of its flux at each wavelength (nm)."""
    if isinstance(centre, str):
        known = {_key(name): name for name in LINES}
        if _key(centre) in known:
            name = known[_key(centre)]
            return name, LINES[name]
        try:
            centre = float(centre.lower().removesuffix("nm"))
        except ValueError:
            raise ValueError(
                f"Unknown line {centre!r}. Give a wavelength in nm, or one of {', '.join(LINES)}."
            ) from None
    if not LIMITS[0] <= centre <= LIMITS[1]:
        raise ValueError(
            f"Lines can be measured from {LIMITS[0]:g} to {LIMITS[1]:g} nm, not at {centre:g} nm."
        )
    return f"Line at {centre:g} nm", {float(centre): 1.0}


def _middle(parts: Mapping[float, float]) -> float:
    return sum(wavelength * share for wavelength, share in parts.items())


def recorded_line(parts: Mapping[float, float], fwhm: float = 0.0) -> dict[str, np.ndarray]:
    """DR4 coefficients in each photometer of a line with a flux of 1 W m-2.

    ``response`` takes a spectrum in W m-2 nm-1 in steps of 1 nm, so values that add up to one
    stand for a flux of 1 W m-2.
    """
    spectrum = np.zeros(len(OPTICAL))
    for wavelength, share in parts.items():
        distance = np.abs(OPTICAL - wavelength)
        if fwhm > 0:
            profile = np.exp(-0.5 * (distance * 2.3548 / np.hypot(fwhm, 1.0)) ** 2)
        else:
            profile = np.maximum(1 - distance, 0)
        spectrum += share * profile / profile.sum()
    return dict(zip(BANDS, np.split(response().matrix @ spectrum, [51]), strict=True))


class _Place(NamedTuple):
    line: np.ndarray  # coefficients on the system of the corrected response
    pwl: float  # where the line falls


def _places(steady: SteadySpectrum, recorded: dict[str, np.ndarray]) -> dict[str, _Place]:
    """The photometers that see the line. Coefficients are converted to those of ``steady``."""
    u = np.arange(0, 60.01, 0.25)
    light = {b: np.abs(design_matrix(b, u) @ c) for b, c in recorded.items()}
    top = max(v.max() for v in light.values())
    out = {}
    for band, seen in light.items():
        if band in steady.coefficients and seen.max() > FAINT_BAND * top:
            to_official = steady.to_official.get(band)
            line = recorded[band]
            line = line if to_official is None else np.linalg.solve(to_official, line)
            out[band] = _Place(line, float(seen @ u / seen.sum()))
    return out


def _apart(a: dict[str, _Place], b: dict[str, _Place]) -> float:
    """Samples between two lines, in the photometer that brings them closest."""
    return min((abs(a[band].pwl - b[band].pwl) for band in a.keys() & b.keys()), default=np.inf)


# ------------------------------------------------------------------------------ one transit


class _Local(NamedTuple):
    """Fit to the samples near the line in one photometer."""

    level: float  # brightness at the line, relative to the steady spectrum
    line: float  # change of the line, W m-2
    covariance: np.ndarray  # of these two
    misfit: float  # chi-square per degree of freedom


def _fit_transit(
    s: BandSpectrum, steady: SteadySpectrum, place: _Place, strength: float
) -> _Local | None:
    """``strength`` is the flux of the steady line, W m-2."""
    x = np.clip((s.u - place.pwl) / HALF_WIDTH, -1.3, 1.3)
    light = s.basis @ steady.coefficients[s.band]
    smooth = s.response @ (light[:, None] * x[:, None] ** np.arange(SMOOTH_TERMS))
    line = s.response @ (s.basis @ place.line)
    design = np.column_stack([smooth, response_derivative(s.response) @ light, line])
    ok = s.good & np.isfinite(s.flux) & np.isfinite(s.error)
    covered = np.abs(line[ok]).sum() >= MIN_COVERAGE * np.abs(line).sum()
    ok &= np.abs(s.pwl - place.pwl) <= HALF_WIDTH
    if not covered or ok.sum() < 2 * design.shape[1]:
        return None
    design, model, y, error = design[ok], smooth[ok, 0], s.flux[ok], s.error[ok]
    scale = (model * y).sum() / (model**2).sum()
    vague = np.hypot(steady.floor[s.band] * model, PROFILE_ERROR * strength * design[:, -1])
    root = 1 / np.hypot(error, scale * vague)
    expected = np.zeros(design.shape[1])  # one more measurement, that the shift is 0 ± SHIFT
    expected[-2] = 1 / (SHIFT * abs(scale) + 1e-300)
    a, b = np.vstack([design * root[:, None], expected]), np.append(y * root, 0.0)
    unit = np.sqrt((a**2).sum(axis=0))
    a, weight = a / unit, np.ones(len(b))
    for _ in range(8):
        inverse = np.linalg.pinv((a.T * weight) @ a, rcond=1e-10, hermitian=True)
        fit = inverse @ (a.T @ (weight * b))
        z = np.abs(b - a @ fit)
        weight = HUBER / np.maximum(z, HUBER)
    own = np.ix_([0, -1], [0, -1])
    covariance = (inverse / np.outer(unit, unit))[own]
    misfit = float((weight * z**2).sum() / (len(b) - len(fit)))
    return _Local(fit[0] / unit[0], fit[-1] / unit[-1], covariance, misfit)


_NOTHING = _Local(np.nan, np.nan, np.full((2, 2), np.nan), np.nan)


def _join(parts: list[_Local]) -> _Local:
    """BP and RP together, weighted by how well each knows the line."""
    weight = np.array([1 / p.covariance[1, 1] for p in parts])
    weight /= weight.sum()
    level, line, misfit = (weight @ [p[k] for p in parts] for k in (0, 1, 3))
    covariance = np.tensordot(weight**2, [p.covariance for p in parts], 1)
    return _Local(level, line, covariance, misfit)


# -------------------------------------------------------------------------- the steady line


class _SteadyLine(NamedTuple):
    width: float  # nm
    error: float
    continuum: float  # W m-2 nm-1
    rough: bool  # whether the spectrum near the line is more than a cubic and a line


def _steady_line(coefficients, covariance, recorded, centre: float) -> _SteadyLine:
    """The line in a calibrated spectrum, against a cubic continuum within 50 nm.

    The error includes what the continuum and the line leave unexplained, as if it were a line.
    """
    w = np.arange(max(centre - STEADY_HALF_WIDTH, 340.0), min(centre + STEADY_HALF_WIDTH, 1015.0))
    bases = calibrated_bases(w)
    flux = coefficients @ bases
    profile = np.concatenate([recorded[b] for b in BANDS]) @ bases
    x = (w - centre) / STEADY_HALF_WIDTH
    design = np.column_stack([x[:, None] ** np.arange(STEADY_TERMS), profile / profile.max()])
    solve = np.linalg.pinv(design)
    fit = solve @ flux
    continuum, height = fit[0], fit[-1]
    formal = solve[-1] @ bases.T
    unexplained = np.sqrt(np.sum((flux - design @ fit) ** 2) / (len(w) - len(fit)))
    noise = np.sqrt(formal @ covariance @ formal)
    if not continuum > 0:
        raise ValueError(f"The steady spectrum has no light at {centre:g} nm.")
    size = profile.max() * continuum
    rough = unexplained > max(ROUGH * size, 2 * noise)
    return _SteadyLine(height / size, np.hypot(noise, unexplained) / size, continuum, rough)


def _without_false_line(constant: _SteadyLine, spectra: list[BandSpectrum], centre: float):
    """Correct the steady width of bright stars, and say so if that matters."""
    gated = np.mean([s.config.gate < 4 for s in spectra if s.response.any()])
    false = np.interp(centre, np.arange(590, 961, 5), _FALSE_LINE) * min(gated / GATED_SHARE, 1.0)
    if not false:
        return constant, []
    error = np.hypot(constant.error, GATED_ERROR)
    note = (
        "Calibrated spectra of bright stars have false features, the largest near 640 nm. Here "
        f"they look like a line of {false:+.1f} nm, which was subtracted from every width."
    )
    out = constant._replace(width=constant.width - false, error=error)
    return out, [note] if abs(false) > GATED_ERROR else []


def _calibrated(steady: SteadySpectrum) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients and covariance of both photometers, as ``gaiaxpy.calibrate`` expects them."""
    return calibrated_coefficients(steady), block_diag(*(steady.official(b)[1] for b in BANDS))


# ------------------------------------------------------------------------------ all transits


class _Widths(NamedTuple):
    """One line in every transit."""

    constant: _SteadyLine
    width: np.ndarray  # nm
    error: np.ndarray
    light: np.ndarray  # continuum, W m-2 nm-1
    light_error: np.ndarray  # as a fraction
    misfit: float  # chi-square per degree of freedom of the typical transit, at least one
    places: dict[str, _Place]


def _widths(
    spectra: list[BandSpectrum],
    steady: SteadySpectrum,
    ids: list[int],
    allowed: np.ndarray,
    parts: Mapping[float, float],
    fwhm: float = 0.0,
    systematics: bool = True,
) -> _Widths:
    """Fit every transit in ``ids``. Those not ``allowed`` do not count for the typical misfit."""
    centre, recorded = _middle(parts), recorded_line(parts, fwhm)
    places = _places(steady, recorded)
    constant = _steady_line(*_calibrated(steady), recorded, centre)
    strength = constant.width * constant.continuum
    found: dict[int, list[_Local]] = {i: [] for i in ids}
    for s in spectra:
        if s.band in places and (local := _fit_transit(s, steady, places[s.band], strength)):
            found[s.transit_id].append(local)
    fits = [_join(found[i]) if found[i] else _NOTHING for i in ids]
    level, line, misfit = (np.array([f[k] for f in fits], float) for k in (0, 1, 3))
    covariance = np.array([f.covariance for f in fits]).reshape(-1, 2, 2)
    level = np.where(level > MIN_LEVEL, level, np.nan)
    floor = repeat = 0.0
    if systematics:
        floor, repeat = np.interp(centre, *_QUIET.T), systematic_floor(centre)
    light = level * constant.continuum
    change = line / light
    slope = np.stack([-change / level, 1 / light], axis=1)  # of the width, by level and line
    formal = np.einsum("ti,tij,tj->t", slope, covariance, slope)
    known = misfit[allowed & np.isfinite(level)]
    typical = max(1.0, float(np.median(known))) if len(known) else 1.0
    odd = misfit / typical
    return _Widths(
        constant=constant,
        width=constant.width + change,
        error=np.sqrt((formal + floor**2) * typical * np.where(odd > ODD_TRANSIT, odd, 1.0)),
        light=light,
        light_error=np.hypot(np.sqrt(covariance[:, 0, 0]) / level, repeat),
        misfit=typical,
        places=places,
    )


# ---------------------------------------------------------------------------- does it change?


def _clip(z, visit) -> np.ndarray:
    """Limit each pull to ``CLIP``, or to the largest one with the same sign in its visit.

    A single bad transit then cannot make a change, and a flare seen twice can.
    """
    limit = np.full(len(z), CLIP)
    for i in np.flatnonzero(np.abs(z) > CLIP):
        others = (visit == visit[i]) & (np.arange(len(z)) != i)
        limit[i] = max(CLIP, np.max(z[others] * np.sign(z[i]), initial=0.0))
    return np.clip(z, -limit, limit)


def _pulls(time, width, error) -> np.ndarray:
    """Widths about their robust average, in units of the errors and clipped."""
    middle = np.median(width)
    for _ in range(10):
        weight = 1 / error**2 / np.maximum(np.abs(width - middle) / error / CLIP, 1)
        middle = weight @ width / weight.sum()
    return _clip((width - middle) / error, visit_labels(time))


def _excess(time, width, error) -> float:
    """Mean square pull, near one for a constant line."""
    if len(width) < MIN_TRANSITS:
        return 1.0
    z = _pulls(time, width, error)
    return float(z @ z / (len(z) - 1))


def _p_value(time, width, error, basis: TimeBasis | None) -> float:
    """Probability that a constant line gives widths that differ this much.

    The mean square of the widths about their average, in units of the errors, is compared with an
    F distribution. Its second number of degrees of freedom stands for how well the errors of a
    single star are known. With a period, the sum of two harmonics is tested too, against the
    errors or the scatter that it leaves, whichever is larger. The smaller p-value counts double.

    In 400 quiet stars that set none of the numbers in this module, p < 0.01 came out in 0.5% of
    8,000 tests without a period and in 0.6% with a random period. Where one line was a poor fit,
    it was 3%.
    """
    n, z = len(width), _pulls(time, width, error)
    p = f_distribution.sf(z @ z / (n - 1), n - 1, STAR_FREEDOM)
    k = 2 * HARMONICS
    if basis is None or not basis.periodic or n < 3 * k:
        return float(p)
    angle = 2 * np.pi * np.outer(basis.coordinate(time), np.arange(1, HARMONICS + 1))
    design = np.column_stack([np.ones(n), np.cos(angle), np.sin(angle)]) / error[:, None]
    constant, waves = (z - x @ np.linalg.lstsq(x, z)[0] for x in (design[:, :1], design))
    rest = n - 1 - k
    gain = (constant @ constant - waves @ waves) / k / max(waves @ waves / rest, 1.0)
    return float(min(1.0, 2 * min(p, f_distribution.sf(gain, k, min(rest, STAR_FREEDOM)))))


def _only_visit(time, width, error) -> str | None:
    """Date of the one visit without which the line would not change, if there is one."""
    visit = visit_labels(time)
    z = _clip((width - np.median(width)) / error, visit)
    rest = visit != np.bincount(visit, z**2).argmax()
    if rest.sum() < MIN_TRANSITS or _p_value(time, width, error, None) >= SIGNIFICANT:
        return None
    if _p_value(time[rest], width[rest], error[rest], None) < SIGNIFICANT:
        return None
    return _date(time[~rest].mean())


# ------------------------------------------------------------------------------- the product


def line_curve(
    spectra: list[BandSpectrum],
    model: RatioFit | SteadySpectrum,
    centre: float | str,
    *,
    timebasis: TimeBasis | None = None,
    fwhm: float = 0.0,
    systematics: bool = True,
) -> LineCurve:
    """Flux and width of one spectral line in every transit.

    A transit gets NaN where good samples cover less than 60% of the line.

    Parameters
    ----------
    centre
        Wavelength in nm from 400 to 960, or a name in :data:`LINES`, such as "H alpha" or
        "Ca II triplet".
    timebasis
        Pattern in time, for figures and to test for a change with phase. By default that of
        ``model``, if it is a fit.
    fwhm
        Width of the line itself in nm. XP blurs lines to about 10 nm, so this matters only for
        very broad ones. Left at zero, H alpha loses 3% of its flux at 6 nm (2,700 km/s) and 8% at
        10 nm.
    systematics
        Add the scatter of quiet stars beyond their formal errors, and correct the false line in
        the steady spectra of bright stars. False is for simulations.

    Notes
    -----
    **Errors** are the quoted sample errors with the steady spectrum's error floor, and the scatter
    of quiet stars: 0.05 to 0.3 nm. They are enlarged where one line does not describe the change
    near it. If that is so in the typical transit, they also cover the scatter 20 nm to either side.

    **What it cannot tell.** XP does not resolve lines. H alpha includes [N II], and He I 587.6
    includes Na D. A line that changes is also seen beside itself: 80% of the change one sample away
    (7 to 20 nm), 40% at two, and -20 to -60% from four to six. A warning names a line of
    :data:`LINES` where the change is clearer. Molecular bands of cool stars look like lines too.
    The steady width is then not that of the line, and a change can be one of the bands. Even in
    quiet stars like the Sun it comes out as +0.4 nm at He I 587.6, where there is no emission.
    """
    name, parts = find_line(centre)
    if not 0 <= fwhm <= MAX_FWHM:
        raise ValueError(f"fwhm must be from 0 to {MAX_FWHM:g} nm, not {fwhm:g}.")
    centre = _middle(parts)
    fit = model if isinstance(model, RatioFit) else None
    steady, basis = (fit.steady, timebasis or fit.timebasis) if fit else (model, timebasis)
    if missing := [b.upper() for b in BANDS if b not in steady.coefficients]:
        raise ValueError(f"The steady spectrum has no {missing[0]}. A line needs both photometers.")

    times = {s.transit_id: s.time for s in spectra}
    ids = sorted(times, key=times.get)
    transit_id, time = np.array(ids, np.int64), np.array([times[i] for i in ids], float)
    allowed = _used(model, transit_id).astype(bool)
    found = _widths(spectra, steady, ids, allowed, parts, fwhm, systematics)
    used = allowed & np.isfinite(found.width)
    if used.sum() < MIN_TRANSITS:
        raise ValueError(
            f"{name}: {used.sum()} transits show it well enough, and {MIN_TRANSITS} are needed."
        )

    def elsewhere(there: Mapping[float, float]) -> tuple[np.ndarray, ...]:
        """Times, widths and errors for a line at another place. Empty if it is dark there."""
        try:
            other = _widths(spectra, steady, ids, allowed, there, systematics=systematics)
        except ValueError:
            return (np.empty(0),) * 3
        ok = allowed & np.isfinite(other.width)
        return time[ok], other.width[ok], other.error[ok]

    constant, false_line = found.constant, []
    if systematics:
        constant, false_line = _without_false_line(constant, spectra, centre)
    width = found.width - found.constant.width + constant.width
    enlarged = 1.0
    if found.misfit > POOR_FIT:
        sides = [c for c in (centre - BESIDE, centre + BESIDE) if LIMITS[0] <= c <= LIMITS[1]]
        enlarged = max(1.0, *(_excess(*elsewhere({c: 1.0})) for c in sides)) ** 0.5
    width_error = found.error * enlarged
    flux = width * found.light

    seen = time[used], width[used], width_error[used]
    real = np.sqrt(max(np.var(width[used]) - np.mean(width_error[used] ** 2), 0.0))
    p_value = _p_value(*seen, basis)
    warnings = []
    if p_value < SIGNIFICANT:
        near = {}
        for other, there in LINES.items():
            apart = _apart(found.places, _places(steady, recorded_line(there)))
            if SHARED[0] < apart < SHARED[1]:
                t, w, e = elsewhere(there)
                if len(t) >= MIN_TRANSITS:
                    near[other] = _p_value(t, w, e * enlarged, basis)
        if near and near[clearer := min(near, key=near.get)] < p_value:
            distance = abs(_middle(LINES[clearer]) - centre)
            warnings.append(
                f"The change is clearer at {clearer}, {distance:.0f} nm away, and may belong to "
                "that line. XP blurs the two."
            )
        if day := _only_visit(*seen):
            warnings.append(f"The change rests on one visit, on {day}.")
    if found.misfit > POOR_FIT:
        hidden = "" if p_value < SIGNIFICANT else " A real change may be hidden."
        warnings.append(
            f"One line does not describe what changes here: the fit misses by "
            f"{found.misfit**0.5:.1f} times the errors. Molecular bands do this, and so does the "
            f"light of a neighbour. The errors were enlarged to match, and to cover the scatter "
            f"{BESIDE:g} nm to either side.{hidden}"
        )
    if constant.rough:
        warnings.append(
            "The steady spectrum is not smooth near the line, as in stars with molecular bands, so "
            "the steady width is rough."
        )
    warnings += false_line
    lost = int((allowed & ~used).sum())
    if lost > MAX_LOST * allowed.sum():
        warnings.append(
            f"{lost} of {allowed.sum()} transits have too few good samples at the line. DPAC masks "
            "strong changes as outliers, so compare with dpac_masks=False."
        )
    return LineCurve(
        source_id=steady.source_id,
        centre=centre,
        name=name,
        transit_id=transit_id,
        time=time,
        flux=flux,
        error=np.hypot(found.light * width_error, flux * found.light_error),
        width=width,
        width_error=width_error,
        used=used,
        steady_width=float(constant.width),
        steady_width_error=float(np.hypot.reduce([constant.error, STEADY_ERROR, UNEVEN * real])),
        p_value=p_value,
        timebasis=basis,
        warnings=warnings,
    )
