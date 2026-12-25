"""Shared types. Every other module speaks in these objects.

Conventions used everywhere
---------------------------
* Time is barycentric JD in TCB minus 2455197.5, in days, exactly as in the Gaia tables.
* Wavelength is in nm. Pseudo-wavelength is written ``u`` or ``pwl``.
* ``band`` is ``"bp"`` or ``"rp"`` for a photometer. A wavelength window is a "passband".
* Source and transit identifiers are Python ints (never floats).
* Missing data stay NaN or are listed as rejected with a reason. Nothing becomes zero silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple, Protocol, runtime_checkable

import numpy as np
import pandas as pd
from scipy.interpolate import BSpline

BANDS = ("bp", "rp")
TIME_ORIGIN_JD = 2455197.5
LATEST_DAY = 30000.0  # Gaia days, beyond any observation, so larger numbers are Julian dates
WAVELENGTH_RANGE = (380.0, 1000.0)  # nm, range over which the ratio basis varies
VISIT_GAP_DAYS = 1.0  # transits closer than this belong to one visit


def gaia_days(time, what: str = "The time"):
    """``time`` unchanged, after checking that it can be Gaia's time and not a Julian date."""
    values = np.asarray(time, float)
    largest = values.max(initial=0.0) if np.all(np.isfinite(values)) else np.nan
    if not np.isfinite(largest):
        raise ValueError(f"{what} must be a finite number of days.")
    if largest > LATEST_DAY:
        zero, kind = (TIME_ORIGIN_JD, "Julian date") if largest > 1e6 else (55197.0, "MJD")
        raise ValueError(
            f"{what} {largest:.10g} looks like a {kind}. VariXP counts days from BJD "
            f"{TIME_ORIGIN_JD} (1 January 2010), as Gaia does. Pass {largest - zero:.10g}."
        )
    return time


class Config(NamedTuple):
    """Instrument configuration of one transit in one photometer."""

    fov: int  # 0 preceding, 1 following (GaiaXPy numbering)
    row: int
    gate: int  # 0..3 gated, 4 no gate, 5 no calibration
    window_class: int


NO_GATE = Config(0, 4, 4, 0)  # the reference configuration


class Result:
    """What every result can do: draw itself, turn into a table, and be saved."""

    def plot(self, **options):
        """Draw it, and return the matplotlib figure."""
        from .plot import draw

        return draw(self, **options)

    def to_table(self):
        """An :class:`astropy.table.Table` with units, descriptions and the origin of the data."""
        from .export import to_table

        return to_table(self)

    def to_pandas(self) -> pd.DataFrame:
        """A pandas table with the same columns as :meth:`to_table`."""
        return self.to_table().to_pandas()

    def save(self, path, **notes) -> Path:
        """Save the numbers (.ecsv, .csv, .fits, .vot, .parquet) or the figure (.png, .pdf, .svg).

        The suffix of ``path`` decides. ``dark=True`` draws the figure for a dark page. Further
        arguments are added to the header of a table.
        """
        from .export import save

        return save(self, path, **notes)


@dataclass(eq=False, repr=False)
class BandSpectrum:
    """One transit seen by one photometer, with everything needed to predict it."""

    transit_id: int
    band: str
    time: float
    pwl: np.ndarray  # (n_samples,)
    wavelength: np.ndarray  # (n_samples,) nm
    flux: np.ndarray  # (n_samples,) e-/s
    error: np.ndarray  # (n_samples,)
    good: np.ndarray  # (n_samples,) bool: use this sample in fits
    dpac_masked: np.ndarray  # (n_samples,) bool: flagged in the released table
    response: np.ndarray  # A, (n_samples, n_u)
    u: np.ndarray  # (n_u,) pseudo-wavelengths of the response columns
    u_wavelength: np.ndarray  # (n_u,) nm
    basis: np.ndarray  # D, (n_u, n_coefficients), DR4 mean-spectrum basis at u
    config: Config = NO_GATE
    proc_flags: int = 0

    released_response: np.ndarray | None = None  # before any correction, if ``response`` has one
    fault: str = ""  # why nothing of it can be used, for a reason beyond its samples

    def predict(self, coefficients: np.ndarray, ratio: np.ndarray | None = None) -> np.ndarray:
        """Expected sample fluxes for a steady spectrum, optionally times ``ratio(u)``."""
        h = self.basis @ coefficients
        return self.response @ (h if ratio is None else h * ratio)


@dataclass(eq=False, repr=False)
class SteadySpectrum:
    """Steady spectrum in the DR4 basis, scaled so the median transit scale is one."""

    source_id: int
    coefficients: dict[str, np.ndarray]
    covariances: dict[str, np.ndarray]
    floor: dict[str, float]  # fractional error floor adopted in each photometer
    scales: dict[str, dict[int, float]]  # band -> transit_id -> brightness scale
    rejected: dict[int, str] = field(default_factory=dict)  # transit_id -> reason
    to_official: dict[str, np.ndarray] = field(default_factory=dict)  # band -> (n_c, n_c)

    def official(self, band: str) -> tuple[np.ndarray, np.ndarray]:
        """Coefficients and covariance on the system of ``gaiaxpy.calibrate``.

        ``coefficients`` belong to the corrected instrument response that predicts transits best.
        ``to_official`` converts them to the released response, on which ESA's flux calibration
        and mean spectra are defined. Use these for anything in physical units.
        """
        if band not in self.coefficients:
            raise ValueError(
                f"No transit has enough good {band.upper()} samples, so this star has no "
                "calibrated spectrum."
            )
        c, v = self.coefficients[band], self.covariances[band]
        t = self.to_official.get(band)
        return (c, v) if t is None else (t @ c, t @ v @ t.T)


def wavelength_basis(wavelength, n: int) -> np.ndarray:
    """Smooth functions of log wavelength, shape ``(n_wavelength, n)``.

    ``n=1`` is grey, ``n=2`` adds a slope, ``n=3`` adds curvature. From ``n=4`` it is a cubic
    B-spline basis, which sums to one. Constant outside :data:`WAVELENGTH_RANGE`.
    """
    lo, hi = np.log(WAVELENGTH_RANGE)
    z = np.clip((np.log(np.atleast_1d(np.asarray(wavelength, float))) - lo) / (hi - lo), 0, 1)
    if n < 1:
        raise ValueError("n must be at least 1")
    if n <= 3:
        x = 2 * z - 1
        return np.stack([np.ones_like(x), x, x**2 - 1 / 3][:n], axis=1)
    knots = np.r_[[0.0] * 3, np.linspace(0, 1, n - 2), [1.0] * 3]
    return BSpline.design_matrix(np.minimum(z, 1 - 1e-12), knots, 3).toarray()


def visit_labels(time, gap: float = VISIT_GAP_DAYS) -> np.ndarray:
    """Integer visit label per transit. Transits within ``gap`` days share a visit."""
    time = np.asarray(time, float)
    order = np.argsort(time)
    labels = np.empty(len(time), int)
    labels[order] = np.cumsum(np.r_[0, np.diff(time[order]) > gap]) if len(time) else 0
    return labels


@runtime_checkable
class TimeBasis(Protocol):
    """A pattern of change in time. The fit is linear in ``design(time)``.

    No column may be constant: the steady spectrum already carries the constant.
    """

    name: str
    periodic: bool
    coordinate_label: str  # axis label, e.g. "Orbital phase" or "Time (BJD)"

    @property
    def n_terms(self) -> int: ...

    def design(self, time) -> np.ndarray:
        """``(n_time, n_terms)``"""
        ...

    def prior_scale(self) -> np.ndarray:
        """``(n_terms,)`` relative prior width of each term (1 = full width)."""
        ...

    def coordinate(self, time) -> np.ndarray:
        """Plotting coordinate: phase in [-0.25, 0.75) if periodic, else the time itself."""
        ...

    def time_of(self, coordinate) -> np.ndarray:
        """A time that has this plotting coordinate."""
        ...

    def grid(self, n: int = 200) -> np.ndarray:
        """Coordinates spanning the pattern, for smooth curves and animation."""
        ...

    def reference_times(self) -> np.ndarray:
        """Times whose average defines the reference state (outside eclipse, quiescence)."""
        ...


@dataclass(eq=False, repr=False)
class Verdict(Result):
    """Does the data support a change of colour, judged on held-out visits?"""

    supported: bool
    gain: float  # mean drop in held-out robust loss per sample, against grey variability
    null_gains: np.ndarray  # same statistic for shuffled times
    p_value: float
    n_wavelength: int  # wavelength terms chosen by cross-validation
    n_transits: int
    n_visits: int
    stable: bool  # sign of the gain survives leaving out each detector configuration
    warnings: list[str] = field(default_factory=list)
    sharp: bool = False  # bands or lines change too, which a smooth ratio cannot describe

    def __str__(self) -> str:
        detail = {1: "grey", 2: "a colour slope", 3: "slope and curvature"}.get(
            self.n_wavelength, f"{self.n_wavelength} smooth components"
        )
        head = (
            f"Colour change supported ({detail})"
            if self.supported
            else "No colour change supported"
        )
        p = f"p = {self.p_value:.3g}"
        text = f"{head}: held-out gain {self.gain:+.3f}, {p}, {self.n_visits} visits."
        return " ".join([text, *self.warnings])

    __repr__ = __str__


@dataclass(eq=False, repr=False)
class RatioFit:
    """Spectrum at time t divided by the steady spectrum: ``1 + H(t) r S(wavelength)^T``."""

    source_id: int
    steady: SteadySpectrum  # corrected, so that the ratio is one where the time pattern is zero
    timebasis: TimeBasis
    coefficients: np.ndarray  # r, (n_terms, n_wavelength)
    covariance: np.ndarray  # of r.ravel(), formal
    draws: np.ndarray  # (n_draws, n_terms, n_wavelength), from leaving out whole visits
    tau: float  # prior width
    transit_id: np.ndarray  # (n,) int64, transits that entered the fit or were rejected
    time: np.ndarray  # (n,)
    scale: np.ndarray  # (n,) residual brightness scale per transit, near 1
    used: np.ndarray  # (n,) bool
    reason: list[str]  # (n,) why a transit was rejected, "" if used
    verdict: Verdict

    @property
    def n_wavelength(self) -> int:
        return self.coefficients.shape[1]

    def ratio(self, wavelength, time) -> np.ndarray:
        """``(n_time, n_wavelength)`` flux relative to the steady spectrum."""
        h = self.timebasis.design(np.atleast_1d(np.asarray(time, float)))
        return 1 + h @ self.coefficients @ wavelength_basis(wavelength, self.n_wavelength).T

    def ratio_draws(self, wavelength, time) -> np.ndarray:
        """``(n_draws, n_time, n_wavelength)``; use percentiles of this for intervals."""
        h = self.timebasis.design(np.atleast_1d(np.asarray(time, float)))
        s = wavelength_basis(wavelength, self.n_wavelength)
        return 1 + np.einsum("tk,dkm,wm->dtw", h, self.draws, s)

    def reference_ratio(self, wavelength, draws: bool = False) -> np.ndarray:
        """Ratio averaged over the reference state: ``(n_w,)``, or ``(n_draws, n_w)``."""
        t = self.timebasis.reference_times()
        if draws:
            return self.ratio_draws(wavelength, t).mean(axis=1)
        return self.ratio(wavelength, t).mean(axis=0)


# --------------------------------------------------------------------------- products


@dataclass(eq=False, repr=False)
class LightCurve(Result):
    """Synthetic light curves. Arrays are ``(n_transits, n_passbands)``."""

    source_id: int
    passbands: list[str]  # labels, e.g. "400–500 nm" or "SDSS g"
    windows: list[tuple[float, float]]  # nm, effective extent of each passband
    transit_id: np.ndarray
    time: np.ndarray
    flux: np.ndarray  # relative to the steady spectrum unless ``unit`` says otherwise
    error: np.ndarray
    used: np.ndarray  # (n_transits,) bool
    unit: str = "relative"
    timebasis: TimeBasis | None = None  # lets plots fold without being told how
    model: np.ndarray | None = None  # smooth model at grid(), (n_grid, n_passbands)
    model_coordinate: np.ndarray | None = None
    supported: bool = True  # False when the verdict does not support a colour change

    def __repr__(self) -> str:
        transits = f"{self.used.sum()} of {len(self.used)} transits used"
        names = ", ".join(self.passbands)
        return f"<varixp.LightCurve Gaia DR4 {self.source_id}: {names}, {self.unit}, {transits}>"


@dataclass(eq=False, repr=False)
class Spectrum(Result):
    """A spectrum or a spectral difference, with a 68% interval."""

    wavelength: np.ndarray  # nm
    value: np.ndarray
    low: np.ndarray
    high: np.ndarray
    unit: str  # "W m-2 nm-1", "fraction", ...
    label: str
    coordinate: float | None = None  # phase or time it refers to
    supported: bool = True  # False when the verdict does not support a colour change

    def __repr__(self) -> str:
        span = f"{self.wavelength[0]:.0f}-{self.wavelength[-1]:.0f} nm"
        return f"<varixp.Spectrum {self.label}: {span}, {self.unit}>"


@dataclass(eq=False, repr=False)
class Periodogram(Result):
    """Chromatic periodogram."""

    frequency: np.ndarray  # 1/day
    total: np.ndarray  # fraction of variance explained, any change
    colour: np.ndarray  # fraction explained by change of colour alone
    window: np.ndarray  # spectral window of the sampling, 0..1
    best_frequency: float
    best_colour_frequency: float
    false_alarm: float  # for the highest total peak
    aliases: list[tuple[float, str]] = field(default_factory=list)
    baseline: float = np.inf  # days from the first transit to the last
    colour_false_alarm: float = np.nan  # for the highest colour peak

    @property
    def trend(self) -> bool:
        """Were fewer than two cycles seen? Then this may be a trend or an outburst."""
        return self.best_frequency * self.baseline < 2

    def __repr__(self) -> str:
        chance = f"false-alarm probability {self.false_alarm:.1g}"
        return f"<varixp.Periodogram best period {1 / self.best_frequency:.7g} d, {chance}>"


@dataclass(eq=False, repr=False)
class QualityReport(Result):
    """What was kept, what was dropped and why."""

    source_id: int
    table: pd.DataFrame  # one row per transit and band, columns below
    residuals: dict[str, np.ndarray]  # band -> (n_rows_in_band, n_samples), in sigma
    pwl: dict[str, np.ndarray]  # band -> same shape
    warnings: list[str] = field(default_factory=list)

    def __repr__(self) -> str:
        n, used = (t["transit_id"].nunique() for t in (self.table, self.table[self.table["used"]]))
        head = f"Gaia DR4 {self.source_id}: {used} of {n} transits usable"
        return "\n  - ".join([head, *self.warnings])

    COLUMNS = (
        "transit_id",
        "band",
        "time",
        "fov",
        "row",
        "gate",
        "window_class",
        "n_good",
        "n_dpac_masked",
        "n_spikes",
        "scale",
        "chi2",
        "used",
        "reason",
    )
