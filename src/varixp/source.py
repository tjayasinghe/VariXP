"""The object a user holds: one star, from download to report."""

from __future__ import annotations

import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import io, plot, products
from .calibration import find_calibration, provenance
from .core import (
    BandSpectrum,
    LightCurve,
    Periodogram,
    QualityReport,
    RatioFit,
    Spectrum,
    SteadySpectrum,
    TimeBasis,
)
from .export import save, to_table
from .instrument import build_spectra
from .model import Eclipses, Periodic, fit_ratio
from .plot.animate import NothingToShow
from .quality import (
    BRIGHT,
    extra_light_warning,
    is_bright,
    mask_warnings,
    neighbour_warning,
    quality_report,
)
from .sed import (
    BinaryParameters,
    CoefficientData,
    CycleParameters,
    Explanation,
    InfraredData,
    MapExtinction,
    StarParameters,
    explain_change,
    fit_binary,
    fit_cycle,
    fit_star,
    map_extinction,
)
from .sed.causes import check_pattern
from .sed.dustmap import NoDustMap, position
from .sed.fit import measured
from .steady import fit_steady

DEFAULT_WINDOWS = [(400.0, 500.0), (750.0, 900.0)]
MIN_PARALLAX_SNR = 10  # below this, the figures give no distance
MAX_RUWE = 1.4  # usual limit for a good astrometric solution of a single star
WHOLE_CYCLE = ((0.0, 1.0),)  # reference state of pulsating and rotating stars: the average


UNCORRECTED = (
    "ESA gives no correction for this parallax. The distance may be too large, by about 7% at "
    "1 kpc and more beyond."
)


LONGEST = 10  # longest period that makes sense, in units of the time that Gaia observed
TOO_FEW_DIGITS = (
    "The period {:.10g} d has too few digits to follow the cycles through these data, and too many "
    "periods are possible to choose one. Give more digits, or search with `star.periodogram()` "
    "(`varixp period`)."
)
BEYOND = (
    "The star may lie beyond the last star of the dust map, so the map was not used. Its A0 of "
    "{} is a lower limit."
)
MAY_ECLIPSE = (
    "DR4 lists this star as an eclipsing binary. Eclipses are not among these causes: fit them "
    "with `star.eclipses(period)` and use `binary_parameters()`."
)
DUST_CONFLICT = 3.0  # errors, between the dust map and the fit that used it
HEADINGS = {  # of the figures in a report
    "StarParameters": "Temperature, radius and luminosity",
    "CycleParameters": "Temperature and radius through the change",
    "BinaryParameters": "Both stars of the binary",
}


class _Measurements(NamedTuple):
    data: CoefficientData
    parallax: tuple[float, float] | None
    infrared: InfraredData | None
    uncorrected: bool


def _optional(fetch, source_id: int, missing, what: str):
    """Catalogue extras: a failure costs the extra, not the analysis."""
    try:
        return fetch(source_id)
    except (io.ArchiveError, KeyError) as error:
        warnings.warn(f"Continuing without {what}. {error.args[0]}", stacklevel=3)
        return missing


def _with_error(best) -> str:
    digits = max(1 - int(np.floor(np.log10(best.error))), 0)
    return f"{best.period:.{digits}f} +- {best.error:.{digits}f}"


def _report_dust(
    result: StarParameters | BinaryParameters, found: MapExtinction | NoDustMap | None
) -> None:
    """Record what the dust map gave, and warn when it was no help."""
    if found is None:
        return
    if isinstance(found, NoDustMap):
        result.warnings.append(f"{found} The extinction comes from the spectrum alone.")
        return
    if found.beyond:
        result.warnings.append(BEYOND.format(found))
        return
    result.dust_map = found
    if abs(result["a0"] - found.value) > DUST_CONFLICT * found.error:
        result.warnings.append(
            f"The spectrum does not fit the dust map (A0 = {found}). The map misses much of the "
            "dust where there is more than about 3 mag, and the models misfit cool stars. Compare "
            "with `extinction=None`."
        )


def load(star, source: str | Path = "auto", *, calibration=None, dpac_masks: bool = True) -> Source:
    """Get a star by its name, position or Gaia number.

    ``star`` is a name ("IQ Per"), a DR4 number (203551385701760 or "Gaia DR4 203551385701760"),
    a DR3 number ("Gaia DR3 246797724301643904") or a position ("03:59:44.7 +48:09:04", or a pair
    in degrees). See :func:`varixp.io.resolve`.

    ``source`` is "auto" (a copy you already have, the Gaia Archive, then ESA's bulk files),
    "archive", "bulk" or the path of a local file. ``dpac_masks=False`` keeps samples that DPAC
    masked as outliers. Its test can remove a real event, and the verdict warns when it may have.
    """
    find_calibration(calibration)  # before a download that would be of no use without it
    source_id = io.resolve(star)
    epochs = io.load_epochs(source_id, source=source)
    name = io.names.given_name(star)
    return Source(epochs, source_id, name=name, calibration=calibration, dpac_masks=dpac_masks)


class Source:
    """One star with its epoch spectra. Results are computed when first asked for."""

    def __init__(
        self,
        epochs: pd.DataFrame,
        source_id=None,
        *,
        name: str | None = None,
        calibration=None,
        use_archive: bool = True,
        dpac_masks: bool = True,
    ):
        """``epochs`` is a table from :func:`varixp.io.read_epochs`. ``name`` is shown in figures.

        ``use_archive=False`` keeps everything offline: no photometry, periods or summary.
        """
        ids = epochs["source_id"].unique()
        if source_id is None:
            if len(ids) != 1:
                raise ValueError(f"The table holds {len(ids)} sources. Pass source_id.")
            source_id = ids[0]
        self.source_id = io.source_number(source_id)
        self.epochs = epochs[epochs["source_id"] == self.source_id]
        if self.epochs.empty:
            raise ValueError(f"The table has no transits of Gaia DR4 {self.source_id}.")
        self.name = name
        self._calibration = calibration
        self._use_archive = use_archive
        self._period_unknown: Exception | None = None  # why the variability tables did not answer
        self._dpac_masks = dpac_masks
        self._variability: list[dict] | None = None

    def __repr__(self) -> str:
        return f"<varixp.Source {self.label}, {len(self.epochs)} transits>"

    @property
    def label(self) -> str:
        """How figures and tables call the star."""
        number = f"Gaia DR4 {self.source_id}"
        return f"{self.name} ({number})" if self.name else number

    # ---------------------------------------------------------------- data and calibration

    @cached_property
    def spectra(self) -> list[BandSpectrum]:
        """Every usable transit with its instrument response."""
        path = find_calibration(self._calibration)
        return build_spectra(self.epochs, path, dpac_masks=self._dpac_masks)[self.source_id]

    @property
    def n_transits(self) -> int:
        """How many transits have a spectrum. DR4 also lists transits without one."""
        return len({s.transit_id for s in self.spectra})

    @cached_property
    def steady(self) -> SteadySpectrum:
        """The steady spectrum, fitted to all transits with a free brightness for each."""
        return fit_steady(self.spectra, source_id=self.source_id)

    @cached_property
    def summary(self) -> dict:
        """Position, magnitude, colour and parallax from ``gaia_source``."""
        if not self._use_archive:
            return {}
        return _optional(io.fetch_source, self.source_id, {}, "the catalogue summary")

    @cached_property
    def neighbours(self) -> list[dict]:
        """Other stars in DR4 within 5 arcsec, the nearest first.

        Each has a ``source_id``, a ``separation`` in arcsec and a ``flux_ratio``, its G flux
        divided by that of this star. A close and bright one can fake a change of colour. Then
        :meth:`fit` and :meth:`quality` warn.
        """
        if not self._use_archive:
            return []
        return _optional(io.fetch_neighbours, self.source_id, [], "the check for close neighbours")

    @property
    def parallax(self) -> tuple[float, float] | None:
        """Parallax and error in mas, after ESA's own correction (``tentative_parallax_bias``).

        Without the correction, of about 0.07 mas, distances come out 7% too large at 1 kpc.
        """
        star = self.summary
        value, error = star.get("parallax"), star.get("parallax_error")
        if value is None or not error or not np.isfinite(value + error):
            return None
        bias = star.get("tentative_parallax_bias")
        return value - (bias if bias is not None and np.isfinite(bias) else 0.0), error

    @property
    def variability(self) -> list[dict]:
        """Entries in the DR4 variability tables, with the class, the period and the eclipses."""
        if self._variability is None and self._use_archive:
            try:
                self._variability, self._period_unknown = io.fetch_variability(self.source_id), None
            except (io.ArchiveError, KeyError) as error:  # the next call asks again
                self._period_unknown = error
                warnings.warn(
                    f"Continuing without the catalogue period and eclipses. {error.args[0]}",
                    stacklevel=2,
                )
        return self._variability or []

    @variability.setter
    def variability(self, rows: list[dict]) -> None:
        self._variability = rows

    @cached_property
    def photometry(self) -> pd.DataFrame | None:
        """Epoch photometry in G, BP and RP."""
        if not self._use_archive:
            return None
        return _optional(io.fetch_photometry, self.source_id, None, "G photometry")

    @cached_property
    def provenance(self) -> dict:
        """Name and SHA-256 checksum of the calibration file, to tell results apart later."""
        found = provenance(self._calibration)
        return {"calibration": found["name"], "calibration_sha256": found["sha256"]}

    def quality(self) -> QualityReport:
        """What was kept, what was dropped and why."""
        report = quality_report(self.spectra, self.steady)
        if empty := len(self.epochs) - self.n_transits:
            have = "transit has" if empty == 1 else "transits have"
            report.warnings.insert(0, f"{empty} more {have} no spectrum in DR4.")
        if other := self._other_light():
            report.warnings.append(other)
        return report

    def _other_light(self) -> str | None:
        """Warn of light in the spectra that is not the star's, from a known neighbour or not."""
        if crowded := neighbour_warning(self.neighbours):
            return crowded
        g = self.summary.get("phot_g_mean_mag")
        if g is None:
            return None
        return extra_light_warning(self.steady, products.steady_magnitude(self.steady, "Gaia G"), g)

    # --------------------------------------------------------------------------- products

    def spectrum(self, wavelength=None) -> Spectrum:
        """Calibrated steady spectrum in W m-2 nm-1."""
        return products.steady_flux(self.steady, wavelength)

    def local_spectra(self, times=None, width: float = 30.0, wavelength=None) -> list[Spectrum]:
        """Calibrated spectra fitted only to transits within about ``width`` days of each time.

        Use these when bands or lines change, which a smooth change of colour cannot follow.
        ``times`` defaults to one per visit.
        """
        return products.local_spectra(
            self.spectra, self.steady, times, width, wavelength=wavelength
        )

    def lightcurves(
        self, passbands=DEFAULT_WINDOWS, unit: str = "relative", fit: RatioFit | None = None
    ) -> LightCurve:
        """Brightness of every transit in each passband, relative to the steady spectrum.

        ``passbands`` are windows in nm, such as ``(400, 500)``, or filters, such as "SDSS g"
        (see :func:`varixp.available_filters`). ``unit="mag"`` gives
        magnitudes: Vega for Johnson, Cousins and Gaia filters, AB for all others and for windows.
        """
        return products.light_curve(self.spectra, fit or self.steady, passbands, unit=unit)

    def line(
        self, centre: float | str, timebasis: TimeBasis | None = None, fwhm: float = 0.0
    ) -> products.LineCurve:
        """Flux and width of one spectral line in every transit, and whether it changes.

        ``centre`` is a wavelength in nm from 400 to 960 or a name, such as "H alpha" (see
        ``varixp.products.LINES``). With a periodic ``timebasis`` the line is also tested for a
        change with phase. See :func:`varixp.products.line_curve` for what XP can tell of a line.
        """
        return products.line_curve(
            self.spectra, self.steady, centre, timebasis=timebasis, fwhm=fwhm
        )

    def periodogram(self, minimum_frequency=None, maximum_frequency=None) -> Periodogram:
        """Search for periods in brightness and in colour."""
        return products.chromatic_periodogram(
            self.spectra, self.steady, minimum_frequency, maximum_frequency
        )

    def esa_mean(self, wavelength=None) -> Spectrum:
        """ESA's own DR4 mean spectrum, to compare with :meth:`spectrum`."""
        if not self._use_archive:
            raise ValueError(
                "ESA's mean spectrum comes from the Gaia Archive, and this star was loaded without "
                f"it. Use vx.load({self.source_id})."
            )
        table = self.mean_spectrum
        if table is None:  # offline, or the first attempt failed
            table = io.fetch_mean_spectrum(self.source_id)
        return products.esa_mean_flux(table, wavelength)

    @cached_property
    def mean_spectrum(self) -> pd.DataFrame | None:
        """ESA's mean spectrum as it is in the Archive: coefficients, errors and correlations."""
        if not self._use_archive:
            return None
        return _optional(io.fetch_mean_spectrum, self.source_id, None, "ESA's mean spectrum")

    @cached_property
    def infrared(self) -> dict:
        """2MASS and WISE magnitudes with errors, such as ``{"J": (10.0, 0.02)}``."""
        if not self._use_archive:
            return {}
        return _optional(io.fetch_infrared, self.source_id, {}, "2MASS and WISE")

    @cached_property
    def esa_parameters(self) -> dict:
        """ESA's own temperature, extinction, radius and luminosity, where they exist."""
        if not self._use_archive:
            return {}
        return _optional(io.fetch_esa_parameters, self.source_id, {}, "ESA's parameters")

    def parameters(
        self,
        *,
        extinction: tuple[float, float] | str | None = "map",
        metallicity: tuple[float, float] | None = None,
        parallax: tuple[float, float] | None = None,
        infrared: dict | None = None,
        rv: float = 3.1,
        grid=None,
    ) -> StarParameters:
        """Temperature, extinction, radius and luminosity, from model atmospheres.

        Fits ESA's mean spectrum (or, offline, VariXP's steady spectrum) together with 2MASS and
        WISE. The first call downloads the Castelli & Kurucz (2004) models, 43 MB, from STScI.

        ``extinction`` (A0), ``metallicity`` and ``parallax`` (mas) are ``(value, error)`` and
        replace the defaults. By default the extinction comes from :meth:`dust_map`; ``None``
        leaves it to the spectrum. The radius and luminosity need a parallax known to 20%.
        ``infrared`` is ``{"J": (magnitude, error), ...}``, or
        ``{}`` to use the Gaia spectrum alone.
        """
        known = self._measurements(parallax, infrared)
        dust, found = self._known_dust(extinction, known.parallax, rv)
        options = {} if metallicity is None else {"metallicity": metallicity}
        star = fit_star(
            known.data,
            known.parallax,
            known.infrared,
            dust,
            rv=rv,
            grid=grid,
            **options,
        )
        if known.uncorrected and "distance" in star.summary:
            star.warnings.append(UNCORRECTED)
        _report_dust(star, found)
        return star

    def dust_map(
        self, parallax: tuple[float, float] | None = None, rv: float = 3.1
    ) -> MapExtinction | None:
        """Extinction A0 at this star's distance in the 3D dust map of Wang et al. (2025).

        With a poor parallax, it is the average over all distances that the parallax allows, with
        an error to match. ``None`` without any parallax. The first call downloads the map (421 MB)
        from GitHub.
        """
        parallax = self.parallax if parallax is None else measured("parallax", parallax)
        if parallax is None:
            return None
        place = self.summary.get("ra"), self.summary.get("dec")
        if None in place:
            place = position(self.source_id)
        return map_extinction(*place, parallax, rv)

    def _known_dust(self, extinction, parallax, rv: float):
        """The extinction that a fit should respect, and the dust map's answer if it was asked."""
        if not isinstance(extinction, str):
            return extinction, None
        if extinction != "map":
            raise ValueError(
                f'extinction must be (value, error), "map" or None, not {extinction!r}'
            )
        try:
            found = self.dust_map(parallax, rv) if parallax else None
        except NoDustMap as problem:
            return None, problem
        if found is None:
            return None, NoDustMap("The dust map was not used, because the star has no parallax.")
        return (None if found.beyond else found), found

    def _measurements(self, parallax, infrared) -> _Measurements:
        """What a model of the star has to explain, from the Archive or as given."""
        with ThreadPoolExecutor(3) as pool:  # the Archive is slow, so ask all at once
            mean = pool.submit(lambda: self.mean_spectrum)
            found = pool.submit(lambda: self.infrared if infrared is None else infrared)
            pool.submit(lambda: self.summary)
        table, magnitudes = mean.result(), found.result()
        data = (
            CoefficientData.from_steady(self.steady)
            if table is None
            else CoefficientData.from_esa(table)
        )
        bias = self.summary.get("tentative_parallax_bias")
        return _Measurements(
            data,
            self.parallax if parallax is None else measured("parallax", parallax),
            InfraredData.from_magnitudes(magnitudes),
            parallax is None and (bias is None or not np.isfinite(bias)),
        )

    def timebasis(self, period: float | None = None, epoch: float | None = None) -> TimeBasis:
        """The DR4 catalogue's own description of this star's variability.

        ``period`` replaces the listed one. A star that DR4 lists as an eclipsing binary keeps its
        eclipses if ``period`` is about the listed period, half of it or twice as long: they are
        then found again with :meth:`eclipses`. Otherwise the pattern is that of :meth:`periodic`.
        """
        if period is not None:
            listed = [r["period"] for r in self.variability if r.get("primary_phase") is not None]
            same = any(p and abs(period / p / k - 1) < 0.01 for p in listed for k in (0.5, 1, 2))
            return (self.eclipses if same else self.periodic)(period, epoch)
        for row in self.variability:
            if row.get("primary_phase") is not None and row.get("period"):
                return Eclipses.from_gaia(
                    reference_time=row["reference_time"],
                    frequency=1 / row["period"],
                    derived_primary_ecl_phase=row["primary_phase"],
                    derived_primary_ecl_duration=row["primary_duration"],
                    derived_secondary_ecl_phase=row.get("secondary_phase"),
                    derived_secondary_ecl_duration=row.get("secondary_duration"),
                )
        for row in self.variability:
            if row.get("period"):
                return self.periodic(
                    row["period"], row.get("reference_time"), WHOLE_CYCLE, refine=False
                )
        advice = (
            "Pass a pattern of change, such as `star.periodic(period)` or `vx.Smooth()`, or on the "
            "command line `--period P`, or `--smooth` with `varixp report`. `star.periodogram()` "
            "(`varixp period`) searches for a period."
        )
        if self._period_unknown is not None:
            raise io.ArchiveError(
                "The Gaia Archive did not answer, so VariXP does not know whether DR4 lists a "
                f"period for {self.label}. Try again later. {advice}"
            )
        raise LookupError(f"DR4 lists no period for {self.label}. {advice}")

    def periodic(
        self, period: float, epoch: float | None = None, reference_phases=None, refine: bool = True
    ) -> Periodic:
        """A :class:`Periodic` pattern. Without ``epoch``, phase zero is the deepest minimum.

        A period with too few digits for years of data is replaced by the best one nearby, with a
        warning, unless ``refine=False``. See :meth:`refine_period`.
        """
        self._check_length(period)
        if refine:
            best = products.refine_period(self.spectra, self.steady, period)
            if not best.covered:
                warnings.warn(TOO_FEW_DIGITS.format(period), stacklevel=2)
            elif best.coarse:
                why = "has too few digits for" if best.rounded else "does not quite fit"
                warnings.warn(
                    f"The period {period:.10g} d {why} these data. Using {_with_error(best)} d, "
                    "which fits much better.",
                    stacklevel=2,
                )
                period = best.period
        if epoch is None:
            epoch = self._time_of_minimum(period)
        options = {"reference_phases": reference_phases} if reference_phases else {}
        return Periodic(period, epoch=epoch, harmonics="auto", **options)

    def _check_length(self, period: float) -> None:
        Periodic(period)  # checks the number
        observed = np.ptp([s.time for s in self.spectra]) if self.spectra else 0.0
        if 0 < LONGEST * observed < period:
            raise ValueError(
                f"A period of {period:.10g} d is far longer than the {observed:.0f} d in which "
                "Gaia saw this star. Use vx.Smooth() (`--smooth`) for a slow change."
            )

    def eclipses(
        self,
        period: float,
        epoch: float | None = None,
        duration: float | None = None,
        secondary_phase: float | None = None,
        refine: bool = True,
    ) -> Eclipses:
        """An :class:`Eclipses` pattern for a binary whose period you know.

        Use it where the DR4 catalogue lists no eclipses, or the wrong ones. ``epoch`` is the
        middle of a primary eclipse in Gaia days, ``duration`` the full width of an eclipse in
        cycles and ``secondary_phase`` the phase of the other eclipse. What is left out is found
        from the brightness of all transits. ``refine`` is that of :meth:`periodic`.
        """
        pattern = self.periodic(period, epoch, refine=refine)
        return products.find_eclipses(
            self.spectra,
            self.steady,
            pattern.period,
            pattern.epoch,
            duration,
            secondary_phase,
            fixed_epoch=epoch is not None,
        )

    def refine_period(self, period: float) -> tuple[float, float]:
        """The best period near ``period``, and its error, in days.

        It uses the brightness of all transits and searches as far as the last digit of ``period``
        allows. The error comes from repeating the search with visits drawn at random.
        """
        best = products.refine_period(self.spectra, self.steady, period)
        if not best.covered:
            warnings.warn(TOO_FEW_DIGITS.format(period), stacklevel=2)
        elif not best.found:
            warnings.warn(f"The brightness does not repeat with {period:.10g} d.", stacklevel=2)
        return best.period, best.error

    def _time_of_minimum(self, period: float) -> float:
        curve = self.lightcurves()
        flux, error = curve.flux.mean(axis=1), np.hypot.reduce(curve.error, axis=1)
        ok = curve.used & np.isfinite(flux)
        if ok.sum() < 3:
            raise ValueError(
                f"Only {ok.sum()} usable transits. That is too few to find the minimum. "
                "Give it yourself with `epoch`."
            )
        pattern = Periodic(period, epoch=float(np.median(curve.time)), harmonics=4)
        design = np.column_stack([np.ones(ok.sum()), pattern.design(curve.time[ok])])
        floor = 0.05 * np.std(flux[ok])  # keeps a gap in phase from inventing a deep minimum
        weight = 1 / np.hypot(error[ok], floor)
        ridge = np.diag(np.r_[0.0, 1 / (np.std(flux[ok]) * pattern.prior_scale())])
        a = np.vstack([design * weight[:, None], ridge])
        y = np.r_[flux[ok] * weight, np.zeros(len(ridge))]
        fit = np.linalg.lstsq(a, y, rcond=None)[0]
        times = pattern.epoch + period * np.linspace(0, 1, 500, endpoint=False)
        return float(times[(pattern.design(times) @ fit[1:]).argmin()])

    def anchor(self) -> dict[int, tuple[float, float]] | None:
        """Relative G flux per transit, which ties the brightness scale to other detectors."""
        if self.photometry is None:
            return None
        g = self.photometry
        g = g[(g["band"].str.lower() == "g") & ~g["rejected"].astype(bool) & (g["flux"] > 0)]
        if g.empty:
            return None
        middle = float(g["flux"].median())
        rows = zip(g["transit_id"], g["flux"], g["flux_error"], strict=True)
        return {int(i): (float(f) / middle, float(e) / middle) for i, f, e in rows}

    def _pattern(self, timebasis) -> TimeBasis:
        """A pattern of change that was given, checked and with its phase zero."""
        if isinstance(timebasis, type) or not hasattr(timebasis, "design"):
            raise TypeError(
                f"{timebasis!r} is not a pattern of change. Pass star.periodic(0.24), "
                "vx.Eclipses(...), vx.Smooth(...), vx.States(...) or vx.Template(...)."
            )
        period = getattr(timebasis, "period", None)
        if period:
            self._check_length(period)
        if period and getattr(timebasis, "epoch", 0.0) is None:
            return replace(timebasis, epoch=self._time_of_minimum(period))
        return timebasis

    def sensitivity(
        self,
        timebasis: TimeBasis | None = None,
        *,
        level: float = 0.95,
        periods: tuple[float, float] | None = None,
        n: int | None = None,
        seed: int = 0,
    ) -> products.Sensitivity:
        """How large a change of colour would have been found, had it been there.

        Adds changes of known size to the star's own transits and repeats the test on each. Use it
        when no change is found, to say what is ruled out. The ``limit`` of the result is the size
        from which a share ``level`` of the changes is found: 0.01 means that blue light (400-500
        nm) gains 1% on red light (750-900 nm) between the extremes of the change.

        With a ``timebasis``, such as ``star.periodic(0.7)`` or ``vx.Smooth()``, the changes follow
        that pattern, and the test is the verdict of :meth:`fit`. This takes about a minute. Without
        one they are sine waves of any period, or within ``periods``, a shortest and a longest one
        in days. The test is then the colour peak of :meth:`periodogram`. ``n`` is the number of
        changes to try. See :func:`varixp.products.sensitivity`.
        """
        if timebasis is not None:
            timebasis = self._pattern(timebasis)
        return products.sensitivity(
            self.spectra, self.steady, timebasis, level=level, periods=periods, n=n, seed=seed
        )

    def fit(self, timebasis: TimeBasis | None = None, **options) -> Analysis:
        """Fit how the spectrum changes, and test whether the change of colour is real.

        Without ``timebasis``, uses the period or eclipses in the DR4 variability tables.
        ``options`` are those of :func:`varixp.model.fit_ratio`, such as ``n_null``, the number of
        repeats with shuffled times.
        """
        given = timebasis is not None
        timebasis = self._pattern(timebasis if given else self.timebasis())
        period = getattr(timebasis, "period", None)
        options.setdefault("anchor", self.anchor())
        with ThreadPoolExecutor(1) as pool:  # the Archive is slow, so ask while the fit runs
            known = pool.submit(lambda: (self.neighbours, self.summary))
            fit = fit_ratio(self.spectra, self.steady, timebasis, **options)
        known.result()
        if other := self._other_light():
            fit.verdict.warnings.append(other)
        if period and given:
            best = products.refine_period(self.spectra, self.steady, period)
            if not best.covered:
                fit.verdict.warnings.append(TOO_FEW_DIGITS.format(period))
            elif best.coarse:
                fit.verdict.warnings.append(
                    f"{_with_error(best)} d fits much better than the given period, "
                    f"{period:.10g} d. `star.periodic({period:.10g})` refines it."
                )
        if is_bright([s.config.gate for s in self.spectra]):
            fit.verdict.warnings.append(BRIGHT)
        if mask_warnings(self.spectra):
            fit.verdict.warnings.append(
                "DPAC masked data in the transits of unusual brightness, perhaps the event itself. "
                "Compare with dpac_masks=False (`--ignore-dpac-masks`)."
            )
        return Analysis(self, fit)


class Analysis:
    """A fitted star: spectra at any phase, figures, animation and report."""

    def __init__(self, source: Source, fit: RatioFit):
        self.source = source
        self.fit = fit

    def __repr__(self) -> str:
        return f"<varixp.Analysis {self.source.label}: {self.verdict}>"

    @property
    def verdict(self):
        """Whether the data support a change of colour, with the evidence."""
        return self.fit.verdict

    def lightcurves(self, passbands=None, unit: str = "relative") -> LightCurve:
        """Light curves with the fitted model, in a blue and a red window or in ``passbands``.

        ``passbands`` and ``unit`` are those of :meth:`Source.lightcurves`.
        """
        if passbands is None and unit == "relative":
            return self._two_curves
        return products.light_curve(
            self.source.spectra, self.fit, passbands or DEFAULT_WINDOWS, unit=unit
        )

    def line(self, centre: float | str, fwhm: float = 0.0) -> products.LineCurve:
        """Flux and width of one spectral line in every transit. See :meth:`Source.line`."""
        return products.line_curve(self.source.spectra, self.fit, centre, fwhm=fwhm)

    @cached_property
    def _two_curves(self) -> LightCurve:
        return products.light_curve(self.source.spectra, self.fit, DEFAULT_WINDOWS)

    def spectrum(self, *, time=None, phase=None, wavelength=None) -> Spectrum:
        """Calibrated spectrum at a time or phase, with a 68% interval.

        Times are Gaia days (BJD - 2455197.5). Without a period they must lie within the data.
        """
        return products.spectrum_at(self.fit, time=time, phase=phase, wavelength=wavelength)

    def local_spectra(self, at=None, width: float | None = None, wavelength=None) -> list[Spectrum]:
        """Calibrated spectra fitted only to nearby transits, so that bands and lines can change.

        ``at`` holds phases if the fit is periodic, otherwise times. The default is ten phases, or
        one time per visit. ``width`` is in cycles (default 0.05) or days (default 30).
        """
        basis = self.fit.timebasis
        if basis.periodic:
            at = np.linspace(0, 0.9, 10) if at is None else np.atleast_1d(np.asarray(at, float))
        times = basis.time_of(at) if basis.periodic else at
        out = products.local_spectra(
            self.source.spectra,
            self.fit.steady,
            times,
            width,
            period=getattr(basis, "period", None),
            wavelength=wavelength,
            exclude=self.fit.transit_id[~self.fit.used].tolist(),
        )
        for k, s in enumerate(out):
            s.supported = self.verdict.supported
            if basis.periodic:
                s.label, s.coordinate = f"Phase {at[k]:.2f}", float(at[k])
        return out

    def parameters(self, star: StarParameters | None = None, n: int = 60) -> CycleParameters:
        """Temperature, radius and luminosity through the cycle, or through time.

        ``star`` holds the steady parameters. By default they come from ``source.parameters()``.
        """
        return fit_cycle(self.fit, star or self.source.parameters(), n)

    def explain(self, star: StarParameters | None = None) -> Explanation:
        """What may cause the change: temperature, size, dust, spots, hot light or a line.

        Each cause predicts the colour of visits that it has not seen, and those that predict much
        worse than the best are ruled out. ``answer`` names the cause that is left, or is ``None``
        if several are possible or none is enough. See :func:`varixp.sed.explain_change`.

        ``star`` holds the steady parameters. By default they come from ``source.parameters()``.
        """
        check_pattern(self.fit)  # before anything is downloaded
        star = star or self.source.parameters()
        out = explain_change(self.source.spectra, self.fit, star, self.source.anchor())
        if any(
            row.get("primary_phase") is not None or row.get("class") == "ECL"
            for row in self.source.variability
        ):
            out.warnings.insert(0, MAY_ECLIPSE)
        return out

    def binary_parameters(
        self,
        *,
        extinction: tuple[float, float] | str | None = "map",
        metallicity: tuple[float, float] | None = None,
        parallax: tuple[float, float] | None = None,
        infrared: dict | None = None,
        rv: float = 3.1,
        grid=None,
    ) -> BinaryParameters:
        """Temperature, radius and luminosity of both stars of an eclipsing binary.

        Needs a fit with :class:`varixp.Eclipses`, the default for stars in Gaia's catalogue of
        eclipsing binaries. The options are those of :meth:`Source.parameters`. The stars are
        treated as spheres, so the result is best when they are well apart.
        """
        known = self.source._measurements(parallax, infrared)
        dust, found = self.source._known_dust(extinction, known.parallax, rv)
        options = {} if metallicity is None else {"metallicity": metallicity}
        pair = fit_binary(
            self.source.spectra,
            self.fit,
            known.data,
            self.source.anchor(),
            known.parallax,
            known.infrared,
            dust,
            rv=rv,
            grid=grid,
            **options,
        )
        if known.uncorrected and known.parallax:
            pair.warnings.append(UNCORRECTED)
        _report_dust(pair, found)
        ruwe = self.source.summary.get("ruwe")
        if ruwe is not None and ruwe > MAX_RUWE:
            pair.warnings.append(
                f"Gaia's astrometry is disturbed (ruwe {ruwe:.1f}), often by another star. Its "
                "light would make the eclipses shallower and the parallax may be wrong."
            )
        return pair

    def depth_spectrum(self, centres=None) -> list[Spectrum]:
        """Fraction of light lost against wavelength at each minimum."""
        return products.depth_spectra(self.fit, centres)

    @property
    def _use_local(self) -> bool:
        return self.verdict.sharp and not self.fit.timebasis.periodic

    def key_spectra(self) -> list[Spectrum]:
        """Calibrated spectra at the brightest and faintest points of the model.

        If bands or lines change in a star without a period, these are local spectra.
        """
        if self._use_local:
            local = sorted(self.local_spectra(), key=lambda s: s.value.mean())
            for s, name in ((local[-1], "Brightest"), (local[0], "Faintest")):
                s.label = name
            return [local[-1], local[0]]
        x = products.moments(self.fit.timebasis, 200)
        level = self.fit.ratio(np.linspace(400, 950, 60), self.fit.timebasis.time_of(x)).mean(1)
        points = (("Brightest", x[level.argmax()]), ("Faintest", x[level.argmin()]))
        out = []
        for name, at in points:
            s = self.spectrum(time=float(self.fit.timebasis.time_of(at)))
            basis, where = self.fit.timebasis, ""
            if basis.periodic:
                where = f", phase {round(at, 2) + 0.0:.2f}"
            elif hasattr(basis, "state"):
                where = f" ({basis.state(float(at))[0]})"
            s.label = f"{name}{where}"
            s.coordinate = float(at)
            out.append(s)
        return out

    @cached_property
    def info(self) -> dict:
        """Facts shown in figure headers."""
        star = self.source.summary
        out = {"source_id": self.source.source_id, "name": self.source.name}
        out["g_mag"], out["bp_rp"] = star.get("phot_g_mean_mag"), star.get("bp_rp")
        parallax, error = self.source.parallax or (0.0, 0.0)
        if parallax > MIN_PARALLAX_SNR * error:
            out["distance"] = 1000 / parallax
        out["period"] = getattr(self.fit.timebasis, "period", None)
        return {key: value for key, value in out.items() if value is not None}

    def quality(self) -> QualityReport:
        """Which transits this fit used, and why it left out the others."""
        report, fit = self.source.quality(), self.fit
        table, ids = report.table.copy(), fit.transit_id.tolist()
        used = table["transit_id"].map(dict(zip(ids, fit.used.tolist(), strict=True)))
        why = table["transit_id"].map(dict(zip(ids, fit.reason, strict=True)))
        known = table["reason"].where(table["reason"] != "", why)
        table["used"], table["reason"] = used, known.where(~used, "")
        return replace(report, table=table)

    def dashboard(self, path=None, dark: bool = False):
        """One-page figure. Saved if ``path`` is given, with ``dark=True`` for a dark page."""
        figure = plot.dashboard(
            self.fit, self.lightcurves(), self.depth_spectrum(), self.key_spectra(), self.info
        )
        if path:
            plot.save(figure, path, dark)
        return figure

    def animate(self, path, **options) -> Path:
        """GIF or MP4 of the calibrated spectrum through the orbit, or through time."""
        draw = plot.animate_orbit if self.fit.timebasis.periodic else plot.animate_timelapse
        if self._use_local:
            options.setdefault("local", self.local_spectra())
        options.setdefault("title", self.source.label)
        return draw(self.fit, self.lightcurves(), self.source.spectrum(), path, **options)

    def report(self, path, animation: bool = True, parameters=None) -> Path:
        """Self-contained HTML page with every figure.

        ``parameters`` adds temperatures and radii: results of :meth:`parameters`,
        :meth:`binary_parameters` or ``source.parameters()``, one or several. ``True`` works them
        out, for both stars of an eclipsing binary and otherwise for the star and its cycle.
        """
        if Path(path).suffix.lower() not in (".html", ".htm"):
            raise ValueError(
                f"Cannot write {Path(path).name!r}. A report is a web page: use .html."
            )
        if parameters is True:
            parameters = self._all_parameters()
        elif parameters is None or parameters is False:
            parameters = []
        elif not isinstance(parameters, (list, tuple)):
            parameters = [parameters]
        with plot.passing_figures():
            return self._write_report(path, animation, parameters)

    def _write_report(self, path, animation: bool, parameters) -> Path:
        figures, tables = {"Overview": self.dashboard()}, {}
        for result in parameters:
            heading = HEADINGS[type(result).__name__]
            options = {}
            if isinstance(result, StarParameters):
                options = {"esa": self.source.esa_parameters}
            figures[heading] = plot.draw(result, **options)
            tables[heading] = to_table(result).to_pandas()
        figures["Is the colour change real?"] = plot.plot_verdict(self.verdict)
        if not self.fit.timebasis.periodic:
            local = self.local_spectra()
            if len(local) > 1:
                figures["Spectra through time"] = plot.plot_sequence(local)
        figures["Data quality"] = plot.plot_quality(self.quality())
        tables["Where these results come from"] = pd.DataFrame(
            {"": name.replace("_", " "), " ": f"{v:.10g}" if isinstance(v, float) else str(v)}
            for name, v in self._origin().items()
            if v is not None
        )
        with TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            movie = self._film(Path(folder) / "film.gif") if animation else None
            return plot.write_report(path, figures, self.info, self.verdict, tables, movie)

    def _film(self, path: Path) -> Path | None:
        """The animation, or None if no transit falls into the pattern of change."""
        try:
            return self.animate(path)
        except NothingToShow as problem:
            warnings.warn(f"The report has no animation. {problem}", stacklevel=3)
            return None

    def _all_parameters(self) -> list:
        if isinstance(self.fit.timebasis, Eclipses):
            return [self.binary_parameters()]
        star = self.source.parameters()
        return [star, self.parameters(star)] if self.verdict.supported else [star]

    def export(self, folder, suffix: str = ".ecsv") -> list[Path]:
        """Write the results as tables into a folder, and return the files.

        They are the light curves, the spectra at the brightest and faintest moment (or one per
        visit when bands or lines change), the light lost in each minimum, the verdict and the
        quality of every transit. ``suffix`` is .ecsv, .csv, .fits, .vot or .parquet. The header of
        each table says which star, model, calibration file and version of VariXP it comes from.
        A .csv file has no header.
        """
        results = {
            "lightcurves": self.lightcurves(),
            "spectra": self.local_spectra() if self._use_local else self.key_spectra(),
            "minima": self.depth_spectrum(),
            "verdict": self.verdict,
            "quality": self.quality(),
        }
        return [
            save(result, Path(folder) / f"{name}.{suffix.lstrip('.')}", **self._origin())
            for name, result in results.items()
            if result
        ]

    def _origin(self) -> dict:
        """What someone needs to know to get the same numbers again."""
        basis = self.fit.timebasis
        return {
            "star": self.source.label,
            "source_id": f"Gaia DR4 {self.source.source_id}",
            "pattern": basis.name,
            "period_days": getattr(basis, "period", None),
            "epoch_days": getattr(basis, "epoch", None),
            "wavelength_terms": self.fit.n_wavelength,
            "dpac_masks": self.source._dpac_masks,
            "verdict": str(self.verdict),
            **self.source.provenance,
        }
