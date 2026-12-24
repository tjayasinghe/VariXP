"""The object a user holds: one star, from download to report."""

from __future__ import annotations

import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from . import io, plot, products
from .calibration import find_calibration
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
from .instrument import build_spectra
from .model import Eclipses, Periodic, fit_ratio
from .quality import mask_warnings, quality_report
from .sed import (
    BinaryParameters,
    CoefficientData,
    CycleParameters,
    InfraredData,
    MapExtinction,
    StarParameters,
    fit_binary,
    fit_cycle,
    fit_star,
    map_extinction,
)
from .sed.dustmap import NoDustMap, position
from .steady import fit_steady

DEFAULT_WINDOWS = [(400.0, 500.0), (750.0, 900.0)]
MIN_PARALLAX_SNR = 10  # below this, 1/parallax is a poor distance
MAX_RUWE = 1.4  # usual limit for a good astrometric solution of a single star
WHOLE_CYCLE = ((0.0, 1.0),)  # reference state of pulsating and rotating stars: the average


UNCORRECTED = (
    "ESA gives no correction for this parallax. The distance may be too large, by about 7% at "
    "1 kpc and more beyond."
)


BEYOND = (
    "The star may lie beyond the last star of the dust map, so the map was not used. Its A0 of "
    "{} is a lower limit."
)
DUST_CONFLICT = 3.0  # errors, between the dust map and the fit that used it


class _Measurements(NamedTuple):
    data: CoefficientData
    parallax: tuple[float, float] | None
    infrared: InfraredData | None
    uncorrected: bool


def parse_source_id(value) -> int:
    """Accept 203551385701760, "203551385701760" or "Gaia DR4 203551385701760"."""
    if isinstance(value, (int, np.integer)):
        return int(value)
    match = re.fullmatch(r"\s*(?:gaia\s*dr4\s*)?(\d{5,20})\s*", str(value), re.IGNORECASE)
    if not match:
        raise ValueError(f"{value!r} is not a Gaia DR4 source id. Name lookup is not supported.")
    return int(match.group(1))


def _optional(fetch, source_id: int, missing, what: str):
    """Catalogue extras: a failure costs the extra, not the analysis."""
    try:
        return fetch(source_id)
    except (io.ArchiveError, KeyError) as error:
        warnings.warn(f"Continuing without {what}. {error.args[0]}", stacklevel=3)
        return missing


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


def load(
    source_id, source: str | Path = "auto", *, calibration=None, dpac_masks: bool = True
) -> Source:
    """Get a star by its DR4 source id.

    ``source`` is "auto" (a copy you already have, the Gaia Archive, then ESA's bulk files),
    "archive", "bulk" or the path of a local file. ``dpac_masks=False`` keeps samples that DPAC
    masked as outliers. Its test can remove a real event, and the verdict warns when it may have.
    """
    source_id = parse_source_id(source_id)
    epochs = io.load_epochs(source_id, source=source)
    return Source(epochs, source_id, calibration=calibration, dpac_masks=dpac_masks)


class Source:
    """One star with its epoch spectra. Results are computed when first asked for."""

    def __init__(
        self,
        epochs: pd.DataFrame,
        source_id=None,
        *,
        calibration=None,
        use_archive: bool = True,
        dpac_masks: bool = True,
    ):
        """``use_archive=False`` keeps everything offline: no photometry, periods or summary."""
        ids = epochs["source_id"].unique()
        if source_id is None:
            if len(ids) != 1:
                raise ValueError(f"The table holds {len(ids)} sources. Pass source_id.")
            source_id = ids[0]
        self.source_id = int(source_id)
        self.epochs = epochs[epochs["source_id"] == self.source_id]
        if self.epochs.empty:
            raise ValueError(f"The table has no transits of Gaia DR4 {self.source_id}.")
        self._calibration = calibration
        self._use_archive = use_archive
        self._dpac_masks = dpac_masks

    def __repr__(self) -> str:
        return f"<varixp.Source Gaia DR4 {self.source_id}, {len(self.epochs)} transits>"

    # ---------------------------------------------------------------- data and calibration

    @cached_property
    def spectra(self) -> list[BandSpectrum]:
        """Every usable transit with its instrument response."""
        path = find_calibration(self._calibration)
        return build_spectra(self.epochs, path, dpac_masks=self._dpac_masks)[self.source_id]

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

    @cached_property
    def variability(self) -> list[dict]:
        """Entries in the DR4 variability tables: class, period and eclipse phases."""
        if not self._use_archive:
            return []
        return _optional(io.fetch_variability, self.source_id, [], "the catalogue period")

    @cached_property
    def photometry(self) -> pd.DataFrame | None:
        """Epoch photometry in G, BP and RP."""
        if not self._use_archive:
            return None
        return _optional(io.fetch_photometry, self.source_id, None, "G photometry")

    def quality(self) -> QualityReport:
        """What was kept, what was dropped and why."""
        return quality_report(self.spectra, self.steady)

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

    def lightcurves(self, passbands=DEFAULT_WINDOWS, fit: RatioFit | None = None) -> LightCurve:
        """Light curves in wavelength windows (nm) or named filters."""
        return products.light_curve(self.spectra, fit or self.steady, passbands)

    def periodogram(self, minimum_frequency=None, maximum_frequency=None) -> Periodogram:
        """Search for periods in brightness and in colour."""
        return products.chromatic_periodogram(
            self.spectra, self.steady, minimum_frequency, maximum_frequency
        )

    def esa_mean(self, wavelength=None) -> Spectrum:
        """ESA's own DR4 mean spectrum, to check ``varixp.products.steady_flux`` against."""
        return products.esa_mean_flux(io.fetch_mean_spectrum(self.source_id), wavelength)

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
        leaves it to the spectrum. ``infrared`` is ``{"J": (magnitude, error), ...}``, or ``{}``
        to use the Gaia spectrum alone.
        """
        measured = self._measurements(parallax, infrared)
        dust, found = self._known_dust(extinction, measured.parallax, rv)
        options = {} if metallicity is None else {"metallicity": metallicity}
        star = fit_star(
            measured.data,
            measured.parallax,
            measured.infrared,
            dust,
            rv=rv,
            grid=grid,
            **options,
        )
        if measured.uncorrected and "distance" in star.summary:
            star.warnings.append(UNCORRECTED)
        _report_dust(star, found)
        return star

    def dust_map(
        self, parallax: tuple[float, float] | None = None, rv: float = 3.1
    ) -> MapExtinction | None:
        """Extinction A0 at this star's distance in the 3D dust map of Wang et al. (2025).

        ``None`` without a good parallax. The first call downloads the map (421 MB) from GitHub.
        """
        parallax = parallax or self.parallax
        if parallax is None or not parallax[0] > MIN_PARALLAX_SNR * parallax[1]:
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
        if parallax is None:
            return None, None
        try:
            found = self.dust_map(parallax, rv)
        except NoDustMap as problem:
            return None, problem
        return (None if found is None or found.beyond else found), found

    def _measurements(self, parallax, infrared) -> _Measurements:
        """What a model of the star has to explain, from the Archive or as given."""
        table, magnitudes = None, {}
        if self._use_archive:
            with ThreadPoolExecutor(3) as pool:  # the Archive is slow, so ask all at once
                mean = pool.submit(
                    _optional, io.fetch_mean_spectrum, self.source_id, None, "ESA's mean spectrum"
                )
                if infrared is None:
                    found = pool.submit(
                        _optional, io.fetch_infrared, self.source_id, {}, "2MASS and WISE"
                    )
                pool.submit(lambda: self.summary)
            table = mean.result()
            magnitudes = found.result() if infrared is None else {}
        data = (
            CoefficientData.from_steady(self.steady)
            if table is None
            else CoefficientData.from_esa(table)
        )
        bias = self.summary.get("tentative_parallax_bias")
        return _Measurements(
            data,
            parallax or self.parallax,
            InfraredData.from_magnitudes(magnitudes if infrared is None else infrared),
            parallax is None and (bias is None or not np.isfinite(bias)),
        )

    def timebasis(self) -> TimeBasis:
        """The DR4 catalogue's own description of this star's variability."""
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
                return self.periodic(row["period"], row.get("reference_time"), WHOLE_CYCLE)
        raise LookupError(
            f"DR4 lists no period for Gaia DR4 {self.source_id}. Pass a pattern of change, such as "
            "varixp.Periodic(period), or look at source.periodogram()."
        )

    def periodic(self, period: float, epoch: float | None = None, reference_phases=None):
        """A :class:`Periodic` pattern. Without ``epoch``, phase zero is the deepest minimum."""
        if epoch is None:
            epoch = self._time_of_minimum(period)
        options = {"reference_phases": reference_phases} if reference_phases else {}
        return Periodic(period, epoch=epoch, harmonics="auto", **options)

    def _time_of_minimum(self, period: float) -> float:
        curve = self.lightcurves()
        flux, error = curve.flux.mean(axis=1), np.hypot.reduce(curve.error, axis=1)
        ok = curve.used & np.isfinite(flux)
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

    def fit(self, timebasis: TimeBasis | None = None, **options) -> Analysis:
        """Fit how the spectrum changes, and test whether the change of colour is real.

        Without ``timebasis``, uses the period or eclipses in the DR4 variability tables.
        """
        options.setdefault("anchor", self.anchor())
        fit = fit_ratio(self.spectra, self.steady, timebasis or self.timebasis(), **options)
        if mask_warnings(self.spectra):
            fit.verdict.warnings.append(
                "DPAC masked data in the transits of unusual brightness, perhaps the event itself. "
                "Compare with dpac_masks=False."
            )
        return Analysis(self, fit)


class Analysis:
    """A fitted star: spectra at any phase, figures, animation and report."""

    def __init__(self, source: Source, fit: RatioFit):
        self.source = source
        self.fit = fit

    def __repr__(self) -> str:
        return f"<varixp.Analysis Gaia DR4 {self.source.source_id}: {self.verdict}>"

    @property
    def verdict(self):
        """Whether the data support a change of colour, with the evidence."""
        return self.fit.verdict

    @cached_property
    def lightcurves(self) -> LightCurve:
        """Light curves in the default blue and red windows, with the fitted model."""
        return products.light_curve(self.source.spectra, self.fit, DEFAULT_WINDOWS)

    def lightcurves_in(self, passbands) -> LightCurve:
        """Light curves in other windows (nm) or named filters."""
        return products.light_curve(self.source.spectra, self.fit, passbands)

    def spectrum(self, time=None, phase=None, wavelength=None) -> Spectrum:
        """Calibrated spectrum at a time or phase, with a 68% interval."""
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
        if basis.periodic:
            for s, phase in zip(out, at, strict=True):
                s.label, s.coordinate = f"Phase {phase:.2f}", float(phase)
        return out

    def parameters(self, star: StarParameters | None = None, n: int = 60) -> CycleParameters:
        """Temperature, radius and luminosity through the cycle, or through time.

        ``star`` holds the steady parameters. By default they come from ``source.parameters()``.
        """
        return fit_cycle(self.fit, star or self.source.parameters(), n)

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
        measured = self.source._measurements(parallax, infrared)
        dust, found = self.source._known_dust(extinction, measured.parallax, rv)
        options = {} if metallicity is None else {"metallicity": metallicity}
        pair = fit_binary(
            self.source.spectra,
            self.fit,
            measured.data,
            self.source.anchor(),
            measured.parallax,
            measured.infrared,
            dust,
            rv=rv,
            grid=grid,
            **options,
        )
        if measured.uncorrected and measured.parallax:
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
        x = self.fit.timebasis.grid(200)
        level = self.fit.ratio(np.linspace(400, 950, 60), self.fit.timebasis.time_of(x)).mean(1)
        points = (("Brightest", x[level.argmax()]), ("Faintest", x[level.argmin()]))
        out = []
        for name, at in points:
            s = self.spectrum(time=float(self.fit.timebasis.time_of(at)))
            s.label = (
                f"{name}, phase {round(at, 2) + 0.0:.2f}" if self.fit.timebasis.periodic else name
            )
            s.coordinate = float(at)
            out.append(s)
        return out

    @cached_property
    def info(self) -> dict:
        """Facts shown in figure headers."""
        star = self.source.summary
        out = {"source_id": self.source.source_id}
        out["g_mag"], out["bp_rp"] = star.get("phot_g_mean_mag"), star.get("bp_rp")
        parallax, error = self.source.parallax or (0.0, 0.0)
        if parallax > MIN_PARALLAX_SNR * error:
            out["distance"] = 1000 / parallax
        out["period"] = getattr(self.fit.timebasis, "period", None)
        return {key: value for key, value in out.items() if value is not None}

    def dashboard(self, path=None):
        """One-page figure. Saved if ``path`` is given."""
        figure = plot.dashboard(
            self.fit, self.lightcurves, self.depth_spectrum(), self.key_spectra(), self.info
        )
        if path:
            plot.save(figure, path)
        return figure

    def animate(self, path, **options) -> Path:
        """GIF or MP4 of the calibrated spectrum through the orbit, or through time."""
        draw = plot.animate_orbit if self.fit.timebasis.periodic else plot.animate_timelapse
        if self._use_local:
            options.setdefault("local", self.local_spectra())
        return draw(self.fit, self.lightcurves, self.source.spectrum(), path, **options)

    def report(self, path, animation: bool = True) -> Path:
        """Self-contained HTML page with every figure."""
        figures = {
            "Overview": self.dashboard(),
            "Is the colour change real?": plot.plot_verdict(self.verdict),
            "Data quality": plot.plot_quality(self.source.quality()),
        }
        if not self.fit.timebasis.periodic:
            local = self.local_spectra()
            if len(local) > 1:
                figures["Spectra through time"] = plot.plot_sequence(local)
        movie = self.animate(Path(path).with_suffix(".gif")) if animation else None
        return plot.write_report(path, figures, self.info, self.verdict, animation=movie)
