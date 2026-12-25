"""Results as tables, and tables as files: ECSV, CSV, FITS, VOTable or Parquet.

Every table is an :class:`astropy.table.Table` with units, descriptions and a header that says which
star, which version of VariXP and which data it comes from. Times are always ``BJD_TCB - 2455197.5``
in days, as in the Gaia tables, and limits are those of the 68% interval.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.io import votable
from astropy.table import Table

from . import __version__
from .core import (
    TIME_ORIGIN_JD,
    LightCurve,
    Periodogram,
    QualityReport,
    Spectrum,
    Verdict,
)

CREDIT = "This work has made use of data from the European Space Agency (ESA) mission Gaia."
FORMATS = {
    ".ecsv": "ascii.ecsv",
    ".csv": "ascii.csv",
    ".fits": "fits",
    ".fit": "fits",
    ".vot": "votable",
    ".xml": "votable",
    ".parquet": "parquet",
}
IMAGES = (".png", ".pdf", ".svg")
PARAMETER_UNITS = {
    "teff": "K",
    "logg": "dex(cm / s2)",
    "metallicity": "dex",
    "a0": "mag",
    "distance": "pc",
    "radius": "solRad",
    "luminosity": "solLum",
    "mass": "solMass",
    "inclination": "deg",
}
_LINE_FLUX = u.W / u.m**2
_TIME = f"Barycentric time, BJD(TCB) - {TIME_ORIGIN_JD}"


def to_table(result) -> Table:
    """Any VariXP result as an astropy table.

    Light curves have one row per transit and passband, spectra one per wavelength, periodograms
    one per frequency, sensitivities one per change that was tried, quality reports one per transit
    and photometer, stellar parameters one per quantity, explanations one per cause, and screens
    one per star. A list of spectra becomes one table, told apart by the column ``label``.
    """
    from .products import LineCurve, Sensitivity
    from .screens import Screen
    from .sed import BinaryParameters, CycleParameters, Explanation, StarParameters

    if isinstance(result, LightCurve):
        table = _light_curve(result)
    elif isinstance(result, LineCurve):
        table = _line(result)
    elif isinstance(result, Spectrum):
        table = _spectra([result])
    elif isinstance(result, Periodogram):
        table = _periodogram(result)
    elif isinstance(result, QualityReport):
        table = _quality(result)
    elif isinstance(result, Sensitivity):
        table = _sensitivity(result)
    elif isinstance(result, Explanation):
        table = _explanation(result)
    elif isinstance(result, Screen):
        table = _screen(result)
    elif isinstance(result, Verdict):
        table = _verdict(result)
    elif isinstance(result, (StarParameters, BinaryParameters)):
        table = _parameters(result)
    elif isinstance(result, CycleParameters):
        table = _cycle(result)
    elif isinstance(result, Table):
        table = result.copy()
    elif isinstance(result, Iterable) and not isinstance(result, (str, bytes, dict)):
        spectra = list(result)
        if not spectra or not all(isinstance(s, Spectrum) for s in spectra):
            raise TypeError("A list must hold spectra, and at least one.")
        table = _spectra(spectra)
    else:
        raise TypeError(f"Cannot turn a {type(result).__name__} into a table.")
    table.meta = {
        **{key: value for key, value in table.meta.items() if value is not None},
        "software": f"VariXP {__version__}",
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "credit": CREDIT,
    }
    return table


def save(result, path, *, dark: bool = False, **meta) -> Path:
    """Write a result, a list of spectra or a figure. An existing file is replaced.

    The suffix decides what is written. ``.ecsv`` (text with units, the best choice for most
    uses), ``.csv``, ``.fits``, ``.vot`` and ``.parquet`` hold the numbers. ``.png``, ``.pdf`` and
    ``.svg`` hold the figure, with ``dark=True`` in light colours on a dark page. Further arguments
    are added to the header of a table. A ``.csv`` file has no header.
    """
    from matplotlib.figure import Figure

    from . import plot

    path = Path(path)
    if isinstance(result, Figure):
        return plot.save(result, path, dark)
    if path.suffix.lower() in IMAGES:
        with plot.passing_figures():
            return plot.save(plot.draw(result), path, dark)
    kind = FORMATS.get(path.suffix.lower())
    if kind is None:
        raise ValueError(
            f"Cannot write {path.name!r}. Use one of {', '.join(FORMATS)} for the numbers, or "
            f"{', '.join(IMAGES)} for the figure."
        )
    table = to_table(result)
    table.meta |= {key: value for key, value in meta.items() if value is not None}
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "parquet":
        table.write(path, format=kind, overwrite=True)  # with units and notes
    elif kind == "votable":
        file = votable.from_table(table, table_id="varixp")
        notes = [votable.tree.Info(name=k, value=str(v)) for k, v in table.meta.items()]
        file.infos.extend(notes)
        file.to_xml(str(path))
    else:
        table = _for_fits(table) if kind == "fits" else table
        table.write(path, format=kind, overwrite=True)
    return path


# ------------------------------------------------------------------------------- one per result


def _light_curve(curve: LightCurve) -> Table:
    n, m = curve.flux.shape
    order = np.argsort(curve.time, kind="stable")
    table = Table()
    table["transit_id"] = np.tile(curve.transit_id[order], m)
    table["time"] = np.tile(curve.time[order], m) * u.day
    table["time"].description = _TIME
    basis = curve.timebasis
    if basis is not None and basis.periodic:
        table["phase"] = np.tile(basis.coordinate(curve.time[order]), m)
    table["passband"] = np.repeat([plain(name) for name in curve.passbands], n)
    name, unit, text = "flux", 1, "Flux divided by the steady spectrum of the star"
    if curve.unit == "mag":
        name, unit = "magnitude", u.mag
        text = "Vega for Johnson, Cousins and Gaia filters, AB for the others and for windows"
    table[name] = curve.flux[order].T.ravel() * unit
    table[f"{name}_error"] = curve.error[order].T.ravel() * unit
    table[name].description = text
    table["used"] = np.tile(curve.used[order], m)
    table["used"].description = "False for transits that VariXP rejected"
    table.meta["source_id"] = _name(curve.source_id)
    table.meta["period_days"] = getattr(basis, "period", None)
    return table


def _line(curve) -> Table:
    table = Table()
    table["transit_id"], table["time"] = curve.transit_id, curve.time * u.day
    table["time"].description = _TIME
    if curve.timebasis is not None and curve.timebasis.periodic:
        table["phase"] = curve.timebasis.coordinate(curve.time)
    table["width"], table["width_error"] = curve.width * u.nm, curve.width_error * u.nm
    table["width"].description = "Light of the line divided by its continuum, positive in emission"
    table["flux"], table["flux_error"] = curve.flux * _LINE_FLUX, curve.error * _LINE_FLUX
    table["used"] = curve.used
    table["used"].description = "False for transits that VariXP rejected"
    table.meta["source_id"] = _name(curve.source_id)
    table.meta |= {"line": curve.name, "wavelength_nm": curve.centre, "p_value": curve.p_value}
    table.meta |= {
        "steady_width_nm": curve.steady_width,
        "steady_width_error_nm": curve.steady_width_error,
        "warnings": " ".join(curve.warnings) or None,
    }
    return table


def _spectra(spectra: list[Spectrum]) -> Table:
    if len({s.unit for s in spectra}) > 1:
        raise ValueError("These spectra have different units. Save them one by one.")
    table, unit = Table(), spectra[0].unit
    sizes = [len(s.wavelength) for s in spectra]
    if len(spectra) > 1:
        table["label"] = np.repeat([plain(s.label) for s in spectra], sizes)
    if any(s.coordinate is not None for s in spectra):
        at = [np.nan if s.coordinate is None else s.coordinate for s in spectra]
        table["coordinate"] = np.repeat(np.array(at, float), sizes)
        table["coordinate"].description = f"Phase, or {_TIME[0].lower()}{_TIME[1:]}"
    table["wavelength"] = np.concatenate([s.wavelength for s in spectra]) * u.nm
    flux = unit.startswith("W")
    name = "flux" if flux else "value"
    for column, field in ((name, "value"), (f"{name}_low", "low"), (f"{name}_high", "high")):
        table[column] = np.concatenate([getattr(s, field) for s in spectra])
        if flux:
            table[column].unit = u.Unit(unit)
    table["supported"] = np.repeat([bool(s.supported) for s in spectra], sizes)
    table["supported"].description = "False if the data do not support a change of colour"
    table.meta["label"] = plain(spectra[0].label) if len(spectra) == 1 else None
    if not flux:
        table.meta["quantity"] = plain(unit)
    return table


def _periodogram(result: Periodogram) -> Table:
    table = Table()
    table["frequency"] = result.frequency / u.day
    table["total"] = result.total
    table["total"].description = "Fraction of the variance explained, any change"
    table["colour"] = result.colour
    table["colour"].description = "Fraction explained by a change of colour alone"
    table["window"] = result.window
    table["window"].description = "Spectral window of the sampling"
    table.meta["best_period_days"] = 1 / result.best_frequency
    table.meta["best_colour_period_days"] = 1 / result.best_colour_frequency
    table.meta["false_alarm"] = float(result.false_alarm)
    table.meta["colour_false_alarm"] = float(result.colour_false_alarm)
    return table


def _sensitivity(result) -> Table:
    table = Table()
    if result.period is not None:
        table["period"] = result.period * u.day
        table["period"].description = "Period of the change that was added"
    table["smallest_found"] = result.smallest
    table["smallest_found"].description = (
        "Smallest change of colour that was found: gain of 400-500 nm on 750-900 nm between its "
        "extremes, as a fraction; infinite if none was found"
    )
    basis = result.timebasis
    table.meta["source_id"] = _name(result.source_id)
    table.meta["pattern"] = "any period" if basis is None else basis.name
    table.meta["period_days"] = getattr(basis, "period", None)
    table.meta |= {
        "level": result.level,
        "limit": result.limit,
        "limit_low": result.interval[0],
        "limit_high": result.interval[1],
        "half_found": result.half,
        "p_value_of_star": result.p_value,
        "warnings": " ".join(result.warnings) or None,
    }
    return table


def _screen(result) -> Table:
    table = Table.from_pandas(result.table)
    units = {"g_mag": u.mag, "bp_rp": u.mag, "brightness_range": u.mag, "ra": u.deg, "dec": u.deg}
    for name, unit in units.items():
        table[name].unit = unit
    words = {
        "score": "Minus log10 of the share of constant stars that change colour as much",
        "signs": "Signs of a change of colour that stand out",
        "colour_scatter": "Scatter of 400-500 nm against 750-900 nm beyond the errors, a fraction",
        "brightness_range": "Range that holds 90% of the transits",
        "left_out": "Transits not used: a missed star, or 20 times brighter or fainter",
        "class": "Most probable class of variable star in Gaia DR4",
        "neighbour": "Another star whose light can fake a change of colour",
    }
    for name, text in words.items():
        table[name].description = text
    table.meta |= {
        "place": result.place,
        "limit": result.limit,
        "warnings": " ".join(result.warnings) or None,
    }
    return table


def _quality(report: QualityReport) -> Table:
    table = Table.from_pandas(report.table)
    if "time" in table.colnames:
        table["time"].unit = u.day
        table["time"].description = _TIME
    table.meta["source_id"] = _name(report.source_id)
    table.meta["warnings"] = " ".join(report.warnings) or None
    return table


def _verdict(verdict: Verdict) -> Table:
    names = ("supported", "gain", "p_value", "n_wavelength", "n_transits", "n_visits", "stable")
    row = {name: [getattr(verdict, name)] for name in names}
    row["n_shuffled"] = [len(verdict.null_gains)]
    row["warnings"] = [" ".join(verdict.warnings)]
    return Table(row)


def _parameters(found) -> Table:
    names = list(found.summary)
    table = Table()
    table["parameter"] = names
    for k, column in enumerate(("median", "low", "high")):
        table[column] = [float(found.summary[name][k]) for name in names]
    table["unit"] = [PARAMETER_UNITS.get(name.rstrip("12"), "") for name in names]
    if getattr(found, "fit", None) is not None:
        table.meta["source_id"] = _name(found.fit.source_id)
    if found.dust_map is not None:
        table.meta["dust_map_a0"] = float(found.dust_map.value)
        table.meta["dust_map_a0_error"] = float(found.dust_map.error)
    table.meta["warnings"] = " ".join(found.warnings) or None
    return table


def _cycle(cycle) -> Table:
    periodic = cycle.fit.timebasis.periodic
    table = Table()
    if periodic:
        table["phase"] = cycle.coordinate
    else:
        table["time"] = cycle.time * u.day
        table["time"].description = _TIME
    solar = cycle.radius_unit == "Rsun"
    units = {"teff": u.K, "radius": u.R_sun if solar else None, "luminosity": u.L_sun}
    for name in ("teff", "teff_shape", "radius", "radius_shape", "luminosity"):
        values = getattr(cycle, name)
        if values is None:
            continue
        for k, end in enumerate(("", "_low", "_high")):
            if name.endswith("_shape") and not end:
                continue  # the same curve, only its limits differ
            table[name + end] = values[k]
            table[name + end].unit = units[name.removesuffix("_shape")]
    table["radius"].description = "Radius" if solar else "Radius divided by its mean"
    table.meta["source_id"] = _name(cycle.fit.source_id)
    table.meta["period_days"] = getattr(cycle.fit.timebasis, "period", None)
    table.meta["warnings"] = " ".join(cycle.warnings) or None
    return table


def _explanation(result) -> Table:
    table, causes = Table(), result.causes
    table["cause"] = [c.name for c in causes]
    table["possible"] = [c.possible for c in causes]
    table["tried"] = [c.tried for c in causes]
    table["tried"].description = "False if the models end before the change that it would need"
    table["behind"] = [c.behind for c in causes]
    table[
        "behind"
    ].description = (
        "How much worse than the best cause it predicts visits left out of the fit, in errors"
    )
    table["share"] = [c.share for c in causes]
    table["share"].description = "Share of the change of colour that it explains"
    table["swing"] = [c.swing for c in causes]
    table[
        "swing"
    ].description = (
        "Change that it needs: ln(temperature), A0 in mag, or part of the star or of its light in G"
    )
    table["kind"] = [np.nan if c.kind is None else c.kind for c in causes]
    table["kind"].description = "Rv of dust, relative temperature of spots, or K of hot light"
    table["size_change"] = [c.size_change for c in causes]
    table["size_change"].description = "Largest radius over the smallest"
    table["detail"] = [plain(c.detail) for c in causes]
    table.meta["source_id"] = _name(result.source_id)
    table.meta |= {
        "answer": result.answer or "cannot tell",
        "none_is_enough": result.unexplained,
        "colour_change_supported": result.supported,
        **{f"p_value_{name.replace(' ', '_')}": p for name, p in result.lines.items()},
        "warnings": " ".join(result.warnings) or None,
    }
    return table


# ------------------------------------------------------------------------------------- details


def plain(text: str) -> str:
    """ASCII text, because FITS allows nothing else and "400-500 nm" is easier to select."""
    for old, new in (("–", "-"), ("−", "-"), ("—", "-"), ("×", "x"), ("α", "alpha"), ("₀", "0")):
        text = text.replace(old, new)
    return text.encode("ascii", "replace").decode()


def _name(source_id: int) -> str:
    return f"Gaia DR4 {source_id}"  # as text, so that no reader rounds the 19 digits


def _for_fits(table: Table) -> Table:
    """FITS headers hold short ASCII values under eight-letter keys, so use comments for text."""
    out = table.copy()
    out.meta = {"comments": [plain(f"{key}: {value}") for key, value in table.meta.items()]}
    for name in out.colnames:
        if out[name].dtype.kind == "U":
            out[name] = [plain(value) for value in out[name]]
        elif out[name].dtype.kind == "O":
            out[name] = [plain(str(value)) for value in out[name]]
    return out
