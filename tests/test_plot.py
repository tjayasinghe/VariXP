"""Every figure is drawn for easy and awkward stars. Products are built here, by hand."""

import re
import sys
import types
import warnings
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.text import Text
from PIL import Image

import varixp as vx
from varixp import plot
from varixp.core import LightCurve, Periodogram, QualityReport, Spectrum, TimeBasis, visit_labels
from varixp.model import Smooth
from varixp.plot import style as st
from varixp.products import Sensitivity
from varixp.simulate import make_fit

WINDOWS = [(400, 500), (750, 900)]
SIX = [(400, 470), (470, 550), (550, 640), (640, 730), (730, 830), (830, 1000)]
WAVELENGTH = np.arange(400.0, 1001.0, 10.0)


@dataclass(eq=False)
class Dip:
    """One dip in brightness, in real time."""

    centre: float = 2700.0
    width: float = 90.0
    name: str = "dip"
    periodic: bool = False
    coordinate_label: str = "Time (BJD)"
    n_terms: int = 1

    def design(self, time):
        z = (np.atleast_1d(np.asarray(time, float)) - self.centre) / self.width
        return np.exp(-0.5 * z**2)[:, None]

    def prior_scale(self):
        return np.ones(1)

    def coordinate(self, time):
        return np.asarray(time, float)

    time_of = coordinate

    def grid(self, n=200):
        return np.linspace(self.centre - 5 * self.width, self.centre + 5 * self.width, n)

    def reference_times(self):
        return self.centre + self.width * np.array([-6.0, 6.0])


@lru_cache
def simulated(supported):
    return make_fit(supported)


def select(fit, keep):
    """The same fit with a subset of its transits."""
    time = fit.time[keep]
    verdict = replace(
        fit.verdict, n_transits=len(time), n_visits=len(np.unique(visit_labels(time)))
    )
    return replace(
        fit,
        time=time,
        transit_id=fit.transit_id[keep],
        scale=fit.scale[keep],
        used=fit.used[keep],
        reason=[fit.reason[i] for i in np.arange(len(fit.time))[keep]],
        verdict=verdict,
    )


def reject(fit, index):
    fit.used[index] = False
    for i in index:
        fit.reason[i] = f"BP and RP disagree by {i}% where they overlap"
    fit.reason[index[-1]] = (
        "9% redder than the model, unlike other transits at a similar phase or time"
    )
    return fit


def dip_fit():
    fit = deepcopy(simulated(True)[0])
    rng = np.random.default_rng(5)
    r = np.array([[-0.35, 0.12]])
    fit.timebasis, fit.coefficients = Dip(), r
    fit.draws = r + 0.01 * rng.standard_normal((200, 1, 2))
    return fit


def light_curve(fit, windows=WINDOWS, seed=1):
    rng = np.random.default_rng(seed)
    grid = fit.timebasis.grid(200)

    def average(time):
        return np.stack(
            [fit.ratio(np.linspace(a, b, 9), time).mean(axis=1) for a, b in windows], axis=1
        )

    flux = average(fit.time) * (1 + 0.012 * rng.standard_normal((len(fit.time), len(windows))))
    for i in np.flatnonzero(~fit.used):
        flux[i, 0] *= 1.35
    return LightCurve(
        source_id=fit.source_id,
        passbands=[f"{a:g}–{b:g} nm" for a, b in windows],
        windows=windows,
        transit_id=fit.transit_id,
        time=fit.time,
        flux=flux,
        error=np.full_like(flux, 0.012),
        used=fit.used,
        timebasis=fit.timebasis,
        model=average(fit.timebasis.time_of(grid)),
        model_coordinate=grid,
        supported=fit.verdict.supported,
    )


def steady_flux(wavelength=WAVELENGTH):
    x = 1.4388e7 / (wavelength * 5500)
    value = 3.1e-17 * (wavelength / 600) ** -5 * np.expm1(1.4388e7 / (600 * 5500)) / np.expm1(x)
    return Spectrum(wavelength, value, value * 0.99, value * 1.01, "W m-2 nm-1", "Steady spectrum")


def calibrated(fit, points):
    flux, out = steady_flux(), []
    for label, at in points:
        t = fit.timebasis.time_of(at)
        lo, hi = np.percentile(fit.ratio_draws(WAVELENGTH, t)[:, 0], [16, 84], axis=0)
        value = flux.value * fit.ratio(WAVELENGTH, t)[0]
        out.append(
            Spectrum(
                WAVELENGTH, value, flux.value * lo, flux.value * hi, flux.unit, label, at,
                fit.verdict.supported,
            )
        )  # fmt: skip
    return out


def depth(fit, points):
    out = []
    for label, at in points:
        t = fit.timebasis.time_of(at)
        d = 1 - fit.ratio(WAVELENGTH, t)[0] / fit.reference_ratio(WAVELENGTH)
        many = fit.ratio_draws(WAVELENGTH, t)[:, 0] / fit.reference_ratio(WAVELENGTH, draws=True)
        lo, hi = np.percentile(1 - many, [16, 84], axis=0)
        out.append(Spectrum(WAVELENGTH, d, lo, hi, "fraction", label, at, fit.verdict.supported))
    return out


def periodogram():
    f = np.linspace(0.02, 20, 200_000)
    rng = np.random.default_rng(2)

    def peak(at, height, width=4e-4):
        return height * np.sinc((f - at) / width / 2) ** 2

    noise = 0.02 * rng.gamma(2, 1, (3, len(f) // 4)).repeat(4, axis=1)
    return Periodogram(
        frequency=f,
        total=noise[0] + peak(8.316, 0.9) + peak(12.316, 0.4) + peak(4.158, 0.35),
        colour=0.6 * noise[1] + peak(8.316, 0.45),
        window=noise[2] + peak(4.0, 0.7) + peak(0.02, 0.98),
        best_frequency=8.316,
        best_colour_frequency=8.316,
        false_alarm=3.2e-11,
        aliases=[(4.158, "twice the period, if the two minima differ"), (12.316, "sampling alias")],
    )


def quality(fit, spectra):
    rows, residuals, pwl = [], {"bp": [], "rp": []}, {"bp": [], "rp": []}
    rng = np.random.default_rng(3)
    known = {int(i): k for k, i in enumerate(fit.transit_id)}
    for s in spectra:
        if s.transit_id not in known:
            continue
        k = known[s.transit_id]
        z = rng.standard_normal(60) * (1.2 if s.band == "bp" else 2.5)
        z[rng.random(60) < 0.03] = np.nan
        gate = 4 if s.time < 3200 else 2
        scale = (1 if fit.used[k] else 1.4) * fit.scale[k]
        chi2 = np.nanmean(z**2)
        rows.append(
            (
                s.transit_id,
                s.band,
                s.time,
                s.config.fov,
                s.config.row,
                gate,
                0,
                58,
                2,
                0,
                scale,
                chi2,
                fit.used[k],
                fit.reason[k],
            )
        )
        residuals[s.band].append(z)
        pwl[s.band].append(s.pwl)
    return QualityReport(
        fit.source_id,
        pd.DataFrame(rows, columns=list(QualityReport.COLUMNS)),
        {b: np.array(v) for b, v in residuals.items()},
        {b: np.array(v) for b, v in pwl.items()},
        ["RP residuals are 2.5 times larger than the quoted errors."],
    )


ECLIPSES = [("Primary eclipse", 0.0), ("Secondary eclipse", 0.5)]
KEY = [("Brightest, phase 0.24", 0.24), ("Faintest, phase 0.00", 0.0)]
INFO = {"g_mag": 13.38, "bp_rp": 1.12, "period": 0.2405, "distance": 412.0}


def star(name):
    """Everything the figures need, for one kind of star."""
    windows, eclipses, key, info = WINDOWS, ECLIPSES, KEY, INFO
    fit, spectra = simulated(name != "unsupported")
    fit = deepcopy(fit)
    if name == "dates":
        fit = dip_fit()
        eclipses, key, info = (
            [("Deepest point", 2700.0)],
            [("Before", 2300.0), ("Deepest", 2700.0)],
            {},
        )
    if name == "few":
        fit = select(fit, slice(0, 9))
        fit.verdict.warnings.append("Only 4 visits, so the test has little power.")
    if name == "many":
        windows = SIX
        eclipses = [("Primary eclipse at phase 0.000 (deepest)", 0.0), *ECLIPSES[1:]]
    if name != "few":
        reject(fit, [4, 30, 41])
    return {
        "fit": fit,
        "light_curve": light_curve(fit, windows),
        "depth": depth(fit, eclipses),
        "spectra": calibrated(fit, key),
        "info": info,
        "quality": quality(fit, spectra),
    }


STARS = ("supported", "unsupported", "many", "few", "dates")


def draw_all(name, width="double"):
    s = star(name)
    fit = s["fit"]
    return {
        "light_curve": plot.plot_light_curve(s["light_curve"], width=width),
        "map": plot.plot_map(fit, width=width),
        "colour_map": plot.plot_map(fit, quantity="colour", width=width),
        "depth": plot.plot_depth(s["depth"], width=width),
        "spectra": plot.plot_spectra(s["spectra"], width=width),
        "verdict": plot.plot_verdict(fit.verdict, width=width),
        "quality": plot.plot_quality(s["quality"]),
        "dashboard": plot.dashboard(fit, s["light_curve"], s["depth"], s["spectra"], s["info"]),
    }


def text_boxes(fig):
    """Pixel boxes of all visible words."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = []
    for text in fig.findobj(Text):
        hidden = text.axes is not None and not text.axes.get_visible()
        if text.get_visible() and text.get_text().strip() and not hidden:
            box = text.get_window_extent(renderer)
            boxes.append((text.get_text(), box.x0, box.y0, box.x1, box.y1))
    return boxes


def shown_ticks(fig):
    """Tick labels beyond the axis limits exist but are never drawn."""
    skip = set()
    for ax in fig.axes:
        for axis, limits in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = sorted(limits)
            slack = 1e-6 * (hi - lo)
            for tick in axis.get_major_ticks():
                if not lo - slack <= tick.get_loc() <= hi + slack:
                    skip.update({id(tick.label1), id(tick.label2)})
    return skip


def check_text(fig):
    """No words overlap, and none leave the page."""
    fig.canvas.draw()
    skip = shown_ticks(fig)
    for text in fig.findobj(Text):
        if id(text) in skip:
            text.set_visible(False)
    boxes = text_boxes(fig)
    for i, (name, x0, y0, x1, y1) in enumerate(boxes):
        assert x0 > 0 and y0 > 0 and x1 < fig.bbox.width and y1 < fig.bbox.height, name
        for other, a0, b0, a1, b1 in boxes[i + 1 :]:
            overlap = min(x1, a1) - max(x0, a0) > 1 and min(y1, b1) - max(y0, b0) > 1.5
            assert not overlap, f"{name!r} overlaps {other!r}"


def words(fig):
    return " ".join(t.get_text().replace("\n", " ") for t in fig.findobj(Text) if t.get_visible())


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def test_large_gains_are_told_as_factors():
    verdict = replace(make_fit()[0].verdict, supported=True)
    w = np.array([400.0, 1000.0])
    rise = Spectrum(w, np.array([12.0, 0.7]), w * 0, w * 0, "fraction gained", "Maximum", 1.0)
    text = plot.figures._headline([rise], verdict)
    assert text == "Maximum: 12 times as bright at 450 nm, 3.6 times at 900 nm"
    small = replace(rise, value=np.array([0.3, 0.1]))
    assert "brighter at 450 nm" in plot.figures._headline([small], verdict)


def test_dark_figures(tmp_path, monkeypatch):
    """Drawn for a dark page, and the figure itself stays as it was."""
    fig = vx.sample("quiet star").quality().plot()
    vx.save(fig, tmp_path / "before.png")
    vx.save(fig, tmp_path / "dark.png", dark=True)
    vx.save(fig, tmp_path / "after.png")
    before, dark, after = (
        np.asarray(Image.open(tmp_path / f"{n}.png").convert("RGB")).astype(int)
        for n in ("before", "dark", "after")
    )
    assert np.array_equal(before, after)
    assert tuple(dark[0, 0]) == tuple(int(st.DARK[st.SURFACE][k : k + 2], 16) for k in (1, 3, 5))
    assert (np.abs(dark - 0x19).max(axis=2) < 3).mean() > 0.7  # mostly page, inside the axes too
    black = (before.max(axis=2) < 0x30).mean()
    assert black > 0.001 and (dark.min(axis=2) > 0xD0).mean() > 0.5 * black  # words are light now


@pytest.mark.parametrize("name", STARS)
def test_words_never_overlap(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for fig in draw_all(name).values():
            check_text(fig)


@pytest.mark.parametrize("name", ["unsupported", "many"])
def test_words_never_overlap_in_one_column(name):
    for kind, fig in draw_all(name, width="single").items():
        if kind not in ("quality", "dashboard"):
            assert fig.get_figwidth() == 3.5
        check_text(fig)


@pytest.mark.parametrize("width", ["single", "double"])
@pytest.mark.parametrize("name", ["unsupported", "many"])
def test_words_never_overlap_in_a_font_with_tall_lines(name, width, tall_font):
    for fig in draw_all(name, width=width).values():
        check_text(fig)


@pytest.mark.parametrize("canvas", ["agg", "pdf", "svg"])
def test_drawing_keeps_the_resolution_of_the_figure(canvas):
    drawn = star("supported")["light_curve"]
    plt.switch_backend(canvas)
    try:
        fig, ax = plt.subplots(dpi=200)
        plot.plot_light_curve(drawn, ax=ax)
        assert fig.dpi == 200
    finally:
        plt.switch_backend("agg")


def test_periodogram_marks_best_period():
    fig = plot.plot_periodogram(periodogram())
    check_text(fig)
    assert "P = 0.12025 d" in words(fig)
    assert "3 × 10⁻¹¹" in words(fig)


def sensitivities():
    rng = np.random.default_rng(4)
    size, period = 0.012 * np.exp(0.3 * rng.standard_normal(2000)), 10 ** rng.uniform(-1, 3.2, 2000)
    given = {"source_id": 5, "level": 0.95, "p_value": 0.3, "changes": False}
    note = "Gaia saw this star in 7 visits only, so VariXP never calls a change supported."
    pattern = Smooth()
    some = np.where(rng.random(100) < 0.2, np.inf, size[:100])
    return {
        "any period": Sensitivity(smallest=size, period=period, **given),
        "faint": Sensitivity(smallest=np.minimum(40 * size, 1), period=period, **given),
        "missed periods": Sensitivity(
            smallest=np.where(period > 300, np.inf, size), period=period, **given
        ),
        "pattern": Sensitivity(smallest=size[:100], timebasis=pattern, **given),
        "no limit": Sensitivity(smallest=some, timebasis=pattern, **given),
        "nothing": Sensitivity(
            smallest=np.full(100, np.inf), timebasis=pattern, warnings=[note], **given
        ),
        "changes": Sensitivity(
            smallest=size[:100], timebasis=pattern, warnings=[note], **{**given, "changes": True}
        ),
    }


@pytest.mark.parametrize("width", ["single", "double"])
@pytest.mark.parametrize("name", sensitivities())
def test_sensitivity(name, width):
    result = sensitivities()[name]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = plot.plot_sensitivity(result, width=width)
        check_text(fig)
    said = words(fig)
    if name == "pattern":
        assert f"above {100 * result.limit:.2g}% would have been found" in said
    if name in ("no limit", "nothing"):
        assert "No size of change is found in 95% of cases" in said
    if name == "changes":
        assert "seems to change" in said and (width == "single" or "7 visits" in said)
    plot.plot_sensitivity(result, ax=plt.subplots()[1])


def test_aliases_are_explained_and_keep_clear_of_the_best_frequency():
    p = periodogram()
    best = p.best_frequency
    p.aliases = [
        (best * 1.0005, "one cycle per day away: also fits"),
        (best / 2, "half the frequency: nearly as strong, so probably the true one"),
        (best * 1.001, "one cycle per year away"),
    ]
    fig = plot.plot_periodogram(p)
    check_text(fig)
    said = " ".join(words(fig).split())
    assert "half the frequency, probably true" in said and "one cycle per year away" in said
    numbers = [t for t in fig.axes[0].texts if t.get_text() in ("1", "2", "3")]
    at = [p.best_frequency, *(t.get_position()[0] for t in numbers)]
    gaps = np.diff(np.sort(at))
    assert len(numbers) == 3 and gaps.min() > 0.01 * np.ptp(fig.axes[0].get_xlim())


def test_many_spectra_get_a_scale_of_dates_or_phases():
    fit = star("supported")["fit"]
    spectra = calibrated(fit, [(f"Phase {p:.2f}", p) for p in np.linspace(0, 0.9, 7)])
    fig = plot.plot_spectra(spectra)
    assert "Phase" in [ax.get_ylabel() for ax in fig.axes]  # the colour scale, no legend
    colours = {line.get_color() for line in fig.axes[0].lines if len(line.get_xdata()) > 10}
    assert len(colours) == 7
    assert len(plot.plot_spectra(spectra[:3]).axes) == 1


def test_one_spectrum_needs_no_list():
    s = star("supported")
    assert "Primary" in words(plot.plot_depth(s["depth"][0]))
    one = replace(s["spectra"][0], label="Phase 0.00 minus phase 0.50")
    assert "Difference of two spectra" in words(plot.plot_spectra(one))


def test_figures_refuse_what_they_cannot_draw(tmp_path):
    s = star("supported")
    with pytest.raises(ValueError, match="quantity must be"):
        plot.plot_map(s["fit"], quantity="flux")
    for options in ({"frames": 1}, {"fps": 0}):
        with pytest.raises(ValueError, match="at least 2 frames"):
            animate("supported", tmp_path / "x.gif", **options)


def test_colours_of_a_sequence_change_with_the_theme():
    style = plot.style
    assert set(style.SEQUENCE) <= set(style.DARK)
    assert len(set(style.CYCLE)) == len(style.CYCLE) == 12


def test_unsupported_change_is_labelled():
    figures = draw_all("unsupported")
    fit = star("unsupported")["fit"]
    spectra = calibrated(fit, [(f"Phase {p:.2f}", p) for p in np.linspace(0, 0.9, 9)])
    figures["sequence"] = plot.plot_sequence(spectra)
    for kind, fig in figures.items():
        if kind != "quality":
            assert plot.style.UNSUPPORTED in words(fig), kind
    for kind, fig in draw_all("supported").items():
        assert "not supported" not in words(fig), kind


def test_global_settings_are_untouched():
    before = dict(matplotlib.rcParams)
    draw_all("supported")
    assert dict(matplotlib.rcParams) == before


def test_outlier_does_not_squash_the_axis():
    lc = star("supported")["light_curve"]
    lo, hi = plot.plot_light_curve(lc).axes[0].get_ylim()
    lc.flux[7, 1] = 40.0
    lc.flux[8, 0] = np.nan
    assert plot.plot_light_curve(lc).axes[0].get_ylim() == pytest.approx((lo, hi), rel=0.02)


def test_magnitude_axis_points_down():
    lc = star("supported")["light_curve"]
    lc.flux, lc.unit = 13 - 2.5 * np.log10(lc.flux), "mag"
    lc.model = 13 - 2.5 * np.log10(lc.model)
    ax = plot.plot_light_curve(lc).axes[0]
    assert ax.yaxis_inverted() and ax.get_ylabel() == "Magnitude"


def test_axis_shows_most_transits_even_if_the_model_misses_them():
    curve = star("supported")["light_curve"]
    curve.flux = 1 + 8 * (curve.flux - 1)
    low, high = plot.plot_light_curve(curve).axes[0].get_ylim()
    assert np.mean((curve.flux > low) & (curve.flux < high)) > 0.9


def test_arrows_beyond_the_axis_are_explained():
    curve = star("supported")["light_curve"]
    curve.flux[~curve.used] = 1.0
    curve.flux[3] = 9.0
    assert "Beyond the axis" in words(plot.plot_light_curve(curve))
    curve.flux[3] = 1.0
    assert "Beyond the axis" not in words(plot.plot_light_curve(curve))


@pytest.mark.parametrize("unit", ["relative", "mag"])
def test_bands_without_a_model_keep_apart(unit):
    curve = light_curve(star("supported")["fit"], SIX)
    curve.model, curve.unit = None, unit
    if unit == "mag":
        curve.flux = 13 - 2.5 * np.log10(curve.flux) + np.array([0.3, 0.9, 0, 0.6, 1.2, 0.2])
    else:
        curve.flux[:, 2] = np.nan  # a band without any value
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        labels = words(plot.plot_light_curve(curve))
    middle = []
    for name, flux in zip(curve.passbands, curve.flux.T, strict=True):
        shift = re.search(rf"{name} ([+−]) ([\d.]+)", labels)
        offset = float(shift[1].replace("−", "-") + shift[2]) if shift else 0.0
        if np.isfinite(flux).any():
            middle.append(np.nanmedian(flux) + offset)
    apart = np.diff(middle) * (1 if unit == "mag" else -1)
    assert len(middle) >= 5 and apart.min() > 0.05


def test_light_curve_without_model_or_timebasis():
    lc = star("supported")["light_curve"]
    lc.model = lc.model_coordinate = lc.timebasis = None
    fig = plot.plot_light_curve(lc)
    check_text(fig)
    assert fig.axes[0].get_xlabel().startswith("Date")


def test_panels_accept_axes():
    s = star("supported")
    fig, axes = plt.subplots(2, 3)
    calls = (
        (plot.plot_light_curve, s["light_curve"]),
        (plot.plot_map, s["fit"]),
        (plot.plot_depth, s["depth"]),
        (plot.plot_spectra, s["spectra"]),
        (plot.plot_verdict, s["fit"].verdict),
    )
    for (draw, data), ax in zip(calls, axes.flat, strict=False):
        assert draw(data, ax=ax) is fig
        assert ax.get_children()


def test_many_spectra_and_missing_products():
    s = star("supported")
    many = calibrated(s["fit"], [(f"Phase {p:.1f}", p) for p in np.arange(-0.2, 0.7, 0.1)])
    check_text(plot.plot_spectra(many))
    fig = plot.dashboard(s["fit"], s["light_curve"], [], many, {"g_mag": None, "period": np.nan})
    check_text(fig)
    with pytest.raises(ValueError, match="No spectra"):
        plot.plot_depth([])


def test_labels_on_the_users_own_axes_fit_a_dark_page():
    _, ax = plt.subplots()
    plot.plot_light_curve(star("supported")["light_curve"], ax=ax)
    assert {ax.xaxis.label.get_color(), ax.yaxis.label.get_color()} == {st.INK2}


def test_save_without_a_suffix_writes_a_png_and_says_so(tmp_path):
    path = plot.save(plot.plot_periodogram(periodogram()), tmp_path / "figure")
    assert path.name == "figure.png" and path.is_file()


def test_a_trend_is_not_called_a_period():
    p = replace(periodogram(), best_frequency=0.021, baseline=50.0)
    assert p.trend and "trend, not a period" in " ".join(words(plot.plot_periodogram(p)).split())
    assert not replace(p, best_frequency=0.1).trend


def test_save_writes_every_format(tmp_path):
    fig = plot.plot_verdict(star("supported")["fit"].verdict, width="single")
    assert plot.save(fig, tmp_path / "new" / "a.pdf").read_bytes().startswith(b"%PDF")
    with Image.open(plot.save(fig, tmp_path / "a.png")) as image:
        assert image.width == 1050


def animate(name, path, **options):
    s = star(name)
    draw = plot.animate_orbit if s["fit"].timebasis.periodic else plot.animate_timelapse
    return draw(s["fit"], s["light_curve"], steady_flux(), path, **options)


@pytest.mark.parametrize("name", ["supported", "dates"])
def test_gif(name, tmp_path):
    with Image.open(animate(name, tmp_path / "a.gif", frames=5)) as movie:
        assert movie.n_frames == 5
        assert movie.convert("RGB").getpixel((2, 2)) == (255, 255, 255)


def test_animations_refuse_the_wrong_kind_of_star(tmp_path):
    s = star("supported")
    with pytest.raises(ValueError, match="animate_orbit"):
        plot.animate_timelapse(s["fit"], s["light_curve"], steady_flux(), tmp_path / "a.gif")
    with pytest.raises(ValueError, match=r"gif or \.mp4"):
        animate("supported", tmp_path / "a.avi")


def test_mp4_without_ffmpeg_explains_what_to_install(tmp_path, monkeypatch):
    monkeypatch.setattr("varixp.plot.animate.find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"varixp\[video\]"):
        animate("supported", tmp_path / "a.mp4")


def test_mp4_sends_every_frame(tmp_path, monkeypatch):
    sent = []

    def write_frames(path, size, **options):
        while True:
            frame = yield
            assert len(frame) == 3 * size[0] * size[1]
            sent.append(frame)

    fake = types.SimpleNamespace(write_frames=write_frames)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", fake)
    monkeypatch.setattr("varixp.plot.animate.find_spec", lambda name: fake)
    animate("supported", tmp_path / "a.mp4", frames=3)
    assert len(sent) == 3


@pytest.mark.parametrize("name", ["supported", "unsupported"])
def test_report_is_self_contained(name, tmp_path):
    s = star(name)
    movie = animate(name, tmp_path / "a.gif", frames=2)
    figures = {
        "Overview": plot.dashboard(s["fit"], s["light_curve"], s["depth"], s["spectra"], s["info"]),
        "Quality <all>": plot.plot_quality(s["quality"]),
    }
    path = plot.write_report(
        tmp_path / "a.html",
        figures,
        {"source_id": s["fit"].source_id, **s["info"], "parallax": np.nan, "note": "<b>"},
        s["fit"].verdict,
        tables={"Transits": s["quality"].table},
        animation=movie,
    )
    page = path.read_text("utf-8")
    links = re.findall(r'(?:src|srcset|href|data)="([^"]*)"', page)
    assert links and all(link.startswith(("#", "data:")) for link in links)
    assert all(link.startswith("#") for link in re.findall(r"url\(([^)]*)\)", page))
    assert "http" not in re.sub(r"base64,[^\"]*", "", page)
    assert "prefers-color-scheme:dark" in page
    assert "<b>" not in page.split("<script>")[0] and "Quality &lt;all&gt;" in page
    head = page.index("<h2>")
    expected = "changes" if name == "supported" else "do not show a change of colour"
    assert expected in page[head : head + 200]


def test_dip_satisfies_the_time_basis_protocol():
    assert isinstance(Dip(), TimeBasis)
