"""Figures of stellar parameters: the fitted spectrum, and changes through a cycle."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
from scipy.stats import gaussian_kde

from ..products.spectra import calibrated_bases, default_wavelength
from ..sed.cycle import CycleParameters
from ..sed.dust import extinction_curve
from ..sed.fit import StarModel, StarParameters
from . import style as st
from .figures import _credit, _dress_x, _limits, _notes, _place, _write_notes, _x

OBSERVED, MODEL = st.BLUE, st.ORANGE
SUN = r"$_\odot$"
ROWS = (  # name, label, unit, digits
    ("teff", "Temperature", "K", 0),
    ("a0", "Extinction A₀", "mag", 2),
    ("radius", "Radius", f"R{SUN}", 2),
    ("luminosity", "Luminosity", f"L{SUN}", 2),
    ("logg", "log g", "", 2),
    ("metallicity", "[M/H]", "", 2),
    ("distance", "Distance", "pc", 0),
)


def plot_parameters(star: StarParameters, esa: dict | None = None):
    """The spectrum with its best model, the misfit, and temperature against extinction.

    ``esa`` holds ESA's own values (``source.esa_parameters``), shown for comparison.
    """
    esa = esa or {}
    with st.style(8.5):
        notes, low = _notes(star.warnings, 6.3)
        fig = plt.figure(figsize=(st.WIDTHS["double"], 4.7 + low))
        spectrum, misfit, joint = (
            fig.add_axes([0.1, 0.1, 0.5, 0.5], label=str(k)) for k in range(3)
        )
        handles = _spectrum(spectrum, misfit, star)
        _joint(joint, star, esa)
        _place(misfit, 0.68, low + 0.5, 3.75, 0.85)
        _place(spectrum, 0.68, low + 1.45, 3.75, 2.55)
        _place(joint, 5.1, low + 2.35, 1.9, 1.65)
        st.header(spectrum, "Spectrum and best model", handles)
        st.header(joint, "Temperature and dust")
        _table(fig, star, esa, low)
        _write_notes(fig, notes, low)
        _credit(fig)
    return fig


def _spectrum(ax, below, star: StarParameters) -> list:
    model = StarModel(star.data, infrared=star.infrared, rv=star.rv, grid=star.grid)
    p = star.best[None]
    flux = model.flux(p)[0]
    w = default_wavelength()
    bases = calibrated_bases(w)
    seen = star.data.coefficients @ bases
    expected = (model.operator[:106] @ flux) @ bases
    error = np.sqrt(np.einsum("iw,ij,jw->w", bases, star.data.covariance, bases))
    optical = model.grid.wavelength[: len(flux) - 5]
    keep = optical >= 340
    ax.plot(optical[keep], flux[: len(optical)][keep], color=st.MUTED, lw=0.6, zorder=2)
    ax.fill_between(w, seen - error, seen + error, color=OBSERVED, alpha=0.25, lw=0)
    ax.plot(w, seen, color=OBSERVED, lw=2.2, zorder=3)
    ax.plot(w, expected, color=MODEL, lw=1.0, zorder=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    top = [seen.max()]
    bottom = [np.percentile(seen, 1), np.percentile(expected, 1)]
    below.plot(w, 100 * (seen / expected - 1), color=OBSERVED, lw=1.2)
    handles = [
        Line2D([], [], color=OBSERVED, lw=2.2, label="Gaia"),
        Line2D([], [], color=MODEL, lw=1.2, label="Model as Gaia sees it"),
        Line2D([], [], color=st.MUTED, lw=0.8, label="Model atmosphere"),
    ]
    ticks = [400, 500, 700, 1000]
    if star.infrared is not None:
        ir, wave = star.infrared, star.infrared.wavelength
        inside = model.operator[106:] @ flux
        red = star.grid.wavelength > 1190
        full = star.grid.flux(np.exp(p[:, 0]), p[:, 1], p[:, 2], extend=True)[0]
        curve = (
            full
            * np.exp(2 * p[0, 4])
            * 10 ** (-0.4 * p[0, 3] * extinction_curve(star.grid.wavelength, star.rv))
        )
        shown = red & (star.grid.wavelength < 5600)
        ax.plot(star.grid.wavelength[shown], curve[shown], color=st.MUTED, lw=0.6, zorder=2)
        style = {
            "fmt": "o",
            "ms": 5.5,
            "color": OBSERVED,
            "mec": st.SURFACE,
            "mew": 0.8,
            "zorder": 5,
        }
        ax.errorbar(wave, ir.flux, ir.error, elinewidth=1, **style)
        below.errorbar(
            wave, 100 * (ir.flux / inside - 1), 100 * ir.error / inside, elinewidth=1, **style
        )
        bottom.append(0.6 * ir.flux.min())
        ticks += [2000, 5000]
        handles.append(
            Line2D([], [], marker="o", ls="", ms=5.5, color=OBSERVED, label="2MASS and WISE")
        )
    ax.set_ylim(0.6 * max(min(bottom), 1e-4 * max(top)), 1.7 * max(top))
    limits = (370, 5800) if star.infrared is not None else (370, 1030)
    for a in (ax, below):
        a.set_xscale("log")
        st.dress(a)
        a.set_xlim(limits)
        a.xaxis.set_major_locator(FixedLocator(ticks))
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.tick_params(labelbottom=False)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(f"Flux ({st.pretty_unit('W m-2 nm-1')})")
    below.axhline(0, color=MODEL, lw=1.0, zorder=1)
    values = np.concatenate([line.get_ydata() for line in below.get_lines()[:1]])
    span = max(4.0, 1.25 * np.percentile(np.abs(values), 98))
    if star.infrared is not None:
        span = max(span, 1.25 * np.abs(100 * (ir.flux / inside - 1)).max())
    below.set_ylim(-span, span)
    below.yaxis.set_major_locator(st.ticks(4))
    below.set(xlabel="Wavelength (nm)", ylabel="Misfit (%)")
    return handles


def _joint(ax, star: StarParameters, esa: dict) -> None:
    """Contours that hold 95% and 68% of the probability."""
    rng = np.random.default_rng(0)
    xy = np.stack([star.samples["teff"], star.samples["a0"]])
    some = xy[:, rng.choice(xy.shape[1], min(4000, xy.shape[1]), replace=False)]
    density = gaussian_kde(some)
    lo, hi = np.percentile(some, [0.3, 99.7], axis=1)
    pad = 0.15 * (hi - lo) + [1, 1e-3]
    lo, hi = lo - pad, hi + pad
    x, y = np.linspace(lo[0], hi[0], 90), np.linspace(max(lo[1], 0), hi[1], 90)
    z = density(np.stack(np.meshgrid(x, y)).reshape(2, -1)).reshape(90, 90)
    levels = np.quantile(density(some[:, :1500]), [0.05, 0.32])
    ax.contourf(x, y, z, [*levels, z.max() * 1.01], colors=[st.BLUES[2], st.BLUES[4]])
    st.dress(ax, None)
    if "teff" in esa and "a0" in esa:
        ax.plot(esa["teff"], esa["a0"], "D", ms=6, color=st.INK, mec=st.SURFACE, mew=1, zorder=5)
        ax.annotate(
            "ESA",
            (esa["teff"], esa["a0"]),
            (-5, 5),
            textcoords="offset points",
            ha="right",
            va="bottom",
            weight="bold",
            path_effects=[withStroke(linewidth=2.5, foreground=st.SURFACE)],
        )
        ax.set_xlim(min(x[0], esa["teff"] - pad[0]), max(x[-1], esa["teff"] + pad[0]))
        ax.set_ylim(max(0, min(y[0], esa["a0"] - pad[1])), max(y[-1], esa["a0"] + pad[1]))
    ax.xaxis.set_major_locator(st.ticks(3))
    ax.yaxis.set_major_locator(st.ticks(4))
    ax.set(xlabel="Temperature (K)", ylabel="Extinction A₀ (mag)")


def _table(fig, star: StarParameters, esa: dict, low: float) -> None:
    w, h = fig.get_size_inches()
    y = low + 1.62
    columns = (4.62, 6.38, 7.0)

    def write(x, text, **kw):
        fig.text(x / w, y / h, text, va="baseline", size=8, **kw)

    write(columns[1], "VariXP", ha="right", weight="bold")
    if esa:
        write(columns[2], "ESA", ha="right", weight="bold", color=st.INK2)
    for name, label, unit, digits in ROWS:
        if name not in star.summary:
            continue
        y -= 0.185
        middle, low, high = star.summary[name]
        if name in ("radius", "luminosity") and middle >= 100:
            digits = 0
        write(columns[0], label, color=st.INK2)
        half = (high - low) / 2
        text = f"{middle:,.{digits}f} ± {half:,.{digits}f} {unit}".rstrip()
        write(columns[1], st.minus(text), ha="right")
        if name in esa:
            write(columns[2], st.minus(f"{esa[name]:,.{digits}f}"), ha="right", color=st.INK2)


def plot_cycle(cycle: CycleParameters):
    """Temperature, radius and luminosity against phase or date, with 68% intervals."""
    panels = [
        ("Temperature (K)", cycle.teff, cycle.teff_shape),
        (
            f"Radius (R{SUN})" if cycle.radius_unit == "Rsun" else "Radius (mean = 1)",
            cycle.radius,
            cycle.radius_shape,
        ),
    ]
    if cycle.luminosity is not None:
        panels.append((f"Luminosity (L{SUN})", cycle.luminosity, None))
    basis = cycle.fit.timebasis
    x = _x(basis, cycle.coordinate)
    with st.style(8.5):
        notes, low = _notes(cycle.warnings, 3.7)
        tall, gap = 1.15, 0.14
        height = low + 0.5 + len(panels) * (tall + gap) + 0.4
        fig, axes = plt.subplots(len(panels), 1, figsize=(4.6, height), sharex=True)
        for k, (ax, (label, total, shape)) in enumerate(zip(axes, panels, strict=True)):
            st.dress(ax)
            ax.fill_between(x, total[1], total[2], color=OBSERVED, alpha=0.18, lw=0)
            if shape is not None:
                ax.fill_between(x, shape[1], shape[2], color=OBSERVED, alpha=0.45, lw=0)
            (line,) = ax.plot(x, total[0], color=OBSERVED, lw=1.8)
            st.hover(line, label.replace(SUN, "☉"))
            ax.set_ylabel(label)
            ax.yaxis.set_major_locator(st.ticks(4))
            _place(ax, 0.72, low + 0.5 + (len(panels) - 1 - k) * (tall + gap), 3.7, tall)
            _dress_x(ax, basis, _limits(basis, cycle.coordinate))
            if k < len(panels) - 1:
                ax.xaxis.label.set_visible(False)  # the report still reads it
                ax.tick_params(labelbottom=False)
        fig.align_ylabels(axes)
        handles = [
            Patch(fc=OBSERVED, alpha=0.6, label="Uncertainty of the change"),
            Patch(fc=OBSERVED, alpha=0.18, label="with dust and distance"),
        ]
        title = "Temperature and radius through the " + ("cycle" if basis.periodic else "years")
        st.header(axes[0], title, handles, not cycle.fit.verdict.supported)
        _write_notes(fig, notes, low, 0.72)
        _credit(fig)
    return fig
