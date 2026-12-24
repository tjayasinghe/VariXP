"""Figure of both stars of an eclipsing binary."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from ..core import BANDS
from ..dispersion import to_wavelength
from ..products.eclipses import depth_spectra
from ..products.spectra import calibrated_bases, default_wavelength
from ..sed.binary import BinaryParameters
from . import style as st
from .figures import _credit, _notes, _place, _write_notes

STARS = (st.BLUE, st.ORANGE)
HANDOVER = 635.0  # nm, where the model changes from BP to RP
SUN = r"$_\odot$"
EACH = (  # name, label, unit, digits
    ("teff", "Temperature", "K", 0),
    ("radius", "Radius", f"R{SUN}", 2),
    ("luminosity", "Luminosity", f"L{SUN}", 2),
    ("logg", "log g", "", 2),
)
SHARED = (
    ("a0", "Extinction A₀", "mag", 2),
    ("metallicity", "[M/H]", "", 2),
    ("distance", "Distance", "pc", 0),
    ("inclination", "Inclination", "°", 1),
    ("eccentricity", "Eccentricity", "", 3),
)


def plot_binary(pair: BinaryParameters):
    """Both eclipses, the light of each star, the colour of the missing light, and the values.

    Smooth changes at one and two cycles per orbit, from close stars or spots, are fitted next to
    the eclipses. They are taken out of the points and curves shown here.
    """
    with st.style(8.5):
        notes, low = _notes(pair.warnings, 6.3)
        up = low + (0.1 if pair.fit.verdict.supported else 0.35)  # room for the title, red label
        fig = plt.figure(figsize=(st.WIDTHS["double"], 6.5 + up))
        axes = [fig.add_axes([0.1, 0.1, 0.5, 0.5], label=str(k)) for k in range(5)]
        first, second, spectrum, lost, sky = axes
        _place(first, 0.68, up + 4.85, 1.9, 1.25)
        _place(second, 2.77, up + 4.85, 1.9, 1.25)
        _place(spectrum, 0.68, up + 2.65, 3.99, 1.3)
        _place(lost, 0.68, low + 0.5, 3.99, 1.3)
        _place(sky, 5.0, up + 4.5, 2.0, 1.6)
        _eclipses(first, second, pair)
        _spectrum(spectrum, pair)
        _lost(lost, pair)
        _sky(sky, pair)
        fig.align_ylabels([first, spectrum, lost])
        _table(fig, pair, up)
        _write_notes(fig, notes, low)
        _credit(fig)
    return fig


def _eclipses(first, second, pair: BinaryParameters) -> None:
    model, best = pair.model, pair.best
    if len(model.g):
        time, light, error = model.g_time, model.steady_g(best), model.g_error
        name = "G, slow changes removed"
    else:
        time, light, name = model.time, model.brightness, "XP brightness"
        error = np.full(len(time), 0.012)
    shift = 1e-3 * (best[12] + best[13] * (time - model.middle) / model.half)
    phase = (time - model.epoch) / model.period - shift
    orbit = np.linspace(0.1, 0.9, 4001)
    hidden = model.geometry(best[None], model.epoch + orbit * model.period)[0, 1, :, 0]
    middle = (0.0, orbit[hidden.argmax()] if hidden.any() else 0.5)
    half = 0.8 * model.duration
    low = [1.0]
    titles = ("Star 1 eclipsed", "Star 2 eclipsed")
    covered = model.geometry(best[None], time)[0, :, :, 0] > 0
    panels = zip((first, second), middle, STARS, titles, covered, strict=True)
    for ax, centre, color, title, inside in panels:
        st.dress(ax)
        x = np.linspace(centre - half, centre + half, 300)
        moment = model.epoch + (x + 1e-3 * best[12]) * model.period
        moment = moment + np.round((model.middle - model.epoch) / model.period) * model.period
        curve = model.predict(best, g_time=moment)["g"][0]
        near = (phase - centre + 0.5) % 1 - 0.5 + centre
        shown = np.abs(near - centre) < half
        ax.plot(x, curve, color=color, lw=1.6, zorder=2)
        ax.errorbar(
            near[shown],
            light[shown],
            error[shown],
            fmt="o",
            ms=4,
            color=color,
            mec=st.SURFACE,
            mew=0.7,
            elinewidth=0.8,
            zorder=3,
        )
        if not np.any(shown & inside):
            where = {"transform": ax.transAxes, "ha": "center", "va": "bottom"}
            ax.text(0.5, 0.04, "Not observed by Gaia", color=st.INK2, **where)
        low += [curve.min(), *light[shown]]
        ax.set_xlim(x[0], x[-1])
        ax.xaxis.set_major_locator(st.ticks(3))
        ax.set_xlabel("Orbital phase")
        st.header(ax, title)
    span = max(1 - min(low), 0.02)
    for ax in (first, second):
        ax.set_ylim(1 - 1.12 * span, 1 + 0.15 * span)
        ax.yaxis.set_major_locator(st.ticks(4))
    first.set_ylabel(name)
    second.tick_params(labelleft=False)


def _spectrum(ax, pair: BinaryParameters) -> None:
    model = pair.model
    w = default_wavelength()
    bases = calibrated_bases(w)
    each = model.flux(pair.best[None])[0, :, : model.n] @ model.see.T @ bases
    seen = model.single.data.coefficients @ bases
    st.dress(ax)
    ax.plot(w, seen, color=st.MUTED, lw=3.0)
    ax.plot(w, each.sum(axis=0), color=st.INK, lw=1.0)
    handles = [
        Line2D([], [], color=st.MUTED, lw=3.0, label="Gaia"),
        Line2D([], [], color=st.INK, lw=1.0, label="Both stars"),
    ]
    for flux, color, name in zip(each, STARS, ("Star 1", "Star 2"), strict=True):
        ax.plot(w, flux, color=color, lw=1.6)
        handles.append(Line2D([], [], color=color, lw=1.6, label=name))
    factor, unit = st.scale_for(seen, "W m-2 nm-1")
    for line in ax.get_lines():
        line.set_ydata(line.get_ydata() * factor)
    ax.set_xlim(w[0], w[-1])
    ax.set_ylim(0, 1.1 * factor * seen.max())
    ax.yaxis.set_major_locator(st.ticks(4))
    ax.set_ylabel(f"Flux ({unit})")
    ax.set_xlabel("Wavelength (nm)")
    st.header(ax, "Light of each star", handles)


def _lost(ax, pair: BinaryParameters) -> None:
    """Fraction of all light that is missing in the deepest spectrum of each eclipse."""
    model, functions = pair.model, pair.model.functions
    st.dress(ax)
    wave = np.concatenate([to_wavelength(b, functions.edges[b]) for b in BANDS])
    half = len(wave) // 2
    blue = np.arange(len(wave)) < half
    keep = np.where(blue, wave < HANDOVER, wave >= HANDOVER)
    order = np.argsort(wave[keep])
    top = 0.0
    hidden = model.geometry(pair.best[None], model.time)[0, :, :, 0]
    ratios = model.predict(pair.best)["ratio"][0]
    steady = model.steady_g(pair.best) / model.g if len(model.g) else None
    for star, color in zip(hidden, STARS, strict=True):
        if star.max() < 0.03:
            continue
        deepest = star.argmax()
        phase = (model.time[deepest] - model.epoch) / model.period % 1
        spectrum = depth_spectra(pair.fit, phase)[0]
        curve = 100 * (1 - ratios[deepest] @ functions.values)[keep][order]
        w, value, low, high = (
            np.asarray(v)
            for v in (spectrum.wavelength, spectrum.value, spectrum.low, spectrum.high)
        )
        if steady is not None:
            slow = steady[np.abs(model.g_time - model.time[deepest]).argmin()]
            value, low, high = (1 - slow * (1 - v) for v in (value, low, high))
        ax.fill_between(w, 100 * low, 100 * high, color=color, alpha=0.3, lw=0)
        ax.plot(w, 100 * value, color=color, lw=0.8, ls=(0, (4, 2)))
        ax.plot(wave[keep][order], curve, color=color, lw=1.8)
        top = max(top, 100 * np.max(high), curve.max())
    name = "Measured" if steady is None else "Measured, slow changes removed"
    handles = [
        Line2D([], [], color=st.INK2, lw=0.8, ls=(0, (4, 2)), label=name),
        Line2D([], [], color=st.INK2, lw=1.8, label="Two-star model"),
    ]
    ax.set_xlim(400, 1000)
    ax.set_ylim(0, 1.12 * top)
    ax.yaxis.set_major_locator(st.ticks(4))
    ax.set(xlabel="Wavelength (nm)", ylabel="Light lost (%)")
    bad = not pair.fit.verdict.supported
    st.header(ax, "Missing light in the deepest spectra", handles, bad)


def _sky(ax, pair: BinaryParameters) -> None:
    """The stars at the middle of the eclipse of star 1, to scale."""
    r1, r2 = pair["radius1"], pair["radius2"]
    offset = (
        np.exp(pair.best[2]) / pair["relative_radius1"] * np.cos(np.radians(pair["inclination"]))
    )
    offset *= r1 / np.exp(pair.best[2])
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Circle((0, 0), r1, fc=STARS[0], ec=st.SURFACE, lw=1))
    ax.add_patch(Circle((0, -offset), r2, fc=STARS[1], ec=st.SURFACE, lw=1.5))
    ax.add_patch(Circle((0, 0), r1, fc="none", ec=st.SURFACE, lw=0.8, ls=(0, (4, 3))))
    low, high = min(-r1, -offset - r2), max(r1, r2 - offset)
    width = max(r1, r2)
    ax.set_ylim(low - 0.35 * width, high + 0.08 * width)
    half = 0.5 * np.ptp(ax.get_ylim()) * 2.0 / 1.6  # the shape of the panel
    ax.set_xlim(-half, half)
    size = 1.0 if width > 0.7 else 0.5
    base = low - 0.2 * width
    ax.plot([-size / 2, size / 2], [base, base], color=st.INK, lw=1.5, solid_capstyle="butt")
    ax.annotate(
        f"{size:g} R{SUN}",
        (size / 2, base),
        (4, 0),
        textcoords="offset points",
        va="center",
        color=st.INK2,
    )
    st.header(ax, "Star 2 in front of star 1")


def _table(fig, pair: BinaryParameters, low: float) -> None:
    w, h = fig.get_size_inches()
    left, columns, y = 4.98, (6.2, 7.02), low + 3.98

    def write(x, text, **kw):
        fig.text(x / w, y / h, text, va="baseline", size=7.6, **kw)

    def value(name, digits):
        middle, low, high = pair.summary[name]
        if "luminosity" in name or "radius" in name:
            digits = 0 if middle >= 100 else 1 if middle >= 10 else digits
        return st.minus(f"{middle:,.{digits}f} ± {(high - low) / 2:,.{digits}f}")

    for x, text, color in zip(columns, ("Star 1", "Star 2"), STARS, strict=True):
        write(x, text, ha="right", weight="bold")
        size = fig.dpi_scale_trans
        fig.add_artist(Circle((x - 0.42, y + 0.035), 0.04, fc=color, ec="none", transform=size))
    for name, label, unit, digits in EACH:
        y -= 0.33
        write(left, f"{label} ({unit})" if unit else label, color=st.INK2)
        y -= 0.15
        for x, k in zip(columns, (1, 2), strict=True):
            write(x, value(f"{name}{k}", digits), ha="right")
    y -= 0.2
    for name, label, unit, digits in SHARED:
        y -= 0.2
        write(left, label, color=st.INK2)
        write(columns[1], f"{value(name, digits)} {unit}".rstrip().replace(" °", "°"), ha="right")
