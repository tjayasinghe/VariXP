"""Static figures. Every function takes the dataclasses of :mod:`varixp.core`."""

from __future__ import annotations

import re
import textwrap
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.dates import AutoDateLocator, DateFormatter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator
from matplotlib.transforms import ScaledTranslation

from ..core import LightCurve, Periodogram, QualityReport, RatioFit, Spectrum, Verdict, visit_labels
from . import style as st

MAP_RANGE = (400.0, 1000.0)
GAP_FRACTION = 0.06  # widest unobserved stretch, as a share of the axis, that is not marked


# ------------------------------------------------------------------------- figure and axes


def _start(ax, width: str, height: float):
    if ax is not None:
        return ax.figure, ax
    fig = plt.figure(figsize=(st.WIDTHS[width], height))
    return fig, fig.add_axes([0.2, 0.2, 0.7, 0.6])


def _place(ax, left, bottom, width, height) -> None:
    """Position axes in inches from the lower left corner."""
    w, h = ax.figure.get_size_inches()
    ax.set_position([left / w, bottom / h, width / w, height / h])


def _finish(fig, ax, own: bool, draw_header, left=0.68, right=0.2, bottom=0.66) -> None:
    """Draw the header, then give the axes all the room that is left."""
    if not own:
        draw_header()
        return
    w, h = fig.get_size_inches()
    _place(ax, left, bottom, w - left - right, h / 2)
    top = draw_header()
    _place(ax, left, bottom, w - left - right, h - bottom - top - 0.1)
    _credit(fig)


def _notes(warnings, width: float) -> tuple[list[str], float]:
    """Warnings as lines of small text ``width`` inches wide, and the height they need."""
    lines = []
    for text in warnings:
        first, *rest = st.wrap(text, width - 0.12, 7.5)
        lines += [f"•  {first}", *(f"    {line}" for line in rest)]
    return lines, 0.145 * len(lines) + 0.2 if lines else 0.0


def _write_notes(fig, lines: list[str], height: float, left: float = 0.68) -> None:
    w, h = fig.get_size_inches()
    fig.text(
        left / w,
        height / h,
        "\n".join(lines),
        va="top",
        size=7.5,
        color=st.INK2,
        linespacing=1.4 * 0.145 * 72 / (1.4 * 7.5 * 1.2),
    )


def _credit(fig) -> None:
    w, h = fig.get_size_inches()
    fig.text(1 - 0.2 / w, 0.07 / h, st.CREDIT, ha="right", va="bottom", size=6.5, color=st.INK2)


def _size(width: str) -> float:
    return 7.5 if width == "single" else 8.5


# -------------------------------------------------------------------- phase and date axes


def _x(timebasis, coordinate):
    """Axis position of a plotting coordinate: the phase itself, or a calendar date."""
    if timebasis is not None and timebasis.periodic:
        return np.asarray(coordinate, float)
    return st.to_date(coordinate)


def _coordinate(timebasis, time):
    return np.asarray(time, float) if timebasis is None else timebasis.coordinate(time)


def _limits(timebasis, coordinate, grid=()) -> tuple[float, float]:
    """Axis limits: one full cycle, or every transit and the whole pattern."""
    if timebasis is not None and timebasis.periodic:
        g = timebasis.grid(50)
        return float(np.min(g)), float(np.max(g))
    x = _x(timebasis, np.concatenate([np.ravel(coordinate), np.ravel(grid)]))
    pad = 0.015 * np.ptp(x) or 1.0
    return float(x.min() - pad), float(x.max() + pad)


def _dress_x(ax, timebasis, limits) -> None:
    ax.set_xlim(limits)
    if timebasis is not None and timebasis.periodic:
        ax.set_xlabel(timebasis.coordinate_label)
        ax.xaxis.set_major_locator(st.ticks(6))
    else:
        st.date_axis(ax)
        ax.set_xlabel("Date (barycentric)")


def _gaps(x, limits, periodic: bool) -> list[tuple[float, float]]:
    """Stretches of the axis without any transit. The two edges of a phase axis are joined."""
    lo, hi = limits
    x = np.sort(np.asarray(x, float))
    if not len(x):
        return [(lo, hi)]
    limit = GAP_FRACTION * (hi - lo)
    between_visits = np.diff(x)[np.diff(x) > 1]
    if not periodic and len(between_visits):
        limit = max(limit, 3 * np.median(between_visits))
    reach = limit / 4  # each transit speaks for this much of the axis on either side
    gaps = [(a + reach, b - reach) for a, b in pairwise(x) if b - a > limit]
    if periodic and (x[0] - lo) + (hi - x[-1]) > limit:
        gaps += [(a, b) for a, b in ((lo, x[0] - reach), (x[-1] + reach, hi)) if b > a]
    return gaps


def _in_gap(x, gaps) -> np.ndarray:
    return np.any([(x > a) & (x < b) for a, b in gaps] or [np.zeros(len(x), bool)], axis=0)


# ---------------------------------------------------------------------------- light curves


def _is_magnitude(unit: str) -> bool:
    return unit.lower().startswith("mag")


def _offset_step(lc: LightCurve, order, sign: float) -> float:
    """Smallest round offset that keeps neighbouring light curves apart."""
    used = lc.flux[lc.used][:, order] * sign
    used = used[:, np.isfinite(used).any(axis=0)]  # a passband may have no value at all
    noise = np.nanmedian(lc.error[lc.used]) if lc.used.any() else 0.0
    if lc.model is not None:
        curves = lc.model[:, order] * sign
        need = np.nanmax(curves[:, 1:] - curves[:, :-1])
    elif used.shape[1] > 1:
        low, high = np.nanpercentile(used, [2, 98], axis=0)
        need = np.max(high[1:] - low[:-1])
    else:
        need = 0.0
    size = np.median(np.nanmax(used, axis=0) - np.nanmin(used, axis=0)) if used.size else 1.0
    need = max(need, 0) + max(8 * noise, 0.12 * size)
    power = 10 ** np.floor(np.log10(need)) if need > 0 else 1.0
    return float(next(s * power for s in (1, 1.5, 2, 3, 4, 5, 6, 8, 10) if s * power >= need))


def _flux_limits(values, used, model) -> tuple[float, float]:
    """Limits set by the model and the bulk of the used transits, not by single outliers."""
    y = values[used & np.isfinite(values)]
    if len(y):
        a, b = np.percentile(y, [5, 95])
        bulk = y[(y > a - 0.6 * (b - a)) & (y < b + 0.6 * (b - a))] if b > a else y
        lo, hi = bulk.min(), bulk.max()
    if model is not None and np.isfinite(model).any():
        low, high = np.nanmin(model), np.nanmax(model)
        lo, hi = (min(lo, low), max(hi, high)) if len(y) else (low, high)
        near = y[(y > lo - 0.35 * (hi - lo) - 0.02) & (y < hi + 0.35 * (hi - lo) + 0.02)]
        lo, hi = min(lo, near.min(initial=lo)), max(hi, near.max(initial=hi))
    elif not len(y):
        lo, hi = 0.0, 1.0
    pad = 0.07 * (hi - lo) or 0.02
    return lo - pad, hi + pad


def _draw_model(ax, x, y, gaps, color, zorder=3, **kw):
    """Solid where transits constrain the curve, dotted across sampling gaps."""
    gap = _in_gap(x, gaps)
    edge = gap & np.r_[~gap[1:], False] | gap & np.r_[False, ~gap[:-1]]
    (line,) = ax.plot(x, np.where(gap & ~edge, np.nan, y), color=color, lw=1.5, zorder=zorder, **kw)
    ax.plot(x, np.where(gap, y, np.nan), color=color, lw=1.5, ls=(0, (1, 1.8)), zorder=zorder)
    return line


def _draw_points(ax, x, y, error, used, color, marker, size, label) -> bool:
    """Used transits filled, rejected ones hollow, and any beyond the axis as edge arrows.

    Returns whether there are such arrows.
    """
    lo, hi = sorted(ax.get_ylim())
    inside = (y >= lo) & (y <= hi)
    keep = used & inside
    ring = {"mec": st.SURFACE, "mew": 0.5}
    box = ax.errorbar(
        x[keep],
        y[keep],
        error[keep],
        fmt=marker,
        ms=size,
        color=color,
        elinewidth=0.7,
        zorder=4,
        **ring,
    )
    st.hover(box.lines[0], label)
    hollow = {"mfc": st.SURFACE, "mec": color, "mew": 0.9, "ls": "none", "zorder": 3.5}
    out = ~used & inside
    ax.plot(x[out], y[out], marker, ms=size - 0.4, **hollow)
    inverted = ax.yaxis_inverted()
    for beyond, edge in ((y < lo, lo), (y > hi, hi)):
        at_bottom = (edge == lo) != inverted
        for mask, face in ((beyond & used, color), (beyond & ~used, st.SURFACE)):
            ax.plot(
                x[mask],
                np.full(mask.sum(), 0.025 if at_bottom else 0.975),
                "v" if at_bottom else "^",
                ms=size + 0.8,
                transform=ax.get_xaxis_transform(),
                **{**hollow, "mfc": face},
            )
    return bool(np.any((y < lo) | (y > hi)))


def _key(label, color, marker, size, **kw) -> Line2D:
    return Line2D([], [], color=color, marker=marker, ms=size, ls="none", label=label, **kw)


def _light_curve(ax, lc: LightCurve, size: float, model_key: bool = True) -> list:
    """Draw every passband and return the legend entries."""
    order = np.argsort([sum(w) for w in lc.windows], kind="stable")
    colors = st.passband_colors(lc.windows)
    sign = -1.0 if _is_magnitude(lc.unit) else 1.0
    factor, unit = st.scale_for(lc.flux[lc.used], lc.unit)
    step = _offset_step(lc, order, sign) * factor if len(order) > 3 else 0.0
    offsets = np.zeros(len(order))
    offsets[order] = np.arange(len(order))[::-1] * step * sign
    values = lc.flux * factor + offsets
    model = None if lc.model is None else lc.model * factor + offsets
    x = _x(lc.timebasis, _coordinate(lc.timebasis, lc.time))
    grid = [] if lc.model_coordinate is None else lc.model_coordinate
    limits = _limits(lc.timebasis, _coordinate(lc.timebasis, lc.time), grid)
    periodic = lc.timebasis is not None and lc.timebasis.periodic
    gaps = _gaps(x[lc.used], limits, periodic)

    ax.set_ylim(_flux_limits(values, lc.used[:, None] & np.isfinite(values), model))
    if sign < 0:
        ax.invert_yaxis()
    handles, beyond = [], False
    for j in order:
        marker = st.PASSBAND_MARKERS[list(order).index(j)]
        if model is not None:
            curve = _x(lc.timebasis, grid), model[:, j]
            line = _draw_model(ax, *curve, gaps, colors[j])
            st.hover(line, f"{lc.passbands[j]}, model", curve)
        beyond |= _draw_points(
            ax,
            x,
            values[:, j],
            lc.error[:, j] * factor,
            lc.used,
            colors[j],
            marker,
            size,
            lc.passbands[j],
        )
        shift = f" {'+' if offsets[j] > 0 else '−'} {abs(offsets[j]):g}" if offsets[j] else ""
        handles.append(_key(lc.passbands[j] + shift, colors[j], marker, size))
    if model is not None and model_key:
        handles.append(
            Line2D([], [], color=st.MUTED, lw=1.5, label="Model (dotted: no transits used)")
        )
    if not lc.used.all():
        handles.append(_key("Rejected transit", st.MUTED, "o", size, mfc=st.SURFACE))
    if beyond:
        handles.append(_key("Beyond the axis", st.MUTED, "v", size + 0.8))
    _dress_x(ax, lc.timebasis, limits)
    name = "Magnitude" if sign < 0 else "Relative flux" if unit == "relative" else f"Flux ({unit})"
    ax.set_ylabel(f"{name} + offset" if step else name)
    ax.yaxis.set_major_locator(st.ticks(9 if step else 6))
    return handles


def plot_light_curve(light_curve: LightCurve, ax=None, *, width: str = "double"):
    """Synthetic light curves in one to six passbands, with the model if there is one.

    Filled points were used in the fit and hollow ones rejected. An arrow at the edge marks a
    transit that lies beyond the axis. Four or more passbands are offset from each other.
    """
    size = _size(width)
    own, n = ax is None, len(light_curve.passbands)
    with st.style(size):
        height = (3.0 if width == "single" else 3.5) + 0.45 * max(n - 3, 0)
        fig, ax = _start(ax, width, height)
        st.dress(ax)
        handles = _light_curve(ax, light_curve, 3.6 if width == "single" else 4.4)
        title = (
            f"Synthetic light curve{'s' if n > 1 else ''} from {light_curve.used.sum()} transits"
        )
        bad = n > 1 and not light_curve.supported
        _finish(fig, ax, own, lambda: st.header(ax, title, handles, bad))
    return fig


# ---------------------------------------------------------------------- phase-wavelength map


def _change(ratio, reference, quantity: str) -> np.ndarray:
    relative = ratio / reference
    if quantity == "colour":
        level = np.maximum(relative.mean(axis=-1, keepdims=True), 1e-6)
        return np.clip(100 * (relative / level - 1), -100, 100)  # no light, no colour
    return 100 * (relative - 1)


def _map(ax, fit: RatioFit, quantity: str, cax=None, limits=None) -> list:
    """Draw the map with its colour bar and transit marks. Returns the legend entries."""
    basis = fit.timebasis
    coordinate = basis.coordinate(fit.time)
    limits = limits or _limits(basis, coordinate, basis.grid(200))
    grid = np.linspace(*limits, 320)
    grid_c = grid if basis.periodic else grid - st.to_date(0.0)
    w = np.linspace(*MAP_RANGE, 90)
    t = basis.time_of(grid_c)
    z = _change(fit.ratio(w, t), fit.reference_ratio(w), quantity).T
    top = max(np.abs(z).max(), 0.5)
    mesh = ax.pcolormesh(
        grid, w, z, cmap=st.DIVERGING, vmin=-top, vmax=top, shading="gouraud", rasterized=True
    )
    name = "Colour change" if quantity == "colour" else "Flux change"
    st.hover(mesh, name)
    mesh._varixp_grid = (grid[::4], w[::4], z[::4, ::4])
    levels = st.ticks(7, symmetric=True).tick_values(z.min(), z.max())
    levels = [v for v in levels if z.min() < v < z.max() and v != 0]
    if levels and np.ptp(z) > 0.05:
        ax.contour(
            grid, w, z, levels=levels, colors=st.CONTOUR, linewidths=0.5, alpha=0.45, linestyles="-"
        )
    _dress_x(ax, basis, limits)
    ax.set(ylim=MAP_RANGE, ylabel="Wavelength (nm)")
    ax.yaxis.set_major_locator(st.ticks(6))
    handles = _transit_marks(ax, fit, coordinate, limits)

    bar = ax.figure.colorbar(mesh, cax=cax, ax=None if cax is not None else ax, pad=0.02, aspect=22)
    bar.outline.set_visible(False)
    flat = np.ptp(z) < 0.1 * top
    span = (-top, top) if flat else (min(z.min(), -0.02 * top), max(z.max(), 0.02 * top))
    bar.set_ticks(st.ticks(5).tick_values(*span))
    bar.ax.set_ylim(span)
    bar.set_label(f"{name} (%)", color=st.INK2)
    st.dress(bar.ax, grid=None)
    bar.ax.tick_params(left=False, labelleft=False, right=True, labelright=True)
    bar.ax.spines[["left", "bottom"]].set_visible(False)
    return handles


def _transit_marks(ax, fit, coordinate, limits) -> list:
    """Ticks above the axes for observed transits, and hatching where there are none."""
    x = _x(fit.timebasis, coordinate)
    lift = ScaledTranslation(0, 4.5 / 72, ax.figure.dpi_scale_trans)
    above = {"transform": ax.get_xaxis_transform() + lift, "clip_on": False, "ls": "none"}
    ax.plot(x[fit.used], np.full(fit.used.sum(), 1.0), "|", ms=6, mew=0.7, color=st.INK, **above)
    handles = [Line2D([], [], marker="|", ms=6, mew=0.8, color=st.INK, ls="none", label="Transit")]
    if not fit.used.all():
        out = ~fit.used
        ax.plot(x[out], np.full(out.sum(), 1.0), "x", ms=3.6, mew=0.9, color=st.CRITICAL, **above)
        handles.append(_key("Rejected", st.CRITICAL, "x", 3.8, mew=0.9))
    gaps = _gaps(x[fit.used], limits, fit.timebasis.periodic)
    for a, b in gaps:
        ax.axvspan(a, b, fc=(1, 1, 1, 0.55), ec=st.MUTED, hatch="////", lw=0, zorder=2.5)
    if gaps:
        handles.append(
            Patch(fc=st.SURFACE, ec=st.MUTED, hatch="/////", lw=0, label="No transits used")
        )
    return handles


_MAP_TITLES = {
    "total": "Flux change from the reference",
    "colour": "Colour change, brightness removed",
}


def plot_map(fit: RatioFit, ax=None, *, quantity: str = "total", width: str = "double"):
    """Fitted change of the spectrum against phase (or date) and wavelength.

    ``quantity="total"`` shows all change. ``"colour"`` divides out the mean over wavelength at
    each time, which leaves only the change of colour. Ticks above mark observed transits.
    """
    if quantity not in _MAP_TITLES:
        raise ValueError(f"quantity must be {' or '.join(map(repr, _MAP_TITLES))}.")
    own, size = ax is None, _size(width)
    with st.style(size):
        fig, ax = _start(ax, width, 3.3)
        st.dress(ax, grid=None)
        cax = fig.add_axes([0.9, 0.2, 0.02, 0.6]) if own else None
        handles = _map(ax, fit, quantity, cax)
        bad = not fit.verdict.supported
        _finish(
            fig,
            ax,
            own,
            lambda: st.header(ax, _MAP_TITLES[quantity], handles, bad, strip=9),
            right=0.8,
        )
        if own:
            box = ax.get_position()
            cax.set_position(
                [box.x1 + 0.1 / fig.get_figwidth(), box.y0, 0.1 / fig.get_figwidth(), box.height]
            )
    return fig


# --------------------------------------------------------------------------------- spectra


def _spectra(ax, spectra: list[Spectrum], colors, factor: float) -> list:
    handles = []
    for s, color in zip(spectra, colors, strict=True):
        ax.fill_between(
            s.wavelength, s.low * factor, s.high * factor, color=color, alpha=0.15, lw=0
        )
        (line,) = ax.plot(
            s.wavelength, s.value * factor, color=color, lw=1.7, label=st.minus(s.label)
        )
        st.hover(line, st.minus(s.label))
        handles.append(line)
    w = np.concatenate([s.wavelength for s in spectra])
    ax.set(xlim=(w.min(), w.max()), xlabel="Wavelength (nm)")
    ax.xaxis.set_major_locator(st.ticks(7))
    return handles


def _include_zero(ax, always: bool = False) -> None:
    """Start at zero unless that would leave more than half of the axis empty."""
    lo, hi = ax.dataLim.intervaly
    pad = 0.06 * (max(hi, 0) - min(lo, 0)) or 1.0
    if always or lo < 0.5 * hi:
        ax.set_ylim(min(lo - pad, 0) if lo < 0 else 0, max(hi, 0) + pad)
    if lo < 0 < hi:
        ax.axhline(0, color=st.AXIS, lw=0.9, zorder=1)


def _depth_title(spectra) -> str:
    if any("gained" in s.unit for s in spectra):
        return "Brightening against wavelength"
    eclipsing = any("eclipse" in s.label for s in spectra)
    return f"{'Light lost' if eclipsing else 'Fading'} against wavelength"


def _depth(ax, spectra, colors) -> list:
    factor, unit = st.scale_for(np.concatenate([s.value for s in spectra]), spectra[0].unit)
    handles = _spectra(ax, spectra, colors, factor)
    _include_zero(ax, always=not all(s.supported for s in spectra))
    if any("gained" in s.unit for s in spectra):  # where a star was dark, there is no upper limit
        highest = factor * max(np.nanmax(s.value) for s in spectra)
        ax.set_ylim(top=min(ax.get_ylim()[1], 1.5 * highest))
    ax.set_ylabel(f"{_depth_title(spectra).split(' against')[0]} ({unit})")
    return handles


def _calibrated(ax, spectra, colors, light_curve=None) -> list:
    factor, unit = st.scale_for(np.concatenate([s.value for s in spectra]), spectra[0].unit)
    handles = _spectra(ax, spectra, colors, factor)
    _include_zero(ax, always=True)
    ax.set_ylabel(f"Flux ({unit})")
    if light_curve is not None:
        _passband_bars(ax, light_curve)
    return handles


def _passband_bars(ax, lc: LightCurve) -> None:
    """Show where each passband of the light curves lies, along the foot of the axes."""
    level, ends = 0.02, [-np.inf]
    for (a, b), color in sorted(zip(lc.windows, st.passband_colors(lc.windows), strict=True)):
        row = next((i for i, end in enumerate(ends) if a >= end - 1e-6), len(ends))
        ends = (
            [*ends, b] if row == len(ends) else [b if i == row else e for i, e in enumerate(ends)]
        )
        y = level + 0.03 * row
        ax.plot(
            [a, b],
            [y, y],
            color=color,
            lw=3,
            solid_capstyle="butt",
            transform=ax.get_xaxis_transform(),
        )


def _band_note(spectra) -> list:
    return [Patch(fc=st.MUTED, alpha=0.3, lw=0, label="68% interval")] if spectra else []


def _single_spectra_panel(spectra, ax, width, draw, title):
    if not len(spectra):
        raise ValueError("No spectra to plot.")
    own = ax is None
    with st.style(_size(width)):
        fig, ax = _start(ax, width, 2.9 if width == "single" else 3.5)
        st.dress(ax)
        handles = draw(ax, spectra, st.state_colors(len(spectra))) + _band_note(spectra)
        bad = not all(s.supported for s in spectra)
        _finish(fig, ax, own, lambda: st.header(ax, title, handles, bad))
    return fig


def plot_depth(spectra: list[Spectrum], ax=None, *, width: str = "double"):
    """Light lost against wavelength, one curve per eclipse or minimum, with 68% intervals."""
    spectra = _listed(spectra)
    return _single_spectra_panel(spectra, ax, width, _depth, _depth_title(spectra))


def plot_spectra(spectra: list[Spectrum], ax=None, *, width: str = "double"):
    """Calibrated spectra at several phases or dates, with 68% intervals.

    More than :data:`MANY` of them are drawn by :func:`plot_sequence`.
    """
    spectra = _listed(spectra)
    if len(spectra) > MANY and all(s.coordinate is not None for s in spectra):
        return plot_sequence(spectra, ax, width=width)
    title = "Calibrated spectra"
    if all(" minus " in s.label for s in spectra):
        title = "Difference of two spectra" if len(spectra) == 1 else "Differences of spectra"
    return _single_spectra_panel(spectra, ax, width, _calibrated, title)


MANY = 4  # spectra that can be told apart by colour alone


def _listed(spectra) -> list[Spectrum]:
    return [spectra] if isinstance(spectra, Spectrum) else list(spectra)


def plot_sequence(spectra: list[Spectrum], ax=None, *, width: str = "double"):
    """Many calibrated spectra, coloured by date or by phase."""
    if len(spectra) < 2:
        raise ValueError("A sequence needs at least two spectra.")
    own = ax is None
    spectra = sorted(spectra, key=lambda s: s.coordinate)
    folded = all(s.label.startswith("Phase") for s in spectra)
    dates = np.array([s.coordinate for s in spectra], float)
    dates = dates if folded else st.to_date(dates)
    shade = Normalize(0, 1) if folded else Normalize(dates[0], dates[-1])
    colors = st.CYCLIC if folded else st.ORDERED
    turn = np.floor(dates) if folded else 0.0  # every cycle has the same colours
    with st.style(_size(width)):
        fig, ax = _start(ax, width, 3.6)
        st.dress(ax)
        top = np.concatenate([s.value for s in spectra])
        factor, unit = st.scale_for(top, spectra[0].unit)
        for s, date in zip(spectra, dates - turn, strict=True):
            (line,) = ax.plot(
                s.wavelength, s.value * factor, color=colors(shade(date)), lw=1.0, alpha=0.9
            )
            st.hover(line, s.label)
        w = spectra[0].wavelength
        ax.set(xlim=(w.min(), w.max()), xlabel="Wavelength (nm)", ylabel=f"Flux ({unit})")
        ax.set_ylim(min(0, np.nanpercentile(top, 0.5) * factor), None)
        ax.xaxis.set_major_locator(st.ticks(7))
        cax = fig.add_axes([0.9, 0.2, 0.02, 0.6]) if own else None
        bar = fig.colorbar(ScalarMappable(shade, colors), cax=cax, ax=None if own else ax)
        bar.outline.set_visible(False)
        if folded:
            bar.set_label("Phase", color=st.INK2)
        else:
            bar.ax.yaxis.set_major_locator(AutoDateLocator(minticks=3, maxticks=7))
            bar.ax.yaxis.set_major_formatter(DateFormatter("%b %Y"))
        bar.ax.tick_params(length=0)
        title = f"Calibrated spectra through {'the cycle' if folded else 'time'}"
        bad = not all(s.supported for s in spectra)
        _finish(fig, ax, own, lambda: st.header(ax, title, unsupported=bad), right=0.95)
        if own:
            box = ax.get_position()
            inch = 1 / fig.get_figwidth()
            cax.set_position([box.x1 + 0.12 * inch, box.y0, 0.1 * inch, box.height])
    return fig


# ----------------------------------------------------------------------------- periodogram


def _envelope(x, y, n: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """Thin a long curve to its extremes, so no peak is lost and vector files stay small."""
    if len(x) <= 2 * n:
        return x, y
    edges = np.linspace(0, len(x), n + 1).astype(int)[:-1]
    low, high = np.minimum.reduceat(y, edges), np.maximum.reduceat(y, edges)
    return np.repeat(x[edges], 2), np.stack([low, high], axis=1).ravel()


def _period_text(frequency: float) -> str:
    period = 1 / frequency
    return f"P = {period:.6g} d" if period >= 0.1 else f"P = {period * 24:.5g} h"


def plot_periodogram(periodogram: Periodogram):
    """Power against frequency for any change, for colour alone, and for the sampling itself.

    The right column magnifies the best frequency of each kind of change.
    """
    p = periodogram
    rows = (
        ("Any change", p.total, st.INK, p.best_frequency),
        ("Change of colour alone", p.colour, st.BLUE, p.best_colour_frequency),
        ("Sampling window", p.window, st.MUTED, None),
    )
    step = np.median(np.diff(p.frequency))
    with st.style():
        fig = plt.figure(figsize=(7.2, 5.75))
        for i, (title, y, color, best) in enumerate(rows):
            bottom = 0.66 + 1.75 * (2 - i)
            ax = fig.add_axes([0.1, 0.1, 0.1, 0.1])
            _place(ax, 0.68, bottom, 4.35, 1.2)
            st.dress(ax)
            (line,) = ax.plot(*_envelope(p.frequency, y), color=color, lw=0.7)
            st.hover(line, title)
            ax.set(xlim=(p.frequency[0], p.frequency[-1]), ylim=(0, 1.18 * np.nanmax(y) or 1))
            ax.set_ylabel("Power (0–1)" if best is None else "Variance explained")
            ax.yaxis.set_major_locator(st.ticks(4))
            zoom = fig.add_axes([0.1, 0.1, 0.1, 0.1])
            _place(zoom, 5.55, bottom, 1.5, 1.2)
            st.dress(zoom)
            centre = best or 0.0
            near = np.abs(p.frequency - centre) < 60 * step
            if best is None:
                st.header(ax, title)
                zoom.remove()
                continue
            zoom.plot(p.frequency[near], y[near], color=color, lw=1.1)
            zoom.set(
                xlim=(max(centre - 60 * step, 0), centre + 60 * step),
                ylim=ax.get_ylim(),
            )
            zoom.tick_params(labelleft=False)
            zoom.xaxis.set_major_locator(st.ticks(2))
            zoom.ticklabel_format(axis="x", useOffset=False)
            text = _period_text(best)
            if i == 0:
                text += f", false-alarm probability {st.number(p.false_alarm)}"
            st.header(ax, f"{title}: {text}")
            st.header(zoom, "Around the peak")
            for a in (ax, zoom):
                a.plot(best, 0.95, "v", ms=5, color=st.ORANGE, transform=a.get_xaxis_transform())
            if i == 0:
                _aliases(ax, p)
        ax.set_xlabel("Frequency (1/day)")
        _credit(fig)
        w, h = fig.get_size_inches()
        fig.text(
            5.55 / w,
            (0.66 + 1.2) / h,
            "\n".join(_alias_lines(p)),
            va="top",
            size=7.5,
            color=st.INK2,
            linespacing=1.3,
        )
    return fig


def _aliases(ax, p: Periodogram) -> None:
    """Number the other frequencies to check, away from the marker of the best one."""
    lo, hi = ax.get_xlim()
    room, taken = 0.018 * (hi - lo), [p.best_frequency]
    for i, (frequency, _) in enumerate(p.aliases[:N_ALIASES]):
        if lo <= frequency <= hi:
            at = frequency
            while any(abs(at - t) < room for t in taken):
                at += 0.2 * room if frequency >= p.best_frequency else -0.2 * room
            taken.append(at)
            ax.annotate(
                str(i + 1),
                (at, 0.93),
                xycoords=("data", "axes fraction"),
                ha="center",
                size=7,
                color=st.INK2,
            )


N_ALIASES = 5


def _alias_lines(p: Periodogram) -> list[str]:
    lines = ["▼  best frequency"]
    if p.trend:
        lines += st.wrap("Less than two cycles seen. It may be a trend, not a period.", 1.5, 7.5)
    for i, (frequency, why) in enumerate(p.aliases[:N_ALIASES]):
        short = why.split(":")[0].split(", ")[0]
        likely = ", probably true" if "probably the true one" in why else ""
        first, *rest = st.wrap(f"{i + 1}  {_period_text(frequency)}: {short}{likely}", 1.5, 7.5)
        lines += [first, *(f"    {line}" for line in rest)]
    return lines


# --------------------------------------------------------------------------------- verdict


def _verdict(ax, verdict: Verdict) -> list:
    null = np.asarray(verdict.null_gains, float)
    null = null[np.isfinite(null)]
    values = np.r_[null, verdict.gain, 0.0]
    pad = 0.08 * np.ptp(values) or 0.1
    bins = np.linspace(values.min() - pad / 2, values.max() + pad / 2, 45)
    ax.set_xlim(values.min() - pad, values.max() + pad)
    counts, *_ = ax.hist(null, bins=bins, color=st.MUTED, rwidth=0.88)
    top = max(counts.max(initial=0), 1) * 1.3
    ax.set_ylim(0, top)
    color = st.BLUE if verdict.supported else st.INK
    ax.plot([verdict.gain] * 2, [0, 0.8 * top], color=color, lw=2)
    ax.plot(verdict.gain, 0.8 * top, "o", ms=7, color=color, mec=st.SURFACE, mew=1, clip_on=False)
    left = verdict.gain > np.mean(ax.get_xlim())
    ax.annotate(
        f"This star {st.signed(verdict.gain)}",
        (verdict.gain, 0.8 * top),
        (-7 if left else 7, 2),
        textcoords="offset points",
        ha="right" if left else "left",
        va="center",
        weight="bold",
        bbox={"fc": st.SURFACE, "ec": "none", "pad": 1},
    )
    ax.axvline(0, color=st.INK2, lw=1, ls=(0, (6, 4)), zorder=1)
    ax.yaxis.set_major_locator(st.ticks(4, integer=True))
    ax.set(xlabel="Held-out gain per sample (above 0: colour model predicts better)")
    ax.set_ylabel("Shuffled trials")
    note = f"{len(null)} trials with shuffled visits, p = {st.number(verdict.p_value)}"
    return [Patch(fc=st.MUTED, label=note)]


def plot_verdict(verdict: Verdict, ax=None, *, width: str = "double"):
    """The star's gain on held-out visits against the same test with shuffled visits."""
    own = ax is None
    with st.style(_size(width)):
        fig, ax = _start(ax, width, 2.7 if width == "single" else 3.0)
        st.dress(ax)
        handles = _verdict(ax, verdict)
        if width == "single":
            ax.set_xlabel("Held-out gain per sample")
            ax.xaxis.set_major_locator(st.ticks(4))
        _finish(
            fig,
            ax,
            own,
            lambda: st.header(ax, "Held-out test of colour change", handles, not verdict.supported),
        )
    return fig


# --------------------------------------------------------------------------------- quality


def plot_quality(report: QualityReport):
    """Quality sheet: brightness scales, residuals, misfit by detector row, and rejections."""
    table, bands = report.table, [b for b in ("bp", "rp") if b in report.residuals]
    lines = [line for note in report.warnings for line in textwrap.wrap(note, 110)]
    low = 0.13 * max(len(lines) - 1, 0)  # inches, room for the notes below the panels
    with st.style():
        fig = plt.figure(figsize=(7.2, 8.3 + low))
        ax = fig.add_axes([0.1, 0.1, 0.1, 0.1])
        _place(ax, 0.68, 6.35 + low, 6.38, 1.35)
        st.dress(ax)
        st.header(ax, "Brightness scale of each transit", _quality_scales(ax, table))
        for i, band in enumerate(bands):
            ax = fig.add_axes([0.1, 0.1, 0.1, 0.1])
            _place(ax, 0.68 + 3.03 * i, 3.6 + low, 2.7, 1.85)
            st.dress(ax, grid=None)
            mesh = _quality_residuals(ax, report, band)
            st.header(ax, f"{band.upper()} residuals, transits in time order")
            ax.set_ylabel("Transit" if i == 0 else "")
        cax = fig.add_axes([0.1, 0.1, 0.1, 0.1])
        _place(cax, 6.5, 3.6 + low, 0.1, 1.85)
        bar = fig.colorbar(mesh, cax=cax, extend="both", ticks=[-5, 0, 5])
        bar.outline.set_visible(False)
        bar.set_label("Residual (σ)", color=st.INK2)
        bar.ax.tick_params(color=st.AXIS, labelcolor=st.INK2, labelfontfamily=list(st.fonts()))
        ax = fig.add_axes([0.1, 0.1, 0.1, 0.1])
        _place(ax, 0.68, 0.72 + low, 2.7, 1.55)
        st.dress(ax)
        st.header(ax, "Misfit by detector row", _quality_rows(ax, table))
        ax = fig.add_axes([0.1, 0.1, 0.1, 0.1])
        _place(ax, 3.95, 0.72 + low, 3.05, 1.55)
        st.dress(ax, grid=None)
        _quality_reasons(ax, table)
        st.header(ax, "Transits rejected")
        _credit(fig)
        where = (0.68 / 7.2, 0.07 / (8.3 + low))
        fig.text(*where, "\n".join(lines), size=6.5, color=st.INK2, va="bottom", linespacing=1.4)
    return fig


def _gated(table) -> np.ndarray:
    return table["gate"].to_numpy() < 4


def _quality_scales(ax, table) -> list:
    scale = table["scale"].to_numpy(float)
    used = table["used"].to_numpy(bool)
    ax.set_ylim(_flux_limits(scale, used, None))
    handles = []
    for band, marker, size in (("rp", "s", 4.6), ("bp", "o", 3.2)):
        rows = (table["band"] == band).to_numpy()
        if not rows.any():
            continue
        x = st.to_date(table["time"].to_numpy(float)[rows])
        nothing = np.zeros(rows.sum())
        color = st.BAND_COLORS[band]
        _draw_points(ax, x, scale[rows], nothing, used[rows], color, marker, size, band.upper())
        handles.append(_key(band.upper(), color, marker, 4))
    if not used.all():
        handles.append(_key("Rejected", st.MUTED, "o", 4, mfc=st.SURFACE))
    st.date_axis(ax)
    ax.set(ylabel="Scale", xlabel="Date (barycentric)")
    ax.yaxis.set_major_locator(st.ticks(5))
    return handles


def _quality_residuals(ax, report: QualityReport, band: str):
    """Residual image. Samples that were not used stay blank."""
    rows = report.table[report.table["band"] == band]
    order = np.argsort(rows["time"].to_numpy(float))
    z = np.asarray(report.residuals[band], float)[order]
    n_rows, n_samples = z.shape
    ax.set_facecolor(st.AXIS)
    mesh = ax.pcolormesh(
        np.arange(n_samples + 1),
        np.arange(n_rows + 1),
        np.ma.masked_invalid(z),
        cmap=st.DIVERGING,
        vmin=-5,
        vmax=5,
        rasterized=True,
    )
    out = np.flatnonzero(~rows["used"].to_numpy(bool)[order])
    ax.plot(
        np.full(len(out), 1.015),
        out + 0.5,
        "<",
        ms=3.5,
        color=st.CRITICAL,
        transform=ax.get_yaxis_transform(),
        clip_on=False,
    )
    ax.set(xlabel="Sample (grey: not used)", ylim=(0, n_rows))
    ax.yaxis.set_major_locator(st.ticks(5, integer=True))
    return mesh


def _quality_rows(ax, table) -> list:
    """Misfit of each transit against detector row, with gated transits as triangles."""
    used, gated = table["used"].to_numpy(bool), _gated(table)
    chi2 = table["chi2"].to_numpy(float)
    rng = np.random.default_rng(0)
    handles = []
    for band, marker, side in (("bp", "o", -0.17), ("rp", "s", 0.17)):
        rows = (table["band"] == band).to_numpy() & used & (chi2 > 0)
        x = table["row"].to_numpy(float) + side + rng.uniform(-0.1, 0.1, len(table))
        color = st.BAND_COLORS[band]
        for mask, shape in ((rows & ~gated, marker), (rows & gated, "^")):
            ax.plot(x[mask], chi2[mask], shape, ms=3.4, color=color, mec=st.SURFACE, mew=0.4)
        for r in np.unique(table["row"].to_numpy()[rows]):
            middle = np.median(chi2[rows & (table["row"] == r).to_numpy()])
            ax.plot([r + side - 0.16, r + side + 0.16], [middle] * 2, color=st.INK, lw=1.4)
        handles.append(_key(band.upper(), color, marker, 4))
    if (gated & used).any():
        handles.append(_key("Gated", st.MUTED, "^", 4))
    handles.append(Line2D([], [], color=st.INK, lw=1.4, label="Median"))
    ax.set_yscale("log")
    lo, hi = ax.get_ylim()
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5) if hi < 100 * lo else (1,)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.set(xlabel="Detector row", ylabel="χ² per sample", xticks=range(1, 8), xlim=(0.5, 7.5))
    return handles


def _quality_reasons(ax, table) -> None:
    rejected = table[~table["used"].astype(bool)]
    reasons = rejected["reason"].map(_without_numbers)
    counts = rejected.groupby(reasons)["transit_id"].nunique().sort_values(ascending=False)[:5]
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    if counts.empty:
        ax.text(0, 0.9, "None were rejected.", color=st.INK2, transform=ax.transAxes)
        return
    y = np.arange(len(counts))
    ax.barh(y, counts.to_numpy(), height=0.22, color=st.MUTED)
    ax.set(ylim=(4.4, -0.6), xlim=(0, counts.max() * 1.15))
    for at, (reason, n) in zip(y, counts.items(), strict=True):
        lines = st.wrap(reason, 3.0, 8.5)
        text = lines[0] + (" ..." if len(lines) > 1 else "")
        ax.annotate(text, (0, at), (0, 7), textcoords="offset points", color=st.INK2)
        ax.annotate(str(n), (n, at), (4, 0), textcoords="offset points", va="center")


def _without_numbers(reason: str) -> str:
    """Drop the size of a misfit, so that transits rejected for one reason count together."""
    text = re.sub(r"^\d+% | by \d+%| \(misfit [^)]*\)", "", str(reason))
    return text[:1].upper() + text[1:]


# ------------------------------------------------------------------------------- dashboard


def _facts(info: dict, fit: RatioFit) -> str:
    """One line of whatever is known about the star."""

    def known(key):
        value = info.get(key)
        return isinstance(value, (int, float, np.number)) and np.isfinite(value)

    parts = []
    for key, text in (
        ("g_mag", "G = {:.2f}"),
        ("bp_rp", "BP − RP = {:.2f}"),
        ("period", "P = {:.6g} d"),
        ("distance", "{:,.0f} pc"),
    ):
        if known(key):
            parts.append(text.format(info[key]))
    visits = len(np.unique(visit_labels(fit.time[fit.used])))
    parts.append(f"{int(fit.used.sum())} of {len(fit.used)} transits used, in {visits} visits")
    return "  ·  ".join(parts)


def _headline(depth: list[Spectrum], verdict: Verdict) -> str:
    """What the depth spectrum shows, in one sentence."""
    if not verdict.supported:
        return st.UNSUPPORTED
    if not depth or not depth[0].unit.startswith("fraction"):
        return "The spectrum changes colour"
    s = max(depth, key=lambda s: np.nanmax(np.abs(s.value)))
    blue, red = (100 * np.interp(w, s.wavelength, s.value) for w in (450, 900))
    if "gained" in s.unit and max(blue, red) >= 100:
        blue, red = (f"{1 + x / 100:.2g} times" for x in (blue, red))
        return f"{st.minus(s.label)}: {blue} as bright at 450 nm, {red} at 900 nm"
    if "eclipse" not in s.label:
        change = "fainter" if (blue + red >= 0) != ("gained" in s.unit) else "brighter"
        return (
            f"{st.minus(s.label)}: {abs(blue):.0f}% {change} at 450 nm, {abs(red):.0f}% at 900 nm"
        )
    verb = "lost" if blue + red >= 0 else "gained"
    return (
        f"{st.minus(s.label)}: {abs(blue):.0f}% of light {verb} at 450 nm, "
        f"{abs(red):.0f}% at 900 nm"
    )


def verdict_line(verdict: Verdict) -> str:
    head = "Colour change supported" if verdict.supported else "No colour change supported"
    return (
        f"{head}: held-out gain {st.signed(verdict.gain)}, p = {st.number(verdict.p_value)}"
        f" from {len(verdict.null_gains)} shuffled trials"
    )


def _same_moment(a, b, timebasis) -> bool:
    if a is None or b is None:
        return False
    if timebasis.periodic:
        return abs((a - b + 0.5) % 1 - 0.5) < 0.02
    return abs(a - b) < 0.01 * np.ptp(timebasis.grid(50))


def _match_colors(depth, spectra, timebasis) -> tuple[list[str], list[str]]:
    """Give a spectrum the colour of the depth curve at the same phase."""
    first = st.state_colors(len(depth))
    second: list[str | None] = [
        next(
            (
                c
                for s, c in zip(depth, first, strict=True)
                if _same_moment(s.coordinate, x.coordinate, timebasis)
            ),
            None,
        )
        for x in spectra
    ]
    if len(depth) > 4 or len(spectra) > 4:
        return first, st.state_colors(len(spectra))
    free = [c for c in st.STATE_COLORS if c not in first and c not in second]
    free += [st.MUTED, st.INK2, st.AXIS, st.GRID]
    return first, [c or free.pop(0) for c in second]


def _mark_states(ax, spectra, colors, timebasis) -> None:
    """Triangles at the foot of the axes at the phases drawn in the spectrum panels."""
    seen = []
    for s, color in zip(spectra, colors, strict=True):
        if s.coordinate is None or color in seen:
            continue
        seen.append(color)
        ax.plot(
            _x(timebasis, s.coordinate),
            0.03,
            "^",
            ms=7,
            color=color,
            mec=st.SURFACE,
            mew=0.8,
            transform=ax.get_xaxis_transform(),
            zorder=6,
        )


def _page_header(fig, info, fit, depth, width, title_size=15.0) -> float:
    """Star, headline and verdict across the top. Returns the height used, in inches."""
    w, h = fig.get_size_inches()
    left, y = 0.7, 0.3
    v = fit.verdict
    lines = [
        (s, title_size, "bold", st.INK)
        for s in st.wrap(_headline(depth, v), width, title_size, "bold")
    ]
    names = [info.get("name"), f"Gaia DR4 {info.get('source_id') or fit.source_id}"]
    facts = "  ·  ".join([*filter(None, names), _facts(info, fit)])
    lines += [(s, 9.5, "normal", st.INK2) for s in st.wrap(facts, width, 9.5)]
    for i, (text, size, weight, color) in enumerate(lines):
        y += size * 1.25 / 72 if i else size / 72
        fig.text(left / w, 1 - y / h, text, size=size, weight=weight, color=color, va="baseline")
        y += 0.3 * size / 72
    y += 11 / 72
    mark, color = ("✓", st.GOOD) if v.supported else ("✕", st.CRITICAL)
    fig.text(left / w, 1 - y / h, mark, size=10, weight="bold", color=color, family="DejaVu Sans")
    notes = st.wrap(verdict_line(v) + ". " + " ".join(v.warnings), width - 0.2, 9)
    if len(notes) > 4:
        notes = [*notes[:3], notes[3] + " ..."]
    for text in notes:
        fig.text((left + 0.2) / w, 1 - y / h, text, size=9, color=st.INK)
        y += 13 / 72
    return y


def _level_headers(axes, headers, pair) -> float:
    """Draw two neighbouring headers with their titles at one height, which is returned."""
    heights = {k: st.header(axes[k], *headers[k]) for k in pair if k in headers}
    top = max(heights.values())
    for k, height in heights.items():
        title, handles, bad, strip = headers[k]
        st.header(axes[k], title, handles, bad, strip + 72 * (top - height))
    return top


def dashboard(
    fit: RatioFit,
    light_curve: LightCurve,
    depth: list[Spectrum],
    spectra: list[Spectrum],
    info: dict | None = None,
):
    """One page that tells the star's story.

    Left, sharing one phase or date axis: light curves, all change, and change of colour alone.
    Right: calibrated spectra, light lost against wavelength, and the test of the colour change.
    """
    basis, bad = fit.timebasis, not fit.verdict.supported
    depth_colors, spectrum_colors = _match_colors(depth, spectra, basis)
    lc_extra = 0.35 * max(len(light_curve.passbands) - 3, 0)
    left, wide, right_x, narrow = 0.7, 5.3, 7.5, 3.95
    with st.style(8.5):
        fig = plt.figure(figsize=(11.7, 9.0 + lc_extra))
        axes = {k: fig.add_axes([0.1, 0.1, 0.1, 0.1], label=k) for k in "abcdef"}
        bars = {k: fig.add_axes([0.1, 0.1, 0.1, 0.1], label=f"bar {k}") for k in "bc"}
        for k, ax in axes.items():
            _place(ax, left if k in "abc" else right_x, 1, wide if k in "abc" else narrow, 1)
            st.dress(ax, grid=None if k in "bc" else "y")
        a, d, e, f = (axes[k] for k in "adef")

        handles = _light_curve(a, light_curve, 4.4)
        _mark_states(a, [*depth, *spectra], [*depth_colors, *spectrum_colors], basis)
        if depth or spectra:
            shown = " and ".join(k for k, there in (("d", spectra), ("e", depth)) if there)
            handles.append(_key(f"Shown in {shown}", st.MUTED, "^", 6))
        headers = {"a": ("a   Synthetic light curves", handles, False, 0)}
        limits = None if basis.periodic else a.get_xlim()
        for k, quantity in (("b", "total"), ("c", "colour")):
            handles = _map(axes[k], fit, quantity, bars[k], limits)
            headers[k] = (f"{k}   {_MAP_TITLES[quantity]}", handles, bad and k == "c", 9)
        if spectra:
            handles = _calibrated(d, spectra, spectrum_colors, light_curve)
            handles.append(Line2D([], [], color=st.MUTED, lw=3, label="Passbands in a"))
            headers["d"] = ("d   Calibrated spectra", handles, bad, 0)
        if depth:
            handles = _depth(e, depth, depth_colors) + _band_note(depth)
            headers["e"] = (f"e   {_depth_title(depth)}", handles, bad, 0)
        headers["f"] = ("f   Held-out test of colour change", _verdict(f, fit.verdict), False, 0)
        for k in {"d", "e"} - set(headers):
            axes[k].set_visible(False)

        tops = [_level_headers(axes, headers, pair) for pair in ("ad", "be", "cf")]
        page = _page_header(fig, info or {}, fit, depth, 11.7 - left - 0.3)
        room = fig.get_figheight() - page - sum(tops) - 3 * 0.52 - 0.2 - lc_extra
        y = fig.get_figheight() - page
        for i, (p, q) in enumerate(("ad", "be", "cf")):
            height = room / 3 + (lc_extra if i == 0 else 0)
            y -= tops[i] + height
            _place(axes[p], left, y, wide, height)
            _place(axes[q], right_x, y, narrow, height)
            if p in bars:
                _place(bars[p], left + wide + 0.1, y, 0.1, height)
            y -= 0.52
        _credit(fig)
    return fig


__all__ = [
    "dashboard",
    "plot_depth",
    "plot_light_curve",
    "plot_map",
    "plot_periodogram",
    "plot_quality",
    "plot_sequence",
    "plot_spectra",
    "plot_verdict",
]
