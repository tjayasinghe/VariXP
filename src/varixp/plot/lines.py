"""Figure of one spectral line through time."""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from ..products.lines import LineCurve
from . import style as st
from .figures import (
    _coordinate,
    _credit,
    _draw_points,
    _dress_x,
    _flux_limits,
    _key,
    _limits,
    _place,
    _size,
    _x,
)

BINS = 10  # in phase, for the averages


def _averages(phase, value, error, limits) -> tuple[np.ndarray, ...]:
    """Weighted average in each bin of phase. An error is not smaller than the scatter allows."""
    index = np.floor((phase - limits[0]) / np.ptp(limits) * BINS).clip(0, BINS - 1)
    out = []
    for k in np.unique(index):
        x, y, s = (v[index == k] for v in (phase, value, error))
        if len(x) > 1:
            weight = 1 / s**2 / np.sum(1 / s**2)
            mean = weight @ y
            scatter = weight @ ((y - mean) / s) ** 2 * len(x) / (len(x) - 1)
            size = np.sqrt(np.sum((weight * s) ** 2) * max(scatter, 1.0))
            out.append((weight @ x, mean, size))
    return tuple(np.array(out).reshape(-1, 3).T)


def _panel(ax, curve: LineCurve, value, error, level, label: str, size: float) -> list:
    """One quantity against phase or date. Returns the legend entries."""
    basis = curve.timebasis
    coordinate = _coordinate(basis, curve.time)
    x, limits = _x(basis, coordinate), _limits(basis, coordinate)
    lo, hi = _flux_limits(value, curve.used, None)
    if level is not None:
        lo, hi = min(lo, level - 0.05 * (hi - lo)), max(hi, level + 0.05 * (hi - lo))
    ax.set_ylim(lo, hi)
    ax.axhline(0, color=st.AXIS, lw=0.8, zorder=1)
    handles = [_key("Transit", st.BLUE, "o", size)]
    phased = basis is not None and basis.periodic
    _draw_points(ax, x, value, error, curve.used, st.BLUE, "o", size, f"{curve.name}, {label}")
    if phased:
        keep = curve.used
        means = _averages(x[keep], value[keep], error[keep], limits)
        ax.errorbar(*means, fmt="D", ms=size, color=st.INK, elinewidth=1.2, zorder=5)
        handles.append(_key("Average", st.INK, "D", size))
    if (np.isfinite(value) & ~curve.used).any():
        handles.append(_key("Rejected transit", st.MUTED, "o", size, mfc=st.SURFACE))
    if level is not None:
        ax.axhline(level, color=st.INK2, lw=1.1, ls=(0, (4, 2)), zorder=2)
        handles.append(Line2D([], [], color=st.INK2, lw=1.1, ls=(0, (4, 2)), label="Steady"))
    _dress_x(ax, basis, limits)
    ax.yaxis.set_major_locator(st.ticks(5))
    ax.set_ylabel(label)
    return handles


def plot_line(curve: LineCurve, ax=None, *, width: str = "double"):
    """Width and flux of one line in every transit, by phase or by date.

    Emission is up. The dashed line is the width in the steady spectrum. With ``ax`` only the
    width is drawn. A transit beyond the axis is an arrow at its edge, and the first warning is
    printed below a full-width figure.
    """
    size = _size(width)
    dot = 3.4 if width == "single" else 4.2
    state = "changes" if curve.changes else "shows no measurable change"
    title = f"{curve.name} {state} against the continuum (p = {st.number(curve.p_value)})"
    with st.style(size):
        own = ax is None
        if own:
            fig = plt.figure(figsize=(st.WIDTHS[width], 4.6))
            ax, lower = fig.add_axes([0.2, 0.55, 0.7, 0.3]), fig.add_axes([0.2, 0.1, 0.7, 0.3])
        else:
            fig = ax.figure
        st.dress(ax)
        handles = _panel(
            ax, curve, curve.width, curve.width_error, curve.steady_width, "Line width (nm)", dot
        )
        if not own:
            st.header(ax, title, handles)
            return fig
        st.dress(lower)
        factor, unit = st.scale_for(curve.flux[curve.used], "W m-2")
        _panel(lower, curve, curve.flux * factor, curve.error * factor, None, f"Flux ({unit})", dot)
        ax.tick_params(labelbottom=False)
        ax.set_xlabel("")
        ax.xaxis.get_offset_text().set_visible(False)
        w, h = fig.get_size_inches()
        inside, bottom, gap = w - 0.88, 0.66, 0.16
        _place(ax, 0.68, h / 2, inside, h / 4)
        room = (h - bottom - gap - 0.1 - st.header(ax, title, handles)) / 2
        _place(lower, 0.68, bottom, inside, room)
        _place(ax, 0.68, bottom + room + gap, inside, room)
        _credit(fig)
        if curve.warnings and width == "double":
            note = textwrap.shorten("Note: " + " ".join(curve.warnings), 110, placeholder=" ...")
            fig.text(0.68 / w, 0.07 / h, note, size=6.5, color=st.INK2, va="bottom")
    return fig
