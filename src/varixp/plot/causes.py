"""Figure of the possible causes of a change."""

from __future__ import annotations

import numpy as np
from matplotlib.ticker import FuncFormatter

from ..sed.causes import Cause, Explanation
from . import style as st
from .figures import _credit, _notes, _place, _size, _start, _write_notes

COLOURS = {
    "temperature": st.RED,
    "dust": st.YELLOW,
    "hot light": st.VIOLET,
    "spots": st.AQUA,
    "size": st.BLUE,
    "line": st.MAGENTA,
}
RULED_OUT = (0, (3, 2))  # dashes
WIDE = 1.15  # room around the transits


def _look(cause: Cause) -> dict:
    """Solid for a possible cause, thin and dashed for one that is ruled out."""
    drawn = {"color": COLOURS[cause.name], "zorder": 3}
    return drawn | ({"lw": 2} if cause.possible else {"lw": 1.2, "ls": RULED_OUT})


def _limits(value: np.ndarray, error: np.ndarray) -> tuple[float, float]:
    """Limits in log scale that hold nearly all transits and the steady state."""
    good = np.isfinite(value) & (value > 0) & (error <= 5 * np.nanmedian(error))
    low, high = np.log(np.nanpercentile(value[good], [1, 99]))
    low, high = min(low, 0.0) - 0.01, max(high, 0.0) + 0.01
    middle, half = (low + high) / 2, WIDE * (high - low) / 2
    return float(np.exp(middle - half)), float(np.exp(middle + half))


def _tracks(ax, result: Explanation, dot: float) -> None:
    """Colour against brightness, with what each cause allows."""
    x, y, error = result.brightness, result.colour, result.colour_error
    ax.set(xscale="log", yscale="log")
    ax.set(xlim=_limits(x, np.zeros(len(x))), ylim=_limits(y, error))
    points = ax.errorbar(
        x, y, error, fmt="o", ms=dot, color=st.MUTED, elinewidth=0.6, alpha=0.7, zorder=2
    )  # fmt: skip
    st.hover(points.lines[0], "Transit")
    for cause in reversed(result.causes):
        if cause.track is not None:
            (line,) = ax.plot(*cause.track, **_look(cause))
            st.hover(line, cause.name.capitalize())
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(st.ticks(5))
        axis.set_minor_locator(st.ticks(5))
        axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.3g}"))
        axis.set_minor_formatter(FuncFormatter(lambda value, _: ""))
    ax.set(xlabel="Brightness in G, relative", ylabel="Blue over red light, relative")


def _ranks(ax, result: Explanation) -> None:
    """The share of the change that each cause predicts, and whether it is ruled out."""
    causes = result.causes
    ax.set(xlim=(0, 100), ylim=(len(causes) - 0.35, -1.35))
    if any(np.isfinite(c.share) for c in causes):
        ax.text(0, -0.95, "Share of the change of colour explained", color=st.INK2)
    for i, cause in enumerate(causes):
        known = np.isfinite(cause.share)
        share = 100 * np.clip(cause.share, 0, 1) if known else 0.0
        name = cause.name.capitalize()
        text = f"{name}  {share:.0f}%" if known else name
        bold = cause.possible and cause.tried
        ax.text(9, i - 0.17, text, va="bottom", weight="bold" if bold else "normal")
        ax.text(100, i - 0.17, result.state(cause), va="bottom", ha="right", color=st.INK2)
        ax.plot([0, 100], [i, i], color=st.GRID, lw=1.2, solid_capstyle="butt", zorder=1)
        if cause.track is not None:  # the same line as in the other panel
            ax.plot([0, 7], [i - 0.33] * 2, solid_capstyle="butt", **_look(cause))
        ax.plot([0, share], [i, i], color=COLOURS[cause.name], lw=2.5, solid_capstyle="butt")
    ax.axis("off")


def plot_causes(result: Explanation, ax=None, *, width: str = "double"):
    """How the colour follows the brightness, and what each possible cause predicts.

    The lines show causes that work alone. A change of size moves a star to the left or right, so
    transits beside the line of temperature are normal in a pulsating star. The list gives the
    share of the colour change that each cause predicts in visits that it has not seen. With
    ``ax`` only the first part is drawn.
    """
    own, wide = ax is None, width == "double"
    size = _size(width)
    dot = 2.6 if width == "single" else 3.2
    with st.style(size):
        if not own:
            st.dress(ax, None)
            _tracks(ax, result, dot)
            st.header(ax, result.headline)
            return ax.figure
        inside = st.WIDTHS[width] - 0.88
        lines, room = _notes(result.warnings, inside) if wide else ([], 0.0)
        table = 0.36 * (len(result.causes) + 0.7) + 0.1
        fig, ax = _start(None, width, (3.5 if wide else 3.6 + table) + room)
        ranks = fig.add_axes([0.6, 0.2, 0.3, 0.6])
        st.dress(ax, None)
        _tracks(ax, result, dot)
        _ranks(ranks, result)
        h = fig.get_size_inches()[1]
        left, bottom = 0.68, 0.66 + room
        _place(ax, left, bottom, inside, h / 2)
        top = st.header(ax, result.headline)  # as wide as the page
        height = h - bottom - top - 0.1
        if wide:
            _place(ax, left, bottom, 3.1, height)
            _place(ranks, left + 3.4, bottom + max(height - table, 0), inside - 3.4, table)
        else:
            _place(ax, left, bottom + table + 0.05, inside, height - table - 0.05)
            _place(ranks, left - 0.4, 0.2, inside + 0.4, table)
        _credit(fig)
        if lines:
            _write_notes(fig, lines, room + 0.08)
    return fig
