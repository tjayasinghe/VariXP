"""Figure of the changes of colour that would have been found in a star."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, NullLocator

from ..products.limits import LARGEST, SMALLEST, Sensitivity
from . import style as st
from .figures import _finish, _notes, _size, _start, _write_notes

SIZE_LABEL = "Change of colour, blue against red (%)"


def _plain(value, _=None) -> str:
    return f"{value:g}"


def _percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def _log_axis(axis, limits, subs=(1.0, 2.0, 5.0)) -> None:
    if limits[1] < 10 * limits[0] and len(subs) > 1:
        subs = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0)
    axis.set_major_locator(LogLocator(subs=subs))
    axis.set_minor_locator(NullLocator() if len(subs) > 1 else LogLocator(subs="auto"))
    axis.set_major_formatter(FuncFormatter(_plain))
    axis.set_minor_formatter(NullFormatter())


def _by_period(ax, result: Sensitivity) -> list:
    """The limit against period, over the smallest change found in each try."""
    ranges, top = result.by_period(), 100 * LARGEST
    edges = np.array([ranges[0].shortest, *(r.longest for r in ranges)])
    limit = np.array([min(100 * r.limit, top) for r in ranges])
    half = np.array([min(100 * r.half, top) for r in ranges])
    seen = np.isfinite(result.smallest)
    ax.set(xscale="log", yscale="log")
    ax.plot(
        result.period[seen], 100 * result.smallest[seen], ".", ms=2, color=st.MUTED, alpha=0.5,
        mec="none", zorder=1, rasterized=True,
    )  # fmt: skip
    low = 100 * np.quantile(result.smallest[seen], 0.002) / 1.3 if seen.any() else 100 * SMALLEST
    high = min(top, 1.6 * limit.max())
    ax.fill_between(edges, np.r_[limit, limit[-1]], high, step="post", color=st.BLUE, alpha=0.12)
    (line,) = ax.step(edges, np.r_[limit, limit[-1]], where="post", color=st.BLUE, lw=2)
    (middle,) = ax.step(edges, np.r_[half, half[-1]], where="post", color=st.INK, lw=1.2)
    st.hover(line, f"Limit, {_percent(result.level)} found")
    st.hover(middle, "Half found")
    ax.set(xlim=(edges[0], edges[-1]), ylim=(low, high))
    _log_axis(ax.xaxis, ax.get_xlim(), (1.0,))
    _log_axis(ax.yaxis, ax.get_ylim())
    ax.set(xlabel="Period of the change (d)", ylabel=SIZE_LABEL)
    return [
        Patch(fc=st.BLUE, alpha=0.3, label=f"At least {_percent(result.level)} found"),
        Line2D([], [], color=st.INK, lw=1.2, label="Half found"),
        Line2D([], [], color=st.MUTED, marker=".", ls="", label="Smallest found in one try"),
    ]


def _by_size(ax, result: Sensitivity) -> list:
    """The share of changes that is found, against their size."""
    found = np.sort(result.smallest[np.isfinite(result.smallest)])
    ax.set_xscale("log")
    low = 100 * (found[0] / 1.5 if len(found) else SMALLEST)
    high = min(100 * LARGEST, 200 * found[-1]) if len(found) else 100 * LARGEST
    size = np.r_[low, 100 * found, high]
    share = 100 * np.r_[0, np.arange(1, len(found) + 1), len(found)] / len(result.smallest)
    handles = []
    if np.isfinite(result.limit):
        limit, (start, stop) = 100 * result.limit, result.interval
        ax.axvspan(100 * start, min(100 * stop, high), color=st.BLUE, alpha=0.12, lw=0)
        ax.plot([limit] * 2, [0, 100 * result.level], color=st.INK2, lw=1.1, ls=(0, (4, 2)))
        name = f"{_percent(result.level)} found from {limit:.2g}%"
        handles = [
            Line2D([], [], color=st.INK2, lw=1.1, ls=(0, (4, 2)), label=name),
            Patch(fc=st.BLUE, alpha=0.12, label="Its 68% interval"),
        ]
    (line,) = ax.step(size, share, where="post", color=st.BLUE, lw=2)
    st.hover(line, "Changes found")
    ax.set(xlim=(low, high), ylim=(0, 104), xlabel=SIZE_LABEL, ylabel="Changes found (%)")
    ax.yaxis.set_major_locator(st.ticks(5))
    _log_axis(ax.xaxis, ax.get_xlim())
    return handles


def plot_sensitivity(result: Sensitivity, ax=None, *, width: str = "double"):
    """Which changes of colour would have been found in this star.

    Without a known pattern, the limit is drawn against the period of the change. Otherwise the
    figure shows the share of the changes that is found against their size.
    """
    own, wide = ax is None, width == "double"
    if result.changes:
        title = "The colour of this star seems to change, so there is no limit"
    elif np.isfinite(result.limit):
        title = f"A change of colour above {100 * result.limit:.2g}% would have been found"
    else:
        title = f"No size of change is found in {_percent(result.level)} of cases"
    with st.style(_size(width)):
        inside = st.WIDTHS[width] - 0.88
        lines, room = _notes(result.warnings, inside) if own and wide else ([], 0.0)
        fig, ax = _start(ax, width, (3.4 if wide else 3.0) + room)
        st.dress(ax)
        handles = _by_period(ax, result) if result.by_period() else _by_size(ax, result)
        _finish(fig, ax, own, lambda: st.header(ax, title, handles), bottom=0.66 + room)
        if lines:
            _write_notes(fig, lines, room + 0.08)
    return fig
