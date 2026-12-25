"""Figure of the scores of many stars."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from ..screens import Screen
from . import style as st
from .figures import _finish, _notes, _size, _start, _write_notes

N_LABELS = 5  # candidates that are named by Gaia's class, where there is room
LABEL_SIZE = 7
FEWEST_RANGE = 1.0  # mag, the narrowest span of the axis


def _one_in(score: float) -> str:
    """How many constant stars it takes for one with this score, in words."""
    share = 10**-score
    if share > 0.5:
        return f"{100 * share:.0f}% of constant stars"
    n = 1 / share
    digits = 10 ** max(int(np.log10(n)) - 1, 0)
    n = round(n / digits) * digits
    return f"1 in {n if n < 10000 else format(n, ',').replace(',', ' ')} constant stars"


def _name(ax, stars, others) -> None:
    """Write Gaia's class beside each star, on a side where it covers no other marker."""
    inch = ax.figure.dpi
    dots = ax.transData.transform(others[["g_mag", "score"]].to_numpy(float)) / inch
    right_edge = ax.get_window_extent().x1 / inch
    for _, star in stars[stars["class"] != ""].iterrows():
        text = star["class"].split("|")[0]
        x, y = ax.transData.transform((star["g_mag"], star["score"])) / inch
        long = st.text_width(text, LABEL_SIZE)
        for side, up in ((1, 0.04), (-1, 0.04), (1, -0.13), (-1, -0.13)):
            left = x + 0.07 if side > 0 else x - 0.07 - long
            across = (dots[:, 0] > left - 0.05) & (dots[:, 0] < left + long + 0.05)
            covered = across & (np.abs(dots[:, 1] - (y + up + 0.05)) < 0.11)
            covered &= np.hypot(dots[:, 0] - x, dots[:, 1] - y) > 1e-6
            if left + long < right_edge and not covered.any():
                ax.annotate(
                    text, (star["g_mag"], star["score"]), (72 * (left - x), 72 * up),
                    textcoords="offset points", size=LABEL_SIZE, color=st.INK2, zorder=5,
                )  # fmt: skip
                break


def plot_screen(result: Screen, ax=None, *, width: str = "double"):
    """The score of every star against its brightness.

    Candidates are filled. Stars whose change can come from the light of another star are open. The
    best candidates carry Gaia's class of variable star, if it gives one and there is room.
    """
    own, wide = ax is None, width == "double"
    judged = result.table[result.table["score"].notna()]
    found = result.candidates
    near = result.above.drop(found.index)
    rest = judged[judged["score"] < result.limit]
    title = f"{len(found)} of {len(judged)} stars probably change colour"
    with st.style(_size(width)):
        inside = st.WIDTHS[width] - 0.88
        lines, room = _notes(result.warnings, inside) if own and wide else ([], 0.0)
        fig, ax = _start(ax, width, (3.8 if wide else 3.0) + room)
        st.dress(ax)
        (dots,) = ax.plot(
            rest["g_mag"], rest["score"], ".", ms=3.5, color=st.MUTED, mec="none", alpha=0.7,
            zorder=1, rasterized=len(rest) > 5000,
        )  # fmt: skip
        ax.axhline(result.limit, color=st.INK2, lw=1.1, ls=(0, (4, 2)), zorder=2)
        (open_,) = ax.plot(
            near["g_mag"], near["score"], "o", ms=4.5, mfc="none", mec=st.ORANGE, mew=1.1, zorder=3
        )
        (full,) = ax.plot(
            found["g_mag"], found["score"], "o", ms=6, color=st.BLUE, mec=st.SURFACE, mew=0.8,
            zorder=4,
        )  # fmt: skip
        for artist, name in (
            (dots, "Score"),
            (open_, "Light of another star"),
            (full, "Candidate"),
        ):
            st.hover(artist, name)
        ax.set(xlabel="G (mag)", ylabel="Score")
        if len(judged):
            low, high = judged["g_mag"].min(), judged["g_mag"].max()
            extra = max(FEWEST_RANGE - (high - low), 0) / 2 + 0.03 * (high - low)
            ax.set_xlim(low - extra, high + extra)
            ax.set_ylim(0, 1.08 * max(judged["score"].max(), 1.3 * result.limit))
        ax.xaxis.set_major_locator(st.ticks(7))
        ax.yaxis.set_major_locator(st.ticks(6))
        handles = [
            Line2D([], [], color=st.BLUE, marker="o", ms=6, mec="none", ls="", label="Candidates"),
            Line2D(
                [], [], color=st.ORANGE, marker="o", ms=4.5, mfc="none", mew=1.1, ls="",
                label="Light of another star",
            ),
            Line2D([], [], color=st.MUTED, marker=".", ls="", label="Below the limit"),
            Line2D(
                [], [], color=st.INK2, lw=1.1, ls=(0, (4, 2)), label=_one_in(result.limit),
            ),
        ]  # fmt: skip
        handles = [handles[0], *([handles[1]] if len(near) else []), *handles[2:]]
        _finish(fig, ax, own, lambda: st.header(ax, title, handles), bottom=0.66 + room)
        if wide:
            _name(ax, found.head(N_LABELS), result.above)
        if lines:
            _write_notes(fig, lines, room + 0.08)
    return fig
