"""Colours, fonts, units and header layout shared by every VariXP figure."""

from __future__ import annotations

import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation

SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS, MUTED = "#e7e7e7", "#c2c2c2", "#9c9c9c"
CONTOUR = "#202020"  # on maps, which look the same in dark mode
GOOD, CRITICAL = "#0aac23", "#dc3c3d"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"

# Checked for colour-vision deficiency: up to three hues in any combination, more as neighbours.
PASSBAND_COLORS = {
    1: (BLUE,),
    2: (BLUE, ORANGE),
    3: (BLUE, AQUA, ORANGE),
    4: (BLUE, AQUA, YELLOW, RED),
    5: (BLUE, AQUA, YELLOW, VIOLET, RED),
    6: (BLUE, AQUA, YELLOW, MAGENTA, VIOLET, RED),
}
PASSBAND_MARKERS = ("o", "s", "D", "o", "s", "D")
BAND_COLORS = {"bp": BLUE, "rp": ORANGE}
STATE_COLORS = (INK, VIOLET, MAGENTA, GREEN)

DARK = {
    SURFACE: "#191919",
    INK: "#efefef",
    INK2: "#9c9c9c",
    GRID: "#303030",
    AXIS: "#474747",
    MUTED: "#808080",
    GOOD: "#0aac23",
    CRITICAL: "#eb6263",
    BLUE: "#338ced",
    ORANGE: "#e76624",
    AQUA: "#00a888",
    YELLOW: "#d28e05",
    MAGENTA: "#e24d8b",
    GREEN: "#0aac23",
    VIOLET: "#9887ef",
    RED: "#eb6263",
}

BLUES = ("#efefef", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
REDS = ("#efefef", "#fbd3d0", "#f6aba8", "#f08482", "#ec4647", "#c93233", "#a02324", "#761516")
DIVERGING = LinearSegmentedColormap.from_list("varixp_diverging", (*BLUES[:0:-1], *REDS))
ORDERED = LinearSegmentedColormap.from_list("varixp_ordered", BLUES[3:])

CREDIT = "Data: ESA/Gaia/DPAC"
UNSUPPORTED = "Colour change not supported by the data"
WIDTHS = {"single": 3.5, "double": 7.2}
_FAMILIES = ("Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "Noto Sans")
_GAIA_EPOCH = mdates.date2num(np.datetime64("2010-01-01"))
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


@lru_cache
def fonts() -> tuple[str, ...]:
    """Installed fonts, best first. DejaVu Sans ships with matplotlib, so it always works."""
    installed = {f.name for f in fontManager.ttflist}
    return (*[f for f in _FAMILIES if f in installed][:1], "DejaVu Sans")


@contextmanager
def style(size: float = 8.5):
    """VariXP look for everything drawn inside the block. Global settings are restored after."""
    settings = {
        "font.family": list(fonts()),
        "font.size": size,
        "text.color": INK,
        "axes.edgecolor": AXIS,
        "axes.labelcolor": INK2,
        "axes.labelsize": size,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "figure.dpi": 100,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": None,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "hatch.linewidth": 0.5,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "path",
    }
    base = {k: v for k, v in mpl.rcParamsDefault.items() if k.split(".")[0] in _STYLED}
    with mpl.rc_context({**base, **settings}):
        yield


_STYLED = {"axes", "font", "grid", "hatch", "legend", "lines", "patch", "text", "xtick", "ytick"}


def dress(ax, grid: str | None = "y") -> None:
    """Fix ticks and grid on the axes, so they keep this look when drawn later."""
    size = mpl.rcParams["font.size"]
    ax.tick_params(
        which="both",
        color=AXIS,
        labelcolor=INK2,
        labelsize=size,
        labelfontfamily=list(fonts()),
        width=0.8,
        length=3,
        direction="out",
        top=False,
        right=False,
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set(color=AXIS, linewidth=0.8)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.7, ls="-")


def passband_colors(windows) -> list[str]:
    """One colour per passband, from the bluest to the reddest."""
    n = len(windows)
    if n not in PASSBAND_COLORS:
        raise ValueError(f"Can show 1 to 6 passbands at once, not {n}.")
    rank = np.argsort(np.argsort([sum(w) for w in windows], kind="stable"))
    return [PASSBAND_COLORS[n][i] for i in rank]


def state_colors(n: int) -> list[str]:
    """Colours for ``n`` spectra: distinct hues up to four, then one ordered ramp."""
    if n <= len(STATE_COLORS):
        return list(STATE_COLORS[:n])
    return [mpl.colors.to_hex(ORDERED(x)) for x in np.linspace(0, 1, n)]


# ------------------------------------------------------------------------------ units, time


def pretty_unit(unit: str) -> str:
    """``W m-2 nm-1`` becomes ``W m⁻² nm⁻¹``."""
    return re.sub(
        r"(?<=[A-Za-z])\^?(-?\d+)", lambda m: m.group(1).translate(_SUPERSCRIPT), unit
    ).replace("**", "")


def scale_for(values, unit: str) -> tuple[float, str]:
    """Factor and axis unit that give readable tick labels."""
    if unit == "fraction":
        return 100.0, "%"
    top = np.nanmax(np.abs(values)) if np.isfinite(values).any() else 0
    if unit == "relative" or top == 0 or 1e-2 <= top < 1e4:
        return 1.0, pretty_unit(unit)
    power = int(np.floor(np.log10(top)))
    return 10.0**-power, f"10{str(power).translate(_SUPERSCRIPT)} {pretty_unit(unit)}"


def to_date(time):
    """Gaia days since 2010-01-01 to matplotlib dates. The one-minute TCB offset is ignored."""
    return np.asarray(time, float) + _GAIA_EPOCH


def ticks(n: int, **options) -> MaxNLocator:
    """At most ``n`` intervals at round numbers."""
    return MaxNLocator(n, steps=[1, 2, 5, 10], **options)


def number(value: float) -> str:
    """Two significant digits, with a power of ten when the value is very small."""
    if value == 0 or abs(value) >= 1e-3:
        return f"{value:.2g}"
    mantissa, power = f"{value:.0e}".split("e")
    return f"{mantissa} × 10{str(int(power)).translate(_SUPERSCRIPT)}"


def signed(value: float) -> str:
    """Three decimals with a sign, unless it rounds to zero."""
    return "0.000" if abs(value) < 5e-4 else f"{value:+.3f}".replace("-", "−")


def minus(text: str) -> str:
    """Use a true minus sign in front of numbers."""
    return re.sub(r"(?<!\S)-(?=\d)", "−", text)


def date_axis(ax) -> None:
    locator = mdates.AutoDateLocator(minticks=3, maxticks=7)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.xaxis.get_offset_text().set(color=INK2, size=mpl.rcParams["font.size"])


# ---------------------------------------------------------------------------- header layout


@lru_cache(maxsize=4096)
def text_width(text: str, size: float, weight: str = "normal") -> float:
    """Width in inches, without needing a renderer."""
    if not text.strip():
        return 0.0
    prop = FontProperties(family=fonts()[0], weight=weight)
    return float(np.ptp(TextPath((0, 0), text, size=size, prop=prop).vertices[:, 0])) / 72


def wrap(text: str, width: float, size: float, weight: str = "normal") -> list[str]:
    """Break text into lines no wider than ``width`` inches."""
    first, *rest = text.strip().split(" ")
    lines = [first]
    for word in rest:
        trial = f"{lines[-1]} {word}"
        if text_width(trial, size, weight) > width:
            lines.append(word)
        else:
            lines[-1] = trial
    return [line.strip() for line in lines if line.strip()]


def axes_width(ax) -> float:
    return ax.get_position().width * ax.figure.get_figure(root=True).get_figwidth()


def _legend_columns(labels: list[str], width: float, size: float) -> int:
    key = 3.2 * size / 72
    for n in range(len(labels), 1, -1):
        columns = [labels[i::n] for i in range(n)]
        if sum(key + max(text_width(s, size) for s in c) for c in columns) <= width:
            return n
    return 1


def header(ax, title: str, handles=(), unsupported: bool = False, strip: float = 0.0) -> float:
    """Stack legend, warning and title above the axes. Returns the height used, in inches.

    ``strip`` reserves points directly above the axes, for transit marks. Everything is wrapped
    to the axes width, so nothing collides with a neighbouring panel. A second call replaces the
    first.
    """
    for artist in getattr(ax, "_varixp_header", ()):
        artist.remove()
    drawn = ax._varixp_header = []
    size, width, y = mpl.rcParams["font.size"], axes_width(ax), 5.0 + strip
    if handles:
        n = _legend_columns([h.get_label() for h in handles], width, size)
        rows = int(np.ceil(len(handles) / n))
        by_row = [h for c in range(n) for h in handles[c::n]]  # legends fill by column
        offset = ScaledTranslation(0, y / 72, ax.figure.dpi_scale_trans)
        legend = ax.legend(
            handles=by_row,
            loc="lower left",
            bbox_to_anchor=(0, 1),
            bbox_transform=ax.transAxes + offset,
            ncols=n,
            fontsize=size,
            labelcolor=INK2,
            borderpad=0,
            borderaxespad=0,
            handlelength=1.5,
            handletextpad=0.5,
            columnspacing=1.2,
            labelspacing=0.3,
        )
        drawn.append(legend)
        y += rows * 1.3 * size + 6
    if unsupported:
        lines = wrap(UNSUPPORTED, width - 0.1, size, "bold")
        label = ax.annotate(
            "\n".join(lines),
            (0, 1),
            (3, y + 3),
            xycoords="axes fraction",
            textcoords="offset points",
            va="bottom",
            size=size,
            weight="bold",
            color=CRITICAL,
            bbox={"boxstyle": "square,pad=0.25", "fc": SURFACE, "ec": CRITICAL, "lw": 0.8},
            annotation_clip=False,
        )
        label.set_gid("unsupported")
        drawn.append(label)
        y += len(lines) * 1.35 * size + 8
    lines = wrap(title, width, size + 1, "bold")
    heading = ax.annotate(
        "\n".join(lines),
        (0, 1),
        (0, y),
        xycoords="axes fraction",
        textcoords="offset points",
        va="bottom",
        size=size + 1,
        weight="bold",
        annotation_clip=False,
    )
    drawn.append(heading)
    return (y + len(lines) * 1.35 * (size + 1)) / 72


def hover(artist, label: str, data=None) -> None:
    """Let the HTML report read values off this artist, or off ``data`` if given."""
    artist._varixp_hover = label
    artist._varixp_data = data


def save(fig, path) -> Path:
    """Write the figure in the format of the suffix: vector PDF or SVG, or PNG at 300 dpi."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with style():
        fig.savefig(path, dpi=300)
    return path
