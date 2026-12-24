"""Animations of the calibrated spectrum through a cycle, or through real time."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

import matplotlib.dates as mdates
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image, ImageColor
from scipy.spatial import cKDTree

from ..core import LightCurve, RatioFit, Spectrum
from . import figures as fg
from . import style as st

SIZE = (9.6, 5.6)  # inches, at 100 dpi


class NothingToShow(ValueError):
    """No transit falls into the pattern of change."""


def animate_orbit(
    fit: RatioFit,
    light_curve: LightCurve,
    steady_flux: Spectrum,
    path,
    *,
    frames: int = 72,
    fps: int = 12,
    title: str | None = None,
) -> Path:
    """Calibrated spectrum through one cycle, beside a phase cursor on the light curves.

    The suffix sets the format. GIF always works. MP4 needs ``pip install "varixp[video]"``.
    The spectrum is dotted at phases that no transit has covered. ``title`` replaces the Gaia
    number at the top.
    """
    if not fit.timebasis.periodic:
        raise ValueError("This fit is not periodic. Use animate_timelapse.")
    lo, hi = fg._limits(fit.timebasis, [])
    moments = np.linspace(lo, hi, frames, endpoint=False)
    return _animate(fit, light_curve, steady_flux, path, moments, fps, title=title)


def animate_timelapse(
    fit: RatioFit,
    light_curve: LightCurve,
    steady_flux: Spectrum,
    path,
    *,
    frames: int = 96,
    fps: int = 12,
    local: list[Spectrum] | None = None,
    title: str | None = None,
) -> Path:
    """Calibrated spectrum through real calendar dates, at a steady rate.

    Covers the whole pattern of change, within the dates that Gaia observed. The suffix sets the
    format. GIF always works. MP4 needs ``pip install "varixp[video]"``.

    With ``local`` spectra, the film shows those, interpolated in time, in place of the smooth
    model. Use them when bands or lines change. ``title`` replaces the Gaia number at the top.
    """
    if fit.timebasis.periodic:
        raise ValueError("This fit is periodic. Use animate_orbit.")
    grid, seen = fit.timebasis.grid(200), fit.timebasis.coordinate(fit.time)
    lo, hi = max(grid.min(), seen.min()), min(grid.max(), seen.max())
    if lo >= hi:
        raise NothingToShow("No transits were taken during this pattern of change.")
    if local:
        dates = [s.coordinate for s in local]
        lo, hi = max(lo, min(dates)), min(hi, max(dates))
    moments = np.linspace(lo, hi, frames)
    return _animate(fit, light_curve, steady_flux, path, moments, fps, local, title)


def _animate(fit, light_curve, steady_flux, path, moments, fps, local=None, title=None) -> Path:
    path = Path(path)
    suffix = path.suffix.lower()
    if len(moments) < 2 or not fps > 0:
        raise ValueError("An animation needs at least 2 frames, and fps above zero.")
    if suffix not in (".gif", ".mp4"):
        raise ValueError(
            f"Cannot write {path.suffix or 'a file without suffix'}. Use .gif or .mp4."
        )
    if suffix == ".mp4" and find_spec("imageio_ffmpeg") is None:
        raise ImportError(
            'MP4 needs one small extra package: pip install "varixp[video]". GIF works without it.'
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with st.style(9):
        scene = _Scene(fit, light_curve, steady_flux, moments, local, title)
        images = map(scene.frame, range(len(moments)))
        (_write_gif if suffix == ".gif" else _write_mp4)(path, images, fps)
    return path


def _write_gif(path: Path, images, fps: int) -> None:
    """One palette for all frames, with exact house colours and no dithering: small and steady."""
    frames = [Image.fromarray(image) for image in images]
    sample = Image.new("RGB", (SIZE_PX[0], 2 * SIZE_PX[1]))
    sample.paste(frames[0], (0, 0))
    sample.paste(frames[len(frames) // 2], (0, SIZE_PX[1]))
    exact = np.array([ImageColor.getrgb(c) for c in st.DARK], np.uint8)
    mixed = sample.quantize(256 - len(exact), dither=Image.Dither.NONE).getpalette()
    palette = np.concatenate([exact, np.array(mixed, np.uint8).reshape(-1, 3)])[:256]
    nearest = _nearest_colours(palette, len(exact))
    first, *rest = [_indexed(np.asarray(f), nearest, palette) for f in frames]
    first.save(path, save_all=True, append_images=rest, duration=round(1000 / fps), loop=0)


def _nearest_colours(palette: np.ndarray, n_exact: int) -> np.ndarray:
    """Palette entry for each colour, in steps of 4. The first ``n_exact`` entries map exactly."""
    level = np.arange(64) * 4.0 + 2
    grid = np.stack(np.meshgrid(level, level, level, indexing="ij"), axis=-1).reshape(-1, 3)
    table = cKDTree(palette.astype(float)).query(grid)[1].reshape(64, 64, 64).astype(np.uint8)
    for i, color in enumerate(palette[:n_exact] >> 2):
        table[tuple(color)] = i
    return table


def _indexed(image: np.ndarray, nearest: np.ndarray, palette: np.ndarray) -> Image.Image:
    r, g, b = np.moveaxis(image >> 2, -1, 0)
    out = Image.fromarray(nearest[r, g, b])
    out.putpalette(palette.ravel().tolist())
    return out


def _write_mp4(path: Path, images, fps: int) -> None:
    import imageio_ffmpeg

    writer = imageio_ffmpeg.write_frames(str(path), SIZE_PX, fps=fps, quality=8, macro_block_size=2)
    writer.send(None)
    for image in images:
        writer.send(image.tobytes())
    writer.close()


SIZE_PX = (round(SIZE[0] * 100), round(SIZE[1] * 100))


class _Scene:
    """A figure whose moving parts are redrawn for each moment."""

    def __init__(self, fit, light_curve, steady_flux, moments, local=None, title=None):
        self.fit, self.moments, basis = fit, moments, fit.timebasis
        self.wavelength = w = steady_flux.wavelength
        self.factor, unit = st.scale_for(steady_flux.value, steady_flux.unit)
        times = basis.time_of(moments)
        reference, ratio = fit.reference_ratio(w), fit.ratio(w, times)
        self.flux = self.factor * steady_flux.value * ratio  # at each moment
        self.level = self.factor * steady_flux.value * reference  # in the reference state
        self.relative = ratio / reference - 1
        self.interval = np.percentile(fit.ratio_draws(w, times), [16, 84], axis=0) / reference - 1
        self.against = "average of the film" if local else "reference state"
        if local:
            self._follow(local, moments)
        self.x = fg._x(basis, moments)

        self.figure = Figure(figsize=SIZE, dpi=100)
        FigureCanvasAgg(self.figure)
        a, b, c, d = (self.figure.add_axes([0.1, 0.1, 0.1, 0.1], label=k) for k in "abcd")
        bar = self.figure.add_axes([0.1, 0.1, 0.1, 0.1], label="bar")
        for ax, box, grid in (
            (a, (0.72, 2.2, 4.1, 1.9), "y"),
            (b, (0.72, 0.62, 4.1, 1.0), "y"),
            (c, (5.6, 2.2, 3.0, 1.9), "y"),
            (d, (5.6, 0.62, 3.0, 1.0), None),
            (bar, (8.68, 0.62, 0.08, 1.0), None),
        ):
            fg._place(ax, *box)
            st.dress(ax, grid)
        headers = {
            "a": self._spectrum_panel(a, unit, light_curve),
            "c": self._light_curve_panel(c, light_curve),
        }
        top = fg._level_headers({"a": a, "c": c}, headers, "ac")
        for ax, left, width in ((a, 0.72, 4.1), (c, 5.6, 3.0)):
            fg._place(ax, left, 2.2, width, SIZE[1] - 0.62 - top - 2.2)
        self._change_panel(b)
        fg._map(d, fit, "total", bar, None if basis.periodic else c.get_xlim())
        if local:
            bar.set_ylabel("Change from usual (%)")
        self.cursors = [ax.axvline(self.x[0], color=st.INK, lw=1.2, zorder=5) for ax in (c, d)]
        self._text(title or f"Gaia DR4 {fit.source_id}")
        moving = [self.line, self.change, *self.cursors, self.clock]
        for artist in moving:
            artist.set_animated(True)
        self.figure.canvas.draw()
        self.background = self.figure.canvas.copy_from_bbox(self.figure.bbox)

    def _follow(self, local, moments) -> None:
        """Use local spectra, interpolated in time, and compare them with their average."""
        local = sorted(local, key=lambda s: s.coordinate)
        dates = [s.coordinate for s in local]

        def film(values):
            return np.array([np.interp(moments, dates, column) for column in np.array(values).T]).T

        self.flux = self.factor * film([s.value for s in local])
        self.level = self.flux.mean(axis=0)
        lit = np.where(self.level > 0.03 * self.level.max(), self.level, np.nan)
        limits = [film([getattr(s, end) for s in local]) for end in ("low", "high")]
        self.relative = self.flux / lit - 1
        self.interval = self.factor * np.array(limits) / lit - 1

    def _spectrum_panel(self, ax, unit, light_curve) -> tuple:
        top = max(self.flux.max(), self.level.max())
        ax.plot(self.wavelength, self.level, color=st.MUTED, lw=1.4)
        (self.line,) = ax.plot([], [], color=st.INK, lw=2)
        ax.set(xlim=(self.wavelength[0], self.wavelength[-1]), ylim=(0, 1.1 * top))
        ax.set(ylabel=f"Flux ({unit})")
        ax.tick_params(labelbottom=False)
        fg._passband_bars(ax, light_curve)
        handles = [
            Line2D([], [], color=st.INK, lw=2, label="Now (dotted: no transits used)"),
            Line2D([], [], color=st.MUTED, lw=1.4, label=self.against.capitalize()),
        ]
        self.spectrum_axes = ax
        return "Calibrated spectrum", handles, not self.fit.verdict.supported, 0

    def _change_panel(self, ax) -> None:
        percent = 100 * self.interval[np.isfinite(self.interval)]
        lo, hi = min(percent.min(), 0), max(percent.max(), 0)
        pad = 0.08 * (hi - lo)
        (self.change,) = ax.plot([], [], color=st.INK, lw=2)
        ax.axhline(0, color=st.MUTED, lw=1.4)
        ax.set(xlim=self.spectrum_axes.get_xlim(), ylim=(lo - pad, hi + pad))
        ax.set(xlabel="Wavelength (nm)", ylabel="Change (%)")
        ax.yaxis.set_major_locator(st.ticks(4))
        self.change_axes = ax
        st.header(
            ax,
            f"Change from the {self.against}",
            [Patch(fc=st.MUTED, alpha=0.4, label="68% interval")],
        )

    def _light_curve_panel(self, ax, light_curve) -> tuple:
        handles = fg._light_curve(ax, light_curve, 4.0, model_key=False)
        ax.set_xlabel("")
        basis, used = light_curve.timebasis or self.fit.timebasis, self.fit.used
        observed = fg._x(basis, basis.coordinate(self.fit.time))[used]
        gaps = fg._gaps(observed, ax.get_xlim(), basis.periodic)
        self.uncovered = fg._in_gap(self.x, gaps)
        return "Synthetic light curves", handles, False, 0

    def _text(self, name: str) -> None:
        w, h = SIZE
        self.figure.text(0.72 / w, 1 - 0.4 / h, name, size=14, weight="bold")
        self.clock = self.figure.text(
            1 - 0.62 / w, 1 - 0.4 / h, "", size=14, weight="bold", ha="right"
        )
        fg._credit(self.figure)

    def _clock(self, i: int) -> str:
        if self.fit.timebasis.periodic:
            return f"{self.fit.timebasis.coordinate_label} {self.moments[i]:.2f}".replace("-", "−")
        return mdates.num2date(self.x[i]).strftime("%d %b %Y")

    def frame(self, i: int) -> np.ndarray:
        """RGB image of moment ``i``."""
        canvas, w = self.figure.canvas, self.wavelength
        flux, reference = self.flux[i], self.level
        dash = (0, (1, 1.6)) if self.uncovered[i] else "-"
        self.line.set(xdata=w, ydata=flux, linestyle=dash)
        self.change.set(xdata=w, ydata=100 * self.relative[i], linestyle=dash)
        for cursor in self.cursors:
            cursor.set_xdata([self.x[i]] * 2)
        self.clock.set_text(self._clock(i))
        color = st.BLUE if flux.mean() < reference.mean() else st.RED
        low, high = 100 * self.interval[:, i]
        areas = [
            self.spectrum_axes.fill_between(w, flux, reference, color=color, alpha=0.18, lw=0),
            self.change_axes.fill_between(w, low, high, color=st.MUTED, alpha=0.4, lw=0),
        ]
        canvas.restore_region(self.background)
        for artist in (*areas, self.line, self.change, *self.cursors, self.clock):
            self.figure.draw_artist(artist)
        for area in areas:
            area.remove()
        return np.asarray(canvas.buffer_rgba())[..., :3].copy()
