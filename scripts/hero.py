"""Draw the animation at the top of the README, for light and for dark pages.

    python scripts/hero.py

Uses only the sample data that come with VariXP, so it needs no download. The colour under the
spectrum is roughly the colour of that light. It fades beyond 700 nm, where the eye sees nothing.
"""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from PIL import Image

import varixp as vx
from varixp.plot import style as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
SIZE, DPI = (12.8, 5.0), 100
FRAMES, FPS = 90, 15
BLUE, RED = (400, 500), (750, 900)
ANCHORS = (  # nm, and roughly how that light looks. Beyond 700 nm the eye sees nothing
    (380, "#4b2a8c"), (420, "#5b3fd0"), (455, "#3a63e8"), (480, "#2f95e8"), (500, "#25b6b4"),
    (530, "#46c06a"), (565, "#b9cf45"), (585, "#f0c636"), (605, "#f29a3a"), (640, "#e85a41"),
    (690, "#b5353f"), (770, "#74363f"), (860, "#564249"), (1000, "#454349"),
)  # fmt: skip
TO_LMS = np.array(  # Ottosson's OKLab, from linear sRGB
    [
        [0.4122214708, 0.5363325363, 0.0514459929],
        [0.2119034982, 0.6806995451, 0.1073969566],
        [0.0883024619, 0.2817188376, 0.6299787005],
    ]
)
TO_LAB = np.array(
    [
        [0.2104542553, 0.7936177850, -0.0040720468],
        [1.9779984951, -2.4285922050, 0.4505937099],
        [0.0259040371, 0.4072456427, -0.4331497079],
    ]
)
THEMES = {
    "light": {"page": "#ffffff", "ink": st.INK, "quiet": st.INK2, "axis": st.AXIS},
    "dark": {"page": "#0d1117", "ink": "#f0f3f6", "quiet": "#9ba4ae", "axis": "#3d444d"},
}
CURVES = {"light": (st.BLUE, st.ORANGE), "dark": (st.DARK[st.BLUE], st.DARK[st.ORANGE])}


def light_colours(wavelength):
    """Roughly the colour of light at each wavelength (nm), blended evenly in OKLab."""
    at, names = zip(*ANCHORS, strict=True)
    rgb = np.array([to_rgb(name) for name in names])
    linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    lab = np.cbrt(linear @ TO_LMS.T) @ TO_LAB.T
    lab = np.stack([np.interp(wavelength, at, column) for column in lab.T], axis=1)
    linear = (lab @ np.linalg.inv(TO_LAB).T) ** 3 @ np.linalg.inv(TO_LMS).T
    linear = np.clip(linear, 0, 1)
    return np.where(linear > 0.0031308, 1.055 * linear ** (1 / 2.4) - 0.055, 12.92 * linear)


def draw(star, result, theme):
    look = THEMES[theme]
    wavelength = np.arange(380, 1001, 2.0)
    phase = -0.25 + np.arange(FRAMES) / FRAMES
    basis, steady = result.fit.timebasis, star.spectrum(wavelength).value * 1e16
    flux = steady * result.fit.ratio(wavelength, basis.time_of(phase))
    brightest = flux[flux.mean(axis=1).argmax()]
    curve = result.lightcurves([BLUE, RED])
    seen, model = basis.coordinate(curve.time), curve.model

    with st.style(12):
        fig = Figure(figsize=SIZE, dpi=DPI, facecolor=look["page"])
        canvas = FigureCanvasAgg(fig)
        left, right = (
            fig.add_axes([0.055, 0.15, 0.53, 0.63]),
            fig.add_axes([0.66, 0.15, 0.32, 0.63]),
        )
        for ax in (left, right):
            ax.set_facecolor("none")
            ax.spines[["left", "bottom"]].set_color(look["axis"])
            ax.tick_params(colors=look["quiet"], length=0, pad=7)
        title = {"size": 16, "weight": "bold", "color": look["ink"]}
        fig.text(0.055, 0.905, "Its spectrum through one orbit", **title)
        fig.text(
            0.055, 0.845, "The outline is the star at its brightest", size=12, color=look["quiet"]
        )
        fig.text(0.66, 0.905, "The eclipse is deeper in blue", **title)
        for x, name, colour in zip(
            (0.66, 0.78), ("400–500 nm", "750–900 nm"), CURVES[theme], strict=True
        ):
            fig.text(x, 0.845, "●", size=10, color=colour)
            fig.text(x + 0.014, 0.845, name, size=12, color=look["quiet"])

        left.set(xlim=(380, 1000), ylim=(0, 1.08 * brightest.max()), yticks=[])
        left.set_xticks(
            range(400, 1001, 100),
            [f"{w}" if w < 1000 else "1000 nm" for w in range(400, 1001, 100)],
        )
        left.spines["left"].set_visible(False)
        left.plot(wavelength, brightest, color=look["quiet"], lw=1.2)
        right.set(xlim=(-0.25, 0.75), ylim=(0.6, 1.28), yticks=[0.6, 0.8, 1.0, 1.2])
        right.set_xticks([-0.2, 0, 0.2, 0.4, 0.6], ["−0.2", "phase 0", "0.2", "0.4", "0.6"])
        for k, colour in enumerate(CURVES[theme]):
            ok = curve.used & np.isfinite(curve.flux[:, k])
            right.plot(curve.model_coordinate, model[:, k], color=colour, lw=2)
            right.plot(
                seen[ok], curve.flux[ok, k], "o", ms=5, color=colour, mec=look["page"], mew=0.8
            )
        canvas.draw()
        backdrop = canvas.copy_from_bbox(fig.bbox)

        glow = light_colours(np.linspace(380, 1000, 1240))[None]
        images = []
        for i, at in enumerate(phase):
            canvas.restore_region(backdrop)
            area = left.imshow(glow, extent=(380, 1000, 0, left.get_ylim()[1]), aspect="auto")
            corners = np.r_[[(380, 0)], np.c_[wavelength, flux[i]], [(1000, 0)]]
            area.set_clip_path(Polygon(corners, transform=left.transData))
            moving = [area]
            moving += left.plot(wavelength, flux[i], color=look["ink"], lw=2.4)
            moving.append(right.axvline(at, color=look["quiet"], lw=1.2))
            for k, colour in enumerate(CURVES[theme]):
                level = np.interp(at, curve.model_coordinate, model[:, k])
                moving += right.plot(at, level, "o", ms=12, color=colour, mec=look["ink"], mew=1.8)
            for artist in moving:
                fig.draw_artist(artist)
                artist.remove()
            images.append(Image.fromarray(np.asarray(canvas.buffer_rgba())[..., :3].copy()))
    return images


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    star = vx.sample("eclipsing binary")
    result = star.fit()
    print(result.verdict)
    for theme in THEMES:
        first, *rest = draw(star, result, theme)
        path = OUT / f"hero-{theme}.webp"
        options = {"duration": round(1000 / FPS), "loop": 0, "quality": 82, "method": 4}
        first.save(path, save_all=True, append_images=rest, **options)
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
