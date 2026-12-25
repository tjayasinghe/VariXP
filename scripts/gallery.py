"""Draw the pictures in the README and the documentation again, for light and for dark pages.

    python scripts/gallery.py [name ...]      for example: python scripts/gallery.py rr_lyrae line

Needs the calibration file and, on the first run, the Gaia Archive. ``hero.py`` draws the
animation at the top of the README, ``binaries.py`` and ``cepheid_radii.py`` draw their own.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

import varixp as vx

GALLERY = Path(__file__).resolve().parents[1] / "docs" / "gallery"
WIDTH = 1600  # pixels, twice what a page shows
RR_LYRAE, CEPHEID, SYMBIOTIC = 6275814115655025024, 2020938380858128896, 4285195248971297920
BRIGHT_BINARY, IQ_PERSEI = 544743587681792, 246797724301643904
CETUS = "02:38:00 +07:15:00"  # the block of ESA's bulk files here holds 2450 stars


def draw(result, name):
    """``name.webp`` for light pages and ``name_dark.webp`` for dark ones, in true colour."""
    for path, dark in ((GALLERY / f"{name}.webp", False), (GALLERY / f"{name}_dark.webp", True)):
        with TemporaryDirectory() as folder:
            image = Image.open(vx.save(result, Path(folder) / "large.png", dark=dark))
            size = (WIDTH, round(image.height * WIDTH / image.width))
            small = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
            image.close()
        small.save(path, lossless=True, quality=100, method=6)


def eclipsing_binary():
    result = vx.sample().fit()
    draw(result.dashboard(), "eclipsing_binary")
    draw(result.lightcurves(), "light_curve")


def rr_lyrae():
    result = vx.load(RR_LYRAE).fit()
    draw(result.dashboard(), "rr_lyrae")
    result.animate(GALLERY / "rr_lyrae.gif")


def pulsation_parameters():
    star = vx.load(RR_LYRAE)
    pattern = star.timebasis().with_harmonics(2)
    draw(star.fit(pattern).parameters(), "pulsation_parameters")


def sensitivity():
    draw(vx.sample("quiet star").sensitivity(), "sensitivity")


def bright_binary():
    draw(vx.load(BRIGHT_BINARY).fit().dashboard(), "bright_binary")


def cepheid():
    draw(vx.load(CEPHEID).fit().dashboard(), "cepheid")


def causes():
    draw(vx.load(CEPHEID).fit().explain(), "causes")


def quiet_star():
    star = vx.sample("quiet star")
    draw(star.fit(star.periodic(0.7313, refine=False)).dashboard(), "quiet_star")


def parameters():
    star = vx.sample("quiet star")
    draw(star.parameters().plot(esa=star.esa_parameters), "parameters")


def outburst():
    result = vx.load(SYMBIOTIC).fit(vx.Smooth())
    draw(result.dashboard(), "outburst")
    draw(result.local_spectra(), "outburst_spectra")


def line():
    draw(vx.load(SYMBIOTIC).line("H alpha"), "line")


def two_stars():
    draw(vx.load(IQ_PERSEI).fit().binary_parameters(), "two_stars")


def periodogram():
    draw(vx.sample().periodogram(), "periodogram")


def screen():
    draw(vx.screen(CETUS), "screen")


ALL = (
    eclipsing_binary,
    rr_lyrae,
    pulsation_parameters,
    bright_binary,
    cepheid,
    causes,
    quiet_star,
    sensitivity,
    parameters,
    outburst,
    line,
    two_stars,
    periodogram,
    screen,
)

if __name__ == "__main__":
    known = {f.__name__: f for f in ALL}
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", nargs="*", help=f"{', '.join(known)} (default: all)")
    args = parser.parse_args()
    if unknown := set(args.name) - set(known):
        parser.error(f"unknown: {', '.join(unknown)}")
    for name in args.name or known:
        print(name, flush=True)
        known[name]()
