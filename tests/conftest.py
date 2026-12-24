import os
import tempfile

import matplotlib
import pytest
from fontTools.ttLib import TTFont
from matplotlib import get_data_path
from matplotlib.font_manager import fontManager

from varixp import calibration
from varixp.plot import style as st

matplotlib.use("Agg")  # draw without a window system

# Tests may use this computer's calibration file, but must not change its settings.
if "VARIXP_CALIBRATION" not in os.environ:
    try:
        os.environ["VARIXP_CALIBRATION"] = str(calibration.find_calibration())
    except FileNotFoundError:
        pass
_home = tempfile.TemporaryDirectory(prefix="varixp_home_", ignore_cleanup_errors=True)
os.environ["VARIXP_HOME"] = _home.name


@pytest.fixture(autouse=True)
def no_dust_map(monkeypatch, tmp_path_factory):
    """Results must not depend on whether this computer has the dust map, and tests get none."""

    def refuse():
        raise OSError("tests do not download it")

    path = tmp_path_factory.mktemp("dust") / "map.h5"
    monkeypatch.setattr("varixp.sed.dustmap.dust_map_path", lambda: path)
    monkeypatch.setattr("varixp.sed.dustmap.download_dust_map", refuse)
    monkeypatch.setattr("varixp.sed.dustmap._problem", None)
    return path


@pytest.fixture
def tall_font(tmp_path, monkeypatch):
    """A font whose lines are 1.25 times its size, as in Helvetica Neue on a Mac."""
    font = TTFont(get_data_path() + "/fonts/ttf/DejaVuSans.ttf")
    up, down = (round(x * font["head"].unitsPerEm) for x in (1.0, -0.25))
    font["OS/2"].sTypoAscender, font["OS/2"].sTypoDescender, font["OS/2"].sTypoLineGap = up, down, 0
    font["hhea"].ascent, font["hhea"].descent, font["hhea"].lineGap = up, down, 0
    for record in font["name"].names:
        if record.nameID in (1, 4, 16):
            record.string = "Tall Sans"
    font.save(tmp_path / "tall.ttf")
    monkeypatch.setattr(fontManager, "ttflist", list(fontManager.ttflist))
    fontManager.addfont(tmp_path / "tall.ttf")
    monkeypatch.setattr(st, "fonts", lambda: ("Tall Sans", "DejaVu Sans"))
    st.text_width.cache_clear()
    yield
    st.text_width.cache_clear()
