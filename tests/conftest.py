import os
import tempfile

import matplotlib
import pytest

from varixp import calibration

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
