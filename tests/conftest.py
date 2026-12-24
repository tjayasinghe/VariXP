import matplotlib
import pytest

matplotlib.use("Agg")  # draw without a window system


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
