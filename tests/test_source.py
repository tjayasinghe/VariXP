"""The whole package on two real stars, offline, with the small calibration file."""

from pathlib import Path

import numpy as np
import pytest

import varixp as vx
from varixp.cli import main
from varixp.source import parse_source_id

DATA = Path(__file__).parent / "data"
PERIOD = 0.24045815
PRIMARY = 2984.62216  # middle of a primary eclipse, from Gaia's catalogue


def star(name):
    return vx.Source(
        vx.io.read_epochs(DATA / f"{name}.parquet"),
        calibration=DATA / "calibration_mini.h5",
        use_archive=False,
    )


@pytest.fixture(scope="module")
def eclipsing():
    source = star("showcase")
    return source.fit(source.periodic(PERIOD))


def test_eclipsing_binary(eclipsing, tmp_path):
    assert eclipsing.verdict.supported
    phase = eclipsing.fit.timebasis.phase([PRIMARY])[0]
    assert abs((phase + 0.5) % 1 - 0.5) < 0.02  # phase zero is found without being told
    primary = eclipsing.depth_spectrum()[0]
    blue, red = np.interp([450, 900], primary.wavelength, primary.value)
    assert 0.35 < blue < 0.48
    assert 0.24 < red < 0.36
    page = eclipsing.report(tmp_path / "star.html", animation=False).read_text("utf-8")
    assert "Colour change supported" in page


def test_quiet_star_is_not_a_detection():
    source = star("quiet")
    assert not source.fit(source.periodic(0.7313)).verdict.supported


def test_physical_units_use_the_released_calibration(eclipsing):
    """The response correction must not leak into calibrated spectra."""
    source = eclipsing.source
    released = vx.instrument.build_spectra(
        source.epochs, DATA / "calibration_mini.h5", quiet_star_corrections=False
    )[source.source_id]
    w = np.arange(420, 981, 2.0)
    expected = vx.products.steady_flux(vx.steady.fit_steady(released), w).value
    np.testing.assert_allclose(source.spectrum(w).value / expected, 1, atol=0.03)


def test_catalogue_description_becomes_a_model(eclipsing):
    source = star("showcase")
    with pytest.raises(LookupError, match="Pass a pattern"):
        source.timebasis()
    source.variability = [{"period": 0.5, "reference_time": 12.0}]
    assert source.timebasis().epoch == 12.0


def test_source_ids_and_command_line_errors(capsys):
    assert parse_source_id("Gaia DR4 203551385701760") == 203551385701760
    assert main(["report", "V1234 Cyg"]) == 1
    assert "not a Gaia DR4 source id" in capsys.readouterr().err
