"""Results as tables and files. What goes in must come out, with units and origin."""

import numpy as np
import pandas as pd
import pytest
from astropy.io import fits
from astropy.table import Table

from varixp import export
from varixp.core import Spectrum
from varixp.products import depth_spectra, light_curve, line_curve, spectrum_at
from varixp.products.periodogram import chromatic_periodogram
from varixp.quality import quality_report
from varixp.simulate import make_fit


@pytest.fixture(scope="module")
def fitted():
    return make_fit()


@pytest.fixture(scope="module")
def curve(fitted):
    return light_curve(fitted[1], fitted[0], [(400, 500), (750, 900)])


def test_light_curve_has_one_row_per_transit_and_passband(fitted, curve):
    table = export.to_table(curve)
    assert len(table) == curve.flux.size
    assert set(table["passband"]) == {"400-500 nm", "750-900 nm"}  # plain ASCII
    red = table[table["passband"] == "750-900 nm"]
    assert np.all(np.diff(red["time"]) >= 0)
    row = np.flatnonzero(curve.transit_id == red["transit_id"][7])[0]
    assert red["flux"][7] == curve.flux[row, 1] and red["flux_error"][7] == curve.error[row, 1]
    assert np.allclose(red["phase"], fitted[0].timebasis.coordinate(red["time"]))
    assert table["time"].unit == "d"
    assert table.meta["source_id"] == "Gaia DR4 203551385701760"
    assert table.meta["software"].startswith("VariXP ")


@pytest.mark.parametrize("suffix", [".ecsv", ".csv", ".fits", ".vot", ".parquet"])
def test_every_format_gives_the_values_back(curve, tmp_path, suffix):
    path = export.save(curve, tmp_path / "new folder" / f"curve{suffix}", star="WX Cep")
    path = export.save(curve, path)  # an existing file is replaced
    if suffix == ".parquet":
        back = Table.from_pandas(pd.read_parquet(path))
    else:
        back = Table.read(path)
    table = export.to_table(curve)
    assert back.colnames == table.colnames
    assert np.array_equal(back["transit_id"], table["transit_id"])  # all digits
    assert np.allclose(back["flux"], table["flux"], rtol=1e-12, equal_nan=True)
    assert [str(x) for x in back["passband"]] == list(table["passband"])


def test_line_strengths_keep_what_describes_the_line(fitted, tmp_path):
    curve = line_curve(fitted[1], fitted[0], "H alpha")
    back = Table.read(curve.save(tmp_path / "line.ecsv"))
    assert back["width"].unit == "nm" and back["flux"].unit == "W / m2"
    assert np.allclose(back["width"], curve.width) and "phase" in back.colnames
    assert back.meta["line"] == "H alpha" and back.meta["p_value"] == curve.p_value
    assert curve.save(tmp_path / "line.png").stat().st_size > 10_000


def test_magnitudes_have_their_own_columns(fitted, tmp_path):
    curve = light_curve(fitted[1], fitted[0], ["SDSS g"], unit="mag")
    back = Table.read(export.save(curve, tmp_path / "g.ecsv"))
    assert "flux" not in back.colnames
    assert back["magnitude"].unit == "mag" and back["magnitude_error"].unit == "mag"
    assert "AB" in back["magnitude"].description


def test_units_and_origin_survive_in_ecsv_and_fits(fitted, tmp_path):
    spectrum = spectrum_at(fitted[0], phase=0.0)
    path = export.save(spectrum, tmp_path / "s.ecsv", star="WX Cep")
    back = Table.read(path)
    assert back["flux"].unit == "W m-2 nm-1" and back["wavelength"].unit == "nm"
    assert back.meta["star"] == "WX Cep" and "Gaia" in back.meta["credit"]
    with fits.open(export.save(spectrum, tmp_path / "s.fits", star="WX Cep")) as file:
        assert "star: WX Cep" in str(file[1].header["COMMENT"])


def test_lists_of_spectra_become_one_table(fitted):
    minima = depth_spectra(fitted[0])
    table = export.to_table(minima)
    assert len(table) == sum(len(s.wavelength) for s in minima)
    first = table[table["label"] == export.plain(minima[0].label)]
    assert np.allclose(first["value"], minima[0].value)
    other = Spectrum(*[np.ones(3)] * 4, unit="W m-2 nm-1", label="x")
    with pytest.raises(ValueError, match="different units"):
        export.to_table([minima[0], other])
    with pytest.raises(TypeError, match="at least one"):
        export.to_table([])


def test_other_results(fitted):
    fit, spectra = fitted
    search = chromatic_periodogram(spectra, fit.steady, 0.5, 5.0)
    table = export.to_table(search)
    assert np.array_equal(table["frequency"].value, search.frequency)
    assert table.meta["best_period_days"] == 1 / search.best_frequency
    report = quality_report(spectra, fit.steady)
    assert len(export.to_table(report)) == len(report.table)
    verdict = export.to_table(fit.verdict)
    assert verdict["p_value"][0] == fit.verdict.p_value and verdict["n_shuffled"][0] == 99


def test_notes_survive_where_the_format_has_room(tmp_path, curve):
    import pyarrow.parquet as pq
    from astropy.io import votable

    path = export.save(curve, tmp_path / "a.vot", star="WX Cep")
    notes = {info.name: info.value for info in votable.parse(path).infos}
    assert notes["star"] == "WX Cep" and str(curve.source_id) in notes["source_id"]
    path = export.save(curve, tmp_path / "a.parquet", star="WX Cep")
    assert b"WX Cep" in b"".join(pq.read_schema(path).metadata.values())
    back = Table.read(path)
    assert back["time"].unit == "d" and back.meta["star"] == "WX Cep"


def test_saving_pictures_leaves_no_figure_open(tmp_path, curve):
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    curve.save(tmp_path / "a.png")
    assert plt.get_fignums() == before


def test_every_result_has_a_short_text(fitted, curve):
    fit, spectra = fitted
    search = chromatic_periodogram(spectra, fit.steady, 0.5, 5.0)
    for result in (curve, search, fit, fit.steady, spectra[0], fit.verdict):
        assert len(repr(result)) < 400 and "array(" not in repr(result)
    assert "transits used" in repr(curve) and "best period" in repr(search)


def test_figures_are_saved_too_and_mistakes_are_explained(tmp_path, curve):
    from varixp.plot import plot_light_curve

    path = export.save(plot_light_curve(curve), tmp_path / "curve.png")
    assert path.read_bytes().startswith(b"\x89PNG")
    with pytest.raises(ValueError, match=r"Use one of \.ecsv"):
        export.save(curve, tmp_path / "curve.xlsx")
    with pytest.raises(TypeError, match="dict"):
        export.to_table({"a": 1})
