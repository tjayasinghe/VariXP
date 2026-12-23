"""The whole package on two real stars, offline, with the small calibration file."""

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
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
    verdict = source.fit(source.periodic(0.7313)).verdict
    assert not verdict.supported
    assert not any("not smooth" in w for w in verdict.warnings)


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


def test_parallax_carries_esa_correction():
    source = star("showcase")
    source.summary = {"parallax": 1.0, "parallax_error": 0.02, "tentative_parallax_bias": -0.07}
    assert source.parallax == pytest.approx((1.07, 0.02))
    source.summary = {**source.summary, "tentative_parallax_bias": np.nan}
    assert source.parallax == pytest.approx((1.0, 0.02))
    source.summary = {"parallax": np.nan, "parallax_error": np.nan}
    assert source.parallax is None


def test_source_ids_and_command_line_errors(capsys):
    assert parse_source_id("Gaia DR4 203551385701760") == 203551385701760
    assert main(["report", "V1234 Cyg"]) == 1
    assert "not a Gaia DR4 source id" in capsys.readouterr().err


def multiplied(spectra, steady, change):
    """Spectra as they would be if the star's light were multiplied by ``change(nm, time)``.

    The calculated difference is added. Multiplying by a ratio of models would leave the change out
    wherever the spectrum is faint, and make the fit look biased.
    """
    out = []
    for s in spectra:
        h = s.basis @ steady.coefficients[s.band]
        plain, new = (
            s.predict(steady.coefficients[s.band]),
            s.response @ (h * change(s.u_wavelength, s.time)),
        )
        ok = s.good & np.isfinite(s.flux)
        scale = (s.flux[ok] @ plain[ok]) / (plain[ok] @ plain[ok])
        level = (new @ plain) / (plain @ plain)  # brightness changes act on the noise too
        out.append(replace(s, flux=s.flux * level + scale * (new - level * plain)))
    return out


@pytest.fixture(scope="module")
def quiet():
    return star("quiet")


def test_local_spectra_follow_a_band_that_a_smooth_change_cannot(quiet):
    middle = np.median([s.time for s in quiet.spectra])
    w = np.arange(660.0, 901.0, 20)

    def band(nm, time):
        return 1 - 0.5 * (time > middle) * np.exp(-0.5 * ((nm - 780) / 30) ** 2)

    def calibrated(time):
        """The exact answer: the band acts on the blurred spectrum, then flux is calibrated."""
        parts = np.split(vx.products.spectra.calibrated_bases(w), [51])
        total = 0.0
        for name, bases in zip(("bp", "rp"), parts, strict=True):
            nm, design, inverse = vx.dispersion._projector(name)
            c = inverse @ (design @ quiet.steady.coefficients[name] * band(nm, time))
            total = total + quiet.steady.to_official.get(name, np.eye(len(c))) @ c @ bases
        return total

    spectra = multiplied(quiet.spectra, quiet.steady, band)
    steady = vx.steady.fit_steady(spectra)
    verdict = vx.model.fit_ratio(spectra, steady, vx.Smooth(), n_null=1).verdict
    assert any("RP also changes near 7" in text for text in verdict.warnings)
    before, after = vx.products.local_spectra(
        spectra, steady, [middle - 250, middle + 250], 100, wavelength=w
    )
    expected = calibrated(middle + 1) / calibrated(middle - 1)
    assert expected.min() < 0.4
    np.testing.assert_allclose(after.value / before.value, expected, atol=0.05)


def test_local_spectra_of_a_constant_star_equal_the_steady_one(quiet):
    wide = quiet.local_spectra([quiet.spectra[0].time + 800], width=1e5)[0]
    inside = (wide.wavelength > 420) & (wide.wavelength < 960)
    ratio = wide.value / quiet.spectrum().value
    np.testing.assert_allclose(ratio[inside] / np.median(ratio[inside]), 1, atol=0.02)
    assert np.all(wide.high >= wide.low)
    with pytest.raises(ValueError, match="use a width above"):
        quiet.local_spectra([0.0], width=5)


def test_only_visit_in_a_dip_gets_a_useful_interval(quiet):
    times = np.unique([s.time for s in quiet.spectra])
    inside = times[vx.core.visit_labels(times) == 9]

    def dip(nm, time):
        slope = 1 + 0.1 * vx.core.wavelength_basis(nm, 2)[:, 1]
        return 0.4 * slope if time in inside else np.ones(len(nm))

    spectra = multiplied(quiet.spectra, quiet.steady, dip)
    labels = {t: "dip" if t in inside else "quiet" for t in times}
    fit = vx.model.fit_ratio(
        spectra, vx.steady.fit_steady(spectra), vx.States(labels, "quiet"), n_null=1
    )
    w = [500.0, 900.0]
    draws = fit.ratio_draws(w, inside[:1])[:, 0] / fit.reference_ratio(w, draws=True)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    truth = 0.4 * (1 + 0.1 * vx.core.wavelength_basis(w, 2)[:, 1])
    assert np.all((low < truth) & (truth < high))
    assert np.all(high - low < 0.15)


def test_masks_that_remove_the_event_are_reported(quiet):
    from varixp.quality import mask_warnings

    first = sorted({(s.time, s.transit_id) for s in quiet.spectra})[:5]
    faded = {t for _, t in first}
    every = np.ones(60, bool)
    masked = [
        replace(s, flux=0.1 * s.flux, dpac_masked=every, good=~every)
        if s.transit_id in faded
        else s
        for s in quiet.spectra
    ]
    assert mask_warnings(quiet.spectra) == []
    assert "dpac_masks=False" in mask_warnings(masked)[0]
    assert mask_warnings([replace(s, good=every) for s in masked]) == []


def test_brightness_of_an_outburst_survives_badly_fitting_colours(quiet):
    """The brightness scale once collapsed to zero when bands changed during an outburst."""
    times = np.array([s.time for s in quiet.spectra])
    start, stop = np.percentile(times, [40, 70])

    def outburst(nm, time):
        rise = np.clip((time - start) / (stop - start), 0, 1)
        band = 0.8 * np.exp(-0.5 * ((nm - 760) / 30) ** 2)
        return (1 + 2 * rise) * (1 - (1 - rise) * band)

    spectra = multiplied(quiet.spectra, quiet.steady, outburst)
    fit = vx.model.fit_ratio(spectra, vx.steady.fit_steady(spectra), vx.Smooth(), n_null=1)
    assert fit.verdict.sharp
    assert 0.9 < np.nanmedian(fit.scale) < 1.1
    level = fit.ratio([500.0, 600.0, 900.0], [start - 100, stop + 100]).mean(axis=1)
    assert 2.4 < level[1] / level[0] < 3.6
    labels = [s.label for s in vx.products.depth_spectra(fit)]
    assert labels and all(re.fullmatch(r"Minimum on \d{1,2} \w{3} 20\d\d", x) for x in labels)


def test_chosen_prior_width_does_not_shrink_the_colour_slope(quiet, monkeypatch):
    """Opposite changes added to one star cancel its own noise and leave only the bias."""
    monkeypatch.setattr(vx.model.ratio, "TAU_CHOICES", (0.01,))
    steady = vx.steady.fit_steady(quiet.spectra)
    basis = vx.Periodic(1.7, harmonics=1)

    def slope(size):
        def change(nm, time):
            wave = np.cos(2 * np.pi * time / 1.7)
            return 1 + size * wave * vx.core.wavelength_basis(nm, 2)[:, 1]

        spectra = multiplied(quiet.spectra, steady, change)
        fit = vx.model.fit_ratio(spectra, vx.steady.fit_steady(spectra), basis)
        assert fit.verdict.supported and fit.tau == 0.01
        blue, red = fit.ratio([420.0, 900.0], [0.0])[0]
        return blue - red

    blue, red = vx.core.wavelength_basis([420.0, 900.0], 2)[:, 1]
    assert (slope(0.03) - slope(-0.03)) / (0.06 * (blue - red)) == pytest.approx(1, abs=0.01)


def test_brightness_is_an_average_over_the_g_band(quiet):
    """BP plus RP counts once stood in for G, which made changes 5% too large in red stars."""
    steady, grid = quiet.steady, vx.products.passbands.GRID
    k = 2
    fit = vx.core.RatioFit.__new__(vx.core.RatioFit)
    fit.steady, fit.coefficients = steady, np.zeros((1, k))
    terms = vx.products.spectra.term_fluxes(fit, grid)
    weight = vx.products.passbands.resolve_passband("Gaia G").weight
    expected = terms @ weight / (terms[0] @ weight)
    np.testing.assert_allclose(vx.model.reduction.g_band_average(steady, k), expected, atol=0.005)


def test_esa_mean_spectrum_is_calibrated_like_our_own(quiet, monkeypatch):
    steady = quiet.steady
    row = {"source_id": [quiet.source_id]}
    for band in ("bp", "rp"):
        c, v = steady.official(band)
        error = np.sqrt(np.diag(v))
        below = np.tril_indices(len(c), -1)
        row[f"{band}_coefficients"], row[f"{band}_coefficient_errors"] = [c], [error]
        row[f"{band}_coefficient_correlations"] = [(v / np.outer(error, error))[below]]
    monkeypatch.setattr(vx.io, "fetch_mean_spectrum", lambda source_id: pd.DataFrame(row))
    ours, esa = vx.products.steady_flux(steady), quiet.esa_mean()
    np.testing.assert_allclose(esa.value, ours.value, rtol=1e-9)
    np.testing.assert_allclose(esa.high - esa.low, ours.high - ours.low, rtol=1e-6)


@pytest.mark.network
def test_steady_spectrum_agrees_with_esa(quiet):
    w = np.r_[np.arange(400.0, 625, 5), np.arange(690.0, 1000, 5)]  # not where BP meets RP
    ratio = vx.products.steady_flux(quiet.steady, w).value / quiet.esa_mean(w).value
    np.testing.assert_allclose(ratio, 1, atol=0.03)
