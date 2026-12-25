"""The whole package on two real stars, offline, with the small calibration file."""

import re
import warnings
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import varixp as vx
from varixp.cli import main
from varixp.plot.animate import NothingToShow
from varixp.quality import extra_light, neighbour_warning
from varixp.samples import FOLDER

PERIOD = 0.24045815
PRIMARY = 2984.62216  # middle of a primary eclipse, from Gaia's catalogue


def star(name):
    """A sample star without its catalogue values."""
    return vx.Source(
        vx.io.read_epochs(FOLDER / f"{name}_spectra.parquet"),
        calibration=FOLDER / "calibration.h5",
        use_archive=False,
    )


@pytest.fixture(scope="module")
def eclipsing():
    source = star("eclipsing_binary")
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


def test_a_period_with_too_few_digits_is_kept_with_a_warning(eclipsing):
    source = eclipsing.source
    with pytest.warns(UserWarning, match="too few digits to follow") as said:
        assert source.periodic(0.2).period == 0.2
    assert "`star.periodogram()`" in str(said[0].message)
    with pytest.warns(UserWarning, match="too few digits"):
        source.refine_period(0.2)
    with pytest.warns(UserWarning, match="which fits much better"):
        assert source.periodic(0.24).period == pytest.approx(PERIOD, abs=3e-6)


def test_a_period_of_your_own_keeps_the_eclipses(eclipsing, monkeypatch):
    """Smooth waves would make narrow eclipses too shallow, without a word."""
    source = eclipsing.source
    listed = {"kind": "eclipsing binary", "period": PERIOD, "primary_phase": 0.0}
    monkeypatch.setattr(vx.Source, "variability", [listed])
    for period in (PERIOD * (1 + 1e-7), 2 * PERIOD):
        assert isinstance(source.timebasis(period), vx.Eclipses)
    with pytest.warns(UserWarning):  # another period: perhaps one of the stars pulsates
        assert isinstance(source.timebasis(0.1), vx.Periodic)
    monkeypatch.setattr(vx.Source, "variability", [])
    assert isinstance(source.timebasis(PERIOD), vx.Periodic)


def test_a_long_period_is_not_replaced_by_another_one(eclipsing):
    """Within 1.5 cycles of 700 d over five years lie nearly all long periods."""
    source = eclipsing.source
    for period in (700.25, 9890.0):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert source.periodic(period).period == pytest.approx(period, rel=0.051)
    for wrong in (lambda: source.periodic(1e5), lambda: source.fit(vx.Periodic(1e5, epoch=0.0))):
        with pytest.raises(ValueError, match=r"far longer than the .* d in which Gaia saw"):
            wrong()


def test_bright_stars_and_transits_without_a_spectrum_are_mentioned(eclipsing):
    source = eclipsing.source
    assert source.n_transits == len(source.epochs) - 1
    assert "1 more transit has no spectrum in DR4." in source.quality().warnings
    bright = star("eclipsing_binary")
    gated = [replace(s, config=s.config._replace(gate=2)) for s in bright.spectra]
    bright.__dict__.update(steady=bright.steady, spectra=gated)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        verdict = bright.fit(vx.Periodic(PERIOD, epoch=0.0, harmonics=2), n_null=19).verdict
    assert "false spike" in " ".join(verdict.warnings)


def neighbour(separation, flux_ratio):
    return {"source_id": 1, "separation": separation, "flux_ratio": flux_ratio}


@pytest.mark.parametrize(
    ("near", "words"),
    [
        ([], None),
        ([neighbour(1.95, 0.005)], None),  # IQ Per
        ([neighbour(0.8, 0.009), neighbour(1.5, 0.04), neighbour(2.5, 0.9)], None),
        ([neighbour(3.1, 50.0)], None),
        ([neighbour(0.8, 0.02)], "0.8 arcsec away, with 2% of the light of this one."),
        ([neighbour(1.5, 0.12)], "1.5 arcsec away, with 12% of the light of this one."),
        ([neighbour(2.5, 5.61)], "2.5 arcsec away, with 5.6 times the light of this one."),
        (
            [neighbour(0.5, 0.1), neighbour(1.8, 0.4), neighbour(2.9, 0.8)],
            "1.8 arcsec away (the brightest of 2 close stars), with 40% of",
        ),
    ],
)
def test_only_close_and_bright_neighbours_are_mentioned(near, words):
    said = neighbour_warning(near)
    assert said is None if words is None else words in said


def test_a_close_neighbour_is_mentioned_with_every_verdict(monkeypatch):
    def look(source_id):
        if isinstance(near, Exception):
            raise near
        return near

    monkeypatch.setattr(vx.io, "fetch_neighbours", look)
    near = vx.io.ArchiveError("It is too busy.")
    pattern = vx.Periodic(29.07, epoch=0.0, harmonics=1)
    offline = star("quiet_star")
    assert offline.neighbours == []  # and it did not ask
    offline._use_archive = True
    offline.__dict__.pop("neighbours")
    offline.__dict__.update(summary={}, photometry=None)
    with pytest.warns(UserWarning, match="without the check for close neighbours. It is too busy"):
        verdict = offline.fit(pattern, n_null=19).verdict
    assert "Another star" not in str(verdict)
    near = [neighbour(0.6, 0.3)]
    offline.__dict__.pop("neighbours")
    assert "Another star lies 0.6 arcsec" in str(offline.fit(pattern, n_null=19).verdict)
    assert "Another star lies 0.6 arcsec" in " ".join(offline.quality().warnings)


def test_a_star_that_changes_may_be_brighter_than_its_average():
    assert extra_light(0.25, 0.6) == extra_light(-0.5, 0.6) == extra_light(np.nan, 0.6) == 0
    assert extra_light(0.04, 0.0) == 0 and extra_light(0.06, 0.0) > 0
    assert extra_light(0.5, 0.6) == pytest.approx(0.585, abs=0.001)


def test_light_that_is_not_the_stars_is_mentioned_with_every_verdict():
    """The spectra are half a magnitude too bright for the star, and no neighbour is known."""
    source = star("quiet_star")
    g = vx.products.steady_magnitude(source.steady, "Gaia G")
    pattern = vx.Periodic(29.07, epoch=0.0, harmonics=1)

    def said(neighbours, **summary):
        source.neighbours, source.summary = neighbours, summary
        verdict, report = source.fit(pattern, n_null=19).verdict, source.quality()
        found = [w for w in verdict.warnings if "near 63 days" in w]
        assert found == [w for w in report.warnings if "near 63 days" in w]
        return " ".join(found)

    words = said([], phot_g_mean_mag=g + 0.5)
    assert f"hold 58% more light than the star, whose G is {g + 0.5:.2f} mag" in words
    assert said([], phot_g_mean_mag=g + 0.03) == said([], phot_g_mean_mag=np.nan) == said([]) == ""
    known = said([neighbour(0.6, 0.6)], phot_g_mean_mag=g + 0.5)
    assert "Another star lies 0.6 arcsec" in known and "hold" not in known  # one reason is enough


@pytest.mark.parametrize("name", ["eclipsing binary", "quiet star"])
def test_the_samples_hold_no_extra_light(name):
    source = vx.sample(name)
    g = vx.products.steady_magnitude(source.steady, "Gaia G")
    assert g == pytest.approx(source.summary["phot_g_mean_mag"], abs=0.1)
    assert source._other_light() is None


def test_spectra_of_one_photometer_have_no_calibrated_spectrum():
    source = star("quiet_star")
    source.spectra = [s for s in source.spectra if s.band == "rp"]
    with pytest.raises(ValueError, match="No transit has enough good BP samples"):
        source.spectrum()


def test_quiet_star_is_not_a_detection():
    source = star("quiet_star")
    verdict = source.fit(source.periodic(0.7313)).verdict
    assert not verdict.supported
    assert not any("not smooth" in w for w in verdict.warnings)


def test_physical_units_use_the_released_calibration(eclipsing):
    """The response correction must not leak into calibrated spectra."""
    source = eclipsing.source
    released = vx.instrument.build_spectra(
        source.epochs, FOLDER / "calibration.h5", quiet_star_corrections=False
    )[source.source_id]
    w = np.arange(420, 981, 2.0)
    expected = vx.products.steady_flux(vx.steady.fit_steady(released), w).value
    np.testing.assert_allclose(source.spectrum(w).value / expected, 1, atol=0.03)


def test_catalogue_description_becomes_a_model(eclipsing):
    source = star("eclipsing_binary")
    with pytest.raises(LookupError, match="Pass a pattern"):
        source.timebasis()
    source.variability = [{"period": 0.5, "reference_time": 12.0}]
    assert source.timebasis().epoch == 12.0


def test_parallax_carries_esa_correction():
    source = star("eclipsing_binary")
    source.summary = {"parallax": 1.0, "parallax_error": 0.02, "tentative_parallax_bias": -0.07}
    assert source.parallax == pytest.approx((1.07, 0.02))
    source.summary = {**source.summary, "tentative_parallax_bias": np.nan}
    assert source.parallax == pytest.approx((1.0, 0.02))
    source.summary = {"parallax": np.nan, "parallax_error": np.nan}
    assert source.parallax is None


def test_command_line_errors(capsys, monkeypatch):
    def unknown(star):
        raise KeyError(f"SIMBAD, NED and VizieR do not know {star!r}.")

    monkeypatch.setattr(vx.io, "resolve", unknown)
    monkeypatch.setenv("VARIXP_CALIBRATION", str(FOLDER / "calibration.h5"))
    assert main(["report", "V1234", "Cyg"]) == 1
    assert capsys.readouterr().err == "varixp: SIMBAD, NED and VizieR do not know 'V1234 Cyg'.\n"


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
    return star("quiet_star")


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


def test_a_dip_gets_the_date_on_which_it_was_seen(quiet):
    """A state lasts half way to its neighbours, but nobody saw the star then."""
    times = np.array(sorted({s.time for s in quiet.spectra}))
    visit = vx.core.visit_labels(times)
    ends = np.array([times[visit == v].max() for v in range(visit.max() + 1)])
    long = np.append(np.diff(ends), 0) * (np.bincount(visit) > 2)  # a long gap comes after it
    inside = times[visit == long.argmax()]

    def dip(nm, time):
        return np.full(len(nm), 0.4 if time in inside else 1.0)

    spectra = multiplied(quiet.spectra, quiet.steady, dip)
    labels = {t: "dip" if t in inside else "quiet" for t in times}
    fit = vx.model.fit_ratio(
        spectra, vx.steady.fit_steady(spectra), vx.States(labels, "quiet"), n_null=1
    )
    assert inside.min() <= vx.products.depth_spectra(fit)[0].coordinate <= inside.max()


def test_the_fit_reports_the_quality_of_what_it_used(eclipsing):
    fit, table = eclipsing.fit, eclipsing.quality().table
    used = set(fit.transit_id[fit.used].tolist())
    assert set(table["transit_id"][table["used"]]) == used
    left_out = table[~table["used"]]
    assert len(left_out) and (left_out["reason"] != "").all()
    assert (table["reason"][table["used"]] == "").all()


def test_a_spectrum_needs_the_word_time_or_phase(eclipsing):
    with pytest.raises(TypeError):
        eclipsing.spectrum(0.5)
    assert "Phase 0.50" in repr(eclipsing.spectrum(phase=0.5))


def test_a_report_is_a_web_page(eclipsing, tmp_path):
    with pytest.raises(ValueError, match=r"use \.html"):
        eclipsing.report(tmp_path / "star.pdf")
    assert not list(tmp_path.iterdir())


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
    assert labels and all(re.fullmatch(r"Maximum on \d{1,2} \w{3} 20\d\d", x) for x in labels)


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
    with pytest.raises(ValueError, match="loaded without it"):
        quiet.esa_mean()
    monkeypatch.setattr(quiet, "_use_archive", True)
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


def test_steady_spectrum_agrees_with_esa():
    quiet = vx.sample("quiet star")
    quiet._use_archive = True  # its mean spectrum from the Archive comes with VariXP
    w = np.r_[np.arange(400.0, 625, 5), np.arange(690.0, 1000, 5)]  # not where BP meets RP
    ratio = vx.products.steady_flux(quiet.steady, w).value / quiet.esa_mean(w).value
    np.testing.assert_allclose(ratio, 1, atol=0.03)


@pytest.fixture(scope="module")
def sampled():
    return vx.sample().fit()


def test_report_says_where_it_comes_from_and_leaves_nothing_behind(sampled, tmp_path):
    before = plt.get_fignums()
    text = sampled.report(tmp_path / "a.html", animation=False).read_text("utf-8")
    for part in ("Where these results come from", str(sampled.source.source_id), "0.24045815"):
        assert part in text
    assert "min-width:min(700px" in text  # figures scroll on phones
    assert plt.get_fignums() == before and [p.name for p in tmp_path.iterdir()] == ["a.html"]


def test_report_works_out_what_suits_the_star(sampled, monkeypatch):
    monkeypatch.setattr(vx.Analysis, "binary_parameters", lambda self: "both stars")
    assert sampled._all_parameters() == ["both stars"]
    monkeypatch.setattr(vx.Source, "parameters", lambda self: "star")
    monkeypatch.setattr(vx.Analysis, "parameters", lambda self, star: "cycle")
    pulsating = sampled.source.fit(vx.Periodic(PERIOD, PRIMARY))
    assert pulsating._all_parameters() == ["star", "cycle"]


def test_report_goes_on_without_an_animation(sampled, tmp_path, monkeypatch):
    def none(path):
        raise NothingToShow("No transits were taken during this pattern of change.")

    monkeypatch.setattr(sampled, "animate", none)
    with pytest.warns(UserWarning, match="The report has no animation. No transits"):
        text = sampled.report(tmp_path / "a.html").read_text("utf-8")
    assert "image/gif" not in text


def test_spectra_of_an_unsupported_change_say_so(quiet):
    result = quiet.fit(vx.Periodic(0.7313))
    assert not any(s.supported for s in result.local_spectra())
    assert not result.lightcurves().supported


def test_patterns_are_told_from_other_things(quiet):
    """Python 3.11 asks a pattern for all its properties, and Smooth("auto") has none yet."""
    assert quiet.fit(vx.Smooth(), n_null=1).fit.timebasis.days != "auto"
    for wrong in (vx.Smooth, 0.24, "smooth"):
        with pytest.raises(TypeError, match="pattern"):
            quiet.fit(wrong)


def test_spectra_of_states_carry_their_names(quiet):
    first, *_, last = sorted(s.time for s in quiet.spectra)
    basis = vx.States({first: "early", last: "late"}, reference="early")
    labels = [s.label for s in quiet.fit(basis).key_spectra()]
    assert any("(early)" in x for x in labels) and any("(late)" in x for x in labels)


def test_eclipses_at_a_period_that_the_catalogue_does_not_have(sampled):
    star = sampled.source
    found, listed = star.eclipses(PERIOD), star.timebasis()
    apart = (found.epoch - listed.epoch) / PERIOD
    assert abs((apart + 0.25) % 0.5 - 0.25) < 0.02  # either star may be called the first
    assert found.secondary_phase == 0.5
    given = star.eclipses(PERIOD, epoch=PRIMARY, duration=0.3, secondary_phase=0.49)
    assert (given.epoch, given.duration, given.secondary_phase) == (PRIMARY, 0.3, 0.49)


def test_nothing_is_downloaded_without_a_calibration_file(monkeypatch):
    def stop(*_, **__):
        raise AssertionError("asked for data")

    monkeypatch.setattr(vx.io, "resolve", stop)
    with pytest.raises(FileNotFoundError, match="nowhere"):
        vx.load("WX Cep", calibration="nowhere.h5")


def test_one_transit_is_too_few_for_a_minimum(quiet):
    few = vx.Source(quiet.epochs.iloc[:2], calibration=FOLDER / "calibration.h5", use_archive=False)
    with pytest.raises(ValueError, match="too few to find the minimum"):
        few.periodic(0.24, refine=False)
