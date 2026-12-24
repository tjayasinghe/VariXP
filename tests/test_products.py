from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import varixp as vx
from varixp.core import BANDS
from varixp.products import (
    available_filters,
    chromatic_periodogram,
    depth_spectra,
    difference_spectrum,
    find_eclipses,
    light_curve,
    refine_period,
    spectrum_at,
    steady_flux,
)
from varixp.products import eclipses as eclipses_module
from varixp.products.passbands import GRID, resolve_passband
from varixp.products.spectra import calibrated_bases, term_fluxes
from varixp.simulate import gaia_like_times, make_fit, make_spectra

PASSBANDS = [(400, 500), (750, 900), "SDSS r", "Johnson V", "PS1 z"]


@pytest.fixture(scope="module")
def example():
    fit, spectra = make_fit()
    fit.steady = replace(fit.steady, floor={"bp": 0.0, "rp": 0.0})  # simulated noise has no floor
    return fit, spectra


def true_flux(fit, passbands):
    flux = steady_flux(fit.steady, GRID).value
    weight = np.array([resolve_passband(p).weight for p in passbands]) * np.maximum(flux, 0)
    change = fit.timebasis.design(fit.time) @ fit.coefficients @ term_fluxes(fit, GRID)
    raw = np.array([resolve_passband(p).weight for p in passbands])
    return (1 + change @ raw.T / weight.sum(axis=1)) * fit.scale[:, None]


def redraw(spectra, fit, seed):
    rng = np.random.default_rng(seed)
    scale = dict(zip(fit.transit_id.tolist(), fit.scale, strict=True))
    out = []
    for s in spectra:
        ratio = fit.ratio(s.u_wavelength, s.time)[0]
        clean = scale[s.transit_id] * s.predict(fit.steady.coefficients[s.band], ratio)
        out.append(replace(s, flux=clean + s.error * rng.standard_normal(len(clean))))
    return out


@pytest.mark.parametrize("with_model", [True, False])
def test_light_curve_is_unbiased_with_honest_errors(example, with_model):
    fit, spectra = example
    truth = true_flux(fit, PASSBANDS)
    model = fit if with_model else fit.steady
    curves = [
        light_curve(redraw(spectra, fit, k), model, PASSBANDS, systematics=False) for k in range(5)
    ]
    pull = np.array([(c.flux - truth) / c.error for c in curves])
    offset = np.array([c.flux / truth - 1 for c in curves])
    np.testing.assert_allclose(pull.std(axis=(0, 1)), 1, atol=0.12)
    assert np.all(np.abs(offset.mean(axis=(0, 1))) < 6e-4)
    deepest = truth[:, 0].argsort()[:12]
    assert np.all(np.abs(offset[:, deepest].mean(axis=(0, 1))) < 2e-3)


def test_light_curve_can_disagree_with_its_model(example):
    fit, spectra = example
    changed = [replace(s, flux=1.1 * s.flux, error=1.1 * s.error) for s in spectra]
    before, after = (light_curve(x, fit, [(400, 500)]) for x in (spectra, changed))
    np.testing.assert_allclose(after.flux / before.flux, 1.1, rtol=1e-6)


def test_light_curve_shapes_flags_and_gaps(example):
    fit, spectra = example
    lost = spectra[0].transit_id
    fit = replace(fit, used=fit.transit_id != lost)
    partial = [replace(s, good=s.good & (s.wavelength > 480)) for s in spectra[:1]] + spectra[1:]
    lc = light_curve(partial, fit, PASSBANDS)
    assert lc.flux.shape == lc.error.shape == (len(fit.time), len(PASSBANDS))
    assert lc.model.shape == (len(lc.model_coordinate), len(PASSBANDS))
    assert np.all(np.diff(lc.time) >= 0)
    i = lc.transit_id.tolist().index(lost)
    assert not lc.used[i] and lc.used.sum() == len(lc.used) - 1
    assert np.isnan(lc.flux[i, 0]) and np.isfinite(lc.flux[i, 1])
    assert light_curve(spectra, fit.steady, PASSBANDS).model is None


def test_spike_barely_moves_the_flux(example):
    fit, spectra = example
    flux = spectra[0].flux.copy()
    inside = np.flatnonzero((spectra[0].wavelength > 440) & (spectra[0].wavelength < 460))[0]
    flux[inside] += 60 * spectra[0].error[inside]
    clean = light_curve(spectra, fit, [(400, 500)])
    dirty = light_curve([replace(spectra[0], flux=flux), *spectra[1:]], fit, [(400, 500)])
    i = clean.transit_id.tolist().index(spectra[0].transit_id)
    assert abs(dirty.flux[i, 0] - clean.flux[i, 0]) < 2 * clean.error[i, 0]


def test_filters_beyond_xp_are_refused():
    covered = available_filters()
    for name in ("SDSS g", "SDSS i", "Johnson B", "Cousins I", "PS1 z", "LSST r"):
        assert covered[name]
    for name in ("SDSS u", "SDSS z", "Johnson U", "PS1 y", "LSST u", "LSST y"):
        assert not covered[name]
        with pytest.raises(ValueError, match="beyond the XP coverage"):
            resolve_passband(name)
    for bad in ("SDSS q", "Nonsense g", (300, 400), (500, 400)):
        with pytest.raises(ValueError):
            resolve_passband(bad)


def test_recovered_filters_match_gaiaxpy_photometry():
    import gaiaxpy as gx
    from gaiaxpy.core.config import load_xpsampling_from_file

    from varixp.simulate import steady_coefficients

    hot, cool = (
        np.concatenate([steady_coefficients(t)[b] for b in BANDS]) for t in (9000.0, 4000.0)
    )
    bases = calibrated_bases(GRID)
    for name, system, index in (("SDSS g", "DR4_SDSS", 1), ("Cousins R", "DR4_JKC", 3)):
        file = gx.PhotometricSystem[system].value.get_system_file()
        exact = np.concatenate([load_xpsampling_from_file(file)[b][:, index] for b in BANDS])
        ours = bases @ resolve_passband(name).weight
        ratio = (hot @ ours) / (cool @ ours) / ((hot @ exact) / (cool @ exact))
        assert abs(ratio - 1) < 2e-3


def for_gaiaxpy(steady):
    row = {"source_id": 1}
    for b in BANDS:
        coefficients, covariance = steady.official(b)
        row |= {
            f"{b}_coefficients": coefficients,
            f"{b}_coefficient_covariances": covariance,
            f"{b}_n_parameters": len(coefficients),
            f"{b}_standard_deviation": 1.0,
        }
    return pd.DataFrame([row])


def test_steady_flux_matches_gaiaxpy(example):
    import gaiaxpy as gx

    steady = example[0].steady
    w = np.array([450.0, 638.0, 850.0])
    options = {"truncation": False, "save_file": False, "disable_info": True, "release": "dr4"}
    table, _ = gx.calibrate(for_gaiaxpy(steady), sampling=w, **options)
    ours = steady_flux(steady, w)
    np.testing.assert_allclose(ours.value, table["flux"][0], rtol=1e-3)
    np.testing.assert_allclose(ours.high - ours.value, table["flux_error"][0], rtol=1e-2)
    np.testing.assert_allclose(steady_flux(steady, w[::-1]).value, ours.value[::-1])
    for one in (450.0, [450.0], [450.0, 450.0]):
        np.testing.assert_allclose(steady_flux(steady, one).value, ours.value[0])
    assert steady_flux(steady, 1020).value.shape == (1,)
    with pytest.raises(ValueError, match="XP coverage"):
        steady_flux(steady, [1100.0])


@pytest.fixture(scope="module")
def quiet():
    return vx.sample("quiet star")


def test_magnitudes_are_those_of_gaiaxpy_and_of_gaia(quiet):
    import gaiaxpy as gx

    names = {
        "SDSS r": "DR4_Sdss_mag_r",
        "PS1 i": "DR4_Panstarrs1_mag_ip",
        "Johnson V": "DR4_Jkc_mag_V",
        "Gaia BP": "DR4_GaiaVega_mag_BP",
    }
    systems = [gx.PhotometricSystem[n] for n in ("DR4_SDSS", "DR4_PanSTARRS1", "DR4_JKC")]
    systems.append(gx.PhotometricSystem.DR4_Gaia_Vega)
    options = {"save_file": False, "disable_info": True, "release": "dr4"}
    table = gx.generate(for_gaiaxpy(quiet.steady), systems, **options)
    coefficients = np.concatenate([quiet.steady.official(b)[0] for b in BANDS])
    for ours, theirs in names.items():
        magnitude = resolve_passband(ours).magnitude(coefficients)
        assert magnitude == pytest.approx(table[theirs][0], abs=1e-3), ours
    curve = quiet.lightcurves(["Gaia G", "Gaia BP", "Gaia RP"], unit="mag")
    known = [quiet.summary[f"phot_{b}_mean_mag"] for b in ("g", "bp", "rp")]
    np.testing.assert_allclose(np.nanmedian(curve.flux, axis=0), known, atol=0.01)


def test_window_has_an_ab_magnitude():
    """A star of equal flux per hertz has the same AB magnitude in every window and filter."""
    bases = calibrated_bases(GRID)
    jansky = 1e-26 * 2.99792458e17 / GRID**2  # W m-2 nm-1
    flat = np.linalg.lstsq(bases.T * GRID[:, None] ** 2, jansky * GRID**2, rcond=1e-6)[0]
    for passband in ((450, 550), (700, 900), "SDSS g", "PS1 i"):
        assert resolve_passband(passband).magnitude(flat) == pytest.approx(8.90, abs=0.01)


def test_magnitudes_follow_the_relative_fluxes(example):
    fit, spectra = example
    ratio = light_curve(spectra, fit, PASSBANDS[:2])
    mag = light_curve(spectra, fit, PASSBANDS[:2], unit="mag")
    zero = mag.flux + 2.5 * np.log10(ratio.flux)
    np.testing.assert_allclose(zero, np.broadcast_to(zero[0], zero.shape), atol=1e-9)
    np.testing.assert_allclose(mag.error, 1.0857 * ratio.error / ratio.flux, rtol=1e-4)
    np.testing.assert_allclose(mag.model, zero[0] - 2.5 * np.log10(ratio.model))
    assert mag.unit == "mag"
    with pytest.raises(ValueError, match="unit must be 'relative' or 'mag', not 'Jy'"):
        light_curve(spectra, fit, PASSBANDS[:2], unit="Jy")


def test_one_passband_needs_no_list(example):
    fit, spectra = example
    for one, label in (("SDSS g", "SDSS g"), ((750, 900), "750–900 nm"), ([(750, 900)],) * 2):
        found = light_curve(spectra, fit, one).passbands
        assert found == [label if isinstance(label, str) else "750–900 nm"]
    assert light_curve(spectra, fit, ["SDSS g", "SDSS r"]).passbands == ["SDSS g", "SDSS r"]
    for bad, message in (([], "at least one"), ([5], "not a passband"), ((1, 2, 3), "passband")):
        with pytest.raises(ValueError, match=message):
            light_curve(spectra, fit, bad)


def eclipses(epoch, period, duration, secondary):
    """Two V-shaped eclipses of 50% and 25%."""

    def ratio(w, time):
        phase, light = (np.asarray(time) - epoch) / period, 1.0
        for centre, depth in ((0.0, 0.5), (secondary, 0.25)):
            if centre is not None:
                x = 2 * np.abs((phase - centre + 0.5) % 1 - 0.5) / duration
                light = light - depth * np.clip(1 - x, 0, 1) ** 0.8
        return np.broadcast_to(light[:, None], (len(light), len(w)))

    return ratio


@pytest.mark.parametrize("secondary", [0.5, 0.42, None])
def test_eclipses_are_found_from_a_period(secondary):
    period, epoch, duration = 1.7, 2500.3, 0.13
    spectra, truth = make_spectra(
        gaia_like_times(45, seed=3), eclipses(epoch, period, duration, secondary), seed=3
    )
    steady = replace(make_fit()[0].steady, coefficients=truth["coefficients"])
    found = find_eclipses(spectra, steady, period, epoch + 0.02 * period)
    assert found.epoch == pytest.approx(epoch, abs=0.01 * period)
    assert 0.8 * duration < found.duration < 1.6 * duration  # to the ends of a V, which are faint
    if secondary is None:
        assert found.secondary_phase is None
    else:
        assert found.secondary_phase == pytest.approx(secondary, abs=0.012)
    given = find_eclipses(spectra, steady, period, epoch, 0.1, secondary, fixed_epoch=True)
    assert (given.epoch, given.duration) == (epoch, 0.1)


@pytest.mark.parametrize(
    ("star", "period", "epoch", "secondary", "duration"),
    [
        ("close", 0.5359188339, 3057.08858, 0.5, 0.27),  # 544743587681792, once found at 0.45
        ("v442_cyg", 2.3859466104, 2825.66819, 0.5, 0.114),
        ("eccentric", 2.3469743954, 2780.29922, 0.298, 0.081),  # 2031022212482338048
    ],
)
def test_eclipses_in_real_light_curves(star, period, epoch, secondary, duration):
    """Gaia's own values, for the brightness that VariXP measures in three stars."""
    time, flux, variance = np.load(Path(__file__).parent / "data" / "eclipses.npz")[star]
    curve = eclipses_module._Brightness(time, flux, variance)
    found = eclipses_module.search_eclipses(curve, period, epoch + 0.03 * period)
    assert found.epoch == pytest.approx(epoch, abs=0.01 * period)
    assert found.secondary_phase == pytest.approx(secondary, abs=0.01)
    assert found.duration == pytest.approx(duration, rel=0.15)  # one for both eclipses
    # A phase that is given is taken as it is, whatever its cycle and however close.
    again = eclipses_module.search_eclipses(curve, period, epoch, 0.4, secondary - 1, True)
    assert (again.epoch, again.duration) == (epoch, 0.4)
    assert again.secondary_phase == pytest.approx(secondary)


@pytest.mark.parametrize(("period", "typed"), [(0.248379, 0.25), (0.2437, 0.24), (1.6934, 1.69)])
def test_period_is_found_within_its_rounding(period, typed):
    """Two digits leave hundreds of cycles open for a short period."""

    def pulsation(w, time):
        angle = 2 * np.pi * (np.asarray(time) - 2500.3) / period
        light = 1 + 0.1 * np.cos(angle) + 0.04 * np.cos(2 * angle + 1)
        return np.broadcast_to(light[:, None], (len(light), len(w)))

    spectra, truth = make_spectra(gaia_like_times(45, seed=3), pulsation, seed=3)
    steady = replace(make_fit()[0].steady, coefficients=truth["coefficients"])
    found = refine_period(spectra, steady, typed)
    assert found.found and found.coarse and found.covered
    assert found.error < 1e-4 * period
    assert found.period == pytest.approx(period, abs=4 * found.error)
    assert not refine_period(spectra, steady, 0.2).covered  # thousands of cycles


def test_negative_light_has_no_magnitude_and_no_error(example):
    fit, spectra = example
    dark = [replace(s, flux=-s.flux) if s.transit_id == fit.transit_id[3] else s for s in spectra]
    curve = light_curve(dark, fit, PASSBANDS[:2], unit="mag")
    undefined = ~np.isfinite(curve.flux)
    assert undefined.any() and np.all(np.isnan(curve.error[undefined]))
    assert np.all(curve.error[~undefined] > 0)


def test_spectrum_at_phase_and_difference(example):
    fit, _ = example
    w = np.array([450.0, 850.0])
    steady = steady_flux(fit.steady, w).value
    faint, bright = (spectrum_at(fit, phase=p, wavelength=w) for p in (0.0, 0.25))
    # Close to, but not equal to, the product: the change acts before the flux calibration.
    expected = steady * fit.ratio(w, fit.timebasis.epoch)[0]
    np.testing.assert_allclose(faint.value, expected, rtol=5e-3)
    assert np.all((faint.low < faint.value) & (faint.value < faint.high))
    assert faint.unit == "W m-2 nm-1" and faint.supported
    change = difference_spectrum(fit, 0.25, 0.0, wavelength=w)
    np.testing.assert_allclose(change.value, faint.value - bright.value)
    assert np.all(change.high < 0)
    with pytest.raises(ValueError, match="either time or phase"):
        spectrum_at(fit)
    assert not spectrum_at(make_fit(supported=False)[0], phase=0.0).supported


def test_depth_of_a_star_that_was_dark_before():
    """Draws of a reference state near zero must not turn a gain into a loss of over 100%."""
    rng = np.random.default_rng(0)

    def light(wavelength, time):  # hardly any at day 0, plenty at day 100
        return np.where(np.atleast_1d(time)[:, None] > 50, 3.0, 0.02) * np.ones(len(wavelength))

    def reference_ratio(wavelength, draws=False):
        noise = 0.03 * rng.standard_normal((400, 1)) if draws else 0.0
        return light(wavelength, 0.0)[0] + noise

    fit = SimpleNamespace(
        timebasis=SimpleNamespace(periodic=False, time_of=lambda x: x),
        ratio=light,
        ratio_draws=lambda w, t: np.repeat(light(w, t)[None], 400, axis=0),
        reference_ratio=reference_ratio,
        verdict=SimpleNamespace(supported=True),
    )
    (risen,) = depth_spectra(fit, [100.0])
    assert np.all(risen.low <= risen.value) and np.all(risen.value <= risen.high)
    assert np.all(risen.high < -50)  # surely many times brighter
    (same,) = depth_spectra(fit, [0.0])
    assert np.all(same.high <= 1)


def test_depth_spectra_recover_true_depths(example):
    fit, _ = example
    depths = depth_spectra(fit)
    centres = [d.coordinate for d in depths]
    np.testing.assert_allclose(centres, [0.0, 0.5], atol=0.01)
    for d, phase in zip(depths, (0.0, 0.5), strict=True):
        state = fit.ratio(d.wavelength, fit.timebasis.time_of(phase))[0]
        truth = 1 - state / fit.reference_ratio(d.wavelength)
        np.testing.assert_allclose(d.value, truth, atol=1e-3)
        assert np.all((d.low < truth) & (truth < d.high))
    assert depths[0].value.mean() > depths[1].value.mean()
    assert depths[0].value[0] > depths[0].value[-1]
    assert depth_spectra(fit, centres=[0.25])[0].value.mean() < 0.02


def test_periodogram_finds_period_and_warns_about_half(example):
    fit, spectra = example
    p = chromatic_periodogram(spectra, fit.steady)
    orbit = 1 / fit.timebasis.period
    assert abs(p.best_frequency / (2 * orbit) - 1) < 1e-4
    assert abs(p.aliases[0][0] / orbit - 1) < 1e-4 and "half" in p.aliases[0][1]
    assert p.frequency[-1] >= 10 and 0 <= p.colour.min() and p.total.max() <= 1
    assert p.false_alarm < 1e-3


def test_periodogram_of_constant_star_is_not_significant():
    spectra, truth = make_spectra(gaia_like_times(seed=5), seed=5)
    steady = replace(make_fit()[0].steady, coefficients=truth["coefficients"])
    assert chromatic_periodogram(spectra, steady, 0.01, 6.0).false_alarm > 0.02
