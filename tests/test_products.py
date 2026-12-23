from dataclasses import replace

import numpy as np
import pytest

from varixp.core import BANDS
from varixp.products import (
    available_filters,
    chromatic_periodogram,
    depth_spectra,
    difference_spectrum,
    light_curve,
    spectrum_at,
    steady_flux,
)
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


def test_steady_flux_matches_gaiaxpy(example):
    import gaiaxpy as gx
    import pandas as pd

    steady = example[0].steady
    row = {"source_id": 1}
    for b in BANDS:
        row |= {
            f"{b}_coefficients": steady.coefficients[b],
            f"{b}_coefficient_covariances": steady.covariances[b],
            f"{b}_n_parameters": len(steady.coefficients[b]),
            f"{b}_standard_deviation": 1.0,
        }
    w = np.array([450.0, 638.0, 850.0])
    options = {"truncation": False, "save_file": False, "disable_info": True, "release": "dr4"}
    table, _ = gx.calibrate(pd.DataFrame([row]), sampling=w, **options)
    ours = steady_flux(steady, w)
    np.testing.assert_allclose(ours.value, table["flux"][0], rtol=1e-3)
    np.testing.assert_allclose(ours.high - ours.value, table["flux_error"][0], rtol=1e-2)
    np.testing.assert_allclose(steady_flux(steady, w[::-1]).value, ours.value[::-1])
    with pytest.raises(ValueError, match="XP coverage"):
        steady_flux(steady, [1100.0])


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
