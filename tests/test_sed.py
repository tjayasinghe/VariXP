"""Stellar parameters, offline: black bodies stand in for the downloaded model atmospheres."""

import copy
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import varixp as vx
from varixp.samples import FOLDER
from varixp.sed import (
    AtmosphereGrid,
    CoefficientData,
    InfraredData,
    MapExtinction,
    extinction_curve,
    fit_star,
)
from varixp.sed.atmospheres import OPTICAL
from varixp.sed.fit import NO_RADIUS, PARSEC, R_SUN, StarModel, sample, with_limits
from varixp.sed.infrared import ZERO_FLUX, filter_matrix
from varixp.sed.response import response

PARALLAX = (5.0, 0.02)  # mas, 200 pc
TRUTH = np.array([np.log(6000), 4.4, 0.0, 0.4, np.log(1.1 * R_SUN / (200 * PARSEC)), np.log(200)])


@pytest.fixture(scope="module")
def grid():
    return black_bodies(np.arange(3500.0, 12001, 250))


@pytest.fixture(scope="module")
def hot_grid():
    return black_bodies(np.geomspace(3500, 50000, 45))


def black_bodies(teff):
    w = np.r_[OPTICAL, np.arange(1210.0, 6000, 20)]
    logg, z = np.array([2.0, 3.0, 4.0, 5.0]), np.array([-1.0, 0.0, 0.5])
    x = 1.4388e7 / w  # nm K
    flux = np.log(3.7418e29 / w**5 / np.expm1(x / teff[:, None])) - np.log(1e9) - 9 * np.log(10)
    flux = np.broadcast_to(flux[:, None, None], (len(teff), 4, 3, len(w))).copy()
    line = np.exp(-0.5 * ((w - 430) / 6) ** 2)  # stronger in metal-rich stars
    flux -= 0.15 * (1 + z[:, None]) * line
    flux[teff > 9000, 0] = np.nan  # hot stars of low gravity do not exist
    return AtmosphereGrid.from_models(w, teff, logg, z, flux, name="black bodies")


def observed(grid, p=TRUTH, noise=2e-4, seed=0):
    model = StarModel(CoefficientData(np.zeros(106), np.eye(106)), PARALLAX, grid=grid)
    c = model.operator[:106] @ model.flux(p)[0]
    error = noise * np.repeat([np.abs(c[:51]).max(), np.abs(c[51:]).max()], [51, 55])
    noisy = c + error * np.random.default_rng(seed).standard_normal(106)
    return CoefficientData(noisy, np.diag(error**2)), model


def test_extinction_curve():
    assert extinction_curve(541.4) == pytest.approx(1)
    blue, visual, infrared = extinction_curve([440, 550, 2200])
    assert blue / visual == pytest.approx(1.32, abs=0.04)
    assert infrared / visual == pytest.approx(0.11, abs=0.02)
    assert np.all(np.diff(extinction_curve(np.arange(300, 6000, 10.0))) < 0)
    assert extinction_curve(400, rv=5) < extinction_curve(400, rv=3.1)
    with pytest.raises(ValueError, match="270"):
        extinction_curve(200)


def test_grid_interpolates_and_knows_its_limits(grid):
    x = 1.4388e7 / grid.wavelength
    exact = np.expm1(x / 6000) / np.expm1(x / 6120)
    ratio = grid.flux(6120, 4.4, 0.0)[0] / grid.flux(6000, 4.4, 0.0)[0]
    np.testing.assert_allclose(ratio, exact, rtol=1e-3)
    assert np.isnan(grid.flux(13000, 4.0, 0.0)).all()
    assert np.isnan(grid.flux(10000, 2.5, 0.0)).all()
    assert np.isfinite(grid.flux(10000, 2.5, 0.0, extend=True)).all()
    assert np.isfinite(grid.flux([6000, 7000], 2.0, 0.0)).all()  # exactly at a node


def test_response_and_calibration_are_inverse():
    """A smooth spectrum survives the trip through ESA's simulator and ESA's calibration."""
    flux = 1e-15 * np.exp(-(((OPTICAL - 650) / 400) ** 2))
    w = np.r_[np.arange(420.0, 625, 5), np.arange(690.0, 980, 5)]
    back = (response().matrix @ flux) @ vx.products.spectra.calibrated_bases(w)
    np.testing.assert_allclose(back, np.interp(w, OPTICAL, flux), rtol=0.03)
    spread = np.sqrt(np.diag(response().covariance(flux)))
    assert 1e-4 < spread[0] / np.abs(response().matrix @ flux)[0] < 1e-2


def test_a_damaged_response_is_made_again(tmp_path, monkeypatch):
    from varixp.sed import response as module

    def build(path):
        with path.open("wb") as file:
            np.savez(file, matrix=np.eye(2), modes=np.zeros((1, 2, 2), np.float32))

    monkeypatch.setenv("VARIXP_CACHE", str(tmp_path))
    monkeypatch.setattr(module, "_build", build)
    read = module.response.__wrapped__  # without the copy in memory
    assert read().matrix.shape == (2, 2)
    path = next(tmp_path.rglob("*.npz"))
    path.write_bytes(path.read_bytes()[:100])
    with pytest.warns(UserWarning, match="damaged"):
        assert read().matrix.shape == (2, 2)


def test_filters_average_a_spectrum():
    w = np.arange(1000.0, 6000, 5)
    matrix = filter_matrix(tuple(ZERO_FLUX), w)
    np.testing.assert_allclose(matrix.sum(axis=1), 1)
    np.testing.assert_allclose(matrix @ w, [1241, 1651, 2166, 3400, 4650], rtol=0.01)
    assert InfraredData.from_magnitudes({"J": (np.nan, 0.1)}) is None
    some = InfraredData.from_magnitudes({"J": (10.0, 0.02), "H": (9.8, np.nan)})
    assert some.names == ("J",)
    assert some.flux[0] == pytest.approx(ZERO_FLUX["J"] * 1e-4)


def test_star_is_recovered(grid, tmp_path):
    data, model = observed(grid)
    bands = model.flux(TRUTH)[0][-len(ZERO_FLUX) :]
    magnitudes = {
        name: (-2.5 * np.log10(f / zero), 0.02)
        for (name, zero), f in zip(ZERO_FLUX.items(), bands, strict=True)
    }
    star = fit_star(
        data, PARALLAX, InfraredData.from_magnitudes(magnitudes), grid=grid, n_steps=400
    )
    for name, truth in {"teff": 6000, "a0": 0.4, "radius": 1.1, "distance": 200}.items():
        middle, low, high = star.summary[name]
        assert abs(middle - truth) < 1.5 * (high - low), name
    assert star["radius"] == pytest.approx(1.1, rel=0.05)
    assert star["luminosity"] == pytest.approx(1.21 * (6000 / 5772) ** 4, rel=0.12)
    assert "Temperature" in str(star)
    assert not star.warnings
    figure = vx.plot.plot_parameters(star, {"teff": 6050, "a0": 0.5})
    plt.close(figure)
    report = vx.sample().fit().report(tmp_path / "a.html", animation=False, parameters=star)
    page = report.read_text("utf-8")
    assert "Temperature, radius and luminosity</h2>" in page  # the figure
    assert "Temperature, radius and luminosity</summary>" in page  # the table


def test_radius_needs_a_parallax(grid):
    data, _ = observed(grid)
    star = fit_star(data, (0.1, 0.1), grid=grid, n_steps=60)
    assert "radius" not in star.summary
    assert "luminosity" not in star.summary
    assert NO_RADIUS in str(star)
    assert star["angular_radius"] == pytest.approx(np.exp(TRUTH[4]), rel=0.1)


def test_known_extinction_is_respected(grid):
    data, _ = observed(grid)
    star = fit_star(data, PARALLAX, extinction=(0.4, 0.01), grid=grid, n_steps=300)
    assert star["a0"] == pytest.approx(0.4, abs=0.03)
    assert star["teff"] == pytest.approx(6000, rel=0.02)


def test_spectrum_may_overrule_the_dust_map_only_where_the_map_is_weak(grid):
    _, model = observed(grid)
    a0, warm, cool = np.array([0.4, 0.45, 5.4]), np.log(6000), np.log(3700)
    model.extinction = (0.4, 0.1)
    firm = model.off_known_dust(a0, warm)
    np.testing.assert_allclose(firm, [0, 0.5, 50], atol=1e-9)
    np.testing.assert_allclose(model.off_known_dust(a0, cool), firm)  # a value given by the user
    model.extinction = MapExtinction(0.4, 0.1, False)
    np.testing.assert_allclose(model.off_known_dust(a0, warm), firm, rtol=1e-3)
    loose = model.off_known_dust(a0, cool)
    assert loose[1] == pytest.approx(0.5, rel=0.02) and loose[2] < 6
    model.extinction = MapExtinction(2.4, 0.1, False)
    assert model.off_known_dust(np.array([7.4]), warm)[0] == pytest.approx(loose[2], rel=0.01)


def test_dust_map_is_used_in_the_fit(grid):
    data, _ = observed(grid)
    free = fit_star(data, PARALLAX, grid=grid, n_steps=200)
    held = fit_star(data, PARALLAX, extinction=MapExtinction(0.4, 0.03, False), grid=grid,
                    n_steps=200)  # fmt: skip
    assert held["a0"] == pytest.approx(0.4, abs=0.05)
    widths = [star.summary["teff"][2] - star.summary["teff"][1] for star in (free, held)]
    assert widths[1] < widths[0]


def test_ambiguous_temperature_is_reported(grid):
    """A very noisy spectrum far away, where much dust is possible."""
    data, _ = observed(grid, noise=0.1, seed=2)
    far = (0.3, 0.01)
    star = fit_star(data, far, grid=grid, n_steps=200)
    said = next(w for w in star.warnings if "very different temperatures" in w)
    assert said.endswith("Give `extinction`, or let VariXP use its dust map.")
    vague = MapExtinction(0.4, 3.0, False)
    star = fit_star(data, far, extinction=vague, grid=grid, n_steps=200)
    said = next(w for w in star.warnings if "very different temperatures" in w)
    assert said.endswith("Give `extinction`.")  # it has used the map
    for dust in ((0.4, 0.02), MapExtinction(0.4, 0.05, False)):
        star = fit_star(data, far, extinction=dust, grid=grid, n_steps=200)
        assert not any("very different temperatures" in w for w in star.warnings)


def test_star_outside_the_grid_is_reported(grid):
    p = TRUTH.copy()
    p[0], p[3] = np.log(3510), 0.0
    data, _ = observed(grid, p)
    star = fit_star(data, PARALLAX, extinction=(0.0, 0.01), grid=grid, n_steps=200)
    assert any("cooler" in w for w in star.warnings)


def test_pulsation_is_recovered(grid):
    """A pulsating model star, with the noise, sampling and instrument of a real quiet star."""
    options = {"calibration": FOLDER / "calibration.h5", "use_archive": False}
    epochs = vx.io.read_epochs(FOLDER / "quiet_star_spectra.parquet")
    source, period = vx.Source(epochs, **options), 0.7313
    steady = source.steady
    real = CoefficientData.from_steady(steady)
    model, p0 = StarModel(real, PARALLAX, grid=grid), TRUTH.copy()
    p0[4] += 0.5 * np.log(real.coefficients[0] / (model.operator[0] @ model.flux(p0)[0]))

    def state(phase):
        turn = 2 * np.pi * np.atleast_1d(phase)
        teff, size = 1 + 0.04 * np.cos(turn), 1 + 0.03 * np.sin(turn)
        p = np.repeat(p0[None], len(turn), axis=0)
        p[:, 0] += np.log(teff)
        p[:, 4] += np.log(size)
        return 6000 * teff, size, model.flux(p) @ model.operator[:106].T

    spectra = []
    for s in source.spectra:
        change = state(s.time / period)[2][0] - real.coefficients
        part = change[:51] if s.band == "bp" else change[51:]
        matrix = steady.to_official.get(s.band)
        part = part if matrix is None else np.linalg.solve(matrix, part)
        new = copy.copy(s)
        scale = steady.scales[s.band].get(s.transit_id, 1.0)
        new.flux = s.flux + scale * (s.response @ (s.basis @ part))
        spectra.append(new)
    star = vx.Source(epochs, **options)
    star.__dict__["spectra"] = spectra
    result = star.fit(vx.Periodic(period, epoch=0.0, harmonics=2))
    cycle = result.parameters(star.parameters(parallax=PARALLAX, extinction=(0.4, 0.02), grid=grid))
    teff, size, _ = state(cycle.coordinate)
    assert cycle.amplitude["teff"][0] == pytest.approx(np.ptp(teff), rel=0.1)
    assert cycle.amplitude["radius"][0] == pytest.approx(np.ptp(size), rel=0.2)
    assert np.std(cycle.teff[0] - teff) < 0.004 * 6000
    assert cycle.teff[0].mean() == pytest.approx(6000, rel=0.02)
    assert np.corrcoef(cycle.radius[0], size)[0, 1] > 0.97
    assert "Temperature" in str(cycle)
    plt.close(vx.plot.plot_cycle(cycle))


def test_unsupported_change_is_said_so(grid):
    fit, _ = vx.simulate.make_fit(supported=False)
    fit = replace(fit, verdict=replace(fit.verdict, sharp=True))
    data = CoefficientData.from_steady(fit.steady)
    star = fit_star(data, PARALLAX, grid=grid, n_steps=60)
    cycle = vx.sed.fit_cycle(fit, star, n=10)
    assert any("do not support" in w for w in cycle.warnings)
    assert any("not smooth" in w for w in cycle.warnings)


def test_infrared_measurements_are_filtered(monkeypatch, tmp_path):
    monkeypatch.setenv("VARIXP_CACHE", str(tmp_path))

    def tap(query):
        if "dr3_neighbourhood" in query:
            return pd.DataFrame({"dr3_source_id": [1], "angular_distance": [5.0]})
        if "tmass" in query:
            row = {"j_m": 10.0, "j_msigcom": 0.02, "h_m": 9.8, "h_msigcom": np.nan}
            return pd.DataFrame([{**row, "ks_m": 9.7, "ks_msigcom": 0.02, "ph_qual": "AAU",
                                  "cc_flags": 0}])  # fmt: skip
        row = {
            "w1mpro": 9.6,
            "w1mpro_error": 0.02,
            "w2mpro": 9.6,
            "w2mpro_error": 0.02,
        }
        return pd.DataFrame([{**row, "ph_qual": "AAUU", "cc_flags": "0h00"}])

    monkeypatch.setattr(vx.io.archive, "tap", tap)
    assert vx.io.fetch_infrared(1) == {"J": [10.0, 0.02], "W1": [9.6, 0.02]}


@pytest.mark.network
def test_real_star_agrees_with_esa():
    star = vx.Source(vx.io.read_epochs(FOLDER / "quiet_star_spectra.parquet"))
    mine, esa = star.parameters(), star.esa_parameters
    assert mine["teff"] == pytest.approx(esa["teff"], rel=0.04)
    assert mine["a0"] == pytest.approx(esa["a0"], abs=0.2)
    assert mine["radius"] == pytest.approx(esa["radius"], rel=0.12)


# ------------------------------------------------------------------- hot stars and rival solutions


def infrared_of(model, p):
    bands = model.flux(p)[0][-len(ZERO_FLUX) :]
    pairs = zip(ZERO_FLUX.items(), bands, strict=True)
    return InfraredData.from_magnitudes({n: (-2.5 * np.log10(f / z), 0.02) for (n, z), f in pairs})


@pytest.mark.parametrize(("teff", "a0"), [(12000, 8.0), (20000, 6.0), (30000, 6.0)])
def test_hot_stars_behind_much_dust_are_found(hot_grid, teff, a0):
    """Every start once had little dust, and such stars came out at 6000 to 7000 K."""
    size = np.log(4 * R_SUN / (200 * PARSEC))
    truth = np.array([np.log(teff), 4.2, 0.0, a0, size, np.log(200)])
    data, model = observed(hot_grid, truth, 1e-3)
    fit = StarModel(data, PARALLAX, infrared_of(model, truth), grid=hot_grid)
    best = fit.optimise()[0]
    assert fit._score(best) < fit._score(truth) + 1
    assert best[3] == pytest.approx(a0, abs=0.5)


def test_gravity_below_the_models_does_not_stop_the_fit(hot_grid):
    """The lowest gravity rises in steps with temperature. A fit once stopped at such a step."""
    lowest = np.interp(hot_grid.teff, [9000, 26000, 40000], [2.0, 3.0, 4.0])
    log_flux = hot_grid.log_flux.astype(float).copy()
    log_flux[lowest[:, None] > hot_grid.logg] = np.nan
    steps = AtmosphereGrid.from_models(
        hot_grid.wavelength, hot_grid.teff, hot_grid.logg, hot_grid.metallicity, log_flux
    )
    truth = TRUTH.copy()
    truth[[0, 1, 4]] = np.log(38000), 2.6, np.log(20 * R_SUN / (200 * PARSEC))
    data, model = observed(steps, truth, 1e-3)
    star = fit_star(data, PARALLAX, infrared_of(model, truth), grid=steps, n_steps=300)
    assert star["teff"] == pytest.approx(38000, rel=0.1)
    assert any("low gravity" in w for w in star.warnings)


@pytest.mark.parametrize("share", [0.001, 0.05, 0.3])
def test_walkers_share_out_rival_solutions_by_their_probability(share):
    """Two solutions once got half of the walkers each, however unlikely one of them was."""
    size, away = np.array([1.0, 0.5, 2.0, 1.0, 1.0]), np.array([12.0, 3, 0, 0, 0])

    def log_probability(p):
        one = -0.5 * np.sum((p / size) ** 2, axis=1) + np.log(1 - share)
        two = -0.5 * np.sum(((p - away) / size) ** 2, axis=1) + np.log(share)
        return np.logaddexp(one, two)

    rng = np.random.default_rng(1)
    chain = sample(log_probability, [np.zeros(5), away], 0.1, 3000, rng)[1000:]
    assert np.mean(chain[..., 0] > 6) == pytest.approx(share, rel=0.25, abs=0.001)
    mine = chain[chain[..., 0] < 6]
    np.testing.assert_allclose(mine.std(axis=0), size, rtol=0.08)


def test_cycle_that_leaves_the_models_says_so(grid):
    """One phase below the coolest model once turned every number into nan."""
    truth = TRUTH.copy()
    truth[0] = np.log(3620)
    data, _ = observed(grid, truth)
    star = fit_star(data, PARALLAX, grid=grid, n_steps=200)
    model = StarModel(data, PARALLAX, grid=grid)
    w = vx.sed.cycle.WAVELENGTH
    recorded = vx.products.spectra.calibrated_bases(w).T @ model.operator[:106]
    states = np.repeat(truth[None, :], 5, axis=0)
    states[:, 0] += np.log([1.0, 1.1, 1.05, 0.98, 0.967])
    light = np.log(model.flux(states) @ recorded.T)
    cooler = np.repeat((light - light[0] - 0.05 * np.arange(5)[:, None])[None], 8, axis=0)
    ln_teff, ln_size, low, high = vx.sed.cycle._follow(
        model, np.repeat(truth[None], 8, axis=0), cooler, w, np.full(len(w), 0.003)
    )
    assert np.isfinite(ln_teff).all()
    assert np.isfinite(ln_size).all()
    np.testing.assert_allclose(np.exp(ln_teff[0, :3]), np.exp(states[:3, 0]), rtol=0.01)
    assert not high.any()
    assert star["teff"] < 3800
    far = np.repeat((light - light[0])[None], 8, axis=0)
    far[:, 4] += 3 * (light[4] - light[0])
    *_, low, _ = vx.sed.cycle._follow(
        model, np.repeat(truth[None], 8, axis=0), far, w, np.full(len(w), 0.003)
    )
    assert low.tolist() == [False, False, False, False, True]


# ------------------------------------------------------------------------------------ bad input


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"extinction": (0.3, 0)}, "extinction .* error above zero"),
        ({"extinction": 0.3}, "extinction must be \\(value, error\\)"),
        ({"extinction": (-1, 0.1)}, "extinction must lie between 0 and 30"),
        ({"metallicity": (0, 0)}, "metallicity .* error above zero"),
        ({"metallicity": (-3, 0.1)}, "metallicity must lie between -1 and 0.5"),
        ({"parallax": (2.0, 0)}, "parallax .* error above zero"),
        ({"parallax": 2.0}, "parallax must be \\(value, error\\)"),
        ({"parallax": (np.nan, 0.1)}, "parallax"),
    ],
)
def test_impossible_measurements_are_refused(grid, options, message):
    data, _ = observed(grid)
    with pytest.raises(ValueError, match=message):
        fit_star(data, grid=grid, n_steps=10, **options)


def test_infrared_names_and_pairs_are_checked(grid):
    assert InfraredData.from_magnitudes({"K": (9.0, 0.02)}).names == ("Ks",)
    with pytest.raises(ValueError, match=r"no filter 'W5'.*J, H, Ks, W1, W2"):
        InfraredData.from_magnitudes({"W5": (9.0, 0.02)})
    with pytest.raises(ValueError, match=r"infrared\['J'\] must be \(magnitude, error\)"):
        InfraredData.from_magnitudes({"J": 9.0})


def test_models_may_end_in_the_optical(grid):
    n = len(OPTICAL)
    short = AtmosphereGrid.from_models(
        OPTICAL, grid.teff, grid.logg, grid.metallicity, grid.log_flux[..., :n]
    )
    data, model = observed(grid)
    star = fit_star(data, PARALLAX, grid=short, n_steps=100)
    assert star["teff"] == pytest.approx(6000, rel=0.03)
    with pytest.raises(ValueError, match="models end at 1200 nm"):
        fit_star(data, PARALLAX, infrared_of(model, TRUTH), grid=short)
    with pytest.raises(ValueError, match="at least 4 temperatures"):
        AtmosphereGrid.from_models(
            OPTICAL, grid.teff, grid.logg, [0.0], grid.log_flux[:, :, :1, :n]
        )
    with pytest.raises(ValueError, match="must start with"):
        AtmosphereGrid.from_models(
            OPTICAL[1:], grid.teff, grid.logg, grid.metallicity, grid.log_flux[..., 1:n]
        )


def test_large_errors_are_printed_with_fewer_decimals():
    assert with_limits((25738.261, 21620.0, 30886.0), 3) == "25738 +5148 -4118"
    assert with_limits((1.1, 1.08, 1.13), 3) == "1.100 +0.030 -0.020"
    assert with_limits((12.3, 11.9, 12.8), 3) == "12.30 +0.50 -0.40"
