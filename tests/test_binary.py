"""Both stars of an eclipsing binary, offline: black bodies stand in for the model atmospheres."""

import copy

import matplotlib.pyplot as plt
import numpy as np
import pytest

import varixp as vx
from varixp.cli import main
from varixp.core import BANDS, BandSpectrum, SteadySpectrum
from varixp.dispersion import design_matrix, to_wavelength
from varixp.model import fit_ratio
from varixp.products.spectra import calibrated_bases
from varixp.sed import AtmosphereGrid, CoefficientData, fit_binary
from varixp.sed.atmospheres import OPTICAL
from varixp.sed.binary import (
    ORBIT,
    RATIO_UNKNOWN,
    SIZE_UNKNOWN,
    TEFF_UNKNOWN,
    BinaryModel,
    limb_weights,
    usual_mass,
)
from varixp.sed.dust import extinction_curve
from varixp.sed.fit import PARSEC, R_SUN, SUN_LOGG
from varixp.sed.orbit import hidden, limb_darkening, separation
from varixp.sed.response import response
from varixp.simulate import _response, gaia_like_times

TEFF, RADIUS = np.array([6500.0, 5200.0]), np.array([1.5, 0.95])
MASS = 10 ** usual_mass(np.log10(TEFF), np.log10(RADIUS))
PERIOD, EPOCH, COS_I, A0, DISTANCE = 2.7, 1700.0, 0.03, 0.3, 250.0
AXIS = ORBIT * (MASS.sum() * PERIOD**2) ** (1 / 3)
DURATION = 1.1 * RADIUS.sum() / AXIS / np.pi
PIECES = {"bp": slice(0, 51), "rp": slice(51, 106)}


@pytest.fixture(scope="module")
def grid():
    w = np.r_[OPTICAL, np.arange(1210.0, 6000, 20)]
    teff = np.arange(3500.0, 12001, 250)
    x = 1.4388e7 / w  # nm K
    flux = np.log(3.7418e29 / w**5 / np.expm1(x / teff[:, None])) - np.log(1e9)  # per nm
    flux = np.broadcast_to(flux[:, None, None], (len(teff), 4, 3, len(w))).copy()
    axes = np.array([2.0, 3.0, 4.0, 5.0]), np.array([-1.0, 0.0, 0.5])
    return AtmosphereGrid.from_models(w, teff, *axes, flux, name="black bodies")


def star_light(grid):
    """Coefficients of both stars, and of what each hidden part of them takes away."""
    logg = SUN_LOGG + np.log10(MASS) - 2 * np.log10(RADIUS)
    flux = grid.flux(TEFF, logg, 0.0)[:, : len(OPTICAL)]
    flux = flux * 10 ** (-0.4 * A0 * extinction_curve(OPTICAL))
    flux = flux * (RADIUS[:, None] * R_SUN / PARSEC / DISTANCE) ** 2
    parts = flux[:, None] * limb_weights(np.log(TEFF), logg, OPTICAL)
    return flux @ response().matrix.T, parts @ response().matrix.T


def make_binary(grid, seed=1, noise=0.004, third=0.0):
    """Transits, their G brightness and the pattern of eclipses.

    ``third`` is the light of a third star of 3,600 K, relative to both others at 800 nm.
    """
    rng = np.random.default_rng(seed)
    whole, parts = star_light(grid)
    cool = grid.flux(3600, 4.5, 0.0)[0, : len(OPTICAL)] @ response().matrix.T
    at_800 = calibrated_bases(np.array([790.0, 800.0, 810.0]))[:, 1]
    whole = np.vstack([whole, third * cool * (whole.sum(axis=0) @ at_800) / (cool @ at_800)])
    time = gaia_like_times(40, seed=seed)
    for centre in (0.0, 0.5):  # some transits must fall into each eclipse
        cycles = rng.integers(0, 600, 5)
        time = np.r_[
            time, EPOCH + PERIOD * (cycles + centre + DURATION * rng.uniform(-0.4, 0.4, 5))
        ]
    time = np.sort(time)
    distance, second_in_front = separation(((time - EPOCH) / PERIOD)[None], COS_I, 0.0, 0.0)
    left = np.repeat(whole.sum(axis=0)[None], len(time), axis=0)
    for k in (0, 1):
        behind = second_in_front[0] if k == 0 else ~second_in_front[0]
        z = np.where(behind, distance[0] * AXIS / RADIUS[k], 99.0)
        left = left - hidden(z, np.full(len(z), RADIUS[1 - k] / RADIUS[k])) @ parts[k]
    spectra, g = [], {}
    for i, t in enumerate(time):
        for band in BANDS:
            pwl = np.arange(60) + rng.uniform(-0.5, 0.5)
            u = np.linspace(pwl[0] - 5, pwl[-1] + 5, 167)
            basis, seen = design_matrix(band, u), _response(pwl, u, 1.2, 0.0)
            flux = seen @ basis @ left[i, PIECES[band]]
            error = np.full(60, noise * flux.max())
            spectra.append(
                BandSpectrum(
                    transit_id=i,
                    band=band,
                    time=float(t),
                    pwl=pwl,
                    wavelength=to_wavelength(band, pwl),
                    flux=flux + error * rng.standard_normal(60),
                    error=error,
                    good=np.ones(60, bool),
                    dpac_masked=np.zeros(60, bool),
                    response=seen,
                    u=u,
                    u_wavelength=to_wavelength(band, u),
                    basis=basis,
                )
            )
        g[i] = (left[i] @ g_response() / (whole.sum(axis=0) @ g_response()), 0.001)
    total = {b: whole.sum(axis=0)[PIECES[b]] for b in BANDS}
    error = {b: 1e-3 * np.abs(total[b]).max() for b in BANDS}
    steady = SteadySpectrum(
        source_id=1,
        coefficients=total,
        covariances={b: error[b] ** 2 * np.eye(len(total[b])) for b in BANDS},
        floor=dict.fromkeys(BANDS, 0.002),
        scales={b: dict.fromkeys(range(len(time)), 1.0) for b in BANDS},
    )
    return spectra, steady, g, vx.Eclipses(PERIOD, EPOCH, DURATION)


def g_response():
    from varixp.model.reduction import _g_integrals

    return np.concatenate([_g_integrals()[b] for b in BANDS])


@pytest.fixture(scope="module")
def pair(grid):
    spectra, steady, g, basis = make_binary(grid)
    fit = fit_ratio(spectra, steady, basis, anchor=g, n_null=19)
    data = CoefficientData.from_steady(fit.steady)
    parallax = (1000 / DISTANCE, 0.03)
    return fit_binary(spectra, fit, data, g, parallax, grid=grid, n_steps=300)


def test_hidden_light_matches_exact_results():
    whole = [1, 1 / 3, 1 / 6]
    np.testing.assert_allclose(hidden(np.array([0.2]), np.array([1.3]))[0], whole, atol=1e-9)
    assert not hidden(np.array([1.31]), np.array([0.3])).any()
    small = hidden(np.array([0.3]), np.array([0.2]))[0]
    assert small[0] == pytest.approx(0.04, abs=1e-6)  # all of the small disc is in front
    # Two equal discs, one radius apart, share an area of 2 pi / 3 - sqrt(3) / 2.
    shared = hidden(np.array([1.0]), np.array([1.0]))[0, 0] * np.pi
    assert shared == pytest.approx(2 * np.pi / 3 - np.sqrt(3) / 2, abs=1e-6)


@pytest.mark.parametrize(("z", "k"), [(0.8, 0.3), (0.6, 1.3), (1.5, 1.0), (0.7, 0.7), (1.9, 1.2)])
def test_hidden_light_matches_brute_force(z, k):
    x = np.linspace(-1, 1, 1501)
    a, b = np.meshgrid(x, x)
    disc = a**2 + b**2 < 1
    covered = disc & ((a - z) ** 2 + b**2 < k**2)
    edge = 1 - np.sqrt(np.clip(1 - a**2 - b**2, 0, None))
    expected = [np.sum(edge[covered] ** n) / disc.sum() for n in (0, 1, 2)]
    np.testing.assert_allclose(hidden(np.array([z]), np.array([k]))[0], expected, atol=2e-4)


def test_eclipses_fall_where_the_orbit_puts_them():
    phase = np.linspace(-0.25, 0.75, 20001)[None]
    for e_cos, e_sin in ((0.0, 0.0), (0.2, 0.1), (-0.1, 0.4)):
        distance, second_in_front = separation(phase, 0.0, e_cos, e_sin)
        first = phase[0, np.where(second_in_front, distance, 9).argmin()]
        second = phase[0, np.where(~second_in_front, distance, 9).argmin()]
        assert first == pytest.approx(0, abs=1e-3)
        e = np.hypot(e_cos, e_sin)
        x = np.pi + 2 * np.arctan(e_cos / np.sqrt(1 - e**2))  # Hilditch (2001)
        exact = (x - np.sin(x)) / (2 * np.pi) if e else 0.5
        if e_sin == 0 or abs(e_cos) < 1e-9:
            assert second == pytest.approx(exact, abs=1e-3)
        else:
            assert second == pytest.approx(0.5 + 2 * e_cos / np.pi, abs=0.03)
    middle, _ = separation(np.array([[0.0, 0.25, 0.5]]), 0.1, 0.0, 0.0)
    np.testing.assert_allclose(middle[0], [0.1, 1.0, 0.1], atol=1e-9)


def test_limb_darkening_is_stronger_in_blue_and_in_cool_stars():
    a, b = limb_darkening(np.log([5750.0]), 4.5, [545.0])[0, :, 0]
    assert (a, b) == (pytest.approx(0.465), pytest.approx(0.2565))  # Claret & Bloemen (2011), V
    ab = limb_darkening(np.log([4500.0, 9000.0]), [4.5, 4.0], [450.0, 800.0])
    strength = ab.sum(axis=1)
    assert np.all(strength[:, 0] > strength[:, 1])
    assert np.all(strength[0] > strength[1])


def test_both_stars_are_recovered(pair):
    for name, value, most in (
        ("teff1", TEFF[0], 0.03),
        ("teff2", TEFF[1], 0.03),
        ("teff_ratio", TEFF[1] / TEFF[0], 0.015),
        ("radius1", RADIUS[0], 0.08),
        ("radius2", RADIUS[1], 0.12),
        ("distance", DISTANCE, 0.03),
    ):
        middle, low, high = pair.summary[name]
        assert middle == pytest.approx(value, rel=most), name
        assert abs(middle - value) < 3.5 * max(high - middle, middle - low), name
    assert pair["a0"] == pytest.approx(A0, abs=0.12)
    assert pair["inclination"] == pytest.approx(np.degrees(np.arccos(COS_I)), abs=1.5)
    assert pair["eccentricity"] < 0.03
    text = str(pair)
    assert "Star 1" in text and "Rsun" in text


def test_search_does_not_rely_on_the_listed_second_eclipse(pair, monkeypatch):
    """Gaia may list the edge of the second eclipse, which then looks shallow. UZ Dra is a case."""
    model = copy.copy(pair.model)
    model.single = copy.copy(model.single)
    model.secondary = 0.5 + 0.55 * DURATION
    starts = []
    best = pair.best
    monkeypatch.setattr(model, "_least_squares", lambda p, *_: (starts.append(p), best)[1])
    model.optimise()
    e_cos = np.array([p[10] for p in starts])
    round_orbit = np.abs(e_cos) < 1e-9
    assert round_orbit.any() and (e_cos > 0.5 * DURATION).any()
    assert any(p[1] - p[0] > np.log(0.95) for p in np.array(starts)[round_orbit])  # alike stars


def test_search_also_tries_other_dust_than_given(grid, pair):
    spectra, steady, g, basis = make_binary(grid)
    fit = fit_ratio(spectra, steady, basis, anchor=g, n_null=19)
    data = CoefficientData.from_steady(fit.steady)
    parallax, metallicity = (1000 / DISTANCE, 0.03), (0.0, 0.2)
    model = BinaryModel(spectra, fit, data, g, parallax, None, (2.0, 0.05), metallicity, 3.1, grid)
    dust = [p[3] for p in model.alone]
    assert dust[0] == pytest.approx(2.0, abs=0.2)
    assert min(dust) == pytest.approx(A0, abs=0.2)


def test_errors_include_what_a_fit_cannot_know(pair):
    def error(name):
        middle, low, high = pair.summary[name]
        return (high - low) / 2 / middle

    for k in (1, 2):
        assert TEFF_UNKNOWN < error(f"teff{k}") < 2 * TEFF_UNKNOWN
        assert error(f"radius{k}") > np.hypot(SIZE_UNKNOWN, RATIO_UNKNOWN / 2)
    assert error("teff_ratio") < TEFF_UNKNOWN / 2  # both temperatures are off together
    assert error("radius_ratio") > RATIO_UNKNOWN
    radius, teff = pair.samples["radius1"], pair.samples["teff1"]
    np.testing.assert_allclose(pair.samples["luminosity1"], radius**2 * (teff / 5772) ** 4)


def test_figure_of_a_binary(pair, tmp_path):
    figure = vx.plot.plot_binary(pair)
    written = " ".join(t.get_text() for t in figure.findobj(plt.Text))
    assert "Star 1 eclipsed" in written and "Light of each star" in written
    assert f"{pair['teff1']:,.0f}" in written
    assert vx.plot.save(figure, tmp_path / "pair.png").stat().st_size > 20_000
    plt.close(figure)


def test_half_the_true_period_is_noticed(pair):
    from varixp.sed.binary import _warnings

    alike = copy.copy(pair)
    alike.model = copy.copy(pair.model)
    alike.model.secondary = None
    alike.model.g = np.where(pair.model._depth(pair.model.g_time) > 0.5, 0.6, 1.0)
    found = " ".join(_warnings(alike))
    assert "twice as long" in found and f"{2 * PERIOD:.6g} days" in found
    assert "twice as long" not in " ".join(pair.warnings)


def test_cool_third_star_is_noticed(grid, pair):
    from varixp.sed.binary import _warnings

    assert "third star" not in " ".join(pair.warnings)
    spectra, steady, g, basis = make_binary(grid, third=3.0)
    blended = copy.copy(pair)
    blended.fit = fit_ratio(spectra, steady, basis, anchor=g, n_null=19)
    assert "cool third star" in " ".join(_warnings(blended))


def test_doubled_period_keeps_the_eclipses():
    half = vx.Eclipses(PERIOD / 2, EPOCH, 2 * DURATION, None)
    full = half.doubled()
    assert (full.period, full.epoch, full.duration) == (PERIOD, EPOCH, DURATION)
    assert full.secondary_phase == 0.5


def test_command_line_fits_both_stars(pair, monkeypatch, tmp_path, capsys):
    used = []

    class Star:
        source_id = 1

        def timebasis(self):
            return vx.Eclipses(PERIOD, EPOCH, DURATION, None)

        def fit(self, basis):
            used.append(basis)
            return self

        def binary_parameters(self, extinction):
            used.append(extinction)
            return pair

    monkeypatch.setattr(vx, "load", lambda *a, **k: Star())
    options = ["--double-period", "--extinction", "0.3", "0.05", "--out", str(tmp_path)]
    assert main(["binary", "1", *options]) == 0
    assert used[0].period == 2 * PERIOD and used[1] == (0.3, 0.05)
    assert "Star 2" in capsys.readouterr().out
    assert (tmp_path / "gaia_dr4_1_binary.png").exists()
    plt.close("all")


def test_other_patterns_are_refused(pair):
    fit = copy.copy(pair.fit)
    fit.timebasis = vx.Periodic(PERIOD)
    with pytest.raises(ValueError, match="Eclipses"):
        fit_binary([], fit, pair.model.single.data)
