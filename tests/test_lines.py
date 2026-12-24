"""Lines of known strength are added to simulated and to real transits, and must come back."""

import warnings
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from test_plot import check_text, words

import varixp as vx
from varixp import simulate
from varixp.core import BANDS, SteadySpectrum
from varixp.instrument import response_derivative
from varixp.model.timebases import Periodic
from varixp.plot.lines import plot_line
from varixp.products import lines as module
from varixp.products.lines import LINES, find_line, line_curve, recorded_line
from varixp.products.spectra import calibrated_bases
from varixp.samples import FOLDER
from varixp.sed.atmospheres import OPTICAL
from varixp.sed.response import response

TIME = simulate.gaia_like_times(seed=4)
PERIOD = 0.61


def black_body(temperature=5500.0, flux=1e-16):
    """DR4 coefficients of a black body with a flux of 1e-16 W m-2 nm-1 at 600 nm."""
    planck = OPTICAL**-5.0 / np.expm1(1.4388e7 / temperature / OPTICAL)
    planck *= flux / np.interp(600, OPTICAL, planck)
    return dict(zip(BANDS, np.split(response().matrix @ planck, [51]), strict=True))


def simulated(ratio=None, noise=0.005, temperature=5500.0):
    """Transits of a black body, and its true steady spectrum."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(simulate, "steady_coefficients", black_body)
        spectra, info = simulate.make_spectra(
            TIME, ratio, noise=noise, temperature=temperature, flux=1e-16, seed=5
        )
    coefficients = info["coefficients"]
    steady = SteadySpectrum(
        source_id=1,
        coefficients=coefficients,
        covariances={b: 1e-30 * np.eye(len(c)) for b, c in coefficients.items()},
        floor={"bp": 0.0, "rp": 0.0},
        scales={b: info["scales"] for b in BANDS},
    )
    return spectra, steady


def add(spectra, name, flux):
    """The same transits with a line. ``flux`` gives its W m-2 by transit id."""
    line = recorded_line(find_line(name)[1])
    out = []
    for s in spectra:
        light = s.response if s.released_response is None else s.released_response
        extra = light @ (s.basis @ line[s.band]) * flux.get(s.transit_id, 0.0)
        out.append(replace(s, flux=s.flux + extra))
    return out


def with_bands(spectra, period, size=0.1, where=(0, 2000)):
    """The same transits with ripples of random strength on their spectra, ``period`` in nm."""
    planck = OPTICAL**-5.0 / np.expm1(1.4388e7 / 5500 / OPTICAL)
    planck *= 1e-16 / np.interp(600, OPTICAL, planck)
    planck *= (OPTICAL > where[0]) & (OPTICAL < where[1])
    ripple = response().matrix @ (planck * np.sin(2 * np.pi * (OPTICAL - 653) / period))
    ripple = dict(zip(BANDS, np.split(ripple, [51]), strict=True))
    ids = sorted({s.transit_id for s in spectra})
    size = dict(zip(ids, np.random.default_rng(8).normal(0, size, len(ids)), strict=True))
    return [
        replace(s, flux=s.flux + size[s.transit_id] * s.predict(ripple[s.band])) for s in spectra
    ]


@pytest.fixture(scope="module")
def star():
    return simulated()


@pytest.fixture(scope="module")
def quiet():
    return vx.Source(
        vx.io.read_epochs(FOLDER / "quiet_star_spectra.parquet"),
        calibration=FOLDER / "calibration.h5",
        use_archive=False,
    )


# ----------------------------------------------------------------------------- lines come back


@pytest.mark.parametrize("centre", [434.0, 500.0, 656.3, 700.0, 854.2])
def test_recorded_line_is_what_esa_calls_a_line_of_one_watt(centre):
    wavelength = np.arange(centre - 25, centre + 26)
    line = np.concatenate([recorded_line({centre: 1.0})[b] for b in BANDS])
    flux = line @ calibrated_bases(wavelength)
    near = np.abs(wavelength - centre) < 12
    assert flux[near].sum() == pytest.approx(1.0, abs=0.25)
    assert flux[near] @ wavelength[near] / flux[near].sum() == pytest.approx(centre, abs=1.0)


def test_known_fluxes_come_back_with_honest_errors(star):
    spectra, steady = star
    ids = sorted({s.transit_id for s in spectra})
    rng, pulls = np.random.default_rng(1), []
    for name in ("H alpha", "H beta", "Ca II triplet", 700.0):
        flux = dict(zip(ids, rng.normal(0, 3e-16, len(ids)), strict=True))
        before = line_curve(spectra, steady, name, systematics=False)
        after = line_curve(add(spectra, name, flux), steady, name, systematics=False)
        # the black body has no line of its own, within the error of the steady width
        assert abs(before.steady_width) < min(0.25, 2 * before.steady_width_error)
        own = before.steady_width * before.flux / before.width
        truth = own + np.array([flux[i] for i in after.transit_id.tolist()])
        pulls.append((after.flux - truth) / after.error)
        assert abs(np.median(pulls[-1])) < 0.35
        assert np.polyfit(truth, after.flux, 1)[0] == pytest.approx(1, abs=0.03)
        assert not before.changes and after.changes
        # a line that changes moves the steady spectrum too
        assert after.steady_width_error > 0.25 * np.std(after.width)
    size = np.abs(np.concatenate(pulls))  # 336 values, so chance moves these shares by 0.026
    assert 0.60 < np.mean(size < 1) < 0.76
    assert 0.91 < np.mean(size < 1.96) < 0.985


def test_order_of_the_transits_does_not_matter(star):
    spectra, steady = star
    curve, other = (line_curve(x, steady, "H alpha") for x in (spectra, spectra[::-1]))
    assert np.all(np.diff(curve.time) > 0)
    np.testing.assert_array_equal(curve.transit_id, other.transit_id)
    np.testing.assert_allclose(curve.width, other.width, atol=1e-9)
    assert curve.p_value == pytest.approx(other.p_value)


def test_width_is_flux_over_continuum(star):
    spectra, steady = star
    curve = line_curve(add(spectra, 600.0, {s.transit_id: 5e-16 for s in spectra}), steady, 600.0)
    # the continuum is 1e-16 W m-2 nm-1 at 600 nm
    assert np.median(curve.width) == pytest.approx(5.0, abs=0.2)
    assert np.median(curve.flux) == pytest.approx(5e-16, rel=0.04)


def test_width_does_not_depend_on_brightness(star):
    """In an eclipse the flux of the line falls with the star, and its width stays."""
    spectra, steady = star
    rng = np.random.default_rng(11)
    ids = sorted({s.transit_id for s in spectra})
    line = {i: rng.normal(0, 3e-16) for i in ids}
    factor = {i: rng.uniform(0.3, 2.0) for i in ids}
    spectra = add(spectra, "H alpha", line)
    dimmed = [
        replace(s, flux=factor[s.transit_id] * s.flux, error=factor[s.transit_id] * s.error)
        for s in spectra
    ]
    before, after = (line_curve(x, steady, "H alpha") for x in (spectra, dimmed))
    scale = np.array([factor[i] for i in after.transit_id.tolist()])
    np.testing.assert_allclose(after.width, before.width, atol=1e-6)
    np.testing.assert_allclose(after.width_error, before.width_error, rtol=1e-6)
    np.testing.assert_allclose(after.flux, scale * before.flux, rtol=1e-5)


def test_line_is_converted_to_the_corrected_response(quiet):
    """``to_official`` turns the line that is fitted into the line that ESA's model records."""
    recorded = recorded_line({656.3: 1.0})
    matrix = quiet.steady.to_official["rp"]
    place = module._places(quiet.steady, recorded)["rp"]
    np.testing.assert_allclose(matrix @ place.line, recorded["rp"], atol=1e-9 * np.ptp(place.line))
    assert np.ptp(place.line - recorded["rp"]) > 1e-3 * np.ptp(place.line)


def test_scatter_of_quiet_stars_is_in_the_errors(star):
    full, formal = (line_curve(*star, 750.0, systematics=s).width_error for s in (True, False))
    added = np.sqrt(np.median(full**2 - formal**2))
    assert added == pytest.approx(np.interp(750, *module._QUIET.T), rel=0.1)


def test_strong_steady_line_is_less_certain(emission):
    """The instrument model is not exact, so the light of the line itself adds an error."""
    curve = line_curve(*emission, "H alpha", systematics=False)
    assert curve.steady_width == pytest.approx(20, rel=0.15)
    noise = line_curve(*simulated(noise=0.002), "H alpha", systematics=False)
    assert np.median(curve.width_error) > 3 * np.median(noise.width_error)
    assert np.median(curve.width_error) < 0.1 * curve.steady_width


def test_both_photometers_are_better_than_one(star):
    spectra, steady = star
    red = [s for s in spectra if s.band == "rp"]
    both, one = (line_curve(x, steady, "H alpha", systematics=False) for x in (spectra, red))
    assert np.all(both.width_error <= 1.02 * one.width_error)
    assert np.median(both.width_error) < 0.99 * np.median(one.width_error)


def test_odd_transit_gets_a_larger_error(star):
    spectra, steady = star
    odd = spectra[0].transit_id
    bent = {id(s) for s in spectra if s.transit_id == odd}
    ripple = [
        b if id(s) in bent else s
        for s, b in zip(spectra, with_bands(spectra, 30, 0.8), strict=True)
    ]
    before, after = (line_curve(x, steady, "H alpha") for x in (spectra, ripple))
    here = after.transit_id == odd
    assert after.width_error[here] > 2 * before.width_error[here]
    np.testing.assert_allclose(after.width_error[~here], before.width_error[~here], rtol=0.02)


def test_broad_line_needs_its_width(star):
    spectra, steady = star
    line = recorded_line({656.3: 1.0}, fwhm=10.0)
    broad = [replace(s, flux=s.flux + s.predict(1e-15 * line[s.band])) for s in spectra]
    own = np.median(line_curve(spectra, steady, "H alpha").flux)
    narrow, right = (
        np.median(line_curve(broad, steady, "H alpha", fwhm=f).flux) - own for f in (0.0, 10.0)
    )
    assert right == pytest.approx(1e-15, rel=0.02)
    assert narrow < 0.95e-15


def test_steady_line_is_measured():
    spectra, steady = simulated()
    line = recorded_line({656.3: 1.0})
    steady.coefficients = {b: c - 2e-16 * line[b] for b, c in steady.coefficients.items()}
    curve = line_curve(
        add(spectra, "H alpha", {s.transit_id: -2e-16 for s in spectra}), steady, 656.3
    )
    continuum = np.median(curve.flux / curve.width)
    assert curve.steady_width == pytest.approx(-2e-16 / continuum, abs=0.25)
    assert "(absorption)" in str(curve) and not curve.changes


@pytest.mark.parametrize(
    ("width", "error", "kind"),
    [
        (3.0, 0.5, "emission"),
        (3.0, 1.5, "no clear line"),
        (0.6, 0.1, "no clear line"),  # as in quiet stars without emission
        (-0.6, 0.1, "absorption"),
        (-0.6, 0.3, "no clear line"),
    ],
)
def test_only_a_clear_line_is_called_one(star, width, error, kind):
    curve = replace(line_curve(*star, "H alpha"), steady_width=width, steady_width_error=error)
    assert f"{width:+.2f} ± {error:.2f} nm ({kind})" in str(curve)


@pytest.mark.parametrize("temperature", [3500.0, 12000.0])
def test_smooth_spectrum_has_no_line(temperature):
    spectra, steady = simulated(temperature=temperature)
    for name in ("H gamma", "H beta", "He I 587.6", "H alpha", "Ca II triplet"):
        curve = line_curve(spectra, steady, name, systematics=False)
        assert abs(curve.steady_width) < min(0.25, 2 * curve.steady_width_error), name


def test_real_star_with_and_without_a_line(quiet):
    before = {n: line_curve(quiet.spectra, quiet.steady, n) for n in ("H alpha", "Ca II triplet")}
    assert not any(c.changes for c in before.values())
    light = dict(
        zip(before["H alpha"].transit_id.tolist(), before["H alpha"].flux / before["H alpha"].width,
            strict=True)
    )  # fmt: skip
    rng = np.random.default_rng(2)
    extra = {i: 3.0 * abs(rng.normal()) * rng.integers(0, 2) for i in light}  # nm
    spectra = add(quiet.spectra, "H alpha", {i: extra[i] * light[i] for i in light})
    after = line_curve(spectra, quiet.steady, "H alpha")
    truth = before["H alpha"].steady_width + np.array([extra[i] for i in after.transit_id.tolist()])
    pull = ((after.width - truth) / after.width_error)[after.used]
    assert after.changes
    assert abs(np.median(pull)) < 0.4
    assert 0.5 < np.mean(np.abs(pull) < 1) < 0.9 and np.mean(np.abs(pull) < 2) > 0.88


# ------------------------------------------------------------------------- when nothing changes


def test_colour_change_is_not_a_line():
    def hotter_and_cooler(wavelength, time):
        slope = (np.asarray(wavelength) - 650) / 350
        return 1 + 0.15 * np.sin(2 * np.pi * np.asarray(time)[:, None] / PERIOD) * (0.7 - slope)

    spectra, steady = simulated(hotter_and_cooler)
    basis = Periodic(PERIOD)
    for name in ("H alpha", "H beta", "Ca II triplet"):
        curve = line_curve(spectra, steady, name, timebasis=basis)
        assert not curve.changes, name
        assert abs(np.median(curve.width - curve.steady_width)) < 0.2


@pytest.fixture(scope="module")
def emission():
    """A star with H alpha in constant emission, 20 nm wide, and little noise."""
    spectra, steady = simulated(noise=0.002)
    line = recorded_line({656.3: 1.0})
    steady.coefficients = {b: c + 2e-15 * line[b] for b, c in steady.coefficients.items()}
    return add(spectra, "H alpha", {s.transit_id: 2e-15 for s in spectra}), steady


def test_small_shifts_are_not_a_change(emission):
    """Spectra move by a few hundredths of a sample. That shows most at the steep edge of RP."""
    spectra, steady = emission
    ids = sorted({s.transit_id for s in spectra})
    shift = dict(zip(ids, np.random.default_rng(3).normal(0, 0.06, len(ids)), strict=True))
    moved = []
    for s in spectra:
        slope = response_derivative(s.response) @ (s.basis @ steady.coefficients[s.band])
        moved.append(replace(s, flux=s.flux + shift[s.transit_id] * slope))
    assert not line_curve(moved, steady, 640.0, systematics=False).changes


def test_p_value_is_uniform_for_a_constant_line():
    rng = np.random.default_rng(3)
    basis = Periodic(PERIOD)
    error = 0.3 * np.exp(rng.normal(0, 0.3, (500, len(TIME))))
    width = 1 + error * rng.standard_normal(error.shape)
    for timebasis in (None, basis):
        p = np.array(
            [module._p_value(TIME, w, e, timebasis) for w, e in zip(width, error, strict=True)]
        )
        assert np.mean(p < 0.01) < 0.025
        assert np.mean(p < 0.1) < 0.14
        assert np.mean(p > 0.5) > 0.35


def test_period_reveals_a_weak_change():
    rng = np.random.default_rng(6)
    error = np.full(len(TIME), 0.3)
    wave = 0.25 * np.sin(2 * np.pi * TIME / PERIOD)
    found = []
    for _ in range(200):
        width = wave + error * rng.standard_normal(len(TIME))
        p = [module._p_value(TIME, width, error, b) for b in (None, Periodic(PERIOD))]
        found.append([x < module.SIGNIFICANT for x in p])
    without, with_period = np.mean(found, axis=0)
    assert with_period > 0.85
    assert without < 0.25


def test_one_bad_transit_is_not_a_change(star):
    spectra, steady = star
    curve = line_curve(add(spectra, "H alpha", {spectra[40].transit_id: 5e-14}), steady, "H alpha")
    assert np.nanmax(np.abs(curve.width)) > 100
    assert not curve.changes


@pytest.mark.parametrize(
    ("centre", "period", "where"),
    [
        (656.3, 60, (0, 2000)),
        (656.3, 90, (0, 2000)),
        (656.3, 120, (670, 2000)),  # seen only on the red side of the line
        (706.5, 160, (0, 710)),  # and only on the blue side
    ],
)
def test_changing_bands_are_not_a_line(star, centre, period, where):
    """Without a look at both sides, all of these are called a change of the line."""
    spectra, steady = star
    curve = line_curve(with_bands(spectra, period, where=where), steady, centre)
    assert not curve.changes
    assert "One line does not describe what changes" in str(curve)
    assert "A real change may be hidden" in str(curve)


def test_strong_line_is_found_among_changing_bands(star):
    spectra, steady = star
    rng = np.random.default_rng(9)
    flux = {i: 1.5e-15 * abs(rng.normal()) for i in {s.transit_id: 0 for s in spectra}}
    curve = line_curve(add(with_bands(spectra, 90), "H alpha", flux), steady, "H alpha")
    assert curve.changes
    assert "One line does not describe what changes" in str(curve)
    assert "may be hidden" not in str(curve)


def test_a_line_is_not_reported_as_its_neighbour(star):
    """XP blurs lines, so 45% of a change of H beta also shows at He II 468.6."""
    spectra, steady = star
    rng = np.random.default_rng(10)
    flux = {i: rng.normal(0, 3e-16) for i in {s.transit_id: 0 for s in spectra}}
    strong = add(spectra, "H beta", flux)
    itself = line_curve(strong, steady, "H beta")
    assert itself.changes and not itself.warnings
    assert not line_curve(strong, steady, "He II 468.6").changes  # H beta is a poor fit there
    weak = add(spectra, "H beta", {i: 0.6 * f for i, f in flux.items()})
    for name, distance in (("He II 468.6", 18), ("O III", 13), ("H gamma", 52)):
        near = line_curve(weak, steady, name, systematics=False)
        assert near.changes
        assert f"clearer at H beta, {distance} nm away" in str(near)


# ------------------------------------------------------------------------------------ warnings


def test_spikes_do_not_drown_the_line(star):
    """Hits that no mask caught, 25% high in one sample of 40% of the transits."""
    spectra, steady = star
    rng = np.random.default_rng(1)
    hit = []
    for s in spectra:
        flux = s.flux.copy()
        if s.band == "rp" and rng.random() < 0.4:
            flux[np.abs(s.wavelength - 656 - rng.choice([-8, 8])).argmin()] *= 1.25
        hit.append(replace(s, flux=flux))
    before, after = (line_curve(x, steady, "H alpha", systematics=False) for x in (spectra, hit))
    assert not after.changes
    assert np.std(after.width) < 2 * np.std(before.width)


def test_change_in_one_visit_is_named(star):
    spectra, steady = star
    visit = module.visit_labels(TIME)
    k = np.flatnonzero(np.bincount(visit) == 4)[0]
    ids = {1_000_000 + int(i): 4e-15 for i in np.flatnonzero(visit == k)}
    curve = line_curve(add(spectra, "H alpha", ids), steady, "H alpha", systematics=False)
    assert curve.changes
    assert "rests on one visit" in str(curve)


def test_masked_line_gives_nan_and_a_warning(star):
    spectra, steady = star
    lost = set(sorted({s.transit_id for s in spectra})[:30])
    masked = []
    for s in spectra:
        hide = (np.abs(s.wavelength - 656) < 25) & (s.transit_id in lost)
        masked.append(replace(s, good=s.good & ~hide))
    curve = line_curve(masked, steady, "H alpha")
    np.testing.assert_array_equal(np.isnan(curve.width), np.isin(curve.transit_id, list(lost)))
    assert not curve.used[np.isnan(curve.width)].any()
    assert "too few good samples" in str(curve)
    fig = plot_line(curve)
    check_text(fig)
    assert "Note: " in words(fig) and "Rejected" not in words(fig)


def test_gated_star_is_corrected_and_says_so(star):
    spectra, steady = star
    gated = [replace(s, config=s.config._replace(gate=1)) for s in spectra]
    plain, bright = (line_curve(x, steady, 640.0) for x in (spectra, gated))
    assert plain.steady_width - bright.steady_width == pytest.approx(1.51, abs=0.01)
    np.testing.assert_allclose(plain.width - bright.width, 1.51, atol=0.01)
    assert "false features" in str(bright) and "false features" not in str(plain)


def test_bands_near_the_line_are_reported():
    spectra, steady = simulated(noise=0.02)
    wave = 1 + 0.4 * np.sin((OPTICAL - 656) / 6)
    planck = OPTICAL**-5.0 / np.expm1(1.4388e7 / 5500 / OPTICAL)
    bands = response().matrix @ (planck / np.interp(600, OPTICAL, planck) * 1e-16 * wave)
    steady.coefficients = dict(zip(BANDS, np.split(bands, [51]), strict=True))
    assert "not smooth near the line" in str(line_curve(spectra, steady, "H alpha"))


# --------------------------------------------------------------------------------------- names


def test_names_of_lines():
    assert find_line("Halpha")[0] == find_line("Hα")[0] == find_line("h-alpha")[0] == "H alpha"
    assert find_line("Ca II triplet")[1] == LINES["Ca II triplet"]
    assert module._middle(LINES["Ca II triplet"]) == pytest.approx(856.7, abs=0.1)
    assert module._middle(LINES["O III"]) == pytest.approx(499.5, abs=0.1)
    assert find_line("656.3") == find_line(656.3) == ("Line at 656.3 nm", {656.3: 1.0})
    assert find_line("656.3 nm") == find_line(656.3)
    for name in LINES:
        assert find_line(name)[0] == name
        assert sum(LINES[name].values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="H alpha, H beta"):
        find_line("H epsilon")
    with pytest.raises(ValueError, match="400 to 960 nm, not at 1083 nm"):
        find_line(1083)


def test_too_few_transits(star):
    spectra, steady = star
    with pytest.raises(ValueError, match=r"H alpha: 2 transits show it .* 3 are needed"):
        line_curve(spectra[:4], steady, "H alpha")
    with pytest.raises(ValueError, match="0 transits show it"):
        line_curve([], steady, "H alpha")


@pytest.mark.parametrize("fwhm", [-1.0, 25.0, np.nan])
def test_impossible_line_width(star, fwhm):
    with pytest.raises(ValueError, match="fwhm must be from 0 to 20 nm"):
        line_curve(*star, "H alpha", fwhm=fwhm)


def test_one_photometer_is_not_enough(star):
    spectra, steady = star
    half = replace(steady, coefficients={"rp": steady.coefficients["rp"]})
    with pytest.raises(ValueError, match="no BP"):
        line_curve([s for s in spectra if s.band == "rp"], half, "H alpha")


def test_star_that_is_dark_beside_the_line(star, monkeypatch):
    """Very red stars may have no light 20 nm bluer than H gamma, where the scatter is compared."""
    spectra, steady = star
    plain = module._steady_line

    def dark_below_420(coefficients, covariance, recorded, centre):
        if centre < 420:
            raise ValueError(f"The steady spectrum has no light at {centre:g} nm.")
        return plain(coefficients, covariance, recorded, centre)

    monkeypatch.setattr(module, "_steady_line", dark_below_420)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        curve = line_curve(with_bands(spectra, 60), steady, "H gamma")
    assert "One line does not describe" in str(curve)
    with pytest.raises(ValueError, match="no light at 414 nm"):
        line_curve(spectra, steady, 414.0)


# ------------------------------------------------------------------------------------- figures


@pytest.mark.parametrize("width", ["single", "double"])
@pytest.mark.parametrize("basis", [None, Periodic(PERIOD)])
def test_figure(star, basis, width):
    spectra, steady = star
    flux = {s.transit_id: 4e-16 * (1 + np.sin(2 * np.pi * s.time / PERIOD)) for s in spectra}
    steady.rejected = {spectra[0].transit_id: "a fault"}
    curve = line_curve(add(spectra, "H alpha", flux), steady, "H alpha", timebasis=basis)
    steady.rejected = {}
    assert not curve.used[curve.transit_id == spectra[0].transit_id].any()
    fig = plot_line(curve, width=width)
    check_text(fig)
    assert "H alpha changes against the continuum" in words(fig)
    assert fig.axes[-1].get_xlabel() == ("Phase" if basis else "Date (barycentric)")
    assert ("Average" in words(fig)) == (basis is not None)
    plt.close(fig)


def test_figure_in_given_axes(star):
    fig, ax = plt.subplots()
    assert plot_line(line_curve(*star, "H beta"), ax=ax) is fig
    assert "H beta shows no measurable change" in words(fig)
    assert fig.axes == [ax]
    plt.close(fig)
