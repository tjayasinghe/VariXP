"""Ratio model, time patterns, setting selection and verdicts."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from varixp import simulate
from varixp.core import SteadySpectrum, TimeBasis, gaia_days, visit_labels, wavelength_basis
from varixp.model import Eclipses, Periodic, Smooth, States, Template, fit_ratio
from varixp.model.nulls import shuffled_rows
from varixp.model.ratio import _missed_visits
from varixp.model.select import folds_of
from varixp.products import depth_spectra, spectrum_at
from varixp.steady import fit_steady

PERIOD, EPOCH = 0.7321, 1700.2
GAIA_ROW = {
    "reference_time": 2984.438575,
    "frequency": 4.158728,
    "derived_primary_ecl_phase": 0.763467,
    "derived_primary_ecl_duration": 0.299429,
    "derived_secondary_ecl_phase": 0.258569,
    "derived_secondary_ecl_duration": 0.332975,
    "global_ranking": 0.54,
}


def bases():
    t = np.linspace(1700, 3500, 40)
    return [
        Periodic(PERIOD, EPOCH, harmonics=3),
        Periodic(PERIOD, EPOCH, harmonics="auto"),
        Eclipses.from_gaia(**GAIA_ROW),
        Eclipses(PERIOD, EPOCH, 0.1, secondary_phase=None),
        Template(t, np.exp(-(((t - 2500) / 100) ** 2))),
        Smooth(300, 1700, 3500),
        States({x: "high" if x > 2500 else "low" for x in t}),
    ]


@pytest.mark.parametrize("basis", bases(), ids=lambda b: b.name)
def test_time_basis_contract(basis):
    assert isinstance(basis, TimeBasis)
    t = np.linspace(1700, 3500, 301)
    H = basis.design(t)
    assert H.shape == (301, basis.n_terms) == (301, len(basis.prior_scale()))
    assert np.all(H.std(axis=0) > 0)
    assert np.all(np.isfinite(H)) and np.abs(H).max() <= 1 + 1e-9
    again = basis.design(basis.time_of(basis.coordinate(t)))
    np.testing.assert_allclose(again, H, atol=1e-6)
    assert basis.grid(50).shape == (50,)
    assert basis.design(basis.reference_times()).shape[1] == basis.n_terms


def test_eclipses_from_gaia_puts_primary_at_phase_zero_and_reference_outside():
    basis = Eclipses.from_gaia(**GAIA_ROW)
    middle = GAIA_ROW["reference_time"] + 0.763467 / GAIA_ROW["frequency"]
    assert basis.coordinate(middle)[0] == pytest.approx(0, abs=1e-6)
    assert basis.secondary_phase == pytest.approx(0.495102)
    shapes = basis.design(basis.reference_times())[:, :4]
    assert shapes.max() < 1e-12
    assert basis.design(middle)[0, 0] == pytest.approx(1)


def test_reference_states():
    t = np.arange(10.0)
    template = Template(t, np.r_[np.zeros(7), 1, 5, 1])
    assert template.design(template.reference_times()).max() == 0
    states = States(dict(zip(t, ["low"] * 6 + ["high"] * 4, strict=True)))
    assert states.reference == "low"
    assert states.design(states.reference_times()).max() == 0


def test_smooth_needs_a_range_and_refuses_too_much_detail():
    with pytest.raises(ValueError, match="time range"):
        Smooth(30).design([1800.0])
    with pytest.raises(ValueError, match="longer timescale"):
        Smooth(5).bind([1700, 3500]).design([1800.0])


def test_smooth_timescales_to_choose_from():
    chosen = Smooth().bind([0.0, 1000.0]).choices(n_visits=37)
    assert [c.n_terms for c in chosen] == [4, 5, 7, 11]  # slowest first, at most half the visits
    with pytest.raises(ValueError, match="fit_ratio"):
        Smooth().bind([0.0, 1000.0]).design([1.0])


def test_visits_stay_whole_in_folds_and_shuffles():
    t = simulate.gaia_like_times(seed=3)
    visit = visit_labels(t)
    assert all(len(set(folds_of(t)[visit == v])) == 1 for v in set(visit))
    donor = visit[shuffled_rows(t, np.random.default_rng(0))]
    assert all(len(set(donor[visit == v])) == 1 for v in set(visit))
    assert len({donor[visit == v][0] for v in set(visit)}) == len(set(visit))


def star(colour=0.05, grey=0.10, bad=(), seed=1, steady_error=0.0, noise=0.01):
    """A simulated star, its (possibly wrong) steady spectrum and the true coefficients."""
    basis = Periodic(PERIOD, EPOCH, harmonics=2)
    r = np.array([[-0.03, colour], [0, colour / 2], [-grey, 0], [0, 0]])

    def ratio(w, t):
        return 1 + basis.design(t) @ r @ wavelength_basis(w, 2).T

    time = simulate.gaia_like_times(seed=seed)
    spectra, info = simulate.make_spectra(time, ratio, seed=seed, noise=noise)
    for s in spectra:
        if s.transit_id - 1_000_000 in bad and s.band == "bp":
            s.flux = s.flux * 1.3
    coefficients = {
        b: c * (1 + steady_error * (1 if b == "bp" else -1))
        for b, c in info["coefficients"].items()
    }
    size = {b: len(c) for b, c in coefficients.items()}
    steady = SteadySpectrum(
        source_id=1,
        coefficients=coefficients,
        covariances={b: np.eye(n) for b, n in size.items()},
        floor={"bp": 0.004, "rp": 0.004},
        scales={b: {s.transit_id: 1.0 for s in spectra} for b in size},
    )
    return spectra, steady, basis, r


@pytest.fixture(scope="module")
def coloured():
    spectra, steady, basis, r = star()
    return spectra, steady, r, fit_ratio(spectra, steady, replace(basis, harmonics="auto"))


def test_colour_change_is_recovered_and_supported(coloured):
    _, _, r, fit = coloured
    assert fit.verdict.supported and fit.verdict.stable
    assert fit.verdict.p_value == pytest.approx(0.01)
    assert len(fit.verdict.null_gains) == 99
    w, t = np.array([450.0, 800.0]), fit.timebasis.time_of(np.linspace(0, 0.9, 10))
    truth = 1 + Periodic(PERIOD, EPOCH, harmonics=2).design(t) @ r @ wavelength_basis(w, 2).T
    np.testing.assert_allclose(fit.ratio(w, t), truth, atol=0.012)
    pull = (fit.ratio(w, t) - truth) / fit.ratio_draws(w, t).std(axis=0)
    assert np.sqrt(np.mean(pull**2)) < 2


def test_result_covers_every_transit_in_time_order(coloured):
    spectra, _, _, fit = coloured
    assert set(fit.transit_id) == {s.transit_id for s in spectra}
    assert np.all(np.diff(fit.time) >= 0)
    assert all(bool(why) != ok for why, ok in zip(fit.reason, fit.used, strict=True))
    n = fit.coefficients.size
    assert fit.covariance.shape == (n, n) and fit.draws.shape == (200, *fit.coefficients.shape)


def test_same_seed_gives_same_answer(coloured):
    spectra, steady, _, fit = coloured
    again = fit_ratio(spectra, steady, Periodic(PERIOD, EPOCH, harmonics="auto"))
    np.testing.assert_array_equal(again.draws, fit.draws)


def test_strong_grey_change_is_not_called_colour():
    spectra, steady, basis, _ = star(colour=0.0, grey=0.2, seed=2)
    fit = fit_ratio(spectra, steady, basis)
    assert not fit.verdict.supported
    assert fit.n_wavelength == 2 and fit.coefficients[2, 0] == pytest.approx(-0.2, abs=0.01)
    assert np.abs(fit.coefficients[:, 1]).max() < 0.01


def test_bad_transits_are_rejected_and_eclipses_are_not():
    bad = {4, 31}
    spectra, steady, basis, _ = star(colour=0.05, grey=0.25, bad=bad, seed=4)
    fit = fit_ratio(spectra, steady, basis, n_null=1)
    rejected = set((fit.transit_id[~fit.used] - 1_000_000).tolist())
    assert rejected == bad
    assert all(fit.reason[i] for i in np.flatnonzero(~fit.used))


def test_spikes_are_ignored_and_their_transit_is_kept():
    spectra, steady, basis, r = star(seed=9)
    for s in spectra[10:14]:
        s.flux[20:23] += 100 * s.flux.max()
    fit = fit_ratio(spectra, steady, basis, n_wavelength=2, n_null=1)
    assert fit.used.all()
    np.testing.assert_allclose(fit.coefficients, r, atol=0.012)


def test_wrong_steady_spectrum_is_corrected():
    spectra, steady, basis, r = star(steady_error=0.03, seed=5)
    fit = fit_ratio(spectra, steady, basis, n_wavelength=2, n_null=1)
    np.testing.assert_allclose(fit.coefficients, r, atol=0.012)
    s = next(s for s in spectra if s.band == "bp")
    before = s.predict(steady.coefficients["bp"]).sum()
    after = s.predict(fit.steady.coefficients["bp"]).sum()
    assert after / before == pytest.approx(1 / 1.03, abs=0.01)


def test_anchor_sets_brightness_and_its_absence_is_reported():
    spectra, steady, basis, _ = star(seed=6)
    time = {s.transit_id: s.time for s in spectra}
    plain = fit_ratio(spectra, steady, basis, n_wavelength=2, n_null=1)
    assert any("anchor" in w for w in plain.verdict.warnings)
    phase = 2 * np.pi * basis.phase(np.array(list(time.values())))
    flux = 7.0 * (1 - 0.2 * np.cos(2 * phase))
    anchor = {t: (f, 1e-4 * f) for t, f in zip(time, flux, strict=True)}
    fit = fit_ratio(spectra, steady, basis, n_wavelength=2, n_null=1, anchor=anchor)
    assert not any("anchor" in w for w in fit.verdict.warnings)
    assert plain.coefficients[2, 0] == pytest.approx(-0.10, abs=0.01)
    assert fit.coefficients[2, 0] == pytest.approx(-0.20, abs=0.01)
    np.testing.assert_allclose(fit.coefficients[:, 1], plain.coefficients[:, 1], atol=0.02)


def test_eclipse_smooth_template_and_states_fit_end_to_end():
    time = simulate.gaia_like_times(seed=7)
    middle = np.median(time)

    def ratio(w, t):
        dip = np.exp(-0.5 * ((t - middle) / 150) ** 2)[:, None]
        return 1 - dip * (0.1 + 0.1 * wavelength_basis(w, 2)[:, 1])

    spectra, info = simulate.make_spectra(time, ratio, seed=7)
    _, steady, *_ = star(seed=7)
    steady = replace(steady, coefficients=info["coefficients"])
    grid = np.linspace(time.min(), time.max(), 100)
    depth = np.exp(-0.5 * ((grid - middle) / 150) ** 2)
    truth = np.diff(ratio(np.array([800.0, 450.0]), np.array([middle]))[0])[0]
    states = {t: "dip" if abs(t - middle) < 150 else "normal" for t in time}
    for basis in (Smooth(200), Template(grid, depth), States(states)):
        fit = fit_ratio(spectra, steady, basis, n_wavelength=2)
        assert fit.verdict.supported, basis.name
        change = fit.ratio([450.0, 800.0], middle)[0] / fit.ratio([450.0, 800.0], time.min())[0]
        # States averages over the dip, so it sees less than the full depth.
        assert 0.6 * truth < change[0] - change[1] < 1.15 * truth, basis.name


def test_too_few_visits_cannot_be_supported():
    spectra, steady, basis, _ = star(colour=0.1)
    first = visit_labels([s.time for s in spectra]) < 7
    few = [s for s, keep in zip(spectra, first, strict=True) if keep]
    fit = fit_ratio(few, steady, replace(basis, harmonics=1), n_wavelength=2)
    assert not fit.verdict.supported
    assert any("visits" in w for w in fit.verdict.warnings)
    with pytest.raises(ValueError, match="usable transits"):
        fit_ratio(few[:6], steady, basis)


def test_grey_model_on_request():
    spectra, steady, basis, _ = star(seed=8)
    fit = fit_ratio(spectra, steady, basis, n_wavelength=1, n_null=1)
    assert fit.coefficients.shape == (4, 1)
    assert fit.coefficients[2, 0] == pytest.approx(-0.10, abs=0.01)


def test_intervals_are_wider_only_when_settings_are_chosen(monkeypatch):
    spectra, steady, *_ = star()
    fixed, chosen = {"n_wavelength": 2, "tau": 0.1}, {"n_wavelength": 2}
    basis = Periodic(PERIOD, EPOCH, harmonics=2)

    def spread(**settings):
        fit = fit_ratio(spectra, steady, basis, n_null=1, **settings)
        return fit.draws.std(axis=0)

    before = spread(**fixed), spread(**chosen)
    monkeypatch.setattr("varixp.model.ratio.CHOICE_SPREAD", 2.2)
    np.testing.assert_allclose(spread(**fixed), before[0])
    np.testing.assert_allclose(spread(**chosen), 2 * before[1])


# ------------------------------------------------------------------------- strong changes


def event(factor, inside, basis, noise=0.01, seed=3):
    """A star whose light is multiplied by ``factor`` in the visits ``inside`` selects."""
    time = simulate.gaia_like_times(seed=seed)
    visits = visit_labels(time)
    chosen = np.isin(visits, inside(visits))

    def ratio(w, t):
        now = chosen[np.abs(time - t[0]).argmin()]
        return np.full((1, len(w)), factor if now else 1.0)

    spectra, _ = simulate.make_spectra(time, ratio, noise=noise, seed=seed)
    labels = {t: "event" if c else "usual" for t, c in zip(time, chosen, strict=True)}
    return time[chosen], fit_ratio(spectra, fit_steady(spectra), basis(labels), n_null=19)


def change_in(fit, times, w=600.0):
    draws = fit.ratio_draws([w], times[:1])[:, 0, 0] / fit.reference_ratio([w], draws=True)[:, 0]
    value = fit.ratio([w], times[:1])[0, 0] / fit.reference_ratio([w])[0]
    return value, *np.percentile(draws, [2.5, 97.5])


def two_states(labels):
    return States(labels, reference="usual")


@pytest.mark.parametrize("factor", [0.1, 0.04, 0.01, 30.0, 100.0])
@pytest.mark.parametrize("n_visits", [1, 4])
def test_deep_fades_and_large_outbursts_keep_their_size(factor, n_visits):
    times, fit = event(factor, lambda v: np.unique(v)[5 : 5 + n_visits], two_states)
    value, low, high = change_in(fit, times)
    assert value == pytest.approx(factor, rel=0.05, abs=0.01)
    assert low - 0.02 * factor <= factor <= high + 0.02 * factor or abs(value - factor) < 0.01
    assert np.sum(~fit.used) <= 2


def test_smooth_follows_an_outburst():
    time = simulate.gaia_like_times(seed=4)
    middle, top = 2400.0, 30.0

    def ratio(w, t):
        return np.full((1, len(w)), 1 + (top - 1) * np.exp(-(((t[0] - middle) / 60) ** 2) / 2))

    spectra, _ = simulate.make_spectra(time, ratio, seed=4)
    fit = fit_ratio(spectra, fit_steady(spectra), Smooth(60), n_null=9)
    near = time[np.abs(time - middle).argmin()]
    truth = ratio(np.array([600.0]), [near])[0, 0]
    got = fit.ratio([600.0], [near])[0, 0] / fit.reference_ratio([600.0])[0]
    assert got == pytest.approx(truth, rel=0.15)
    assert fit.reference_ratio([600.0])[0] == pytest.approx(  # the usual state is the quiet one
        np.median(fit.ratio([600.0], fit.timebasis.grid(200))), rel=0.1
    )
    assert depth_spectra(fit)[0].unit == "fraction gained"


# --------------------------------------------------------------------- reference and minima


def test_average_over_the_cycle_counts_every_phase_once():
    basis = Periodic(PERIOD, EPOCH, harmonics=8, reference_phases=((0.0, 1.0),))
    np.testing.assert_allclose(basis.design(basis.reference_times()).mean(axis=0), 0, atol=1e-12)
    unknown = Periodic(PERIOD, harmonics=8).bind([1700.0])
    np.testing.assert_allclose(
        unknown.design(unknown.reference_times()).mean(axis=0), 0, atol=1e-12
    )


@pytest.mark.parametrize("mirror", [False, True])
def test_a_star_that_is_faintest_at_the_end_has_a_minimum(mirror):
    time = simulate.gaia_like_times(seed=5)
    start, stop = time.min(), time.max()

    def ratio(w, t):
        x = (t[0] - start) / (stop - start)
        x = 1 - x if mirror else x
        return (1 - np.clip(x - 0.6, 0, 1) * (1 - 0.3 * wavelength_basis(w, 2)[:, 1]))[None]

    spectra, _ = simulate.make_spectra(time, ratio, seed=5)
    fit = fit_ratio(spectra, fit_steady(spectra), Smooth(500), n_null=9)
    deepest = depth_spectra(fit)[0]
    assert deepest.coordinate == pytest.approx(start if mirror else stop, abs=60)
    assert np.interp(600, deepest.wavelength, deepest.value) == pytest.approx(0.38, abs=0.08)


def test_missed_visits_are_reported_beside_a_rejected_transit():
    data = SimpleNamespace(
        k=1, g_band=np.ones(1), brightness=np.array([0.5, 0.5, 0.5, 1.0, 1.0]), time=np.zeros(5)
    )
    solution = SimpleNamespace(
        X=np.zeros((5, 1)), theta=np.zeros((1, 1)), visits=np.array([0, 0, 0, 1, 1])
    )
    assert _missed_visits(data, solution, {}) == 1
    assert _missed_visits(data, solution, {1: "a fault"}) == 1


def test_parts_without_transits_are_named():
    basis = Eclipses(PERIOD, EPOCH, 0.1)
    assert basis.unseen([EPOCH, EPOCH + 0.3 * PERIOD]) == ["the secondary eclipse"]
    states = States({1000: "a", 1001: "a", 2000: "b"})
    assert states.unseen([1000.0]) == ["the state 'b'"]
    spectra, _ = simulate.make_spectra(simulate.gaia_like_times(seed=1), seed=1)
    t = np.array([5000.0, 5100.0, 5200.0])
    with pytest.raises(ValueError, match="does not change between"):
        fit_ratio(spectra, fit_steady(spectra), Template(t, [0, 1, 0]))


# ------------------------------------------------------------------------------ bad input


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda: Periodic(0), "positive number of days"),
        (lambda: Periodic(np.nan), "positive number of days"),
        (lambda: Periodic(np.inf), "positive number of days"),
        (lambda: Periodic(1.0, np.nan), "finite"),
        (lambda: Periodic(1.0, 2458380.73984), r"Julian date.*Pass 3183\.23984"),
        (lambda: Periodic(1.0, 58380.23984), r"MJD.*Pass 3183\.23984"),
        (lambda: Eclipses(1.0, 2458380.7, 0.1), "Julian date"),
        (lambda: Eclipses(1.0, 2000.0, 1.5), "fractions of the period"),
        (lambda: Eclipses(1.0, 2000.0, 0.1, secondary_phase=np.nan), "secondary_phase"),
        (lambda: Template([2458380.0, 2458390.0], [0, 1]), "Julian date"),
        (lambda: States({2458380.0: "a", 2458390.0: "b"}, "a"), "Julian date"),
        (lambda: States({2000: "quiet", 2100: "dip"}), "reference='dip'"),
        (lambda: Smooth(0), "positive number"),
        (lambda: Smooth(-5), "positive number"),
        (lambda: Smooth(start=3000, stop=2000), "before its end"),
        (lambda: Smooth(quiescence=(2458380.0, 2458390.0)), "Julian date"),
        (lambda: simulate.make_spectra([1.0], noise=0), "noise"),
    ],
)
def test_impossible_settings_are_refused(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_impossible_fit_options_are_refused(coloured):
    spectra, _ = simulate.make_spectra([1.0, 2.0], seed=1)
    for options in ({"tau": 0}, {"tau": np.nan}, {"n_wavelength": -2}, {"n_wavelength": 0}):
        with pytest.raises(ValueError, match=next(iter(options))):
            fit_ratio(spectra, None, Periodic(1.0), **options)
    fit = coloured[-1]
    with pytest.raises(ValueError, match="Julian date"):
        spectrum_at(fit, time=2458380.5)
    with pytest.raises(ValueError, match="must be a number"):
        spectrum_at(fit, phase=np.nan)
    assert gaia_days([1.0, 2.0]) == [1.0, 2.0]
