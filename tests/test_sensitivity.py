"""Changes of colour that would have been found."""

from dataclasses import replace

import numpy as np
import pytest

import varixp as vx
from varixp import cli
from varixp.core import visit_labels, wavelength_basis
from varixp.model import Eclipses, Periodic, Smooth, States, Template, fit_ratio
from varixp.model.reduction import reduce_transits
from varixp.products import Sensitivity, chromatic_periodogram, sensitivity
from varixp.products import limits as module
from varixp.products import periodogram as search
from varixp.simulate import gaia_like_times, make_spectra
from varixp.source import DEFAULT_WINDOWS
from varixp.steady import fit_steady

PERIOD = 1.7321


def simulated(noise=0.01, seed=3, **options):
    spectra, _ = make_spectra(gaia_like_times(seed=seed, **options), noise=noise, seed=seed)
    return spectra, fit_steady(spectra, source_id=5)


@pytest.fixture(scope="module")
def quiet():
    return simulated()


@pytest.fixture(scope="module")
def known(quiet):
    return sensitivity(*quiet, Periodic(PERIOD), n=20)


@pytest.fixture(scope="module")
def unknown(quiet):
    return sensitivity(*quiet, periods=(0.5, 50), n=400)


def with_light(spectra, steady, change):
    """The change is added to the samples as measured, without any of the module's own steps."""
    line = module.unit_slope()
    return [
        replace(
            s,
            flux=s.flux
            + steady.scales[s.band][s.transit_id]
            * s.predict(
                steady.coefficients[s.band],
                change(s.time) * (wavelength_basis(s.u_wavelength, 2) @ line),
            ),
        )
        for s in spectra
    ]


def test_size_is_the_gain_of_blue_light_on_red():
    assert [module.BLUE, module.RED] == DEFAULT_WINDOWS
    blue, red = (
        (wavelength_basis(np.linspace(*window, 200), 2) @ module.unit_slope()).mean()
        for window in (module.BLUE, module.RED)
    )
    assert blue == pytest.approx(0.5, abs=1e-3) and red == pytest.approx(-0.5, abs=1e-3)


def test_shortcut_equals_a_change_of_the_measured_samples(quiet):
    spectra, steady = quiet
    reduced = reduce_transits(spectra, steady, [2, 3, 5])

    def change(time):
        return 0.04 * np.cos(2 * np.pi * np.asarray(time) / PERIOD)

    quick = reduced.tinted(module.unit_slope(), change(reduced.time))
    slow = reduce_transits(with_light(spectra, steady, change), steady, [2, 3, 5])
    np.testing.assert_array_equal(quick.transit_id, slow.transit_id)
    for k in (2, 3, 5):

        def slope(r, k=k):
            a = np.linalg.solve(r.P[k], r.b[k][..., None])[..., 0]
            blue, red = wavelength_basis([450, 820], k) @ a.T
            return blue / red

        moved = slope(slow) - slope(reduced)
        assert np.ptp(moved) > 0.05
        np.testing.assert_allclose(slope(quick) - slope(reduced), moved, atol=1e-3)


def test_limit_agrees_with_the_verdict_of_a_fit(quiet, known):
    spectra, steady = quiet
    assert not known.changes and known.p_value > 0.01
    assert 0 < known.half <= known.limit < 0.1

    def supported(size, phase):
        def change(time):
            return size / 2 * np.cos(2 * np.pi * (time / PERIOD + phase))

        changed = with_light(spectra, steady, change)
        fit = fit_ratio(changed, fit_steady(changed), Periodic(PERIOD, 0.0, harmonics="auto"))
        return fit.verdict.supported

    phases = np.arange(6) / 6
    assert all(supported(1.5 * known.limit, phase) for phase in phases)
    assert not any(supported(0.5 * known.smallest.min(), phase) for phase in phases)


def test_limit_of_any_period_agrees_with_the_periodogram(quiet, unknown):
    spectra, steady = quiet
    assert not unknown.changes and 0 < unknown.half <= unknown.limit < 0.2
    assert unknown.period.min() >= 0.5 and unknown.period.max() <= 50
    rng = np.random.default_rng(1)

    def found(size):
        period, phase = np.exp(rng.uniform(np.log(0.6), np.log(40))), rng.uniform()

        def change(time):
            return size / 2 * np.cos(2 * np.pi * (time / period + phase))

        changed = with_light(spectra, steady, change)
        result = chromatic_periodogram(changed, fit_steady(changed), 1 / 50, 1 / 0.5)
        return result.colour_false_alarm <= 0.01

    assert all(found(1.4 * unknown.limit) for _ in range(6))
    assert not any(found(0.4 * unknown.half) for _ in range(6))


def test_shuffles_that_share_their_sums_equal_a_plain_repeat(quiet):
    time, brightness, colour = search._series(*quiet)
    frequency = search.search_grid(time, 0.02, 3.0)
    series = [search.Series(*brightness), search.Series(*colour)]
    quick = search.Shuffled(time, frequency)
    visit, rng = visit_labels(time), np.random.default_rng(0)
    start = np.array([time[visit == v].min() for v in range(visit.max() + 1)])
    peaks = quick.peaks(series)
    for row in peaks[:3]:
        shuffled = rng.permutation(start)[visit] + time - start[visit]
        drop = search.scan(shuffled, frequency, series)
        np.testing.assert_allclose(row, [*drop.max(axis=1), drop.sum(axis=0).max()], rtol=1e-3)


def test_height_of_a_peak_and_its_false_alarm_are_inverse():
    peaks = np.random.default_rng(0).uniform(0.2, 0.4, 40)
    chance = search.Chance.fit(peaks, n_visits=30, n_series=1)
    assert chance.false_alarm(chance.needed(0.01)) == pytest.approx(0.01)
    assert chance.false_alarm(peaks.max() + 0.1) < chance.false_alarm(peaks.mean()) < 1


def test_colour_has_a_false_alarm_probability_of_its_own(quiet):
    spectra, steady = quiet

    def change(time):
        return 0.1 * np.cos(2 * np.pi * time / PERIOD)

    changed = with_light(spectra, steady, change)
    found = chromatic_periodogram(changed, fit_steady(changed), 0.02, 3.0)
    assert found.colour_false_alarm < 1e-3
    assert found.best_colour_frequency * PERIOD == pytest.approx(1, abs=1e-3)
    assert found.to_table().meta["colour_false_alarm"] == found.colour_false_alarm
    assert chromatic_periodogram(spectra, steady, 0.02, 3.0).colour_false_alarm > 0.01


def test_noisy_stars_have_larger_limits(unknown):
    noisy = sensitivity(*simulated(noise=0.03), periods=(0.5, 50), n=400)
    assert 2 < noisy.half / unknown.half < 4


def test_a_star_that_changes_has_no_limit(quiet):
    spectra, steady = quiet

    def change(time):
        return 0.1 * np.cos(2 * np.pi * time / PERIOD)

    changed = with_light(spectra, steady, change)
    steady = fit_steady(changed)
    for options in ({"timebasis": Periodic(PERIOD)}, {"periods": (0.5, 50)}):
        result = sensitivity(changed, steady, **options, n=20)
        assert result.changes and result.p_value <= 0.01
        assert "does seem to change" in str(result)


def test_too_few_visits_allow_no_claim():
    result = sensitivity(*simulated(seed=1, n_visits=7), Periodic(PERIOD), n=20)
    assert np.isinf(result.limit) and np.isinf(result.half) and not result.found(1.0)
    assert "There is no limit" in str(result) and "7 visits only" in str(result)


TIMES = gaia_like_times(seed=3)


@pytest.mark.parametrize(
    "basis",
    [
        Periodic(PERIOD, 0.0, harmonics=4),
        Eclipses(PERIOD, 1700.0, 0.1),
        Eclipses(PERIOD, 1700.0, 0.1, secondary_phase=None),
        Smooth(400).bind(TIMES),
        States({t: "high" if t > 2600 else "low" for t in TIMES}, reference="low"),
        Template(TIMES, np.exp(-(((TIMES - 2500) / 200) ** 2))),
    ],
    ids=lambda b: b.name,
)
def test_added_changes_have_size_one(basis):
    draw = module._shapes(basis, basis.time_of(basis.grid(4000)))
    for seed in range(5):
        change = draw(np.random.default_rng(seed))
        assert np.ptp(change) == pytest.approx(1, abs=0.02)
        assert np.abs(change).max() <= 0.5 + 1e-9


def test_changes_in_eclipses_leave_the_rest_alone():
    basis = Eclipses(PERIOD, 1700.0, 0.1)
    phase = np.linspace(0.1, 0.4, 20)
    change = module._shapes(basis, basis.time_of(phase))(np.random.default_rng(0))
    assert np.ptp(change) == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"level": 1.0}, "between 0 and 1"),
        ({"level": 0.95, "n": 10}, "too few"),
        ({"periods": (5, 1)}, "shortest, longest"),
        ({"timebasis": Periodic(1.0), "periods": (1, 5)}, "not both"),
    ],
)
def test_mistakes_are_explained(quiet, options, message):
    with pytest.raises(ValueError, match=message):
        sensitivity(*quiet, **options)


def result(smallest, period=None, basis=None, **options):
    given = {"level": 0.9, "p_value": 0.4, "changes": False, **options}
    return Sensitivity(5, np.array(smallest), period=period, timebasis=basis, **given)


def test_limits_are_shares_of_the_tries():
    ten = result(np.arange(1, 11) / 100, basis=Smooth())
    assert (ten.half, ten.limit) == (0.05, 0.09)
    assert ten.found(0.05) == 0.5 and ten.found(0.001) == 0 and ten.found(1.0) == 1
    assert ten.interval == (0.08, np.inf)  # ten tries cannot tell how much larger it may be
    assert "9% (8% or more) that is slow would have been found in 90% of cases" in str(ten)
    more = result(np.arange(1, 101) / 1000, basis=Smooth())
    assert more.limit == 0.09 and "9% (8.7 to 9.4%) that is slow" in str(more)
    some = result([0.01] * 6 + [np.inf] * 4, basis=Smooth())
    assert np.isinf(some.limit) and some.half == 0.01
    assert "only 60% are found" in str(some) and "Half of them are found from 1%" in str(some)
    table = ten.to_table()
    assert table.meta["limit"] == 0.09 and list(table["smallest_found"]) == list(ten.smallest)


def test_limits_by_period():
    period = np.geomspace(0.1, 1000, 400)
    both = result(np.where(period < 10, 0.01, 0.02), period=period)
    ranges = both.by_period(4)
    assert [r.limit for r in ranges] == [0.01, 0.01, 0.02, 0.02]
    assert ranges[0].shortest == 0.1 and ranges[-1].longest == pytest.approx(1000)
    assert "any period from 0.1 to 1000 d" in str(both)
    assert both.to_table()["period"].unit == "d"
    assert result([0.01] * 10, basis=Smooth()).by_period() == []


def test_star_and_command_line(capsys, tmp_path, monkeypatch):
    star = vx.sample("quiet star")
    found = star.sensitivity(periods=(0.5, 5), n=200)
    assert 0.005 < found.limit < 0.05 and found.source_id == star.source_id
    with pytest.raises(TypeError, match="not a pattern of change"):
        star.sensitivity(0.7)
    asked = []

    def quick(self, timebasis=None, **options):
        asked.append((timebasis, options))
        return found

    monkeypatch.setattr(vx, "load", lambda *args, **options: star)
    monkeypatch.setattr(vx.Source, "sensitivity", quick)
    assert cli.main(["sensitivity", "Quiet", "--periods", "0.5", "5", "--out", str(tmp_path)]) == 0
    assert "would have been found in 95% of cases" in capsys.readouterr().out
    assert {p.suffix for p in tmp_path.glob("*_sensitivity.*")} == {".png", ".ecsv"}
    assert cli.main(["sensitivity", "Q", "--smooth", "--level", "90", "--out", str(tmp_path)]) == 0
    assert asked[0] == (None, {"level": 0.95, "periods": [0.5, 5.0]})
    assert isinstance(asked[1][0], Smooth) and asked[1][1]["level"] == 0.9


@pytest.mark.parametrize(
    "options, problem",
    [
        (["--period", "1", "--periods", "1", "2"], "not allowed with argument --period"),
        (["--smooth", "--periods", "1", "2"], "not allowed with argument --smooth"),
        (["--periods", "2", "1"], "the shortest period comes first"),
        (["--level", "100"], "must lie between 0 and 100"),
    ],
)
def test_wrong_options_stop_before_any_download(options, problem, capsys, monkeypatch):
    monkeypatch.setattr(vx, "load", lambda *args, **more: pytest.fail("asked for the star"))
    with pytest.raises(SystemExit):
        cli.main(["sensitivity", "Quiet", *options])
    assert problem in capsys.readouterr().err
