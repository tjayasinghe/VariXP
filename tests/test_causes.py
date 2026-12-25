"""Causes of a change, offline: changes of known cause in the transits of a real quiet star.

Black bodies stand in for the downloaded model atmospheres.
"""

import copy
import subprocess
import sys
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pytest
from test_sed import PARALLAX, TRUTH, black_bodies

import varixp as vx
from varixp import cli
from varixp.model.reduction import _g_integrals
from varixp.samples import FOLDER
from varixp.sed import CoefficientData, Explanation, explain_change, extinction_curve, fit_star
from varixp.sed import causes as module
from varixp.sed.atmospheres import OPTICAL
from varixp.sed.fit import N_OPTICAL, StarModel

PERIOD = 0.7313
OPTIONS = {"calibration": FOLDER / "calibration.h5", "use_archive": False}


class ModelStar:
    """A model star with the noise, sampling and instrument of a real quiet star."""

    def __init__(self):
        self.grid = black_bodies(np.arange(3500.0, 12001, 250))
        self.source = vx.sample("quiet star")
        self.steady = self.source.steady
        self.real = CoefficientData.from_steady(self.steady)
        self.model = StarModel(self.real, PARALLAX, grid=self.grid)
        self.see = self.model.operator[:106]
        self.p = TRUTH.copy()
        self.p[4] += 0.5 * np.log(self.real.coefficients[0] / (self.see[0] @ self.flux()))
        data = replace(self.real, coefficients=self.see @ self.flux())
        self.star = fit_star(data, PARALLAX, None, (0.4, 0.02), grid=self.grid, n_steps=60)

    def flux(self, teff=1.0, size=1.0):
        """Flux at Earth after a relative change of temperature and radius."""
        p = self.p.copy()
        p[0] += np.log(teff)
        p[4] += np.log(size)
        return self.model.flux(p)[0]

    def seen(self, flux):
        """Transits and G photometry of a star whose flux at Earth is ``flux(phase)``."""
        g = np.concatenate([_g_integrals()[b] for b in ("bp", "rp")])
        usual, spectra, anchor = g @ self.see @ self.flux(), [], {}
        for s in self.source.spectra:
            c = self.see @ flux(2 * np.pi * s.time / PERIOD)
            part = np.split(c - self.real.coefficients, [51])[s.band == "rp"]
            matrix = self.steady.to_official.get(s.band)
            part = part if matrix is None else np.linalg.solve(matrix, part)
            scale = self.steady.scales[s.band].get(s.transit_id, 1.0)
            new = copy.copy(s)
            new.flux = s.flux + scale * (s.response @ (s.basis @ part))
            spectra.append(new)
            anchor[s.transit_id] = (float(g @ c / usual), 0.002)
        return spectra, anchor

    def explain(self, flux, basis=None):
        spectra, anchor = self.seen(flux)
        steady = vx.steady.fit_steady(spectra, source_id=5)
        basis = basis or vx.Periodic(PERIOD, epoch=0.0, harmonics=1)
        fit = vx.model.fit_ratio(spectra, steady, basis, anchor=anchor)
        return explain_change(spectra, fit, self.star, anchor)


@pytest.fixture(scope="module")
def pulsator():
    return ModelStar()


def change(star, cause):
    """The flux of the star at an angle ``x`` through its cycle."""
    base = star.flux()
    up = lambda x: (1 + np.cos(x)) / 2  # noqa: E731
    if cause == "temperature":
        return lambda x: star.flux(1 + 0.04 * np.cos(x))
    if cause == "temperature and size":
        return lambda x: star.flux(1 + 0.04 * np.cos(x), 1 + 0.04 * np.sin(x))
    if cause == "size":
        return lambda x: star.flux(size=1 + 0.1 * np.cos(x))
    if cause == "dust":
        dimming = -0.4 * np.log(10) * extinction_curve(star.model.grid.wavelength, 4.0)
        return lambda x: base * np.exp(0.8 * up(x) * dimming)
    if cause == "spots":
        return lambda x: base + 0.35 * up(x) * (star.flux(0.7) - base)
    if cause == "hot light":
        hot = np.r_[module.black_body(20000), np.zeros(len(base) - N_OPTICAL)]
        return lambda x: base + 0.4 * up(x) * hot * base[200] / hot[200]
    if cause == "line":
        line = np.zeros(len(base))
        line[: len(OPTICAL)] = np.maximum(1 - np.abs(OPTICAL - 656.3), 0)
        return lambda x: base + 15 * up(x) * base[250] * line
    if cause == "wave":  # nothing in nature
        wave = np.zeros(len(base))
        wave[: len(OPTICAL)] = np.sin(OPTICAL / 40)
        return lambda x: base * (1 + 0.1 * np.cos(x) * wave)
    return lambda x: base


@pytest.fixture(scope="module")
def explained(pulsator):
    """Each explanation is worked out once."""
    known = {}

    def explain(cause):
        if cause not in known:
            known[cause] = pulsator.explain(change(pulsator, cause))
        return known[cause]

    return explain


@pytest.mark.parametrize(
    "cause", ["temperature", "temperature and size", "size", "dust", "spots", "hot light", "line"]
)
def test_the_true_cause_is_found(explained, cause):
    name = cause.split()[0] if cause != "hot light" else cause
    found = explained(cause)
    assert name in found.possible, str(found)
    assert not found.unexplained
    if cause == "spots":  # they look like a change of temperature and size
        assert set(found.possible) <= {"spots", "temperature"}, str(found)
        return
    assert found.answer == name, str(found)
    assert found.headline.startswith("Most likely cause")


def test_the_size_of_the_cause_is_right(explained):
    heat = explained("temperature")["temperature"]
    assert np.expm1(heat.swing) == pytest.approx(0.08, rel=0.15)
    both = explained("temperature and size")["temperature"]
    assert both.size_change == pytest.approx(1.04 / 0.96, abs=0.02)
    assert "and size by a factor of" in both.detail
    dust = explained("dust")["dust"]
    assert dust.swing == pytest.approx(0.8, rel=0.15)
    assert 3 <= dust.kind <= 5.5
    assert explained("size")["size"].size_change == pytest.approx(1.1 / 0.9, abs=0.02)


def test_a_cause_without_models_is_never_ruled_out(pulsator, explained):
    """The models of this star end just below its temperature, as they do for a real cool star."""
    cool = copy.copy(pulsator)
    cool.star = replace(pulsator.star, grid=black_bodies(np.arange(5500.0, 12001, 250)))
    assert explained("dust").possible == ["dust"]
    found = cool.explain(change(pulsator, "dust"))
    assert found.answer is None and not found.unexplained
    assert found.possible[0] == "dust" and set(found.possible[1:]) == {"temperature", "spots"}
    assert not found["temperature"].tried and not found["spots"].tried
    assert found["spots"].state == "not tried"
    assert found["temperature"].detail == "the models end at 5500 K"
    assert list(found.to_table()["tried"]) == [True, True, True, False, False]
    found.plot()
    plt.close("all")
    # Spots cannot hide more than half of the star, whatever their temperature.
    deep = cool.explain(lambda x: pulsator.flux(size=1 + 0.25 * np.cos(x)))
    assert deep["spots"].state == "ruled out (more than 50% of the star)"
    # A change like none of the causes may still be one that was not tried.
    strange = cool.explain(change(pulsator, "wave"))
    assert strange.unexplained
    assert ("could be tried" in strange.headline) == any(not c.tried for c in strange.causes)


def test_nothing_to_explain_means_cannot_tell(explained):
    found = explained("nothing")
    assert found.answer is None and not found.unexplained and not found.supported
    assert len(found.possible) == 5
    assert all(np.isnan(c.share) for c in found.causes)
    assert found.headline.startswith("Cannot tell: ") and "explains" not in str(found)
    assert any("supports no change of colour" in w for w in found.warnings)


def test_a_change_like_none_of_them_is_called_unexplained(explained):
    found = explained("wave")
    assert found.unexplained and found.answer is None
    assert found.headline.startswith("None of these causes explains the change")
    assert "not enough" in str(found) and "possible" not in str(found)


def test_a_change_without_a_period(pulsator):
    heights = []

    def flux(x):
        time = x * PERIOD / 2 / np.pi
        heights.append(np.exp(-(((time - 2500) / 200) ** 2)))
        return pulsator.flux(1 + 0.1 * heights[-1])

    found = pulsator.explain(flux, vx.Smooth())
    assert max(heights) > 0.5  # Gaia saw the outburst
    assert "temperature" in found.possible and "size" not in found.possible


def test_functions_follow_every_cause(pulsator):
    fit = vx.model.fit_ratio(
        pulsator.source.spectra, pulsator.steady, vx.Periodic(PERIOD, 0.0, harmonics=1), n_null=9
    )
    functions = module.Functions(fit.steady, module.N_GRID, module.FAINTEST)
    tracks, lines = module._tracks(pulsator.star, fit, functions), module._lines(functions, fit)
    module._describe(functions, tracks, lines)
    assert functions.error < 0.01
    assert functions.values.shape == (module.N_FUNCTIONS, 2 * module.N_GRID)
    np.testing.assert_allclose(functions.coefficients(np.ones((1, 180)))[0, 0], 1, atol=1e-9)
    for track in (t for versions in tracks.values() for t in versions):
        i = np.abs(track.x).argmin()
        np.testing.assert_allclose(track.curves[i], 1, atol=1e-9)
        assert track.brightness[i] == pytest.approx(1)
        assert np.all(np.diff(track.brightness) * np.sign(np.diff(track.brightness[:2])) > 0)
    # The misfit of a colour is that of the samples, after scaling each transit to fit it best.
    data = module._Colours(
        pulsator.source.spectra, fit, functions, functions.coefficients(lines)[:, 1:], None
    )
    data._adopt(np.zeros((module.N_FUNCTIONS - 1,) * 2))
    colour = np.random.default_rng(0).normal(0, 0.02, (len(data.time), module.N_FUNCTIONS - 1))
    P, b = data.reduced.P["own"], data.reduced.b["own"]
    expected = []
    for c, p, v in zip(colour, P, b, strict=True):
        m, a = np.r_[1, c], np.linalg.solve(p, v)
        scales = np.linspace(0.8, 1.2, 4001)[:, None] / a[0]
        off = scales * a - m
        expected.append(np.einsum("sk,kl,sl->s", off, p, off).min() * a[0] ** 2)
    np.testing.assert_allclose(data.misfit(colour), expected, rtol=1e-3)


def test_eclipses_are_refused_before_any_download(monkeypatch):
    star = vx.sample("eclipsing binary")
    result = vx.source.Analysis(star, replace(vx.simulate.make_fit()[0], timebasis=ECLIPSES))
    monkeypatch.setattr(vx.Source, "parameters", lambda self: pytest.fail("downloads models"))
    with pytest.raises(ValueError, match="binary_parameters"):
        result.explain()


ECLIPSES = vx.Eclipses(1.0, epoch=0.0, duration=0.1)


def test_an_eclipsing_star_with_another_pattern_is_warned_about(monkeypatch, explained):
    star = vx.sample("eclipsing binary")
    fit = replace(vx.simulate.make_fit()[0], timebasis=vx.Periodic(1.0, 0.0, harmonics=1))
    found = copy.copy(explained("size"))
    found.warnings = []
    monkeypatch.setattr("varixp.source.explain_change", lambda *_: found)
    result = vx.source.Analysis(star, fit).explain(star="given")
    assert "eclipsing binary" in result.warnings[0]


@pytest.mark.parametrize("cause", ["temperature", "dust", "line", "nothing", "wave"])
@pytest.mark.parametrize("width", ["single", "double"])
def test_figure(explained, cause, width):
    found = explained(cause)
    figure = found.plot(width=width)
    said = " ".join(t.get_text() for t in figure.findobj(plt.Text)).replace("\n", " ")
    assert found.headline in said
    for c in found.causes:
        assert c.name.capitalize() in said
    if cause == "nothing":
        assert "%" not in said
    found.plot(ax=plt.subplots()[1])
    plt.close("all")


def test_table(explained, tmp_path):
    found = explained("dust")
    table = found.to_table()
    assert list(table["cause"]) == [c.name for c in found.causes]
    assert table.meta["answer"] == "dust" and table["possible"].sum() == 1
    assert explained("nothing").to_table().meta["answer"] == "cannot tell"
    for suffix in (".ecsv", ".csv", ".fits", ".parquet"):
        assert explained("line").save(tmp_path / f"causes{suffix}").exists()
    assert found["dust"].possible
    with pytest.raises(KeyError, match="ghosts"):
        found["ghosts"]
    assert repr(found).startswith("<varixp.Explanation Gaia DR4 5: Most likely cause: dust")


def test_command_line(explained, monkeypatch, tmp_path, capsys):
    star = vx.sample("quiet star")
    monkeypatch.setattr(vx, "load", lambda *_, **__: star)
    monkeypatch.setattr(vx.Source, "parameters", lambda self, **_: "parameters")
    given = []

    def quick(self, parameters=None):
        given.append(parameters)
        return explained("dust")

    monkeypatch.setattr(vx.source.Analysis, "explain", quick)
    assert cli.main(["explain", "Quiet", "--period", "0.7313", "--out", str(tmp_path)]) == 0
    said = capsys.readouterr().out
    assert "Most likely cause: dust" in said and "colour change" in said.lower()
    assert given == ["parameters"]
    assert {p.suffix for p in tmp_path.glob("*_causes.*")} == {".png", ".ecsv"}


def test_modules_can_be_imported_in_any_order():
    first = ("products", "plot", "sed", "sed.causes", "products.lines")
    run = [subprocess.Popen([sys.executable, "-c", f"import varixp.{name}"]) for name in first]
    assert {name: p.wait() for name, p in zip(first, run, strict=True)} == dict.fromkeys(first, 0)


def test_every_answer_has_a_name():
    assert set(module._NAMES) == set(module.CAUSES)
    assert module._either(["size"]) == "size"
    assert module._either(["dust", "size", "spots"]) == "dust, size or cool spots"
    assert issubclass(Explanation, vx.core.Result)
