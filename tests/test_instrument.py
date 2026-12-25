"""Instrument layer: matrices, masks, steady spectrum, quality report, calibration file."""

import io
import json
import zipfile

import gaiaxpy as gx
import numpy as np
import pandas as pd
import pytest
from gaiaxpy.xp_epoch_spectra import evaluate_aij, evaluate_design
from servers import file_server

from varixp import calibration as cal
from varixp import instrument as ins
from varixp.core import BANDS, Config
from varixp.io import transfer
from varixp.model.reduction import reduce_transits
from varixp.quality import quality_report
from varixp.samples import FOLDER
from varixp.simulate import gaia_like_times, make_spectra
from varixp.steady import fit_steady

MINI = FOLDER / "calibration.h5"
STARS = {"showcase": "eclipsing_binary", "quiet": "quiet_star"}


@pytest.fixture(scope="module")
def epochs():
    return {n: pd.read_parquet(FOLDER / f"{stem}_spectra.parquet") for n, stem in STARS.items()}


@pytest.fixture(scope="module")
def stars(epochs):
    return {n: next(iter(ins.build_spectra(f, MINI).values())) for n, f in epochs.items()}


@pytest.fixture(scope="module")
def steady(stars):
    return {n: fit_steady(s) for n, s in stars.items()}


# --------------------------------------------------------------------------- matrices


def test_predictions_match_gaiaxpy_without_corrections(epochs):
    frame = epochs["showcase"]
    built = next(iter(ins.build_spectra(frame, MINI, quiet_star_corrections=False).values()))
    reference = evaluate_design(
        evaluate_aij(frame, gx.load_calibration_libraries(MINI), recover_non_nominal=True)
    ).set_index("transit_id")
    rng = np.random.default_rng(0)
    c = {"bp": rng.normal(size=51), "rp": rng.normal(size=55)}
    for s in built:
        row = reference.loc[s.transit_id]
        expected = row[f"{s.band}_a_ij"] @ row[f"{s.band}_design"] @ c[s.band]
        inside = (s.pwl >= 0) & (s.pwl <= 60)
        np.testing.assert_allclose(s.predict(c[s.band])[inside], expected[inside], atol=1e-10)
        assert not s.good[~inside].any() and not s.response[~inside].any()


def test_offset_moves_samples_before_the_response_is_evaluated(epochs):
    frame = epochs["quiet"].head(6)
    plain = next(iter(ins.build_spectra(frame, MINI, quiet_star_corrections=False).values()))
    offsets = {("rp", *s.config[:3]): 0.2 for s in plain}
    moved = next(iter(ins.build_spectra(frame, MINI, offsets=offsets).values()))
    for a, b in zip(plain, moved, strict=True):
        shift = 0.2 if a.band == "rp" else 0.0
        np.testing.assert_allclose(a.pwl - b.pwl, shift, atol=1e-5)
        np.testing.assert_allclose(a.u - b.u, shift, atol=1e-5)
        assert np.allclose(a.response, b.response) == (shift == 0)


def test_correction_only_touches_rp(epochs, stars):
    plain = ins.build_spectra(epochs["quiet"], MINI, quiet_star_corrections=False)
    for a, b in zip(next(iter(plain.values())), stars["quiet"], strict=True):
        assert np.array_equal(a.response, b.response) == (a.band == "bp")
        assert np.all(b.error[a.good] >= a.error[a.good])
        np.testing.assert_array_equal(a.flux, b.flux)


def test_response_derivative_is_a_slope():
    u = np.arange(0, 40, 0.5)
    response = np.exp(-0.5 * (np.arange(10, 30)[:, None] - u) ** 2)
    f = 3 + 0.7 * u + 0.01 * u**2
    np.testing.assert_allclose(
        ins.response_derivative(response) @ f, response @ (0.7 + 0.02 * u), rtol=1e-6
    )


def test_only_measured_configurations_are_corrected():
    assert ins.learned_correction("bp", Config(0, 1, 4, 0)) is None
    assert ins.learned_correction("rp", Config(0, 1, 4, 0)).shape[0] == 2


def test_offset_table_formats(tmp_path):
    path = tmp_path / "offsets.csv"
    path.write_text("fov,xp,gate,row,p16,p50,p86\n0,RP,11,3,0,0.12,1\n1,BP,none,2,0,-0.01,1\n")
    assert ins.read_offsets(path) == {("rp", 0, 3, 3): 0.12, ("bp", 1, 2, 4): -0.01}
    assert len(ins.measured_offsets()) == 2 * 2 * 7 * 4


# ------------------------------------------------------------------------------- masks


def smooth_flux():
    x = np.arange(60.0)
    return 1e4 * np.exp(-0.5 * ((x - 30) / 9) ** 2) + 50, np.full(60, 30.0)


@pytest.mark.parametrize("start", [-2, 0, 11, 30, 56, 58])
def test_charge_injection_is_found_and_nothing_else(start):
    flux, error = smooth_flux()
    flux = flux + error * np.random.default_rng(1).normal(size=60)
    lifted = np.zeros(60, bool)
    lifted[max(start, 0) : start + 4] = True
    flux[lifted] += 2.5e4
    np.testing.assert_array_equal(ins.find_charge_injections(flux, error), lifted)


def test_real_features_are_not_charge_injections():
    flux, error = smooth_flux()
    x = np.arange(60.0)
    for width in (1.0, 1.5, 2.5, 4.0):  # the narrowest line DR4 can show is about two samples wide
        for centre in (20.0, 30.5, 42.3):
            line = 8e4 * np.exp(-0.5 * ((x - centre) / width) ** 2)
            assert not ins.find_charge_injections(flux + line, error).any()
            if width > 1:
                assert not ins.find_spikes(flux + line, error, flux).any()
    assert not ins.find_charge_injections(flux, error).any()


@pytest.mark.parametrize("shape", [[1], [1, 0.9], [0.3, 1, 1], [1, 1, 0.4]])
def test_particle_hits_are_found(shape):
    flux, error = smooth_flux()
    hit = np.zeros(60, bool)
    hit[20 : 20 + len(shape)] = True
    spiky = flux.copy()
    spiky[hit] += 6e3 * np.array(shape)
    np.testing.assert_array_equal(ins.find_spikes(spiky, error, flux * 1.02), hit)


def test_masked_samples_are_accounted_for(stars):
    for spectra in stars.values():
        for s in spectra:
            inside = (s.pwl >= 0) & (s.pwl <= 60)
            lost = ~s.good & ~s.dpac_masked & np.isfinite(s.flux) & inside
            assert lost.sum() <= 5


def recorded_twice(frame, row, factor, later=0.0):
    """The table with a second record of a transit, ``factor`` times brighter, ``later`` days on."""
    again = frame.iloc[[row]].copy()
    for band in BANDS:
        again[f"{band}_flux"] = [x * factor for x in again[f"{band}_flux"]]
        again[f"{band}_obs_time"] += later
    again["transit_id"] += 1
    return pd.concat([frame, again], ignore_index=True), int(again["transit_id"].iloc[0])


def used(frame):
    """Everything that the steps of an analysis keep, and what they say about the rest."""
    spectra = next(iter(ins.build_spectra(frame, MINI).values()))
    steady = fit_steady(spectra)
    return spectra, steady, reduce_transits(spectra, steady, [2])


@pytest.mark.parametrize("name", ["quiet", "showcase"])
def test_a_window_that_missed_the_star_is_left_out(epochs, name):
    """Gaia recorded the star twice at one moment, the second time with 1% of its light."""
    frame, missed = recorded_twice(epochs[name], 10, 0.01)
    spectra, steady, reduced = used(frame)
    before = used(epochs[name])
    assert "missed the star (100 times fainter" in steady.rejected[missed]
    assert reduced.dropped[missed][1] == steady.rejected[missed]
    assert set(steady.rejected) - {missed} == set(before[1].rejected)
    for band in BANDS:
        np.testing.assert_allclose(steady.coefficients[band], before[1].coefficients[band])
    np.testing.assert_array_equal(reduced.transit_id, before[2].transit_id)
    table = quality_report(spectra, steady).table.set_index("transit_id")
    assert not table.used[missed].any() and (table.n_spikes[missed] == 0).all()


def test_only_a_second_window_proves_that_the_first_missed(epochs):
    """A star that fades by itself stays, also when it is back within hours."""
    faded, hours_later = recorded_twice(epochs["quiet"], 10, 0.01, later=0.074)
    spectra, _, _ = used(faded)
    assert not any(s.fault for s in spectra)
    assert all(s.good.sum() > 40 for s in spectra if s.transit_id == hours_later)
    timeless, _ = recorded_twice(epochs["quiet"], 10, 0.01, later=np.nan)
    assert not any(s.fault for s in next(iter(ins.build_spectra(timeless, MINI).values())))
    both, _ = recorded_twice(epochs["quiet"], 10, 0.7)
    assert not any(s.fault for s in used(both)[0])
    deep = epochs["quiet"].copy()  # both records of a moment show the star in eclipse
    for band in BANDS:
        deep[f"{band}_flux"] = [
            x * 0.02 if i == 10 else x for i, x in enumerate(deep[f"{band}_flux"])
        ]
    assert not any(s.fault for s in used(recorded_twice(deep, 10, 0.9)[0])[0])


# --------------------------------------------------------------------- steady spectrum


def test_steady_recovers_a_known_spectrum():
    spectra, truth = make_spectra(gaia_like_times(30, seed=3), noise=0.004, seed=3)
    fit = fit_steady(spectra, floor=0.0)
    assert not fit.rejected
    for band in BANDS:
        own = [s for s in spectra if s.band == band]
        got = np.array(
            [fit.scales[band][s.transit_id] * s.predict(fit.coefficients[band]) for s in own]
        )
        want = np.array(
            [truth["scales"][s.transit_id] * s.predict(truth["coefficients"][band]) for s in own]
        )
        assert np.std((got - want) / own[0].error.max()) < 0.35
        assert np.median(list(fit.scales[band].values())) == pytest.approx(1, abs=1e-6)
        d = own[0].response @ own[0].basis
        sigma = np.sqrt(np.einsum("ij,jk,ik->i", d, fit.covariances[band], d))
        s = truth["scales"]
        middle = np.median([s[i] for i in fit.scales[band]])
        pull = d @ (fit.coefficients[band] - middle * truth["coefficients"][band]) / sigma
        assert 0.6 < np.sqrt(np.mean(pull**2)) < 1.6


def test_flux_fault_in_one_photometer_is_rejected():
    spectra, truth = make_spectra(gaia_like_times(30, seed=4), bad_fraction=0.08, seed=4)
    fit = fit_steady(spectra)
    assert truth["bad"] and set(fit.rejected) == truth["bad"]
    assert all("BP and RP disagree" in r for r in fit.rejected.values())


def eclipse(wavelength, time):
    """One deep, strongly coloured eclipse per day: 60% at 400 nm, 20% at 900 nm."""
    phase = (np.atleast_1d(time) + 0.5) % 1 - 0.5
    depth = np.interp(wavelength, [400, 900], [0.6, 0.2])
    return 1 - np.exp(-0.5 * (phase / 0.04) ** 2)[:, None] * depth[None]


def test_coloured_eclipses_and_single_flares_survive():
    time = gaia_like_times(30, seed=5)
    flare = time[17]

    def ratio(wavelength, t):
        hot = 1.5 * (np.asarray(wavelength) / 400) ** -4
        return eclipse(wavelength, t) + (np.atleast_1d(t) == flare)[:, None] * hot

    spectra, _ = make_spectra(time, ratio, seed=5)
    assert eclipse(np.array([400.0]), time).min() < 0.6
    assert not fit_steady(spectra).rejected


def test_known_ratio_gives_the_spectrum_it_multiplies():
    time = gaia_like_times(30, seed=6)
    spectra, truth = make_spectra(time, eclipse, noise=0.004, scale_jitter=0, seed=6)
    fit = fit_steady(spectra, ratio=eclipse)
    assert np.std(list(fit.scales["bp"].values())) < 0.002
    s = next(s for s in spectra if s.band == "bp")
    want, got = (s.predict(c["bp"]) for c in (truth["coefficients"], fit.coefficients))
    assert np.max(np.abs(got - want)) < 0.005 * want.max()


def test_zero_weight_leaves_a_transit_out():
    spectra, _ = make_spectra(gaia_like_times(20, seed=7), seed=7)
    first = spectra[0].transit_id
    a = fit_steady([s for s in spectra if s.transit_id != first])
    b = fit_steady(spectra, weights={first: 0.0})
    np.testing.assert_allclose(a.coefficients["bp"], b.coefficients["bp"], rtol=1e-4, atol=1e-2)
    assert first in b.scales["bp"]


def test_real_stars(stars, steady):
    """The showcase keeps its eclipses and the quiet star has little colour scatter."""
    deep = [s for s in steady["showcase"].scales["bp"].values() if s < 0.75]
    assert len(deep) >= 2
    assert len(steady["showcase"].rejected) <= 3
    colour = 1e3 * np.array(window_colour(stars["quiet"], steady["quiet"]))
    assert 1.4826 * np.median(np.abs(colour - np.median(colour))) < 14


def window_colour(spectra, steady):
    amplitude = {}
    for s in spectra:
        lo, hi = (400, 500) if s.band == "bp" else (750, 900)
        k = s.good & (s.wavelength > lo) & (s.wavelength < hi)
        m = s.predict(steady.coefficients[s.band])[k]
        if k.sum() > 4 and s.transit_id not in steady.rejected:
            w = 1 / s.error[k] ** 2
            amplitude.setdefault(s.transit_id, {})[s.band] = (w * m) @ s.flux[k] / ((w * m) @ m)
    return [-2.5 * np.log10(a["bp"] / a["rp"]) for a in amplitude.values() if len(a) == 2]


# ------------------------------------------------------------------------------ quality


def test_quality_report_accounts_for_every_spectrum(stars, steady):
    q = quality_report(stars["showcase"], steady["showcase"])
    assert list(q.table.columns) == list(q.COLUMNS)
    assert len(q.table) == len(stars["showcase"])
    for band in BANDS:
        assert q.residuals[band].shape == q.pwl[band].shape
        assert len(q.residuals[band]) == (q.table.band == band).sum()
    assert (q.table.reason[~q.table.used] != "").all()
    assert (q.table.n_spikes > 0).any() == any("Charge injections" in w for w in q.warnings)


def test_masking_that_follows_brightness_is_reported():
    spectra, _ = make_spectra(gaia_like_times(30, seed=8), eclipse, seed=8)
    clean = quality_report(spectra, fit_steady(spectra)).warnings
    assert not any("DPAC masked" in w for w in clean)
    for s in spectra:
        if s.band == "bp" and eclipse(np.array([400.0]), s.time)[0, 0] < 0.8:
            s.dpac_masked[10:18] = True
            s.good &= ~s.dpac_masked
    warnings = quality_report(spectra, fit_steady(spectra)).warnings
    assert any("DPAC masked BP" in w for w in warnings)


# --------------------------------------------------------------------- calibration file


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("VARIXP_HOME", str(tmp_path / "home"))
    monkeypatch.delenv(cal.ENVIRONMENT, raising=False)
    return tmp_path / "home"


def hdf5(path):
    path.write_bytes(cal.HDF5 + path.name.encode())
    return path


def test_find_calibration_order(home, tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="varixp calibration --download"):
        cal.find_calibration()
    files = [hdf5(tmp_path / n) for n in ("a.h5", "b.h5", "c.h5")]
    home.mkdir()
    hdf5(home / cal.FILE_NAME)
    assert cal.find_calibration() == home / cal.FILE_NAME
    cal.set_calibration(files[0])
    assert cal.find_calibration() == files[0].resolve()
    monkeypatch.setenv(cal.ENVIRONMENT, str(files[1]))
    assert cal.find_calibration() == files[1]
    assert cal.find_calibration(files[2]) == files[2]
    with pytest.raises(FileNotFoundError, match=r"missing\.h5.*--set"):
        cal.find_calibration(tmp_path / "missing.h5")


def test_wrong_calibration_files_are_refused(home, tmp_path, monkeypatch):
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(tmp_path))
    right = hdf5(tmp_path / "right.h5")
    assert cal.set_calibration("~/right.h5") == right.resolve()
    monkeypatch.setenv(cal.ENVIRONMENT, "~/right.h5")
    assert cal.find_calibration() == right
    (tmp_path / "gaiaxpy.zip").write_bytes(b"PK\x03\x04")
    with pytest.raises(ValueError, match="Unzip it"):
        cal.set_calibration(tmp_path / "gaiaxpy.zip")
    (tmp_path / "notes.txt").write_text("hello")
    with pytest.raises(ValueError, match="not ESA's calibration file"):
        cal.set_calibration(tmp_path / "notes.txt")


def test_checksum_is_remembered_until_the_file_changes(home, tmp_path):
    f = tmp_path / "a.h5"
    f.write_bytes(b"abc")
    first = cal.provenance(f)
    assert first["size"] == 3 and first["sha256"].startswith("ba7816bf")
    known = json.loads((home / "config.json").read_text())
    known["checksums"][str(f.resolve())]["sha256"] = "remembered"
    (home / "config.json").write_text(json.dumps(known))
    assert cal.provenance(f)["sha256"] == "remembered"
    f.write_bytes(b"abcd")
    assert cal.provenance(f)["sha256"] != "remembered"


def test_a_checksum_that_cannot_be_kept_is_no_problem(home, tmp_path, monkeypatch):
    def refuse(path, write):
        raise PermissionError(13, "Permission denied")

    f = hdf5(tmp_path / "a.h5")
    monkeypatch.setattr(cal.cache, "replace", refuse)
    assert len(cal.provenance(f)["sha256"]) == 64
    with pytest.raises(OSError, match="VARIXP_HOME to a folder where it can"):
        cal.set_calibration(f)


@pytest.mark.parametrize("text", ["", "{", "[1]", "3"])
def test_damaged_settings_name_their_file(home, text):
    home.mkdir(exist_ok=True)
    (home / "config.json").write_text(text)
    with pytest.raises(ValueError, match=r"config\.json is damaged\. Delete it"):
        cal.find_calibration()
    (home / "config.json").write_text("{}", "utf-8-sig")  # as Windows PowerShell writes it
    with pytest.raises(FileNotFoundError):
        cal.find_calibration()


def test_download_replaces_a_lost_file(home, tmp_path, monkeypatch):
    """The download breaks off once, and an older setting points to a file that is gone."""
    lost = hdf5(tmp_path / "lost.h5")
    cal.set_calibration(lost)
    lost.unlink()
    with pytest.raises(FileNotFoundError, match="set_calibration"):
        cal.find_calibration()

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        z.writestr(f"gaia-dr4-gaiaxpy/{cal.FILE_NAME}", cal.HDF5 + bytes(range(256)) * 40)
    asked = []
    monkeypatch.setattr(transfer, "WAIT", 0)
    monkeypatch.setattr(transfer, "BLOCK", 64)
    with file_server(buffer.getvalue(), asked, breaks=1) as url:
        path = cal.download_calibration(url)
    assert len(asked) == 2 and asked[1].startswith("bytes=")
    assert path.read_bytes().startswith(cal.HDF5) and path.stat().st_size == 8 + 256 * 40
    assert cal.find_calibration() == path
    assert {p.name for p in home.iterdir()} == {cal.FILE_NAME, "config.json", "calibration.lock"}

    with file_server(b"<html>Sorry</html>", []) as url, pytest.raises(ValueError, match="damaged"):
        cal.download_calibration(url)
    assert cal.find_calibration() == path  # the good file is still there
    monkeypatch.setattr(cal, "DISK", 1e18)
    with pytest.raises(OSError, match="VARIXP_HOME"):
        cal.download_calibration(url)
