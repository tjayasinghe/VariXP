"""The 3D dust map, with a small made-up map in place of the 421 MB download."""

import gzip
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy_healpix import HEALPix
from servers import file_server

import varixp as vx
from varixp.cli import main
from varixp.io import transfer
from varixp.samples import FOLDER
from varixp.sed import dustmap, extinction_curve, map_extinction

N_SIDE = 4
SIMPLE = {
    "b_lim": 30.0,
    "bubble": 0.1,
    "h": 0.1,
    "diffuse_dust_rho": 0.0,
    **{f"Cum_EBV_{k}": 0.0 for k in range(1, 5)},
    **{f"span_{k}": 5.0 for k in range(1, 5)},
    **{f"distance_{k}": 0.01 for k in range(1, 5)},
    "sigma": 0.03,
    "sigma_0_2": 0.02,
    "sigma_1_4": 0.05,
    "sigma_2_max": 0.07,
    "max_distance": 5.0,
}
CLOUD = {"Cum_EBV_1": 0.2, "span_1": 0.05, "distance_1": 0.3}  # its middle is at 0.5 kpc


def table(**values):
    """Every pixel alike, apart from ``values`` given as one number per pixel."""
    s = {**SIMPLE, **values}
    n = 12 * N_SIDE**2
    return np.stack([np.broadcast_to(s[c], n) for c in dustmap.COLUMNS], axis=1).astype("<f4")


@pytest.fixture
def one_cloud(no_dust_map):
    dustmap.write_map(lambda: [table(**CLOUD)], no_dust_map)
    return no_dust_map


def test_dust_along_one_line_of_sight():
    s = {name: np.array([value]) for name, value in {**SIMPLE, **CLOUD}.items()}
    ebv = np.array([dustmap._along(s, np.array([x]))[0] for x in (0.05, 0.3, 0.5, 0.7, 4.0)])
    np.testing.assert_allclose(ebv, [0, 0, 0.1, 0.2, 0.2], atol=1e-6)
    s |= {"Cum_EBV_1": np.array([0.0]), "diffuse_dust_rho": np.array([0.5])}
    layer = 0.1 / np.sin(np.radians(30)) * 0.5  # all the dust of the smooth layer
    inside, far = (dustmap._along(s, np.array([x]))[0] for x in (0.05, 50.0))
    assert inside == pytest.approx(0, abs=1e-9)
    assert far == pytest.approx(layer * (2 - np.exp(-0.1 / 0.2)))  # with the bubble's wall
    steps = [dustmap._along(s, np.array([x]))[0] for x in np.geomspace(0.01, 20, 200)]
    assert np.all(np.diff(steps) >= 0)


def test_a_damaged_map_says_which_file_and_what_to_do(one_cloud):
    one_cloud.write_bytes(b"not a map")
    with pytest.raises(dustmap.NoDustMap, match=r"is damaged\. Run `varixp dust-map --download`"):
        dustmap.reddening(10.0, 20.0, 1.0)


def test_scatter_depends_on_distance():
    s = {name: np.full(4, value) for name, value in SIMPLE.items()}
    found = dustmap._scatter(s, np.array([0.5, 1.5, 3.0, 6.0]))
    np.testing.assert_allclose(found, [0.02, 0.02, 0.05, 0.07])


def test_each_position_gets_its_own_pixel(no_dust_map):
    n = 12 * N_SIDE**2
    amount = np.arange(n) // 3 * 0.01  # neighbours share a line of sight
    rows = table(**CLOUD | {"Cum_EBV_1": amount})
    dustmap.write_map(lambda: np.array_split(rows, 5), no_dust_map)
    with h5py.File(no_dust_map) as file:
        assert file["rows"].shape == (n // 3, len(dustmap.COLUMNS))
    rng = np.random.default_rng(0)
    ra, dec = rng.uniform(0, 360, 50), rng.uniform(-90, 90, 50)
    place = SkyCoord(ra * u.deg, dec * u.deg).galactic
    want = amount[HEALPix(N_SIDE, "ring").lonlat_to_healpix(place.l, place.b)]
    np.testing.assert_allclose(dustmap.reddening(ra, dec, np.full(50, 3.0))[0], want, atol=1e-6)


def test_extinction_of_a_star(one_cloud):
    behind = map_extinction(10, 20, (1.0, 0.01))
    blue, visual = extinction_curve([440, 550])
    assert behind.value * (blue - visual) == pytest.approx(0.2, abs=1e-6)
    assert behind.value == pytest.approx(0.6, rel=0.05)
    assert 0.02 * 3 < behind.error < 0.12
    assert not behind.beyond
    assert map_extinction(10, 20, (10.0, 0.01)).value == pytest.approx(0, abs=1e-6)
    inside = [map_extinction(10, 20, (2.0, error)).error for error in (0.001, 0.15)]
    assert inside[1] > 2 * inside[0]  # the distance says how much of the cloud is in front


def test_beyond_the_map_only_missing_dust_matters(no_dust_map):
    """The last star of this map is at 5 kpc."""
    far, near = (0.1, 0.001), (1.0, 0.01)
    dustmap.write_map(lambda: [table(**CLOUD)], no_dust_map)
    assert not map_extinction(10, 20, far).beyond  # nothing but the one cloud
    disc = table(h=3.0, diffuse_dust_rho=0.1, **CLOUD)
    dustmap.write_map(lambda: [disc], no_dust_map)
    assert map_extinction(10, 20, far).beyond
    assert not map_extinction(10, 20, near).beyond
    assert map_extinction(10, 20, (0.1, 0.1)).beyond  # it may be anywhere


def test_poor_parallax_averages_over_the_distances_it_allows(one_cloud):
    behind = map_extinction(10, 20, (1.0, 0.01))
    far, close = map_extinction(10, 20, (0.05, 0.1)), map_extinction(10, 20, (2.0, 1.0))
    assert far.value == pytest.approx(behind.value, rel=0.01) and not far.beyond
    assert far.error < 1.5 * behind.error  # no matter where it is, all the dust is in front
    assert 0.6 * behind.value < close.value < behind.value
    assert close.error > 2 * behind.error
    assert map_extinction(10, 20, (-0.3, 0.1)).value == pytest.approx(behind.value, rel=0.01)


def test_average_ends_where_the_parallax_ends(no_dust_map):
    """It once ran to 100 kpc for every parallax below 10 times its error."""
    dustmap.write_map(lambda: [table(h=3.0, diffuse_dust_rho=0.1, **CLOUD)], no_dust_map)
    better, worse = (map_extinction(10, 5, (1.0, error)) for error in (0.099, 0.101))
    assert worse.value == pytest.approx(better.value, rel=0.05)
    assert worse.error == pytest.approx(better.error, rel=0.4)
    assert not worse.beyond  # this map ends at 5 kpc, and the star is within 1.3 kpc


def test_source_id_holds_the_position():
    ra, dec = dustmap.position(2205311401215067904)  # WX Cep
    assert ra == pytest.approx(337.816, abs=0.05)
    assert dec == pytest.approx(63.522, abs=0.02)


@pytest.fixture
def packed(tmp_path, monkeypatch):
    """A small map in the authors' format, with its columns in another order."""
    rows = table(**CLOUD)
    columns = [fits.Column(n, "E", array=v) for n, v in zip(dustmap.COLUMNS, rows.T, strict=True)]
    fits.BinTableHDU.from_columns(columns[::-1]).writeto(tmp_path / "map.fits")
    path = tmp_path / "data_v3.fits.gz"
    path.write_bytes(gzip.compress((tmp_path / "map.fits").read_bytes()))
    monkeypatch.setattr(dustmap, "SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    return path


def test_download_is_checked_and_packed(no_dust_map, packed, monkeypatch):
    killed = no_dust_map.with_name(f"{dustmap.WORK}1")  # left by a process that was stopped
    killed.mkdir()
    (killed / dustmap.NAME).write_text("half a map")
    assert vx.download_dust_map(packed) == no_dust_map
    assert dustmap.reddening(10, 20, 1.0)[0] == pytest.approx(0.2, abs=1e-6)
    vx.download_dust_map(packed)  # again, over a map that was in use
    assert [p.name for p in no_dust_map.parent.iterdir()] == [no_dust_map.name]
    no_dust_map.unlink()
    monkeypatch.setattr(dustmap, "SHA256", "0")
    with pytest.raises(ValueError, match="not the file"):
        vx.download_dust_map(packed)
    monkeypatch.setattr(dustmap, "DISK", 1e18)
    with pytest.raises(OSError, match="disk space"):
        vx.download_dust_map(packed)
    assert not list(no_dust_map.parent.iterdir())


def test_broken_download_goes_on_where_it_stopped(no_dust_map, packed, monkeypatch):
    asked = []
    monkeypatch.setattr(transfer, "WAIT", 0)
    monkeypatch.setattr(transfer, "BLOCK", 64)
    with file_server(packed.read_bytes(), asked, breaks=2) as url:
        vx.download_dust_map(url)
    assert len(asked) == 3 and asked[0] is None and asked[1].startswith("bytes=")
    assert dustmap.reddening(10, 20, 1.0)[0] == pytest.approx(0.2, abs=1e-6)


def test_first_lookup_sets_up_the_map_once(no_dust_map, monkeypatch, capsys):
    downloads = []

    def download():
        downloads.append(1)
        time.sleep(0.2)
        dustmap.write_map(lambda: [table(**CLOUD)], no_dust_map)

    monkeypatch.setattr(dustmap, "download_dust_map", download)
    with ThreadPoolExecutor(4) as pool:  # as when many stars are fitted side by side
        found = list(pool.map(lambda _: map_extinction(10, 20, (1.0, 0.01)), range(4)))
    assert len(downloads) == 1 and len(set(found)) == 1
    assert "421 MB" in capsys.readouterr().err


@pytest.fixture
def asked(monkeypatch):
    """A star whose fit only reports which extinction it was given."""
    star = vx.Source(vx.io.read_epochs(FOLDER / "quiet_star_spectra.parquet"), use_archive=False)
    seen = SimpleNamespace(star=star, a0=0.6)

    class Fitted(dict):
        def __init__(self, *args, **options):
            super().__init__(a0=seen.a0)
            seen.extinction, self.summary = args[3], {}
            self.warnings, self.dust_map = [], None

    monkeypatch.setattr(vx.source, "fit_star", Fitted)
    monkeypatch.setattr(
        star, "_measurements", lambda p, i: vx.source._Measurements(None, p, None, False)
    )
    return seen


def test_fit_uses_the_map_unless_told_otherwise(one_cloud, asked):
    star, near = asked.star, (1.0, 0.01)
    found = star.parameters(parallax=near)
    assert asked.extinction == found.dust_map == star.dust_map(near)
    assert not found.warnings
    star.parameters(parallax=near, extinction=None)
    assert asked.extinction is None
    star.parameters(parallax=near, extinction=(0.3, 0.1))
    assert asked.extinction == (0.3, 0.1)
    star.parameters(parallax=(0.1, 0.1))
    assert asked.extinction == star.dust_map((0.1, 0.1))
    star.parameters()  # no parallax at all
    assert asked.extinction is None
    with pytest.raises(ValueError, match="extinction"):
        star.parameters(parallax=near, extinction="sfd")


def test_map_that_does_not_help_is_reported(one_cloud, asked):
    dustmap.write_map(lambda: [table(h=3.0, diffuse_dust_rho=0.1, **CLOUD)], one_cloud)
    far = asked.star.parameters(parallax=(0.1, 0.001))
    assert asked.extinction is None and far.dust_map is None
    assert "lower limit" in far.warnings[0]
    asked.a0 = 1.5
    assert "does not fit the dust map" in asked.star.parameters(parallax=(1.0, 0.01)).warnings[0]


def test_without_a_map_the_spectrum_decides(asked, monkeypatch):
    tries = []

    def fail():
        tries.append(1)
        raise transfer.ArchiveError("the download broke off")

    monkeypatch.setattr(dustmap, "download_dust_map", fail)
    for _ in range(2):  # the second star does not wait for another download
        found = asked.star.parameters(parallax=(1.0, 0.01))
        assert asked.extinction is None and found.dust_map is None
        assert "the download broke off" in found.warnings[0]
        assert "spectrum alone" in found.warnings[0]
    assert len(tries) == 1
    with pytest.raises(OSError, match="could not be set up"):
        asked.star.dust_map((1.0, 0.01))
    asked.star.parameters()  # no distance, so no need for the map
    assert not asked.star.parameters(parallax=(1.0, 0.01), extinction=None).warnings


def test_command_line(no_dust_map, monkeypatch, capsys):
    assert main(["dust-map"]) == 1
    assert "--download" in capsys.readouterr().err
    used = []

    class Star:
        source_id = 1

        def parameters(self, extinction):
            used.append(extinction)
            raise ValueError("enough")

    monkeypatch.setattr(vx, "load", lambda *a, **k: Star())
    for options in ([], ["--no-dust-map"], ["--extinction", "0.3", "0.05"]):
        main(["parameters", "1", *options])
    assert used == ["map", None, (0.3, 0.05)]
    no_dust_map.write_text("")
    assert main(["dust-map"]) == 0
    assert str(no_dust_map) in capsys.readouterr().out


@pytest.mark.network
def test_the_authors_still_offer_this_file():
    reply = requests.head(dustmap.URL, allow_redirects=True, timeout=60)
    assert reply.ok and int(reply.headers["Content-Length"]) == 420_972_773
