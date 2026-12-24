"""Turning names, positions and DR3 numbers into DR4 numbers. No test needs the internet."""

import numpy as np
import pandas as pd
import pytest
import requests
from astropy.coordinates import SkyCoord

from varixp.io import archive, names

WX_CEP = 2205311401215067904
SESAME = """<?xml version="1.0"?><Sesame><Target><name>x</name><Resolver name="Simbad">
<jradeg>337.81578405</jradeg><jdedeg>63.52265394</jdedeg>
<pm><pmRA>{pm}</pmRA><pmDE>{pm}</pmDE></pm><oname>V* WX Cep</oname>
<alias>HD 213631</alias>{alias}</Resolver></Target></Sesame>"""


class Reply:
    def __init__(self, text):
        self.content = text.encode()

    def raise_for_status(self):
        pass


@pytest.fixture
def service(monkeypatch, tmp_path):
    """A stand-in for the internet: ``queries`` lists what was asked, ``tables`` answers TAP."""

    class Service:
        queries, tables, sesame = [], [], SESAME.format(pm=0, alias="")

        def tap(self, query):
            self.queries.append(query)
            return self.tables.pop(0)

        def get(self, url, **_):
            self.queries.append(url)
            if isinstance(self.sesame, Exception):
                raise self.sesame
            return Reply(self.sesame)

    out = Service()
    out.queries, out.tables = [], []
    monkeypatch.setenv("VARIXP_CACHE", str(tmp_path))
    monkeypatch.setattr(archive, "tap", out.tap)
    monkeypatch.setattr(names.requests, "get", out.get)
    return out


def near(*rows):
    """Neighbours as (source_id, G, arcsec)."""
    table = pd.DataFrame(rows, columns=["source_id", "phot_g_mean_mag", "away"])
    return table.assign(away=table.away / 3600)


@pytest.mark.parametrize(
    "star",
    [
        WX_CEP,
        np.int64(WX_CEP),
        str(WX_CEP),
        f"Gaia DR4 {WX_CEP}",
        f" gaia dr4 {WX_CEP} ",
        f"GaiaDR4 {WX_CEP}",
    ],
)
def test_dr4_numbers_need_no_service(star, service):
    assert names.resolve(star) == WX_CEP
    assert not service.queries


def test_name_with_a_dr3_number_is_followed_to_dr4_and_kept(service):
    service.sesame = SESAME.format(pm=0, alias="<alias>Gaia DR3 123456789</alias>")
    service.tables = [pd.DataFrame({"source_id": [WX_CEP, 5], "angular_distance": [0.1, 900.0]})]
    assert names.resolve("WX Cep") == WX_CEP
    assert "dr3_source_id = 123456789" in service.queries[1]
    asked = len(service.queries)
    assert names.resolve("  wx   CEP ") == WX_CEP  # the same name, so no new question
    assert len(service.queries) == asked


def test_a_neighbour_is_not_the_counterpart_of_a_dr3_star(service):
    """The table of neighbours goes out to 2 arcsec, also for stars that DR4 does not have."""
    service.tables = [pd.DataFrame({"source_id": [5], "angular_distance": [1721.0]})]
    with pytest.raises(KeyError, match="no counterpart of Gaia DR3 4062276173011383936"):
        names.resolve("Gaia DR3 4062276173011383936")


def test_dr4_alias_wins(service):
    alias = f"<alias>Gaia DR3 5</alias><alias>Gaia DR4 {WX_CEP}</alias><alias>Gaia DR2 7</alias>"
    service.sesame = SESAME.format(pm=0, alias=alias)
    assert names.resolve("WX Cep") == WX_CEP
    assert len(service.queries) == 1


def test_name_without_gaia_number_uses_its_moved_position(service):
    service.sesame = SESAME.format(pm=1000.0, alias="")  # 1 arcsec a year
    service.tables = [near((WX_CEP, 9.0, 0.3))]
    assert names.resolve("fast star") == WX_CEP
    dec = float(service.queries[1].split("CIRCLE(")[1].split(",")[1])
    assert dec == pytest.approx(63.52265394 + 17.5 / 3600, abs=1e-6)


def test_brightest_close_star_then_nearest(service):
    service.tables = [near((1, 15.0, 0.1), (2, 9.0, 1.5), (3, 5.0, 4.0))]
    assert names.resolve((10.0, 20.0)) == 2
    service.tables = [near((4, 12.0, 5.0), (5, 18.0, 3.0))]
    assert names.resolve((11.0, 20.0)) == 5


@pytest.mark.parametrize(
    "position",
    [
        "22:31:15.7882 +63:31:21.554",
        "22 31 15.7882 +63 31 21.554",
        "22h31m15.7882s +63d31m21.554s",
        "337.815784 63.522654",
        "337.815784, +63.522654",
        (337.815784, 63.522654),
        SkyCoord(337.815784, 63.522654, unit="deg"),
        SkyCoord(337.815784, 63.522654, unit="deg").galactic,
    ],
)
def test_positions(position, service):
    service.tables = [near((WX_CEP, 9.0, 0.1))]
    assert names.resolve(position) == WX_CEP
    ra, dec = service.queries[0].split("CIRCLE(")[1].split(",")[:2]
    assert float(ra) == pytest.approx(337.815784, abs=1e-5)
    assert float(dec) == pytest.approx(63.522654, abs=1e-5)


@pytest.mark.parametrize("name", ["hd 209458", "m31", "m 31", "HD209458"])
def test_names_of_digits_and_a_few_letters_are_not_positions(name):
    assert names.given_name(name) == name


def test_southern_position_with_a_true_minus_sign(service):
    service.tables = [near((7, 9.0, 0.1))]
    assert names.resolve("10:00:00 −20:30:00") == 7
    assert "-20.5" in service.queries[0]


def test_unknown_stars_say_so(service):
    service.sesame = "<Sesame><Target><name>x</name></Target></Sesame>"
    with pytest.raises(KeyError, match="do not know 'nosuch'"):
        names.resolve("nosuch")
    service.tables = [near()]
    with pytest.raises(KeyError, match="no star within 6 arcsec"):
        names.resolve((10.0, 20.0))
    service.tables = [pd.DataFrame({"source_id": [], "angular_distance": []})]
    with pytest.raises(KeyError, match="no counterpart of Gaia DR3 12345"):
        names.resolve("Gaia DR3 12345")


def test_failures_are_not_kept(service):
    service.sesame = requests.ConnectionError("offline")
    with pytest.raises(archive.ArchiveError, match="did not answer"):
        names.resolve("WX Cep")
    assert len(service.queries) == len(names.SESAME)  # the mirror was asked too
    service.sesame = SESAME.format(pm=0, alias=f"<alias>Gaia DR4 {WX_CEP}</alias>")
    assert names.resolve("WX Cep") == WX_CEP


@pytest.mark.parametrize(
    ("star", "message"),
    [
        (2.0553114e17, "floating-point"),
        (True, "not a star"),
        ("  ", "empty"),
        (None, "not a star"),
        ((1, 2, 3), "not a star"),
        ("400.0 95.0", "Cannot read"),
        ("400 20", "right ascension runs from 0 to 360"),
        ("203551385701760,0.24", "right ascension runs from 0 to 360"),
        ((float("nan"), 1.0), "right ascension runs from 0 to 360"),
        (SkyCoord([1, 2], [3, 4], unit="deg"), "one position"),
    ],
)
def test_bad_input_is_explained(star, message, service):
    with pytest.raises(ValueError, match=message):
        names.resolve(star)
    assert not service.queries
