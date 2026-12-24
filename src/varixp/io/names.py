"""From a star's name, position or DR3 number to its Gaia DR4 number."""

from __future__ import annotations

import hashlib
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import SkyCoord

from . import archive
from .schema import _NUMBER, ArchiveError, source_number

# The CDS name service (SIMBAD, NED and VizieR), and its mirror at the Center for Astrophysics.
SESAME = (
    "https://cds.unistra.fr/cgi-bin/nph-sesame/-oxI/SNV?",
    "https://vizier.cfa.harvard.edu/viz-bin/nph-sesame/-oxI/SNV?",
)
NEAR, FAR = 2.0, 6.0  # arcsec: the brightest star within the first, else the nearest in the second
_DR3 = re.compile(r"\s*gaia\s*e?dr3\s*(\d{5,20})\s*", re.IGNORECASE)
_ALIAS = re.compile(r"gaia dr([34]) (\d+)", re.IGNORECASE)
_POSITION = re.compile(r"[+\-−]?[\d.][\d\s:.,+\-−hmsd°'\"]*")  # but "m31" is a name
_CLOSEST = """SELECT source_id, phot_g_mean_mag,
DISTANCE(POINT(ra, dec), POINT({ra:.8f}, {dec:.8f})) AS away
FROM gaiadr4.gaia_source
WHERE 1 = CONTAINS(POINT(ra, dec), CIRCLE({ra:.8f}, {dec:.8f}, {radius:.8f}))"""


def resolve(star, refresh: bool = False) -> int:
    """The DR4 ``source_id`` of a star given in any of these ways:

    * a DR4 number: ``203551385701760``, ``"203551385701760"`` or ``"Gaia DR4 203551385701760"``;
    * a DR3 number: ``"Gaia DR3 203551385701760"``. Numbers can change between releases;
    * a name that SIMBAD, NED or VizieR knows: ``"IQ Per"``;
    * a position (ICRS): ``"03:59:44.7 +48:09:04"``, ``"59.9363 48.1512"`` in degrees, a pair of
      numbers in degrees, or an astropy ``SkyCoord``.

    Everything but a DR4 number needs the internet the first time. The answer is then kept in
    :func:`varixp.io.cache_dir`, and ``refresh=True`` asks again.
    """
    number = isinstance(star, (bool, int, float, np.generic)) or np.ndim(star) == 0
    if (number and not isinstance(star, (str, SkyCoord))) or (
        isinstance(star, str) and _NUMBER.fullmatch(star)
    ):
        return source_number(star)
    if isinstance(star, str) and not star.strip():
        raise ValueError("The name of the star is empty.")
    position = _as_position(star)
    text = star.strip() if position is None else position.to_string("decimal", precision=7)
    key = hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()[:16]

    def ask() -> dict:
        if position is not None:
            return {"query": text, "source_id": _nearest(position, f"at {text}")}
        if match := _DR3.fullmatch(text):
            return {"query": text, "source_id": _from_dr3(int(match.group(1)))}
        return {"query": text, "source_id": _from_name(text)}

    return int(archive._cached_json(f"name_{key}.json", ask, refresh)["source_id"])


def given_name(star) -> str | None:
    """The name to show in figures, if ``star`` is one and not a number or a position."""
    if not isinstance(star, str) or _NUMBER.fullmatch(star) or _DR3.fullmatch(star.strip()):
        return None
    return star.strip() if _as_position(star) is None else None


def _as_position(star) -> SkyCoord | None:
    """The position that ``star`` states, or None if it is a name."""
    if isinstance(star, SkyCoord):
        if not star.isscalar:
            raise ValueError("Pass one position at a time.")
        return star.icrs
    if not isinstance(star, str):
        try:
            ra, dec = (float(x) for x in star)
        except (TypeError, ValueError):
            raise ValueError(
                f"{star!r} is not a star. Pass a Gaia DR4 number, a name such as 'IQ Per', or a "
                "position in degrees, (59.9363, 48.1512)."
            ) from None
        return _position(f"{ra!r} {dec!r}", ra, dec, "deg")
    text = star.strip().replace("−", "-").replace(",", " ")
    if not _POSITION.fullmatch(text):
        return None
    parts = text.split()
    if len(parts) == 2 and re.fullmatch(r"[\d.+-]+", "".join(parts)):
        return _position(star, *parts, "deg")
    return _position(star, text, None, "hourangle")


def _position(shown, ra, dec, unit: str) -> SkyCoord:
    try:
        if dec is None:
            return SkyCoord(ra, unit=(unit, "deg"), frame="icrs")
        ra, dec = float(ra), float(dec)
        if not (-180 <= ra <= 360 and -90 <= dec <= 90):
            raise ValueError("right ascension runs from 0 to 360 and declination from -90 to 90")
        return SkyCoord(ra, dec, unit="deg", frame="icrs")
    except ValueError as error:
        raise ValueError(
            f"Cannot read {shown!r} as a position ({error}). Use '03:59:44.7 +48:09:04' or "
            "'59.9363 48.1512' in degrees."
        ) from None


def _nearest(position: SkyCoord, where: str) -> int:
    """The brightest star within 2 arcsec, or else the nearest one within 6 arcsec."""
    query = _CLOSEST.format(ra=position.ra.deg, dec=position.dec.deg, radius=FAR / 3600)
    found = archive.tap(query)
    if found.empty:
        raise KeyError(f"Gaia DR4 has no star within {FAR:.0f} arcsec of the position {where}.")
    close = found[found["away"] * 3600 <= NEAR]
    if len(close):
        return int(close.sort_values("phot_g_mean_mag", na_position="last")["source_id"].iloc[0])
    return int(found.sort_values("away")["source_id"].iloc[0])


def _from_dr3(number: int) -> int:
    found = archive.tap(
        "SELECT source_id, angular_distance FROM gaiadr4.dr3_neighbourhood "
        f"WHERE dr3_source_id = {number} ORDER BY angular_distance"
    )
    # The table lists every star within 2 arcsec, so the nearest one may be a neighbour.
    if found.empty or not found["angular_distance"].iloc[0] < archive.SAME_STAR:
        raise KeyError(f"Gaia DR4 lists no counterpart of Gaia DR3 {number}.")
    return int(found["source_id"].iloc[0])


def _from_name(name: str) -> int:
    root = _ask_sesame(name)
    aliases = [node.text or "" for node in root.iter() if node.tag in ("alias", "oname")]
    numbers = dict(m.groups() for a in aliases if (m := _ALIAS.fullmatch(a.strip())))
    if "4" in numbers:
        return int(numbers["4"])
    if "3" in numbers:
        return _from_dr3(int(numbers["3"]))
    place = next((r for r in root.iter("Resolver") if r.find("jradeg") is not None), None)
    if place is None:
        raise KeyError(
            f"SIMBAD, NED and VizieR do not know {name!r}. Check the spelling, or pass the Gaia "
            "DR4 number or a position."
        )

    def value(tag: str) -> float:
        return float(place.findtext(tag) or 0)

    # SIMBAD gives positions for the year 2000. Gaia DR4 gives them for the middle of 2017.
    dec = value("jdedeg") + 17.5 * value("pm/pmDE") / 3.6e6
    ra = value("jradeg") + 17.5 * value("pm/pmRA") / 3.6e6 / np.cos(np.radians(dec))
    return _nearest(SkyCoord(ra * u.deg, dec * u.deg), f"of {name}")


def _ask_sesame(name: str) -> ET.Element:
    problem = ""
    for url in SESAME:
        try:
            reply = requests.get(url + quote_plus(name), timeout=(10, 30))
            reply.raise_for_status()
            return ET.fromstring(reply.content)
        except (requests.RequestException, ET.ParseError) as error:
            problem = type(error).__name__
    raise ArchiveError(
        f"The name service of CDS did not answer ({problem}). Try again later, or pass the Gaia "
        "DR4 number of the star."
    )
