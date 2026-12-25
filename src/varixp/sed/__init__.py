"""Physical parameters of stars: temperature, extinction, radius and luminosity.

A model atmosphere is reddened, passed through ESA's model of the instrument, and compared with
the DR4 coefficients themselves, so that the blurring by the prisms is treated exactly.
"""

from .atmospheres import AtmosphereGrid, load_grid
from .binary import BinaryParameters, fit_binary
from .causes import Cause, Explanation, explain_change
from .cycle import CycleParameters, fit_cycle
from .dust import extinction_curve
from .dustmap import MapExtinction, download_dust_map, map_extinction
from .fit import CoefficientData, StarParameters, fit_star
from .infrared import InfraredData

__all__ = [
    "AtmosphereGrid",
    "BinaryParameters",
    "Cause",
    "CoefficientData",
    "CycleParameters",
    "Explanation",
    "InfraredData",
    "MapExtinction",
    "StarParameters",
    "download_dust_map",
    "explain_change",
    "extinction_curve",
    "fit_binary",
    "fit_cycle",
    "fit_star",
    "load_grid",
    "map_extinction",
]
