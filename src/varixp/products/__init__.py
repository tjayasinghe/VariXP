"""Science products: light curves, calibrated spectra, eclipse depths and periodograms."""

from .eclipses import depth_spectra, find_eclipses, moments
from .lightcurves import light_curve
from .limits import Sensitivity, sensitivity
from .lines import LINES, LineCurve, line_curve
from .local import local_spectra
from .passbands import available_filters, steady_magnitude
from .periodogram import chromatic_periodogram, refine_period
from .spectra import difference_spectrum, esa_mean_flux, spectrum_at, steady_flux

__all__ = [
    "LINES",
    "LineCurve",
    "Sensitivity",
    "available_filters",
    "chromatic_periodogram",
    "depth_spectra",
    "difference_spectrum",
    "esa_mean_flux",
    "find_eclipses",
    "light_curve",
    "line_curve",
    "local_spectra",
    "moments",
    "refine_period",
    "sensitivity",
    "spectrum_at",
    "steady_flux",
    "steady_magnitude",
]
