"""Science products: light curves, calibrated spectra, eclipse depths and periodograms."""

from .eclipses import depth_spectra
from .lightcurves import light_curve
from .local import local_spectra
from .passbands import available_filters
from .periodogram import chromatic_periodogram
from .spectra import difference_spectrum, esa_mean_flux, spectrum_at, steady_flux

__all__ = [
    "available_filters",
    "chromatic_periodogram",
    "depth_spectra",
    "difference_spectrum",
    "esa_mean_flux",
    "light_curve",
    "local_spectra",
    "spectrum_at",
    "steady_flux",
]
