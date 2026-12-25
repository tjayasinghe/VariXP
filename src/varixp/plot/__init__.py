"""Figures, animations and the HTML report."""

from contextlib import contextmanager

import matplotlib.pyplot as plt

from .. import core, products, screens, sed
from .animate import animate_orbit, animate_timelapse
from .binary import plot_binary
from .causes import plot_causes
from .figures import (
    dashboard,
    plot_depth,
    plot_light_curve,
    plot_map,
    plot_periodogram,
    plot_quality,
    plot_sequence,
    plot_spectra,
    plot_verdict,
)
from .limits import plot_sensitivity
from .lines import plot_line
from .parameters import plot_cycle, plot_parameters
from .report import write_report
from .screen import plot_screen
from .style import save

_FIGURES = (
    (core.LightCurve, plot_light_curve),
    (core.Periodogram, plot_periodogram),
    (products.LineCurve, plot_line),
    (products.Sensitivity, plot_sensitivity),
    (core.Verdict, plot_verdict),
    (core.QualityReport, plot_quality),
    (sed.StarParameters, plot_parameters),
    (sed.CycleParameters, plot_cycle),
    (sed.BinaryParameters, plot_binary),
    (sed.Explanation, plot_causes),
    (screens.Screen, plot_screen),
)


@contextmanager
def passing_figures():
    """Close the figures that are made inside, and none that the user has open."""
    before = set(plt.get_fignums())
    try:
        with plt.ioff():
            yield
    finally:
        for number in set(plt.get_fignums()) - before:
            plt.close(number)


def draw(result, **options):
    """The figure that suits a result, or a list of spectra. Returns a matplotlib figure."""
    for kind, function in _FIGURES:
        if isinstance(result, kind):
            return function(result, **options)
    spectra = [result] if isinstance(result, core.Spectrum) else result
    if not isinstance(spectra, (list, tuple)) or not spectra:
        raise TypeError(f"Cannot draw a {type(result).__name__}.")
    if not all(isinstance(s, core.Spectrum) for s in spectra):
        raise TypeError("A list to draw must hold spectra only.")
    if all(s.unit.startswith("fraction") for s in spectra):
        return plot_depth(spectra, **options)
    return plot_spectra(spectra, **options)


__all__ = [
    "animate_orbit",
    "animate_timelapse",
    "dashboard",
    "draw",
    "plot_binary",
    "plot_causes",
    "plot_cycle",
    "plot_depth",
    "plot_light_curve",
    "plot_line",
    "plot_map",
    "plot_parameters",
    "plot_periodogram",
    "plot_quality",
    "plot_sensitivity",
    "plot_sequence",
    "plot_spectra",
    "plot_verdict",
    "save",
    "write_report",
]
