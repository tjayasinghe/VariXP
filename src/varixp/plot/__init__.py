"""Figures, animations and the HTML report."""

from .animate import animate_orbit, animate_timelapse
from .binary import plot_binary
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
from .parameters import plot_cycle, plot_parameters
from .report import write_report
from .style import save

__all__ = [
    "animate_orbit",
    "animate_timelapse",
    "dashboard",
    "plot_binary",
    "plot_cycle",
    "plot_depth",
    "plot_light_curve",
    "plot_map",
    "plot_parameters",
    "plot_periodogram",
    "plot_quality",
    "plot_sequence",
    "plot_spectra",
    "plot_verdict",
    "save",
    "write_report",
]
