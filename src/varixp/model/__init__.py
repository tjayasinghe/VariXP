"""Statistical core: how a spectrum changes in time, and whether the data support it."""

from .ratio import fit_ratio
from .timebases import Eclipses, Periodic, Smooth, States, Template

__all__ = ["Eclipses", "Periodic", "Smooth", "States", "Template", "fit_ratio"]
