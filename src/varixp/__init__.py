"""VariXP: time-resolved spectroscopy with Gaia DR4 epoch BP/RP spectra."""

from importlib import import_module

__version__ = "0.1.0.dev0"

_HOME = {
    "Analysis": "source",
    "Source": "source",
    "load": "source",
    "sample": "samples",
    "save": "export",
    "screen": "screens",
    "Screen": "screens",
    "Eclipses": "model",
    "Periodic": "model",
    "Smooth": "model",
    "States": "model",
    "Template": "model",
    "available_filters": "products",
    "batch": "batches",
    "download_calibration": "calibration",
    "download_dust_map": "sed",
    "find_calibration": "calibration",
    "resolve": "io",
    "set_calibration": "calibration",
}
_MODULES = (
    "calibration",
    "core",
    "export",
    "instrument",
    "io",
    "model",
    "plot",
    "products",
    "sed",
    "simulate",
    "steady",
)

__all__ = [*_HOME, *_MODULES]


def __getattr__(name: str):
    """Load parts on first use, so that ``import varixp`` is quick."""
    if name in _HOME:
        return getattr(import_module(f"{__name__}.{_HOME[name]}"), name)
    if name in _MODULES:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals(), *__all__])
