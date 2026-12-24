"""What Gaia records for a given spectrum: GaiaXPy's simulator, written as one matrix."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import gaiaxpy
import numpy as np
from gaiaxpy.core.config_dispatcher import SimulatorDispatcher
from gaiaxpy.simulator.data import iter_photon_spectra
from gaiaxpy.simulator.miog_engine import MiogEngine
from gaiaxpy.simulator.model import InstrumentModel
from gaiaxpy.simulator.sample_density import SampleDensity
from gaiaxpy.simulator.util.basis_function_util import BasisFunctionUtil
from gaiaxpy.simulator.util.utils import read_yaml
from gaiaxpy.simulator.wavelength_density import WavelengthDensity
from gaiaxpy.spectrum.spectral_energy_distribution import SpectralEnergyDistribution

from ..core import BANDS
from ..dispersion import RELEASE
from ..io import cache
from .atmospheres import OPTICAL
from .dust import extinction_curve

N_MODES = 30  # per photometer


@dataclass(frozen=True)
class Response:
    """Coefficients of a spectrum given in W m-2 nm-1 on :data:`OPTICAL`."""

    matrix: np.ndarray  # (106, n_wavelength), BP then RP
    modes: np.ndarray  # (n_modes, 106, n_wavelength), one-sigma changes of the matrix

    def covariance(self, flux: np.ndarray) -> np.ndarray:
        """Uncertainty of ESA's instrument model for this spectrum, as a covariance matrix."""
        change = self.modes @ flux
        return change.T @ change


@lru_cache(maxsize=1)
def response() -> Response:
    """Gaia's response. The first call takes about 30 s, then it is read from the cache."""
    path = cache.entry("models", f"xp_response_{RELEASE}_gaiaxpy{gaiaxpy.__version__}.npz")
    return cache.keep(path, lambda: _build(path), _read)


def _build(path) -> None:
    print("VariXP: building Gaia's response, about 30 s, once.", file=sys.stderr)
    with ThreadPoolExecutor(2) as pool:
        parts = dict(zip(BANDS, pool.map(_ensemble, BANDS), strict=True))
    n = {band: len(parts[band][0]) for band in BANDS}
    modes = np.zeros((2 * N_MODES, sum(n.values()), len(OPTICAL)), np.float32)
    modes[:N_MODES, : n["bp"]] = parts["bp"][1]
    modes[N_MODES:, n["bp"] :] = parts["rp"][1]
    matrix = np.vstack([parts[band][0] for band in BANDS])

    def write(temporary) -> None:
        with temporary.open("wb") as file:
            np.savez(file, matrix=matrix, modes=modes)

    cache.replace(path, write)


def _read(path) -> Response:
    data = cache.read_arrays(path)
    return Response(data["matrix"], data["modes"].astype(float))


def _ensemble(band: str) -> tuple[np.ndarray, np.ndarray]:
    """Mean matrix of ESA's 1000 instrument models, and the main ways in which they differ."""
    files = SimulatorDispatcher().build(RELEASE)
    model = InstrumentModel(next(p for b, p in files["model"].items() if str(b).lower() == band))
    sampling, design = BasisFunctionUtil(files["basis_config"]).get_configuration(
        model.band, SampleDensity.HALFPIX
    )
    wavelength = getattr(WavelengthDensity, f"{model.band}_WAVE").get_wavelength()
    lsf = read_yaml(files["ext_bases"], key="extlsf")
    engine = MiogEngine(model, lsf, design, (sampling, wavelength), False, disable_info=True)
    unit = [SpectralEnergyDistribution(k, OPTICAL, e) for k, e in enumerate(np.eye(len(OPTICAL)))]
    photons = np.stack([s.photon_flux for s in iter_photon_spectra(unit, wavelength)], axis=1)
    members = []
    for parameters in engine.parameters:
        engine.engine.set_parameters(parameters)
        members.append(((engine.engine.d_inv @ engine.engine.kern) @ photons).astype(np.float32))
    members = np.stack(members)
    mean = members.mean(axis=0, dtype=float)
    change = members - mean
    seen = change @ _typical_spectra().T  # (member, coefficient, spectrum)
    seen = (seen / seen.std(axis=0)).reshape(len(members), -1)
    _, vectors = np.linalg.eigh(seen @ seen.T)
    modes = vectors[:, -N_MODES:].T @ change.reshape(len(members), -1)
    return mean, modes.reshape(N_MODES, *mean.shape) / np.sqrt(len(members) - 1)


def _typical_spectra() -> np.ndarray:
    """Black bodies with and without dust, which decide what counts as a main difference."""
    x = 1.4388e7 / OPTICAL  # nm K
    dust = 10 ** (-0.4 * extinction_curve(OPTICAL))
    stars = [OPTICAL**-5 / np.expm1(x / t) for t in (3000, 4000, 5500, 8000, 15000, 40000)]
    return np.array([s * d for s in stars for d in (1.0, dust, dust**4)])
