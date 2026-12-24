"""Simulated transits and fits with a known answer. Needs no download and no calibration file."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .core import BANDS, BandSpectrum, Config, RatioFit, SteadySpectrum, Verdict, visit_labels
from .dispersion import design_matrix, to_wavelength
from .model.timebases import Periodic

N_SAMPLES, N_U = 60, 167


def gaia_like_times(n_visits: int = 36, span: float = 1900.0, seed: int = 0) -> np.ndarray:
    """Visits spread over the mission, each with one to four transits 1.8 or 4.2 h apart."""
    rng = np.random.default_rng(seed)
    start = np.sort(rng.uniform(1670, 1670 + span, n_visits))
    gaps = np.cumsum(np.r_[0, 1.77, 4.23, 1.77]) / 24
    return np.sort(np.concatenate([s + gaps[: rng.integers(1, 5)] for s in start]))


def steady_coefficients(temperature: float = 5500.0, flux: float = 3e4) -> dict[str, np.ndarray]:
    """Basis coefficients of a blackbody seen through a smooth prism response."""
    out = {}
    for band in BANDS:
        u = np.linspace(4, 56, 400)
        w = to_wavelength(band, u)
        planck = w**-5.0 / np.expm1(1.4388e7 / (w * temperature))
        planck /= 550.0**-5 / np.expm1(1.4388e7 / (550.0 * temperature))
        window = 1 / (1 + np.exp(-(u - 14) / 1.2)) / (1 + np.exp((u - 46) / 1.2))
        target = flux * planck * window
        d = design_matrix(band, u)
        ridge = 1e-6 * np.trace(d.T @ d) / d.shape[1] * np.eye(d.shape[1])
        out[band] = np.linalg.solve(d.T @ d + ridge, d.T @ target)
    return out


def _response(pwl: np.ndarray, u: np.ndarray, width: float, tilt: float) -> np.ndarray:
    k = np.exp(-0.5 * ((pwl[:, None] - u[None]) / width) ** 2)
    k /= k.sum(axis=1, keepdims=True)
    return k * (1 + tilt * (pwl[:, None] - 30) / 30)


def make_spectra(
    time,
    ratio: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    *,
    flux: float = 3e4,
    temperature: float = 5500.0,
    noise: float = 0.01,
    scale_jitter: float = 0.005,
    bad_fraction: float = 0.0,
    seed: int = 0,
) -> tuple[list[BandSpectrum], dict]:
    """Transits of a star whose spectrum is ``steady * ratio(wavelength, time)``.

    ``ratio`` maps ``(n_w,), (n_t,)`` to ``(n_t, n_w)``. ``noise`` is the per-sample error as a
    fraction of the peak. ``bad_fraction`` of transits get a 30% flux error in BP only. The
    response differs between instrument configurations, as in real data. Returns the spectra and
    a dict with the true ``coefficients``, ``scales`` and ``bad`` transit ids.
    """
    if not noise > 0:
        raise ValueError(f"noise must be positive, not {noise}.")
    rng = np.random.default_rng(seed)
    time = np.asarray(time, float)
    coefficients = steady_coefficients(temperature, flux)
    scales = 1 + scale_jitter * rng.standard_normal(len(time))
    bad = rng.random(len(time)) < bad_fraction
    configs = [Config(int(rng.integers(0, 2)), int(rng.integers(1, 8)), 4, 0) for _ in time]
    spectra = []
    for i, t in enumerate(time):
        c = configs[i]
        for band in BANDS:
            pwl = np.arange(N_SAMPLES) + rng.uniform(-0.5, 0.5)
            u = np.linspace(pwl[0] - 5, pwl[-1] + 5, N_U)
            width = 0.9 + 0.06 * c.row + 0.15 * c.fov
            response = _response(pwl, u, width, 0.02 * (c.row - 4) + 0.03 * c.fov)
            u_wavelength = to_wavelength(band, u)
            factor = None if ratio is None else np.ravel(ratio(u_wavelength, np.array([t])))
            s = BandSpectrum(
                transit_id=1_000_000 + i,
                band=band,
                time=float(t),
                pwl=pwl,
                wavelength=to_wavelength(band, pwl),
                flux=np.empty(0),
                error=np.empty(0),
                good=np.ones(N_SAMPLES, bool),
                dpac_masked=np.zeros(N_SAMPLES, bool),
                response=response,
                u=u,
                u_wavelength=u_wavelength,
                basis=design_matrix(band, u),
                config=c,
            )
            truth = scales[i] * s.predict(coefficients[band], factor)
            if bad[i] and band == "bp":
                truth = truth * 1.3
            s.error = np.full(N_SAMPLES, noise * truth.max())
            s.flux = truth + s.error * rng.standard_normal(N_SAMPLES)
            spectra.append(s)
    ids = 1_000_000 + np.arange(len(time))
    return spectra, {
        "coefficients": coefficients,
        "scales": dict(zip(ids.tolist(), scales.tolist(), strict=True)),
        "bad": set(ids[bad].tolist()),
    }


def make_fit(supported: bool = True, seed: int = 0) -> tuple[RatioFit, list[BandSpectrum]]:
    """A ready-made fit of an eclipsing binary with deeper blue eclipses, plus its transits.

    The coefficients are set by hand, not fitted, so products and plots can be tested alone.
    """
    rng = np.random.default_rng(seed)
    basis = Periodic(0.2405, epoch=3056.9, harmonics=4)
    r = np.zeros((8, 2))
    r[0] = [-0.04, 0.02 * supported]  # cos 1: primary deeper than secondary
    r[2] = [-0.13, 0.035 * supported]  # cos 2: two eclipses per orbit
    r[6] = [-0.02, 0.004 * supported]
    time = gaia_like_times(seed=seed)
    error = np.tile([0.004, 0.006], (8, 1))
    draws = r + error * rng.standard_normal((200, 8, 2))
    truth = RatioFit(
        source_id=203551385701760,
        steady=None,  # type: ignore[arg-type]
        timebasis=basis,
        coefficients=r,
        covariance=np.diag(error.ravel() ** 2),
        draws=draws,
        tau=0.1,
        transit_id=1_000_000 + np.arange(len(time)),
        time=time,
        scale=np.ones(len(time)),
        used=np.ones(len(time), bool),
        reason=[""] * len(time),
        verdict=Verdict(
            supported=supported,
            gain=0.47 if supported else -0.02,
            null_gains=rng.normal(-0.05, 0.03, 99),
            p_value=0.01 if supported else 0.6,
            n_wavelength=2,
            n_transits=len(time),
            n_visits=len(np.unique(visit_labels(time))),
            stable=supported,
        ),
    )
    spectra, info = make_spectra(time, truth.ratio, seed=seed)
    n = {b: len(info["coefficients"][b]) for b in BANDS}
    truth.steady = SteadySpectrum(
        source_id=truth.source_id,
        coefficients=info["coefficients"],
        covariances={b: np.eye(n[b]) * 1e-2 for b in BANDS},
        floor={"bp": 0.004, "rp": 0.008},
        scales={b: dict(info["scales"]) for b in BANDS},
    )
    truth.scale = np.array([info["scales"][int(i)] for i in truth.transit_id])
    return truth, spectra
