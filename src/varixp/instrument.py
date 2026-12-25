"""From released transits to predictable ones: response matrices, wavelengths and masks.

GaiaXPy supplies the response matrix of each transit. Five things are added here.

* **A calibrated range.** Outside pseudo-wavelengths 0 to 60 the DR4 response matrices are not
  constrained by data and hold values up to 1e14. Those samples, about one per transit, are not
  good and their response is set to zero.
* **Unflagged charge injections and particle hits.** ESA states that charge injections, four
  consecutive samples lifted by the same amount, are not in the released masks. Shorter spikes
  occur too. Both are marked as not good.
* **A correction of the RP response**, learned from quiet stars. GaiaXPy's RP matrices misplace
  and misscale the sharp blue edge of RP by up to 10% of the peak in bright, gated transits. The
  correction is a gain and a shift that vary smoothly with pseudo-wavelength, one set for each
  gate, window class, field of view and CCD row. It is linear in the spectrum. The released matrix
  is kept, because ``gaiaxpy.calibrate`` is defined on it: see ``SteadySpectrum.official``.
* **A calibration error**, added in quadrature to the quoted error of each sample. It is the
  misfit that remains in stars that were not used to learn the correction.
* **Windows that missed the star.** See ``_drop_missed``.

The numbers live in ``data/instrument.json``. ``scripts/measure_instrument.py`` measures them.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import replace
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from gaiaxpy.xp_epoch_spectra import evaluate_aij, evaluate_design, load_epoch_spectra
from scipy.interpolate import BSpline
from scipy.ndimage import maximum_filter1d, median_filter

from .calibration import load_calibration
from .core import BANDS, BandSpectrum, Config, visit_labels
from .dispersion import design_matrix, known_release, to_wavelength

Offsets = Mapping[tuple[str, int, int, int], float]  # (band, fov, row, gate) -> pseudo-wavelength

NO_CALIBRATION = 5  # gate code of a transit that DR4 cannot predict
CALIBRATED = (0.0, 60.0)  # pseudo-wavelengths covered by the DR4 basis
INJECTION_LENGTH = 4
MIN_COMPARISON = 8  # transits needed before spikes are judged against the median transit
LOCAL_SAMPLES = 11  # width of the window that defines the local flux level
MISSED = 10.0  # times fainter than a second window at the same moment
SAME_MOMENT = 60 / 86400  # days. Another field of view sees the star 106 minutes later
GATE_CODES = {5: 0, 7: 1, 9: 2, 11: 3, 0: 4}  # physical gate number -> GaiaXPy code, 0 = none


@lru_cache(maxsize=1)
def measured() -> dict:
    """Floors, response correction, calibration errors and offsets measured from quiet stars."""
    return json.loads(files("varixp").joinpath("data/instrument.json").read_text("utf-8"))


# ------------------------------------------------------------------------------- offsets


def read_offsets(path: str | Path) -> dict[tuple[str, int, int, int], float]:
    """Pseudo-wavelength offsets from a CSV with columns ``fov, xp, gate, row, p50``.

    This is the layout De Angeli et al. (2026) announce for the table that ESA will publish.
    ``fov`` must be 0 (preceding) or 1 (following). ``gate`` may be the physical gate (5, 7, 9,
    11, or none) or, if no value exceeds 4, GaiaXPy's code (0 to 4, where 4 is no gate).
    """
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    def number(text: str) -> int:
        return 0 if text.strip().lower() in ("", "none", "no", "nogate") else int(float(text))

    physical = any(number(r["gate"]) > 4 for r in rows)
    out = {}
    for r in rows:
        gate = GATE_CODES[number(r["gate"])] if physical else number(r["gate"])
        out[r["xp"].strip().lower(), int(r["fov"]), int(r["row"]), gate] = float(r["p50"])
    return out


def measured_offsets() -> dict[tuple[str, int, int, int], float]:
    """Offsets left in GaiaXPy's predictions, from quiet stars, before the RP correction."""
    keys = ("band", "fov", "row", "gate")
    return {tuple(r[k] for k in keys): r["p50"] for r in measured()["offsets"]}


def _shift(groups, offsets: Offsets):
    """Epoch spectra at corrected pseudo-wavelengths: corrected = released - offset."""

    def one(e):
        key = (e.xp.name.lower(), int(e.fov), int(e.row), int(e.gate))
        return replace(e, pwl=np.asarray(e.pwl, float) - offsets.get(key, 0.0))

    return {source: [one(e) for e in epochs] for source, epochs in groups.items()}


# --------------------------------------------------------------------- response correction


def calibration_group(config: Config) -> tuple[int, int]:
    """Window class and gate of the calibration in use. Gated 1D transits borrow the 2D one."""
    return (1 if config.gate < 4 else config.window_class), config.gate


def correction_basis(knots, pwl) -> np.ndarray:
    """Cubic B-splines on ``knots``, zero outside them: ``(n_samples, len(knots) + 2)``."""
    k = np.asarray(knots, float)
    pwl = np.asarray(pwl, float)
    full = np.r_[[k[0]] * 3, k, [k[-1]] * 3]
    x = np.clip(pwl, k[0], k[-1] - 1e-9)
    inside = (pwl > k[0]) & (pwl < k[-1])
    return BSpline.design_matrix(x, full, 3).toarray() * inside[:, None]


def response_derivative(response: np.ndarray) -> np.ndarray:
    """Response to the slope of a spectrum per sample. Columns are half a sample apart."""
    out = np.zeros_like(response)
    out[:, 1:-1] = response[:, :-2] - response[:, 2:]
    out[:, 0], out[:, -1] = -response[:, 1], response[:, -2]
    return out


def learned_correction(band: str, config: Config) -> np.ndarray | None:
    """Spline coefficients ``(2, n)`` of the gain and shift of one configuration, if measured."""
    window_class, gate = calibration_group(config)
    table = measured()["correction"].get(band, {"configurations": {}})
    entry = table["configurations"].get(f"{window_class}/{gate}/{config.fov}/{config.row}")
    return None if entry is None else np.array([entry["gain"], entry["shift"]])


def correct_response(response, band: str, pwl, correction: np.ndarray) -> np.ndarray:
    """Apply a gain and a shift that vary along the spectrum."""
    gain, shift = (correction_basis(measured()["correction"][band]["knots"], pwl) @ correction.T).T
    return response * (1 + gain[:, None]) + response_derivative(response) * shift[:, None]


def _correct_responses(spectra: list[BandSpectrum]) -> None:
    for s in spectra:
        correction = learned_correction(s.band, s.config)
        if correction is not None and s.config.gate != NO_CALIBRATION:
            s.released_response = s.response
            s.response = correct_response(s.response, s.band, s.pwl, correction)


# ------------------------------------------------------------------------ errors and masks


def local_level(flux: np.ndarray, good: np.ndarray) -> np.ndarray:
    """Highest smoothed flux within five samples, the scale of calibration errors."""
    if good.sum() < 3:
        return np.zeros(len(flux))
    x = np.arange(len(flux))
    filled = np.interp(x, x[good], flux[good])
    smooth = median_filter(filled, 3, mode="nearest")
    return np.maximum(maximum_filter1d(smooth, LOCAL_SAMPLES, mode="nearest"), 0)


def calibration_error(band: str, pwl, flux, good, config: Config) -> np.ndarray:
    """Error left in the calibration, as measured in quiet stars, in e-/s for each sample."""
    table = measured()["calibration_error"][band]
    window_class, gate = calibration_group(config)
    entry = table["groups"].get(f"{window_class}/{gate}") or table["groups"][str(window_class)]
    return np.interp(pwl, table["pwl"], entry["fraction"]) * local_level(flux, good)


def find_charge_injections(flux: np.ndarray, error: np.ndarray) -> np.ndarray:
    """Samples lifted together by an unflagged charge injection.

    The signature is a flat-topped step: four consecutive samples raised by one amount, with
    normal samples on both sides, or fewer where the step runs off the window. Lines and flares
    never look like this, because the prism spreads any real feature over several samples.
    """
    n = len(flux)
    hit = np.zeros(n, bool)
    finite = np.isfinite(flux) & np.isfinite(error)
    if finite.sum() < 20:
        return hit
    level = 0.1 * max(np.nanpercentile(flux, 50), 0)
    for start in _raised(flux, error, level):
        i = np.arange(max(start, 0), min(start + INJECTION_LENGTH, n))
        sides = [j for j in (i[0] - 2, i[0] - 1, i[-1] + 1, i[-1] + 2) if 0 <= j < n]
        if len(sides) < 2 or not (finite[i].all() and finite[sides].all()):
            continue
        step = flux[i] - np.interp(i, sides, flux[sides])
        height = np.median(step)
        if height <= max(8 * np.median(error[i]), level) or height <= 0:
            continue
        flat = np.ptp(np.sort(step)[-3:]) < 0.05 * height and step.min() > 0.8 * height
        slope = np.ptp(flux[sides][:2]), np.ptp(flux[sides][-2:])
        quiet = max(slope) < 0.1 * height
        whole = len(i) == INJECTION_LENGTH or height > np.nanmax(np.delete(flux, i))
        if flat and quiet and whole:
            hit[i] = True
    return hit


def _raised(flux: np.ndarray, error: np.ndarray, level: float) -> np.ndarray:
    """Where a charge injection may start: windows high above their sides, and all at the ends."""
    n, k = len(flux), INJECTION_LENGTH
    start = np.arange(1 - k, n)
    whole = np.arange(1, n - k)  # with a sample on both sides
    part = np.arange(1, k + 1) / (k + 1)
    line = flux[whole - 1, None] * (1 - part) + flux[whole + k, None] * part
    window = whole[:, None] + np.arange(k)
    height = np.median(flux[window] - line, axis=1)
    low = height < 0.999 * np.maximum(8 * np.median(error[window], axis=1), level)
    return start[~np.isin(start, whole[low])]


def find_spikes(flux, error, reference) -> np.ndarray:
    """Samples hit by a particle, judged against ``reference``, the star's usual flux.

    A spike goes from near its peak to near nothing between two neighbouring samples. The prism
    cannot do that: even the narrowest line falls to no less than 40% of its peak in one sample.
    """
    hit = np.zeros(len(flux), bool)
    excess = np.where(np.isfinite(flux) & np.isfinite(reference), flux - reference, 0.0)
    level = local_level(reference, np.isfinite(reference))
    for _ in range(3):
        left = np.where(hit, 0.0, excess)
        i = int(np.argmax(left))
        height = left[i]
        if not height > max(8 * error[i], 0.15 * level[i]):
            break
        tall = left > 0.8 * height
        low = left < 0.25 * height
        sharp = (tall[:-1] & low[1:]) | (low[:-1] & tall[1:])
        near = np.arange(max(i - INJECTION_LENGTH, 0), min(i + INJECTION_LENGTH, len(flux) - 1))
        raised = left > np.maximum(0.1 * height, 3 * error)
        first = i - int(np.argmin(np.r_[raised[: i + 1][::-1], False]))
        last = i + int(np.argmin(np.r_[raised[i:], False]))
        if not sharp[near].any() or last - first - 1 > INJECTION_LENGTH + 1:
            break
        hit[first + 1 : last] = True
    return hit


def _mask_spikes(spectra: list[BandSpectrum]) -> None:
    """Compare every transit with the median of the others in the same photometer."""
    grid = np.arange(CALIBRATED[0], CALIBRATED[1] + 0.1, 0.5)
    for band in BANDS:
        own = [s for s in spectra if s.band == band and s.good.sum() > 40]
        if len(own) < MIN_COMPARISON:
            continue
        total = [np.sum(s.flux[s.good]) for s in own]
        curves = [
            np.interp(grid, s.pwl[s.good], s.flux[s.good] / f)
            for s, f in zip(own, total, strict=True)
        ]
        usual = np.median(curves, axis=0)
        for s, f in zip(own, total, strict=True):
            s.good &= ~find_spikes(s.flux, s.error, f * np.interp(s.pwl, grid, usual))


# ----------------------------------------------------------------------------- the builder


def build_spectra(
    frame: pd.DataFrame,
    calibration=None,
    *,
    offsets: Offsets | None = None,
    quiet_star_corrections: bool = True,
    dpac_masks: bool = True,
    recover_non_nominal: bool = True,
) -> dict[int, list[BandSpectrum]]:
    """Every transit in an epoch table with what is needed to predict it, grouped by source id.

    Parameters
    ----------
    frame
        Epoch spectra in the columns of the Gaia table ``xp_epoch_spectrum``.
    calibration
        Path to the calibration file, libraries already open, or None to search for the file.
    offsets
        Pseudo-wavelength offsets by (band, fov, row, gate), subtracted before the response is
        evaluated. See :func:`read_offsets`. The learned RP correction already contains the
        shifts, so it is switched off when offsets are given.
    quiet_star_corrections
        Apply the RP correction and add the calibration error to ``error``. With False you get
        GaiaXPy's matrices and the quoted errors.
    dpac_masks
        Leave samples that DPAC masked out of fits. DPAC's outlier test assumes that a source
        changes only in brightness, so for a source that changes colour strongly, compare with
        False.
    recover_non_nominal
        Use the 2D calibration for the few gated transits that have a 1D window.
    """
    with known_release():
        groups = load_epoch_spectra(frame, disable_info=True)
    if offsets is not None:
        groups = _shift(groups, offsets)
    table = evaluate_aij(
        groups,
        load_calibration(calibration),
        recover_non_nominal=recover_non_nominal,
        disable_info=True,
    )
    table = evaluate_design(table, disable_info=True)
    matrices = {(int(r.source_id), int(r.transit_id)): r for r in table.itertuples()}
    released = {(int(r.source_id), int(r.transit_id)): r for r in frame.itertuples()}
    out: dict[int, list[BandSpectrum]] = {}
    for source_id, epochs in groups.items():
        keys = [(int(source_id), int(e.transit_id)) for e in epochs]
        spectra = [
            _band_spectrum(e, matrices[k], released[k], dpac_masks)
            for e, k in zip(epochs, keys, strict=True)
        ]
        _drop_missed(spectra)
        _mask_spikes(spectra)
        if quiet_star_corrections:
            for s in spectra:
                _add_calibration_error(s)
            if offsets is None:
                _correct_responses(spectra)
        out[int(source_id)] = spectra
    return out


def _drop_missed(spectra: list[BandSpectrum]) -> None:
    """Take out transits whose window missed the star, while a second one at that moment did not.

    Gaia sometimes records a star twice as it crosses the focal plane. This is common from G = 10.5
    to 12, where one transit in 40 is a second window with about 100 times too little light in BP
    and in RP. Half of these have the shape of a normal spectrum. A star cannot have two
    brightnesses at once, so a real eclipse or a long minimum is never taken for this fault.
    """
    level = _levels(spectra)
    time = {s.transit_id: s.time for s in spectra if s.transit_id in level and np.isfinite(s.time)}
    moment = dict(zip(time, visit_labels(list(time.values()), SAME_MOMENT).tolist(), strict=True))
    best: dict[int, float] = {}
    for i, m in moment.items():
        best[m] = max(best.get(m, 0.0), level[i])
    for s in spectra:
        if s.transit_id not in moment:
            continue
        factor = best[moment[s.transit_id]] / level[s.transit_id]
        if factor > MISSED:
            s.fault = f"its window missed the star ({factor:.0f} times fainter than a second one)"
            s.good = np.zeros_like(s.good)


def _levels(spectra: list[BandSpectrum]) -> dict[int, float]:
    """Total flux of each transit relative to the median, in the photometer where it is higher."""
    level: dict[int, float] = {}
    for band in BANDS:
        total = {s.transit_id: float(np.nansum(s.flux)) for s in spectra if s.band == band}
        total = {i: x for i, x in total.items() if x > 0}
        middle = np.median(list(total.values())) if total else 1.0
        for i, x in total.items():
            level[i] = max(level.get(i, 0.0), x / middle)
    return level


def _add_calibration_error(s: BandSpectrum) -> None:
    if s.config.gate != NO_CALIBRATION:
        extra = calibration_error(s.band, s.pwl, s.flux, s.good, s.config)
        s.error = np.hypot(s.error, extra)


def _band_spectrum(e, matrices, released, dpac_masks: bool) -> BandSpectrum:
    """One transit in one photometer. Without a DR4 calibration it has gate 5 and no response."""
    band = e.xp.name.lower()
    assert band in BANDS
    pwl = np.asarray(e.pwl, float)
    flux, error = np.asarray(e.flux, float), np.asarray(e.flux_error, float)
    masked = np.asarray(e.outlier_mask, bool)
    response, gate = getattr(matrices, f"{band}_a_ij"), int(e.gate)
    if response is None:
        gate = NO_CALIBRATION
        u = np.arange(pwl[0], pwl[-1], 0.5)
        response, basis = np.zeros((len(pwl), len(u))), design_matrix(band, u)
    else:
        u = np.asarray(getattr(matrices, f"{band}_pwl_neighbour"), float)
        basis = np.asarray(getattr(matrices, f"{band}_design"))
    calibrated = (pwl >= CALIBRATED[0]) & (pwl <= CALIBRATED[1]) & (gate != NO_CALIBRATION)
    good = calibrated & np.isfinite(flux) & np.isfinite(error) & (error > 0)
    good &= ~find_charge_injections(flux, error)
    return BandSpectrum(
        transit_id=int(e.transit_id),
        band=band,
        time=float(getattr(released, f"{band}_obs_time")),
        pwl=pwl,
        wavelength=to_wavelength(band, pwl),
        flux=flux,
        error=error,
        good=good & ~masked if dpac_masks else good,
        dpac_masked=masked,
        response=np.where(calibrated[:, None], response, 0.0),
        u=u,
        u_wavelength=to_wavelength(band, u),
        basis=basis,
        config=Config(int(e.fov), int(e.row), gate, int(e.window_class)),
        proc_flags=int(getattr(released, f"{band}_ccd_proc_flags") or 0),
    )
