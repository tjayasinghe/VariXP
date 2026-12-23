"""Choose wavelength detail, prior width and harmonics by predicting visits left out of the fit.

The score uses colour alone. Each held-out transit gets a free brightness scale, so brightness
changes, however large, neither help nor hurt. The comparison is a model with one fixed colour.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..core import visit_labels
from .reduction import Reduced, unit_ratio

N_WAVELENGTH_CHOICES = (2, 3, 5)
TAU_CHOICES = (0.01, 0.03, 0.1, 0.3)
HARMONIC_CHOICES = (1, 2, 3, 4, 6, 8)
N_FOLDS = 5
CAUCHY = 3.0  # losses beyond this many sigma grow only logarithmically
CONSTANT_TAU = 0.5  # prior width of the correction to the steady spectrum
BRIGHTNESS_TAU = 0.5  # prior width of grey change


def robust_loss(x: np.ndarray) -> np.ndarray:
    """Cauchy loss of a mean squared residual ``x``. Equals ``x`` when small."""
    return CAUCHY**2 * np.log1p(x / CAUCHY**2)


def colour_directions(k: int) -> np.ndarray:
    """``(k, k-1)`` orthonormal coefficient directions that leave the grey level alone."""
    return np.linalg.svd(unit_ratio(k)[None])[2][1:].T


def folds_of(time: np.ndarray) -> np.ndarray:
    """Fold per transit. Visits are kept whole and dealt out in time order."""
    return visit_labels(time) % N_FOLDS


def excess_scatter(residual: np.ndarray, noise: np.ndarray, dof: float = 0.0) -> np.ndarray:
    """Covariance of ``residual`` (n, k) beyond its ``noise`` (n, k, k), ignoring outliers."""
    spread = np.maximum(1.48 * np.median(np.abs(residual), axis=0), 1e-6)
    keep = np.mean((residual / spread) ** 2, axis=1) < CAUCHY**2
    total = residual[keep].T @ residual[keep] / max(keep.sum() - dof, 1)
    value, vector = np.linalg.eigh(total - np.median(noise[keep], axis=0))
    return (vector * np.maximum(value, 1e-8)) @ vector.T


@dataclass(eq=False)
class ColourData:
    """Colour information of every transit for one number of wavelength terms.

    ``W`` and ``v`` give the misfit of a colour ``c`` as ``c^T W c + 2 v^T c`` plus a constant,
    minimised over brightness.
    """

    n_wavelength: int
    reduced: Reduced
    W: np.ndarray  # (n, k-1, k-1)
    v: np.ndarray  # (n, k-1)

    def loss(self, colour: np.ndarray) -> np.ndarray:
        """Robust loss per sample for colours ``(..., n, k-1)`` with a free scale per transit."""
        k, r = self.n_wavelength, self.reduced
        mu = unit_ratio(k) + colour @ colour_directions(k).T
        match = np.sum(mu * r.b[k], axis=-1)
        norm = np.sum(np.matmul(mu[..., None, :], r.P[k])[..., 0, :] * mu, axis=-1)
        return robust_loss((r.yy - match**2 / norm) / r.n_samples)

    def subset(self, keep: np.ndarray) -> ColourData:
        return replace(self, reduced=self.reduced.subset(keep), W=self.W[keep], v=self.v[keep])


def colour_data(reduced: Reduced, k: int) -> ColourData:
    """Prepare the colour fit for ``k`` wavelength terms.

    The scatter of colour between transits is measured from all of them, so it includes any real
    change. It only balances the weights and never looks at time.
    """
    g, B = unit_ratio(k), colour_directions(k)
    P, b = reduced.P[k], reduced.b[k]
    inverse = np.linalg.pinv(P, rcond=1e-10, hermitian=True)
    a = np.einsum("nkl,nl->nk", inverse, b)
    s = np.einsum("nk,nk->n", a, b) / (b @ g)
    a = a / s[:, None]
    noise = inverse / s[:, None, None] ** 2
    colour = a @ B
    scatter = excess_scatter(colour - np.median(colour, axis=0), B.T @ noise @ B)
    precision = np.linalg.inv(noise + B @ scatter @ B.T)
    Pa = np.einsum("nkl,nl->nk", precision, a)
    W = precision - Pa[:, :, None] * Pa[:, None, :] / np.einsum("nk,nk->n", a, Pa)[:, None, None]
    return ColourData(k, reduced, B.T @ W @ B, (W @ g) @ B)


def _solve(X, XX, w, data: ColourData, precision: np.ndarray, folds: np.ndarray | None):
    """Colour coefficients ``(F, T, p, k-1)`` for each of ``T`` prior precisions ``(T, p)``.

    With ``folds``, entry ``f`` uses every transit outside fold ``f``. Otherwise ``F`` is 1.
    """
    p, k = X.shape[1], data.W.shape[1]
    WW = data.W.reshape(len(X), -1)
    wXX, wX = XX * w[:, None], X * w[:, None]
    if folds is None:
        N, r = (wXX.T @ WW)[None], (wX.T @ data.v)[None]
    else:
        members = [folds == f for f in range(N_FOLDS)]
        N = np.array([wXX[m].T @ WW[m] for m in members])
        r = np.array([wX[m].T @ data.v[m] for m in members])
        N, r = N.sum(axis=0) - N, r.sum(axis=0) - r
    N = N.reshape(-1, p, p, k, k).transpose(0, 1, 3, 2, 4).reshape(-1, 1, p * k, p * k)
    ridge = np.repeat(precision, k, axis=1)[:, :, None] * np.eye(p * k)
    right = np.broadcast_to(-r.reshape(-1, 1, p * k, 1), (len(N), len(precision), p * k, 1))
    return np.linalg.solve(N + ridge, right).reshape(len(N), len(precision), p, k)


def heldout_loss(
    data: ColourData, H: np.ndarray, prior_scale: np.ndarray, taus, folds: np.ndarray
) -> np.ndarray:
    """``(n_tau, n)`` loss of each transit, predicted from the other folds.

    Transits that disagree with a first fit to all data get little weight.
    """
    X = np.column_stack([np.ones(len(H)), H])
    XX = (X[:, :, None] * X[:, None, :]).reshape(len(X), -1)
    taus = np.asarray(taus, float)
    constant = np.full((len(taus), 1), CONSTANT_TAU**-2)
    precision = np.hstack([constant, 1 / (taus[:, None] * prior_scale) ** 2])
    w = np.ones(len(X))
    for _ in range(2):
        theta = _solve(X, XX, w, data, precision[[len(taus) // 2]], None)[0, 0]
        w = np.exp(-data.loss(X @ theta) / CAUCHY**2)
    theta = _solve(X, XX, w, data, precision, folds)
    return data.loss(np.einsum("np,ntpk->tnk", X, theta[folds]))


@dataclass(eq=False)
class Choice:
    """The best settings and how much each transit gained from them."""

    n_wavelength: int
    tau: float
    design: int  # index into the candidate designs
    gains: np.ndarray  # (n,)

    @property
    def gain(self) -> float:
        return float(self.gains.mean())


@dataclass(eq=False)
class Search:
    """Every combination of settings that may be chosen."""

    data: list[ColourData]
    designs: list[np.ndarray]  # each (n, n_terms)
    prior_scales: list[np.ndarray]
    taus: tuple[float, ...]
    folds: np.ndarray
    fixed_colour: list[np.ndarray]  # held-out loss of one fixed colour, per entry of data

    @classmethod
    def build(cls, reduced: Reduced, bases: list, n_wavelength, taus) -> Search:
        data = [colour_data(reduced, k) for k in n_wavelength]
        designs = [b.design(reduced.time) for b in bases]
        scales = [b.prior_scale() for b in bases]
        return cls._assemble(data, designs, scales, tuple(taus), folds_of(reduced.time))

    @classmethod
    def _assemble(cls, data, designs, scales, taus, folds) -> Search:
        nothing = np.empty((len(folds), 0))
        fixed = [heldout_loss(d, nothing, np.empty(0), (1.0,), folds)[0] for d in data]
        return cls(data, designs, scales, taus, folds, fixed)

    def best(self, rows=slice(None)) -> Choice:
        """Run the whole selection. ``rows`` reassigns times to transits, for null tests."""
        best = None
        for data, fixed in zip(self.data, self.fixed_colour, strict=True):
            for i, (H, scale) in enumerate(zip(self.designs, self.prior_scales, strict=True)):
                gains = fixed - heldout_loss(data, H[rows], scale, self.taus, self.folds)
                j = int(gains.mean(axis=1).argmax())
                if best is None or gains[j].mean() > best.gain:
                    best = Choice(data.n_wavelength, self.taus[j], i, gains[j])
        return best

    def without(self, drop: np.ndarray, choice: Choice) -> Search:
        """The search restricted to the settings in ``choice``, without some transits."""
        keep = ~drop
        data = [d.subset(keep) for d in self.data if d.n_wavelength == choice.n_wavelength]
        i = choice.design
        return self._assemble(
            data, [self.designs[i][keep]], [self.prior_scales[i]], (choice.tau,), self.folds[keep]
        )


def choose_brightness_harmonics(brightness, time, candidates: list, scatter: float = 0.02) -> int:
    """Index of the simplest candidate that predicts the brightness of held-out visits well.

    "Well" means within one standard error of the best. Deep, narrow eclipses need many harmonics
    in brightness even when their colour needs few.
    """
    folds = folds_of(time)
    y = brightness / np.median(brightness) - 1
    losses = []
    for basis in candidates:
        X = np.column_stack([np.ones(len(time)), basis.design(time)])
        prior = np.r_[CONSTANT_TAU, BRIGHTNESS_TAU * basis.prior_scale()]
        ridge = np.diag((scatter / prior) ** 2)

        def predict(w, X=X, ridge=ridge):
            return X @ np.linalg.solve((X.T * w) @ X + ridge, (X.T * w) @ y)

        w = np.ones(len(y))
        for _ in range(3):
            w = 1 / (1 + ((y - predict(w)) / (CAUCHY * scatter)) ** 2)
        residual = y - np.choose(
            folds, [predict(np.where(folds == f, 0, w)) for f in range(N_FOLDS)]
        )
        losses.append(robust_loss((residual / scatter) ** 2))
    excess = np.array(losses) - losses[int(np.mean(losses, axis=1).argmin())]
    error = excess.std(axis=1) / np.sqrt(len(y))
    return int(np.flatnonzero(excess.mean(axis=1) <= error)[0])
