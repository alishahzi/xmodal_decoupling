# Developed by: Shahzad Ali
# Last modified: 2026-12-08

"""Normative cross-modal ridge model (sMRI z -> FDG z), decoupling scores, XCN and XDI."""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import KFold


def _coef(X: np.ndarray, Y: np.ndarray, alpha: float, local: bool) -> np.ndarray:
    """Ridge coefficients without intercept; returns a (p x q) matrix (diagonal for the local model)."""
    if local:
        return np.diag((X * Y).sum(0) / ((X * X).sum(0) + alpha))
    return np.linalg.solve(X.T @ X + alpha * np.eye(X.shape[1]), X.T @ Y)


def _coef_per_target(X: np.ndarray, Y: np.ndarray, alpha_j: np.ndarray, local: bool) -> np.ndarray:
    B = np.zeros((X.shape[1], Y.shape[1]))
    for a in np.unique(alpha_j):
        cols = np.flatnonzero(alpha_j == a)
        B[:, cols] = _coef(X, Y, a, local)[:, cols]
    return B


class CrossModalRidge:
    """Predicts each FDG ROI from all sMRI ROIs (whole) or from its own sMRI ROI (local).

    The ridge penalty is selected per FDG ROI by inner K-fold CV in the training CN set.
    The residual SD used to scale decoupling scores comes from inner cross-fitted residuals.
    """

    def __init__(self, kind: str, alphas: list[float], n_inner: int, seed: int):
        if kind not in ("whole", "local"):
            raise ValueError("kind must be 'whole' or 'local'")
        self.local, self.alphas, self.n_inner, self.seed = kind == "local", np.asarray(alphas, float), n_inner, seed

    def fit(self, ZM: np.ndarray, ZF: np.ndarray) -> "CrossModalRidge":
        kf = KFold(self.n_inner, shuffle=True, random_state=self.seed)
        splits = list(kf.split(ZM))
        mse = np.zeros((len(self.alphas), ZF.shape[1]))
        for k, a in enumerate(self.alphas):
            for tr, va in splits:
                B = _coef(ZM[tr], ZF[tr], a, self.local)
                mse[k] += ((ZF[va] - ZM[va] @ B) ** 2).sum(0)
        self.alpha_ = self.alphas[mse.argmin(0)]
        self.beta_ = _coef_per_target(ZM, ZF, self.alpha_, self.local)
        oof = np.zeros_like(ZF)
        for tr, va in splits:
            oof[va] = ZM[va] @ _coef_per_target(ZM[tr], ZF[tr], self.alpha_, self.local)
        self.oof_pred_ = oof
        self.sigma_ = np.sqrt(((ZF - oof) ** 2).mean(0))
        return self

    def predict(self, ZM: np.ndarray) -> np.ndarray:
        return ZM @ self.beta_

    def decoupling(self, ZM: np.ndarray, ZF: np.ndarray) -> np.ndarray:
        """Signed decoupling d_j = (zF_j - predicted zF_j) / sigma_j."""
        return (ZF - self.predict(ZM)) / self.sigma_

    def xcn(self, zm: np.ndarray) -> np.ndarray:
        """Cross-modal contribution network of one participant: e_ij = beta_ij * zM_i."""
        return self.beta_ * zm[:, None]


class LocalGlobalRidge:
    """Baseline that predicts each FDG ROI j from its own sMRI ROI plus a few global features shared by all
    targets (e.g. mean atrophy and the first principal component), by ridge without intercept with the
    penalty selected per target by inner K-fold CV. With include_local=False only the global features are used."""

    def __init__(self, alphas: list[float], n_inner: int, seed: int, include_local: bool = True):
        self.alphas, self.n_inner, self.seed, self.include_local = np.asarray(alphas, float), n_inner, seed, include_local

    def _design(self, ZM: np.ndarray, G: np.ndarray, j: int) -> np.ndarray:
        return np.column_stack([ZM[:, j], G]) if self.include_local else G

    @staticmethod
    def _solve(X: np.ndarray, y: np.ndarray, a: float) -> np.ndarray:
        return np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ y)

    def fit(self, ZM: np.ndarray, G: np.ndarray, ZF: np.ndarray) -> "LocalGlobalRidge":
        splits = list(KFold(self.n_inner, shuffle=True, random_state=self.seed).split(ZM))
        self.coef_ = []
        for j in range(ZF.shape[1]):
            X, y = self._design(ZM, G, j), ZF[:, j]
            mse = [sum(((y[va] - X[va] @ self._solve(X[tr], y[tr], a)) ** 2).sum() for tr, va in splits)
                   for a in self.alphas]
            self.coef_.append(self._solve(X, y, self.alphas[int(np.argmin(mse))]))
        return self

    def predict(self, ZM: np.ndarray, G: np.ndarray) -> np.ndarray:
        return np.column_stack([self._design(ZM, G, j) @ c for j, c in enumerate(self.coef_)])


def global_features(zm_train: np.ndarray, zm_list: list[np.ndarray]) -> list[np.ndarray]:
    """Global atrophy features: mean atrophy magnitude and the first principal component of the sMRI deviation
    scores, with the component estimated on the training set (sign fixed so that it increases with atrophy)."""
    mu = zm_train.mean(0)
    _, _, vt = np.linalg.svd(zm_train - mu, full_matrices=False)
    v = vt[0] * (-1 if vt[0].sum() > 0 else 1)
    return [np.column_stack([negative_mean(z), (z - mu) @ v]) for z in zm_list]


def negative_mean(Z: np.ndarray, cols: np.ndarray | None = None) -> np.ndarray:
    """Mean of max(0, -z) over ROIs: burden (A, H) for z-scores, XDI for decoupling scores."""
    Z = Z if cols is None else Z[:, cols]
    return np.maximum(0.0, -Z).mean(1)
