# Developed by: Shahzad Ali
# Last modified: 2026-12-06

"""ComBat harmonisation fitted on training participants and applied unchanged to test participants."""
from __future__ import annotations

import numpy as np
import pandas as pd
from neuroHarmonize import harmonizationApply, harmonizationLearn


def _covars(df: pd.DataFrame, batch: str, covariates: list[str]) -> pd.DataFrame:
    c = pd.DataFrame({"SITE": df[batch].astype(str).values})
    for v in covariates:
        c[v] = (df[v] == "F").astype(float).values if v == "sex" else df[v].astype(float).values
    return c


class Combat:
    """Thin wrapper around neuroHarmonize with an explicit fit/transform interface."""

    def __init__(self, batch: str, covariates: list[str]):
        self.batch, self.covariates = batch, covariates

    def fit(self, X: np.ndarray, df: pd.DataFrame) -> "Combat":
        cov = _covars(df, self.batch, self.covariates)
        self.model_, _ = harmonizationLearn(X, cov)
        first = ~cov["SITE"].duplicated().to_numpy()
        self.ref_X_, self.ref_cov_ = X[first], cov[first].reset_index(drop=True)
        return self

    def transform(self, X: np.ndarray, df: pd.DataFrame) -> np.ndarray:
        """Apply the fitted model; each row is adjusted independently of the others.

        harmonizationApply needs every training batch in its input, so one reference row per
        absent batch is appended and removed afterwards.
        """
        cov = _covars(df, self.batch, self.covariates)
        unseen = set(cov["SITE"]) - set(self.ref_cov_["SITE"])
        if unseen:
            raise ValueError(f"Batches absent from the training set: {sorted(unseen)}")
        pad = ~self.ref_cov_["SITE"].isin(cov["SITE"]).to_numpy()
        Xa = np.vstack([X, self.ref_X_[pad]])
        ca = pd.concat([cov, self.ref_cov_[pad]], ignore_index=True)
        return harmonizationApply(Xa, ca, self.model_)[: len(X)]
