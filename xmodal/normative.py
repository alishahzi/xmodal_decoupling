# Developed by: Shahzad Ali
# Last modified: 2026-12-06

"""Normative regression of regional values on covariates in training CN, giving deviation z-scores."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _design(df: pd.DataFrame, covariates: list[str]) -> np.ndarray:
    cols = [np.ones(len(df))]
    for v in covariates:
        cols.append((df[v] == "F").astype(float).values if v == "sex" else df[v].astype(float).values)
    return np.column_stack(cols)


class NormativeModel:
    """Per-ROI linear model y = c'theta + e fitted in CN; z = (y - c'theta) / sigma."""

    def __init__(self, covariates: list[str]):
        self.covariates = covariates

    def fit(self, Y: np.ndarray, df: pd.DataFrame) -> "NormativeModel":
        C = _design(df, self.covariates)
        self.theta_, *_ = np.linalg.lstsq(C, Y, rcond=None)
        resid = Y - C @ self.theta_
        self.sigma_ = np.sqrt((resid ** 2).sum(0) / (len(Y) - C.shape[1]))
        return self

    def transform(self, Y: np.ndarray, df: pd.DataFrame) -> np.ndarray:
        return (Y - _design(df, self.covariates) @ self.theta_) / self.sigma_
