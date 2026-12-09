# Developed by: Shahzad Ali
# Last modified: 2026-12-06

"""Per-ROI prediction metrics for the normative models."""
from __future__ import annotations

import numpy as np


def r2(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """Out-of-sample coefficient of determination per column, relative to the held-out mean."""
    return 1 - ((y - yhat) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)


def mae(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    return np.abs(y - yhat).mean(0)


def calibration_slope(y: np.ndarray, yhat: np.ndarray) -> np.ndarray:
    """Slope of observed on predicted values per column (1 = well calibrated)."""
    yc, pc = y - y.mean(0), yhat - yhat.mean(0)
    return (yc * pc).sum(0) / (pc ** 2).sum(0)
