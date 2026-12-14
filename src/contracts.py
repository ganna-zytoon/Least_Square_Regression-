"""Single Source of Truth dictionary contracts from Blueprint.pdf (Page 4)."""

from __future__ import annotations

from typing import TypedDict

import numpy as np


class MetricsDict(TypedDict):
    """Evaluation and orthogonality metrics produced by Lest_Square_Regression."""

    SSE: float
    MSE: float
    RMSE: float
    R2: float
    orthogonality_check: float


class RegressionResults(TypedDict):
    """Output dictionary contract shared by Core Solver, Branch A, and Branch B."""

    A: np.ndarray
    b: np.ndarray
    ATA: np.ndarray
    ATb: np.ndarray
    x_hat: np.ndarray
    y_pred: np.ndarray
    residuals: np.ndarray
    metrics: MetricsDict


REQUIRED_RESULT_KEYS: frozenset[str] = frozenset(
    {
        "A",
        "b",
        "ATA",
        "ATb",
        "x_hat",
        "y_pred",
        "residuals",
        "metrics",
    }
)

REQUIRED_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "SSE",
        "MSE",
        "RMSE",
        "R2",
        "orthogonality_check",
    }
)
