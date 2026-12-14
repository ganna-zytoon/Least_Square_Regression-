"""Input validation and design-matrix construction (Blueprint Page 3)."""

from __future__ import annotations

from typing import Any

import numpy as np


def prepare_data(x_raw: Any, y_raw: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate raw inputs and build design matrix A = [1, x] and target vector b.

    Expected validation checks:
    - Reject empty inputs and NaN/Inf values.
    - Verify matching lengths between x_raw and y_raw.
    - Verify overdetermined system condition (m > n).
    - Return NumPy arrays (A, b) ready for Lest_Square_Regression.
    """
    raise NotImplementedError("prepare_data() is a scaffold; implement when ready.")
