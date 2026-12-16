"""
Ordinary Least Squares (OLS) Linear Regression via the Normal Equations.

Implements matrix-based simple linear regression:
    (A^T A) x_hat = A^T b
along with orthogonal projection, residual verification, quantitative accuracy
metrics (SSE, MSE, RMSE, R^2), and prediction/extrapolation.
"""

from __future__ import annotations

from typing import Any, Dict, Sequence, Union

import numpy as np


class Lest_Square_Regression:
    """Simple linear regression solver using the Normal Equations."""

    def __init__(self, x_data: Sequence[float], y_data: Sequence[float]) -> None:
        self.x = np.asarray(x_data, dtype=float).ravel()
        self.b = np.asarray(y_data, dtype=float).ravel()

        if self.x.size != self.b.size:
            raise ValueError(
                f"x_data and y_data must have the same length "
                f"(got {self.x.size} and {self.b.size})."
            )
        if self.x.size < 2:
            raise ValueError("At least 2 data points are required to fit a line.")
        if not (np.all(np.isfinite(self.x)) and np.all(np.isfinite(self.b))):
            raise ValueError("x_data and y_data must contain only finite numbers.")

        self.A = np.column_stack((np.ones_like(self.x), self.x))

        # Model parameters and diagnostics populated by fit()
        self.ATA: np.ndarray | None = None
        self.det_ATA: float | None = None
        self.ATb: np.ndarray | None = None
        self.x_hat: np.ndarray | None = None
        self.b_hat: np.ndarray | None = None
        self.error: np.ndarray | None = None
        self.sse: float | None = None
        self.mse: float | None = None
        self.rmse: float | None = None
        self.r2: float | None = None

    def fit(self) -> np.ndarray:
        """Solve the normal equations (A^T A) x_hat = A^T b and compute metrics."""
        # 1. Build normal matrix and normal vector
        self.ATA = self.A.T @ self.A
        self.det_ATA = float(np.linalg.det(self.ATA))
        self.ATb = self.A.T @ self.b

        if np.isclose(self.det_ATA, 0.0, atol=1e-12):
            raise ValueError(
                "Normal matrix A^T A is singular (det = 0). "
                "Ensure x_data contains at least two distinct values."
            )

        # 2. Solve for parameter vector [x0 (Intercept/Offset), x1 (Slope/Scale)]
        self.x_hat = np.linalg.solve(self.ATA, self.ATb)

        # 3. Orthogonal projection (p = b_hat) and residual vector (e = b - p)
        self.b_hat = self.A @ self.x_hat
        self.error = self.b - self.b_hat

        # 4. Quantitative accuracy metrics (SSE, MSE, RMSE, R^2)
        self.sse = float(np.sum(self.error ** 2))
        self.mse = float(self.sse / len(self.b))
        self.rmse = float(np.sqrt(self.mse))

        sst = float(np.sum((self.b - np.mean(self.b)) ** 2))
        if np.isclose(sst, 0.0, atol=1e-12):
            self.r2 = 1.0 if np.isclose(self.sse, 0.0, atol=1e-12) else 0.0
        else:
            self.r2 = float(1.0 - (self.sse / sst))

        return self.x_hat

    def predict(self, new_x: Union[float, Sequence[float], np.ndarray]) -> np.ndarray:
        """Predict y_hat values for one or more new x inputs."""
        if self.x_hat is None:
            raise RuntimeError("Model must be fitted before calling predict().")

        x_arr = np.atleast_1d(np.asarray(new_x, dtype=float)).ravel()
        if not np.all(np.isfinite(x_arr)):
            raise ValueError("new_x must contain only finite numbers.")

        A_new = np.column_stack((np.ones_like(x_arr), x_arr))
        return A_new @ self.x_hat

    def get_results(self) -> Dict[str, Any]:
        """Return all fitted matrices, vectors, and accuracy metrics as a dict."""
        if self.x_hat is None:
            raise RuntimeError("Model must be fitted before retrieving results.")

        orth_check = np.round(self.A.T @ self.error, 10)
        return {
            "x": self.x,
            "b": self.b,
            "A": self.A,
            "ATA": self.ATA,
            "det_ATA": self.det_ATA,
            "ATb": self.ATb,
            "x_hat": self.x_hat,
            "x0": float(self.x_hat[0]),
            "x1": float(self.x_hat[1]),
            "b_hat": self.b_hat,
            "error": self.error,
            "orth_check": orth_check,
            "sse": self.sse,
            "mse": self.mse,
            "rmse": self.rmse,
            "r2": self.r2,
        }

    def format_summary(self, y_unit: str = "m", decimals: int = 1) -> str:
        """Format the full numerical summary as a multi-line string."""
        if self.x_hat is None:
            raise RuntimeError("Model must be fitted before generating a summary.")

        x0, x1 = self.x_hat
        n_rows, n_cols = self.A.shape
        orth_check = np.round(self.A.T @ self.error, 10)
        unit_sq = f"{y_unit}^2" if y_unit else ""
        unit_str = f" {y_unit}" if y_unit else ""
        unit_sq_str = f" {unit_sq}" if unit_sq else ""

        sign = "+" if x1 >= 0 else "-"
        lines = [
            "=== 1. Matrix Formulation & Normal Equations ===",
            f"Design Matrix A ({n_rows}x{n_cols}):\n{self.A}\n",
            f"Normal Matrix (A^T A):\n{self.ATA}",
            f"Determinant det(A^T A): {self.det_ATA:.{decimals}f} (!= 0 -> Full Rank)\n",
            f"Normal Vector (A^T b): {self.ATb}\n",
            "=== 2. Optimal Calibration Model ===",
            f"Parameter Vector x_hat: [x0 = {x0:.{decimals}f}, x1 = {x1:.{decimals}f}]",
            f"Calibration Equation: y_hat = {x0:.{decimals}f} {sign} {abs(x1):.{decimals}f}x\n",
            "=== 3. Orthogonal Projection & Residuals ===",
            f"Projected Vector (p = A x_hat): {np.round(self.b_hat, decimals)}",
            f"Residual Vector (e = b - p):    {np.round(self.error, decimals)}",
            f"Orthogonality Check (A^T e):    {orth_check}\n",
            "=== 4. Quantitative Accuracy Metrics ===",
            f"SSE  = {self.sse:.2f}{unit_sq_str}",
            f"MSE  = {self.mse:.2f}{unit_sq_str}",
            f"RMSE = {self.rmse:.2f}{unit_str}",
            f"R^2  = {self.r2:.4f} ({self.r2 * 100:.2f}%)",
        ]
        return "\n".join(lines)

    def summary(self, y_unit: str = "m", decimals: int = 1) -> None:
        """Print the formatted numerical summary to standard output."""
        print(self.format_summary(y_unit=y_unit, decimals=decimals))


# Standard-spelling alias for convenience
LeastSquaresRegression = Lest_Square_Regression


if __name__ == "__main__":
    # Numerical example: Pixel displacement (x100 px) vs. GPS distance (m)
    pixel_displacement = [1, 2, 3, 4, 5]
    gps_distance = [71, 134, 190, 253, 312]

    model = Lest_Square_Regression(pixel_displacement, gps_distance)
    model.fit()
    model.summary()

    extrapolated_y = model.predict([6])[0]
    print(f"\nExtrapolation at x = 6 (600 px): y_hat = {extrapolated_y:.1f} m")