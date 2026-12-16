"""Pure NumPy Ordinary Least Squares (OLS) solver via the Normal Equations."""

from __future__ import annotations

from typing import Sequence
import numpy as np
from numpy.typing import ArrayLike, NDArray


class LeastSquaresRegression:
    """Solves A x = b in the least-squares sense via (A^T A) x_hat = A^T b."""

    def __init__(
        self,
        X_data: ArrayLike,
        y_data: Sequence[float] | NDArray[np.floating],
        add_intercept: bool = True,
    ) -> None:
        X = np.asarray(X_data, dtype=np.float64)
        X = X.reshape(-1, 1) if X.ndim == 1 else X
        if X.ndim != 2:
            raise ValueError("X_data must be a 1D vector or 2D feature matrix.")
        self.b = np.asarray(y_data, dtype=np.float64).ravel()
        self.X_raw, self.add_intercept = X, add_intercept
        m = X.shape[0]
        if m != self.b.size:
            raise ValueError(f"Dimension mismatch: X has {m} rows, y has {self.b.size}.")
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(self.b))):
            raise ValueError("Inputs must contain only finite numeric values.")
        self.A = np.column_stack((np.ones(m), X)) if add_intercept else X.copy()
        if m < self.A.shape[1]:
            raise ValueError(f"Underdetermined system: m={m} < n={self.A.shape[1]}.")

    def fit(self) -> NDArray[np.float64]:
        """Solve (A^T A) x_hat = A^T b and evaluate orthogonal projection & metrics."""
        m, n = self.A.shape
        self.ATA = self.A.T @ self.A
        self.det_ATA = float(np.linalg.det(self.ATA))
        self.rank_A = int(np.linalg.matrix_rank(self.A))
        if self.rank_A < n or np.isclose(self.det_ATA, 0.0, atol=1e-10):
            raise ValueError(
                f"Rank-deficient design matrix: rank(A)={self.rank_A} < {n}, det(A^T A)={self.det_ATA:.3e}."
            )
        self.ATb = self.A.T @ self.b
        self.x_hat = np.linalg.solve(self.ATA, self.ATb)
        self.ATA_inv = np.linalg.inv(self.ATA)
        self.P = self.A @ self.ATA_inv @ self.A.T if m <= 500 else None
        self.b_hat = self.A @ self.x_hat
        self.error = self.b - self.b_hat
        self.ATe = self.A.T @ self.error
        self.orthogonality_error = float(np.max(np.abs(self.ATe)))
        self.sse = float(self.error @ self.error)
        self.mse = self.sse / m
        self.rmse = float(np.sqrt(self.mse))
        sst = float(np.sum((self.b - np.mean(self.b)) ** 2))
        self.r2 = 1.0 - (self.sse / sst) if not np.isclose(sst, 0.0) else (1.0 if np.isclose(self.sse, 0.0) else 0.0)
        return self.x_hat

    def predict(self, new_X: ArrayLike) -> NDArray[np.float64]:
        """Evaluate y_hat = A_new x_hat for scalar, 1D, or 2D feature inputs."""
        if not hasattr(self, "x_hat"):
            raise RuntimeError("Model must be fitted via fit() before calling predict().")
        X_new, k = np.asarray(new_X, dtype=np.float64), self.X_raw.shape[1]
        if X_new.ndim == 0:
            X_new = X_new.reshape(1, 1)
        elif X_new.ndim == 1:
            X_new = X_new.reshape(-1, 1) if k == 1 else X_new.reshape(1, -1)
        if X_new.ndim != 2 or X_new.shape[1] != k or not np.all(np.isfinite(X_new)):
            raise ValueError(f"Expected finite input with {k} feature column(s).")
        A_new = np.column_stack((np.ones(X_new.shape[0]), X_new)) if self.add_intercept else X_new
        return A_new @ self.x_hat


Lest_Square_Regression = LeastSquaresRegression

if __name__ == "__main__":
    m = LeastSquaresRegression([1, 2, 3, 4, 5], [71, 134, 190, 253, 312])
    m.fit()
    print(f"x_hat = [{m.x_hat[0]:.1f}, {m.x_hat[1]:.1f}]^T | det(A^T A) = {m.det_ATA:.1f} (rank = {m.rank_A})")
    print(f"SSE = {m.sse:.2f} | MSE = {m.mse:.2f} | RMSE = {m.rmse:.2f} | R^2 = {m.r2:.4f}")
    print(f"A^T e = {np.round(m.ATe, 10)}^T | max |A^T e| = {m.orthogonality_error:.2e}")
    print(f"Extrapolation at x = 6 => y_hat = {m.predict(6)[0]:.1f}")
