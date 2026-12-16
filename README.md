# Ordinary Least Squares (OLS) via the Normal Equations

An academic, publication-grade Numerical Linear Algebra software package implementing **Simple and Multiple Linear Regression** strictly through the **Normal Equations** and **Orthogonal Subspace Projection**, paired with a unified interactive **Streamlit + Plotly** workbench and **300-DPI IEEE/SIAM Matplotlib** report figure exporters.

---

## 1. Mathematical Formulation & Orthogonal Projection Proof

### 1.1 Overdetermined Linear System

Given $m$ observations $\{(\mathbf{x}^{(i)}, b_i)\}_{i=1}^{m}$ with $k$ predictor features ($\mathbf{x}^{(i)} \in \mathbb{R}^{k}$) and an intercept term, we assemble the design matrix $A \in \mathbb{R}^{m \times n}$ ($n = k + 1$, with $m \ge n$), unknown parameter vector $x \in \mathbb{R}^{n}$, and observation vector $b \in \mathbb{R}^{m}$:

$$A = \begin{bmatrix} 1 & x_{11} & \cdots & x_{1k} \\ 1 & x_{21} & \cdots & x_{2k} \\ \vdots & \vdots & \ddots & \vdots \\ 1 & x_{m1} & \cdots & x_{mk} \end{bmatrix}, \quad x = \begin{bmatrix} x_0 \\ x_1 \\ \vdots \\ x_k \end{bmatrix}, \quad b = \begin{bmatrix} b_1 \\ b_2 \\ \vdots \\ b_m \end{bmatrix}$$

In experimental measurements, $m > n$ and noise places $b$ outside the column space $\text{Col}(A) = \{Ax : x \in \mathbb{R}^{n}\}$, rendering $Ax = b$ inconsistent.

### 1.2 Orthogonal Projection Proof of the Normal Equations

Ordinary Least Squares seeks $\hat{x} \in \mathbb{R}^{n}$ minimizing the squared Euclidean residual norm:

$$\hat{x} = \arg\min_{x \in \mathbb{R}^{n}} \|b - Ax\|_2^2$$

By the **Orthogonal Decomposition Theorem**, $\mathbb{R}^{m} = \text{Col}(A) \oplus \text{Col}(A)^{\perp} = \text{Col}(A) \oplus N(A^T)$. Any vector $b \in \mathbb{R}^{m}$ decomposes uniquely as $b = p + e$, where $p = A\hat{x} \in \text{Col}(A)$ and $e = b - p \perp \text{Col}(A)$. For arbitrary $x \in \mathbb{R}^{n}$, note that $p - Ax = A(\hat{x} - x) \in \text{Col}(A)$, so $e \perp (p - Ax)$. By the Pythagorean Theorem:

$$\|b - Ax\|_2^2 = \|(p - Ax) + e\|_2^2 = \|p - Ax\|_2^2 + \|e\|_2^2 \ge \|e\|_2^2$$

Equality holds if and only if $Ax = p = A\hat{x}$. Enforcing orthogonality between $e = b - A\hat{x}$ and every column of $A$ yields:

$$e \in N(A^T) \iff A^T(b - A\hat{x}) = \mathbf{0} \iff (A^T A)\hat{x} = A^T b$$

**Uniqueness Criterion:** Suppose $\text{rank}(A) = n$ (full column rank). If $(A^T A)v = \mathbf{0}$, then $v^T A^T A v = \|Av\|_2^2 = 0 \implies Av = \mathbf{0} \implies v = \mathbf{0}$. Hence $A^T A \in \mathbb{R}^{n \times n}$ is symmetric positive-definite ($\det(A^T A) > 0$) and invertible, yielding the unique closed-form solution and orthogonal projection operator:

$$\hat{x} = (A^T A)^{-1} A^T b, \qquad p = A\hat{x} = P b, \qquad P = A(A^T A)^{-1} A^T$$

where $P$ satisfies idempotence ($P^2 = P$) and symmetry ($P^T = P$).

### 1.3 Goodness-of-Fit Metrics

| Metric | Mathematical Definition | Physical / Statistical Meaning |
| :---- | :---- | :---- |
| **SSE** | $\|e\|_2^2 = \sum_{i=1}^{m} (b_i - p_i)^2$ | Total squared Euclidean projection distance from $b$ to $\text{Col}(A)$. |
| **MSE** | $\frac{1}{m}\text{SSE}$ | Mean squared residual error across all $m$ observations. |
| **RMSE** | $\sqrt{\text{MSE}}$ | Root-mean-square residual error in the physical units of $b$. |
| **$R^2$** | $1 - \frac{\text{SSE}}{\text{SST}}, \quad \text{SST} = \sum_{i=1}^{m}(b_i - \bar{b})^2$ | Fraction of total variance in $b$ captured by $\text{Col}(A)$. |

---

## 2. Repository Architecture & Design Rationale

```text
Least_Square_Regression/
├── core/
│   ├── __init__.py
│   └── regression_model.py            # Pure NumPy Normal Equations solver (< 85 lines, report-ready)
├── ui/
│   ├── __init__.py
│   └── visualizations.py              # Interactive 2D/3D Plotly + 300-DPI IEEE Matplotlib generators
├── data/
│   ├── satellite_gcp_calibration.csv  # Primary report benchmark (m = 5 GCPs, k = 1)
│   └── urban_property_calibration.csv # Multi-feature benchmark (m = 8 properties, k = 2)
├── outputs/
│   └── .gitkeep                       # Target directory for exported 300-DPI PNGs & CSV tables
├── .streamlit/
│   └── config.toml                    # Clean Light Scientific Theme & headless server settings
├── app.py                             # Unified interactive Streamlit workbench
├── requirements.txt                   # Pin-compatible scientific & web dependencies
└── README.md                          # Formal mathematical & technical documentation
```

### Architectural Separation of Concerns
- **Pure Numerical Core (`core/regression_model.py`):** Zero external dependencies beyond `numpy`. Free of UI, plotting, DataFrame, or machine-learning black-box libraries (`scikit-learn`, `statsmodels`, SVD/QR wrappers, or iterative solvers). Compact enough (`< 85 lines`) to be cited and embedded verbatim in an undergraduate Linear Algebra report appendix.
- **Visualization & Presentation Layer (`ui/visualizations.py` & `app.py`):** Consumes fitted `LeastSquaresRegression` attributes to render interactive 2D/3D geometric visualizations, LaTeX matrix derivations, and publication-grade 300-DPI figures.

---

## 3. Core API Reference (`core.regression_model.LeastSquaresRegression`)

*Backward-compatible alias:* `Lest_Square_Regression = LeastSquaresRegression`

### Methods

| Method | Signature | Description |
| :---- | :---- | :---- |
| `__init__` | `(X_data, y_data, add_intercept=True)` | Converts 1D `(m,)` or 2D `(m, k)` inputs to `float64`, validates finiteness and $m \ge n$, and constructs $A \in \mathbb{R}^{m \times n}$. |
| `fit` | `() -> NDArray[np.float64]` | Evaluates $A^T A$, $\det(A^T A)$, and $\text{rank}(A)$; verifies full column rank; solves $(A^T A)\hat{x} = A^T b$ via `np.linalg.solve`; computes $(A^T A)^{-1}$, $P$, $p$, $e$, $A^T e$, and metrics. Returns `x_hat`. |
| `predict` | `(new_X) -> NDArray[np.float64]` | Evaluates $\hat{y} = A_{\text{new}}\hat{x}$ for scalar, 1D, or 2D feature inputs. |

### Fitted Attributes

| Attribute | Type / Shape | Mathematical Quantity |
| :---- | :---- | :---- |
| `A`, `b` | `(m, n)`, `(m,)` | Design matrix $A$ and observation vector $b$. |
| `ATA`, `ATA_inv`, `ATb` | `(n, n)`, `(n, n)`, `(n,)` | Normal matrix $A^T A$, its inverse $(A^T A)^{-1}$, and normal vector $A^T b$. |
| `det_ATA`, `rank_A` | `float`, `int` | Determinant $\det(A^T A)$ and column rank $\text{rank}(A)$. |
| `x_hat`, `b_hat`, `error` | `(n,)`, `(m,)`, `(m,)` | Optimal parameters $\hat{x}$, orthogonal projection $p = A\hat{x}$, and residual $e = b - p$. |
| `P` | `(m, m) \| None` | Orthogonal projection matrix $P = A(A^T A)^{-1} A^T$ (computed when $m \le 500$). |
| `ATe`, `orthogonality_error` | `(n,)`, `float` | Orthogonality vector $A^T e$ and numerical check $\|A^T e\|_\infty$. |
| `sse`, `mse`, `rmse`, `r2` | `float` | Goodness-of-fit metrics ($\text{SSE}, \text{MSE}, \text{RMSE}, R^2$). |

---

## 4. Benchmark Verification: Satellite Imagery Georeferencing

Using `data/satellite_gcp_calibration.csv` ($m = 5$ Ground Control Points mapping pixel displacement $\times 100\text{ px}$ to GPS ground distance in meters):

$$A = \begin{bmatrix} 1 & 1 \\ 1 & 2 \\ 1 & 3 \\ 1 & 4 \\ 1 & 5 \end{bmatrix}, \quad b = \begin{bmatrix} 71 \\ 134 \\ 190 \\ 253 \\ 312 \end{bmatrix}$$

1. **Normal Matrix & Rank Check:**
   $$A^T A = \begin{bmatrix} 5 & 15 \\ 15 & 55 \end{bmatrix}, \quad \det(A^T A) = 5(55) - 15^2 = 50.0 \neq 0 \implies \text{rank}(A) = 2$$
2. **Normal Vector & Exact Solution:**
   $$A^T b = \begin{bmatrix} 960 \\ 3481 \end{bmatrix} \implies \hat{x} = (A^T A)^{-1} A^T b = \begin{bmatrix} 11.7 \\ 60.1 \end{bmatrix} \implies \hat{y} = 11.7 + 60.1x$$
3. **Orthogonal Projection & Residuals:**
   - $p = A\hat{x} = [71.8,\; 131.9,\; 192.0,\; 252.1,\; 312.2]^T$
   - $e = b - p = [-0.8,\; 2.1,\; -2.0,\; 0.9,\; -0.2]^T$
   - $A^T e = [0.0,\; 0.0]^T$ ($\|A^T e\|_\infty < 10^{-12}$)
4. **Goodness-of-Fit & Extrapolation:**
   - $\text{SSE} = 9.90\text{ m}^2$, $\text{MSE} = 1.98\text{ m}^2$, $\text{RMSE} = 1.41\text{ m}$, $R^2 = 0.9997$ ($99.97\%$)
   - Extrapolation at $x = 6$ ($600\text{ px}$): $\hat{y} = 11.7 + 60.1(6) = 372.3\text{ m}$

---

## 5. Installation & Execution

### Install Dependencies

```sh
pip install -r requirements.txt
```

### Run Core Numerical Verification (CLI)

```sh
python -m core.regression_model
```

### Launch Interactive Streamlit Workbench

```sh
streamlit run app.py
```

### Deploy on Streamlit Community Cloud

1. Push the repository to GitHub (`main` branch).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app**.
3. Select the repository, branch `main`, and set **Main file path** to `app.py`.
4. Click **Deploy** (`.streamlit/config.toml` automatically applies the Clean Light Scientific Theme and headless server configuration).
