# Ordinary Least Squares (OLS) via the Normal Equations

![Python](https://img.shields.io/badge/Python-3.10%2B-2563EB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/Core-Pure%20NumPy%20(82%20lines)-0F172A?logo=numpy&logoColor=white)
![Streamlit](https://img.shields.io/badge/App-Streamlit%20Workbench-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Visuals-Interactive%203D%20Plotly-3F4F75?logo=plotly&logoColor=white)
![Manim](https://img.shields.io/badge/Animation-Manim%20CE-059669)
![License](https://img.shields.io/badge/License-MIT-1E3A8A)

An academic, publication-grade Numerical Linear Algebra software package and interactive web workbench implementing **Simple and Multiple Linear Regression** strictly through the **Normal Equations** and **Orthogonal Subspace Projection**, complete with **step-by-step LaTeX derivations**, **3D WebGL & Manim animations**, and a **one-click IEEE PDF report generator with embedded QR codes**.

> **Research Paper (PDF):** Read the full project research paper in [`docs/OLS_Linear_Algebra_Research_Paper.pdf`](docs/OLS_Linear_Algebra_Research_Paper.pdf).  
> **Live Interactive Workbench:** [Open on Streamlit Community Cloud](https://least-square-regression.streamlit.app)  
> **3D Orthogonal Projection Film:** Pre-rendered 720p Manim animation available in [`outputs/satellite_projection.mp4`](outputs/satellite_projection.mp4) and playable directly inside Tab 4 (*Visual Theater*).

---

## Key Highlights

- **Pure NumPy Numerical Core (`core/regression_model.py`, 82 lines):** Zero black-box ML libraries (`scikit-learn`, `statsmodels`, SVD/QR, or gradient descent). Implements $(A^T A)\hat{x} = A^T b$, rank & determinant verification, projection matrix $P = A(A^T A)^{-1}A^T$, and residual orthogonality $\|A^T e\|_\infty \approx 0$.
- **5-Tab Scientific Streamlit Workbench (`app.py`):**
  1. **Fit & 3D Plane:** Interactive 2D OLS fit with residual drop-lines, 3D regression hyperplane ($k=2$), and $\pm\text{RMSE}$ residual profile.
  2. **3D Projection $\text{Col}(A)$:** Interactive 3D geometric subspace decomposition showing $b = p + e$ with $p \in \text{Col}(A)$ and $e \perp \text{Col}(A)$.
  3. **Step-by-Step Derivation Engine:** Dynamic 5-step LaTeX mathematical derivation for any dataset size ($m = 5$ to $m = 120+$), including inconsistency proof, summation assembly, adjugate inverse, projection operator axioms ($P^T = P, P^2 = P$), and explicit metric substitutions.
  4. **Visual Theater (Behind the Scenes):** 30-frame 3D orthogonality lock animation, 25-frame geometric squared-error area minimization, Pythagorean energy & projector heatmap, plus inline Manim MP4 studio.
  5. **Data & IEEE Report Export:** CSV export, 300-DPI IEEE Matplotlib figures, verbatim core code viewer, and **one-click A4 IEEE PDF Report** with embedded QR codes.

---

## 1. Mathematical Formulation & Orthogonal Projection Proof

### 1.1 Overdetermined Linear System

Given $m$ observations $\{(\mathbf{x}^{(i)}, b_i)\}_{i=1}^{m}$ with $k$ predictor features ($\mathbf{x}^{(i)} \in \mathbb{R}^{k}$) and an intercept term, we assemble the design matrix $A \in \mathbb{R}^{m \times n}$ ($n = k + 1$, with $m \ge n$), unknown parameter vector $x \in \mathbb{R}^{n}$, and observation vector $b \in \mathbb{R}^{m}$:

$$A = \begin{bmatrix} 1 & x_{11} & \cdots & x_{1k} \\ 1 & x_{21} & \cdots & x_{2k} \\ \vdots & \vdots & \ddots & \vdots \\ 1 & x_{m1} & \cdots & x_{mk} \end{bmatrix}, \quad x = \begin{bmatrix} x_0 \\ x_1 \\ \vdots \\ x_k \end{bmatrix}, \quad b = \begin{bmatrix} b_1 \\ b_2 \\ \vdots \\ b_m \end{bmatrix}$$

In experimental measurements, $m > n$ and noise places $b$ outside the column space $\text{Col}(A) = \{Ax : x \in \mathbb{R}^{n}\}$, rendering $Ax = b$ inconsistent.

### 1.2 Orthogonal Projection Proof of the Normal Equations

Ordinary Least Squares seeks $\hat{x} \in \mathbb{R}^{n}$ minimizing the squared Euclidean residual norm:

$$\hat{x} = \arg\min_{x \in \mathbb{R}^{n}} \|b - Ax\|_2^2$$

By the **Orthogonal Decomposition Theorem**, $\mathbb{R}^{m} = \text{Col}(A) \oplus N(A^T)$. Any vector $b \in \mathbb{R}^{m}$ decomposes uniquely as $b = p + e$, where $p = A\hat{x} \in \text{Col}(A)$ and $e = b - p \perp \text{Col}(A)$. By the Pythagorean Theorem:

$$\|b - Ax\|_2^2 = \|(p - Ax) + e\|_2^2 = \|p - Ax\|_2^2 + \|e\|_2^2 \ge \|e\|_2^2$$

Equality holds if and only if $e \in N(A^T)$:

$$A^T(b - A\hat{x}) = \mathbf{0} \iff (A^T A)\hat{x} = A^T b$$

When $\text{rank}(A) = n$ (full column rank), $A^T A$ is symmetric positive-definite ($\det(A^T A) > 0$) and uniquely invertible:

$$\hat{x} = (A^T A)^{-1} A^T b, \qquad p = A\hat{x} = P b, \qquad P = A(A^T A)^{-1} A^T$$

where $P$ satisfies idempotence ($P^2 = P$), symmetry ($P^T = P$), and $\text{tr}(P) = \text{rank}(A)$.

### 1.3 Goodness-of-Fit Metrics

| Metric | Mathematical Definition | Physical / Statistical Meaning |
| :---- | :---- | :---- |
| **SSE** | $\|e\|_2^2 = \sum_{i=1}^{m} (b_i - p_i)^2$ | Total squared Euclidean projection distance from $b$ to $\text{Col}(A)$. |
| **MSE** | $\frac{1}{m}\text{SSE}$ | Mean squared residual error across all $m$ observations. |
| **RMSE** | $\sqrt{\text{MSE}}$ | Root-mean-square residual error in the physical units of $b$. |
| **$R^2$** | $1 - \frac{\text{SSE}}{\text{SST}}, \quad \text{SST} = \sum_{i=1}^{m}(b_i - \bar{b})^2$ | Fraction of total variance in $b$ captured by $\text{Col}(A)$. |

---

## 2. Repository Architecture

```text
Least_Square_Regression/
├── core/
│   ├── __init__.py
│   └── regression_model.py            # Pure NumPy Normal Equations solver (82 lines, report-ready)
├── ui/
│   ├── __init__.py
│   ├── visualizations.py              # Interactive 2D/3D Plotly + 300-DPI IEEE Matplotlib figures
│   ├── visual_theater.py              # Live WebGL animated 3D sweep, squared-error & P heatmap
│   └── report_generator.py            # One-click A4 IEEE PDF report & QR code generator
├── animations/
│   └── ols_projection_manim.py        # Parameterized Manim CE 2D -> 3D cinematic animation script
├── data/
│   ├── satellite_gcp_calibration.csv  # Primary report benchmark (m = 5 GCPs, k = 1)
│   └── urban_property_calibration.csv # Multi-feature benchmark (m = 8 properties, k = 2)
├── docs/
│   └── OLS_Linear_Algebra_Research_Paper.pdf  # Formal undergraduate Linear Algebra research paper
├── outputs/
│   ├── .gitkeep
│   └── satellite_projection.mp4       # Pre-rendered 720p Manim animation for instant playback
├── .streamlit/
│   └── config.toml                    # Clean Light Scientific Theme & headless server settings
├── app.py                             # Unified 5-tab Streamlit workbench
├── requirements.txt                   # Cloud-ready Python dependencies
├── LICENSE                            # MIT License
└── README.md                          # Project & mathematical documentation
```

---

## 3. Core API Reference (`core.regression_model.LeastSquaresRegression`)

| Method / Attribute | Signature / Shape | Description |
| :---- | :---- | :---- |
| `__init__` | `(X_data, y_data, add_intercept=True)` | Converts 1D `(m,)` or 2D `(m, k)` inputs to `float64`, validates finiteness and $m \ge n$, and constructs $A \in \mathbb{R}^{m \times n}$. |
| `fit()` | `-> NDArray[np.float64]` | Evaluates $A^T A$, $\det(A^T A)$, $\text{rank}(A)$; verifies full column rank; solves $(A^T A)\hat{x} = A^T b$; computes $(A^T A)^{-1}$, $P$, $p$, $e$, $A^T e$, and metrics. |
| `predict(new_X)` | `-> NDArray[np.float64]` | Evaluates $\hat{y} = A_{\text{new}}\hat{x}$ for scalar, 1D, or 2D feature inputs. |
| `x_hat`, `b_hat`, `error` | `(n,)`, `(m,)`, `(m,)` | Optimal parameters $\hat{x}$, orthogonal projection $p = A\hat{x}$, and residual $e = b - p$. |
| `ATA`, `ATA_inv`, `P` | `(n, n)`, `(n, n)`, `(m, m)` | Normal matrix $A^T A$, inverse $(A^T A)^{-1}$, and orthogonal projector $P$. |
| `sse`, `mse`, `rmse`, `r2` | `float` | Goodness-of-fit metrics alongside `orthogonality_error` ($\|A^T e\|_\infty$). |

---

## 4. Benchmark Verification: Satellite Imagery Georeferencing

Using [`data/satellite_gcp_calibration.csv`](data/satellite_gcp_calibration.csv) ($m = 5$ Ground Control Points mapping pixel displacement $\times 100\text{ px}$ to GPS ground distance in meters):

- **Normal Matrix & Rank:** $\det(A^T A) = 50.0 \neq 0 \implies \text{rank}(A) = 2$
- **Calibrated Equation:** $\hat{y} = 11.7 + 60.1x$ ($\hat{x} = [11.7,\; 60.1]^T$)
- **Orthogonality Check:** $A^T e = [0.0,\; 0.0]^T$ ($\|A^T e\|_\infty = 7.11 \times 10^{-14}$)
- **Goodness-of-Fit:** $\text{SSE} = 9.90\text{ m}^2$, $\text{MSE} = 1.98\text{ m}^2$, $\text{RMSE} = 1.41\text{ m}$, $R^2 = 0.9997$ ($99.97\%$)
- **Extrapolation at $x = 6$ ($600\text{ px}$):** $\hat{y} = 372.3\text{ m}$

---

## 5. Installation & Execution

```sh
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the pure NumPy CLI verification
python -m core.regression_model

# 3. Launch the interactive Streamlit workbench
streamlit run app.py
```

### Optional: Re-render the Manim 3D Animation Locally

```sh
pip install manim
manim -qm -o satellite_projection.mp4 --media_dir outputs/manim_media animations/ols_projection_manim.py OrthogonalProjectionScene
```

---

## 6. Research Paper & Project Team

This project was developed collaboratively as an undergraduate **Linear Algebra** research and engineering project. The complete theoretical derivation, experimental methodology, and analysis are documented in [`docs/OLS_Linear_Algebra_Research_Paper.pdf`](docs/OLS_Linear_Algebra_Research_Paper.pdf).

### Contributors

| # | Team Member |
| :---: | :--- |
| 1 | **Ganna Mohamed Zytoon** |
| 2 | **Mohamed Aly Maher** |
| 3 | **Mohamed Zaher** |
| 4 | **Judy Ahmed** |
| 5 | **Tasneem Mohamed** |
| 6 | **Zyad Mohamed** |
| 7 | **Kareem Sherif** |

---

## License

This project is licensed under the [MIT License](LICENSE).
