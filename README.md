# Ordinary Least Squares (OLS) Regression Workbench

A matrix-based Simple Linear Regression solver powered by the **Normal Equations** and paired with two interactive **Streamlit** web interfaces: an interactive Plotly workbench (`app.py`) and a standalone **Matplotlib** PNG chart gallery (`app_matplotlib.py`) that places generated charts in a dedicated section for each example.

## Project Structure

| File | Purpose |
| :---- | :---- |
| `regression_model.py` | Core `Lest_Square_Regression` class (also aliased as `LeastSquaresRegression`) implementing the Normal Equations, orthogonal projection, accuracy metrics, prediction, and formatted summaries. |
| `app.py` | Interactive Streamlit \+ Plotly web workbench with live data editing, CSV uploads, interactive hoverable plots, LaTeX matrix rendering, and CSV export. |
| `app_matplotlib.py` | Standalone Streamlit \+ Matplotlib chart gallery that generates high-resolution PNG images (Regression Fit and Residual Diagnostics) in a separate section for every example run, with per-chart PNG downloads and optional disk saving. |
| `requirements.txt` | Core Python dependencies for `regression_model.py` and `app.py` (install `matplotlib` additionally to run `app_matplotlib.py`). |
| `README.md` | Complete technical documentation for the mathematical model, Python module, and both interactive applications. |

## Mathematical Formulation

Given $n$ paired observations $\{(x_1, b_1), (x_2, b_2), \dots, (x_n, b_n)\}$, the linear model $\hat{y}={x}_{0}+{x}_{1}x$ is written in matrix form as:
$$A = \begin{bmatrix} 1 & x_1 \\ 1 & x_2 \\ \vdots & \vdots \\ 1 & x_n \end{bmatrix}, \quad \hat{x} = \begin{bmatrix} x_0 \\ x_1 \end{bmatrix}, \quad b = \begin{bmatrix} b_1 \\ b_2 \\ \vdots \\ b_n \end{bmatrix}$$

### 1\. Normal Equations

To minimize the sum of squared residuals $\|b - A\hat{x}\|_2^2$, the optimal parameter vector $\hat{x}$ solves:

$$({A}^{T}A)\hat{x}={A}^{T}b$$

When $\det ({A}^{T}A)\ne 0$, the design matrix $A$ has full column rank and the system admits a unique solution $\hat{x}=({A}^{T}A{)}^{-1}{A}^{T}b$, where ${x}_{0}$ is the intercept (offset) and ${x}_{1}$ is the slope (scale factor / Ground Sample Distance).

### 2\. Orthogonal Projection & Residual Verification

- **Projected Vector:** $p=\hat{b}=A\hat{x}$ lies in the column space $C(A)$.  
- **Residual Vector:** $e=b-p$ lies in the left nullspace $N({A}^{T})$.  
- **Orthogonality Check:** ${A}^{T}e=0$ (verified numerically to $1{0}^{-10}$ precision).

### 3\. Quantitative Accuracy Metrics

| Metric | Formula | Interpretation |
| :---- | :---- | :---- |
| **SSE** | $\sum\limits_{i=1}^{n}{e}_{i}^{2}$ | Total squared error across all observations. |
| **MSE** | $\frac{1}{n}\text{SSE}$ | Average squared residual error. |
| **RMSE** | $\sqrt{\text{MSE}}$ | Typical prediction error in the original units of $y$. |
| **${R}^{2}$** | $1 - \frac{\text{SSE}}{\sum_{i=1}^{n}(b_i - \bar{b})^2}$ | Proportion of variance in $y$ explained by the linear model. |

## Core Module Reference (`regression_model.py`)

### Class: `Lest_Square_Regression` (Alias: `LeastSquaresRegression`)

| Method | Signature | Description |
| :---- | :---- | :---- |
| `__init__` | `(x_data, y_data)` | Validates equal lengths, finite numeric values, and at least 2 points, then builds the $n\times 2$ design matrix $A$. |
| `fit` | `()` | Computes ${A}^{T}A$, $\det ({A}^{T}A)$, ${A}^{T}b$, solves for $\hat{x}$, checks for singular matrices, and evaluates $p$, $e$, SSE, MSE, RMSE, and ${R}^{2}$. Returns `x_hat`. |
| `predict` | `(new_x)` | Accepts a single float or a 1D sequence of $x$ values and returns predicted $\hat{y}$ values as a NumPy array. |
| `get_results` | `()` | Returns a structured dictionary of all matrices, vectors, and scalar metrics for programmatic or UI use. |
| `format_summary` | `(y_unit="m", decimals=1)` | Returns the complete 4-section report as a formatted string. |
| `summary` | `(y_unit="m", decimals=1)` | Prints `format_summary()` to standard output. |

### Worked Numerical Example (Default Dataset)

The script includes a built-in calibration example mapping pixel displacement ($\times 100\text{ px}$) to GPS distance ($\text{m}$):

- `pixel_displacement = [1, 2, 3, 4, 5]`  
- `gps_distance = [71, 134, 190, 253, 312]`

Running `python regression_model.py` produces:

- **Determinant:** $\det ({A}^{T}A)=50.0\ne 0$ (Full Rank)  
- **Calibration Equation:** $\hat{y}=11.7+60.1x$  
- **Accuracy Metrics:** $\text{SSE} = 9.90\text{ m}^2$, $\text{MSE} = 1.98\text{ m}^2$, $\text{RMSE} = 1.41\text{ m}$, ${R}^{2}=0.9997$ ($99.97\%$)
- **Extrapolation at $x=6$ ($600\text{ px}$):** $\hat{y} = 372.3\text{ m}$

## Interactive Web Interface (`app.py`)

A responsive Streamlit \+ Plotly workbench tailored to linear algebra and regression analysis.

### Key Features

- **Three Data Input Modes:** Interactive spreadsheet-style table (`st.data_editor`), manual comma/space-separated lists, or CSV file upload.  
- **Live Calibration & Extrapolation:** Enter one or more custom `x` values to compute predictions immediately and highlight them on the regression plot.  
- **Interactive Visualizations:** Hoverable Plotly regression scatter plot with best-fit line, vertical residual drop-lines, and a dedicated residual bar chart.  
- **Rendered LaTeX Matrices:** Displays $A$, ${A}^{T}A$, ${A}^{T}b$, $\det ({A}^{T}A)$, $\hat{x}$, $p$, $e$, and the orthogonality check ${A}^{T}e=0$ with adjustable decimal precision.  
- **Export & Text Report:** Download the point-by-point residuals breakdown as a `.csv` file or copy the console-style text summary.

## Standalone Matplotlib Chart Gallery (`app_matplotlib.py`)

A separate Streamlit application built with **Matplotlib** for generating static, publication-ready PNG chart images organized into an individual section for every example you run.

### Key Features

- **Per-Example Dedicated Sections:** Every submitted dataset is stored in session history and rendered inside its own bordered card with its title, fitted LaTeX equation, key metrics (${R}^{2}$, RMSE, SSE, $\det ({A}^{T}A)$), and optional prediction table.  
- **Two High-Resolution Matplotlib PNGs per Example (160 DPI):**  
  - **Regression Fit Chart:** Observed data points, best-fit line, vertical residual drop-lines, equation/${R}^{2}$ callout box, and highlighted extrapolation points.  
  - **Residual Diagnostics Chart:** Bar chart of ${e}_{i}={b}_{i}-{p}_{i}$ with value annotations, zero reference line, and shaded $\pm\text{RMSE}$ band.  
- **Flexible Input & Export:** Supports Interactive Table, Manual List, and CSV Upload; includes one-click PNG download buttons for every chart, individual section removal, and an optional toggle to save PNG files directly to `./generated_charts/`.  
- **Reusable Programmatic API:** Exposes `generate_example_charts(...)` and `build_example_record(...)` so Matplotlib PNG generation can also be called directly from Python scripts.

## Installation & Setup

### Prerequisites

- Python 3.9 or higher  
- `pip` package manager

### Install Dependencies

Install the core dependencies from `requirements.txt`:

```sh
pip install -r requirements.txt
```

If you plan to run the standalone Matplotlib chart gallery (`app_matplotlib.py`), also install `matplotlib`:

```sh
pip install matplotlib
```

## How to Run

### 1\. Run the Interactive Plotly Workbench

```sh
streamlit run app.py
```

### 2\. Run the Standalone Matplotlib Chart Gallery

```sh
streamlit run app_matplotlib.py
```

### 3\. Run the Command-Line Numerical Example

```sh
python regression_model.py
```

Each Streamlit command starts a local server and opens the interface automatically in your browser (typically at `http://localhost:8501`).