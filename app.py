"""
Unified Interactive Streamlit Workbench for Ordinary Least Squares (OLS) Regression.

Imports the pure NumPy core solver from `core.regression_model` and publication-grade
scientific visualizations from `ui.visualizations`.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import streamlit as st

from core.regression_model import LeastSquaresRegression
from ui.report_generator import generate_ieee_pdf_report, generate_qr_code_png
from ui.visual_theater import (
    animate_orthogonal_projection_3d,
    animate_squared_errors,
    plot_pythagorean_and_projector,
)
from ui.visualizations import (
    export_ieee_figures,
    format_equation_latex,
    plot_3d_hyperplane,
    plot_column_space_projection,
    plot_main_fit,
    plot_residuals,
)

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"
CORE_FILE = ROOT_DIR / "core" / "regression_model.py"
MANIM_SCRIPT = ROOT_DIR / "animations" / "ols_projection_manim.py"
BENCHMARK_MP4 = OUTPUTS_DIR / "satellite_projection.mp4"
CUSTOM_MP4 = OUTPUTS_DIR / "custom_projection.mp4"

PLOTLY_CONFIG = {
    "responsive": True,
    "displayModeBar": "hover",
    "scrollZoom": False,
}

BENCHMARK_CATALOG: Dict[str, Dict[str, object]] = {
    "Satellite GCP Georeferencing (Primary Report Benchmark, m=5)": {
        "csv_path": DATA_DIR / "satellite_gcp_calibration.csv",
        "default_features": ["Pixel_Displacement_x100px"],
        "default_target": "GPS_Ground_Distance_m",
        "y_unit": "m",
        "default_pred": {"Pixel_Displacement_x100px": 6.0},
    },
    "Urban Property Valuation (Multi-Feature Benchmark, m=8, k=2)": {
        "csv_path": DATA_DIR / "urban_property_calibration.csv",
        "default_features": ["Area_m2", "Metro_Distance_km"],
        "default_target": "Price_kUSD",
        "y_unit": "kUSD",
        "default_pred": {"Area_m2": 180.0, "Metro_Distance_km": 1.4},
    },
}


def _inject_custom_css() -> None:
    """Inject Clean Light Scientific Theme metric cards, bold tab headers, and responsive mobile rules."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
        }
        [data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            padding: 14px 18px;
            border-radius: 10px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:has(.equation-callout) {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
        }
        div[data-testid="stTabs"] div[data-baseweb="tab-list"] {
            background-color: #F1F5F9;
            padding: 6px;
            border-radius: 12px;
            border: 1px solid #CBD5E1;
            gap: 6px;
            overflow-x: auto;
            flex-wrap: nowrap;
            scrollbar-width: none;
        }
        div[data-testid="stTabs"] div[data-baseweb="tab-list"]::-webkit-scrollbar {
            display: none;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] {
            border-right: 1px solid #CBD5E1;
            border-radius: 8px;
            padding: 8px 16px;
            font-weight: 600;
            color: #334155;
            white-space: nowrap;
            flex-shrink: 0;
            transition: background-color 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"]:last-child {
            border-right: none;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"] p {
            font-weight: 600 !important;
            font-size: 15px !important;
            color: inherit !important;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"]:hover {
            background-color: #E2E8F0;
            color: #0F172A;
        }
        div[data-testid="stTabs"] button[data-baseweb="tab"][aria-selected="true"] {
            background-color: #FFFFFF !important;
            color: #2563EB !important;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12);
            border: 1px solid #BFDBFE !important;
        }
        div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
        div[data-testid="stTabs"] div[data-baseweb="tab-border"] {
            display: none !important;
        }
        .katex-display {
            overflow-x: auto;
            overflow-y: hidden;
            padding: 0.25rem 0;
            -webkit-overflow-scrolling: touch;
        }
        @media (max-width: 768px) {
            .block-container {
                padding: 1rem 0.85rem 2.25rem;
            }
            h1 {
                font-size: 1.45rem !important;
                line-height: 1.3 !important;
            }
            h2, h3 {
                font-size: 1.15rem !important;
            }
            [data-testid="stMetric"] {
                padding: 10px 14px;
            }
            [data-testid="stMetricValue"] {
                font-size: 1.25rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _escape_latex_text(text: str) -> str:
    """Escape special characters so arbitrary column names or units render safely inside KaTeX \\text{...}."""
    cleaned = text.replace("\\", "")
    for ch, esc in (("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"), ("$", "")):
        cleaned = cleaned.replace(ch, esc)
    return cleaned


def array_to_latex(arr: np.ndarray, decimals: int = 2) -> str:
    """Format a 1D or 2D NumPy array as a LaTeX bmatrix."""
    arr = np.asarray(arr, dtype=float)
    fmt = f"{{:.{decimals}f}}"
    if arr.ndim == 1:
        rows = " \\\\ ".join(fmt.format(v) for v in arr)
        return rf"\begin{{bmatrix}} {rows} \end{{bmatrix}}"
    body = " \\\\ ".join(" & ".join(fmt.format(v) for v in row) for row in arr)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def matrix_to_truncated_latex(
    mat: np.ndarray,
    decimals: int = 2,
    max_full_rows: int = 12,
    head_rows: int = 6,
    tail_rows: int = 2,
) -> str:
    """Render a full 2D bmatrix when m <= max_full_rows, or head/vdots/tail rows when m > max_full_rows."""
    mat = np.asarray(mat, dtype=float)
    m, n = mat.shape
    if m <= max_full_rows:
        return array_to_latex(mat, decimals)
    fmt = f"{{:.{decimals}f}}"
    head = [" & ".join(fmt.format(v) for v in row) for row in mat[:head_rows]]
    dots = [" & ".join([r"\vdots"] * n)]
    tail = [" & ".join(fmt.format(v) for v in row) for row in mat[-tail_rows:]]
    body = " \\\\ ".join(head + dots + tail)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def vector_to_truncated_latex(
    vec: np.ndarray,
    decimals: int = 2,
    max_full_len: int = 12,
    head_len: int = 5,
    tail_len: int = 2,
) -> str:
    """Render a full 1D column vector when m <= max_full_len, or head/vdots/tail entries when larger."""
    vec = np.asarray(vec, dtype=float).ravel()
    if vec.size <= max_full_len:
        return array_to_latex(vec, decimals)
    fmt = f"{{:.{decimals}f}}"
    entries = [fmt.format(v) for v in vec[:head_len]] + [r"\vdots"] + [fmt.format(v) for v in vec[-tail_len:]]
    body = " \\\\ ".join(entries)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def projection_submatrix_to_latex(P_mat: np.ndarray, m_total: int, decimals: int = 3) -> str:
    """Render full P when m <= 8, or top-left 6x6 submatrix bordered with ellipses when m > 8."""
    if m_total <= 8:
        return array_to_latex(P_mat, decimals)
    sub = np.asarray(P_mat[:6, :6], dtype=float)
    fmt = f"{{:.{decimals}f}}"
    rows = [" & ".join([fmt.format(v) for v in row] + [r"\cdots"]) for row in sub]
    rows.append(" & ".join([r"\vdots"] * 6 + [r"\ddots"]))
    body = " \\\\ ".join(rows)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def _format_linear_row_lhs(row: np.ndarray, add_intercept: bool, decimals: int) -> str:
    """Format a single row of A*x as an explicit linear combination in x_0, x_1, ..."""
    terms: List[str] = []
    start_param = 0 if add_intercept else 1
    for j, coeff in enumerate(row):
        p_idx = start_param + j
        var = f"x_{{{p_idx}}}"
        if j == 0 and add_intercept and np.isclose(coeff, 1.0):
            terms.append(var)
        elif not terms:
            terms.append(rf"{coeff:.{decimals}f}\,{var}")
        else:
            sign = "+" if coeff >= 0 else "-"
            terms.append(rf"{sign} {abs(coeff):.{decimals}f}\,{var}")
    return " ".join(terms)


def _render_derivation_tab(
    model: LeastSquaresRegression,
    feature_cols: List[str],
    target_col: str,
    y_unit: str,
    decimals: int,
) -> None:
    """Render the complete 5-step textbook Linear Algebra derivation for any dataset size (m x n)."""
    m_rows, n_params = model.A.shape
    k_feats = model.X_raw.shape[1]
    unit_tex = rf"\;\text{{{_escape_latex_text(y_unit)}}}" if y_unit else ""
    unit_sq_tex = rf"\;\text{{{_escape_latex_text(y_unit)}}}^2" if y_unit else ""

    # -------------------------------------------------------------------------
    # STEP 1: Overdetermined Linear System (Ax = b) & Inconsistency Proof
    # -------------------------------------------------------------------------
    st.subheader(r"Step 1 — Overdetermined Linear System ($Ax = b$) & Inconsistency Proof")
    if model.add_intercept:
        if k_feats == 1:
            sym_eq = r"\hat{y}(x) = x_0 + x_1\,x"
        else:
            sym_terms = " + ".join(rf"x_{{{j}}}\,f_{{{j}}}" for j in range(1, k_feats + 1))
            sym_eq = rf"\hat{{y}}(\mathbf{{f}}) = x_0 + {sym_terms}"
    else:
        if k_feats == 1:
            sym_eq = r"\hat{y}(x) = x_1\,x"
        else:
            sym_terms = " + ".join(rf"x_{{{j}}}\,f_{{{j}}}" for j in range(1, k_feats + 1))
            sym_eq = rf"\hat{{y}}(\mathbf{{f}}) = {sym_terms}"

    st.markdown("**Symbolic Model & Fitted Least-Squares Equation:**")
    st.latex(rf"{sym_eq} \quad \Longrightarrow \quad {format_equation_latex(model, decimals=decimals)}")

    num_preview_eqs = min(5, m_rows)
    eq_lines: List[str] = []
    for i in range(num_preview_eqs):
        lhs = _format_linear_row_lhs(model.A[i], model.add_intercept, decimals)
        eq_lines.append(rf"\text{{Row {i + 1}:}}\quad {lhs} &= {model.b[i]:.{decimals}f}")
    if m_rows > 5:
        eq_lines.append(r"\vdots \qquad\qquad &\;\;\vdots")
        lhs_last = _format_linear_row_lhs(model.A[-1], model.add_intercept, decimals)
        eq_lines.append(rf"\text{{Row {m_rows}:}}\quad {lhs_last} &= {model.b[-1]:.{decimals}f}")

    st.markdown(
        f"**Explicit Linear Equations from Rows of $Ax = b$ "
        f"({m_rows} equations in {n_params} unknowns, $m {'=' if m_rows == n_params else '>'} n$):**"
    )
    st.latex(r"\begin{aligned} " + r" \\ ".join(eq_lines) + r" \end{aligned}")

    # Pairwise slope non-collinearity proof (k = 1) or augmented-rank inconsistency check (k >= 2)
    if k_feats == 1 and m_rows >= 3:
        st.markdown(r"**Mathematical Inconsistency Proof ($b \notin \text{Col}(A)$ via Consecutive Pairwise Slopes):**")
        n_pts = min(4, m_rows)
        x_pts = model.X_raw[:n_pts, 0]
        b_pts = model.b[:n_pts]
        slope_lines: List[str] = []
        slope_vals: List[float] = []
        duplicate_conflict = False

        for i in range(n_pts - 1):
            dx = float(x_pts[i + 1] - x_pts[i])
            db = float(b_pts[i + 1] - b_pts[i])
            if np.isclose(dx, 0.0):
                if not np.isclose(db, 0.0):
                    duplicate_conflict = True
                    slope_lines.append(
                        rf"x_{{{i + 2}}} = x_{{{i + 1}}} = {x_pts[i]:.{decimals}f},\;\; "
                        rf"b_{{{i + 2}}} = {b_pts[i + 1]:.{decimals}f} \neq b_{{{i + 1}}} = {b_pts[i]:.{decimals}f}"
                    )
            else:
                s_val = db / dx
                slope_vals.append(s_val)
                slope_lines.append(
                    rf"s_{{{i + 1},{i + 2}}} = \frac{{b_{{{i + 2}}} - b_{{{i + 1}}}}}{{x_{{{i + 2}}} - x_{{{i + 1}}}}} "
                    rf"= \frac{{{b_pts[i + 1]:.{decimals}f} - ({b_pts[i]:.{decimals}f})}}"
                    rf"{{{x_pts[i + 1]:.{decimals}f} - ({x_pts[i]:.{decimals}f})}} = {s_val:.{decimals + 2}f}"
                )

        st.latex(r"\begin{aligned} " + r" \\ ".join(slope_lines) + r" \end{aligned}")
        if duplicate_conflict or (len(slope_vals) >= 2 and not np.allclose(slope_vals, slope_vals[0], atol=1e-9)):
            st.latex(
                r"\text{Consecutive slopes are not equal} \implies \text{observations are non-collinear} "
                r"\implies b \notin \text{Col}(A)\;\;(\text{no exact solution to } Ax = b)."
            )
        elif model.sse > 1e-10:
            st.latex(
                rf"\|b - A\hat{{x}}\|_2^2 = {model.sse:.4f} > 0 \implies b \notin \text{{Col}}(A)"
                r"\;\;(\text{inconsistent overdetermined system})."
            )
        else:
            st.latex(r"\text{All observations are strictly collinear} \implies b \in \text{Col}(A)\;\;(e = \mathbf{0}).")
    else:
        aug_rank = int(np.linalg.matrix_rank(np.column_stack((model.A, model.b))))
        if aug_rank > model.rank_A or model.sse > 1e-10:
            st.latex(
                rf"\text{{rank}}(A) = {model.rank_A} < \text{{rank}}([A \mid b]) = {aug_rank} "
                rf"\implies b \notin \text{{Col}}(A)\;\;(\text{{inconsistent overdetermined system }} Ax = b)."
            )
        else:
            st.latex(rf"\text{{rank}}(A) = \text{{rank}}([A \mid b]) = {model.rank_A} \implies b \in \text{{Col}}(A).")

    st.markdown(
        f"**Matrix Formulation $A \\in \\mathbb{{R}}^{{{m_rows} \\times {n_params}}}$ and "
        f"$b \\in \\mathbb{{R}}^{{{m_rows}}}$**"
        + (" *(showing first 6 and last 2 rows)*:" if m_rows > 12 else ":")
    )
    st.latex(
        rf"A = {matrix_to_truncated_latex(model.A, decimals)}, \qquad "
        rf"b = {vector_to_truncated_latex(model.b, decimals)}"
    )

    st.divider()

    # -------------------------------------------------------------------------
    # STEP 2: Summation Terms & Construction of Normal Equations
    # -------------------------------------------------------------------------
    st.subheader(r"Step 2 — Summation Terms & Construction of Normal Equations ($(A^T A)\hat{x} = A^T b$)")
    st.markdown("**Algebraic Summation Building Blocks Across All $m$ Observations:**")

    sum_b = float(np.sum(model.b))
    sum_x = np.sum(model.X_raw, axis=0)
    sum_x2 = np.sum(model.X_raw ** 2, axis=0)
    sum_xb = model.X_raw.T @ model.b

    sum_eq_rows: List[str] = [
        rf"m = \sum_{{i=1}}^{{{m_rows}}} 1 &= {m_rows}, \qquad "
        rf"\sum_{{i=1}}^{{{m_rows}}} b_i = {sum_b:.{decimals}f}"
    ]
    for j in range(k_feats):
        idx_lbl = f"i,{j + 1}" if k_feats > 1 else "i"
        fname_tex = _escape_latex_text(feature_cols[j])
        sum_eq_rows.append(
            rf"\text{{Feature }} {j + 1}\;(\text{{{fname_tex}}}):\quad "
            rf"\sum_{{i=1}}^{{{m_rows}}} x_{{{idx_lbl}}} &= {sum_x[j]:.{decimals}f}, \quad "
            rf"\sum_{{i=1}}^{{{m_rows}}} x_{{{idx_lbl}}}^2 = {sum_x2[j]:.{decimals}f}, \quad "
            rf"\sum_{{i=1}}^{{{m_rows}}} x_{{{idx_lbl}}}\,b_i = {sum_xb[j]:.{decimals}f}"
        )

    if 2 <= k_feats <= 5:
        cross_parts: List[str] = []
        for j1 in range(k_feats):
            for j2 in range(j1 + 1, k_feats):
                cross_val = float(model.X_raw[:, j1] @ model.X_raw[:, j2])
                cross_parts.append(
                    rf"\sum_{{i=1}}^{{{m_rows}}} x_{{i,{j1 + 1}}} x_{{i,{j2 + 1}}} = {cross_val:.{decimals}f}"
                )
        if cross_parts:
            sum_eq_rows.append(r"\text{Cross-Feature Sums:}\quad &" + r", \quad ".join(cross_parts))

    st.latex(r"\begin{aligned} " + r" \\ ".join(sum_eq_rows) + r" \end{aligned}")

    st.markdown("**Populating $(A^T A)$ and $(A^T b)$ from the Summations:**")
    if model.add_intercept and k_feats == 1:
        sym_ata = r"\begin{bmatrix} m & \sum x_i \\ \sum x_i & \sum x_i^2 \end{bmatrix}"
        sym_atb = r"\begin{bmatrix} \sum b_i \\ \sum x_i b_i \end{bmatrix}"
        st.latex(
            rf"A^T A = {sym_ata} = {array_to_latex(model.ATA, decimals)}, \qquad "
            rf"A^T b = {sym_atb} = {array_to_latex(model.ATb, decimals)}"
        )
    elif model.add_intercept and k_feats <= 4:
        ata_sym_rows: List[str] = []
        row0 = ["m"] + [rf"\sum x_{{i,{j + 1}}}" for j in range(k_feats)]
        ata_sym_rows.append(" & ".join(row0))
        for j1 in range(k_feats):
            r_cells = [rf"\sum x_{{i,{j1 + 1}}}"]
            for j2 in range(k_feats):
                if j1 == j2:
                    r_cells.append(rf"\sum x_{{i,{j1 + 1}}}^2")
                else:
                    r_cells.append(rf"\sum x_{{i,{j1 + 1}}}x_{{i,{j2 + 1}}}")
            ata_sym_rows.append(" & ".join(r_cells))
        sym_ata = rf"\begin{{bmatrix}} {' \\\\ '.join(ata_sym_rows)} \end{{bmatrix}}"
        atb_sym_rows = [r"\sum b_i"] + [rf"\sum x_{{i,{j + 1}}} b_i" for j in range(k_feats)]
        sym_atb = rf"\begin{{bmatrix}} {' \\\\ '.join(atb_sym_rows)} \end{{bmatrix}}"
        st.latex(
            rf"A^T A = {sym_ata} = {array_to_latex(model.ATA, decimals)}, \qquad "
            rf"A^T b = {sym_atb} = {array_to_latex(model.ATb, decimals)}"
        )
    else:
        st.latex(
            rf"(A^T A)_{{rs}} = \mathbf{{a}}_r^T \mathbf{{a}}_s \implies A^T A = {array_to_latex(model.ATA, decimals)}, "
            rf"\qquad (A^T b)_r = \mathbf{{a}}_r^T b \implies A^T b = {array_to_latex(model.ATb, decimals)}"
        )

    start_idx = 0 if model.add_intercept else 1
    xhat_sym = rf"\begin{{bmatrix}} {' \\\\ '.join(f'\\hat{{x}}_{{{start_idx + j}}}' for j in range(n_params))} \end{{bmatrix}}"
    st.markdown(r"**Assembled Normal Equations System $(A^T A)\hat{x} = A^T b$:**")
    st.latex(rf"{array_to_latex(model.ATA, decimals)} {xhat_sym} = {array_to_latex(model.ATb, decimals)}")

    st.divider()

    # -------------------------------------------------------------------------
    # STEP 3: Invertibility Proof, Determinant, (A^T A)^{-1}, and x_hat
    # -------------------------------------------------------------------------
    st.subheader(r"Step 3 — Invertibility Proof, Matrix Inverse $(A^T A)^{-1}$, and $\hat{x}$ Multiplication")

    if n_params == 2:
        a11, a12 = float(model.ATA[0, 0]), float(model.ATA[0, 1])
        a21, a22 = float(model.ATA[1, 0]), float(model.ATA[1, 1])
        prod_main = a11 * a22
        prod_off = a12 * a21
        st.markdown("**Explicit $2 \\times 2$ Determinant & Full-Rank Verification:**")
        st.latex(
            rf"\det(A^T A) = (a_{{11}})(a_{{22}}) - (a_{{12}})(a_{{21}}) "
            rf"= ({a11:.{decimals}f})({a22:.{decimals}f}) - ({a12:.{decimals}f})({a21:.{decimals}f}) "
            rf"= {prod_main:.{decimals}f} - ({prod_off:.{decimals}f}) = {model.det_ATA:.{decimals}f} \neq 0 "
            rf"\implies \text{{rank}}(A) = {model.rank_A}"
        )

        adj_mat = np.array([[a22, -a12], [-a21, a11]], dtype=float)
        inv_dec = max(decimals, 4)
        st.markdown("**Closed-Form Adjugate Matrix Inverse $(A^T A)^{-1}$:**")
        st.latex(
            r"(A^T A)^{-1} = \frac{1}{\det(A^T A)} \begin{bmatrix} a_{22} & -a_{12} \\ -a_{21} & a_{11} \end{bmatrix} "
            rf"= \frac{{1}}{{{model.det_ATA:.{decimals}f}}} {array_to_latex(adj_mat, decimals)} "
            rf"= {array_to_latex(model.ATA_inv, inv_dec)}"
        )

        c11, c12 = float(model.ATA_inv[0, 0]), float(model.ATA_inv[0, 1])
        c21, c22 = float(model.ATA_inv[1, 0]), float(model.ATA_inv[1, 1])
        d1, d2 = float(model.ATb[0]), float(model.ATb[1])
        st.markdown(r"**Row-by-Column Dot-Product Multiplication $\hat{x} = (A^T A)^{-1} A^T b$:**")
        st.latex(
            rf"\hat{{x}} = {array_to_latex(model.ATA_inv, inv_dec)} {array_to_latex(model.ATb, decimals)} "
            rf"= \begin{{bmatrix}} ({c11:.{inv_dec}f})({d1:.{decimals}f}) + ({c12:.{inv_dec}f})({d2:.{decimals}f}) \\ "
            rf"({c21:.{inv_dec}f})({d1:.{decimals}f}) + ({c22:.{inv_dec}f})({d2:.{decimals}f}) \end{{bmatrix}} "
            rf"= {array_to_latex(model.x_hat, decimals)}"
        )
    else:
        inv_dec = max(decimals, 4)
        det_str = f"{model.det_ATA:.{decimals}f}" if 1e-2 <= abs(model.det_ATA) < 1e7 else f"{model.det_ATA:.4e}"
        st.markdown("**Full Column Rank & Positive-Definite Invertibility Proof:**")
        st.latex(
            rf"\text{{rank}}(A) = {model.rank_A} = n \quad \text{{and}} \quad "
            rf"\det(A^T A) = {det_str} \neq 0 \implies (A^T A)^{{-1}} \text{{ exists uniquely.}}"
        )
        st.latex(rf"(A^T A)^{{-1}} = {array_to_latex(model.ATA_inv, inv_dec)}")

        if n_params <= 5:
            dot_rows: List[str] = []
            for r in range(n_params):
                products = " + ".join(
                    f"({model.ATA_inv[r, s]:.{inv_dec}f})({model.ATb[s]:.{decimals}f})"
                    for s in range(n_params)
                )
                dot_rows.append(rf"\hat{{x}}_{{{start_idx + r}}} &= {products} = {model.x_hat[r]:.{decimals}f}")
            st.markdown(r"**Row-by-Column Dot-Product Multiplication $\hat{x} = (A^T A)^{-1} A^T b$:**")
            st.latex(r"\begin{aligned} " + r" \\ ".join(dot_rows) + r" \end{aligned}")
        else:
            st.latex(rf"\hat{{x}} = (A^T A)^{{-1}} A^T b = {array_to_latex(model.x_hat, decimals)}")

    # Parameter Estimates Table with Symbols & Physical Meanings
    param_labels: List[str] = []
    param_symbols: List[str] = []
    param_meanings: List[str] = []
    u_lbl = f" {y_unit}" if y_unit else ""

    if model.add_intercept:
        param_labels.append("Intercept (Offset)")
        param_symbols.append("x̂₀")
        param_meanings.append(f"Baseline predicted {target_col}{u_lbl} when all features X = 0")

    for j, fname in enumerate(feature_cols, start=1):
        param_labels.append(fname)
        param_symbols.append(f"x̂{j}")
        hold_clause = " (holding other features constant)" if k_feats > 1 else ""
        param_meanings.append(f"Change in predicted {target_col}{u_lbl} per +1 unit of {fname}{hold_clause}")

    param_df = pd.DataFrame(
        {
            "Parameter": param_labels,
            "Symbol": param_symbols,
            "Estimated Value": np.round(model.x_hat, decimals + 2),
            "Standard / Physical Meaning": param_meanings,
        }
    )
    st.dataframe(param_df, width="stretch", hide_index=True)

    st.divider()

    # -------------------------------------------------------------------------
    # STEP 4: Orthogonal Projection (p = A x_hat), P, and Residual Vector (e)
    # -------------------------------------------------------------------------
    st.subheader(r"Step 4 — Orthogonal Projection ($p = A\hat{x}$), Projection Matrix ($P$), and Residual Vector ($e = b - p$)")

    # Explicit sample calculation for Observation 1
    p1_terms = " + ".join(
        f"({model.A[0, j]:.{decimals}f})({model.x_hat[j]:.{decimals}f})" for j in range(n_params)
    )
    st.markdown("**Sample Element-Wise Computation (Observation $i = 1$):**")
    st.latex(
        rf"p_1 = (A\hat{{x}})_1 = {p1_terms} = {model.b_hat[0]:.{decimals}f}{unit_tex}, \qquad "
        rf"e_1 = b_1 - p_1 = {model.b[0]:.{decimals}f} - ({model.b_hat[0]:.{decimals}f}) = {model.error[0]:.{decimals}f}{unit_tex}"
    )

    if m_rows <= 12:
        st.markdown(f"**Complete Observation, Projection, and Residual Vectors ($m = {m_rows}$):**")
    else:
        st.markdown(
            f"**Observation, Projection, and Residual Vectors ($m = {m_rows}$, showing first 5 and last 2 entries):**"
        )

    st.latex(
        rf"b = {vector_to_truncated_latex(model.b, decimals)}, \qquad "
        rf"p = A\hat{{x}} = {vector_to_truncated_latex(model.b_hat, decimals)}, \qquad "
        rf"e = b - p = {vector_to_truncated_latex(model.error, decimals)}"
    )
    if m_rows > 12:
        st.caption(
            f"All {m_rows} rows of b, p = A x̂, e = b − p, and e² are available for inspection and CSV download "
            "in Tab 5 ('5. Data & IEEE Report Export')."
        )

    # Projection Matrix P = A (A^T A)^{-1} A^T and numerical verification of symmetry & idempotence
    P_full = model.P if model.P is not None else (
        model.A @ model.ATA_inv @ model.A.T if m_rows <= 1500 else None
    )
    P_display_block = P_full if P_full is not None else (model.A[:6] @ model.ATA_inv @ model.A[:6].T)

    if m_rows <= 8:
        st.markdown(rf"**Orthogonal Projection Matrix $P = A(A^T A)^{{-1}} A^T \in \mathbb{{R}}^{{{m_rows} \times {m_rows}}}$:**")
    else:
        st.markdown(
            rf"**Orthogonal Projection Matrix $P = A(A^T A)^{{-1}} A^T \in \mathbb{{R}}^{{{m_rows} \times {m_rows}}}$ "
            r"*(top-left $6 \times 6$ principal submatrix)*:**"
        )
    st.latex(rf"P = {projection_submatrix_to_latex(P_display_block, m_rows, max(decimals, 3))}")

    if P_full is not None:
        sym_err = float(np.max(np.abs(P_full.T - P_full)))
        idem_err = float(np.max(np.abs(P_full @ P_full - P_full)))
        trace_P = float(np.trace(P_full))
        st.markdown("**Numerical Verification of Projection Operator Axioms:**")
        st.latex(
            rf"\begin{{aligned}} "
            rf"\text{{1. Symmetry }}(P^T = P): &\quad \|P^T - P\|_\infty = {sym_err:.3e} \approx 0 \\ "
            rf"\text{{2. Idempotence }}(P^2 = P): &\quad \|P^2 - P\|_\infty = {idem_err:.3e} \approx 0 \\ "
            rf"\text{{3. Subspace Dimension}}: &\quad \text{{tr}}(P) = {trace_P:.4f} = \text{{rank}}(A) = {model.rank_A} "
            rf"\end{{aligned}}"
        )
    else:
        sym_err = float(np.max(np.abs(P_display_block.T - P_display_block)))
        proj_idem_err = float(np.max(np.abs(model.A @ (model.ATA_inv @ (model.A.T @ model.b_hat)) - model.b_hat)))
        st.latex(
            rf"\|P_{{1:6,1:6}}^T - P_{{1:6,1:6}}\|_\infty = {sym_err:.3e} \approx 0, \qquad "
            rf"\|P(Pb) - Pb\|_\infty = {proj_idem_err:.3e} \approx 0"
        )

    st.divider()

    # -------------------------------------------------------------------------
    # STEP 5: Rigorous Orthogonality Proof (A^T e = 0) & Goodness-of-Fit Metrics
    # -------------------------------------------------------------------------
    st.subheader(r"Step 5 — Rigorous Orthogonality Proof ($A^T e = \mathbf{0}$) & Step-by-Step Goodness-of-Fit")
    st.markdown(r"**Column-by-Column Inner Product Verification ($e \in N(A^T) = \text{Col}(A)^\perp$):**")

    orth_lines: List[str] = []
    col_cursor = 0
    if model.add_intercept:
        val0 = float(model.ATe[0])
        orth_lines.append(
            rf"\text{{Column 1 (Intercept }}\mathbf{{1}}\text{{):}}\quad "
            rf"\mathbf{{a}}_1^T e = \sum_{{i=1}}^{{{m_rows}}} (1)\,e_i = {val0:.3e} \approx 0"
        )
        col_cursor = 1

    for j, fname in enumerate(feature_cols):
        ate_val = float(model.ATe[col_cursor + j])
        idx_lbl = f"i,{j + 1}" if k_feats > 1 else "i"
        fname_tex = _escape_latex_text(fname)
        orth_lines.append(
            rf"\text{{Column {col_cursor + j + 1} ({fname_tex}):}}\quad "
            rf"\mathbf{{a}}_{{{col_cursor + j + 1}}}^T e = \sum_{{i=1}}^{{{m_rows}}} x_{{{idx_lbl}}}\,e_i = {ate_val:.3e} \approx 0"
        )

    st.latex(r"\begin{aligned} " + r" \\ ".join(orth_lines) + r" \end{aligned}")
    st.latex(
        rf"A^T e = {array_to_latex(np.round(model.ATe, 12), max(decimals, 4))} = \mathbf{{0}}, \qquad "
        rf"\|A^T e\|_\infty = {model.orthogonality_error:.3e}"
    )

    st.markdown("**Step-by-Step Quantitative Goodness-of-Fit Substitutions:**")
    b_mean = float(np.mean(model.b))
    sst = float(np.sum((model.b - b_mean) ** 2))

    if m_rows <= 6:
        sse_terms = " + ".join(f"({err:.{decimals}f})^2" for err in model.error)
    else:
        head_sq = " + ".join(f"({err:.{decimals}f})^2" for err in model.error[:3])
        sse_terms = rf"{head_sq} + \cdots + ({model.error[-1]:.{decimals}f})^2"

    r2_subst = (
        rf"1 - \frac{{{model.sse:.4f}}}{{{sst:.4f}}} = {model.r2:.6f}\;\;({model.r2 * 100:.2f}\%)"
        if not np.isclose(sst, 0.0)
        else rf"{model.r2:.4f}\;\;(\text{{constant target vector }})"
    )

    st.latex(
        rf"\begin{{aligned}} "
        rf"\text{{SSE}} &= \|e\|_2^2 = \sum_{{i=1}}^{{{m_rows}}} e_i^2 = {sse_terms} = {model.sse:.4f}{unit_sq_tex} \\[6pt] "
        rf"\text{{MSE}} &= \frac{{\text{{SSE}}}}{{m}} = \frac{{{model.sse:.4f}}}{{{m_rows}}} = {model.mse:.4f}{unit_sq_tex} \\[6pt] "
        rf"\text{{RMSE}} &= \sqrt{{\text{{MSE}}}} = \sqrt{{{model.mse:.4f}}} = {model.rmse:.4f}{unit_tex} \\[6pt] "
        rf"\bar{{b}} &= \frac{{1}}{{m}}\sum_{{i=1}}^{{{m_rows}}} b_i = \frac{{{sum_b:.{decimals}f}}}{{{m_rows}}} = {b_mean:.4f}{unit_tex}, "
        rf"\qquad \text{{SST}} = \sum_{{i=1}}^{{{m_rows}}} (b_i - \bar{{b}})^2 = {sst:.4f}{unit_sq_tex} \\[6pt] "
        rf"R^2 &= 1 - \frac{{\text{{SSE}}}}{{\text{{SST}}}} = {r2_subst} "
        rf"\end{{aligned}}"
    )


def load_dataset() -> Tuple[pd.DataFrame | None, List[str], str | None, str, Dict[str, float], str]:
    """Render sidebar Sections 1 & 2 and return (df, feature_cols, target_col, y_unit, default_preds, dataset_label)."""
    st.sidebar.header("1. Dataset Source")
    source_mode = st.sidebar.radio(
        "Choose Dataset Source",
        options=[
            "Upload CSV / Excel (.csv, .xlsx)",
            "Built-in Benchmark Datasets",
            "Interactive Data Editor",
        ],
        index=1,
    )

    df: pd.DataFrame | None = None
    default_feats: List[str] = []
    default_target: str | None = None
    default_unit = ""
    default_preds: Dict[str, float] = {}
    dataset_label = "Custom Dataset"

    if source_mode == "Upload CSV / Excel (.csv, .xlsx)":
        uploaded = st.sidebar.file_uploader("Upload .csv or .xlsx file", type=["csv", "xlsx"])
        if uploaded is None:
            st.info(
                "Upload a `.csv` or `.xlsx` dataset in the sidebar, or switch to "
                "**Built-in Benchmark Datasets** to inspect the report benchmarks."
            )
            return None, [], None, "", {}, ""
        try:
            dataset_label = uploaded.name
            if uploaded.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded)
            else:
                df = pd.read_excel(uploaded)
        except Exception as exc:
            st.error(f"Failed to read uploaded file: {exc}")
            return None, [], None, "", {}, ""

    elif source_mode == "Built-in Benchmark Datasets":
        preset_name = st.sidebar.selectbox("Select Benchmark Dataset", list(BENCHMARK_CATALOG.keys()))
        preset = BENCHMARK_CATALOG[preset_name]
        df = pd.read_csv(preset["csv_path"])
        default_feats = list(preset["default_features"])
        default_target = str(preset["default_target"])
        default_unit = str(preset["y_unit"])
        default_preds = dict(preset["default_pred"])
        dataset_label = preset_name.split(" (")[0]

    else:
        st.sidebar.caption("Edit cells, add rows, or delete rows directly.")
        starter = pd.read_csv(DATA_DIR / "satellite_gcp_calibration.csv")
        df = st.sidebar.data_editor(starter, num_rows="dynamic", width="stretch")
        default_unit = "m"
        default_preds = {"Pixel_Displacement_x100px": 6.0}
        dataset_label = "Interactive Data Editor"

    if df is None or df.empty:
        st.warning("Dataset is empty.")
        return None, [], None, "", {}, ""

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        st.error("Dataset must contain at least 2 numeric columns (at least 1 feature X and 1 target b).")
        return None, [], None, "", {}, ""

    st.sidebar.header("2. Variable Assignment (A & b)")
    col_sig = "|".join(numeric_cols)
    target_idx = numeric_cols.index(default_target) if (default_target in numeric_cols) else len(numeric_cols) - 1
    target_col = st.sidebar.selectbox(
        r"Target Vector $b$ ($y$)",
        options=numeric_cols,
        index=target_idx,
        key=f"target_{col_sig}",
    )

    available_features = [c for c in numeric_cols if c != target_col]
    valid_defaults = [c for c in default_feats if c in available_features] or [available_features[0]]

    feature_cols = st.sidebar.multiselect(
        r"Feature Columns $X$ ($1$ or more)",
        options=available_features,
        default=valid_defaults,
        key=f"features_{col_sig}_{target_col}",
    )

    if not feature_cols:
        st.warning("Select at least one feature column X in the sidebar.")
        return None, [], None, "", {}, ""

    return df, feature_cols, target_col, default_unit, default_preds, dataset_label


def main() -> None:
    st.set_page_config(
        page_title="Ordinary Least Squares (OLS) — Linear Algebra Workbench",
        page_icon="📐",
        layout="wide",
    )
    _inject_custom_css()

    st.title("Ordinary Least Squares (OLS) Linear Algebra Workbench")
    st.caption(
        r"Curriculum-faithful Normal Equations solver $(A^T A)\hat{x} = A^T b$, "
        r"Orthogonal Projection $p = A\hat{x} \in \text{Col}(A)$, and Residual Verification $A^T e = \mathbf{0}$."
    )

    df, feature_cols, target_col, default_unit, default_preds, dataset_label = load_dataset()
    if df is None or not feature_cols or target_col is None:
        return

    st.sidebar.header("3. Model & Display Options")
    add_intercept = st.sidebar.checkbox(r"Include Intercept ($x_0 = 1$)", value=True)
    y_unit = st.sidebar.text_input("Target Unit (e.g., m, kUSD)", value=default_unit)
    decimals = st.sidebar.slider("Decimal Precision", min_value=1, max_value=6, value=2)

    selected_cols = feature_cols + [target_col]
    cleaned_df = df[selected_cols].dropna()
    dropped_rows = len(df) - len(cleaned_df)
    if dropped_rows > 0:
        st.sidebar.info(f"Dropped {dropped_rows} row(s) containing missing values.")

    X_matrix = cleaned_df[feature_cols].to_numpy(dtype=np.float64)
    y_vector = cleaned_df[target_col].to_numpy(dtype=np.float64)

    try:
        model = LeastSquaresRegression(X_data=X_matrix, y_data=y_vector, add_intercept=add_intercept)
        model.fit()
    except ValueError as exc:
        st.error(f"Linear Algebra Solver Error: {exc}")
        return

    m_rows, n_params = model.A.shape

    st.sidebar.header("4. Predict New Observation")
    pred_inputs: List[float] = []
    for idx, fname in enumerate(feature_cols, start=1):
        fallback_val = default_preds.get(fname, round(float(cleaned_df[fname].mean()), 2))
        label = rf"$x_{{{idx}}}$ ({fname})" if len(feature_cols) > 1 else f"x ({fname})"
        val = st.sidebar.number_input(label, value=float(fallback_val), key=f"pred_{fname}")
        pred_inputs.append(val)

    pred_X_arr = np.asarray([pred_inputs], dtype=np.float64)
    pred_y_arr = model.predict(pred_X_arr)
    unit_suffix = f" {y_unit}" if y_unit else ""

    st.sidebar.header("5. IEEE Report & QR Links")
    live_app_url = st.sidebar.text_input(
        "Live Workbench URL",
        value="https://least-square-regression.streamlit.app",
    )
    video_showcase_url = st.sidebar.text_input(
        "Animation / Video Showcase URL",
        value="https://github.com/m0hvmedali/Least_Square_Regression-",
    )

    # Header Equation Banner
    with st.container(border=True):
        st.markdown('<span class="equation-callout"></span>**Fitted OLS Linear Model**', unsafe_allow_html=True)
        st.latex(format_equation_latex(model, decimals=decimals))
        if len(feature_cols) > 1:
            mapping_str = " · ".join(f"$x_{{{i + 1}}}$ = `{name}`" for i, name in enumerate(feature_cols))
            st.caption(f"Feature Mapping: {mapping_str}")

    # 5-Column KPI Strip
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(r"Dimensions ($m \times n$)", f"{m_rows} × {n_params}", f"rank(A) = {model.rank_A}")
    k2.metric(r"$R^2$ Score", f"{model.r2:.4f}", f"{model.r2 * 100:.2f}%")
    k3.metric("RMSE", f"{model.rmse:.{decimals}f}{unit_suffix}")
    k4.metric(r"$\det(A^T A)$", f"{model.det_ATA:.{decimals}f}", "Invertible")
    k5.metric(r"Predicted $\hat{y}$", f"{pred_y_arr[0]:.{decimals}f}{unit_suffix}")

    # 5 Pill-Segmented Navigation Tabs
    tab_fit, tab_proj, tab_matrices, tab_theater, tab_export = st.tabs(
        [
            "1. Fit & 3D Plane",
            "2. 3D Projection Col(A)",
            "3. Step-by-Step Derivation",
            "4. Visual Theater",
            "5. Data & IEEE Report Export",
        ]
    )

    with tab_fit:
        main_fig = plot_main_fit(
            model,
            feature_names=feature_cols,
            y_label=target_col,
            pred_X=pred_X_arr,
            pred_y=pred_y_arr,
        )
        st.plotly_chart(main_fig, width="stretch", config=PLOTLY_CONFIG)

        if len(feature_cols) == 2:
            st.subheader("3D Regression Hyperplane (2 Features)")
            fig_3d = plot_3d_hyperplane(
                model,
                feature_names=feature_cols,
                y_label=target_col,
                pred_X=pred_X_arr,
                pred_y=pred_y_arr,
            )
            if fig_3d is not None:
                st.plotly_chart(fig_3d, width="stretch", config=PLOTLY_CONFIG)

        res_fig = plot_residuals(model, y_unit=y_unit)
        st.plotly_chart(res_fig, width="stretch", config=PLOTLY_CONFIG)

    with tab_proj:
        st.markdown(r"### Geometric Subspace Decomposition: $b = p + e$ with $p \in \text{Col}(A)$ and $e \in N(A^T)$")
        st.info(
            r"When $m > n$ and $b \notin \text{Col}(A)$, the overdetermined system $Ax = b$ has no exact solution. "
            r"The Normal Equations $(A^T A)\hat{x} = A^T b$ determine the unique orthogonal projection "
            r"$p = A\hat{x} = P b \in \text{Col}(A)$ minimizing $\|b - Ax\|_2$, verified by $A^T e = \mathbf{0}$."
        )
        geom_fig = plot_column_space_projection(model)
        st.plotly_chart(geom_fig, width="stretch", config=PLOTLY_CONFIG)

        norm_b = float(np.linalg.norm(model.b))
        norm_p = float(np.linalg.norm(model.b_hat))
        norm_e = float(np.linalg.norm(model.error))

        g1, g2, g3 = st.columns(3)
        g1.metric(r"$\|b\|_2$ (Observed Vector Norm)", f"{norm_b:.{decimals}f}")
        g2.metric(r"$\|p\|_2$ (Projected Vector Norm)", f"{norm_p:.{decimals}f}")
        g3.metric(r"$\|e\|_2$ (Residual Error Norm)", f"{norm_e:.{decimals}f}", f"SSE = {model.sse:.{decimals}f}")

    with tab_matrices:
        _render_derivation_tab(
            model=model,
            feature_cols=feature_cols,
            target_col=target_col,
            y_unit=y_unit,
            decimals=decimals,
        )

    with tab_theater:
        _render_visual_theater_tab(
            model=model,
            feature_cols=feature_cols,
            target_col=target_col,
            decimals=decimals,
        )

    with tab_export:
        core_source = CORE_FILE.read_text(encoding="utf-8")
        core_lines = len(core_source.splitlines())
        fit_png, res_png = export_ieee_figures(
            model=model,
            title=f"OLS Calibration ({target_col})",
            feature_names=feature_cols,
            y_label=target_col,
            y_unit=y_unit,
            decimals=decimals,
            pred_X=pred_X_arr,
            pred_y=pred_y_arr,
        )

        st.subheader("One-Click Publication-Grade IEEE PDF Report")
        st.caption(
            "Generates a complete A4 IEEE academic report including Abstract, Overdetermined System Formulation, "
            "Normal Equations & Inverse Matrices, Orthogonal Projection Proof, 300-DPI Figures, Verbatim Core NumPy "
            "Code Appendix, Embedded QR Codes, and Formal IEEE References."
        )

        qr_video_bytes = generate_qr_code_png(video_showcase_url)
        qr_app_bytes = generate_qr_code_png(live_app_url)

        pdf_sig = (
            dataset_label,
            target_col,
            tuple(feature_cols),
            m_rows,
            round(model.sse, 6),
            decimals,
            float(pred_y_arr[0]),
            live_app_url,
            video_showcase_url,
        )

        pdf_col, qr_col1, qr_col2 = st.columns([2.2, 1.0, 1.0])
        with pdf_col:
            if st.button(
                "Generate & Download Complete IEEE PDF Report",
                type="primary",
                width="stretch",
                key="btn_generate_ieee_pdf",
            ):
                with st.spinner("Compiling A4 IEEE PDF Report with 300-DPI figures and QR codes..."):
                    st.session_state["ieee_pdf_bytes"] = generate_ieee_pdf_report(
                        model=model,
                        feature_names=feature_cols,
                        target_name=target_col,
                        fit_png=fit_png,
                        res_png=res_png,
                        core_source=core_source,
                        dataset_label=dataset_label,
                        y_unit=y_unit,
                        decimals=decimals,
                        pred_X=pred_X_arr,
                        pred_y=pred_y_arr,
                        app_url=live_app_url,
                        video_url=video_showcase_url,
                    )
                    st.session_state["ieee_pdf_sig"] = pdf_sig

            ready_pdf = (
                st.session_state.get("ieee_pdf_bytes")
                if st.session_state.get("ieee_pdf_sig") == pdf_sig
                else None
            )
            if ready_pdf:
                st.download_button(
                    label="Download IEEE_OLS_Regression_Report.pdf",
                    data=ready_pdf,
                    file_name="IEEE_OLS_Regression_Report.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                    key="dl_ieee_pdf_report",
                )
                st.success(f"IEEE PDF ready ({len(ready_pdf) / 1024:.1f} KB). Click above to save.")

        with qr_col1:
            st.image(qr_video_bytes, caption="3D Animations QR", width=135)
        with qr_col2:
            st.image(qr_app_bytes, caption="Live Workbench QR", width=135)

        st.divider()
        st.subheader("Observation-by-Observation Breakdown ($X, b, p, e, e^2$)")
        out_df = cleaned_df.copy()
        out_df["Projected ŷ (p)"] = np.round(model.b_hat, decimals)
        out_df["Residual (e = b − p)"] = np.round(model.error, decimals)
        out_df["Squared Error (e²)"] = np.round(model.error ** 2, decimals + 2)
        st.dataframe(out_df, width="stretch", hide_index=True)

        csv_bytes = out_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Breakdown Table (CSV)",
            data=csv_bytes,
            file_name="ols_regression_results.csv",
            mime="text/csv",
            key="dl_results_csv",
        )

        st.divider()
        st.subheader("300-DPI IEEE / Academic Report Figures")
        col_img1, col_img2 = st.columns(2)
        with col_img1:
            st.image(fit_png, caption="300-DPI OLS Regression Fit Figure", width="stretch")
            st.download_button(
                "Download Fit Figure (300 DPI PNG)",
                data=fit_png,
                file_name="ols_fit_300dpi.png",
                mime="image/png",
                key="dl_fit_300dpi",
            )
        with col_img2:
            st.image(res_png, caption="300-DPI Residual Diagnostics Figure", width="stretch")
            st.download_button(
                "Download Residuals Figure (300 DPI PNG)",
                data=res_png,
                file_name="ols_residuals_300dpi.png",
                mime="image/png",
                key="dl_res_300dpi",
            )

        if st.button("Save CSV & 300-DPI Figures to outputs/", key="save_to_outputs"):
            try:
                OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                (OUTPUTS_DIR / "ols_regression_results.csv").write_bytes(csv_bytes)
                (OUTPUTS_DIR / "ols_fit_300dpi.png").write_bytes(fit_png)
                (OUTPUTS_DIR / "ols_residuals_300dpi.png").write_bytes(res_png)
                st.success("Exported CSV and 300-DPI PNG figures to `outputs/`.")
            except OSError as exc:
                st.warning(f"Filesystem write unavailable ({exc}); use the download buttons above.")

        st.divider()
        with st.expander(f"Verbatim Core Algorithm Reference (`core/regression_model.py` — {core_lines} lines)", expanded=False):
            st.code(core_source, language="python")


@st.cache_resource
def _detect_working_manim() -> str | None:
    """Locate a working `manim` executable (preferring the active Python env, then PATH)."""
    venv_manim = Path(sys.executable).resolve().parent / ("manim.exe" if os.name == "nt" else "manim")
    candidates: List[str] = []
    if venv_manim.is_file():
        candidates.append(str(venv_manim))
    which_manim = shutil.which("manim")
    if which_manim and which_manim not in candidates:
        candidates.append(which_manim)

    for candidate in candidates:
        try:
            probe = subprocess.run(
                [candidate, "--version"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if probe.returncode == 0:
                return candidate
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def _render_visual_theater_tab(
    model: LeastSquaresRegression,
    feature_cols: List[str],
    target_col: str,
    decimals: int,
) -> None:
    """Render Tab 5: Live WebGL geometric animations + smart Manim MP4 player/renderer."""
    st.subheader("Interactive Geometric Animations (Live WebGL)")
    st.caption(
        r"Explore how $(A^T A)\hat{x} = A^T b$ locks the residual $e = b - p$ at $90^\circ$ to $\text{Col}(A)$, "
        r"minimizes geometric squared error areas ($\text{SSE}$), and partitions vector energy via Pythagoras."
    )

    # Scene 1: 3D Subspace Projection Sweep & 90-deg Lock
    fig_sweep = animate_orthogonal_projection_3d(model)
    st.plotly_chart(fig_sweep, width="stretch", config=PLOTLY_CONFIG)

    energy_b = float(model.b @ model.b)
    energy_p = float(model.b_hat @ model.b_hat)
    energy_e = float(model.error @ model.error)
    pyth_gap = abs(energy_b - (energy_p + energy_e))

    p1, p2, p3 = st.columns(3)
    p1.metric(r"Total Energy $\|b\|_2^2$", f"{energy_b:.{decimals}f}")
    p2.metric(r"Projected Energy $\|p\|_2^2 \in \text{Col}(A)$", f"{energy_p:.{decimals}f}")
    p3.metric(
        r"Residual Energy $\|e\|_2^2 = \text{SSE}$",
        f"{energy_e:.{decimals}f}",
        f"|‖b‖² − (‖p‖²+‖e‖²)| = {pyth_gap:.1e}",
    )

    st.divider()

    # Scene 2: Geometric Least Squares Area Minimization
    fig_squares = animate_squared_errors(model, feature_names=feature_cols, y_label=target_col)
    st.plotly_chart(fig_squares, width="stretch", config=PLOTLY_CONFIG)

    st.divider()

    # Scene 3: Pythagorean Decomposition & Projection Matrix P Anatomy
    fig_pyth = plot_pythagorean_and_projector(model)
    st.plotly_chart(fig_pyth, width="stretch", config=PLOTLY_CONFIG)

    pb_diff = float(np.max(np.abs(model.A @ (model.ATA_inv @ (model.A.T @ model.b)) - model.b_hat)))
    pe_norm = float(np.max(np.abs(model.A @ (model.ATA_inv @ (model.A.T @ model.error)))))
    st.caption(
        rf"Operator Action Verification: $\|Pb - p\|_\infty = {pb_diff:.2e} \approx 0$ (projects $b$ onto $p$) "
        rf"and $\|Pe\|_\infty = {pe_norm:.2e} \approx 0$ (annihilates orthogonal residual $e \in N(A^T)$)."
    )

    st.divider()

    # Bottom Section: Cinematic Manim Studio
    st.subheader("Cinematic Manim Studio (3Blue1Brown-Style MP4)")
    manim_bin = _detect_working_manim()

    is_default_satellite = (
        model.X_raw.shape == (5, 1)
        and model.add_intercept
        and np.allclose(model.X_raw[:, 0], [1.0, 2.0, 3.0, 4.0, 5.0])
        and np.allclose(model.b, [71.0, 134.0, 190.0, 253.0, 312.0])
    )

    if manim_bin:
        st.caption(f"Local Manim engine detected (`{manim_bin}`). Render a 720p MP4 video for any loaded dataset.")
        if st.button("Render Custom Manim MP4 for Current Dataset", type="primary", key="btn_render_manim"):
            with st.spinner("Rendering two-act 3D Manim animation (Act 1: 2D Fit -> Act 2: 3D Col(A) Projection)..."):
                try:
                    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
                    media_dir = OUTPUTS_DIR / "manim_media"
                    payload = {
                        "X": model.X_raw.tolist(),
                        "y": model.b.tolist(),
                        "title": f"OLS ({target_col})",
                        "add_intercept": model.add_intercept,
                    }
                    with tempfile.NamedTemporaryFile(
                        mode="w", suffix=".json", delete=False, encoding="utf-8"
                    ) as tmp_f:
                        json.dump(payload, tmp_f)
                        tmp_json_path = Path(tmp_f.name)

                    env = {**os.environ, "OLS_DATA_JSON": str(tmp_json_path)}
                    cmd = [
                        manim_bin,
                        "-qm",
                        "-o",
                        "rendered_projection.mp4",
                        "--media_dir",
                        str(media_dir),
                        str(MANIM_SCRIPT),
                        "OrthogonalProjectionScene",
                    ]
                    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
                    tmp_json_path.unlink(missing_ok=True)

                    candidates = sorted(
                        media_dir.rglob("rendered_projection.mp4"),
                        key=lambda p: p.stat().st_mtime,
                        reverse=True,
                    )
                    if proc.returncode == 0 and candidates:
                        shutil.copy2(candidates[0], CUSTOM_MP4)
                        st.session_state["custom_manim_mp4"] = str(CUSTOM_MP4)
                        if is_default_satellite:
                            shutil.copy2(candidates[0], BENCHMARK_MP4)
                        st.success("Manim MP4 video rendered successfully.")
                    else:
                        err_tail = (proc.stderr or proc.stdout or "Unknown Manim error.")[-800:]
                        st.error(f"Manim rendering failed:\n{err_tail}")
                except OSError as exc:
                    st.error(f"Could not invoke local Manim renderer: {exc}")
    else:
        st.info(
            "Live custom MP4 rendering runs locally where **Manim Community Edition** and **FFmpeg** are installed. "
            "On Streamlit Community Cloud, the interactive WebGL animations above animate any uploaded dataset in "
            "real time, and the pre-rendered benchmark film below plays instantly."
        )

    custom_video_str = st.session_state.get("custom_manim_mp4")
    custom_video_path = Path(custom_video_str) if custom_video_str else None

    if custom_video_path and custom_video_path.is_file():
        st.markdown("**Custom Rendered Dataset Film:**")
        video_bytes = custom_video_path.read_bytes()
        st.video(video_bytes)
        st.download_button(
            label="Download Custom Manim Video (MP4)",
            data=video_bytes,
            file_name="ols_custom_projection.mp4",
            mime="video/mp4",
            key="dl_custom_manim_mp4",
        )
    elif BENCHMARK_MP4.is_file():
        st.markdown("**Pre-Rendered Benchmark Film (Satellite GCP Georeferencing):**")
        st.video(str(BENCHMARK_MP4))
        st.download_button(
            label="Download Benchmark Manim Video (MP4)",
            data=BENCHMARK_MP4.read_bytes(),
            file_name="satellite_projection.mp4",
            mime="video/mp4",
            key="dl_benchmark_manim_mp4",
        )


if __name__ == "__main__":
    main()
