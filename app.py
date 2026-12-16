"""
Interactive Streamlit Web Interface for Ordinary Least Squares (OLS) Regression.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from regression_model import Lest_Square_Regression

DEFAULT_X = [1.0, 2.0, 3.0, 4.0, 5.0]
DEFAULT_Y = [71.0, 134.0, 190.0, 253.0, 312.0]


def array_to_latex(arr: np.ndarray, decimals: int = 2) -> str:
    """Convert a 1D or 2D NumPy array into a LaTeX bmatrix string."""
    arr = np.asarray(arr, dtype=float)
    fmt = f"{{:.{decimals}f}}"

    if arr.ndim == 1:
        rows = " \\\\ ".join(fmt.format(val) for val in arr)
        return rf"\begin{{bmatrix}} {rows} \end{{bmatrix}}"

    row_strings = [
        " & ".join(fmt.format(val) for val in row)
        for row in arr
    ]
    body = " \\\\ ".join(row_strings)
    return rf"\begin{{bmatrix}} {body} \end{{bmatrix}}"


def parse_number_list(raw_text: str) -> List[float]:
    """Parse a comma-, space-, or newline-separated string of numbers."""
    normalized = raw_text.replace(",", " ").replace(";", " ").strip()
    if not normalized:
        return []
    return [float(token) for token in normalized.split()]


def build_regression_plot(
    model: Lest_Square_Regression,
    x_label: str,
    y_label: str,
    pred_x: np.ndarray | None = None,
    pred_y: np.ndarray | None = None,
) -> go.Figure:
    """Create an interactive Plotly scatter, best-fit line, and residual plot."""
    x_min = float(np.min(model.x))
    x_max = float(np.max(model.x))
    if pred_x is not None and pred_x.size > 0:
        x_min = min(x_min, float(np.min(pred_x)))
        x_max = max(x_max, float(np.max(pred_x)))

    pad = max((x_max - x_min) * 0.08, 0.5)
    x_line = np.linspace(x_min - pad, x_max + pad, 200)
    y_line = model.predict(x_line)

    fig = go.Figure()

    # Residual vertical segments between observed b and projected p
    res_x: List[float | None] = []
    res_y: List[float | None] = []
    for xi, yi, yhi in zip(model.x, model.b, model.b_hat):
        res_x.extend([float(xi), float(xi), None])
        res_y.extend([float(yi), float(yhi), None])

    fig.add_trace(
        go.Scatter(
            x=res_x,
            y=res_y,
            mode="lines",
            name="Residuals (e = b - p)",
            line=dict(color="#E11D48", width=1.5, dash="dot"),
            hoverinfo="skip",
        )
    )

    # Best-fit regression line
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name="Best-Fit Line (y_hat)",
            line=dict(color="#2563EB", width=3),
        )
    )

    # Observed data points
    fig.add_trace(
        go.Scatter(
            x=model.x,
            y=model.b,
            mode="markers",
            name="Observed Data (b)",
            marker=dict(size=10, color="#0F172A", line=dict(width=1.5, color="#FFFFFF")),
            hovertemplate=f"{x_label}: %{{x:.3f}}<br>{y_label}: %{{y:.3f}}<extra>Observed</extra>",
        )
    )

    # Optional prediction / extrapolation points
    if pred_x is not None and pred_y is not None and pred_x.size > 0:
        fig.add_trace(
            go.Scatter(
                x=pred_x,
                y=pred_y,
                mode="markers",
                name="Predicted / Extrapolated",
                marker=dict(
                    size=12,
                    symbol="diamond",
                    color="#10B981",
                    line=dict(width=1.5, color="#064E3B"),
                ),
                hovertemplate=(
                    f"{x_label}: %{{x:.3f}}<br>"
                    f"Predicted {y_label}: %{{y:.3f}}<extra>Prediction</extra>"
                ),
            )
        )

    fig.update_layout(
        title="Least Squares Regression Fit & Residuals",
        xaxis_title=x_label,
        yaxis_title=y_label,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=40),
        height=440,
    )
    return fig


def build_residual_plot(model: Lest_Square_Regression, x_label: str, y_unit: str) -> go.Figure:
    """Create a residual diagnostic plot (e_i vs. x_i)."""
    unit_suffix = f" ({y_unit})" if y_unit else ""
    fig = go.Figure()

    fig.add_hline(y=0, line_dash="dash", line_color="#64748B", line_width=1.5)
    fig.add_trace(
        go.Bar(
            x=model.x,
            y=model.error,
            name="Residual (e)",
            marker_color=["#2563EB" if e >= 0 else "#E11D48" for e in model.error],
            hovertemplate=f"{x_label}: %{{x:.3f}}<br>Residual: %{{y:.4f}}{unit_suffix}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Residual Distribution (e = b - p)",
        xaxis_title=x_label,
        yaxis_title=f"Residual e{unit_suffix}",
        template="plotly_white",
        margin=dict(l=40, r=20, t=50, b=40),
        height=300,
    )
    return fig


def load_data_from_ui() -> Tuple[List[float], List[float], str | None]:
    """Render data input controls in the sidebar and return (x_data, y_data, error_msg)."""
    input_mode = st.sidebar.radio(
        "Data Input Method",
        options=["Interactive Table", "Manual List", "Upload CSV"],
        index=0,
    )

    if input_mode == "Interactive Table":
        st.sidebar.caption("Edit cells, add rows at the bottom, or delete rows directly.")
        default_df = pd.DataFrame({"x": DEFAULT_X, "y": DEFAULT_Y})
        edited_df = st.sidebar.data_editor(
            default_df,
            num_rows="dynamic",
            use_container_width=True,
            key="data_table_editor",
        )
        cleaned = edited_df.dropna(subset=["x", "y"])
        try:
            x_vals = cleaned["x"].astype(float).tolist()
            y_vals = cleaned["y"].astype(float).tolist()
            return x_vals, y_vals, None
        except ValueError:
            return [], [], "Table must contain valid numeric values in both x and y columns."

    if input_mode == "Manual List":
        x_str = st.sidebar.text_area(
            "x values (comma or space separated)",
            value=", ".join(str(int(v)) for v in DEFAULT_X),
            height=80,
        )
        y_str = st.sidebar.text_area(
            "y values (comma or space separated)",
            value=", ".join(str(int(v)) for v in DEFAULT_Y),
            height=80,
        )
        try:
            x_vals = parse_number_list(x_str)
            y_vals = parse_number_list(y_str)
            return x_vals, y_vals, None
        except ValueError:
            return [], [], "Please enter only valid numeric values separated by commas or spaces."

    # Upload CSV mode
    uploaded_file = st.sidebar.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is None:
        st.sidebar.info("Upload a CSV file to begin, or switch to Interactive Table.")
        return [], [], "Waiting for CSV file upload."

    try:
        csv_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        return [], [], f"Could not read CSV file: {exc}"

    numeric_cols = csv_df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) < 2:
        return [], [], "CSV must contain at least two numeric columns."

    x_col = st.sidebar.selectbox("Select x column", numeric_cols, index=0)
    y_col = st.sidebar.selectbox("Select y column", numeric_cols, index=1)
    cleaned = csv_df[[x_col, y_col]].dropna()
    return cleaned[x_col].astype(float).tolist(), cleaned[y_col].astype(float).tolist(), None


def main() -> None:
    st.set_page_config(
        page_title="Least Squares Regression Workbench",
        page_icon="📈",
        layout="wide",
    )

    st.title("Ordinary Least Squares (OLS) Regression Workbench")
    st.caption(
        "Interactive matrix-based linear regression via the Normal Equations "
        "(A^T A) x_hat = A^T b, orthogonal projection, and residual diagnostics."
    )

    # Sidebar: data input & settings
    st.sidebar.header("1. Dataset Input")
    x_data, y_data, load_error = load_data_from_ui()

    st.sidebar.header("2. Labels & Display")
    x_label = st.sidebar.text_input("x-axis label", value="Pixel Displacement (x100 px)")
    y_label = st.sidebar.text_input("y-axis label", value="GPS Distance (m)")
    y_unit = st.sidebar.text_input("y unit (for metrics)", value="m")
    decimals = st.sidebar.slider("Decimal precision", min_value=1, max_value=6, value=2)

    st.sidebar.header("3. Prediction / Extrapolation")
    pred_input = st.sidebar.text_input(
        "New x value(s) to predict",
        value="6",
        help="Enter one or more comma-separated x values (e.g., 6 or 6, 7.5, 10).",
    )

    if load_error:
        st.warning(load_error)
        return

    # Fit regression model
    try:
        model = Lest_Square_Regression(x_data, y_data)
        model.fit()
    except ValueError as exc:
        st.error(f"Cannot fit regression model: {exc}")
        return

    res = model.get_results()
    x0, x1 = res["x0"], res["x1"]

    # Parse optional predictions
    pred_x_arr: np.ndarray | None = None
    pred_y_arr: np.ndarray | None = None
    if pred_input.strip():
        try:
            pred_list = parse_number_list(pred_input)
            if pred_list:
                pred_x_arr = np.asarray(pred_list, dtype=float)
                pred_y_arr = model.predict(pred_x_arr)
        except ValueError:
            st.sidebar.error("Prediction inputs must be valid numbers.")

    # Top KPI strip
    sign = "+" if x1 >= 0 else "-"
    st.latex(
        rf"\hat{{y}} = {x0:.{decimals}f} {sign} {abs(x1):.{decimals}f}x"
    )

    unit_suffix = f" {y_unit}" if y_unit else ""
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Intercept (x0)", f"{x0:.{decimals}f}{unit_suffix}")
    col2.metric("Slope (x1)", f"{x1:.{decimals}f}")
    col3.metric("R^2 Score", f"{res['r2']:.4f}", f"{res['r2'] * 100:.2f}%")
    col4.metric("RMSE", f"{res['rmse']:.{decimals}f}{unit_suffix}")
    col5.metric("det(A^T A)", f"{res['det_ATA']:.{decimals}f}", "Full Rank")

    # Organized result tabs
    tab_plots, tab_matrices, tab_table = st.tabs(
        [
            "Interactive Plots & Predictions",
            "Matrix Formulation & Normal Equations",
            "Residuals Table & Text Summary",
        ]
    )

    with tab_plots:
        reg_fig = build_regression_plot(model, x_label, y_label, pred_x_arr, pred_y_arr)
        st.plotly_chart(reg_fig, use_container_width=True)

        if pred_x_arr is not None and pred_y_arr is not None:
            st.subheader("Prediction / Extrapolation Results")
            pred_df = pd.DataFrame(
                {
                    x_label: pred_x_arr,
                    f"Predicted {y_label}": np.round(pred_y_arr, decimals),
                }
            )
            st.dataframe(pred_df, use_container_width=True, hide_index=True)

        res_fig = build_residual_plot(model, x_label, y_unit)
        st.plotly_chart(res_fig, use_container_width=True)

    with tab_matrices:
        st.subheader("1. Design Matrix & Normal Equations")
        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.markdown(f"**Design Matrix** $A$ ({model.A.shape[0]} x {model.A.shape[1]}):")
            if model.A.shape[0] <= 20:
                st.latex(rf"A = {array_to_latex(model.A, decimals)}")
            else:
                st.info(
                    f"Design matrix has {model.A.shape[0]} rows; showing first 10 rows."
                )
                st.latex(rf"A_{{1:10}} = {array_to_latex(model.A[:10], decimals)}")

        with m_col2:
            st.markdown("**Normal Matrix** $(A^T A)$ and **Normal Vector** $(A^T b)$:")
            st.latex(
                rf"A^T A = {array_to_latex(res['ATA'], decimals)}, \quad "
                rf"A^T b = {array_to_latex(res['ATb'], decimals)}"
            )
            st.latex(
                rf"\det(A^T A) = {res['det_ATA']:.{decimals}f} \neq 0 "
                rf"\implies \text{{Full Column Rank}}"
            )

        st.subheader("2. Parameter Vector & Orthogonal Projection")
        st.latex(
            rf"\hat{{x}} = (A^T A)^{{-1}} A^T b = {array_to_latex(res['x_hat'], decimals)}"
        )

        if len(model.b) <= 15:
            st.latex(
                rf"p = A\hat{{x}} = {array_to_latex(res['b_hat'], decimals)}, \quad "
                rf"e = b - p = {array_to_latex(res['error'], decimals)}"
            )
        else:
            st.caption(
                f"Vectors p and e have {len(model.b)} elements; view all values in the Residuals Table tab."
            )

        st.markdown("**Orthogonality Verification** ($A^T e = 0$):")
        st.latex(rf"A^T e = {array_to_latex(res['orth_check'], decimals)}")

        st.subheader("3. Quantitative Accuracy Metrics")
        unit_sq = f" {y_unit}^2" if y_unit else ""
        acc_df = pd.DataFrame(
            [
                {"Metric": "SSE (Sum of Squared Errors)", "Value": f"{res['sse']:.4f}{unit_sq}"},
                {"Metric": "MSE (Mean Squared Error)", "Value": f"{res['mse']:.4f}{unit_sq}"},
                {"Metric": "RMSE (Root Mean Squared Error)", "Value": f"{res['rmse']:.4f}{unit_suffix}"},
                {"Metric": "R^2 (Coefficient of Determination)", "Value": f"{res['r2']:.6f} ({res['r2'] * 100:.2f}%)"},
            ]
        )
        st.dataframe(acc_df, use_container_width=True, hide_index=True)

    with tab_table:
        st.subheader("Point-by-Point Fit & Residual Breakdown")
        breakdown_df = pd.DataFrame(
            {
                "x": model.x,
                "Observed y (b)": model.b,
                "Projected y_hat (p)": np.round(res["b_hat"], decimals),
                "Residual (e = b - p)": np.round(res["error"], decimals),
                "Squared Error (e^2)": np.round(res["error"] ** 2, decimals + 2),
            }
        )
        st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

        csv_bytes = breakdown_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Residuals Table (CSV)",
            data=csv_bytes,
            file_name="least_squares_results.csv",
            mime="text/csv",
        )

        st.subheader("Console-Style Summary Output")
        st.code(model.format_summary(y_unit=y_unit, decimals=decimals), language="text")


if __name__ == "__main__":
    main()