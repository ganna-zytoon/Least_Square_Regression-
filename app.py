"""
Interactive Streamlit Web Interface for Ordinary Least Squares (OLS) Regression.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app_matplotlib import ExampleRecord, generate_example_charts
from regression_model import Lest_Square_Regression

DEFAULT_X = [1.0, 2.0, 3.0, 4.0, 5.0]
DEFAULT_Y = [71.0, 134.0, 190.0, 253.0, 312.0]


def _slugify(text: str, fallback: str = "example") -> str:
    """Convert an example title into a filesystem-safe lowercase slug."""
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in text.lower()).strip("_")
    return safe or fallback


def _save_pngs_to_disk(
    fit_png: bytes,
    residual_png: bytes,
    title: str,
    save_dir: Path,
) -> List[str]:
    """Write Regression Fit and Residuals PNG bytes to save_dir and return file paths."""
    save_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = _slugify(title)
    fit_path = save_dir / f"{safe_stem}_regression_fit.png"
    res_path = save_dir / f"{safe_stem}_residuals.png"
    fit_path.write_bytes(fit_png)
    res_path.write_bytes(residual_png)
    return [str(fit_path), str(res_path)]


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
            line=dict(color="#FB7185", width=1.5, dash="dot"),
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
            line=dict(color="#60A5FA", width=3),
        )
    )

    # Observed data points
    fig.add_trace(
        go.Scatter(
            x=model.x,
            y=model.b,
            mode="markers",
            name="Observed Data (b)",
            marker=dict(size=10, color="#F8FAFC", line=dict(width=1.5, color="#0E1117")),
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
                    color="#34D399",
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
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#161B22",
        font=dict(color="#F8FAFC"),
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=40),
        height=440,
    )
    return fig


def build_residual_plot(model: Lest_Square_Regression, x_label: str, y_unit: str) -> go.Figure:
    """Create a residual diagnostic plot (e_i vs. x_i)."""
    unit_suffix = f" ({y_unit})" if y_unit else ""
    fig = go.Figure()

    fig.add_hline(y=0, line_dash="dash", line_color="#94A3B8", line_width=1.5)
    fig.add_trace(
        go.Bar(
            x=model.x,
            y=model.error,
            name="Residual (e)",
            marker_color=["#60A5FA" if e >= 0 else "#FB7185" for e in model.error],
            hovertemplate=f"{x_label}: %{{x:.3f}}<br>Residual: %{{y:.4f}}{unit_suffix}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Residual Distribution (e = b - p)",
        xaxis_title=x_label,
        yaxis_title=f"Residual e{unit_suffix}",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#161B22",
        font=dict(color="#F8FAFC"),
        xaxis=dict(gridcolor="#334155"),
        yaxis=dict(gridcolor="#334155"),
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
            width="stretch",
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

    if "examples" not in st.session_state:
        st.session_state["examples"] = []

    st.title("Ordinary Least Squares (OLS) Regression Workbench")
    st.caption(
        "All-in-one matrix-based linear regression via the Normal Equations "
        "(A^T A) x_hat = A^T b — Interactive Plotly Plots, High-Resolution Matplotlib PNG Charts, "
        "LaTeX matrices, and Saved Examples Gallery."
    )

    # Sidebar: data input & settings
    st.sidebar.header("1. Dataset Input")
    example_title = st.sidebar.text_input(
        "Example Title",
        value="Example 1: Pixel Displacement vs. GPS Distance",
    )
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

    st.sidebar.header("4. Matplotlib Export & Gallery")
    save_to_disk = st.sidebar.checkbox("Also save PNGs to ./generated_charts/", value=False)
    save_gallery_clicked = st.sidebar.button(
        "Save Example to Gallery",
        type="primary",
        width="stretch",
    )
    clear_gallery_clicked = st.sidebar.button(
        "Clear Saved Gallery",
        width="stretch",
    )

    if clear_gallery_clicked:
        st.session_state["examples"] = []
        st.rerun()

    if load_error:
        if save_gallery_clicked:
            st.sidebar.error(load_error)
        st.warning(load_error)
        return

    # Fit regression model
    try:
        model = Lest_Square_Regression(x_data, y_data)
        model.fit()
    except ValueError as exc:
        if save_gallery_clicked:
            st.sidebar.error(f"Cannot fit regression model: {exc}")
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

    active_title = example_title.strip() or f"Example {len(st.session_state['examples']) + 1}"
    active_slug = _slugify(active_title)

    # Generate high-resolution Matplotlib PNG charts for the active dataset
    fit_png, residual_png, saved_paths = generate_example_charts(
        model=model,
        title=active_title,
        x_label=x_label,
        y_label=y_label,
        y_unit=y_unit,
        decimals=decimals,
        pred_x=pred_x_arr,
        pred_y=pred_y_arr,
        save_dir=None,
    )

    if save_gallery_clicked:
        if save_to_disk:
            try:
                saved_paths = _save_pngs_to_disk(
                    fit_png,
                    residual_png,
                    active_title,
                    Path("generated_charts"),
                )
            except OSError as exc:
                saved_paths = []
                st.sidebar.warning(
                    f"Could not write to disk ({exc}); use the PNG download buttons instead."
                )

        record = ExampleRecord(
            title=active_title,
            x_label=x_label,
            y_label=y_label,
            y_unit=y_unit,
            decimals=decimals,
            results=res,
            pred_x=pred_x_arr,
            pred_y=pred_y_arr,
            fit_chart_png=fit_png,
            residual_chart_png=residual_png,
            saved_paths=saved_paths,
        )
        st.session_state["examples"].append(record)
        st.sidebar.success(f"Saved '{active_title}' to the Examples Gallery.")

    # Top KPI strip
    st.subheader(active_title)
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
    examples: List[ExampleRecord] = st.session_state["examples"]
    tab_plots, tab_matrices, tab_table, tab_gallery = st.tabs(
        [
            "Plots & Matplotlib PNGs",
            "Matrix Formulation & Normal Equations",
            "Residuals Table & Text Summary",
            f"Saved Examples Gallery ({len(examples)})",
        ]
    )

    with tab_plots:
        reg_fig = build_regression_plot(model, x_label, y_label, pred_x_arr, pred_y_arr)
        st.plotly_chart(reg_fig, width="stretch")

        if pred_x_arr is not None and pred_y_arr is not None:
            st.subheader("Prediction / Extrapolation Results")
            pred_df = pd.DataFrame(
                {
                    x_label: pred_x_arr,
                    f"Predicted {y_label}": np.round(pred_y_arr, decimals),
                }
            )
            st.dataframe(pred_df, width="stretch", hide_index=True)

        res_fig = build_residual_plot(model, x_label, y_unit)
        st.plotly_chart(res_fig, width="stretch")

        st.divider()
        st.subheader("High-Resolution Matplotlib PNG Charts (160 DPI)")
        img_col1, img_col2 = st.columns(2)
        with img_col1:
            st.image(fit_png, caption=f"{active_title} — Regression Fit", width="stretch")
            st.download_button(
                label="Download Regression Fit PNG",
                data=fit_png,
                file_name=f"{active_slug}_regression_fit.png",
                mime="image/png",
                key="dl_current_fit",
            )
        with img_col2:
            st.image(residual_png, caption=f"{active_title} — Residual Diagnostics", width="stretch")
            st.download_button(
                label="Download Residuals PNG",
                data=residual_png,
                file_name=f"{active_slug}_residuals.png",
                mime="image/png",
                key="dl_current_res",
            )

        if st.button("Save Current PNGs to ./generated_charts/", key="save_current_pngs"):
            try:
                disk_paths = _save_pngs_to_disk(
                    fit_png,
                    residual_png,
                    active_title,
                    Path("generated_charts"),
                )
                st.success("Saved PNGs to: " + ", ".join(disk_paths))
            except OSError as exc:
                st.warning(
                    f"Could not save PNGs to disk ({exc}). Use the PNG download buttons above instead."
                )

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
        st.dataframe(acc_df, width="stretch", hide_index=True)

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
        st.dataframe(breakdown_df, width="stretch", hide_index=True)

        csv_bytes = breakdown_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Residuals Table (CSV)",
            data=csv_bytes,
            file_name="least_squares_results.csv",
            mime="text/csv",
        )

        st.subheader("Console-Style Summary Output")
        st.code(model.format_summary(y_unit=y_unit, decimals=decimals), language="text")

    with tab_gallery:
        if not examples:
            st.info(
                "No saved examples yet. Use 'Save Example to Gallery' in the sidebar "
                "to archive the current example here for side-by-side comparison."
            )
        else:
            st.subheader(f"Saved Examples Gallery ({len(examples)})")
            for idx, rec in enumerate(reversed(examples)):
                original_idx = len(examples) - 1 - idx
                rec_res = rec.results
                rec_x0, rec_x1 = rec_res["x0"], rec_res["x1"]
                rec_sign = "+" if rec_x1 >= 0 else "-"
                rec_unit_suffix = f" {rec.y_unit}" if rec.y_unit else ""

                with st.container(border=True):
                    header_col, action_col = st.columns([5, 1])
                    with header_col:
                        st.markdown(f"### {rec.title}")
                        st.latex(
                            rf"\hat{{y}} = {rec_x0:.{rec.decimals}f} {rec_sign} {abs(rec_x1):.{rec.decimals}f}x"
                        )
                    with action_col:
                        if st.button(
                            "Remove",
                            key=f"remove_gallery_ex_{original_idx}",
                            width="stretch",
                        ):
                            st.session_state["examples"].pop(original_idx)
                            st.rerun()

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("R^2", f"{rec_res['r2']:.4f}", f"{rec_res['r2'] * 100:.2f}%")
                    m2.metric("RMSE", f"{rec_res['rmse']:.{rec.decimals}f}{rec_unit_suffix}")
                    m3.metric("SSE", f"{rec_res['sse']:.{rec.decimals}f}")
                    m4.metric("det(A^T A)", f"{rec_res['det_ATA']:.{rec.decimals}f}")

                    gal_col1, gal_col2 = st.columns(2)
                    rec_slug = _slugify(rec.title, fallback=f"example_{original_idx + 1}")

                    with gal_col1:
                        st.image(
                            rec.fit_chart_png,
                            caption=f"{rec.title} — Regression Fit",
                            width="stretch",
                        )
                        st.download_button(
                            label="Download Regression Fit PNG",
                            data=rec.fit_chart_png,
                            file_name=f"{rec_slug}_regression_fit.png",
                            mime="image/png",
                            key=f"dl_gallery_fit_{original_idx}",
                        )

                    with gal_col2:
                        st.image(
                            rec.residual_chart_png,
                            caption=f"{rec.title} — Residual Diagnostics",
                            width="stretch",
                        )
                        st.download_button(
                            label="Download Residuals PNG",
                            data=rec.residual_chart_png,
                            file_name=f"{rec_slug}_residuals.png",
                            mime="image/png",
                            key=f"dl_gallery_res_{original_idx}",
                        )

                    if rec.pred_x is not None and rec.pred_y is not None:
                        gal_pred_df = pd.DataFrame(
                            {
                                rec.x_label: rec.pred_x,
                                f"Predicted {rec.y_label}": np.round(rec.pred_y, rec.decimals),
                            }
                        )
                        st.dataframe(gal_pred_df, width="stretch", hide_index=True)

                    if rec.saved_paths:
                        st.caption("Saved on disk: " + ", ".join(rec.saved_paths))


if __name__ == "__main__":
    main()