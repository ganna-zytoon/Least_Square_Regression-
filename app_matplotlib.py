"""
Standalone Interactive Streamlit App with Matplotlib Chart Image Generation.

Generates high-resolution PNG charts via Matplotlib for every regression example
the user runs, organizes each example into its own dedicated section, and allows
downloading each chart image individually.

Run with:
    streamlit run app_matplotlib.py
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from regression_model import Lest_Square_Regression

DEFAULT_X = [1.0, 2.0, 3.0, 4.0, 5.0]
DEFAULT_Y = [71.0, 134.0, 190.0, 253.0, 312.0]


@dataclass
class ExampleRecord:
    """Stores a fitted regression example and its generated Matplotlib PNG images."""

    title: str
    x_label: str
    y_label: str
    y_unit: str
    decimals: int
    results: Dict[str, object]
    pred_x: np.ndarray | None
    pred_y: np.ndarray | None
    fit_chart_png: bytes
    residual_chart_png: bytes
    saved_paths: List[str] = field(default_factory=list)


def parse_number_list(raw_text: str) -> List[float]:
    """Parse a comma-, semicolon-, or whitespace-separated string of numbers."""
    normalized = raw_text.replace(",", " ").replace(";", " ").strip()
    if not normalized:
        return []
    return [float(token) for token in normalized.split()]


def _figure_to_png_bytes(fig: plt.Figure, dpi: int = 160) -> bytes:
    """Render a Matplotlib figure to PNG bytes and close the figure."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def generate_example_charts(
    model: Lest_Square_Regression,
    title: str,
    x_label: str = "x",
    y_label: str = "y",
    y_unit: str = "",
    decimals: int = 2,
    pred_x: np.ndarray | None = None,
    pred_y: np.ndarray | None = None,
    save_dir: Path | None = None,
) -> Tuple[bytes, bytes, List[str]]:
    """
    Generate two Matplotlib PNG chart images for a fitted regression model:
      1. Best-fit regression line with observed data, residual drop-lines, and predictions.
      2. Residual diagnostic bar chart with zero line and +/- RMSE reference band.

    Returns (fit_png_bytes, residual_png_bytes, saved_file_paths).
    """
    res = model.get_results()
    x0, x1 = res["x0"], res["x1"]
    r2 = res["r2"]
    rmse = res["rmse"]
    sign = "+" if x1 >= 0 else "-"
    eq_text = f"y_hat = {x0:.{decimals}f} {sign} {abs(x1):.{decimals}f}x  |  R^2 = {r2:.4f}"

    # --- Chart 1: Regression Fit & Residuals ---
    x_min = float(np.min(model.x))
    x_max = float(np.max(model.x))
    if pred_x is not None and pred_x.size > 0:
        x_min = min(x_min, float(np.min(pred_x)))
        x_max = max(x_max, float(np.max(pred_x)))
    pad = max((x_max - x_min) * 0.1, 0.5)
    x_line = np.linspace(x_min - pad, x_max + pad, 200)
    y_line = model.predict(x_line)

    fig1, ax1 = plt.subplots(figsize=(7.2, 4.6))
    ax1.grid(True, linestyle="--", alpha=0.35, color="#94A3B8")
    ax1.set_axisbelow(True)

    # Vertical residual drop-lines
    for idx, (xi, yi, yhi) in enumerate(zip(model.x, model.b, model.b_hat)):
        ax1.plot(
            [xi, xi],
            [yi, yhi],
            color="#E11D48",
            linestyle=":",
            linewidth=1.6,
            label="Residuals (e = b - p)" if idx == 0 else None,
            zorder=2,
        )

    # Best-fit line
    ax1.plot(
        x_line,
        y_line,
        color="#2563EB",
        linewidth=2.4,
        label="Best-Fit Line (y_hat)",
        zorder=3,
    )

    # Observed data points
    ax1.scatter(
        model.x,
        model.b,
        color="#0F172A",
        edgecolors="white",
        linewidths=1.0,
        s=65,
        label="Observed Data (b)",
        zorder=4,
    )

    # Prediction / extrapolation points
    if pred_x is not None and pred_y is not None and pred_x.size > 0:
        ax1.scatter(
            pred_x,
            pred_y,
            color="#10B981",
            edgecolors="#064E3B",
            linewidths=1.1,
            marker="D",
            s=75,
            label="Predicted / Extrapolated",
            zorder=5,
        )

    ax1.set_title(f"{title} — Regression Fit", fontsize=12, fontweight="bold", pad=12)
    ax1.set_xlabel(x_label, fontsize=10)
    ax1.set_ylabel(y_label, fontsize=10)
    ax1.text(
        0.03,
        0.95,
        eq_text,
        transform=ax1.transAxes,
        fontsize=9.5,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fit_png = _figure_to_png_bytes(fig1)

    # --- Chart 2: Residual Diagnostics ---
    unit_suffix = f" ({y_unit})" if y_unit else ""
    fig2, ax2 = plt.subplots(figsize=(7.2, 4.6))
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax2.set_axisbelow(True)

    # +/- RMSE shaded band
    if rmse > 0:
        ax2.axhspan(
            -rmse,
            rmse,
            color="#DBEAFE",
            alpha=0.45,
            label=f"+/- RMSE ({rmse:.{decimals}f}{unit_suffix})",
            zorder=1,
        )

    ax2.axhline(0, color="#475569", linestyle="--", linewidth=1.3, zorder=2)

    bar_colors = ["#2563EB" if err >= 0 else "#E11D48" for err in model.error]
    span = float(np.max(model.x) - np.min(model.x)) if len(model.x) > 1 else 1.0
    bar_width = max(span / max(len(model.x) * 3.0, 5.0), 0.12)
    ax2.bar(
        model.x,
        model.error,
        width=bar_width,
        color=bar_colors,
        edgecolor="#0F172A",
        linewidth=0.6,
        alpha=0.9,
        zorder=3,
    )

    for xi, err in zip(model.x, model.error):
        va = "bottom" if err >= 0 else "top"
        offset = max(rmse * 0.08, 0.02) * (1 if err >= 0 else -1)
        ax2.text(
            xi,
            err + offset,
            f"{err:.{decimals}f}",
            ha="center",
            va=va,
            fontsize=8.5,
            color="#1E293B",
        )

    ax2.set_title(f"{title} — Residual Diagnostics (e = b - p)", fontsize=12, fontweight="bold", pad=12)
    ax2.set_xlabel(x_label, fontsize=10)
    ax2.set_ylabel(f"Residual e{unit_suffix}", fontsize=10)
    if rmse > 0:
        ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    residual_png = _figure_to_png_bytes(fig2)

    # Optionally persist images to disk
    saved_paths: List[str] = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in title.lower()).strip("_")
        safe_stem = safe_stem or "example"
        fit_path = save_dir / f"{safe_stem}_regression_fit.png"
        res_path = save_dir / f"{safe_stem}_residuals.png"
        fit_path.write_bytes(fit_png)
        res_path.write_bytes(residual_png)
        saved_paths = [str(fit_path), str(res_path)]

    return fit_png, residual_png, saved_paths


def build_example_record(
    title: str,
    x_data: List[float],
    y_data: List[float],
    x_label: str,
    y_label: str,
    y_unit: str,
    decimals: int,
    pred_x: np.ndarray | None = None,
    save_dir: Path | None = None,
) -> ExampleRecord:
    """Fit a regression model and package its Matplotlib PNG charts into an ExampleRecord."""
    model = Lest_Square_Regression(x_data, y_data)
    model.fit()
    pred_y = model.predict(pred_x) if (pred_x is not None and pred_x.size > 0) else None

    fit_png, res_png, saved_paths = generate_example_charts(
        model=model,
        title=title,
        x_label=x_label,
        y_label=y_label,
        y_unit=y_unit,
        decimals=decimals,
        pred_x=pred_x,
        pred_y=pred_y,
        save_dir=save_dir,
    )

    return ExampleRecord(
        title=title,
        x_label=x_label,
        y_label=y_label,
        y_unit=y_unit,
        decimals=decimals,
        results=model.get_results(),
        pred_x=pred_x,
        pred_y=pred_y,
        fit_chart_png=fit_png,
        residual_chart_png=res_png,
        saved_paths=saved_paths,
    )


def main() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="Least Squares Regression — Matplotlib Chart Gallery",
        page_icon="📊",
        layout="wide",
    )

    st.title("Least Squares Regression — Matplotlib Chart Gallery")
    st.caption(
        "Run any regression example to generate high-resolution Matplotlib PNG charts "
        "organized in a separate section for each example."
    )

    # Initialize session history with the default numerical example
    if "examples" not in st.session_state:
        default_record = build_example_record(
            title="Example 1: Pixel Displacement vs. GPS Distance",
            x_data=DEFAULT_X,
            y_data=DEFAULT_Y,
            x_label="Pixel Displacement (x100 px)",
            y_label="GPS Distance (m)",
            y_unit="m",
            decimals=2,
            pred_x=np.array([6.0]),
        )
        st.session_state["examples"] = [default_record]

    # --- Sidebar: New Example Form ---
    st.sidebar.header("Create & Run New Example")
    next_idx = len(st.session_state["examples"]) + 1
    example_title = st.sidebar.text_input(
        "Example Title",
        value=f"Example {next_idx}",
    )

    input_mode = st.sidebar.radio(
        "Data Input Method",
        options=["Interactive Table", "Manual List", "Upload CSV"],
        index=0,
    )

    x_data: List[float] = []
    y_data: List[float] = []
    input_error: str | None = None

    if input_mode == "Interactive Table":
        default_df = pd.DataFrame({"x": DEFAULT_X, "y": DEFAULT_Y})
        edited_df = st.sidebar.data_editor(
            default_df,
            num_rows="dynamic",
            use_container_width=True,
            key="mpl_table_editor",
        )
        cleaned = edited_df.dropna(subset=["x", "y"])
        try:
            x_data = cleaned["x"].astype(float).tolist()
            y_data = cleaned["y"].astype(float).tolist()
        except ValueError:
            input_error = "Table must contain valid numeric values in both x and y columns."

    elif input_mode == "Manual List":
        x_str = st.sidebar.text_area("x values (comma or space separated)", value="1, 2, 3, 4, 5", height=75)
        y_str = st.sidebar.text_area("y values (comma or space separated)", value="71, 134, 190, 253, 312", height=75)
        try:
            x_data = parse_number_list(x_str)
            y_data = parse_number_list(y_str)
        except ValueError:
            input_error = "Please enter valid numeric values separated by commas or spaces."

    else:
        uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
        if uploaded_file is not None:
            try:
                csv_df = pd.read_csv(uploaded_file)
                num_cols = csv_df.select_dtypes(include=[np.number]).columns.tolist()
                if len(num_cols) < 2:
                    input_error = "CSV must contain at least two numeric columns."
                else:
                    x_col = st.sidebar.selectbox("x column", num_cols, index=0)
                    y_col = st.sidebar.selectbox("y column", num_cols, index=1)
                    cleaned = csv_df[[x_col, y_col]].dropna()
                    x_data = cleaned[x_col].astype(float).tolist()
                    y_data = cleaned[y_col].astype(float).tolist()
            except Exception as exc:
                input_error = f"Could not read CSV file: {exc}"
        else:
            input_error = "Upload a CSV file to run this example."

    x_label = st.sidebar.text_input("x-axis label", value="x")
    y_label = st.sidebar.text_input("y-axis label", value="y")
    y_unit = st.sidebar.text_input("y unit (optional)", value="")
    pred_input = st.sidebar.text_input("Predict / Extrapolate x value(s)", value="")
    decimals = st.sidebar.slider("Decimal precision", min_value=1, max_value=6, value=2)
    save_to_disk = st.sidebar.checkbox("Also save PNGs to ./generated_charts/", value=False)

    if st.sidebar.button("Generate Matplotlib Charts & Add Section", type="primary", use_container_width=True):
        if input_error:
            st.sidebar.error(input_error)
        else:
            try:
                pred_x_arr: np.ndarray | None = None
                if pred_input.strip():
                    pred_vals = parse_number_list(pred_input)
                    if pred_vals:
                        pred_x_arr = np.asarray(pred_vals, dtype=float)

                save_dir = Path("generated_charts") if save_to_disk else None
                record = build_example_record(
                    title=example_title.strip() or f"Example {next_idx}",
                    x_data=x_data,
                    y_data=y_data,
                    x_label=x_label,
                    y_label=y_label,
                    y_unit=y_unit,
                    decimals=decimals,
                    pred_x=pred_x_arr,
                    save_dir=save_dir,
                )
                st.session_state["examples"].append(record)
                st.sidebar.success(f"Added '{record.title}' to the chart gallery.")
            except ValueError as exc:
                st.sidebar.error(f"Could not fit model: {exc}")

    if st.sidebar.button("Clear All Examples", use_container_width=True):
        st.session_state["examples"] = []
        st.rerun()

    # --- Main Area: Dedicated Section for Each Example ---
    examples: List[ExampleRecord] = st.session_state["examples"]
    if not examples:
        st.info("No examples generated yet. Use the sidebar to run an example and generate its Matplotlib charts.")
        return

    st.subheader(f"Generated Matplotlib Chart Sections ({len(examples)})")

    for idx, rec in enumerate(reversed(examples)):
        original_idx = len(examples) - 1 - idx
        res = rec.results
        x0, x1 = res["x0"], res["x1"]
        sign = "+" if x1 >= 0 else "-"
        unit_suffix = f" {rec.y_unit}" if rec.y_unit else ""

        with st.container(border=True):
            header_col, action_col = st.columns([5, 1])
            with header_col:
                st.markdown(f"### {rec.title}")
                st.latex(rf"\hat{{y}} = {x0:.{rec.decimals}f} {sign} {abs(x1):.{rec.decimals}f}x")
            with action_col:
                if st.button("Remove", key=f"remove_ex_{original_idx}", use_container_width=True):
                    st.session_state["examples"].pop(original_idx)
                    st.rerun()

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("R^2", f"{res['r2']:.4f}", f"{res['r2'] * 100:.2f}%")
            m2.metric("RMSE", f"{res['rmse']:.{rec.decimals}f}{unit_suffix}")
            m3.metric("SSE", f"{res['sse']:.{rec.decimals}f}")
            m4.metric("det(A^T A)", f"{res['det_ATA']:.{rec.decimals}f}")

            img_col1, img_col2 = st.columns(2)
            safe_slug = "".join(c if c.isalnum() else "_" for c in rec.title.lower()).strip("_") or f"example_{original_idx + 1}"

            with img_col1:
                st.image(rec.fit_chart_png, caption=f"{rec.title} — Regression Fit", use_container_width=True)
                st.download_button(
                    label="Download Regression Fit PNG",
                    data=rec.fit_chart_png,
                    file_name=f"{safe_slug}_regression_fit.png",
                    mime="image/png",
                    key=f"dl_fit_{original_idx}",
                )

            with img_col2:
                st.image(rec.residual_chart_png, caption=f"{rec.title} — Residual Diagnostics", use_container_width=True)
                st.download_button(
                    label="Download Residuals PNG",
                    data=rec.residual_chart_png,
                    file_name=f"{safe_slug}_residuals.png",
                    mime="image/png",
                    key=f"dl_res_{original_idx}",
                )

            if rec.pred_x is not None and rec.pred_y is not None:
                pred_df = pd.DataFrame(
                    {
                        rec.x_label: rec.pred_x,
                        f"Predicted {rec.y_label}": np.round(rec.pred_y, rec.decimals),
                    }
                )
                st.dataframe(pred_df, use_container_width=True, hide_index=True)

            if rec.saved_paths:
                st.caption("Saved on disk: " + ", ".join(rec.saved_paths))


if __name__ == "__main__":
    main()