"""
Publication-grade Plotly & 300-DPI IEEE Matplotlib Visualizations for OLS Regression.

Color Semantics (Clean Light Scientific Theme):
  - Primary / Projected Vector (p = A x_hat) / Best-Fit Line: Royal Blue #2563EB
  - Observed Data (b): Deep Slate #0F172A
  - Residual Vectors (e = b - p) / Negative Error: Crimson #E11D48
  - Predictions / Extrapolations / 90-deg Orthogonality Marker: Emerald #059669
  - Subtle Borders & Gridlines: #E2E8F0 / #94A3B8
"""

from __future__ import annotations

import io
from typing import Dict, List, Sequence, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go

from core.regression_model import LeastSquaresRegression

PRIMARY_BLUE = "#2563EB"
OBSERVED_SLATE = "#0F172A"
RESIDUAL_CRIMSON = "#E11D48"
PREDICTION_EMERALD = "#059669"
BORDER_LIGHT = "#E2E8F0"
GRID_MUTED = "#94A3B8"
RMSE_BAND_FILL = "#DBEAFE"

_SUBSCRIPT_DIGITS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

_LIGHT_SCENE_AXIS = dict(
    backgroundcolor="#F8FAFC",
    gridcolor=BORDER_LIGHT,
    zerolinecolor=GRID_MUTED,
    showbackground=True,
)


def _to_subscript(n: int) -> str:
    return str(n).translate(_SUBSCRIPT_DIGITS)


def _resolve_feature_names(
    model: LeastSquaresRegression,
    feature_names: Sequence[str] | None = None,
) -> List[str]:
    k = model.X_raw.shape[1]
    if feature_names is not None and len(feature_names) == k:
        return list(feature_names)
    return [f"x_{i + 1}" for i in range(k)]


def format_param_names(
    model: LeastSquaresRegression,
    feature_names: Sequence[str] | None = None,
) -> List[str]:
    """Return formatted parameter labels (x₀, x₁, ...) for UI tables."""
    names = _resolve_feature_names(model, feature_names)
    labels = [f"x{_to_subscript(i + 1)} ({name})" for i, name in enumerate(names)]
    return ["x₀ (Intercept)"] + labels if model.add_intercept else labels


def format_equation_latex(model: LeastSquaresRegression, decimals: int = 3) -> str:
    """Build genuine LaTeX equation string (compatible with KaTeX and Matplotlib mathtext)."""
    terms: List[str] = []
    if model.add_intercept:
        terms.append(f"{model.x_hat[0]:.{decimals}f}")
        coeffs = model.x_hat[1:]
    else:
        coeffs = model.x_hat

    multi = model.X_raw.shape[1] > 1
    for idx, coef in enumerate(coeffs):
        var = f"x_{{{idx + 1}}}" if multi else "x"
        if not terms:
            terms.append(rf"{coef:.{decimals}f}\,{var}")
        else:
            sign = "+" if coef >= 0 else "-"
            terms.append(rf"{sign} {abs(coef):.{decimals}f}\,{var}")
    return r"\hat{y} = " + " ".join(terms)


def format_equation_unicode(model: LeastSquaresRegression, decimals: int = 3) -> str:
    """Build crisp Unicode regression equation string for chart titles."""
    terms: List[str] = []
    if model.add_intercept:
        terms.append(f"{model.x_hat[0]:.{decimals}f}")
        coeffs = model.x_hat[1:]
    else:
        coeffs = model.x_hat

    multi = model.X_raw.shape[1] > 1
    for idx, coef in enumerate(coeffs):
        var = f"x{_to_subscript(idx + 1)}" if multi else "x"
        if not terms:
            terms.append(f"{coef:.{decimals}f} {var}")
        else:
            sign = "+" if coef >= 0 else "−"
            terms.append(f"{sign} {abs(coef):.{decimals}f} {var}")
    return "ŷ = " + " ".join(terms)


def _normalize_pred_x(pred_X: np.ndarray | None) -> np.ndarray | None:
    if pred_X is None:
        return None
    arr = np.atleast_2d(np.asarray(pred_X, dtype=float))
    return arr if arr.size > 0 else None


def _apply_plotly_scientific_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str,
    yaxis_title: str,
    height: int,
    show_legend: bool = True,
) -> None:
    layout_kwargs: Dict[str, object] = dict(
        title=dict(text=title, font=dict(size=15, color=OBSERVED_SLATE)),
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template="plotly_white",
        autosize=True,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=OBSERVED_SLATE, size=12),
        xaxis=dict(gridcolor=BORDER_LIGHT, linecolor=GRID_MUTED, zerolinecolor=BORDER_LIGHT),
        yaxis=dict(gridcolor=BORDER_LIGHT, linecolor=GRID_MUTED, zerolinecolor=BORDER_LIGHT),
        margin=dict(l=52, r=20, t=68, b=48),
        height=height,
    )
    if show_legend:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11, color=OBSERVED_SLATE),
        )
    fig.update_layout(**layout_kwargs)


def plot_main_fit(
    model: LeastSquaresRegression,
    feature_names: Sequence[str] | None = None,
    y_label: str = "Target y (b)",
    pred_X: np.ndarray | None = None,
    pred_y: np.ndarray | None = None,
) -> go.Figure:
    """
    If k == 1: 2D scatter of b (#0F172A), OLS best-fit line p = A x_hat (#2563EB),
               dotted vertical residual segments e_i = b_i - p_i (#E11D48), and diamond predictions (#059669).
    If k >= 2: Observed b vs. Orthogonal Projection p = A x_hat with 45-degree ideal line (p = b).
    """
    names = _resolve_feature_names(model, feature_names)
    k = model.X_raw.shape[1]
    pred_X_2d = _normalize_pred_x(pred_X)
    fig = go.Figure()

    if k == 1:
        x_vals = model.X_raw[:, 0]
        x_label = names[0]
        x_min, x_max = float(np.min(x_vals)), float(np.max(x_vals))
        if pred_X_2d is not None:
            x_min = min(x_min, float(np.min(pred_X_2d[:, 0])))
            x_max = max(x_max, float(np.max(pred_X_2d[:, 0])))

        pad = max((x_max - x_min) * 0.08, 0.5)
        x_line = np.linspace(x_min - pad, x_max + pad, 200)
        y_line = model.predict(x_line)

        rx, ry = [], []
        for xi, yi, yhi in zip(x_vals, model.b, model.b_hat):
            rx.extend([float(xi), float(xi), None])
            ry.extend([float(yi), float(yhi), None])

        fig.add_trace(
            go.Scatter(
                x=rx,
                y=ry,
                mode="lines",
                name="Residuals (e<sub>i</sub> = b<sub>i</sub> − p<sub>i</sub>)",
                line=dict(color=RESIDUAL_CRIMSON, width=1.6, dash="dot"),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_line,
                y=y_line,
                mode="lines",
                name="OLS Best-Fit Line (p = A x̂)",
                line=dict(color=PRIMARY_BLUE, width=3),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=model.b,
                mode="markers",
                name="Observed Data (b)",
                marker=dict(size=10, color=OBSERVED_SLATE, line=dict(width=1.5, color="#FFFFFF")),
                hovertemplate=f"{x_label}: %{{x:.3f}}<br>{y_label}: %{{y:.3f}}<extra>Observed</extra>",
            )
        )

        if pred_X_2d is not None and pred_y is not None:
            fig.add_trace(
                go.Scatter(
                    x=pred_X_2d[:, 0],
                    y=pred_y,
                    mode="markers",
                    name="Extrapolated Prediction (ŷ)",
                    marker=dict(size=12, symbol="diamond", color=PREDICTION_EMERALD, line=dict(width=1.5, color="#064E3B")),
                    hovertemplate=f"{x_label}: %{{x:.3f}}<br>Predicted {y_label} (ŷ): %{{y:.3f}}<extra>Prediction</extra>",
                )
            )

        _apply_plotly_scientific_layout(
            fig,
            title=f"OLS Regression Fit — {format_equation_unicode(model, 2)}",
            xaxis_title=x_label,
            yaxis_title=y_label,
            height=440,
        )
    else:
        b_min = float(min(np.min(model.b), np.min(model.b_hat)))
        b_max = float(max(np.max(model.b), np.max(model.b_hat)))
        pad = max((b_max - b_min) * 0.08, 0.5)
        ideal = np.linspace(b_min - pad, b_max + pad, 100)

        fig.add_trace(
            go.Scatter(
                x=ideal,
                y=ideal,
                mode="lines",
                name="45° Ideal Line (p = b)",
                line=dict(color=GRID_MUTED, width=2, dash="dash"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=model.b,
                y=model.b_hat,
                mode="markers",
                name="Orthogonal Projection (p = A x̂)",
                marker=dict(
                    size=10,
                    color=PRIMARY_BLUE,
                    line=dict(width=1.3, color=OBSERVED_SLATE),
                ),
                text=[f"Observation #{i + 1}<br>Residual e<sub>i</sub> = {e:.3f}" for i, e in enumerate(model.error)],
                hovertemplate=f"Observed {y_label} (b): %{{x:.3f}}<br>Projected (p): %{{y:.3f}}<br>%{{text}}<extra></extra>",
            )
        )
        _apply_plotly_scientific_layout(
            fig,
            title=f"Observed (b) vs. Orthogonal Projection (p = A x̂)  ·  R<sup>2</sup> = {model.r2:.4f}",
            xaxis_title=f"Observed {y_label} (b)",
            yaxis_title=f"Projected {y_label} (p = A x̂)",
            height=440,
        )

    return fig


def plot_3d_hyperplane(
    model: LeastSquaresRegression,
    feature_names: Sequence[str] | None = None,
    y_label: str = "Target y",
    pred_X: np.ndarray | None = None,
    pred_y: np.ndarray | None = None,
) -> go.Figure | None:
    """Render translucent blue 3D best-fit plane in R^3 when k == 2 features."""
    if model.X_raw.shape[1] != 2:
        return None

    names = _resolve_feature_names(model, feature_names)
    pred_X_2d = _normalize_pred_x(pred_X)
    x1, x2 = model.X_raw[:, 0], model.X_raw[:, 1]
    f1, f2 = names[0], names[1]

    x1_min, x1_max = float(np.min(x1)), float(np.max(x1))
    x2_min, x2_max = float(np.min(x2)), float(np.max(x2))
    if pred_X_2d is not None:
        x1_min, x1_max = min(x1_min, float(np.min(pred_X_2d[:, 0]))), max(x1_max, float(np.max(pred_X_2d[:, 0])))
        x2_min, x2_max = min(x2_min, float(np.min(pred_X_2d[:, 1]))), max(x2_max, float(np.max(pred_X_2d[:, 1])))

    pad1 = max((x1_max - x1_min) * 0.05, 0.5)
    pad2 = max((x2_max - x2_min) * 0.05, 0.5)
    g1 = np.linspace(x1_min - pad1, x1_max + pad1, 25)
    g2 = np.linspace(x2_min - pad2, x2_max + pad2, 25)
    G1, G2 = np.meshgrid(g1, g2)
    Z_plane = model.predict(np.column_stack((G1.ravel(), G2.ravel()))).reshape(G1.shape)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=G1,
            y=G2,
            z=Z_plane,
            colorscale=[[0, "#93C5FD"], [1, PRIMARY_BLUE]],
            opacity=0.55,
            showscale=False,
            name="Regression Plane Col(A)",
        )
    )

    rx, ry, rz = [], [], []
    for xi1, xi2, yi, yhi in zip(x1, x2, model.b, model.b_hat):
        rx.extend([float(xi1), float(xi1), None])
        ry.extend([float(xi2), float(xi2), None])
        rz.extend([float(yi), float(yhi), None])

    fig.add_trace(
        go.Scatter3d(
            x=rx,
            y=ry,
            z=rz,
            mode="lines",
            name="Residuals (e = b − p)",
            line=dict(color=RESIDUAL_CRIMSON, width=4),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=x1,
            y=x2,
            z=model.b,
            mode="markers",
            name="Observed Data (b)",
            marker=dict(size=6, color=OBSERVED_SLATE, line=dict(width=1, color="#FFFFFF")),
        )
    )

    if pred_X_2d is not None and pred_y is not None:
        fig.add_trace(
            go.Scatter3d(
                x=pred_X_2d[:, 0],
                y=pred_X_2d[:, 1],
                z=pred_y,
                mode="markers",
                name="Predicted (ŷ)",
                marker=dict(size=8, symbol="diamond", color=PREDICTION_EMERALD),
            )
        )

    fig.update_layout(
        title=dict(text="3D Regression Hyperplane & Residual Drop-Lines", font=dict(size=15, color=OBSERVED_SLATE)),
        template="plotly_white",
        autosize=True,
        paper_bgcolor="#FFFFFF",
        font=dict(color=OBSERVED_SLATE, size=11),
        scene=dict(
            xaxis=dict(title=f1, **_LIGHT_SCENE_AXIS),
            yaxis=dict(title=f2, **_LIGHT_SCENE_AXIS),
            zaxis=dict(title=y_label, **_LIGHT_SCENE_AXIS),
        ),
        margin=dict(l=0, r=0, t=56, b=0),
        height=480,
    )
    return fig


def plot_column_space_projection(model: LeastSquaresRegression) -> go.Figure:
    """Interactive 3D subspace visualization of b = p + e with p in Col(A) and e in N(A^T)."""
    norm_p = float(np.linalg.norm(model.b_hat))
    norm_e = float(np.linalg.norm(model.error))
    norm_b = float(np.linalg.norm(model.b))

    scale = max(norm_b, 1e-6)
    p_len = (norm_p / scale) * 3.0
    e_len = max((norm_e / scale) * 3.0, 0.25 if norm_e > 1e-9 else 0.0)

    p_vec = np.array([0.8 * p_len, 0.6 * p_len, 0.0])
    e_vec = np.array([0.0, 0.0, e_len])
    b_vec = p_vec + e_vec

    grid = np.linspace(-0.5, 3.2, 12)
    GX, GY = np.meshgrid(grid, grid)
    GZ = np.zeros_like(GX)

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=GX,
            y=GY,
            z=GZ,
            colorscale=[[0, "#F1F5F9"], [1, BORDER_LIGHT]],
            opacity=0.70,
            showscale=False,
            name="Column Space Col(A)",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[0, p_vec[0]],
            y=[0, p_vec[1]],
            z=[0, 0],
            mode="lines+markers+text",
            name=f"Projection p = A x̂ (‖p‖ = {norm_p:.2f})",
            text=["Origin", "p = A x̂"],
            textposition="bottom right",
            line=dict(color=PRIMARY_BLUE, width=7),
            marker=dict(size=5, color=PRIMARY_BLUE),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[0, b_vec[0]],
            y=[0, b_vec[1]],
            z=[0, b_vec[2]],
            mode="lines+markers+text",
            name=f"Observed Vector b (‖b‖ = {norm_b:.2f})",
            text=["", "b = p + e"],
            textposition="top center",
            line=dict(color=OBSERVED_SLATE, width=6, dash="dash"),
            marker=dict(size=6, color=OBSERVED_SLATE),
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=[p_vec[0], b_vec[0]],
            y=[p_vec[1], b_vec[1]],
            z=[0, b_vec[2]],
            mode="lines+markers+text",
            name=f"Residual e = b − p (‖e‖ = {norm_e:.2f}, A<sup>T</sup>e = 0)",
            text=["", "e ⊥ Col(A)"],
            textposition="middle right",
            line=dict(color=RESIDUAL_CRIMSON, width=7),
            marker=dict(size=5, color=RESIDUAL_CRIMSON),
        )
    )

    if e_len > 0.1 and p_len > 0.2:
        u_p = p_vec / np.linalg.norm(p_vec)
        step = min(0.25, p_len * 0.2, e_len * 0.4)
        c1 = p_vec - u_p * step
        c2 = c1 + np.array([0, 0, step])
        c3 = p_vec + np.array([0, 0, step])
        fig.add_trace(
            go.Scatter3d(
                x=[c1[0], c2[0], c3[0]],
                y=[c1[1], c2[1], c3[1]],
                z=[c1[2], c2[2], c3[2]],
                mode="lines",
                name="90° Orthogonality (A<sup>T</sup>e = 0)",
                line=dict(color=PREDICTION_EMERALD, width=4),
            )
        )

    angle_deg = float(np.degrees(np.arccos(np.clip(norm_p / max(norm_b, 1e-12), -1.0, 1.0))))
    fig.update_layout(
        title=dict(
            text=f"Orthogonal Projection onto Col(A)  ·  θ = {angle_deg:.2f}°",
            font=dict(size=15, color=OBSERVED_SLATE),
        ),
        template="plotly_white",
        autosize=True,
        paper_bgcolor="#FFFFFF",
        font=dict(color=OBSERVED_SLATE, size=11),
        scene=dict(
            xaxis=dict(title="Col(A) Basis u₁", showbackground=False, gridcolor=BORDER_LIGHT, zerolinecolor=GRID_MUTED),
            yaxis=dict(title="Col(A) Basis u₂", showbackground=False, gridcolor=BORDER_LIGHT, zerolinecolor=GRID_MUTED),
            zaxis=dict(
                title="Left Nullspace N(Aᵀ) [e]",
                showbackground=False,
                gridcolor=BORDER_LIGHT,
                zerolinecolor=GRID_MUTED,
            ),
        ),
        margin=dict(l=0, r=0, t=56, b=0),
        height=480,
    )
    return fig


def plot_residuals(model: LeastSquaresRegression, y_unit: str = "") -> go.Figure:
    """Bar chart of e_i = b_i - p_i (#2563EB positive, #E11D48 negative) with shaded +/- RMSE bounds (#DBEAFE)."""
    unit_suffix = f" ({y_unit})" if y_unit else ""
    indices = np.arange(1, len(model.b) + 1)

    fig = go.Figure()
    if model.rmse > 0:
        fig.add_hrect(
            y0=-model.rmse,
            y1=model.rmse,
            fillcolor=RMSE_BAND_FILL,
            opacity=0.65,
            line_width=0,
            annotation_text=f"± RMSE ({model.rmse:.2f}{unit_suffix})",
            annotation_position="top right",
            annotation_font_color=OBSERVED_SLATE,
        )

    fig.add_hline(y=0, line_dash="dash", line_color=GRID_MUTED, line_width=1.5)
    fig.add_trace(
        go.Bar(
            x=indices,
            y=model.error,
            name="Residual e<sub>i</sub> = b<sub>i</sub> − p<sub>i</sub>",
            marker_color=[PRIMARY_BLUE if err >= 0 else RESIDUAL_CRIMSON for err in model.error],
            hovertemplate=f"Observation #%{{x}}<br>Residual e<sub>i</sub>: %{{y:.4f}}{unit_suffix}<extra></extra>",
        )
    )

    _apply_plotly_scientific_layout(
        fig,
        title="Residual Diagnostics (e<sub>i</sub> = b<sub>i</sub> − p<sub>i</sub>) with ± RMSE Bounds",
        xaxis_title="Observation Index (i)",
        yaxis_title=f"Residual e<sub>i</sub>{unit_suffix}",
        height=340,
        show_legend=False,
    )
    return fig


def _fig_to_png(fig: plt.Figure, dpi: int = 300) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def _style_ieee_axis(fig: plt.Figure, ax: plt.Axes, grid_axis: str = "both") -> None:
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    ax.grid(True, axis=grid_axis, linestyle="--", alpha=0.65, color=BORDER_LIGHT)
    ax.set_axisbelow(True)
    ax.tick_params(colors=OBSERVED_SLATE, labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_color(GRID_MUTED)
    ax.spines["left"].set_color(GRID_MUTED)


def export_ieee_figures(
    model: LeastSquaresRegression,
    title: str = "OLS Calibration",
    feature_names: Sequence[str] | None = None,
    y_label: str = "Target y",
    y_unit: str = "",
    decimals: int = 2,
    pred_X: np.ndarray | None = None,
    pred_y: np.ndarray | None = None,
) -> Tuple[bytes, bytes]:
    """Generate 300-DPI IEEE/SIAM-style Matplotlib PNG figures (Fit + Residual Diagnostics)."""
    names = _resolve_feature_names(model, feature_names)
    k = model.X_raw.shape[1]
    pred_X_2d = _normalize_pred_x(pred_X)
    unit_suffix = f" ({y_unit})" if y_unit else ""

    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "stix"}):
        # Figure 1: Regression Fit / Calibration
        fig1, ax1 = plt.subplots(figsize=(7.2, 4.6))
        _style_ieee_axis(fig1, ax1, grid_axis="both")

        if k == 1:
            x_vals = model.X_raw[:, 0]
            x_label = names[0]
            x_min, x_max = float(np.min(x_vals)), float(np.max(x_vals))
            if pred_X_2d is not None:
                x_min = min(x_min, float(np.min(pred_X_2d[:, 0])))
                x_max = max(x_max, float(np.max(pred_X_2d[:, 0])))
            pad = max((x_max - x_min) * 0.1, 0.5)
            x_line = np.linspace(x_min - pad, x_max + pad, 200)
            y_line = model.predict(x_line)

            for idx, (xi, yi, yhi) in enumerate(zip(x_vals, model.b, model.b_hat)):
                ax1.plot(
                    [xi, xi],
                    [yi, yhi],
                    color=RESIDUAL_CRIMSON,
                    linestyle=":",
                    linewidth=1.5,
                    label=r"Residuals ($e_i = b_i - p_i$)" if idx == 0 else None,
                )
            ax1.plot(
                x_line,
                y_line,
                color=PRIMARY_BLUE,
                linewidth=2.3,
                label=r"OLS Best-Fit ($p = A\hat{x}$)",
            )
            ax1.scatter(
                x_vals,
                model.b,
                color=OBSERVED_SLATE,
                edgecolors="#FFFFFF",
                linewidths=1.0,
                s=64,
                zorder=4,
                label=r"Observed ($b$)",
            )

            if pred_X_2d is not None and pred_y is not None:
                ax1.scatter(
                    pred_X_2d[:, 0],
                    pred_y,
                    color=PREDICTION_EMERALD,
                    edgecolors="#064E3B",
                    linewidths=1.0,
                    marker="D",
                    s=72,
                    zorder=5,
                    label=r"Extrapolated ($\hat{y}$)",
                )

            ax1.text(
                0.03,
                0.95,
                rf"${format_equation_latex(model, decimals)}$",
                transform=ax1.transAxes,
                fontsize=10.5,
                verticalalignment="top",
                color=OBSERVED_SLATE,
                bbox=dict(
                    boxstyle="round,pad=0.4",
                    facecolor="#F8FAFC",
                    edgecolor=BORDER_LIGHT,
                ),
            )
            ax1.set_xlabel(x_label, fontsize=10.5, color=OBSERVED_SLATE)
            ax1.set_ylabel(y_label, fontsize=10.5, color=OBSERVED_SLATE)
        else:
            b_min = float(min(np.min(model.b), np.min(model.b_hat)))
            b_max = float(max(np.max(model.b), np.max(model.b_hat)))
            pad = max((b_max - b_min) * 0.1, 0.5)
            ideal = np.linspace(b_min - pad, b_max + pad, 100)
            ax1.plot(
                ideal,
                ideal,
                color=GRID_MUTED,
                linestyle="--",
                linewidth=1.5,
                label=r"$45^\circ$ Ideal Line ($p = b$)",
            )
            ax1.scatter(
                model.b,
                model.b_hat,
                color=PRIMARY_BLUE,
                edgecolors=OBSERVED_SLATE,
                linewidths=0.9,
                s=64,
                zorder=4,
                label=r"Orthogonal Projection ($p = A\hat{x}$)",
            )
            ax1.set_xlabel(f"Observed {y_label} (b)", fontsize=10.5, color=OBSERVED_SLATE)
            ax1.set_ylabel(r"Projected " + f"{y_label} " + r"($p = A\hat{x}$)", fontsize=10.5, color=OBSERVED_SLATE)

        ax1.set_title(
            rf"{title} — OLS Fit ($R^2 = {model.r2:.4f}$)",
            fontsize=11.5,
            fontweight="bold",
            color=OBSERVED_SLATE,
        )
        ax1.legend(
            loc="lower right" if k == 1 else "best",
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor=BORDER_LIGHT,
            labelcolor=OBSERVED_SLATE,
            fontsize=9,
        )
        fit_png = _fig_to_png(fig1, dpi=300)

        # Figure 2: Residual Diagnostics
        fig2, ax2 = plt.subplots(figsize=(7.2, 4.4))
        _style_ieee_axis(fig2, ax2, grid_axis="y")
        idx_arr = np.arange(1, len(model.b) + 1)

        if model.rmse > 0:
            ax2.axhspan(
                -model.rmse,
                model.rmse,
                color=RMSE_BAND_FILL,
                alpha=0.65,
                label=rf"$\pm$ RMSE ({model.rmse:.{decimals}f}{unit_suffix})",
            )
        ax2.axhline(0, color=GRID_MUTED, linestyle="--", linewidth=1.3)
        colors = [PRIMARY_BLUE if e >= 0 else RESIDUAL_CRIMSON for e in model.error]
        ax2.bar(idx_arr, model.error, color=colors, edgecolor=OBSERVED_SLATE, linewidth=0.6, alpha=0.92)
        ax2.set_title(
            rf"{title} — Residual Diagnostics ($A^T e = 0$)",
            fontsize=11.5,
            fontweight="bold",
            color=OBSERVED_SLATE,
        )
        ax2.set_xlabel("Observation Index (i)", fontsize=10.5, color=OBSERVED_SLATE)
        ax2.set_ylabel(rf"Residual $e_i${unit_suffix}", fontsize=10.5, color=OBSERVED_SLATE)
        if model.rmse > 0:
            ax2.legend(
                loc="upper right",
                frameon=True,
                facecolor="#FFFFFF",
                edgecolor=BORDER_LIGHT,
                labelcolor=OBSERVED_SLATE,
                fontsize=9,
            )
        res_png = _fig_to_png(fig2, dpi=300)

    return fit_png, res_png
