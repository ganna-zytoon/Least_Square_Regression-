"""
Interactive WebGL Visual Theater ("Behind the Scenes") for OLS Regression.

Provides three browser-native Plotly animations & geometric diagnostics with zero
system dependencies (runs identically locally and on Streamlit Community Cloud):
  1. animate_orthogonal_projection_3d: 30-frame 3D subspace sweep locking at 90 deg (A^T e = 0).
  2. animate_squared_errors: 25-frame geometric squared-error area minimization (SSE).
  3. plot_pythagorean_and_projector: Pythagorean energy decomposition ||b||^2 = ||p||^2 + ||e||^2
     alongside the Orthogonal Projection Matrix P = A(A^T A)^{-1} A^T heatmap.
"""

from __future__ import annotations

from typing import List, Sequence
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.regression_model import LeastSquaresRegression

PRIMARY_BLUE = "#2563EB"
OBSERVED_SLATE = "#0F172A"
RESIDUAL_CRIMSON = "#E11D48"
PREDICTION_EMERALD = "#059669"
BORDER_LIGHT = "#E2E8F0"
GRID_MUTED = "#94A3B8"


def _animation_controls(frame_ms: int = 90) -> List[dict]:
    """Return standard Clean Light Scientific Play / Pause buttons for Plotly frames."""
    return [
        dict(
            type="buttons",
            showactive=False,
            direction="left",
            x=0.0,
            y=1.15,
            xanchor="left",
            yanchor="top",
            pad=dict(r=8, t=0),
            bgcolor="#F8FAFC",
            bordercolor=BORDER_LIGHT,
            font=dict(color=OBSERVED_SLATE, size=12),
            buttons=[
                dict(
                    label="▶ Play Animation",
                    method="animate",
                    args=[
                        None,
                        dict(
                            frame=dict(duration=frame_ms, redraw=True),
                            transition=dict(duration=0),
                            fromcurrent=True,
                            mode="immediate",
                        ),
                    ],
                ),
                dict(
                    label="⏸ Pause",
                    method="animate",
                    args=[
                        [None],
                        dict(
                            frame=dict(duration=0, redraw=False),
                            transition=dict(duration=0),
                            mode="immediate",
                        ),
                    ],
                ),
            ],
        )
    ]


def animate_orthogonal_projection_3d(model: LeastSquaresRegression) -> go.Figure:
    """
    Build a 30-frame 3D subspace animation showing candidate Ax^(t) sweeping across Col(A)
    until e^(t) = b - Ax^(t) locks orthogonally (90 deg, A^T e = 0) onto p = A x_hat.
    """
    n_frames = 30
    norm_p = float(np.linalg.norm(model.b_hat))
    norm_e = float(np.linalg.norm(model.error))
    norm_b = float(np.linalg.norm(model.b))

    scale = max(norm_b, 1e-6)
    p_len = max((norm_p / scale) * 3.0, 0.35)
    e_len = max((norm_e / scale) * 3.0, 0.30 if norm_e > 1e-9 else 0.0)

    p_opt = np.array([0.8 * p_len, 0.6 * p_len, 0.0])
    e_opt = np.array([0.0, 0.0, e_len])
    b_vec = p_opt + e_opt

    # Initial oblique candidate inside Col(A) (z = 0 plane)
    p_start = np.array([0.12 * p_len, 1.18 * p_len, 0.0])
    lateral_arc = np.array([0.52 * p_len, -0.38 * p_len, 0.0])

    grid = np.linspace(-0.6, max(3.3, p_len * 1.35), 12)
    GX, GY = np.meshgrid(grid, grid)
    GZ = np.zeros_like(GX)

    def _candidate_at(step_idx: int) -> np.ndarray:
        tau = step_idx / (n_frames - 1)
        s = 1.0 - (1.0 - tau) ** 2
        return (1.0 - s) * p_start + s * p_opt + np.sin(np.pi * s) * lateral_arc * (1.0 - tau)

    def _corner_coords(visible: bool) -> tuple[list[float], list[float], list[float]]:
        if not visible or e_len <= 0.05 or p_len <= 0.15:
            return [0.0], [0.0], [0.0]
        u_p = p_opt / np.linalg.norm(p_opt)
        step = min(0.26, p_len * 0.2, e_len * 0.42)
        c1 = p_opt - u_p * step
        c2 = c1 + np.array([0.0, 0.0, step])
        c3 = p_opt + np.array([0.0, 0.0, step])
        return [float(c1[0]), float(c2[0]), float(c3[0])], [float(c1[1]), float(c2[1]), float(c3[1])], [float(c1[2]), float(c2[2]), float(c3[2])]

    p0 = _candidate_at(0)

    fig = go.Figure(
        data=[
            # Trace 0: Static Column Space Plane Col(A)
            go.Surface(
                x=GX,
                y=GY,
                z=GZ,
                colorscale=[[0, "#F1F5F9"], [1, BORDER_LIGHT]],
                opacity=0.72,
                showscale=False,
                name="Column Space Col(A)",
                hoverinfo="skip",
            ),
            # Trace 1: Static Observed Vector b
            go.Scatter3d(
                x=[0.0, float(b_vec[0])],
                y=[0.0, float(b_vec[1])],
                z=[0.0, float(b_vec[2])],
                mode="lines+markers+text",
                name=f"Observed b (‖b‖ = {norm_b:.2f})",
                text=["Origin", "b (Observed)"],
                textposition="top center",
                line=dict(color=OBSERVED_SLATE, width=6, dash="dash"),
                marker=dict(size=5, color=OBSERVED_SLATE),
            ),
            # Trace 2: Static ghost target marker for optimal p = A x_hat
            go.Scatter3d(
                x=[float(p_opt[0])],
                y=[float(p_opt[1])],
                z=[0.0],
                mode="markers+text",
                name=f"Optimal Target p = A x̂ (‖p‖ = {norm_p:.2f})",
                text=["p = A x̂"],
                textposition="bottom right",
                marker=dict(size=6, color=PRIMARY_BLUE, symbol="circle-open", line=dict(width=2, color=PRIMARY_BLUE)),
            ),
            # Trace 3: Animated Candidate Vector Ax^(t) in Col(A)
            go.Scatter3d(
                x=[0.0, float(p0[0])],
                y=[0.0, float(p0[1])],
                z=[0.0, 0.0],
                mode="lines+markers+text",
                name="Candidate A x(t) ∈ Col(A)",
                text=["", "A x(t)"],
                textposition="bottom left",
                line=dict(color=PRIMARY_BLUE, width=7),
                marker=dict(size=5, color=PRIMARY_BLUE),
            ),
            # Trace 4: Animated Elastic Residual Vector e^(t) = b - Ax^(t)
            go.Scatter3d(
                x=[float(p0[0]), float(b_vec[0])],
                y=[float(p0[1]), float(b_vec[1])],
                z=[0.0, float(b_vec[2])],
                mode="lines+markers+text",
                name="Residual e(t) = b − A x(t)",
                text=["", "e(t) (Oblique)"],
                textposition="middle right",
                line=dict(color=RESIDUAL_CRIMSON, width=7),
                marker=dict(size=5, color=RESIDUAL_CRIMSON),
            ),
            # Trace 5: Animated 90-degree orthogonality corner (appears on final lock frame)
            go.Scatter3d(
                x=[0.0],
                y=[0.0],
                z=[0.0],
                mode="lines",
                name="90° Orthogonality Lock (Aᵀe = 0)",
                line=dict(color=PREDICTION_EMERALD, width=5),
                showlegend=True,
            ),
        ]
    )

    frames: List[go.Frame] = []
    slider_steps: List[dict] = []

    for idx in range(n_frames):
        pt = _candidate_at(idx)
        et = b_vec - pt
        is_locked = idx == n_frames - 1

        # Elevation angle between e^(t) and the z=0 plane Col(A)
        et_norm = max(float(np.linalg.norm(et)), 1e-12)
        angle_to_plane = float(np.degrees(np.arcsin(np.clip(abs(et[2]) / et_norm, 0.0, 1.0)))) if e_len > 0 else 90.0
        res_color = PREDICTION_EMERALD if is_locked else RESIDUAL_CRIMSON
        res_label = "e ⊥ Col(A) (90° LOCKED)" if is_locked else f"e(t) ({angle_to_plane:.1f}°)"
        cand_label = "p = A x̂" if is_locked else "A x(t)"
        cx, cy, cz = _corner_coords(is_locked)

        frame_name = f"f3d_{idx}"
        frames.append(
            go.Frame(
                name=frame_name,
                traces=[3, 4, 5],
                data=[
                    go.Scatter3d(
                        x=[0.0, float(pt[0])],
                        y=[0.0, float(pt[1])],
                        z=[0.0, 0.0],
                        text=["", cand_label],
                        line=dict(color=PRIMARY_BLUE, width=7),
                        marker=dict(size=6 if is_locked else 5, color=PRIMARY_BLUE),
                    ),
                    go.Scatter3d(
                        x=[float(pt[0]), float(b_vec[0])],
                        y=[float(pt[1]), float(b_vec[1])],
                        z=[0.0, float(b_vec[2])],
                        text=["", res_label],
                        line=dict(color=res_color, width=8 if is_locked else 6),
                        marker=dict(size=6 if is_locked else 5, color=res_color),
                    ),
                    go.Scatter3d(
                        x=cx,
                        y=cy,
                        z=cz,
                        line=dict(color=PREDICTION_EMERALD, width=5),
                    ),
                ],
            )
        )
        step_lbl = "90° Lock" if is_locked else f"{idx + 1}"
        slider_steps.append(
            dict(
                method="animate",
                label=step_lbl,
                args=[
                    [frame_name],
                    dict(frame=dict(duration=0, redraw=True), transition=dict(duration=0), mode="immediate"),
                ],
            )
        )

    fig.frames = frames
    fig.update_layout(
        title=dict(
            text="Scene 1 — 3D Subspace Projection Sweep & 90° Orthogonality Lock (A<sup>T</sup>e = 0)",
            font=dict(size=15, color=OBSERVED_SLATE),
        ),
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        font=dict(color=OBSERVED_SLATE, size=11),
        updatemenus=_animation_controls(frame_ms=85),
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="Sweep Step: ", font=dict(size=12, color=OBSERVED_SLATE)),
                pad=dict(t=12, b=8),
                steps=slider_steps,
            )
        ],
        scene=dict(
            xaxis=dict(title="Col(A) Basis u₁", backgroundcolor="#F8FAFC", gridcolor=BORDER_LIGHT, zerolinecolor=GRID_MUTED),
            yaxis=dict(title="Col(A) Basis u₂", backgroundcolor="#F8FAFC", gridcolor=BORDER_LIGHT, zerolinecolor=GRID_MUTED),
            zaxis=dict(
                title="Left Nullspace N(Aᵀ) [e]",
                backgroundcolor="#F8FAFC",
                gridcolor=BORDER_LIGHT,
                zerolinecolor=GRID_MUTED,
                range=[-0.15, max(e_len * 1.45, 0.9)],
            ),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1.0, font=dict(size=10.5)),
        margin=dict(l=0, r=0, t=88, b=10),
        height=520,
    )
    return fig


def animate_squared_errors(
    model: LeastSquaresRegression,
    feature_names: Sequence[str] | None = None,
    y_label: str = "Target y",
) -> go.Figure:
    """
    Build a 25-frame animation of geometric squared-error minimization:
      - When k == 1: candidate line rotates around centroid (x_bar, y_bar) toward y_hat = x_0 + x_1 x,
        drawing filled geometric squares of side |e_i| shrinking to minimum total area (SSE).
      - When k >= 2: candidate projection p^(t) converges from mean vector y_bar*1 toward p = A x_hat.
    """
    n_frames = 25
    k = model.X_raw.shape[1]
    m = model.b.size

    if k == 1:
        x_all = model.X_raw[:, 0]
        y_all = model.b
        x_name = feature_names[0] if (feature_names and len(feature_names) >= 1) else "x"

        # Subsample up to 28 evenly spaced points for crisp square polygons when m is large
        if m > 28:
            vis_idx = np.linspace(0, m - 1, 28, dtype=int)
        else:
            vis_idx = np.arange(m)
        x_vis = x_all[vis_idx]
        y_vis = y_all[vis_idx]

        if model.add_intercept:
            opt_x0, opt_x1 = float(model.x_hat[0]), float(model.x_hat[1])
            pivot_x, pivot_y = float(np.mean(x_all)), float(np.mean(y_all))
        else:
            opt_x0, opt_x1 = 0.0, float(model.x_hat[0])
            pivot_x, pivot_y = 0.0, 0.0

        start_slope = opt_x1 * 0.18 if abs(opt_x1) > 1e-4 else 1.25

        x_min, x_max = float(np.min(x_all)), float(np.max(x_all))
        x_span = max(x_max - x_min, 1.0)
        x_pad = x_span * 0.22
        x_line = np.linspace(x_min - x_pad * 0.6, x_max + x_pad * 0.9, 120)

        # Compute y-range across initial and optimal candidate lines for stable axes
        y_init_all = pivot_y + start_slope * (x_all - pivot_x)
        y_low = float(min(np.min(y_all), np.min(model.b_hat), np.min(y_init_all)))
        y_high = float(max(np.max(y_all), np.max(model.b_hat), np.max(y_init_all)))
        y_span = max(y_high - y_low, 1.0)
        y_pad = y_span * 0.14

        # Aspect ratio scaling so residual polygons appear as true geometric squares on screen
        x_total_range = x_span + 1.5 * x_pad
        y_total_range = y_span + 2.0 * y_pad
        dx_per_dy = (x_total_range / y_total_range) * 0.56

        def _squares_and_line(step_idx: int):
            tau = step_idx / (n_frames - 1)
            s = 1.0 - (1.0 - tau) ** 2
            slope = (1.0 - s) * start_slope + s * opt_x1
            intercept = pivot_y - slope * pivot_x if model.add_intercept else 0.0

            y_line_t = intercept + slope * x_line
            y_pred_all = intercept + slope * x_all
            sse_t = float(np.sum((y_all - y_pred_all) ** 2))

            sq_x: List[float | None] = []
            sq_y: List[float | None] = []
            seg_x: List[float | None] = []
            seg_y: List[float | None] = []

            for xi, yi in zip(x_vis, y_vis):
                yhi = intercept + slope * xi
                err = float(yi - yhi)
                side_x = abs(err) * dx_per_dy
                direction = 1.0 if err >= 0 else -1.0
                x_outer = float(xi) + direction * side_x

                sq_x.extend([float(xi), x_outer, x_outer, float(xi), float(xi), None])
                sq_y.extend([float(yhi), float(yhi), float(yi), float(yi), float(yhi), None])

                seg_x.extend([float(xi), float(xi), None])
                seg_y.extend([float(yhi), float(yi), None])

            return y_line_t, sq_x, sq_y, seg_x, seg_y, sse_t, slope

        y_line0, sq_x0, sq_y0, seg_x0, seg_y0, sse0, _ = _squares_and_line(0)

        fig = go.Figure(
            data=[
                # Trace 0: Filled Geometric Error Squares (area proportional to e_i^2)
                go.Scatter(
                    x=sq_x0,
                    y=sq_y0,
                    mode="lines",
                    fill="toself",
                    fillcolor="rgba(225, 29, 72, 0.16)",
                    line=dict(color=RESIDUAL_CRIMSON, width=1.2),
                    name="Squared Error Areas (e<sub>i</sub><sup>2</sup>)",
                    hoverinfo="skip",
                ),
                # Trace 1: Residual segments
                go.Scatter(
                    x=seg_x0,
                    y=seg_y0,
                    mode="lines",
                    line=dict(color=RESIDUAL_CRIMSON, width=1.8, dash="dot"),
                    name="Residuals (e<sub>i</sub> = b<sub>i</sub> − p<sub>i</sub>)",
                    hoverinfo="skip",
                ),
                # Trace 2: Rotating Candidate Line
                go.Scatter(
                    x=x_line,
                    y=y_line0,
                    mode="lines",
                    line=dict(color=PRIMARY_BLUE, width=3),
                    name="Candidate Line → OLS Fit (p = A x̂)",
                ),
                # Trace 3: Observed Data Points
                go.Scatter(
                    x=x_all,
                    y=y_all,
                    mode="markers",
                    marker=dict(size=9, color=OBSERVED_SLATE, line=dict(width=1.5, color="#FFFFFF")),
                    name="Observed Data (b)",
                ),
                # Trace 4: Centroid Pivot Marker
                go.Scatter(
                    x=[pivot_x],
                    y=[pivot_y],
                    mode="markers",
                    marker=dict(size=11, symbol="cross", color=PREDICTION_EMERALD, line=dict(width=1.5, color="#064E3B")),
                    name="Centroid Pivot (x̄, b̄)" if model.add_intercept else "Origin Pivot (0, 0)",
                ),
            ]
        )

        frames = []
        slider_steps = []
        for idx in range(n_frames):
            y_lt, sq_xt, sq_yt, seg_xt, seg_yt, sse_t, _ = _squares_and_line(idx)
            is_opt = idx == n_frames - 1
            sq_fill = "rgba(5, 150, 105, 0.20)" if is_opt else "rgba(225, 29, 72, 0.16)"
            sq_stroke = PREDICTION_EMERALD if is_opt else RESIDUAL_CRIMSON
            fname = f"fsq_{idx}"

            frames.append(
                go.Frame(
                    name=fname,
                    traces=[0, 1, 2],
                    data=[
                        go.Scatter(
                            x=sq_xt,
                            y=sq_yt,
                            fillcolor=sq_fill,
                            line=dict(color=sq_stroke, width=1.6 if is_opt else 1.2),
                        ),
                        go.Scatter(
                            x=seg_xt,
                            y=seg_yt,
                            line=dict(color=sq_stroke, width=1.8, dash="dot"),
                        ),
                        go.Scatter(
                            x=x_line,
                            y=y_lt,
                            line=dict(color=PRIMARY_BLUE, width=3.5 if is_opt else 3.0),
                        ),
                    ],
                    layout=go.Layout(
                        title_text=(
                            f"Scene 2 — Geometric Least Squares Minimization  ·  "
                            f"Current Total Area SSE = {sse_t:.2f}"
                            + (" (MINIMUM REACHED)" if is_opt else "")
                        )
                    ),
                )
            )
            slider_steps.append(
                dict(
                    method="animate",
                    label="Min SSE" if is_opt else f"{idx + 1}",
                    args=[[fname], dict(frame=dict(duration=0, redraw=True), transition=dict(duration=0), mode="immediate")],
                )
            )

        fig.frames = frames
        fig.update_layout(
            title=dict(
                text=f"Scene 2 — Geometric Least Squares Minimization  ·  Current Total Area SSE = {sse0:.2f}",
                font=dict(size=15, color=OBSERVED_SLATE),
            ),
            xaxis_title=x_name,
            yaxis_title=y_label,
            template="plotly_white",
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(color=OBSERVED_SLATE, size=12),
            xaxis=dict(range=[x_min - x_pad * 0.6, x_max + x_pad * 0.9], gridcolor=BORDER_LIGHT, linecolor=GRID_MUTED),
            yaxis=dict(range=[y_low - y_pad, y_high + y_pad], gridcolor=BORDER_LIGHT, linecolor=GRID_MUTED),
            updatemenus=_animation_controls(frame_ms=95),
            sliders=[
                dict(
                    active=0,
                    currentvalue=dict(prefix="Rotation Step: ", font=dict(size=12, color=OBSERVED_SLATE)),
                    pad=dict(t=16, b=6),
                    steps=slider_steps,
                )
            ],
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
            margin=dict(l=52, r=20, t=92, b=52),
            height=480,
        )
        return fig

    # Multi-feature (k >= 2): Animate candidate projection p^(t) converging toward p = A x_hat
    b_mean_vec = np.full_like(model.b, float(np.mean(model.b)))
    b_min = float(min(np.min(model.b), np.min(model.b_hat), np.min(b_mean_vec)))
    b_max = float(max(np.max(model.b), np.max(model.b_hat), np.max(b_mean_vec)))
    pad = max((b_max - b_min) * 0.1, 0.5)
    ideal = np.linspace(b_min - pad, b_max + pad, 100)

    def _proj_at(step_idx: int):
        tau = step_idx / (n_frames - 1)
        s = 1.0 - (1.0 - tau) ** 2
        p_t = (1.0 - s) * b_mean_vec + s * model.b_hat
        sse_t = float(np.sum((model.b - p_t) ** 2))
        rx, ry = [], []
        for bi, pi in zip(model.b, p_t):
            rx.extend([float(bi), float(bi), None])
            ry.extend([float(bi), float(pi), None])
        return p_t, rx, ry, sse_t

    p0, rx0, ry0, sse0 = _proj_at(0)

    fig = go.Figure(
        data=[
            go.Scatter(
                x=ideal,
                y=ideal,
                mode="lines",
                line=dict(color=GRID_MUTED, width=2, dash="dash"),
                name="45° Exact Match (p = b)",
            ),
            go.Scatter(
                x=rx0,
                y=ry0,
                mode="lines",
                line=dict(color=RESIDUAL_CRIMSON, width=1.6, dash="dot"),
                name="Residual Gaps (e<sub>i</sub> = b<sub>i</sub> − p<sub>i</sub><sup>(t)</sup>)",
                hoverinfo="skip",
            ),
            go.Scatter(
                x=model.b,
                y=p0,
                mode="markers",
                marker=dict(size=10, color=PRIMARY_BLUE, line=dict(width=1.3, color=OBSERVED_SLATE)),
                name="Converging Projection p<sup>(t)</sup> → A x̂",
            ),
        ]
    )

    frames = []
    slider_steps = []
    for idx in range(n_frames):
        pt, rxt, ryt, sse_t = _proj_at(idx)
        is_opt = idx == n_frames - 1
        fname = f"fmv_{idx}"
        frames.append(
            go.Frame(
                name=fname,
                traces=[1, 2],
                data=[
                    go.Scatter(
                        x=rxt,
                        y=ryt,
                        line=dict(color=PREDICTION_EMERALD if is_opt else RESIDUAL_CRIMSON, width=1.8, dash="dot"),
                    ),
                    go.Scatter(
                        x=model.b,
                        y=pt,
                        marker=dict(
                            size=11 if is_opt else 10,
                            color=PREDICTION_EMERALD if is_opt else PRIMARY_BLUE,
                            line=dict(width=1.3, color=OBSERVED_SLATE),
                        ),
                    ),
                ],
                layout=go.Layout(
                    title_text=(
                        f"Scene 2 — Multi-Feature Projection Convergence (p<sup>(t)</sup> → A x̂)  ·  "
                        f"SSE = {sse_t:.2f}"
                        + (" (MINIMUM REACHED)" if is_opt else "")
                    )
                ),
            )
        )
        slider_steps.append(
            dict(
                method="animate",
                label="p = A x̂" if is_opt else f"{idx + 1}",
                args=[[fname], dict(frame=dict(duration=0, redraw=True), transition=dict(duration=0), mode="immediate")],
            )
        )

    fig.frames = frames
    fig.update_layout(
        title=dict(
            text=f"Scene 2 — Multi-Feature Projection Convergence (p<sup>(t)</sup> → A x̂)  ·  SSE = {sse0:.2f}",
            font=dict(size=15, color=OBSERVED_SLATE),
        ),
        xaxis_title=f"Observed {y_label} (b)",
        yaxis_title=f"Candidate Projection p<sup>(t)</sup>",
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=OBSERVED_SLATE, size=12),
        xaxis=dict(range=[b_min - pad, b_max + pad], gridcolor=BORDER_LIGHT, linecolor=GRID_MUTED),
        yaxis=dict(range=[b_min - pad, b_max + pad], gridcolor=BORDER_LIGHT, linecolor=GRID_MUTED),
        updatemenus=_animation_controls(frame_ms=95),
        sliders=[
            dict(
                active=0,
                currentvalue=dict(prefix="Convergence Step: ", font=dict(size=12, color=OBSERVED_SLATE)),
                pad=dict(t=16, b=6),
                steps=slider_steps,
            )
        ],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, font=dict(size=11)),
        margin=dict(l=52, r=20, t=92, b=52),
        height=480,
    )
    return fig


def plot_pythagorean_and_projector(model: LeastSquaresRegression) -> go.Figure:
    """
    Scene 3: Visualize Pythagorean energy decomposition ||b||_2^2 = ||p||_2^2 + ||e||_2^2
    alongside a heatmap of the Projection Matrix P = A(A^T A)^{-1} A^T (when m <= 30).
    """
    m = model.b.size
    energy_b = float(model.b @ model.b)
    energy_p = float(model.b_hat @ model.b_hat)
    energy_e = float(model.error @ model.error)

    show_full_P = m <= 30 and model.P is not None

    if show_full_P:
        fig = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.48, 0.52],
            subplot_titles=(
                "Pythagorean Theorem: ‖b‖² = ‖p‖² + ‖e‖²",
                f"Projection Matrix P = A(AᵀA)⁻¹Aᵀ ({m}×{m}, tr(P) = {model.rank_A})",
            ),
            horizontal_spacing=0.14,
        )
    else:
        sub_dim = min(25, m)
        P_sub = model.A[:sub_dim] @ model.ATA_inv @ model.A[:sub_dim].T
        fig = make_subplots(
            rows=1,
            cols=2,
            column_widths=[0.48, 0.52],
            subplot_titles=(
                "Pythagorean Theorem: ‖b‖² = ‖p‖² + ‖e‖²",
                f"Projection Matrix P Principal Block (Top {sub_dim}×{sub_dim} of {m}×{m})",
            ),
            horizontal_spacing=0.14,
        )

    # Left Subplot: Stacked Orthogonal Energy vs Total Observed Energy
    categories = ["Total Observed ‖b‖²", "Orthogonal Sum ‖p‖² + ‖e‖²"]
    fig.add_trace(
        go.Bar(
            x=[categories[0]],
            y=[energy_b],
            name=f"‖b‖² = {energy_b:.2f}",
            marker_color=OBSERVED_SLATE,
            text=[f"{energy_b:.2f}"],
            textposition="auto",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[categories[1]],
            y=[energy_p],
            name=f"‖p‖² in Col(A) = {energy_p:.2f}",
            marker_color=PRIMARY_BLUE,
            text=[f"‖p‖² = {energy_p:.2f}"],
            textposition="inside",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=[categories[1]],
            y=[energy_e],
            name=f"‖e‖² in N(Aᵀ) = {energy_e:.2f}",
            marker_color=RESIDUAL_CRIMSON,
            text=[f"‖e‖² = {energy_e:.2f}"],
            textposition="auto",
        ),
        row=1,
        col=1,
    )

    # Right Subplot: Projection Matrix P Heatmap
    P_plot = model.P if show_full_P else P_sub
    idx_labels = [str(i + 1) for i in range(P_plot.shape[0])]
    fig.add_trace(
        go.Heatmap(
            z=P_plot,
            x=idx_labels,
            y=idx_labels,
            colorscale=[
                [0.0, "#EFF6FF"],
                [0.35, "#BFDBFE"],
                [0.7, "#60A5FA"],
                [1.0, PRIMARY_BLUE],
            ],
            colorbar=dict(title="P<sub>ij</sub>", len=0.82),
            hovertemplate="Row i = %{y}, Col j = %{x}<br>P<sub>ij</sub> = %{z:.4f}<extra>Projector P</extra>",
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        title=dict(
            text="Scene 3 — Orthogonal Energy Decomposition & Projection Operator P (Pb = p, Pe = 0)",
            font=dict(size=15, color=OBSERVED_SLATE),
        ),
        barmode="stack",
        template="plotly_white",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=OBSERVED_SLATE, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="left", x=0.0, font=dict(size=11)),
        margin=dict(l=52, r=24, t=96, b=48),
        height=430,
    )
    fig.update_xaxes(gridcolor=BORDER_LIGHT, linecolor=GRID_MUTED, row=1, col=1)
    fig.update_yaxes(title_text="Squared Euclidean Norm (Energy)", gridcolor=BORDER_LIGHT, linecolor=GRID_MUTED, row=1, col=1)
    fig.update_xaxes(title_text="Column Index j", row=1, col=2)
    fig.update_yaxes(title_text="Row Index i", autorange="reversed", row=1, col=2)
    return fig
