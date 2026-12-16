"""
Parameterized Manim Community Edition Cinematic Script for OLS Orthogonal Projection.

Renders a two-act scientific animation strictly adhering to Normal Equations OLS:
  - Act 1 (2D Data Space): Plots observed points b, sweeps best-fit line p = A x_hat,
    and draws vertical residual segments e_i = b_i - p_i.
  - Act 2 (3D Column Space Geometry): Transitions camera into 3D, renders subspace plane Col(A),
    vector b outside Col(A), orthogonal drop e = b - p onto p = A x_hat, 90-deg corner lock,
    and fixed-frame HUD verification (A^T e = 0, SSE, R^2).

CLI Usage:
    manim -ql -o satellite_projection.mp4 --media_dir outputs/manim_media animations/ols_projection_manim.py OrthogonalProjectionScene
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.regression_model import LeastSquaresRegression  # noqa: E402
from manim import (  # noqa: E402
     DEGREES,
    DOWN,
    LEFT,
    ORIGIN,
    RIGHT,
    UL,
    UP,
    UR,
    Axes,
    Create,
    DashedLine,
    Dot,
    Dot3D,
    FadeIn,
    FadeOut,
    LaggedStart,
    Line,
    MathTex,
    Polygon,
    RoundedRectangle,
    Text,
    ThreeDAxes,
    ThreeDScene,
    VGroup,
    VMobject,
    Write,
)

PRIMARY_BLUE = "#2563EB"
OBSERVED_SLATE = "#0F172A"
RESIDUAL_CRIMSON = "#E11D48"
PREDICTION_EMERALD = "#059669"
BORDER_LIGHT = "#CBD5E1"
AXIS_SLATE = "#475569"
BG_LIGHT = "#F8FAFC"

HAS_LATEX = bool(shutil.which("latex") and shutil.which("dvisvgm"))


def _load_dataset_from_env() -> Tuple[np.ndarray, np.ndarray, str, bool]:
    """Load dataset from OLS_DATA_JSON (file path or inline JSON), falling back to Satellite GCPs."""
    raw_env = os.environ.get("OLS_DATA_JSON", "").strip()
    if raw_env:
        payload = (
            json.loads(Path(raw_env).read_text(encoding="utf-8"))
            if Path(raw_env).is_file()
            else json.loads(raw_env)
        )
        X = np.asarray(payload["X"], dtype=np.float64)
        y = np.asarray(payload["y"], dtype=np.float64)
        title = str(payload.get("title", "OLS Orthogonal Projection"))
        add_intercept = bool(payload.get("add_intercept", True))
        return X, y, title, add_intercept

    default_x = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    default_y = np.array([71.0, 134.0, 190.0, 253.0, 312.0], dtype=np.float64)
    return default_x, default_y, "Satellite GCP Calibration", True


def _math_or_text(tex_str: str, fallback_str: str, font_size: int = 30, color: str = OBSERVED_SLATE):
    """Render crisp MathTex when LaTeX/dvisvgm is installed, otherwise clean Text."""
    if HAS_LATEX:
        try:
            return MathTex(tex_str, font_size=font_size, color=color)
        except Exception:
            pass
    return Text(fallback_str, font_size=max(int(font_size * 0.72), 16), color=color)


class OrthogonalProjectionScene(ThreeDScene):
    """Two-act 2D -> 3D Normal Equations & Column Space Orthogonal Projection animation."""

    def construct(self) -> None:
        self.camera.background_color = BG_LIGHT

        X_data, y_data, title_text, add_intercept = _load_dataset_from_env()
        model = LeastSquaresRegression(X_data, y_data, add_intercept=add_intercept)
        model.fit()

        k = model.X_raw.shape[1]
        m = model.b.size

        # =====================================================================
        # ACT 1: 2D Data Space — Best-Fit Line & Vertical Residual Segments
        # =====================================================================
        act1_header = Text(
            f"Act 1 — Overdetermined Fit ({title_text})",
            font_size=24,
            color=OBSERVED_SLATE,
            weight="BOLD",
        ).to_edge(UP, buff=0.35)

        if k == 1:
            x_1d = model.X_raw[:, 0]
            y_1d = model.b
            y_hat_1d = model.b_hat
            if model.add_intercept:
                x0, x1 = float(model.x_hat[0]), float(model.x_hat[1])
                sgn = "+" if x1 >= 0 else "-"
                eq_tex = rf"\hat{{y}} = {x0:.2f} {sgn} {abs(x1):.2f}\,x"
                eq_txt = f"y_hat = {x0:.2f} {sgn} {abs(x1):.2f} x"
            else:
                x1 = float(model.x_hat[0])
                eq_tex = rf"\hat{{y}} = {x1:.2f}\,x"
                eq_txt = f"y_hat = {x1:.2f} x"
        else:
            # Multi-feature dataset: plot Observed b vs Projected p = A x_hat
            x_1d = model.b
            y_1d = model.b_hat
            y_hat_1d = model.b
            eq_tex = rf"p = A\hat{{x}} \quad (R^2 = {model.r2:.4f})"
            eq_txt = f"p = A x_hat  (R^2 = {model.r2:.4f})"

        # Subsample up to 24 points for clean visual rendering on large datasets
        vis_idx = np.linspace(0, m - 1, min(m, 24), dtype=int)
        xv = x_1d[vis_idx]
        yv = y_1d[vis_idx]
        yhv = y_hat_1d[vis_idx]

        x_min, x_max = float(np.min(x_1d)), float(np.max(x_1d))
        y_min = float(min(np.min(y_1d), np.min(y_hat_1d)))
        y_max = float(max(np.max(y_1d), np.max(y_hat_1d)))
        x_span = max(x_max - x_min, 1.0)
        y_span = max(y_max - y_min, 1.0)

        x_lo, x_hi = x_min - 0.15 * x_span, x_max + 0.15 * x_span
        y_lo, y_hi = y_min - 0.18 * y_span, y_max + 0.18 * y_span

        axes_2d = Axes(
            x_range=[x_lo, x_hi, (x_hi - x_lo) / 5.0],
            y_range=[y_lo, y_hi, (y_hi - y_lo) / 4.0],
            x_length=7.4,
            y_length=4.3,
            axis_config={"color": AXIS_SLATE, "include_tip": True, "stroke_width": 2.2},
        ).shift(DOWN * 0.35)

        obs_dots = VGroup(
            *[Dot(axes_2d.c2p(float(xi), float(yi)), radius=0.075, color=OBSERVED_SLATE) for xi, yi in zip(xv, yv)]
        )

        if k == 1:
            line_y0 = float(model.predict(x_lo)[0])
            line_y1 = float(model.predict(x_hi)[0])
        else:
            line_y0, line_y1 = x_lo, x_hi

        fit_line = Line(
            axes_2d.c2p(x_lo, np.clip(line_y0, y_lo, y_hi)),
            axes_2d.c2p(x_hi, np.clip(line_y1, y_lo, y_hi)),
            color=PRIMARY_BLUE,
            stroke_width=4.5,
        )

        res_segments = VGroup(
            *[
                DashedLine(
                    axes_2d.c2p(float(xi), float(yhi)),
                    axes_2d.c2p(float(xi), float(yi)),
                    dash_length=0.08,
                    color=RESIDUAL_CRIMSON,
                    stroke_width=3.0,
                )
                for xi, yi, yhi in zip(xv, yv, yhv)
            ]
        )

        eq_label = _math_or_text(eq_tex, eq_txt, font_size=30, color=PRIMARY_BLUE)
        eq_box = RoundedRectangle(
            corner_radius=0.12,
            width=eq_label.width + 0.45,
            height=eq_label.height + 0.30,
            fill_color="#FFFFFF",
            fill_opacity=0.95,
            stroke_color=PRIMARY_BLUE,
            stroke_width=1.8,
        )
        eq_badge = VGroup(eq_box, eq_label).next_to(axes_2d, UP, buff=0.15).align_to(axes_2d, LEFT)

        self.play(FadeIn(act1_header, shift=DOWN * 0.15), Create(axes_2d), run_time=1.0)
        self.play(LaggedStart(*[FadeIn(d, scale=0.6) for d in obs_dots], lag_ratio=0.08), run_time=0.9)
        self.play(Create(fit_line), FadeIn(eq_badge), run_time=1.1)
        self.play(LaggedStart(*[Create(seg) for seg in res_segments], lag_ratio=0.06), run_time=0.9)
        self.wait(0.8)

        self.play(
            FadeOut(VGroup(act1_header, axes_2d, obs_dots, fit_line, res_segments, eq_badge)),
            run_time=0.7,
        )

        # =====================================================================
        # ACT 2: 3D Column Space Geometry — Orthogonal Projection onto Col(A)
        # =====================================================================
        norm_p = float(np.linalg.norm(model.b_hat))
        norm_e = float(np.linalg.norm(model.error))
        norm_b = max(float(np.linalg.norm(model.b)), 1e-6)

        p_len = np.clip((norm_p / norm_b) * 2.8, 1.2, 2.8)
        e_len = np.clip((norm_e / norm_b) * 3.2, 0.95 if norm_e > 1e-9 else 0.0, 2.2)

        p_pt = np.array([0.8 * p_len, 0.6 * p_len, 0.0])
        b_pt = np.array([p_pt[0], p_pt[1], e_len])

        axes_3d = ThreeDAxes(
            x_range=[-0.8, 3.4, 1.0],
            y_range=[-0.8, 3.4, 1.0],
            z_range=[-0.4, 2.6, 1.0],
            x_length=5.6,
            y_length=5.6,
            z_length=3.6,
            axis_config={"color": AXIS_SLATE, "stroke_width": 2.0},
        ).shift(DOWN * 0.35 + LEFT * 0.5)

        c00 = axes_3d.c2p(-0.4, -0.4, 0.0)
        c10 = axes_3d.c2p(3.1, -0.4, 0.0)
        c11 = axes_3d.c2p(3.1, 3.1, 0.0)
        c01 = axes_3d.c2p(-0.4, 3.1, 0.0)

        col_plane = Polygon(
            c00,
            c10,
            c11,
            c01,
            fill_color="#BFDBFE",
            fill_opacity=0.45,
            stroke_color=PRIMARY_BLUE,
            stroke_width=2.0,
        )

        grid_lines = VGroup()
        for g_val in np.linspace(0.3, 2.4, 4):
            grid_lines.add(
                Line(axes_3d.c2p(g_val, -0.4, 0.0), axes_3d.c2p(g_val, 3.1, 0.0), stroke_color=BORDER_LIGHT, stroke_width=1.0),
                Line(axes_3d.c2p(-0.4, g_val, 0.0), axes_3d.c2p(3.1, g_val, 0.0), stroke_color=BORDER_LIGHT, stroke_width=1.0),
            )

        origin_3d = axes_3d.c2p(0.0, 0.0, 0.0)
        p_3d = axes_3d.c2p(*p_pt)
        b_3d = axes_3d.c2p(*b_pt)

        vec_b = Line(origin_3d, b_3d, color=OBSERVED_SLATE, stroke_width=5.5)
        dot_b = Dot3D(point=b_3d, radius=0.08, color=OBSERVED_SLATE)

        vec_p = Line(origin_3d, p_3d, color=PRIMARY_BLUE, stroke_width=6.5)
        dot_p = Dot3D(point=p_3d, radius=0.08, color=PRIMARY_BLUE)

        vec_e = DashedLine(b_3d, p_3d, dash_length=0.10, color=RESIDUAL_CRIMSON, stroke_width=5.5)

        # 90-degree orthogonality elbow at p
        u_dir = p_pt / max(float(np.linalg.norm(p_pt)), 1e-6)
        step = 0.24
        e1 = axes_3d.c2p(*(p_pt - u_dir * step))
        e2 = axes_3d.c2p(*(p_pt - u_dir * step + np.array([0.0, 0.0, step])))
        e3 = axes_3d.c2p(*(p_pt + np.array([0.0, 0.0, step])))
        right_angle = VMobject(color=PREDICTION_EMERALD, stroke_width=4.5)
        right_angle.set_points_as_corners([e1, e2, e3])

        # Fixed-in-frame HUD elements
        act2_header = Text(
            "Act 2 — Orthogonal Projection onto Col(A)",
            font_size=24,
            color=OBSERVED_SLATE,
            weight="BOLD",
        ).to_corner(UL, buff=0.35)

        hud_line1 = _math_or_text(
            r"(A^T A)\hat{x} = A^T b \implies p = A\hat{x} \in \mathrm{Col}(A)",
            "(A^T A) x_hat = A^T b  =>  p = A x_hat in Col(A)",
            font_size=25,
            color=PRIMARY_BLUE,
        )
        hud_line2 = _math_or_text(
            r"e = b - p \perp \mathrm{Col}(A) \iff A^T e = \mathbf{0}",
            "e = b - p  perp  Col(A)  <=>  A^T e = 0",
            font_size=25,
            color=PREDICTION_EMERALD,
        )
        hud_line3 = _math_or_text(
            rf"\mathrm{{SSE}} = \|e\|_2^2 = {model.sse:.2f}, \quad R^2 = {model.r2:.4f}",
            f"SSE = ||e||^2 = {model.sse:.2f},   R^2 = {model.r2:.4f}",
            font_size=24,
            color=OBSERVED_SLATE,
        )

        hud_content = VGroup(hud_line1, hud_line2, hud_line3).arrange(DOWN, aligned_edge=LEFT, buff=0.16)
        hud_bg = RoundedRectangle(
            corner_radius=0.14,
            width=hud_content.width + 0.45,
            height=hud_content.height + 0.36,
            fill_color="#FFFFFF",
            fill_opacity=0.94,
            stroke_color=BORDER_LIGHT,
            stroke_width=1.8,
        )
        hud_card = VGroup(hud_bg, hud_content).to_corner(UR, buff=0.32)

        legend_b = Text("■ b (Observed)", font_size=18, color=OBSERVED_SLATE)
        legend_p = Text("■ p = A x̂ (Projection)", font_size=18, color=PRIMARY_BLUE)
        legend_e = Text("■ e = b − p (Residual ⊥ Col(A))", font_size=18, color=RESIDUAL_CRIMSON)
        legend_bar = VGroup(legend_b, legend_p, legend_e).arrange(RIGHT, buff=0.42).to_edge(DOWN, buff=0.28)

        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)
        self.add_fixed_in_frame_mobjects(act2_header)
        self.play(FadeIn(act2_header), Create(axes_3d), FadeIn(col_plane), Create(grid_lines), run_time=1.0)
        self.move_camera(phi=62 * DEGREES, theta=-48 * DEGREES, run_time=1.3)

        self.add_fixed_in_frame_mobjects(legend_bar)
        self.play(FadeIn(legend_bar), Create(vec_b), FadeIn(dot_b), run_time=0.9)
        self.play(Create(vec_p), FadeIn(dot_p), run_time=0.9)
        self.play(Create(vec_e), run_time=0.8)
        self.play(Create(right_angle), vec_e.animate.set_color(PREDICTION_EMERALD), run_time=0.7)

        self.add_fixed_in_frame_mobjects(hud_card)
        self.play(FadeIn(hud_card, shift=LEFT * 0.2), run_time=0.8)

        self.begin_ambient_camera_rotation(rate=0.18)
        self.wait(2.2)
        self.stop_ambient_camera_rotation()
        self.wait(0.4)
