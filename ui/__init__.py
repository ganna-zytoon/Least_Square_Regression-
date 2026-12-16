"""Interactive Plotly, Visual Theater animations, 300-DPI IEEE Matplotlib, and PDF report helpers."""

from ui.report_generator import generate_ieee_pdf_report, generate_qr_code_png
from ui.visual_theater import (
    animate_orthogonal_projection_3d,
    animate_squared_errors,
    plot_pythagorean_and_projector,
)
from ui.visualizations import (
    export_ieee_figures,
    format_equation_latex,
    format_equation_unicode,
    format_param_names,
    plot_3d_hyperplane,
    plot_column_space_projection,
    plot_main_fit,
    plot_residuals,
)

__all__ = [
    "animate_orthogonal_projection_3d",
    "animate_squared_errors",
    "export_ieee_figures",
    "format_equation_latex",
    "format_equation_unicode",
    "format_param_names",
    "generate_ieee_pdf_report",
    "generate_qr_code_png",
    "plot_3d_hyperplane",
    "plot_column_space_projection",
    "plot_main_fit",
    "plot_pythagorean_and_projector",
    "plot_residuals",
]
