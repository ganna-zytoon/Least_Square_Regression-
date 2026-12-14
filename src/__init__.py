"""Shared utilities, contracts, and Blueprint pipeline modules for LA_PROJECT."""

from .contracts import (
    REQUIRED_METRIC_KEYS,
    REQUIRED_RESULT_KEYS,
    MetricsDict,
    RegressionResults,
)
from .latex_renderer import render_latex_formulas, render_latex_output
from .plot_config import (
    DATA_DIR,
    DOCS_DIR,
    FIGURES_DIR,
    LATEX_OUTPUT_DIR,
    NOTEBOOKS_DIR,
    OUTPUTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORT_DIR,
    SCRIPTS_DIR,
    TABLES_DIR,
    VALIDATION_DATA_DIR,
    get_figure_path,
    get_latex_path,
    get_table_path,
    save_figure,
    setup_ieee_style,
)
from .preprocessing import prepare_data
from .solver import Lest_Square_Regression
from .visualizer import plot_regression_results, render_regression_plots

__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "RAW_DATA_DIR",
    "PROCESSED_DATA_DIR",
    "VALIDATION_DATA_DIR",
    "SCRIPTS_DIR",
    "OUTPUTS_DIR",
    "FIGURES_DIR",
    "TABLES_DIR",
    "LATEX_OUTPUT_DIR",
    "REPORT_DIR",
    "NOTEBOOKS_DIR",
    "DOCS_DIR",
    "setup_ieee_style",
    "get_figure_path",
    "save_figure",
    "get_table_path",
    "get_latex_path",
    "MetricsDict",
    "RegressionResults",
    "REQUIRED_RESULT_KEYS",
    "REQUIRED_METRIC_KEYS",
    "prepare_data",
    "Lest_Square_Regression",
    "render_latex_formulas",
    "render_latex_output",
    "plot_regression_results",
    "render_regression_plots",
]
