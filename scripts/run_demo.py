"""Week-14 Live Demo entry point for the Blueprint End-to-End Pipeline."""

from __future__ import annotations

from src.latex_renderer import render_latex_formulas
from src.plot_config import get_figure_path
from src.preprocessing import prepare_data
from src.solver import Lest_Square_Regression
from src.visualizer import plot_regression_results


def main() -> None:
    """Run the 4-stage pipeline: prepare -> solve -> LaTeX + Matplotlib."""
    # Single-line input swap for Live Demo (Blueprint Page 2)
    x_raw = [1, 2, 3, 4, 5]
    y_raw = [71, 134, 190, 253, 312]

    # 1. Pre-processing
    A, b = prepare_data(x_raw, y_raw)

    # 2. Core Pure-NumPy Solver
    model = Lest_Square_Regression(A, b).fit()
    results = model.get_results()

    # 3. Branch A: Mathematical Presentation (LaTeX)
    render_latex_formulas(results)

    # 4. Branch B: Visual Analytics (Matplotlib)
    out_png = get_figure_path("demo_least_squares", "png")
    plot_regression_results(results, save_path=out_png)


if __name__ == "__main__":
    main()
