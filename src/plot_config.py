"""Shared workspace paths, IEEE Matplotlib styling, and figure export helpers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

# Canonical project directories anchored to the repository root
PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
VALIDATION_DATA_DIR: Path = DATA_DIR / "validation"
SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
FIGURES_DIR: Path = OUTPUTS_DIR / "figures"
TABLES_DIR: Path = OUTPUTS_DIR / "tables"
LATEX_OUTPUT_DIR: Path = OUTPUTS_DIR / "latex"
REPORT_DIR: Path = PROJECT_ROOT / "report"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

_RASTER_FORMATS = {"png", "jpg", "jpeg", "tif", "tiff"}


def setup_ieee_style(use_latex: bool = False) -> None:
    """Apply SciencePlots IEEE styling and standard Times New Roman font sizes.

    Args:
        use_latex: Whether to enable full TeX rendering instead of 'no-latex'.
    """
    try:
        import scienceplots  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "SciencePlots is not installed in the active environment. "
            "Install it with: pip install SciencePlots"
        ) from exc

    styles = ["science", "ieee"] if use_latex else ["science", "ieee", "no-latex"]
    plt.style.use(styles)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.labelsize": 9,
            "font.size": 8,
            "legend.fontsize": 7.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        }
    )


def get_figure_path(
    name: str,
    fmt: str,
    subfolder: str | None = None,
) -> Path:
    """Resolve and create the target output path for a figure file.

    Args:
        name: Base filename without extension (e.g., '01_calibration_fit').
        fmt: Output format/extension (e.g., 'pdf', 'svg', 'png').
        subfolder: Optional subdirectory inside each format folder (e.g., 'ch01').

    Returns:
        Full Path inside outputs/figures/<fmt>/[subfolder]/<name>.<fmt>.
    """
    clean_fmt = fmt.lstrip(".").lower()
    target_dir = FIGURES_DIR / clean_fmt
    if subfolder:
        target_dir = target_dir / subfolder
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / f"{name}.{clean_fmt}"


def save_figure(
    fig: Figure,
    name: str,
    formats: Iterable[str] = ("pdf", "svg", "png"),
    dpi: int = 600,
    subfolder: str | None = None,
    bbox_inches: str = "tight",
    verbose: bool = True,
) -> dict[str, Path]:
    """Save a Matplotlib figure into organized format directories.

    Args:
        fig: Matplotlib Figure instance to export.
        name: Base filename without extension.
        formats: Sequence of export formats (default: ('pdf', 'svg', 'png')).
        dpi: Resolution used when saving raster formats (default: 600).
        subfolder: Optional subdirectory inside each format folder.
        bbox_inches: Bounding box setting passed to Figure.savefig.
        verbose: Whether to print relative paths of saved files.

    Returns:
        Mapping from normalized format name to saved Path.
    """
    saved_paths: dict[str, Path] = {}

    for fmt in formats:
        clean_fmt = fmt.lstrip(".").lower()
        out_path = get_figure_path(name=name, fmt=clean_fmt, subfolder=subfolder)
        save_kwargs: dict[str, object] = {
            "format": clean_fmt,
            "bbox_inches": bbox_inches,
        }
        if clean_fmt in _RASTER_FORMATS:
            save_kwargs["dpi"] = dpi

        fig.savefig(out_path, **save_kwargs)
        saved_paths[clean_fmt] = out_path

        if verbose:
            rel_path = out_path.relative_to(PROJECT_ROOT)
            print(f"Saved: {rel_path}")

    return saved_paths


def get_table_path(filename: str, subfolder: str | None = None) -> Path:
    """Resolve and create the target output path for a table or numeric export.

    Args:
        filename: Output filename including extension (e.g., 'summary.csv').
        subfolder: Optional subdirectory inside outputs/tables/.

    Returns:
        Full Path inside outputs/tables/[subfolder]/<filename>.
    """
    target_dir = TABLES_DIR / subfolder if subfolder else TABLES_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / filename


def get_latex_path(filename: str, subfolder: str | None = None) -> Path:
    """Resolve and create the target output path for a LaTeX export.

    Args:
        filename: Output filename including extension (e.g., 'normal_equations.tex').
        subfolder: Optional subdirectory inside outputs/latex/.

    Returns:
        Full Path inside outputs/latex/[subfolder]/<filename>.
    """
    target_dir = LATEX_OUTPUT_DIR / subfolder if subfolder else LATEX_OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir / filename
