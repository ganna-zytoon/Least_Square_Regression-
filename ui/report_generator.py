"""
Publication-Grade IEEE PDF Report & QR Code Generator for OLS Regression.

Builds a self-contained A4 IEEE-style technical report (`generate_ieee_pdf_report`)
in pure Python via `reportlab` and `qrcode` (zero external system dependencies,
100% compatible with local Windows and Streamlit Community Cloud).
"""

from __future__ import annotations

import datetime as dt
import io
from typing import List, Sequence
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import qrcode
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from core.regression_model import LeastSquaresRegression

SLATE_DARK = colors.HexColor("#0F172A")
NAVY_ACCENT = colors.HexColor("#1E3A8A")
ROYAL_BLUE = colors.HexColor("#2563EB")
SLATE_MUTED = colors.HexColor("#475569")
BORDER_SUBTLE = colors.HexColor("#CBD5E1")
ROW_ZEBRA = colors.HexColor("#F8FAFC")


def generate_qr_code_png(
    url: str,
    fill_color: str = "#0F172A",
    back_color: str = "#FFFFFF",
) -> bytes:
    """Generate a high-contrast PNG QR code encoding `url` and return raw PNG bytes."""
    qr = qrcode.QRCode(
        version=None,
        error_correction=qrcode.constants.ERROR_CORRECT_M,
        box_size=8,
        border=2,
    )
    qr.add_data(url.strip() or "https://streamlit.io")
    qr.make(fit=True)
    pil_img = qr.make_image(fill_color=fill_color, back_color=back_color)
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return buf.getvalue()


class _NumberedIEEECanvas(canvas.Canvas):
    """Two-pass ReportLab canvas rendering IEEE running headers and 'Page X of Y' footers."""

    def __init__(self, *args, app_url: str = "", **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._saved_page_states: List[dict] = []
        self._app_url = app_url

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_header_footer(total_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def _draw_header_footer(self, total_pages: int) -> None:
        page_w, page_h = A4
        margin_x = 18 * mm

        self.saveState()
        # Running Header
        self.setFont("Times-Roman", 7.8)
        self.setFillColor(SLATE_MUTED)
        header_text = "IEEE TRANSACTIONS ON APPLIED LINEAR ALGEBRA  |  OLS GEOREFERENCING & CALIBRATION"
        self.drawString(margin_x, page_h - 13.5 * mm, header_text)
        self.setStrokeColor(BORDER_SUBTLE)
        self.setLineWidth(0.5)
        self.line(margin_x, page_h - 15 * mm, page_w - margin_x, page_h - 15 * mm)

        # Running Footer
        self.line(margin_x, 14.5 * mm, page_w - margin_x, 14.5 * mm)
        url_display = self._app_url if len(self._app_url) <= 68 else (self._app_url[:65] + "...")
        self.drawString(margin_x, 10.5 * mm, f"Interactive Workbench: {url_display}")
        self.drawRightString(
            page_w - margin_x,
            10.5 * mm,
            f"Page {self._pageNumber} of {total_pages}",
        )
        self.restoreState()


def _booktabs_style(align_right_from: int = 1) -> TableStyle:
    """Create strict academic booktabs table styling (horizontal rules only, zero vertical borders)."""
    cmds = [
        ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("TEXTCOLOR", (0, 0), (-1, -1), SLATE_DARK),
        ("LINEABOVE", (0, 0), (-1, 0), 1.1, SLATE_DARK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.65, SLATE_MUTED),
        ("LINEBELOW", (0, -1), (-1, -1), 1.1, SLATE_DARK),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("ALIGN", (0, 0), (max(align_right_from - 1, 0), -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    if align_right_from >= 0:
        cmds.append(("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"))
    return TableStyle(cmds)


def _format_equation_xml(model: LeastSquaresRegression, decimals: int) -> str:
    """Build WinAnsi-safe ReportLab XML equation string using <super> and <sub> tags."""
    terms: List[str] = []
    if model.add_intercept:
        terms.append(f"{model.x_hat[0]:.{decimals}f}")
        coeffs = model.x_hat[1:]
    else:
        coeffs = model.x_hat

    multi = model.X_raw.shape[1] > 1
    for idx, coef in enumerate(coeffs):
        var_xml = f"<i>x</i><sub>{idx + 1}</sub>" if multi else "<i>x</i>"
        if not terms:
            terms.append(f"{coef:.{decimals}f} {var_xml}")
        else:
            sign = "+" if coef >= 0 else "-"
            terms.append(f"{sign} {abs(coef):.{decimals}f} {var_xml}")
    return "<i>y</i><sub>fit</sub> = " + " ".join(terms)


def _matrix_to_booktabs_table(
    mat: np.ndarray,
    col_headers: List[str],
    row_headers: List[str] | None,
    decimals: int,
    content_w: float,
    head_rows: int = 10,
    tail_rows: int = 2,
) -> Table:
    """Format a 2D NumPy matrix into a booktabs Table, truncating rows cleanly if m > 12."""
    mat = np.asarray(mat, dtype=float)
    m, n = mat.shape
    max_cols = 7
    trim_cols = n > max_cols
    shown_col_indices = list(range(5)) + [n - 1] if trim_cols else list(range(n))

    header_row: List[str] = ([""] if row_headers else [])
    if trim_cols:
        header_row.extend([col_headers[j] for j in range(5)] + ["...", col_headers[-1]])
    else:
        header_row.extend(col_headers)

    def _build_row(r_idx: int) -> List[str]:
        cells: List[str] = [row_headers[r_idx]] if row_headers else []
        if trim_cols:
            cells.extend([f"{mat[r_idx, j]:.{decimals}f}" for j in range(5)])
            cells.append("...")
            cells.append(f"{mat[r_idx, -1]:.{decimals}f}")
        else:
            cells.extend([f"{mat[r_idx, j]:.{decimals}f}" for j in shown_col_indices])
        return cells

    rows_data: List[List[str]] = [header_row]
    if m <= head_rows + tail_rows:
        for i in range(m):
            rows_data.append(_build_row(i))
    else:
        for i in range(head_rows):
            rows_data.append(_build_row(i))
        rows_data.append(["..."] * len(header_row))
        for i in range(m - tail_rows, m):
            rows_data.append(_build_row(i))

    n_total_cols = len(header_row)
    col_w = content_w / n_total_cols
    tbl = Table(rows_data, colWidths=[col_w] * n_total_cols, repeatRows=1)
    tbl.setStyle(_booktabs_style(align_right_from=1 if row_headers else 0))
    return tbl


def generate_ieee_pdf_report(
    model: LeastSquaresRegression,
    feature_names: Sequence[str],
    target_name: str,
    fit_png: bytes,
    res_png: bytes,
    core_source: str,
    dataset_label: str = "Custom Calibration Dataset",
    y_unit: str = "",
    decimals: int = 2,
    pred_X: np.ndarray | None = None,
    pred_y: np.ndarray | None = None,
    app_url: str = "https://least-square-regression.streamlit.app",
    video_url: str = "https://github.com/m0hvmedali/Least_Square_Regression-",
) -> bytes:
    """Compile and return the complete A4 IEEE-formatted OLS Regression PDF report as bytes."""
    buf = io.BytesIO()
    content_w = A4[0] - 36 * mm

    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title="IEEE OLS Linear Algebra Technical Report",
        author="Linear Algebra OLS Workbench",
    )

    base_styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "IEEETitle",
        parent=base_styles["Title"],
        fontName="Times-Bold",
        fontSize=15.5,
        leading=19,
        alignment=TA_CENTER,
        textColor=SLATE_DARK,
        spaceAfter=5,
    )
    meta_style = ParagraphStyle(
        "IEEEMeta",
        parent=base_styles["Normal"],
        fontName="Times-Roman",
        fontSize=9.5,
        leading=12.5,
        alignment=TA_CENTER,
        textColor=SLATE_MUTED,
        spaceAfter=10,
    )
    abstract_style = ParagraphStyle(
        "IEEEAbstract",
        parent=base_styles["Normal"],
        fontName="Times-Italic",
        fontSize=9.2,
        leading=12.8,
        alignment=TA_JUSTIFY,
        leftIndent=14,
        rightIndent=14,
        textColor=SLATE_DARK,
        spaceAfter=5,
    )
    sec_style = ParagraphStyle(
        "IEEESection",
        parent=base_styles["Heading2"],
        fontName="Times-Bold",
        fontSize=11,
        leading=14,
        textColor=NAVY_ACCENT,
        spaceBefore=11,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "IEEEBody",
        parent=base_styles["Normal"],
        fontName="Times-Roman",
        fontSize=9.6,
        leading=13.4,
        alignment=TA_JUSTIFY,
        textColor=SLATE_DARK,
        spaceAfter=6,
    )
    eq_style = ParagraphStyle(
        "IEEEEquation",
        parent=body_style,
        alignment=TA_CENTER,
        fontName="Times-Roman",
        fontSize=10,
        leading=14,
        spaceBefore=3,
        spaceAfter=6,
    )
    caption_style = ParagraphStyle(
        "IEEECaption",
        parent=base_styles["Normal"],
        fontName="Times-Roman",
        fontSize=8.5,
        leading=11.5,
        alignment=TA_CENTER,
        textColor=SLATE_DARK,
        spaceBefore=3,
        spaceAfter=6,
    )
    code_line_style = ParagraphStyle(
        "IEEECodeLine",
        fontName="Courier",
        fontSize=7.2,
        leading=9.2,
        textColor=SLATE_DARK,
    )
    ref_style = ParagraphStyle(
        "IEEERef",
        parent=body_style,
        fontSize=8.6,
        leading=11.8,
        alignment=TA_LEFT,
        spaceAfter=3,
    )

    m_rows, n_params = model.A.shape
    k_feats = model.X_raw.shape[1]
    safe_target = xml_escape(target_name)
    safe_dataset = xml_escape(dataset_label)
    safe_feats = [xml_escape(f) for f in feature_names]
    safe_unit = xml_escape(y_unit.strip())
    unit_str = f" {safe_unit}" if safe_unit else ""
    unit_sq_str = f" {safe_unit}<super>2</super>" if safe_unit else ""
    eq_xml = _format_equation_xml(model, decimals)
    today_str = dt.date.today().isoformat()

    story: List[object] = []

    # =========================================================================
    # IEEE HEADER BLOCK, ABSTRACT & INDEX TERMS
    # =========================================================================
    story.append(
        Paragraph(
            "Ordinary Least Squares (OLS) Regression via Normal Equations:<br/>"
            "Computational &amp; Geometric Subspace Analysis",
            title_style,
        )
    )
    story.append(
        Paragraph(
            f"Prepared via Linear Algebra OLS Workbench &nbsp;|&nbsp; Date: {today_str} &nbsp;|&nbsp; "
            f"Dataset: <b>{safe_dataset}</b> (<i>m</i> = {m_rows}, <i>n</i> = {n_params})",
            meta_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=0.8, color=NAVY_ACCENT, spaceAfter=8))

    det_fmt = f"{model.det_ATA:.{decimals}f}" if 1e-2 <= abs(model.det_ATA) < 1e7 else f"{model.det_ATA:.4e}"
    story.append(
        Paragraph(
            f"<b>Abstract</b>&mdash;This technical report presents a complete, curriculum-faithful Ordinary Least "
            f"Squares (OLS) linear calibration for target variable <b>{safe_target}</b> across <i>m</i> = {m_rows} "
            f"observations and <i>n</i> = {n_params} model parameters. Because experimental noise places the "
            f"observation vector <i>b</i> outside the column space Col(<i>A</i>), the overdetermined system "
            f"<i>Ax</i> = <i>b</i> is solved via orthogonal projection onto Col(<i>A</i>) using the Normal Equations "
            f"(<i>A</i><super>T</super><i>A</i>)<i>x</i><sub>OLS</sub> = <i>A</i><super>T</super><i>b</i>. "
            f"Full column rank is verified (rank(<i>A</i>) = {model.rank_A}, det(<i>A</i><super>T</super><i>A</i>) = "
            f"{det_fmt} != 0), yielding {eq_xml} with SSE = {model.sse:.4f}{unit_sq_str}, "
            f"RMSE = {model.rmse:.4f}{unit_str}, <i>R</i><super>2</super> = {model.r2:.4f} "
            f"({model.r2 * 100:.2f}%), and numerical residual orthogonality "
            f"||<i>A</i><super>T</super><i>e</i>||<sub>inf</sub> = {model.orthogonality_error:.2e}.",
            abstract_style,
        )
    )
    story.append(
        Paragraph(
            "<b>Index Terms</b>&mdash;Ordinary least squares, normal equations, orthogonal projection, "
            "column space Col(<i>A</i>), left nullspace <i>N</i>(<i>A</i><super>T</super>), residual diagnostics.",
            abstract_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=0.5, color=BORDER_SUBTLE, spaceBefore=4, spaceAfter=8))

    # =========================================================================
    # SECTION I: OVERDETERMINED SYSTEM FORMULATION (Ax = b)
    # =========================================================================
    story.append(Paragraph("I. INTRODUCTION &amp; OVERDETERMINED SYSTEM FORMULATION", sec_style))
    story.append(
        Paragraph(
            f"Given <i>m</i> = {m_rows} paired observations across <i>k</i> = {k_feats} predictor variable(s) "
            f"({', '.join(safe_feats)}), we assemble the design matrix <i>A</i> in <b>R</b><super>{m_rows}&times;{n_params}</super> "
            f"and target observation vector <i>b</i> in <b>R</b><super>{m_rows}</super>. When <i>m</i> &gt; <i>n</i> and "
            f"measurement perturbations shift <i>b</i> outside Col(<i>A</i>), no exact vector <i>x</i> satisfies "
            f"<i>Ax</i> = <i>b</i>. The first {min(5, m_rows)} explicit scalar equations of the system are:",
            body_style,
        )
    )

    eq_preview_lines: List[str] = []
    start_idx = 0 if model.add_intercept else 1
    for i in range(min(5, m_rows)):
        row_terms: List[str] = []
        for j, coeff in enumerate(model.A[i]):
            p_sub = start_idx + j
            if j == 0 and model.add_intercept and np.isclose(coeff, 1.0):
                row_terms.append(f"<i>x</i><sub>{p_sub}</sub>")
            elif not row_terms:
                row_terms.append(f"{coeff:.{decimals}f} <i>x</i><sub>{p_sub}</sub>")
            else:
                sgn = "+" if coeff >= 0 else "-"
                row_terms.append(f"{sgn} {abs(coeff):.{decimals}f} <i>x</i><sub>{p_sub}</sub>")
        eq_preview_lines.append(
            f"Row {i + 1}: &nbsp;&nbsp; {' '.join(row_terms)} = {model.b[i]:.{decimals}f}"
        )
    story.append(Paragraph("<br/>".join(eq_preview_lines), eq_style))

    aug_Ab = np.column_stack((model.A, model.b))
    a_headers = (["1 (Intercept)"] if model.add_intercept else []) + list(feature_names) + [f"b ({target_name})"]
    r_headers = [f"Obs {i + 1}" for i in range(m_rows)]
    story.append(
        Paragraph(
            f"TABLE I: AUGMENTED DESIGN MATRIX [A | b] ({m_rows} &times; {n_params + 1})"
            + (" — FIRST 10 &amp; LAST 2 ROWS" if m_rows > 12 else ""),
            caption_style,
        )
    )
    story.append(_matrix_to_booktabs_table(aug_Ab, a_headers, r_headers, decimals, content_w))
    story.append(Spacer(1, 6))

    # =========================================================================
    # SECTION II: NORMAL EQUATIONS & STEP-BY-STEP MATRIX SOLUTION
    # =========================================================================
    story.append(Paragraph("II. NORMAL EQUATIONS &amp; MATRIX SOLUTION", sec_style))
    story.append(
        Paragraph(
            f"Minimizing the squared Euclidean residual norm ||<i>b</i> - <i>Ax</i>||<sub>2</sub><super>2</super> "
            f"requires the residual vector <i>e</i> = <i>b</i> - <i>Ax</i><sub>OLS</sub> to lie in the left nullspace "
            f"<i>N</i>(<i>A</i><super>T</super>) = Col(<i>A</i>)<super>perp</super>, yielding the Normal Equations "
            f"(<i>A</i><super>T</super><i>A</i>)<i>x</i><sub>OLS</sub> = <i>A</i><super>T</super><i>b</i>. "
            f"Because rank(<i>A</i>) = {model.rank_A} = <i>n</i> and det(<i>A</i><super>T</super><i>A</i>) = {det_fmt} != 0, "
            f"<i>A</i><super>T</super><i>A</i> is symmetric positive-definite and uniquely invertible:",
            body_style,
        )
    )

    param_syms = [f"x_{start_idx + j}" for j in range(n_params)]
    ata_and_atb = np.column_stack((model.ATA, model.ATb))
    story.append(
        Paragraph("TABLE II: NORMAL MATRIX (A^T A) AUGMENTED WITH NORMAL VECTOR (A^T b)", caption_style)
    )
    story.append(
        _matrix_to_booktabs_table(
            ata_and_atb,
            [f"(A^T A)_{j + 1}" for j in range(n_params)] + ["A^T b"],
            param_syms,
            decimals,
            content_w,
        )
    )
    story.append(Spacer(1, 5))

    story.append(Paragraph("TABLE III: INVERSE NORMAL MATRIX (A^T A)^(-1)", caption_style))
    story.append(
        _matrix_to_booktabs_table(
            model.ATA_inv,
            [f"Col {j + 1}" for j in range(n_params)],
            param_syms,
            max(decimals, 4),
            content_w,
        )
    )
    story.append(Spacer(1, 6))

    # Optimal Parameter Vector Table
    param_rows = [["Parameter", "Symbol", "Optimal Estimate", "Physical / Geometric Meaning"]]
    idx_cursor = 0
    if model.add_intercept:
        param_rows.append([
            "Intercept (Offset)",
            "x_0",
            f"{model.x_hat[0]:.{decimals + 2}f}",
            f"Baseline {target_name} ({y_unit or 'units'}) at X = 0",
        ])
        idx_cursor = 1
    for j, fname in enumerate(feature_names):
        param_rows.append([
            fname,
            f"x_{j + 1}",
            f"{model.x_hat[idx_cursor + j]:.{decimals + 2}f}",
            f"Marginal rate d({target_name})/d({fname})",
        ])

    p_tbl = Table(
        param_rows,
        colWidths=[content_w * 0.25, content_w * 0.11, content_w * 0.20, content_w * 0.44],
        repeatRows=1,
    )
    p_style = _booktabs_style(align_right_from=-1)
    p_style.add("ALIGN", (2, 0), (2, -1), "RIGHT")
    p_style.add("ALIGN", (3, 0), (3, -1), "LEFT")
    p_tbl.setStyle(p_style)
    story.append(Paragraph("TABLE IV: OPTIMAL LEAST SQUARES PARAMETER VECTOR x_OLS = (A^T A)^(-1) A^T b", caption_style))
    story.append(p_tbl)
    story.append(Spacer(1, 5))

    callout_tbl = Table(
        [[Paragraph(f"<b>Calibrated OLS Regression Equation:</b> &nbsp;&nbsp; {eq_xml}", eq_style)]],
        colWidths=[content_w],
    )
    callout_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), ROW_ZEBRA),
            ("BOX", (0, 0), (-1, -1), 0.75, ROYAL_BLUE),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    story.append(callout_tbl)
    story.append(Spacer(1, 6))

    # =========================================================================
    # SECTION III: ORTHOGONAL PROJECTION & GOODNESS-OF-FIT ANALYSIS
    # =========================================================================
    story.append(Paragraph("III. ORTHOGONAL PROJECTION &amp; RESIDUAL ANALYSIS", sec_style))
    P_check = model.P if model.P is not None else (
        model.A @ model.ATA_inv @ model.A.T if m_rows <= 1000 else None
    )
    if P_check is not None:
        sym_err = float(np.max(np.abs(P_check.T - P_check)))
        idem_err = float(np.max(np.abs(P_check @ P_check - P_check)))
        proj_note = (
            f"The orthogonal projection operator <i>P</i> = <i>A</i>(<i>A</i><super>T</super><i>A</i>)<super>-1</super>"
            f"<i>A</i><super>T</super> satisfies symmetry (||<i>P</i><super>T</super> - <i>P</i>||<sub>inf</sub> = "
            f"{sym_err:.2e}), idempotence (||<i>P</i><super>2</super> - <i>P</i>||<sub>inf</sub> = {idem_err:.2e}), "
            f"and tr(<i>P</i>) = {float(np.trace(P_check)):.1f} = rank(<i>A</i>)."
        )
    else:
        proj_note = "The orthogonal projection p = A x_OLS decomposes b = p + e orthogonally."

    ate_entries = ", ".join(f"{val:.2e}" for val in model.ATe)
    story.append(
        Paragraph(
            f"Projecting <i>b</i> onto Col(<i>A</i>) gives <i>p</i> = <i>Ax</i><sub>OLS</sub> and residual vector "
            f"<i>e</i> = <i>b</i> - <i>p</i>. Explicit inner-product evaluation yields "
            f"<i>A</i><super>T</super><i>e</i> = [{ate_entries}]<super>T</super> "
            f"(||<i>A</i><super>T</super><i>e</i>||<sub>inf</sub> = {model.orthogonality_error:.2e} &asymp; 0), "
            f"confirming <i>e</i> lies strictly in <i>N</i>(<i>A</i><super>T</super>). {proj_note}",
            body_style,
        )
    )

    res_mat = np.column_stack((model.b, model.b_hat, model.error, model.error ** 2))
    story.append(
        Paragraph(
            f"TABLE V: POINT-BY-POINT PROJECTION p = Ax_OLS AND RESIDUAL BREAKDOWN"
            + (" (FIRST 10 &amp; LAST 2 ROWS)" if m_rows > 12 else ""),
            caption_style,
        )
    )
    story.append(
        _matrix_to_booktabs_table(
            res_mat,
            [f"Observed b", "Projected p", "Residual e = b - p", "Squared Error e^2"],
            r_headers,
            decimals,
            content_w,
        )
    )
    story.append(Spacer(1, 6))

    b_mean = float(np.mean(model.b))
    sst = float(np.sum((model.b - b_mean) ** 2))
    u_plain = f" {y_unit}" if y_unit else ""
    u_sq_plain = f" {y_unit}^2" if y_unit else ""

    metrics_rows = [
        ["Quantitative Metric", "Algebraic Definition", "Computed Value"],
        ["Sum of Squared Errors (SSE)", "||e||_2^2 = sum(e_i^2)", f"{model.sse:.4f}{u_sq_plain}"],
        ["Mean Squared Error (MSE)", "SSE / m", f"{model.mse:.4f}{u_sq_plain}"],
        ["Root Mean Squared Error (RMSE)", "sqrt(MSE)", f"{model.rmse:.4f}{u_plain}"],
        ["Total Sum of Squares (SST)", "sum((b_i - b_bar)^2)", f"{sst:.4f}{u_sq_plain}"],
        ["Coefficient of Determination (R^2)", "1 - (SSE / SST)", f"{model.r2:.6f} ({model.r2 * 100:.2f}%)"],
        ["Orthogonality Max Error", "||A^T e||_inf", f"{model.orthogonality_error:.3e}"],
    ]
    if pred_X is not None and pred_y is not None and pred_X.size > 0:
        px = np.atleast_2d(pred_X)[0]
        coord_str = ", ".join(f"{fname}={val:.{decimals}f}" for fname, val in zip(feature_names, px))
        metrics_rows.append([
            "Extrapolated Prediction (y_pred)",
            f"At ({coord_str})",
            f"{float(np.ravel(pred_y)[0]):.{decimals}f}{u_plain}",
        ])

    m_tbl = Table(metrics_rows, colWidths=[content_w * 0.38, content_w * 0.34, content_w * 0.28], repeatRows=1)
    m_style = _booktabs_style(align_right_from=2)
    m_style.add("ALIGN", (1, 0), (1, -1), "LEFT")
    m_tbl.setStyle(m_style)
    story.append(Paragraph("TABLE VI: SUMMARY OF GOODNESS-OF-FIT METRICS &amp; EXTRAPOLATION", caption_style))
    story.append(m_tbl)
    story.append(Spacer(1, 8))

    # =========================================================================
    # SECTION IV: HIGH-RESOLUTION 300-DPI FIGURES
    # =========================================================================
    story.append(Paragraph("IV. VISUALIZATION &amp; GEOMETRIC INTERPRETATION (300 DPI)", sec_style))
    fig_w = 84 * mm
    fig_h1 = 53.5 * mm
    fig_h2 = 51.5 * mm

    img1 = Image(io.BytesIO(fit_png), width=fig_w, height=fig_h1)
    img2 = Image(io.BytesIO(res_png), width=fig_w, height=fig_h2)

    cap1 = Paragraph(
        f"<b>Fig. 1.</b> Least squares regression fit and orthogonal projection for <i>{safe_target}</i> "
        f"(<i>R</i><super>2</super> = {model.r2:.4f}).",
        caption_style,
    )
    cap2 = Paragraph(
        f"<b>Fig. 2.</b> Residual error distribution <i>e<sub>i</sub> = b<sub>i</sub> - p<sub>i</sub></i> "
        f"with &plusmn;RMSE ({model.rmse:.{decimals}f}{unit_str}) accuracy bounds.",
        caption_style,
    )

    fig_tbl = Table(
        [[img1, img2], [cap1, cap2]],
        colWidths=[content_w * 0.5, content_w * 0.5],
    )
    fig_tbl.setStyle(
        TableStyle([
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 3),
            ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ])
    )
    story.append(KeepTogether([fig_tbl]))
    story.append(Spacer(1, 8))

    # =========================================================================
    # SECTION V: VERBATIM CORE IMPLEMENTATION (core/regression_model.py)
    # =========================================================================
    story.append(Paragraph("V. VERBATIM CORE ALGORITHM (PURE NUMPY)", sec_style))
    story.append(
        Paragraph(
            "The complete, self-contained NumPy solver (<code>core/regression_model.py</code>) used to generate "
            "all matrices, projections, and metrics in this report is reproduced verbatim below:",
            body_style,
        )
    )

    code_lines = core_source.rstrip().splitlines()
    code_rows = [
        [Preformatted(f"{idx:02d} | {line}", code_line_style)]
        for idx, line in enumerate(code_lines, start=1)
    ]
    code_tbl = Table(code_rows, colWidths=[content_w], splitByRow=1)
    code_tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), ROW_ZEBRA),
            ("BOX", (0, 0), (-1, -1), 0.6, BORDER_SUBTLE),
            ("TOPPADDING", (0, 0), (-1, -1), 0.7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0.7),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ])
    )
    story.append(code_tbl)
    story.append(Spacer(1, 10))

    # =========================================================================
    # SECTION VI: MULTIMEDIA QR CODES, LIVE WORKBENCH & IEEE REFERENCES
    # =========================================================================
    clean_app_url = app_url.strip() or "https://least-square-regression.streamlit.app"
    clean_video_url = video_url.strip() or "https://github.com/m0hvmedali/Least_Square_Regression-"

    qr_video_png = generate_qr_code_png(clean_video_url)
    qr_app_png = generate_qr_code_png(clean_app_url)

    qr_size = 30 * mm
    qr_img_video = Image(io.BytesIO(qr_video_png), width=qr_size, height=qr_size)
    qr_img_app = Image(io.BytesIO(qr_app_png), width=qr_size, height=qr_size)

    esc_video_url = xml_escape(clean_video_url)
    esc_app_url = xml_escape(clean_app_url)

    qr_desc_video = Paragraph(
        "<b>3D Manim &amp; Visual Theater Animations</b><br/>"
        "Scan to watch the 3D Orthogonal Projection &amp; Least Squares geometric animation.<br/>"
        f'<font size="7.8" color="#1E3A8A"><a href="{esc_video_url}">{esc_video_url}</a></font>',
        ref_style,
    )
    qr_desc_app = Paragraph(
        "<b>Live Interactive OLS Workbench</b><br/>"
        "Scan to open the interactive OLS Workbench and test custom datasets online.<br/>"
        f'<font size="7.8" color="#1E3A8A"><a href="{esc_app_url}">{esc_app_url}</a></font>',
        ref_style,
    )

    qr_callout = Table(
        [[qr_img_video, qr_desc_video, qr_img_app, qr_desc_app]],
        colWidths=[34 * mm, (content_w * 0.5) - 34 * mm, 34 * mm, (content_w * 0.5) - 34 * mm],
    )
    qr_callout.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), ROW_ZEBRA),
            ("BOX", (0, 0), (-1, -1), 0.75, BORDER_SUBTLE),
            ("LINEAFTER", (1, 0), (1, 0), 0.5, BORDER_SUBTLE),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (0, 0), "CENTER"),
            ("ALIGN", (2, 0), (2, 0), "CENTER"),
            ("TOPPADDING", (0, 0), (-1, -1), 8),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ])
    )

    story.append(
        KeepTogether([
            Paragraph("VI. INTERACTIVE ANIMATIONS, ONLINE WORKBENCH &amp; REFERENCES", sec_style),
            qr_callout,
            Spacer(1, 8),
            Paragraph(
                "[1] G. Strang, <i>Introduction to Linear Algebra</i>, 6th ed. Wellesley, MA, USA: "
                "Wellesley-Cambridge Press, 2023.",
                ref_style,
            ),
            Paragraph(
                "[2] D. C. Lay, S. R. Lay, and J. J. McDonald, <i>Linear Algebra and Its Applications</i>, "
                "6th ed. Boston, MA, USA: Pearson, 2021.",
                ref_style,
            ),
            Paragraph(
                "[3] L. N. Trefethen and D. Bau III, <i>Numerical Linear Algebra</i>. "
                "Philadelphia, PA, USA: SIAM, 1997.",
                ref_style,
            ),
            Paragraph(
                f'<b>Online Resources:</b> Live Workbench: <a href="{esc_app_url}" color="#1E3A8A">{esc_app_url}</a> '
                f'&nbsp;|&nbsp; Animation Repository: <a href="{esc_video_url}" color="#1E3A8A">{esc_video_url}</a>',
                ref_style,
            ),
        ])
    )

    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedIEEECanvas(*args, app_url=clean_app_url, **kwargs),
    )
    buf.seek(0)
    return buf.getvalue()
