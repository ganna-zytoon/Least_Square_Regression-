# Academic Figure Labeling & Formatting Guidelines (IEEE / SIAM)

A reusable checklist for labeling, styling, and validating scientific plots and geometric diagrams before inserting them into a Word (`.docx`) or LaTeX (`.tex`) manuscript.

## 1. Axis Labels & Physical Units

Always follow the fixed template:

```text
Physical Quantity Name (symbol, unit)
```

- **Do:** `Satellite Pixel Displacement (x, ×100 px)`, `GPS Ground Distance (y, m)`, `Residual Error (eᵢ = bᵢ − ŷᵢ, m)`.
- **Don't:** Generic placeholders such as `Input Value (x)`, `Output`, or `Measured Value (y)`.
- **Consistency:** Match every variable name, symbol, and unit verbatim with the manuscript text and tables.

## 2. Mathematical Notation Consistency

Keep every symbol inside axes, legends, and annotations identical to the equations in the paper:

| Element | Rule | Example |
| :--- | :--- | :--- |
| Observed vs. Predicted | Distinguish measured values from fitted/predicted values with a hat | Observed: $y$ or $b_i$ · Predicted: $\hat{y}$ |
| Scalars & Variables | Lowercase italic | $x$, $y$, $m$, $n$, $e_i$ |
| Vectors | Lowercase bold | $\mathbf{b}$, $\mathbf{p}$, $\mathbf{e}$, $\hat{\mathbf{x}}$ |
| Matrices & Subspaces | Uppercase (upright operators) | $A$, $A^T A$, $\operatorname{Col}(A)$ |
| Multi-letter Acronyms | Upright Roman (never italic) | $\mathrm{SSE}$, $\mathrm{MSE}$, $\mathrm{RMSE}$, $\mathrm{GSD}$ |

## 3. Legend Discipline

- **Visible items only:** Include an entry in the legend *only* if it is clearly visible in the plot. If small features (such as residuals on a wide $y$-axis scale) are obscured behind markers, either remove them from the legend (when a dedicated residual plot exists) or add a zoomed inset panel.
- **Domain-specific labels:** Use concise, meaningful descriptions (`Observed GCPs`, `OLS Fit: ŷ = 11.7 + 60.1x`) rather than generic labels (`Measured Data`, `Line 1`).
- **Zero occlusion:** Position the legend in an open corner (or outside above the axes) so it never covers data markers, error bars, or curves.

## 4. Figure Titles vs. Captions

- **No internal title inside the image:** Under IEEE and SIAM standards, omit large titles above the plot area inside the exported graphic.
- **Caption strictly below the figure:** Place the full descriptive caption (`Fig. 1. ...`) directly **below** the graphic inside the Word or LaTeX document to avoid redundant titles and maintain uniform typography.

## 5. Colorblind-Safe & Grayscale-Safe Styling

- **Palette:** Use a restrained colorblind-safe palette (e.g., Okabe-Ito: `#0072B2` blue, `#D55E00` vermilion, `#009E73` teal, `#000000` black) with at most 3–4 distinct colors per figure.
- **Dual encoding (color + line style):** Differentiate curves with distinct roles (e.g., fitted range vs. extrapolation, zero baseline vs. $\pm\mathrm{RMSE}$ bounds) using **both** color and line style (`solid`, `dashed`, `dotted`) or marker shape (`circle`, `diamond`, `star`) so the figure remains legible when printed in grayscale.

## 6. Annotations & Export Quality

- **Clean callouts:** Label key points (e.g., `(6, 372.3 m)` or bar values `+2.1`, `-2.0`) in open whitespace with clear spacing so text never touches axes, curves, or borders.
- **Resolution & format:** Export as vector graphics (`.pdf`, `.svg`, `.eps`) whenever possible, or raster `.png` at **`≥ 300 DPI`** (`bbox_inches="tight"` in Matplotlib) with a serif font (`Times New Roman` / `STIX`, `8–10 pt` at final print size).

## 7. Quick 10-Second Pre-Submission Audit

- [ ] Both axes name the exact physical quantity, symbol, and unit matching the text/tables.
- [ ] Fitted equations use $\hat{y}$ (not $y$) and match manuscript notation verbatim.
- [ ] Every item in the legend is clearly visible on the plot, and nothing is overlapped.
- [ ] No redundant title is baked inside the top of the image; caption is placed below in the document.
- [ ] Distinct series differ in both color and line/marker style for grayscale print legibility.
- [ ] Exported as vector (`.pdf`/`.svg`) or `.png` at `≥ 300 DPI`.
