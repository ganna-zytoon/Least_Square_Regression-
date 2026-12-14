# LA_PROJECT — Linear Algebra Least Squares Regression Workspace

بيئة عمل كاملة ومتوافقة مع معمارية `Blueprint.pdf` (فصل النواة الرياضية عن طبقات العرض والرسوم، مع توحيد المخرجات والتقرير النهائي).

## هيكل المشروع الكامل

```text
LA_PROJECT/
├── .venv/                          # البيئة الافتراضية لبايثون
├── .vscode/
│   └── settings.json               # إعدادات المفسر و PYTHONPATH و pytest
├── docs/                           # المستندات المرجعية (مثل Blueprint)
├── data/
│   ├── raw/                        # البيانات الخام
│   ├── processed/                  # البيانات المعالجة
│   └── validation/                 # بيانات الاختبار الكبيرة (General Validation)
├── src/                            # المعمارية الأساسية للنظام (Blueprint Core)
│   ├── __init__.py                 # التصدير الموحد للواجهات والثوابت
│   ├── contracts.py                # عقد قاموس النتائج الموحد (Single Source of Truth)
│   ├── preprocessing.py            # دالة prepare_data(x_raw, y_raw)
│   ├── solver.py                   # كلاس Lest_Square_Regression (Pure NumPy)
│   ├── latex_renderer.py           # الفرع A: render_latex_formulas(results)
│   ├── visualizer.py               # الفرع B: plot_regression_results(results)
│   └── plot_config.py              # ثوابت المسارات وإعدادات IEEE ودوال الحفظ
├── scripts/                        # السكريبتات التنفيذية والتوضيحية
│   ├── __init__.py
│   ├── fig01_ieee_least_squares.py # مثال رقمي: خط الانحدار والاستقراء
│   ├── fig02_residual_error_gcps.py# مثال رقمي: بواقي الأخطاء وحدود RMSE
│   ├── fig03_orthogonal_projection.py # مفهوم الإسقاط العمودي ثلاثي الأبعاد
│   ├── run_demo.py                 # نقطة تشغيل العرض المباشر (Week 14 Live Demo)
│   └── validation/                 # سكريبتات اختبار تعميم الخوارزمية
│       └── __init__.py
├── notebooks/                      # دفاتر Jupyter للعرض المباشر والمناقشة
├── tests/                          # اختبارات pytest لعقد القاموس والمنطق الرياضي
│   └── __init__.py
├── outputs/                        # المخرجات المُولّدة تلقائياً
│   ├── figures/
│   │   ├── pdf/                    # ملفات PDF المتجهية
│   │   ├── svg/                    # ملفات SVG
│   │   └── png/                    # صور PNG عالية الدقة (600 DPI)
│   ├── tables/                     # الجداول والنتائج الرقمية
│   └── latex/                      # مخرجات معادلات LaTeX (.tex)
├── report/                         # تجميع التقرير النهائي للفريق (أقسام a–e)
│   ├── sections/
│   │   ├── a_intro/
│   │   ├── b_application/
│   │   ├── c_math/
│   │   ├── d_numerical_example/
│   │   └── e_references/
│   ├── latex/                      # ملفات التجميع الموحدة للـ LaTeX
│   └── final/                      # نسخة PDF النهائية الجاهزة للتسليم
├── academic_figure_labeling_guidelines.md
├── .gitignore
├── requirements.txt
└── README.md
```

## تدفق البيانات في النظام (Blueprint Pipeline)

1. **`prepare_data(x_raw, y_raw)`** في `src/preprocessing.py`: التحقق من المدخلات وبناء مصفوفة التصميم $A = [1, x]$ ومتجه القيم الحقيقية $\mathbf{b}$.
2. **`Lest_Square_Regression(A, b)`** في `src/solver.py`: نواة رياضية بحتة باستخدام `NumPy` فقط دون أي كود طباعة أو رسم، وتُرجع قاموساً موحداً مطابقاً لعقد `RegressionResults` في `src/contracts.py`:
   - `A`, `b`, `ATA`, `ATb`, `x_hat`, `y_pred`, `residuals`, `metrics` (`SSE`, `MSE`, `RMSE`, `R2`, `orthogonality_check`).
3. **الفرع A — `render_latex_formulas(results)`** في `src/latex_renderer.py`: تحويل الأرقام والمصفوفات إلى صيغ LaTeX منسقة.
4. **الفرع B — `plot_regression_results(results)`** في `src/visualizer.py`: توليد الرسوم البيانية المتوافقة مع معايير IEEE ودليل `academic_figure_labeling_guidelines.md`.

## تقسيم العمل بالتوازي بين الفريق

- **المسار الرياضي (`src/preprocessing.py`, `src/solver.py`, `tests/`):** بناء وتجهيز الخوارزمية والتحقق من شروط $\det(A^T A) \neq 0$ و $A^T \mathbf{e} = \mathbf{0}$.
- **مسار العرض الرياضي (`src/latex_renderer.py`):** تنسيق المصفوفات والمعادلات بالاعتماد على مفاتيح `src/contracts.py`.
- **مسار الرسوم البيانية (`src/visualizer.py`, `scripts/`, `scripts/validation/`):** إنتاج الرسوم التوضيحية ورسوم المثال الرقمي والتحقق العام.
- **مسار التقرير النهائي (`report/sections/a_intro` إلى `e_references`, `report/final/`):** تجميع مسودات الفريق وتوحيد الرموز (`A`, `b`, `x_hat`, `e`) وإخراج ملف PDF النهائي.

## تشغيل السكريبتات الحالية

```powershell
.\.venv\Scripts\python.exe -m scripts.fig01_ieee_least_squares
.\.venv\Scripts\python.exe -m scripts.fig02_residual_error_gcps
.\.venv\Scripts\python.exe -m scripts.fig03_orthogonal_projection
```

وبعد استكمال دوال `src/` يمكن تشغيل العرض المباشر:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_demo
```

## الحزم المطلوبة

الحزم `numpy` و `matplotlib` و `SciencePlots` مثبتة بالفعل في `.venv`. لتثبيت بقية الحزم المذكورة في `Blueprint.pdf` (`sympy`, `ipython`, `jupyter`, `pytest`) عند البدء في التنفيذ:

```powershell
.\.venv\Scripts\pip.exe install -r requirements.txt
```
