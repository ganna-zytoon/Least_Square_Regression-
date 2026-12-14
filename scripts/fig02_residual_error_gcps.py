# Import the required libraries
import matplotlib.pyplot as plt

from src.plot_config import save_figure, setup_ieee_style

# Activate the IEEE style without requiring LaTeX
setup_ieee_style()
plt.rcParams['mathtext.fontset'] = 'stix'

# Create the GCP numbers
gcp = [1, 2, 3, 4, 5]

# Create the residual error values in meters
errors = [-0.8, 2.1, -2.0, 0.9, -0.2]

# Set the RMSE reference value
rmse = 1.41

# Create the figure with the required dimensions
fig = plt.figure(figsize=(5.8, 3.2))

# Draw the residual error bars
bars = plt.bar(
    gcp,
    errors,
    width=0.55,
    color='#99C7E0',
    edgecolor='#000000',
    linewidth=0.8,
    label='Residual Error'
)

# Add different patterns to positive and negative bars
for bar, value in zip(bars, errors):
    if value > 0:
        bar.set_hatch('///')  # Pattern for positive errors
    else:
        bar.set_hatch('\\\\')  # Pattern for negative errors

# Draw the zero reference line
plt.axhline(
    y=0,
    color='#000000',
    linewidth=1.0,
    linestyle='-',
    label='Zero Error'
)

# Draw the upper RMSE reference bound
plt.axhline(
    y=rmse,
    color='#D55E00',
    linewidth=1.0,
    linestyle='--'
)

# Draw the lower RMSE reference bound
plt.axhline(
    y=-rmse,
    color='#D55E00',
    linewidth=1.0,
    linestyle='--'
)

# Add one legend entry for both RMSE bounds
plt.plot(
    [],
    [],
    color='#D55E00',
    linestyle='--',
    label=r'$\pm\mathrm{RMSE}$ Bounds'
)

# Add an annotation for GCP 2
plt.annotate(
    r'Outside $\mathrm{RMSE}$ ($+2.1\,\mathrm{m}$)',
    xy=(2, 2.1),
    xytext=(2.35, 2.38),
    arrowprops=dict(arrowstyle='->', color='#000000'),
    fontsize=8
)

# Add an annotation for GCP 3
plt.annotate(
    r'Outside $\mathrm{RMSE}$ ($-2.0\,\mathrm{m}$)',
    xy=(3, -2.0),
    xytext=(3.25, -2.45),
    arrowprops=dict(arrowstyle='->', color='#000000'),
    fontsize=8
)

# Set the X-axis label
plt.xlabel(r'GCP Index ($i$)')

# Set the Y-axis label with its measurement unit
plt.ylabel(r'Residual Error ($e_i = b_i - \hat{y}_i$, m)')

# Set the X-axis range
plt.xlim(0.5, 5.5)

# Set the Y-axis range
plt.ylim(-2.8, 2.8)

# Set the positions of the X-axis ticks
plt.xticks(gcp)

# Add the legend
plt.legend(loc='upper right', fontsize=8, frameon=False)

# Adjust the spacing inside the figure
plt.tight_layout()

# Save the figure in organized output directories
save_figure(fig, 'fig02_residual_error_gcps', formats=('pdf', 'svg', 'png'), dpi=600)

# Display the graph
plt.show()
