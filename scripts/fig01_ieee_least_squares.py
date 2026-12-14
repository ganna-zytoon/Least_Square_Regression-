# Import the required libraries
import numpy as np
import matplotlib.pyplot as plt

from src.plot_config import save_figure, setup_ieee_style

# Apply IEEE academic style without LaTeX
setup_ieee_style()

# Set figure size to IEEE single-column width
fig = plt.figure(figsize=(3.5, 2.6))

# Original data points
x = np.array([1, 2, 3, 4, 5])
y = np.array([71, 134, 190, 253, 312])

# Regression equation: y = 11.7 + 60.1x
x_line = np.linspace(0, 6, 100)
y_line = 11.7 + 60.1 * x_line

# Calculate predicted values
y_predicted = 11.7 + 60.1 * x

# Store the residual values
residuals = np.array([-0.8, 2.1, -2.0, 0.9, -0.2])

# Plot original data points using black-edged circles
plt.scatter(x, y, color='white', edgecolor='#000000',
            marker='o', s=25, label='Observed GCPs', zorder=3)

# Plot the regression line using a solid Okabe-Ito blue line
plt.plot(x_line, y_line, color='#0072B2',
         linestyle='-', linewidth=1.2,
         label=r'OLS Fit: $\hat{y} = 11.7 + 60.1x$')

# Draw vertical residual segments using gray dashed lines
for i in range(len(x)):
    plt.plot([x[i], x[i]],
             [y[i], y_predicted[i]],
             color='gray', linestyle='--',
             linewidth=1.0)

# Plot the extrapolated point using an Okabe-Ito vermilion star
plt.scatter(6, 372.3, color='#D55E00', edgecolor='#000000',
            marker='*', s=70, linewidth=0.5,
            label='Extrapolated Point', zorder=4)

# Add an annotation to the extrapolated point
plt.annotate(r'$x = 6,\ \hat{y} = 372.3\,\mathrm{m}$',
             xy=(6, 372.3),
             xytext=(3.5, 388),
             arrowprops=dict(arrowstyle='->',
                             color='#000000'),
             fontsize=8)

# Add axis labels
plt.xlabel(r'Satellite Pixel Displacement ($x$, $\times 100\,\mathrm{px}$)')
plt.ylabel(r'GPS Ground Distance ($y$, m)')

# Set axis limits
plt.xlim(0, 6.5)
plt.ylim(0, 420)

# Add a simple light gray grid
plt.grid(True, color='0.85',
         linestyle=':', linewidth=0.5)

# Display the legend
plt.legend(loc='upper left', fontsize=7.5, frameon=False)

# Adjust the figure layout
plt.tight_layout()

# Save the figure in organized output directories
save_figure(fig, 'fig01_ieee_least_squares', formats=('pdf', 'svg', 'png'), dpi=600)

# Display the final graph
plt.show()
