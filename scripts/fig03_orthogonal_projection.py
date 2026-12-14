# Import NumPy for mathematical calculations
import numpy as np

# Import Matplotlib for drawing the graph
import matplotlib.pyplot as plt

from src.plot_config import save_figure, setup_ieee_style

# Activate SciencePlots, IEEE, and disable LaTeX
setup_ieee_style()
plt.rcParams['mathtext.fontset'] = 'stix'

# Set figure size in inches
fig = plt.figure(figsize=(5.5, 3.4))

# Create a 3D drawing area
ax = fig.add_subplot(111, projection='3d')


# -----------------------------------
# 1. Define the plane Col(A)
# -----------------------------------

# Create values for the X and Y coordinates
x = np.linspace(-1, 3, 20)
y = np.linspace(-1, 3, 20)

# Create a grid from X and Y
X, Y = np.meshgrid(x, y)

# The plane equation is z = x + y
Z = X + Y

# Draw the plane using a light gray color
ax.plot_surface(X, Y, Z, color='lightgray',
                alpha=0.4, edgecolor='gray',
                linewidth=0.3)

# Add the plane name
ax.text(2, 2, 4.5, r'$\mathrm{Col}(A)$', color='black')


# -----------------------------------
# 2. Define the projection vector p
# -----------------------------------

# Choose a point that belongs to the plane
p = np.array([1, 1, 2])

# Draw the projection vector from the origin
ax.quiver(0, 0, 0, p[0], p[1], p[2],
          color='#0072B2', linewidth=2,
          linestyle='-',
          arrow_length_ratio=0.08)

# Add the projection label
ax.text(p[0] + 0.25, p[1] + 0.1, p[2],
        r'$\mathbf{p} = A\hat{\mathbf{x}}$', color='black',
        ha='left', va='center')


# -----------------------------------
# 3. Define the residual vector e
# -----------------------------------

# Define a normal vector to the plane
normal = np.array([-1, -1, 1]) / np.sqrt(3)

# Set the residual length to 3.15 meters
residual_length = 3.15

# Calculate the residual vector
e = residual_length * normal

# Draw the residual starting at the projection point p
ax.quiver(p[0], p[1], p[2],
          e[0], e[1], e[2],
          color='#D55E00', linewidth=2,
          linestyle='dashed',
          arrow_length_ratio=0.12)

# Add the residual label
ax.text(p[0] + 0.5 * e[0],
        p[1] + 0.5 * e[1] + 0.1,
        p[2] + 0.5 * e[2] + 0.38,
        r'$\mathbf{e} = \mathbf{b} - \mathbf{p}$', color='black',
        ha='center', va='bottom')


# -----------------------------------
# 4. Define the vector b
# -----------------------------------

# Calculate b using b = p + e
b = p + e

# Draw vector b from the origin
ax.quiver(0, 0, 0, b[0], b[1], b[2],
          color='#000000', linewidth=2,
          linestyle='dotted',
          arrow_length_ratio=0.08)

# Add the vector b label
ax.text(b[0], b[1], b[2] + 0.38,
        r'$\mathbf{b} \notin \mathrm{Col}(A)$', color='black',
        ha='center', va='bottom')


# -----------------------------------
# 5. Mark the important points
# -----------------------------------

# Mark the origin
ax.scatter(0, 0, 0, color='#000000', s=20)

# Mark the projection point
ax.scatter(p[0], p[1], p[2], color='#000000', s=25)

# Mark the end of vector b
ax.scatter(b[0], b[1], b[2], color='#000000', s=25)


# -----------------------------------
# 6. Show the 90 degree angle
# -----------------------------------

# Add an annotation for perpendicular vectors
ax.text(0.55, 0.55, 1.95,
        r'$90^\circ$', fontsize=9, ha='center', va='center')

# Explain the orthogonality condition
ax.text2D(0.03, 0.93, r'$A^T \mathbf{e} = \mathbf{0}$',
          transform=ax.transAxes, fontsize=9)


# -----------------------------------
# 7. Set axis labels
# -----------------------------------

# Name the three axes
ax.set_xlabel(r'Coordinate ($x$, m)')
ax.set_ylabel(r'Coordinate ($y$, m)')
ax.set_zlabel(r'Coordinate ($z$, m)')


# -----------------------------------
# 8. Set the viewing angle
# -----------------------------------

# Adjust the 3D viewing direction
ax.view_init(elev=25, azim=-55)

# Make the three axes use equal proportions
ax.set_box_aspect((1, 1, 1))


# -----------------------------------
# 9. Save the graph
# -----------------------------------

# Save the figure in organized output directories
save_figure(fig, 'fig03_orthogonal_projection', formats=('pdf', 'svg', 'png'), dpi=600)

# Display the graph
plt.show()
