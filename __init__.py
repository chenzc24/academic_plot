"""academic_plot — publication-quality plot toolkit with one consistent style.

Importing this package automatically applies a journal-inspired matplotlib
style (thin axes, inward ticks, colour-blind-safe palette, 600 DPI output).

Quick start
-----------
>>> from academic_plot import linear_plot, savefig
>>> import numpy as np
>>> fig = linear_plot(np.array([1,2,3]), np.array([4,5,6]),
...                   xlabel="Time (s)", ylabel="Voltage (V)")
>>> savefig(fig, "my_plot")  # saves outputs/my_plot.png + .svg

Plot categories
---------------
**Linear**
    ``linear_plot``, ``multi_line_plot``
**Nonlinear curve fitting**
    ``poly_fit_plot``, ``exp_fit_plot``, ``log_fit_plot``,
    ``sigmoid_fit_plot``, ``power_fit_plot``, ``multi_fit_plot``
**Radar**
    ``radar_plot``, ``multi_radar_plot``
**Bar**
    ``bar_plot``, ``grouped_bar_plot``, ``stacked_bar_plot``
**Distribution**
    ``box_plot``, ``violin_plot``, ``histogram_plot``
**Scatter with error bars**
    ``errorbar_plot``, ``multi_errorbar_plot``
**Heatmap**
    ``heatmap``
**Contour**
    ``contour_plot``
**Bode**
    ``bode_plot``
**Confidence band**
    ``confidence_band_plot``, ``multi_confidence_band_plot``
**Forest (meta-analysis)**
    ``forest_plot``
**Q-Q**
    ``qq_plot``
**Multi-panel**
    ``multipanel_plot``

Utilities
---------
``savefig``       — save to PNG / SVG / PDF at 600 DPI.
``apply_style``   — re-apply the global style after manual overrides.
``COLORS``        — named colour dict (e.g. ``COLORS["blue"]``).
``PALETTE``       — ordered list for auto-cycling.
``r2_score``      — coefficient of determination helper.
"""

from .style import (
    apply_style,
    COLORS,
    MARKERS,
    LINESTYLES,
    FIGSIZES,
    GRID_ALPHA,
    GRID_LINEWIDTH,
    GRID_COLOR,
    Z_ORDER,
    savefig,
    color_cycle,
)
from .linear import linear_plot, multi_line_plot
from .nonlinear import (
    poly_fit_plot,
    exp_fit_plot,
    log_fit_plot,
    sigmoid_fit_plot,
    power_fit_plot,
    multi_fit_plot,
)
from .radar import radar_plot, multi_radar_plot
from .bar import bar_plot, grouped_bar_plot, stacked_bar_plot
from .distribution import box_plot, violin_plot, histogram_plot
from .scatter_error import errorbar_plot, multi_errorbar_plot
from .heatmap import heatmap
from .contour import contour_plot
from .bode import bode_plot
from .fill_between import confidence_band_plot, multi_confidence_band_plot
from .forest import forest_plot
from .qq import qq_plot
from .multipanel import multipanel_plot
from .utils import r2_score, generate_sample_linear, generate_sample_nonlinear, validate_arrays, validate_matrix
