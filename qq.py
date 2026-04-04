"""Q-Q plot for checking distribution normality.

One function:

* ``qq_plot`` — sample quantiles vs theoretical quantiles with reference line.

Example
-------
>>> import numpy as np
>>> from academic_plot import qq_plot, savefig
>>> data = np.random.normal(0, 1, 200)
>>> fig = qq_plot(data, title="Normality Check")
>>> savefig(fig, "qq_demo")
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .style import COLORS, PALETTE, FIGSIZES, GRID_ALPHA, GRID_LINEWIDTH, GRID_COLOR, Z_ORDER, savefig, apply_grid
from .utils import validate_arrays


def qq_plot(
    data: np.ndarray,
    *,
    dist: str = "norm",
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    color: str | None = None,
    marker_size: float = 12,
    marker_edgecolor: str = "white",
    marker_edgewidth: float = 0.3,
    ref_line_color: str | None = None,
    ref_line_linestyle: str = "--",
    ref_line_linewidth: float = 1.0,
    show_grid: bool = True,
    grid_alpha: float = GRID_ALPHA,
    grid_linewidth: float = GRID_LINEWIDTH,
    grid_color: str = GRID_COLOR,
    legend_loc: str = "best",
    figsize: tuple[float, float] = FIGSIZES["qq"],
) -> plt.Figure:
    """Q-Q plot comparing sample quantiles against a theoretical distribution.

    If the sample follows the specified distribution, points will lie along
    the reference line.  Systematic deviations indicate distributional
    mismatch (e.g. heavy tails, skewness).

    Parameters
    ----------
    data : np.ndarray
        1-D sample array.
    dist : str
        Theoretical distribution name passed to ``scipy.stats.probplot``.
        Common values: ``"norm"`` (default), ``"lognorm"``, ``"expon"``,
        ``"t"``, ``"uniform"``.
    xlabel : str or None
        x-axis label.  Defaults to ``"Theoretical quantiles (<dist>)"``.
    ylabel : str or None
        y-axis label.  Defaults to ``"Sample quantiles"``.
    title : str or None
        Subplot title.  Defaults to ``"Q-Q Plot"``.
    color : str or None
        Scatter point colour.  Falls back to ``PALETTE[0]``.
    marker_size : float
        Area of scatter markers (points²).
    marker_edgecolor : str
        Border colour of scatter markers.
    marker_edgewidth : float
        Border width of scatter markers.
    ref_line_color : str or None
        Colour of the reference line.  Falls back to ``COLORS["red"]``.
    ref_line_linestyle : str
        Style of the reference line.
    ref_line_linewidth : float
        Thickness of the reference line.
    show_grid : bool
        Show background grid.
    grid_alpha, grid_linewidth, grid_color
        Grid styling.
    legend_loc : str
        Legend location.
    figsize : tuple[float, float]
        Figure size in inches.

    Returns
    -------
    plt.Figure
    """
    validate_arrays(data, names=["data"])
    from scipy import stats

    # Resolve defaults that depend on *dist*
    c = color or PALETTE[0]
    rlc = ref_line_color or COLORS["red"]
    if xlabel is None:
        xlabel = f"Theoretical quantiles ({dist})"
    if ylabel is None:
        ylabel = "Sample quantiles"
    if title is None:
        title = "Q-Q Plot"

    # Compute theoretical and sample quantiles via scipy
    (theor_q, sorted_data), fit_params = stats.probplot(data, dist=dist)

    fig, ax = plt.subplots(figsize=figsize)

    # Scatter: sample vs theoretical quantiles
    ax.scatter(
        theor_q, sorted_data, s=marker_size, color=c,
        edgecolors=marker_edgecolor, linewidths=marker_edgewidth, zorder=Z_ORDER["data"],
    )

    # Reference line (least-squares fit through the quantiles)
    slope, intercept = fit_params[0], fit_params[1]
    x_line = np.array([theor_q.min(), theor_q.max()])
    ax.plot(
        x_line, slope * x_line + intercept, color=rlc,
        linewidth=ref_line_linewidth, linestyle=ref_line_linestyle,
        label="Reference", zorder=Z_ORDER["fill"],
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    apply_grid(ax, show=show_grid, alpha=grid_alpha, linewidth=grid_linewidth, color=grid_color)
    ax.minorticks_on()
    ax.legend(loc=legend_loc, frameon=False)

    fig.tight_layout(pad=0.3)
    return fig
