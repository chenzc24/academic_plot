"""Contour plot for 2-D surface projections.

One function:

* ``contour_plot`` — filled or line contour from a callable or precomputed Z.

Example
-------
>>> import numpy as np
>>> from academic_plot import contour_plot, savefig
>>> def rosenbrock(X, Y):
...     return (1 - X)**2 + 100 * (Y - X**2)**2
>>> fig = contour_plot(rosenbrock, x=np.linspace(-2, 2, 200),
...                    y=np.linspace(-1, 3, 200))
>>> savefig(fig, "contour_demo")
"""

from __future__ import annotations

from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from .style import PALETTE, FIGSIZES, savefig


def contour_plot(
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    *,
    Z: np.ndarray | None = None,
    x: np.ndarray | None = None,
    y: np.ndarray | None = None,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str | None = None,
    levels: int = 15,
    filled: bool = True,
    cmap: str = "viridis",
    contour_line_color: str = "#333",
    contour_line_alpha: float = 0.4,
    show_colorbar: bool = True,
    colorbar_label: str | None = None,
    colorbar_tick_labelsize: float = 6.5,
    colorbar_fontsize: float = 7,
    figsize: tuple[float, float] = FIGSIZES["contour"],
) -> plt.Figure:
    """Contour plot from a callable or a precomputed Z matrix.

    You can supply data in one of two ways:

    1. **Callable** — pass a function ``fn(X, Y) -> Z`` where *X* and *Y*
       are 2-D meshgrid arrays.  Optional *x* and *y* override the default
       linspace ranges.
    2. **Precomputed** — pass ``Z`` (2-D array) together with 1-D ``x`` and
       ``y`` coordinate vectors.

    Parameters
    ----------
    fn : callable or None
        ``fn(X, Y) -> Z`` where X, Y are meshgrid arrays.
    Z : np.ndarray or None
        Precomputed 2-D surface values.
    x, y : np.ndarray or None
        1-D coordinate vectors.  Defaults to ``np.linspace(-5, 5, 120)``.
    xlabel, ylabel : str
        Axis labels.
    title : str or None
        Subplot title.
    levels : int
        Number of contour levels.
    filled : bool
        If ``True``, use filled contours (``contourf``); otherwise line
        contours (``contour``).
    cmap : str
        Matplotlib colormap name.
    contour_line_color : str
        Colour of the thin outline contours drawn on top.
    contour_line_alpha : float
        Opacity of the outline contours.
    show_colorbar : bool
        Display a colour bar beside the plot.
    colorbar_label : str or None
        Label on the colour bar.
    colorbar_tick_labelsize : float
        Font size of colour-bar tick labels.
    colorbar_fontsize : float
        Font size of colour-bar label.
    figsize : tuple[float, float]
        Figure size in inches.

    Returns
    -------
    plt.Figure

    Raises
    ------
    ValueError
        If neither *fn* nor *(Z, x, y)* is provided.
    """
    # ── Build the Z matrix ─────────────────────────────────────────────
    if fn is not None:
        if x is None:
            x = np.linspace(-5, 5, 120)
        if y is None:
            y = np.linspace(-5, 5, 120)
        X, Y = np.meshgrid(x, y)
        Z = fn(X, Y)
    else:
        if Z is None or x is None or y is None:
            raise ValueError("Provide either (fn) or (Z, x, y).")
        X, Y = np.meshgrid(x, y)

    fig, ax = plt.subplots(figsize=figsize)

    # Main contour layer (filled or line)
    if filled:
        cf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap)
    else:
        cf = ax.contour(X, Y, Z, levels=levels, cmap=cmap, linewidths=0.8)

    # Thin dark outlines for visual clarity
    ax.contour(X, Y, Z, levels=levels, colors=contour_line_color,
               linewidths=0.15, alpha=contour_line_alpha)

    # Optional colour bar
    if show_colorbar:
        cbar = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=colorbar_tick_labelsize)
        if colorbar_label:
            cbar.set_label(colorbar_label, fontsize=colorbar_fontsize)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")

    fig.tight_layout(pad=0.3)
    return fig
