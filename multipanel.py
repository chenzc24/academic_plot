"""Multi-panel subplot grid for combining several plot types in one figure.

One function:

* ``multipanel_plot`` — create an ``nrows × ncols`` grid where each cell
  is drawn by a user-supplied function.

Example
-------
>>> from academic_plot import multipanel_plot, savefig
>>> import numpy as np
>>> panels = [
...     {"plot_fn": lambda ax: ax.plot([1,2,3], [1,4,9]),
...      "title": "Curve", "xlabel": "x", "ylabel": "y"},
...     {"plot_fn": lambda ax: ax.bar(["A","B"], [3,5]),
...      "title": "Bar", "ylabel": "Value"},
... ]
>>> fig = multipanel_plot(panels, nrows=1, ncols=2)
>>> savefig(fig, "multipanel_demo")
"""

from __future__ import annotations

from typing import Callable, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .style import apply_style, savefig


def multipanel_plot(
    panels: Sequence[dict],
    *,
    nrows: int,
    ncols: int,
    title: str | None = None,
    subplot_title_fontsize: float = 9,
    suptitle_fontsize: float = 10,
    figsize: tuple[float, float] | None = None,
    cell_width: float = 2.8,
    cell_height: float = 2.4,
    cell_gap: float = 0.3,
    sharex: bool = False,
    sharey: bool = False,
    tight_pad: float = 0.35,
) -> plt.Figure:
    """Create a grid of subplots from a list of panel specifications.

    Each element of *panels* is a dict with keys:

    ============ ============ =============================================
    Key          Required     Description
    ============ ============ =============================================
    ``plot_fn``  Yes          ``callable(ax)`` — draws on a single Axes.
    ``title``    No           Subplot title string.
    ``xlabel``   No           x-axis label for this subplot.
    ``ylabel``   No           y-axis label for this subplot.
    ============ ============ =============================================

    Unused grid cells (when ``len(panels) < nrows * ncols``) are hidden
    automatically.

    Parameters
    ----------
    panels : sequence of dict
        Panel definitions (see table above), in row-major order.
    nrows, ncols : int
        Grid dimensions.
    title : str or None
        Super-title for the entire figure.
    subplot_title_fontsize : float
        Font size for individual subplot titles.
    suptitle_fontsize : float
        Font size for the super-title.
    figsize : tuple[float, float] or None
        Manual figure size.  Auto-calculated from cell dimensions if ``None``.
    cell_width : float
        Width of each subplot cell (inches), used for auto-sizing.
    cell_height : float
        Height of each subplot cell (inches), used for auto-sizing.
    cell_gap : float
        Gap between cells (inches), used for auto-sizing.
    sharex : bool
        Share x-axis limits across subplots.
    sharey : bool
        Share y-axis limits across subplots.
    tight_pad : float
        Padding passed to ``fig.tight_layout()``.

    Returns
    -------
    plt.Figure

    Raises
    ------
    ValueError
        If ``len(panels) > nrows * ncols``.
    """
    n = nrows * ncols
    if len(panels) > n:
        raise ValueError(
            f"Too many panels ({len(panels)}) for {nrows}x{ncols} grid."
        )

    # Auto-calculate figure size from cell dimensions
    if figsize is None:
        fw = cell_width * ncols + cell_gap * (ncols - 1)
        fh = cell_height * nrows + cell_gap * (nrows - 1)
        if title:
            fh += 0.35  # extra room for the super-title
        figsize = (fw, fh)

    # squeeze=False ensures axes is always a 2-D array
    fig, axes = plt.subplots(
        nrows, ncols, figsize=figsize,
        sharex=sharex, sharey=sharey, squeeze=False,
    )

    # Populate each panel
    for idx, panel in enumerate(panels):
        r, c = divmod(idx, ncols)
        ax = axes[r][c]
        panel["plot_fn"](ax)  # let the user draw on this Axes

        if "title" in panel:
            ax.set_title(panel["title"], fontsize=subplot_title_fontsize)
        if "xlabel" in panel:
            ax.set_xlabel(panel["xlabel"])
        if "ylabel" in panel:
            ax.set_ylabel(panel["ylabel"])

    # Hide unused cells
    for idx in range(len(panels), n):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    if title:
        fig.suptitle(title, fontsize=suptitle_fontsize, y=1.0)

    fig.tight_layout(
        pad=tight_pad,
        rect=[0, 0, 1, 0.97] if title else None,
    )
    return fig
