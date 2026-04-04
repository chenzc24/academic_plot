"""Radar (spider) chart plots for comparing multi-dimensional data.

Useful for comparing models, products, or subjects across several
quantitative metrics displayed on radial axes.

Two functions are provided:

* ``radar_plot`` — single-series radar chart.
* ``multi_radar_plot`` — overlay multiple series for comparison.

Example
-------
>>> import numpy as np
>>> from academic_plot import radar_plot, multi_radar_plot, savefig
>>> labels = ["Speed", "Accuracy", "Recall", "F1", "Robustness"]
>>> values = np.array([0.9, 0.85, 0.88, 0.82, 0.78])
>>> fig = radar_plot(values, labels, title="Model A")
>>> savefig(fig, "radar_demo")
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from .style import COLORS, PALETTE, FIGSIZES, savefig
from .utils import validate_arrays


def radar_plot(
    values: np.ndarray,
    labels: Sequence[str],
    *,
    title: str | None = None,
    fill: bool = True,
    fill_alpha: float = 0.15,
    color: str | None = None,
    linewidth: float = 1.2,
    label: str | None = None,
    grid_color: str = "#cccccc",
    grid_linewidth: float = 0.4,
    label_fontsize: float = 7,
    title_fontsize: float = 10,
    figsize: tuple[float, float] = FIGSIZES["square"],
) -> plt.Figure:
    """Single-series radar (spider) chart.

    Parameters
    ----------
    values : np.ndarray
        1-D array of metric values, one per axis.  Length must match *labels*.
    labels : sequence of str
        Axis labels — one per value.
    title : str or None
        Chart title.  No title if ``None``.
    fill : bool
        Shade the interior of the polygon.
    fill_alpha : float
        Fill opacity (0 = transparent, 1 = opaque).
    color : str or None
        Line / fill colour.  Falls back to ``PALETTE[0]``.
    linewidth : float
        Line thickness of the radar outline.
    label : str or None
        Legend label for the series.
    grid_color : str
        Colour of the polar grid lines.
    grid_linewidth : float
        Thickness of the polar grid lines.
    label_fontsize : float
        Font size for axis (metric) labels.
    title_fontsize : float
        Font size for the chart title.
    figsize : tuple[float, float]
        Figure size in inches.

    Returns
    -------
    plt.Figure
        The matplotlib Figure object.
    """
    validate_arrays(values, names=["values"])
    n = len(values)

    # Compute evenly-spaced angles around the circle.
    # endpoint=False so the last axis does not overlap the first.
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)

    # Close the polygon by appending the first value / angle again.
    values_c = np.append(values, values[0])
    angles_c = np.append(angles, angles[0])

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

    c = color or PALETTE[0]
    ax.plot(angles_c, values_c, color=c, linewidth=linewidth, label=label)
    if fill:
        ax.fill(angles_c, values_c, color=c, alpha=fill_alpha)

    # Place labels at the tip of each axis
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=label_fontsize)

    # Hide the radial tick numbers (often cluttering in radar charts)
    ax.set_yticklabels([])

    # Remove the outer polar spine for a cleaner look
    ax.spines["polar"].set_visible(False)

    ax.grid(color=grid_color, linewidth=grid_linewidth)

    if title:
        ax.set_title(title, pad=14, fontsize=title_fontsize)
    if label:
        ax.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))

    fig.tight_layout(pad=0.4)
    return fig


def multi_radar_plot(
    data: Sequence[dict],
    labels: Sequence[str],
    *,
    title: str | None = None,
    fill: bool = True,
    fill_alpha: float = 0.10,
    linewidth: float = 1.2,
    grid_color: str = "#cccccc",
    grid_linewidth: float = 0.4,
    label_fontsize: float = 7,
    title_fontsize: float = 10,
    figsize: tuple[float, float] = FIGSIZES["large_square"],
) -> plt.Figure:
    """Multi-series radar chart for side-by-side comparison.

    Each dict in *data* may contain:

    ========== ============ =============================================
    Key        Required     Description
    ========== ============ =============================================
    ``values`` Yes          1-D array matching *labels* length.
    ``label``  No           Legend label (default ``"Series N"``).
    ``color``  No           Hex colour (auto-cycled if omitted).
    ========== ============ =============================================

    Parameters
    ----------
    data : sequence of dict
        Each dict provides ``values`` and optional style overrides.
    labels : sequence of str
        Axis labels shared by all series.
    title : str or None
        Chart title.
    fill : bool
        Shade the interior of each polygon.
    fill_alpha : float
        Fill opacity per series.
    linewidth : float
        Line thickness for each series outline.
    grid_color : str
        Polar grid colour.
    grid_linewidth : float
        Polar grid thickness.
    label_fontsize : float
        Font size for axis labels.
    title_fontsize : float
        Font size for the title.
    figsize : tuple[float, float]
        Figure size in inches.

    Returns
    -------
    plt.Figure
        The matplotlib Figure object.

    Example
    -------
    >>> data = [
    ...     {"values": [0.9, 0.8, 0.7], "label": "Model A"},
    ...     {"values": [0.7, 0.9, 0.8], "label": "Model B"},
    ... ]
    >>> fig = multi_radar_plot(data, ["Speed", "Acc", "Recall"])
    """
    n = len(labels)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    angles_c = np.append(angles, angles[0])

    fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))

    for i, ds in enumerate(data):
        v = np.asarray(ds["values"], dtype=float)
        v_c = np.append(v, v[0])  # close the polygon
        c = ds.get("color", PALETTE[i % len(PALETTE)])
        lbl = ds.get("label", f"Series {i + 1}")

        ax.plot(angles_c, v_c, color=c, linewidth=linewidth, label=lbl)
        if fill:
            ax.fill(angles_c, v_c, color=c, alpha=fill_alpha)

    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=label_fontsize)
    ax.set_yticklabels([])
    ax.spines["polar"].set_visible(False)
    ax.grid(color=grid_color, linewidth=grid_linewidth)

    if title:
        ax.set_title(title, pad=14, fontsize=title_fontsize)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))

    fig.tight_layout(pad=0.4)
    return fig
