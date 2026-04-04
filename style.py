"""Centralised academic style for all plots.

This module defines the global visual defaults used across every plot type
in the ``academic_plot`` package.  The style is inspired by figures found in
Nature / Science journals and emphasises:

* Thin axes with inward-pointing ticks on all four sides.
* A colour-blind-safe, print-friendly 10-colour palette.
* Arial / Helvetica sans-serif fonts at publication sizes (7–10 pt).
* High-DPI output (600 dpi PNG + SVG by default).

Quick start
-----------
>>> from academic_plot.style import apply_style, savefig, COLORS
>>> apply_style()                       # or just import academic_plot (auto-applied)
>>> import matplotlib.pyplot as plt
>>> fig, ax = plt.subplots()
>>> ax.plot([1, 2, 3], [4, 5, 6], color=COLORS["blue"])
>>> savefig(fig, "my_plot")             # saves outputs/my_plot.png + .svg

Customising the style
---------------------
Edit the ``rcParams`` dict inside ``apply_style()``, or override individual
values after calling it:

>>> apply_style()
>>> import matplotlib as mpl
>>> mpl.rcParams["font.size"] = 10      # increase global font size
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib as mpl
import matplotlib.axes
import matplotlib.pyplot as plt

# ── Colour palette (colour-blind-safe, print-friendly) ─────────────────
#
# Each entry is named so you can pick by semantic meaning:
#     >>> from academic_plot.style import COLORS
#     >>> ax.plot(x, y, color=COLORS["blue"])
#
# The full list is also available as PALETTE for automatic cycling.
COLORS: dict[str, str] = {
    "blue":   "#2171B5",
    "red":    "#CB181D",
    "green":  "#238B45",
    "orange": "#D94801",
    "purple": "#6A51A3",
    "teal":   "#006D75",
    "brown":  "#8C564B",
    "pink":   "#E377C2",
    "gray":   "#7F7F7F",
    "olive":  "#808000",
}

# Ordered palette used for automatic colour cycling in multi-series plots.
PALETTE: list[str] = list(COLORS.values())

# Common marker shapes for scatter / line plots.
MARKERS: list[str] = ["o", "s", "D", "^", "v", "P", "X", "h", "p", "*"]

# Common line styles for multi-series plots.
LINESTYLES: list[str] = ["-", "--", "-.", ":"]

# Recommended figure sizes (width, height) in inches.
FIGSIZES: dict[str, tuple[float, float]] = {
    "single": (3.5, 2.6),       # single-series plots
    "wide": (3.8, 2.8),         # multi-series / grouped
    "wide_large": (4.2, 2.8),   # grouped bar with legend
    "square": (3.5, 3.5),       # radar / square aspect
    "large_square": (4.0, 4.0), # multi-radar
    "tall": (3.8, 4.0),         # dual-panel (bode)
    "contour": (3.8, 3.0),      # contour plots
    "forest": (3.8, 3.6),       # forest plots
    "multi_fit": (4.0, 3.0),    # multi-fit comparison
    "multi_band": (4.2, 3.0),   # multi confidence band
    "qq": (3.2, 3.0),           # Q-Q plots
}

# Grid styling defaults.
GRID_ALPHA: float = 0.25
GRID_LINEWIDTH: float = 0.3
GRID_COLOR: str = "#888888"

# Z-order layer constants.
Z_ORDER: dict[str, int] = {
    "background": 1,
    "fill": 2,
    "data": 3,
    "summary": 4,
}


def apply_grid(
    ax: matplotlib.axes.Axes,
    *,
    show: bool = True,
    alpha: float = GRID_ALPHA,
    linewidth: float = GRID_LINEWIDTH,
    color: str = GRID_COLOR,
    axis: str = "both",
) -> None:
    """Apply grid styling to an Axes, consistent with the academic style.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The matplotlib Axes to style.
    show : bool
        Whether to show the grid.
    alpha : float
        Grid line opacity.
    linewidth : float
        Grid line thickness.
    color : str
        Grid line colour.
    axis : str
        Which axes to draw grid on: ``"both"``, ``"x"``, or ``"y"``.
    """
    if show:
        ax.grid(True, axis=axis, linewidth=linewidth, alpha=alpha, color=color)
        ax.set_axisbelow(True)


def apply_style() -> None:
    """Apply the academic rcParams to the current matplotlib context.

    Call this once at the start of your script (or rely on the auto-apply
    at import time).  You can freely override any rcParam afterwards.

    Example
    -------
    >>> apply_style()
    >>> import matplotlib as mpl
    >>> mpl.rcParams["axes.titlesize"] = 12   # custom override
    """
    mpl.rcParams.update(
        {
            # ── Fonts ──────────────────────────────────────────────────
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,                       # base font size (pt)
            "mathtext.fontset": "custom",         # match math to body font
            "mathtext.rm": "Arial",
            "mathtext.it": "Arial:italic",
            "mathtext.bf": "Arial:bold",

            # ── Axes ───────────────────────────────────────────────────
            "axes.labelsize": 9,                  # x/y label font size
            "axes.titlesize": 10,                 # subplot title size
            "axes.linewidth": 0.6,                # spine thickness
            "axes.edgecolor": "#333333",          # spine colour
            "axes.labelcolor": "#1A1A1A",         # label text colour
            "axes.grid": False,                   # grid off by default

            # ── Ticks ──────────────────────────────────────────────────
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "xtick.direction": "in",              # inward ticks (journal style)
            "ytick.direction": "in",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.4,
            "ytick.minor.width": 0.4,
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.minor.size": 2.5,
            "ytick.minor.size": 2.5,
            "xtick.top": True,                    # show ticks on all 4 sides
            "ytick.right": True,

            # ── Lines & markers ────────────────────────────────────────
            "lines.linewidth": 1.2,
            "lines.markersize": 4,

            # ── Legend ─────────────────────────────────────────────────
            "legend.fontsize": 7,
            "legend.frameon": False,              # no box around legend
            "legend.handlelength": 1.8,

            # ── Figure / save ──────────────────────────────────────────
            "figure.dpi": 150,                    # screen resolution
            "figure.facecolor": "white",
            "savefig.dpi": 600,                   # publication-quality output
            "savefig.bbox": "tight",              # crop whitespace
            "savefig.facecolor": "white",
            "savefig.pad_inches": 0.04,
        }
    )


def color_cycle(n: int) -> list[str]:
    """Return *n* colours from the palette, cycling if needed.

    Parameters
    ----------
    n : int
        Number of colours requested.

    Returns
    -------
    list[str]
        Hex colour strings.

    Example
    -------
    >>> color_cycle(3)
    ['#2171B5', '#CB181D', '#238B45']
    """
    return [PALETTE[i % len(PALETTE)] for i in range(n)]


def savefig(
    fig: plt.Figure,
    name: str,
    out_dir: str | Path = "outputs",
    formats: Sequence[str] = ("png", "svg"),
    dpi: int = 600,
) -> list[Path]:
    """Save a figure to disk in one or more formats.

    Parameters
    ----------
    fig : plt.Figure
        The matplotlib Figure to save.
    name : str
        File stem (without extension), e.g. ``"my_plot"``.
    out_dir : str or Path
        Output directory.  Created automatically if it does not exist.
    formats : sequence of str
        File extensions to export, e.g. ``("png", "svg", "pdf")``.
    dpi : int
        Rasterisation resolution (only affects PNG / JPG).

    Returns
    -------
    list[Path]
        Paths of all saved files.

    Example
    -------
    >>> savefig(fig, "result", out_dir="figures", formats=("png", "pdf"))
    [PosixPath('figures/result.png'), PosixPath('figures/result.pdf')]
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for fmt in formats:
        p = out / f"{name}.{fmt}"
        fig.savefig(p, dpi=dpi, bbox_inches="tight", facecolor="white")
        paths.append(p)
    return paths


# Auto-apply on import so every plot starts with the right defaults.
# This means ``import academic_plot`` is sufficient — you do not need to
# call ``apply_style()`` manually unless you want to reset after changes.
apply_style()
