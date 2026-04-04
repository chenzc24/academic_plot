"""Nonlinear curve-fitting plots: polynomial, exponential, logarithmic,
sigmoid, power-law, and a multi-fit comparison overlay.

Each fit function uses ``scipy.optimize.curve_fit`` under the hood and
automatically annotates the plot with the fitted equation and R² value.

Available plot functions
------------------------
* ``poly_fit_plot``      — arbitrary-degree polynomial fit.
* ``exp_fit_plot``       — exponential:  ``y = a·exp(b·x) + c``.
* ``log_fit_plot``       — logarithmic:  ``y = a·ln(x) + b``.
* ``sigmoid_fit_plot``   — logistic sigmoid: ``y = L/(1+exp(-k(x-x₀))) + b``.
* ``power_fit_plot``     — power law:    ``y = a·x^b + c``.
* ``multi_fit_plot``     — overlay several models on one axes for comparison.

Example
-------
>>> from academic_plot import exp_fit_plot, savefig
>>> from academic_plot.utils import generate_sample_nonlinear
>>> x, y = generate_sample_nonlinear("exp")
>>> fig = exp_fit_plot(x, y, xlabel="Time (s)", ylabel="Amplitude")
>>> savefig(fig, "exp_demo")
"""

from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from .style import COLORS, MARKERS, PALETTE, FIGSIZES, GRID_ALPHA, GRID_LINEWIDTH, GRID_COLOR, Z_ORDER, savefig, apply_grid
from .utils import r2_score, validate_arrays


# ── Model (mathematical) definitions ────────────────────────────────────
#
# Each private function follows the signature ``f(x, *params) -> y``
# required by ``scipy.optimize.curve_fit``.
# The MODELS dict maps a short name to (function, initial-guess kwargs).

def _exp(x, a, b, c):
    """Exponential: y = a · exp(b·x) + c."""
    return a * np.exp(b * x) + c

def _log_full(x, a, b):
    """Logarithmic: y = a · ln(x) + b."""
    return a * np.log(x) + b

def _sigmoid(x, L, k, x0, b):
    """Logistic sigmoid: y = L / (1 + exp(-k(x - x₀))) + b."""
    return L / (1.0 + np.exp(-k * (x - x0))) + b

def _power(x, a, b, c):
    """Power law: y = a · x^b + c."""
    return a * np.power(x, b) + c

def _poly2(x, a, b, c):
    """2nd-order polynomial: y = a·x² + b·x + c."""
    return a * x**2 + b * x + c

# Registry: name → (callable, curve_fit kwargs such as ``p0`` and ``maxfev``).
MODELS: dict[str, tuple[callable, dict]] = {
    "poly2":   (_poly2,   {"p0": [1, 1, 0]}),
    "exp":     (_exp,     {"p0": [1, 0.5, 0], "maxfev": 5000}),
    "log":     (_log_full,{"p0": [1, 0]}),
    "sigmoid": (_sigmoid, {"p0": [5, 2, 2.5, 0], "maxfev": 5000}),
    "power":   (_power,   {"p0": [1, 2, 0], "maxfev": 5000}),
}


# ── Internal helpers ────────────────────────────────────────────────────

def _fit_and_plot(
    ax: plt.Axes,
    x: np.ndarray,
    y: np.ndarray,
    model_name: str,
    color: str,
    label: str | None = None,
    linewidth: float = 1.3,
) -> tuple[np.ndarray, float, str]:
    """Fit the named model, draw the curve on *ax*, and return metadata.

    Returns
    -------
    params : np.ndarray
        Fitted parameter values.
    r2 : float
        Coefficient of determination.
    eq : str
        Human-readable equation string with R².
    """
    fn, kw = MODELS[model_name]
    params, _ = curve_fit(fn, x, y, **kw)

    # Smooth curve for plotting (more points than raw data)
    x_smooth = np.linspace(x.min(), x.max(), 400)
    y_smooth = fn(x_smooth, *params)

    # Goodness of fit on the original data points
    y_pred = fn(x, *params)
    r2 = r2_score(y, y_pred)

    ax.plot(x_smooth, y_smooth, color=color, linewidth=linewidth,
            label=label or model_name)

    eq = _equation(model_name, params, r2)
    return params, r2, eq


def _equation(name: str, p: np.ndarray, r2: float) -> str:
    """Build a human-readable equation string with R² annotation."""
    parts = [f"R\u00b2 = {r2:.4f}"]
    match name:
        case "poly2":
            parts.insert(0, f"y = {p[0]:.3f}x\u00b2 + {p[1]:.3f}x + {p[2]:.3f}")
        case "exp":
            parts.insert(0, f"y = {p[0]:.3f}\u00b7e^({p[1]:.3f}x) + {p[2]:.3f}")
        case "log":
            parts.insert(0, f"y = {p[0]:.3f}\u00b7ln(x) + {p[1]:.3f}")
        case "sigmoid":
            parts.insert(0, f"y = {p[0]:.2f}/(1+e^(-{p[1]:.2f}(x-{p[2]:.2f})))+{p[3]:.2f}")
        case "power":
            parts.insert(0, f"y = {p[0]:.3f}\u00b7x^{p[1]:.3f} + {p[2]:.3f}")
    return "\n".join(parts)


def _base_ax(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str,
    ylabel: str,
    title: str | None,
    figsize: tuple[float, float],
    show_grid: bool,
    grid_alpha: float = GRID_ALPHA,
    grid_linewidth: float = GRID_LINEWIDTH,
    grid_color: str = GRID_COLOR,
    data_label: str = "Data",
    data_color: str = "#1B3A57",
    data_size: float = 10,
) -> tuple[plt.Figure, plt.Axes]:
    """Create a base Axes with scatter points and axis labels.

    This is the shared setup used by all nonlinear fit plots.
    """
    validate_arrays(x, y, names=["x", "y"])
    fig, ax = plt.subplots(figsize=figsize)
    ax.scatter(
        x, y, s=data_size, color=data_color,
        edgecolors="white", linewidths=0.3,
        zorder=Z_ORDER["data"], label=data_label,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    apply_grid(ax, show=show_grid, alpha=grid_alpha, linewidth=grid_linewidth, color=grid_color)
    ax.minorticks_on()
    return fig, ax


def _add_equation_box(
    ax: plt.Axes,
    text: str,
    *,
    x: float = 0.97,
    y: float = 0.55,
    ha: str = "right",
    fontsize: float = 6,
    box_fc: str = "white",
    box_ec: str = "#aaaaaa",
    box_lw: float = 0.5,
    box_alpha: float = 0.9,
) -> None:
    """Place an annotated equation box on the axes."""
    ax.text(
        x, y, text, transform=ax.transAxes, fontsize=fontsize,
        va="top", ha=ha, color="#333",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=box_fc,
                  edgecolor=box_ec, linewidth=box_lw, alpha=box_alpha),
    )


# ── Public API ──────────────────────────────────────────────────────────

def poly_fit_plot(
    x: np.ndarray,
    y: np.ndarray,
    degree: int = 2,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str | None = None,
    fit_color: str | None = None,
    fit_linewidth: float = 1.3,
    show_grid: bool = True,
    grid_alpha: float = GRID_ALPHA,
    grid_linewidth: float = GRID_LINEWIDTH,
    grid_color: str = GRID_COLOR,
    legend_loc: str = "best",
    figsize: tuple[float, float] = FIGSIZES["single"],
) -> plt.Figure:
    """Polynomial fit of arbitrary degree.

    Parameters
    ----------
    x, y : np.ndarray
        1-D data arrays.
    degree : int
        Polynomial degree (2 = quadratic, 3 = cubic, …).
    xlabel : str
        x-axis label.
    ylabel : str
        y-axis label.
    title : str or None
        Subplot title.
    fit_color : str or None
        Colour of the fit curve.  Falls back to ``COLORS["red"]``.
    fit_linewidth : float
        Thickness of the fit curve.
    show_grid : bool
        Show background grid.
    grid_alpha : float
        Grid opacity.
    grid_linewidth : float
        Grid thickness.
    grid_color : str
        Grid colour.
    legend_loc : str
        Legend location.
    figsize : tuple[float, float]
        Figure size in inches.

    Returns
    -------
    plt.Figure
    """
    fc = fit_color or COLORS["red"]
    fig, ax = _base_ax(x, y, xlabel=xlabel, ylabel=ylabel,
                       title=title, figsize=figsize, show_grid=show_grid,
                       grid_alpha=grid_alpha, grid_linewidth=grid_linewidth,
                       grid_color=grid_color)
    coef = np.polyfit(x, y, degree)
    x_s = np.linspace(x.min(), x.max(), 400)
    y_s = np.polyval(coef, x_s)
    r2 = r2_score(y, np.polyval(coef, x))
    ax.plot(x_s, y_s, color=fc, linewidth=fit_linewidth,
            label=f"Poly{degree} (R\u00b2={r2:.4f})")
    ax.legend(loc=legend_loc)
    fig.tight_layout(pad=0.3)
    return fig


def exp_fit_plot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str | None = None,
    fit_color: str | None = None,
    fit_linewidth: float = 1.3,
    eq_x: float = 0.97,
    eq_y: float = 0.55,
    eq_ha: str = "right",
    show_grid: bool = True,
    grid_alpha: float = GRID_ALPHA,
    grid_linewidth: float = GRID_LINEWIDTH,
    grid_color: str = GRID_COLOR,
    legend_loc: str = "best",
    figsize: tuple[float, float] = FIGSIZES["single"],
) -> plt.Figure:
    """Exponential fit: ``y = a · exp(b·x) + c``.

    Parameters
    ----------
    x, y : np.ndarray
        Data arrays.
    xlabel, ylabel : str
        Axis labels.
    title : str or None
        Subplot title.
    fit_color : str or None
        Colour of the fit curve.  Falls back to ``COLORS["red"]``.
    fit_linewidth : float
        Fit curve thickness.
    eq_x, eq_y : float
        Position of the equation box (axes coordinates 0–1).
    eq_ha : str
        Horizontal alignment of the equation box.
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
    fc = fit_color or COLORS["red"]
    fig, ax = _base_ax(x, y, xlabel=xlabel, ylabel=ylabel,
                       title=title, figsize=figsize, show_grid=show_grid,
                       grid_alpha=grid_alpha, grid_linewidth=grid_linewidth,
                       grid_color=grid_color)
    _, r2, eq = _fit_and_plot(ax, x, y, "exp", fc, linewidth=fit_linewidth)
    _add_equation_box(ax, eq, x=eq_x, y=eq_y, ha=eq_ha)
    ax.legend(loc=legend_loc)
    fig.tight_layout(pad=0.3)
    return fig


def log_fit_plot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str | None = None,
    fit_color: str | None = None,
    fit_linewidth: float = 1.3,
    eq_x: float = 0.97,
    eq_y: float = 0.55,
    eq_ha: str = "right",
    show_grid: bool = True,
    grid_alpha: float = GRID_ALPHA,
    grid_linewidth: float = GRID_LINEWIDTH,
    grid_color: str = GRID_COLOR,
    legend_loc: str = "best",
    figsize: tuple[float, float] = FIGSIZES["single"],
) -> plt.Figure:
    """Logarithmic fit: ``y = a · ln(x) + b``.

    Parameters
    ----------
    x, y : np.ndarray
        Data arrays.  All x values must be > 0.
    xlabel, ylabel : str
        Axis labels.
    title : str or None
        Subplot title.
    fit_color : str or None
        Colour of the fit curve.  Falls back to ``COLORS["green"]``.
    fit_linewidth : float
        Fit curve thickness.
    eq_x, eq_y : float
        Position of the equation box (axes coordinates 0–1).
    eq_ha : str
        Horizontal alignment of the equation box.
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
    fc = fit_color or COLORS["green"]
    fig, ax = _base_ax(x, y, xlabel=xlabel, ylabel=ylabel,
                       title=title, figsize=figsize, show_grid=show_grid,
                       grid_alpha=grid_alpha, grid_linewidth=grid_linewidth,
                       grid_color=grid_color)
    _, r2, eq = _fit_and_plot(ax, x, y, "log", fc, linewidth=fit_linewidth)
    _add_equation_box(ax, eq, x=eq_x, y=eq_y, ha=eq_ha)
    ax.legend(loc=legend_loc)
    fig.tight_layout(pad=0.3)
    return fig


def sigmoid_fit_plot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str | None = None,
    fit_color: str | None = None,
    fit_linewidth: float = 1.3,
    eq_x: float = 0.03,
    eq_y: float = 0.45,
    eq_ha: str = "left",
    show_grid: bool = True,
    grid_alpha: float = GRID_ALPHA,
    grid_linewidth: float = GRID_LINEWIDTH,
    grid_color: str = GRID_COLOR,
    legend_loc: str = "best",
    figsize: tuple[float, float] = FIGSIZES["single"],
) -> plt.Figure:
    """Sigmoid (logistic) fit: ``y = L / (1 + exp(-k·(x - x₀))) + b``.

    Parameters
    ----------
    x, y : np.ndarray
        Data arrays.
    xlabel, ylabel : str
        Axis labels.
    title : str or None
        Subplot title.
    fit_color : str or None
        Colour of the fit curve.  Falls back to ``COLORS["orange"]``.
    fit_linewidth : float
        Fit curve thickness.
    eq_x, eq_y : float
        Position of the equation box (axes coordinates 0–1).
    eq_ha : str
        Horizontal alignment of the equation box.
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
    fc = fit_color or COLORS["orange"]
    fig, ax = _base_ax(x, y, xlabel=xlabel, ylabel=ylabel,
                       title=title, figsize=figsize, show_grid=show_grid,
                       grid_alpha=grid_alpha, grid_linewidth=grid_linewidth,
                       grid_color=grid_color)
    _, r2, eq = _fit_and_plot(ax, x, y, "sigmoid", fc, linewidth=fit_linewidth)
    _add_equation_box(ax, eq, x=eq_x, y=eq_y, ha=eq_ha)
    ax.legend(loc=legend_loc)
    fig.tight_layout(pad=0.3)
    return fig


def power_fit_plot(
    x: np.ndarray,
    y: np.ndarray,
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str | None = None,
    fit_color: str | None = None,
    fit_linewidth: float = 1.3,
    eq_x: float = 0.97,
    eq_y: float = 0.55,
    eq_ha: str = "right",
    show_grid: bool = True,
    grid_alpha: float = GRID_ALPHA,
    grid_linewidth: float = GRID_LINEWIDTH,
    grid_color: str = GRID_COLOR,
    legend_loc: str = "best",
    figsize: tuple[float, float] = FIGSIZES["single"],
) -> plt.Figure:
    """Power-law fit: ``y = a · x^b + c``.

    Parameters
    ----------
    x, y : np.ndarray
        Data arrays.  All x values must be > 0.
    xlabel, ylabel : str
        Axis labels.
    title : str or None
        Subplot title.
    fit_color : str or None
        Colour of the fit curve.  Falls back to ``COLORS["purple"]``.
    fit_linewidth : float
        Fit curve thickness.
    eq_x, eq_y : float
        Position of the equation box (axes coordinates 0–1).
    eq_ha : str
        Horizontal alignment of the equation box.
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
    fc = fit_color or COLORS["purple"]
    fig, ax = _base_ax(x, y, xlabel=xlabel, ylabel=ylabel,
                       title=title, figsize=figsize, show_grid=show_grid,
                       grid_alpha=grid_alpha, grid_linewidth=grid_linewidth,
                       grid_color=grid_color)
    _, r2, eq = _fit_and_plot(ax, x, y, "power", fc, linewidth=fit_linewidth)
    _add_equation_box(ax, eq, x=eq_x, y=eq_y, ha=eq_ha)
    ax.legend(loc=legend_loc)
    fig.tight_layout(pad=0.3)
    return fig


def multi_fit_plot(
    x: np.ndarray,
    y: np.ndarray,
    models: Sequence[str] = ("poly2", "exp", "sigmoid"),
    *,
    xlabel: str = "x",
    ylabel: str = "y",
    title: str | None = None,
    fit_linewidth: float = 1.3,
    show_grid: bool = True,
    grid_alpha: float = GRID_ALPHA,
    grid_linewidth: float = GRID_LINEWIDTH,
    grid_color: str = GRID_COLOR,
    legend_loc: str = "best",
    eq_fontsize: float = 5.5,
    figsize: tuple[float, float] = FIGSIZES["multi_fit"],
) -> plt.Figure:
    """Overlay multiple curve fits on one axes for comparison.

    Each model is drawn in a different colour from the palette and its
    equation + R² are collected into a single annotation box.

    Parameters
    ----------
    x, y : np.ndarray
        Data arrays.
    models : sequence of str
        Model names to overlay.  Valid names: ``"poly2"``, ``"exp"``,
        ``"log"``, ``"sigmoid"``, ``"power"``.
    xlabel, ylabel : str
        Axis labels.
    title : str or None
        Subplot title.
    fit_linewidth : float
        Thickness for all fit curves.
    show_grid : bool
        Show background grid.
    grid_alpha, grid_linewidth, grid_color
        Grid styling.
    legend_loc : str
        Legend location.
    eq_fontsize : float
        Font size inside the equation annotation box.
    figsize : tuple[float, float]
        Figure size in inches.

    Returns
    -------
    plt.Figure
    """
    fig, ax = _base_ax(x, y, xlabel=xlabel, ylabel=ylabel,
                       title=title, figsize=figsize, show_grid=show_grid,
                       grid_alpha=grid_alpha, grid_linewidth=grid_linewidth,
                       grid_color=grid_color)

    equations: list[str] = []
    for i, name in enumerate(models):
        c = PALETTE[i % len(PALETTE)]
        _, r2, eq = _fit_and_plot(ax, x, y, name, c, linewidth=fit_linewidth)
        equations.append(eq)

    # Combine all equations into one annotation box
    eq_text = "\n\n".join(equations)
    _add_equation_box(ax, eq_text, x=0.97, y=0.97, fontsize=eq_fontsize)

    ax.legend(loc=legend_loc)
    fig.tight_layout(pad=0.3)
    return fig
