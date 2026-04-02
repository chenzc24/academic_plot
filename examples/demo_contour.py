"""Demo: contour plot."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import contour_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    # ── Rosenbrock-like function ───────────────────────────────────────
    def rosenbrock(X, Y):
        return (1 - X) ** 2 + 100 * (Y - X**2) ** 2

    fig1 = contour_plot(
        rosenbrock,
        x=np.linspace(-2, 2, 200),
        y=np.linspace(-1, 3, 200),
        xlabel="x", ylabel="y",
        title="Rosenbrock Function",
        levels=25, cmap="viridis",
        colorbar_label="f(x, y)",
    )
    savefig(fig1, "contour_rosenbrock")
    print("Saved: contour_rosenbrock")

    # ── Saddle surface ─────────────────────────────────────────────────
    def saddle(X, Y):
        return X**2 - Y**2

    fig2 = contour_plot(
        saddle,
        x=np.linspace(-3, 3, 200),
        y=np.linspace(-3, 3, 200),
        xlabel="x", ylabel="y",
        title="Saddle Surface",
        levels=20, cmap="coolwarm",
        colorbar_label="z",
    )
    savefig(fig2, "contour_saddle")
    print("Saved: contour_saddle")


if __name__ == "__main__":
    main()
