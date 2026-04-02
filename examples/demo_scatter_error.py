"""Demo: scatter plots with error bars."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import errorbar_plot, multi_errorbar_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    rng = np.random.default_rng(42)

    # ── Single errorbar ────────────────────────────────────────────────
    x = np.linspace(0, 10, 12)
    y = 2.5 * x + 1.0 + rng.normal(0, 1.5, len(x))
    yerr = rng.uniform(0.4, 1.8, len(x))
    fig1 = errorbar_plot(
        x, y, yerr=yerr,
        xlabel="Voltage (V)", ylabel="Current (mA)",
        title="I-V Characteristic with Uncertainty",
        label="Measured",
    )
    savefig(fig1, "scatter_errorbar")
    print("Saved: scatter_errorbar")

    # ── Multi errorbar ─────────────────────────────────────────────────
    datasets = [
        {"x": x, "y": 2.0 * x + rng.normal(0, 1, len(x)),
         "yerr": rng.uniform(0.3, 1.2, len(x)),
         "label": "Sample A", "color": "#2171B5"},
        {"x": x, "y": 1.4 * x + 2 + rng.normal(0, 1, len(x)),
         "yerr": rng.uniform(0.3, 1.2, len(x)),
         "label": "Sample B", "color": "#CB181D"},
    ]
    fig2 = multi_errorbar_plot(
        datasets, xlabel="Voltage (V)", ylabel="Current (mA)",
        title="Comparative I-V Curves",
    )
    savefig(fig2, "scatter_multi_errorbar")
    print("Saved: scatter_multi_errorbar")


if __name__ == "__main__":
    main()
