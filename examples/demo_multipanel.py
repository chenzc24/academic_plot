"""Demo: multi-panel subplot grid."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import multipanel_plot, savefig
from academic_plot.style import PALETTE, apply_style

apply_style()


def main() -> None:
    rng = np.random.default_rng(42)

    # ── 2x2 panel ─────────────────────────────────────────────────────
    x = np.linspace(0, 10, 100)

    panels = [
        {   # Top-left: line plot
            "plot_fn": lambda ax: (
                ax.plot(x, np.sin(x), color=PALETTE[0], lw=1.2),
                ax.scatter(x[::10], np.sin(x[::10]) + rng.normal(0, 0.1, 10),
                           s=12, color=PALETTE[1], zorder=3),
                ax.grid(True, lw=0.3, alpha=0.25, color="#888"),
            ),
            "title": "Sinusoidal",
            "xlabel": "Time (s)", "ylabel": "Amplitude",
        },
        {   # Top-right: bar
            "plot_fn": lambda ax: (
                ax.bar(["A", "B", "C", "D"],
                       [3.2, 4.1, 2.8, 3.9],
                       color=[PALETTE[i] for i in range(4)], width=0.5,
                       edgecolor="white", lw=0.5),
                ax.grid(axis="y", lw=0.3, alpha=0.25, color="#888"),
                ax.set_axisbelow(True),
            ),
            "title": "Category Scores",
            "ylabel": "Score",
        },
        {   # Bottom-left: scatter
            "plot_fn": lambda ax: (
                ax.scatter(rng.normal(3, 1, 50), rng.normal(4, 0.8, 50),
                           s=14, color=PALETTE[2], edgecolors="white", lw=0.3),
                ax.grid(True, lw=0.3, alpha=0.25, color="#888"),
                ax.set_axisbelow(True),
            ),
            "title": "Scatter",
            "xlabel": "Feature 1", "ylabel": "Feature 2",
        },
        {   # Bottom-right: histogram
            "plot_fn": lambda ax: (
                ax.hist(rng.normal(0, 1, 300), bins=20,
                        color=PALETTE[3], edgecolor="white", lw=0.4, alpha=0.7),
                ax.grid(axis="y", lw=0.3, alpha=0.25, color="#888"),
                ax.set_axisbelow(True),
            ),
            "title": "Distribution",
            "xlabel": "Value", "ylabel": "Count",
        },
    ]

    fig = multipanel_plot(panels, nrows=2, ncols=2, title="Multi-Panel Overview")
    savefig(fig, "multipanel_2x2")
    print("Saved: multipanel_2x2")


if __name__ == "__main__":
    main()
