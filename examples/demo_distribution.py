"""Demo: distribution plots (box, violin, histogram)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import box_plot, violin_plot, histogram_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    rng = np.random.default_rng(42)

    # ── Box plot ───────────────────────────────────────────────────────
    groups = [
        rng.normal(5.0, 1.0, 50),
        rng.normal(6.2, 0.8, 50),
        rng.normal(4.8, 1.4, 50),
        rng.normal(7.0, 1.1, 50),
    ]
    fig1 = box_plot(groups, ["Control", "Drug A", "Drug B", "Drug C"],
                    ylabel="Response (mV)", title="Treatment Response")
    savefig(fig1, "dist_box")
    print("Saved: dist_box")

    # ── Violin plot ────────────────────────────────────────────────────
    fig2 = violin_plot(groups, ["Control", "Drug A", "Drug B", "Drug C"],
                       ylabel="Response (mV)", title="Distribution Comparison")
    savefig(fig2, "dist_violin")
    print("Saved: dist_violin")

    # ── Histogram ──────────────────────────────────────────────────────
    data = rng.normal(0, 1, 500)
    fig3 = histogram_plot(data, bins=30, xlabel="Value", ylabel="Count",
                          title="Sample Distribution", show_kde=True)
    savefig(fig3, "dist_histogram")
    print("Saved: dist_histogram")


if __name__ == "__main__":
    main()
