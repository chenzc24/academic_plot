"""Demo: heatmap."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import heatmap, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    # ── Correlation-matrix heatmap ─────────────────────────────────────
    rng = np.random.default_rng(42)
    labels = ["Temp", "Pressure", "Flow", "Power", "Efficiency"]
    n = len(labels)
    # Build a realistic-looking correlation matrix
    A = rng.standard_normal((200, n))
    C = np.corrcoef(A.T)

    fig = heatmap(
        C, xlabels=labels, ylabels=labels,
        title="Correlation Matrix",
        cmap="RdBu_r", vmin=-1, vmax=1,
        colorbar_label="Pearson r",
    )
    savefig(fig, "heatmap_correlation")
    print("Saved: heatmap_correlation")

    # ── Confusion-matrix heatmap ───────────────────────────────────────
    classes = ["Cat", "Dog", "Bird"]
    cm = np.array([[45, 3, 2], [4, 50, 1], [1, 2, 42]])
    fig2 = heatmap(
        cm, xlabels=classes, ylabels=classes,
        title="Confusion Matrix", cmap="Blues",
        fmt=".0f", colorbar_label="Count",
    )
    savefig(fig2, "heatmap_confusion")
    print("Saved: heatmap_confusion")


if __name__ == "__main__":
    main()
