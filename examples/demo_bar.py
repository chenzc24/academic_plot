"""Demo: bar chart variants."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import bar_plot, grouped_bar_plot, stacked_bar_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    # ── Simple bar ─────────────────────────────────────────────────────
    fig1 = bar_plot(
        np.array([0.92, 0.87, 0.78, 0.95, 0.83]),
        ["SVM", "RF", "LR", "XGB", "MLP"],
        ylabel="Accuracy",
        title="Model Accuracy Comparison",
    )
    savefig(fig1, "bar_simple")
    print("Saved: bar_simple")

    # ── Grouped bar ────────────────────────────────────────────────────
    labels = ["Task A", "Task B", "Task C", "Task D"]
    data = [
        {"values": [0.90, 0.85, 0.78, 0.92], "label": "Method 1", "color": "#2171B5"},
        {"values": [0.87, 0.88, 0.82, 0.89], "label": "Method 2", "color": "#CB181D"},
        {"values": [0.82, 0.80, 0.85, 0.86], "label": "Method 3", "color": "#238B45"},
    ]
    fig2 = grouped_bar_plot(data, labels, ylabel="Score", title="Cross-Task Comparison")
    savefig(fig2, "bar_grouped")
    print("Saved: bar_grouped")

    # ── Stacked bar ────────────────────────────────────────────────────
    labels2 = ["2022", "2023", "2024"]
    data2 = [
        {"values": [35, 40, 45], "label": "Phase I", "color": "#2171B5"},
        {"values": [25, 30, 35], "label": "Phase II", "color": "#D94801"},
        {"values": [15, 18, 22], "label": "Phase III", "color": "#238B45"},
    ]
    fig3 = stacked_bar_plot(data2, labels2, ylabel="Publications", title="Publication Trends")
    savefig(fig3, "bar_stacked")
    print("Saved: bar_stacked")


if __name__ == "__main__":
    main()
