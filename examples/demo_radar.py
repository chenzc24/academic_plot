"""Demo: radar (spider) charts."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import radar_plot, multi_radar_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    categories = ["Sensitivity", "Precision", "F1", "Recall", "Speed", "Robustness"]

    # ── Single radar ───────────────────────────────────────────────────
    values = np.array([0.92, 0.88, 0.85, 0.90, 0.78, 0.82])
    fig1 = radar_plot(values, categories, title="Model Performance",
                      label="Proposed", fill=True)
    savefig(fig1, "radar_single")
    print("Saved: radar_single")

    # ── Multi radar ────────────────────────────────────────────────────
    data = [
        {"values": [0.92, 0.88, 0.85, 0.90, 0.78, 0.82],
         "label": "Proposed", "color": "#2171B5"},
        {"values": [0.85, 0.82, 0.80, 0.86, 0.90, 0.75],
         "label": "Baseline", "color": "#CB181D"},
        {"values": [0.78, 0.91, 0.76, 0.72, 0.65, 0.88],
         "label": "Legacy",   "color": "#238B45"},
    ]
    fig2 = multi_radar_plot(data, categories, title="Model Comparison",
                            fill=True)
    savefig(fig2, "radar_multi")
    print("Saved: radar_multi")


if __name__ == "__main__":
    main()
