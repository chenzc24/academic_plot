"""Demo: confidence band / fill-between plots."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import confidence_band_plot, multi_confidence_band_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    rng = np.random.default_rng(42)
    x = np.linspace(0, 10, 80)

    # ── Single confidence band ─────────────────────────────────────────
    y = 2.0 * np.sin(x) + 3
    noise = rng.normal(0, 0.4, len(x))
    y_lo = y + noise - 1.5
    y_hi = y + noise + 1.5
    y_mean = y + noise

    fig1 = confidence_band_plot(
        x, y_mean, y_lo, y_hi,
        xlabel="Time (s)", ylabel="Signal (V)",
        title="Signal with 95% Confidence Interval",
    )
    savefig(fig1, "fill_confidence")
    print("Saved: fill_confidence")

    # ── Multi confidence band ──────────────────────────────────────────
    datasets = [
        {"x": x,
         "y": 2 * np.sin(x) + rng.normal(0, 0.3, len(x)),
         "y_low": 2 * np.sin(x) - 1.2,
         "y_high": 2 * np.sin(x) + 1.2,
         "label": "Sensor A", "color": "#2171B5"},
        {"x": x,
         "y": 1.5 * np.cos(x) + 2 + rng.normal(0, 0.3, len(x)),
         "y_low": 1.5 * np.cos(x) + 0.8,
         "y_high": 1.5 * np.cos(x) + 3.2,
         "label": "Sensor B", "color": "#CB181D"},
    ]
    fig2 = multi_confidence_band_plot(
        datasets, xlabel="Time (s)", ylabel="Signal (V)",
        title="Multi-Sensor Confidence Bands",
    )
    savefig(fig2, "fill_multi_confidence")
    print("Saved: fill_multi_confidence")


if __name__ == "__main__":
    main()
