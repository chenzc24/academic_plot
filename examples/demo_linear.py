"""Demo: linear plots (single + multi-line)."""

import sys
from pathlib import Path

import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import (
    linear_plot,
    multi_line_plot,
    savefig,
    generate_sample_linear,
)
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    # ── Single linear plot ─────────────────────────────────────────────
    x, y = generate_sample_linear(n=30, slope=2.5, intercept=1.0, noise=0.9)
    fig1 = linear_plot(
        x, y,
        xlabel="Voltage (V)", ylabel="Current (mA)",
        title="Linear Response",
        label="Measured",
    )
    savefig(fig1, "linear_single")
    print("Saved: linear_single")

    # ── Multi-line plot ────────────────────────────────────────────────
    rng = np.random.default_rng(7)
    t = np.linspace(0, 10, 50)
    datasets = [
        {"x": t, "y": 1.8 * t + 0.5 + rng.normal(0, 0.5, len(t)),
         "label": "Device A", "color": "#2171B5"},
        {"x": t, "y": 1.2 * t + 2.0 + rng.normal(0, 0.5, len(t)),
         "label": "Device B", "color": "#CB181D"},
        {"x": t, "y": 0.7 * t + 3.5 + rng.normal(0, 0.5, len(t)),
         "label": "Device C", "color": "#238B45"},
    ]
    fig2 = multi_line_plot(
        datasets,
        xlabel="Time (s)", ylabel="Response (a.u.)",
        title="Multi-channel Comparison",
    )
    savefig(fig2, "linear_multi")
    print("Saved: linear_multi")


if __name__ == "__main__":
    main()
