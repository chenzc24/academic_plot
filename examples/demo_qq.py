"""Demo: Q-Q plot."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import qq_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    rng = np.random.default_rng(42)

    # ── Normal data (should follow line) ───────────────────────────────
    data_norm = rng.normal(0, 1, 200)
    fig1 = qq_plot(data_norm, title="Q-Q Plot — Normal Data")
    savefig(fig1, "qq_normal")
    print("Saved: qq_normal")

    # ── Skewed data (deviates from line) ───────────────────────────────
    data_skew = rng.exponential(2, 200)
    fig2 = qq_plot(data_skew, title="Q-Q Plot — Exponential Data")
    savefig(fig2, "qq_exponential")
    print("Saved: qq_exponential")


if __name__ == "__main__":
    main()
