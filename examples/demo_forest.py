"""Demo: forest plot."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import forest_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    studies = [
        "Smith 2019",
        "Lee 2020",
        "Garcia 2020",
        "Chen 2021",
        "Mueller 2021",
        "Tanaka 2022",
    ]
    estimates = np.array([0.45, 0.62, 0.38, 0.55, 0.70, 0.48])
    ci_low    = np.array([0.20, 0.40, 0.15, 0.30, 0.50, 0.25])
    ci_high   = np.array([0.70, 0.84, 0.61, 0.80, 0.90, 0.71])

    fig = forest_plot(
        studies, estimates, ci_low, ci_high,
        xlabel="Odds Ratio",
        title="Treatment Effect — Meta Analysis",
        reference_line=0.5,
        summary_estimate=0.53,
        summary_ci=(0.40, 0.66),
    )
    savefig(fig, "forest_meta")
    print("Saved: forest_meta")


if __name__ == "__main__":
    main()
