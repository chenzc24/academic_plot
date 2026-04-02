"""Demo: nonlinear curve-fitting plots."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import (
    poly_fit_plot,
    exp_fit_plot,
    log_fit_plot,
    sigmoid_fit_plot,
    power_fit_plot,
    multi_fit_plot,
    savefig,
    generate_sample_nonlinear,
)
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    # ── Polynomial ─────────────────────────────────────────────────────
    x, y = generate_sample_nonlinear("exp", n=35, noise=1.5)
    fig1 = poly_fit_plot(x, y, degree=3, xlabel="x", ylabel="y",
                         title="3rd-Order Polynomial Fit")
    savefig(fig1, "nonlinear_poly3")
    print("Saved: nonlinear_poly3")

    # ── Exponential ────────────────────────────────────────────────────
    x, y = generate_sample_nonlinear("exp", n=40, noise=0.5)
    fig2 = exp_fit_plot(x, y, xlabel="Time (s)", ylabel="Amplitude",
                        title="Exponential Growth Fit")
    savefig(fig2, "nonlinear_exp")
    print("Saved: nonlinear_exp")

    # ── Logarithmic ────────────────────────────────────────────────────
    x, y = generate_sample_nonlinear("log", n=40, noise=0.4)
    fig3 = log_fit_plot(x, y, xlabel="Frequency (Hz)", ylabel="Gain (dB)",
                        title="Logarithmic Response Fit")
    savefig(fig3, "nonlinear_log")
    print("Saved: nonlinear_log")

    # ── Sigmoid ────────────────────────────────────────────────────────
    x, y = generate_sample_nonlinear("sigmoid", n=50, noise=0.3)
    fig4 = sigmoid_fit_plot(x, y, xlabel="Dose (mg)", ylabel="Response (%)",
                            title="Sigmoid Dose-Response Fit")
    savefig(fig4, "nonlinear_sigmoid")
    print("Saved: nonlinear_sigmoid")

    # ── Power law ──────────────────────────────────────────────────────
    x, y = generate_sample_nonlinear("power", n=40, noise=1.0)
    fig5 = power_fit_plot(x, y, xlabel="Stress (MPa)", ylabel="Strain",
                          title="Power-Law Fit")
    savefig(fig5, "nonlinear_power")
    print("Saved: nonlinear_power")

    # ── Multi-fit comparison ───────────────────────────────────────────
    x, y = generate_sample_nonlinear("sigmoid", n=45, noise=0.4)
    fig6 = multi_fit_plot(
        x, y, models=("poly2", "exp", "sigmoid"),
        xlabel="x", ylabel="y",
        title="Model Comparison",
    )
    savefig(fig6, "nonlinear_multi")
    print("Saved: nonlinear_multi")


if __name__ == "__main__":
    main()
