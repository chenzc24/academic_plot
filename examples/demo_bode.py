"""Demo: Bode plot."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from academic_plot import bode_plot, savefig
from academic_plot.style import apply_style

apply_style()


def main() -> None:
    # ── 2nd-order low-pass filter: H(s) = wn^2 / (s^2 + 2*zeta*wn*s + wn^2)
    wn = 1000.0  # natural frequency (rad/s)
    zeta = 0.3   # damping ratio

    def tf(f: np.ndarray) -> np.ndarray:
        s = 1j * 2 * np.pi * f
        return wn**2 / (s**2 + 2 * zeta * wn * s + wn**2)

    freq = np.logspace(0, 5, 600)
    fig = bode_plot(tf, freq=freq, title="2nd-Order Low-Pass Filter ($\\omega_n$=1 krad/s, $\\zeta$=0.3)")
    savefig(fig, "bode_lowpass")
    print("Saved: bode_lowpass")

    # ── Simple RC high-pass: H(s) = s / (s + 1/RC) ────────────────────
    rc = 1e-3  # RC = 1 ms

    def tf_hp(f: np.ndarray) -> np.ndarray:
        s = 1j * 2 * np.pi * f
        return s / (s + 1.0 / rc)

    fig2 = bode_plot(tf_hp, freq=freq,
                     title="RC High-Pass Filter (RC = 1 ms)")
    savefig(fig2, "bode_highpass")
    print("Saved: bode_highpass")


if __name__ == "__main__":
    main()
