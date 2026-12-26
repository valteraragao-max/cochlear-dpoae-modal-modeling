# -*- coding: utf-8 -*-
"""
script2_stimulus_laws.py
Analytical stimulus laws (Eqs. 1-3): short-pulse width T2,HW(f2) and optimal
primary level paths L1(L2, f2) — reproduces Figure 2.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def pulse_fwhm_ms(f2_khz):
    """Eq. (1): Full width at half maximum T2,HW(f2) = 13.07 / f2_tilde [ms]."""
    return 13.07 / f2_khz

def l1_linear(l2, a, b):
    """Eq. (2): L1(L2, f2) = a * L2 + b."""
    return a * l2 + b

def edpt_from_linear_fit(l2, p_dp_upa):
    """Eq. (3): linear regression pDP(L2) = s*L2 + p0 => L2,EDPT = -p0/s."""
    s, p0 = np.polyfit(l2, p_dp_upa, 1)
    return s, p0, -p0 / s

def plot_figure2(out_path="Figure_2_stimulus_laws.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    f = np.linspace(1.0, 14.0, 300)
    ax1.plot(f, pulse_fwhm_ms(f), color="#1f3b5c", lw=2.2, label=r"$T_{2,\mathrm{HW}}(f_2) = 13.07 / \tilde{f}_2$ ms")
    for fk in [1.0, 2.0, 4.0, 8.0]:
        tv = pulse_fwhm_ms(fk)
        ax1.plot(fk, tv, "o", color="#a62c2b", ms=6)
        ax1.annotate(f"{tv:.2f} ms", (fk, tv), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax1.set_title("(a) Short-Pulse Width f2 (Bader et al., 2026)")
    ax1.set_xlabel("Frequency f2 (kHz)")
    ax1.set_ylabel("FWHM T2,HW (ms)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, ls="--")

    l2 = np.linspace(20.0, 70.0, 100)
    ax2.plot(l2, l1_linear(l2, 0.40, 39.0), "--", color="#5b6d7c", lw=2, label="Kummer (1998): 0.4 L2 + 39.0")
    ax2.plot(l2, l1_linear(l2, 0.50, 40.4), "-", color="#1f3b5c", lw=2, label="Zelle (2017, 2 kHz): 0.5 L2 + 40.4")
    ax2.plot(l2, l1_linear(l2, 0.40, 47.9), "-", color="#a62c2b", lw=2, label="Zelle (2017, 4 kHz): 0.4 L2 + 47.9")
    ax2.plot(l2, l1_linear(l2, 0.62, 31.2), ":", color="#2c5e8a", lw=2, label="Bader (2026, 2 kHz NH): a = 0.62")
    ax2.plot(l2, l1_linear(l2, 0.50, 40.0), ":", color="#c94c24", lw=2, label="Bader (2026, 4 kHz NH): a = 0.50")
    ax2.set_title("(b) Linear Primary Stimulus Laws L1(L2, f2)")
    ax2.set_xlabel("Second primary tone level L2 (dB SPL or dB IPL)")
    ax2.set_ylabel("First primary tone level L1 (dB SPL or dB IPL)")
    ax2.legend(fontsize=7.5)
    ax2.grid(alpha=0.3, ls="--")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    plot_figure2()
