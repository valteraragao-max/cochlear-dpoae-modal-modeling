# -*- coding: utf-8 -*-
"""
script1_normative_bader2026.py
Clinical normative NH parameters (N = 15 subjects, 30 ears, 1-14 kHz, dB IPL)
from Bader et al. (2026) — reproduces Table 1 and Figure 1.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

f2_khz = np.array([1.0, 1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0])
a_slope = np.array([0.60, 0.57, 0.61, 0.62, 0.58, 0.50, 0.51, 0.50, 0.55, 0.45, 0.40, 0.41, 0.42, 0.54, 0.41])
L1_opt_60 = np.array([66.5, 65.7, 66.8, 68.4, 69.1, 70.0, 71.2, 71.6, 75.0, 73.3, 72.6, 72.2, 73.4, 73.1, 74.4])
L2_EDPT = np.array([24.0, 28.5, 30.6, 31.9, 33.9, 29.3, 30.2, 31.4, 32.7, 29.8, 32.0, 30.4, 34.2, 37.5, 38.4])
S_rel_dB = np.array([-2.0, 2.8, 1.0, -0.7, -0.5, 2.0, 5.8, 4.6, 0.0, 0.5, -0.3, 0.4, 0.4, 2.5, -2.1])
L_TA = np.array([7.6, 6.5, 10.6, 16.0, 18.1, 13.2, 14.0, 17.9, 21.5, 19.7, 25.3, 26.6, 30.3, 31.8, 40.6])

def plot_figure1(out_path="Figure_1_normative_bader2026.png"):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    axes[0, 0].plot(f2_khz, a_slope, "-o", color="#1f3b5c", label="Slope a (mean NH, dB IPL)")
    axes[0, 0].axhline(0.40, ls="--", color="#a62c2b", label="Kummer scissor rule (a = 0.40)")
    axes[0, 0].set_title("(a) Optimal-Path Slope a(f2)")
    axes[0, 0].set_ylabel("Slope a (dB/dB)")
    axes[0, 0].set_xscale("log")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3, ls="--")

    axes[0, 1].plot(f2_khz, L1_opt_60, "-s", color="#2c5e8a", label="L1,opt at L2 = 60 dB IPL (NH)")
    axes[0, 1].axhline(63.0, ls="--", color="#a62c2b", label="Kummer rule at 60 dB SPL (63.0 dB)")
    axes[0, 1].set_title("(b) Optimal Level L1,opt for L2 = 60 dB IPL")
    axes[0, 1].set_ylabel("L1,opt (dB IPL)")
    axes[0, 1].set_xscale("log")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3, ls="--")

    axes[1, 0].plot(f2_khz, L2_EDPT, "-o", color="#c94c24", label="L2,EDPT (DPOAE)")
    axes[1, 0].plot(f2_khz, L_TA, "-^", color="#249458", label="LTA (Bekesy behavioral)")
    axes[1, 0].set_title("(c) Estimated Threshold (L2,EDPT) vs. Bekesy (LTA)")
    axes[1, 0].set_ylabel("Level (dB IPL)")
    axes[1, 0].set_xlabel("Frequency f2 (kHz)")
    axes[1, 0].set_xscale("log")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3, ls="--")

    axes[1, 1].bar(np.arange(len(f2_khz)), S_rel_dB, color="#4c6273", width=0.65)
    axes[1, 1].axhline(0, color="k", lw=0.8)
    axes[1, 1].set_xticks(np.arange(len(f2_khz)))
    axes[1, 1].set_xticklabels([f"{f:g}" for f in f2_khz], fontsize=7)
    axes[1, 1].set_title("(d) Relative Semilogarithmic Slope S (ref. 1 uPa/dB)")
    axes[1, 1].set_ylabel("S = 20 log10(s / sref) (dB)")
    axes[1, 1].set_xlabel("Frequency f2 (kHz)")
    axes[1, 1].grid(axis="y", alpha=0.3, ls="--")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    plot_figure1()
