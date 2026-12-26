# -*- coding: utf-8 -*-
"""
script3_abg_benchmark.py
Clinical benchmark at f2 = 4 kHz (dB IPL): S002R vs. S002L crest I/O curves
and simplified slope-ratio ABG estimator — reproduces Figure 3.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def abg_from_slope_ratio(ratio):
    return -20.0 * np.log10(np.asarray(ratio, dtype=float))

def plot_figure3(out_path="Figure_3_abg_benchmark.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    l2 = np.linspace(18.0, 75.0, 200)
    p_s002r = np.maximum(0.0, 3.69 * (l2 - 27.6))
    p_s002l = np.maximum(0.0, 0.55 * (l2 - 46.7))

    ax1.plot(l2, p_s002r, color="#1f3b5c", lw=2.2, label="S002R Normal: s = 3.69 uPa/dB, EDPT = 27.6 dB IPL")
    ax1.plot(l2, p_s002l, "--", color="#a62c2b", lw=2.2, label="S002L Mixed: s = 0.55 uPa/dB, EDPT = 46.7 dB IPL")
    ax1.plot([27.6, 46.7], [0, 0], "o", color="#1f3b5c", ms=6)
    ax1.set_title("(a) Crest I/O Functions (S002R vs. S002L, 4 kHz)")
    ax1.set_xlabel("L2 (dB IPL)")
    ax1.set_ylabel("Amplitude p1(L2) (uPa)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.3, ls="--")

    r = np.linspace(0.10, 1.00, 200)
    abg = abg_from_slope_ratio(r)
    ax2.axhspan(6.0, 18.0, color="#249458", alpha=0.12, label="Clinical CHL range (6-18 dB; mean 11.4 dB)")
    ax2.plot(r, abg, color="#2c5e8a", lw=2.2, label=r"$ABG_{\mathrm{est},\Delta S} = -20\log_{10}(s_{\mathrm{cond}}/s_{\mathrm{ref}})$")
    r_pt = 0.55 / 3.69
    ax2.plot(r_pt, abg_from_slope_ratio(r_pt), "o", color="#a62c2b", ms=7, label=f"S002L/S002R ratio = {r_pt:.2f} ({abg_from_slope_ratio(r_pt):.1f} dB)")
    ax2.set_title("(b) Slope-Ratio ABG Estimator Sensitivity")
    ax2.set_xlabel("Slope ratio s_cond / s_ref")
    ax2.set_ylabel("ABG_est,dS (dB)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3, ls="--")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")

if __name__ == "__main__":
    plot_figure3()
