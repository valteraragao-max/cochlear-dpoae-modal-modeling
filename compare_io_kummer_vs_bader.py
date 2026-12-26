# -*- coding: utf-8 -*-
"""
compare_io_kummer_vs_bader.py
Compares the classical scissor rule of Kummer et al. (1998) and the frequency-dependent law
of Bader et al. (2026) in the 1D model (Eqs. 4-8, manuscript v45) at f2 = 2, 4, and 8 kHz.
Generates: Figure_08_Kummer_vs_Bader_4kHz.png and Figure_09_Multifrequency.png (300 DPI, no suptitle).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from cochlear_dpoae_1d import run_sim, bandpass_dp


def fit_io(L2, amp):
    m, b = np.polyfit(L2, amp, 1)
    y_hat = m * L2 + b
    ss_res = np.sum((amp - y_hat) ** 2)
    ss_tot = np.sum((amp - np.mean(amp)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    S_db = 20.0 * np.log10(max(m, 1e-12))
    edpt = -b / m if abs(m) > 1e-12 else 0.0
    return float(m), float(S_db), float(edpt), float(r2)


def peak_dpoae_1d(f2_hz, L2_db, L1_db, eps=0.02, seed=42):
    f_dp = 2.0 * (f2_hz / 1.2) - f2_hz
    _, y12 = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db, eps=eps, seed=seed, include_f2=True)
    _, y1 = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db, eps=eps, seed=seed, include_f2=False)
    dp = bandpass_dp(y12 - y1, f_dp) * 1e6
    return float(np.max(np.abs(hilbert(dp))))


def generate_fig8_fig9():
    # Figure 8: f2 = 4 kHz (30 to 75 dB SPL)
    L2_4k = np.array([30.0, 40.0, 50.0, 60.0, 70.0, 75.0])
    L1_kummer = 0.4 * L2_4k + 39.0
    L1_bader_4k = 0.5 * L2_4k + 40.0

    amp_k = np.array([peak_dpoae_1d(4000.0, l2, l1) for l2, l1 in zip(L2_4k, L1_kummer)])
    amp_b = np.array([peak_dpoae_1d(4000.0, l2, l1) for l2, l1 in zip(L2_4k, L1_bader_4k)])
    mk, Sk, ek, _ = fit_io(L2_4k, amp_k)
    mb, Sb, eb, _ = fit_io(L2_4k, amp_b)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300)
    ax1.plot(L2_4k, L1_kummer, "--o", color="#D9531E", lw=2.0, label=r"Kummer (1998): $L_1 = 0.4 L_2 + 39$")
    ax1.plot(L2_4k, L1_bader_4k, "-s", color="#1B365D", lw=2.0, label=r"Bader (2026, 4 kHz): $L_1 = 0.5 L_2 + 40$")
    ax1.set_title(r"(a) Optimal Paths $L_1(L_2)$ at $f_2 = 4$ kHz", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel(r"Stimulus level $L_2$ (dB)")
    ax1.set_ylabel(r"Stimulus level $L_1$ (dB)")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(fontsize=8.3, frameon=True, facecolor="white")

    ax2.plot(L2_4k, amp_k, "--o", color="#D9531E", lw=2.0,
             label=f"Kummer (1998) | S = {Sk:.1f} dB, EDPT = {ek:.1f} dB")
    ax2.plot(L2_4k, amp_b, "-s", color="#1B365D", lw=2.0,
             label=f"Bader (2026) | S = {Sb:.1f} dB, EDPT = {eb:.1f} dB")
    L2_line = np.linspace(28, 78, 100)
    ax2.plot(L2_line, mk * (L2_line - ek), ":", color="#D9531E", lw=1.1)
    ax2.plot(L2_line, mb * (L2_line - eb), ":", color="#1B365D", lw=1.1)
    ax2.set_title(r"(b) Simulated I/O Curves (1D PDE, $f_1$ Subtraction)", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel(r"Stimulus level $L_2$ (dB)")
    ax2.set_ylabel(r"DPOAE envelope peak (µPa)")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(fontsize=8.3, frameon=True, facecolor="white")

    fig.tight_layout(w_pad=2.5)
    fig.savefig("Figure_08_Kummer_vs_Bader_4kHz.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Figure 9: multifrequency 2, 4, and 8 kHz
    L2_mf = np.array([35.0, 50.0, 65.0])
    bader_laws = {
        2000.0: (0.62, 31.2),
        4000.0: (0.50, 40.0),
        8000.0: (0.55, 42.0),
    }
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), dpi=300)
    for ax, f2_hz in zip(axes, [2000.0, 4000.0, 8000.0]):
        a_b, b_b = bader_laws[f2_hz]
        ak = np.array([peak_dpoae_1d(f2_hz, l2, 0.4 * l2 + 39.0) for l2 in L2_mf])
        ab = np.array([peak_dpoae_1d(f2_hz, l2, a_b * l2 + b_b) for l2 in L2_mf])
        _, Sk, ek, r2k = fit_io(L2_mf, ak)
        _, Sb, eb, r2b = fit_io(L2_mf, ab)
        ax.plot(L2_mf, ak, "--o", color="#D9531E", lw=2.0,
                label=f"Kummer: S={Sk:.1f} dB, EDPT={ek:.1f} dB, R²={r2k:.3f}")
        ax.plot(L2_mf, ab, "-s", color="#1B365D", lw=2.0,
                label=f"Bader: S={Sb:.1f} dB, EDPT={eb:.1f} dB, R²={r2b:.3f}")
        panel_tag = ["(a)", "(b)", "(c)"][list(axes).index(ax)]
        ax.set_title(rf"{panel_tag} $f_2 = {int(f2_hz / 1000)}$ kHz", fontsize=10.5, fontweight="bold")
        ax.set_xlabel(r"$L_2$ (dB)")
        ax.set_ylabel(r"DPOAE peak (µPa)")
        ax.grid(True, ls="--", alpha=0.4)
        ax.legend(fontsize=7.3, frameon=True, facecolor="white", loc="upper left")

    fig.tight_layout()
    fig.savefig("Figure_09_Multifrequency.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print("Saved: Figure_08_Kummer_vs_Bader_4kHz.png, Figure_09_Multifrequency.png")


if __name__ == "__main__":
    generate_fig8_fig9()
