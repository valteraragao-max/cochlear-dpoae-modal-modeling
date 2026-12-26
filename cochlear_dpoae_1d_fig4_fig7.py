# -*- coding: utf-8 -*-
"""
cochlear_dpoae_1d_fig4_fig7.py
Companion script to cochlear_dpoae_1d.py (Eqs. 4-8, manuscript v45).
Recreates the two missing 1D figures:
  - Figure 4: Preliminary time-domain response WITHOUT f1 subtraction
              (f2 = 4 kHz, L1 = 70 dB, L2 = 60 dB). Simple bandpass filtering
              still captures linear f1 leakage beneath a constant plateau and
              a late transient near 29 ms.
  - Figure 7: Computational equivalent to Fig. 3 of Zelle et al. (2017a) at
              f2 = 4 kHz (L2 = 55 dB SPL, L1 = 67.5 dB SPL, eps = 0.02),
              contrasting constructive vs. destructive interference between p1 and p2.

Exports (300 DPI, English, decimal points, no suptitle):
  - Figure_04_1D_No_f1_Subtraction.png
  - Figure_07_Constructive_vs_Destructive.png
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import hilbert
from cochlear_dpoae_1d import run_sim, bandpass_dp


def generate_fig4(out_path="Figure_04_1D_No_f1_Subtraction.png"):
    f2_hz, L1_db, L2_db = 4000.0, 70.0, 60.0
    fs = 102400.0
    f_dp = 2.0 * (f2_hz / 1.2) - f2_hz

    t, nh_raw = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                        alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.02,
                        seed=42, include_f2=True, t_center=0.008, duration_s=0.035)
    _, sn_raw = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                        alpha_ohc=0.5, delta_L_me_db=0.0, eps=0.02,
                        seed=42, include_f2=True, t_center=0.008, duration_s=0.035)
    _, ch_raw = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                        alpha_ohc=1.0, delta_L_me_db=10.0, eps=0.02,
                        seed=42, include_f2=True, t_center=0.008, duration_s=0.035)

    dp_nh = bandpass_dp(nh_raw, f_dp, fs=fs) * 1e6
    dp_sn = bandpass_dp(sn_raw, f_dp, fs=fs) * 1e6
    dp_ch = bandpass_dp(ch_raw, f_dp, fs=fs) * 1e6

    env_nh = np.abs(hilbert(dp_nh))
    env_sn = np.abs(hilbert(dp_sn))
    env_ch = np.abs(hilbert(dp_ch))
    t_ms = t * 1e3

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 6.2), dpi=300, sharex=True)

    ax1.plot(t_ms, dp_nh, color="#1B365D", lw=0.9, label=r"NH (bandpass only, no $f_1$ subtraction)")
    ax1.set_ylabel(r"Filtered pressure ($\mu$Pa)", fontsize=10)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=1,
               frameon=True, facecolor="white", fontsize=8.8)

    ax2.plot(t_ms, env_nh, color="#1B365D", lw=2.0,
             label=rf"NH ($\Delta L_{{\mathrm{{ME}}}} = 0$ dB, $\alpha = 1.0$): peak {np.max(env_nh):.1f} $\mu$Pa")
    ax2.plot(t_ms, env_sn, color="#E07A22", lw=1.9, ls="--",
             label=rf"SNHL ($\Delta L_{{\mathrm{{ME}}}} = 0$ dB, $\alpha = 0.5$): peak {np.max(env_sn):.1f} $\mu$Pa")
    ax2.plot(t_ms, env_ch, color="#B22222", lw=1.9, ls=":",
             label=rf"CHL ($\Delta L_{{\mathrm{{ME}}}} = 10$ dB, $\alpha = 1.0$): peak {np.max(env_ch):.1f} $\mu$Pa")
    ax2.set_ylabel(r"Envelope ($\mu$Pa)", fontsize=10)
    ax2.set_xlabel("Time (ms)", fontsize=10)
    ax2.set_xlim(0, 35)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.20), ncol=3,
               frameon=True, facecolor="white", fontsize=7.8, columnspacing=1.0)

    fig.tight_layout(h_pad=2.5)
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def generate_fig7(out_path="Figure_07_Constructive_vs_Destructive.png"):
    f2_hz, L2_db, L1_db = 4000.0, 55.0, 67.5
    fs = 102400.0
    f_dp = 2.0 * (f2_hz / 1.2) - f2_hz

    t, nh_12 = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                       alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.02,
                       seed=42, include_f2=True, t_center=0.008, duration_s=0.035)
    _, nh_1 = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                      alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.02,
                      seed=42, include_f2=False, t_center=0.008, duration_s=0.035)
    _, sm_12 = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                       alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.0,
                       seed=42, include_f2=True, t_center=0.008, duration_s=0.035)
    _, sm_1 = run_sim(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                      alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.0,
                      seed=42, include_f2=False, t_center=0.008, duration_s=0.035)

    dp_tot = bandpass_dp(nh_12 - nh_1, f_dp, fs=fs) * 1e6
    dp_p1 = bandpass_dp(sm_12 - sm_1, f_dp, fs=fs) * 1e6
    dp_p2 = dp_tot - dp_p1

    # Constructive vs. destructive interference via phase inversion of p2
    dp_constr = dp_p1 + dp_p2
    dp_destr = dp_p1 - dp_p2

    env_p1 = np.abs(hilbert(dp_p1))
    env_p2 = np.abs(hilbert(dp_p2))
    env_constr = np.abs(hilbert(dp_constr))
    env_destr = np.abs(hilbert(dp_destr))
    t_ms = t * 1e3

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=300, sharey=True)

    ax1.plot(t_ms, env_p1, color="#27AE60", lw=1.6, ls="--", label=r"$p_1$ (distortion)")
    ax1.plot(t_ms, env_p2, color="#8E44AD", lw=1.6, ls=":", label=r"$p_2$ (reflection)")
    ax1.plot(t_ms, env_constr, color="#1B365D", lw=2.2,
             label=rf"$p_1 + p_2$ (constructive, peak {np.max(env_constr):.1f} $\mu$Pa)")
    ax1.set_title("(a) Constructive Interference", fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Time (ms)", fontsize=10)
    ax1.set_ylabel(r"Envelope amplitude ($\mu$Pa)", fontsize=10)
    ax1.set_xlim(0, 35)
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=8.2, frameon=True, facecolor="white", loc="upper left")

    ax2.plot(t_ms, env_p1, color="#27AE60", lw=1.6, ls="--", label=r"$p_1$ (distortion)")
    ax2.plot(t_ms, env_p2, color="#8E44AD", lw=1.6, ls=":", label=r"$p_2$ (reflection)")
    ax2.plot(t_ms, env_destr, color="#B22222", lw=2.2,
             label=rf"$p_1 - p_2$ (destructive, peak {np.max(env_destr):.1f} $\mu$Pa)")
    ax2.set_title("(b) Destructive Interference", fontsize=10.5, fontweight="bold")
    ax2.set_xlabel("Time (ms)", fontsize=10)
    ax2.set_xlim(0, 35)
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(fontsize=8.2, frameon=True, facecolor="white", loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    generate_fig4()
    generate_fig7()
