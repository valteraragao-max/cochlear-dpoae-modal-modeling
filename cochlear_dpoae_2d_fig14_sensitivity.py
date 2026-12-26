# -*- coding: utf-8 -*-
"""
cochlear_dpoae_2d_fig14_sensitivity.py
Exploratory sensitivity analysis comparing the original 2D DCT-RK4 formulation (Eq. 12)
against the exploratory extension with decoupled saturation scale (xi0 < xi_ref)
and saturating active negative damping (Eqs. 13 and 14, manuscript v45).

Reproduces Table 6 and Figure 14:
  f2 = 4 kHz, L2 = 55 dB SPL, L1 = 67.5 dB SPL (Bader law),
  Z_ME = 2.5e5 Pa*s/m, xi_ref = 20 nm, N = 400, fs = 51.2 kHz, n_substeps = 2.

Exports (300 DPI, English, decimal points, no suptitle):
  - Figure_14_Sensitivity_Eq13_14.png
  - metrics_2d_fig14_sensitivity.json
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dct, idct
from scipy.signal import hilbert
from scipy.signal.windows import tukey
from cochlear_dpoae_2d_dct_rk4 import greenwood_cf, pulse_fwhm_ms, bandpass_dp


def run_sim_2d_ext(
    f2_hz=4000.0,
    L2_db=55.0,
    L1_db=67.5,
    alpha_ohc=1.0,
    delta_L_me_db=0.0,
    eps=0.02,
    seed=42,
    include_f2=True,
    duration_s=0.035,
    t_center=0.008,
    N=400,
    fs=51200.0,
    n_substeps=2,
    xi_ref=20e-9,
    xi0=20e-9,
    eta_act=0.0,
    Z_me=2.5e5,
    c_vel=0.45,
):
    rho, H, mb, L = 1000.0, 1.0e-3, 0.0048, 0.035
    x = np.linspace(0.0, L, N)
    f_cf = greenwood_cf(x, L)
    w_cf = 2.0 * np.pi * f_cf

    rng = np.random.default_rng(seed)
    eta = rng.standard_normal(N)
    k_base = mb * (w_cf ** 2)
    k_x = k_base * (1.0 + eps * eta)

    r0 = 0.28 * np.sqrt(k_base * mb)
    r_act_orig = 0.20 * np.sqrt(k_base * mb) * alpha_ohc
    gamma_0 = 0.12 * k_base * xi_ref  # fixed reference scale (xi_ref = 20 nm)

    n_modes = np.arange(N, dtype=float)
    k_n = (n_modes + 0.5) * np.pi / L
    M_2d = 2.0 * rho / (k_n * np.tanh(k_n * H))
    inv_modal_mass = 1.0 / (mb + M_2d)
    ramp = 1.0 - x / L

    T_me = 10.0 ** (-delta_L_me_db / 20.0)
    f1_hz = f2_hz / 1.2
    p_ref = 20e-6
    A1 = p_ref * (10.0 ** (L1_db / 20.0))
    A2 = p_ref * (10.0 ** (L2_db / 20.0)) if include_f2 else 0.0

    n_samples = int(round(fs * duration_s))
    t = np.arange(n_samples) / fs
    dt = (1.0 / fs) / n_substeps

    env1 = tukey(n_samples, alpha=0.10)
    fwhm_s = pulse_fwhm_ms(f2_hz / 1000.0) * 1e-3
    win_len = max(16, int(round((fwhm_s / 0.72) * fs)))
    start = max(0, int(round((t_center - 0.5 * fwhm_s / 0.72) * fs)))
    end = min(n_samples, start + win_len)
    env2 = np.zeros(n_samples)
    if end > start:
        env2[start:end] = tukey(end - start, alpha=5.0 / 9.0)

    p_est = (
        A1 * env1 * np.sin(2.0 * np.pi * f1_hz * t)
        + A2 * env2 * np.sin(2.0 * np.pi * f2_hz * t)
    )

    def rhs(xi, v, p_s):
        ratio = xi / xi0
        if eta_act == 0.0:
            # Original Eq. (12)
            r_eff = r0 - r_act_orig / (1.0 + ratio ** 2)
        else:
            # Exploratory Eqs. (13)-(14): saturating active negative damping
            r_eff = r0 * (1.0 - alpha_ohc * eta_act / (1.0 + ratio ** 2))
        F_cce = alpha_ohc * gamma_0 * (
            np.tanh(ratio)
            - c_vel * (v / (w_cf * xi0)) * (ratio ** 2)
        )
        p_basal = T_me * p_s - Z_me * v[0]
        F_net = -r_eff * v - k_x * xi + F_cce - p_basal * ramp
        a_n = dct(F_net, type=2, norm="ortho") * inv_modal_mass
        a = idct(a_n, type=2, norm="ortho")
        return v, a, p_basal

    xi = np.zeros(N)
    v = np.zeros(N)
    p_base = np.zeros(n_samples)

    for i in range(n_samples - 1):
        p0, p1 = p_est[i], p_est[i + 1]
        for s in range(n_substeps):
            ps_a = p0 + (s / n_substeps) * (p1 - p0)
            ps_m = p0 + ((s + 0.5) / n_substeps) * (p1 - p0)
            ps_b = p0 + ((s + 1.0) / n_substeps) * (p1 - p0)
            k1_x, k1_v, p_out = rhs(xi, v, ps_a)
            k2_x, k2_v, _ = rhs(xi + 0.5 * dt * k1_x, v + 0.5 * dt * k1_v, ps_m)
            k3_x, k3_v, _ = rhs(xi + 0.5 * dt * k2_x, v + 0.5 * dt * k2_v, ps_m)
            k4_x, k4_v, _ = rhs(xi + dt * k3_x, v + dt * k3_v, ps_b)
            xi += (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
            v += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
            if s == 0:
                p_base[i] = T_me * p_out  # Bidirectional middle-ear return attenuation: P_ec(t) = T_ME * P(0, 0, t)
    p_base[-1] = p_base[-2]
    return t, p_base


def run_pair_ext(xi0=20e-9, eta_act=0.0, alpha_ohc=1.0, delta_L_me_db=0.0):
    f2_hz, L2_db, L1_db, fs = 4000.0, 55.0, 67.5, 51200.0
    f_dp = 2.0 * (f2_hz / 1.2) - f2_hz
    t, y12 = run_sim_2d_ext(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                            alpha_ohc=alpha_ohc, delta_L_me_db=delta_L_me_db,
                            xi0=xi0, eta_act=eta_act, include_f2=True, fs=fs)
    _, y1 = run_sim_2d_ext(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
                           alpha_ohc=alpha_ohc, delta_L_me_db=delta_L_me_db,
                           xi0=xi0, eta_act=eta_act, include_f2=False, fs=fs)
    dp_upa = bandpass_dp(y12 - y1, f_dp, fs=fs) * 1e6
    return t * 1e3, np.abs(hilbert(dp_upa))


def generate_fig14(
    out_png="Figure_14_Sensitivity_Eq13_14.png",
    out_json="metrics_2d_fig14_sensitivity.json",
):
    configs = [
        ("Eq. (12) original", 20e-9, 0.00),
        ("Eqs. (13)-(14) (20 nm, 0.30)", 20e-9, 0.30),
        ("Eqs. (13)-(14) (20 nm, 0.55)", 20e-9, 0.55),
        ("Eqs. (13)-(14) (10 nm, 0.30)", 10e-9, 0.30),
        ("Eqs. (13)-(14) (10 nm, 0.55)", 10e-9, 0.55),
        ("Eqs. (13)-(14) (5 nm, 0.30)", 5e-9, 0.30),
        ("Eqs. (13)-(14) (5 nm, 0.55)", 5e-9, 0.55),
    ]

    results = []
    cached = {}
    for label, xi0, eta_act in configs:
        t_ms, env_nh = run_pair_ext(xi0=xi0, eta_act=eta_act, alpha_ohc=1.0, delta_L_me_db=0.0)
        _, env_chl = run_pair_ext(xi0=xi0, eta_act=eta_act, alpha_ohc=1.0, delta_L_me_db=10.0)
        _, env_snhl = run_pair_ext(xi0=xi0, eta_act=eta_act, alpha_ohc=0.5, delta_L_me_db=0.0)

        pk_nh = float(np.max(env_nh))
        lat_ms = float(t_ms[np.argmax(env_nh)])
        chl_db = float(20.0 * np.log10(max(np.max(env_chl), 1e-12) / max(pk_nh, 1e-12)))
        snhl_db = float(20.0 * np.log10(max(np.max(env_snhl), 1e-12) / max(pk_nh, 1e-12)))
        results.append({
            "config": label,
            "xi0_nm": int(round(xi0 * 1e9)),
            "eta_act": eta_act,
            "nh_peak_upa": round(pk_nh, 2),
            "latency_ms": round(lat_ms, 2),
            "chl_10db_drop_db": round(chl_db, 2),
            "snhl_alpha05_drop_db": round(snhl_db, 2),
        })
        if (xi0, eta_act) in [(20e-9, 0.00), (20e-9, 0.55), (5e-9, 0.55)]:
            cached[(xi0, eta_act)] = (t_ms, env_nh, env_chl, env_snhl)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 3-panel Figure 14: (a) Eq. 12 original, (b) Eqs. 13-14 stable (20 nm, 0.55), (c) ringing (5 nm, 0.55)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=300)
    panels = [
        (axes[0], (20e-9, 0.00), r"(a) Original Eq. (12) ($\xi_0 = 20$ nm, $\eta_{\mathrm{act}} = 0$)"),
        (axes[1], (20e-9, 0.55), r"(b) Eqs. (13)–(14) ($\xi_0 = 20$ nm, $\eta_{\mathrm{act}} = 0.55$)"),
        (axes[2], (5e-9, 0.55), r"(c) Eqs. (13)–(14) ($\xi_0 = 5$ nm, $\eta_{\mathrm{act}} = 0.55$)"),
    ]
    for ax, key, title in panels:
        t_ms, env_nh, env_chl, env_snhl = cached[key]
        ax.plot(t_ms, env_nh, color="#1B365D", lw=2.0, label=f"NH ({np.max(env_nh):.2f} µPa)")
        ax.plot(t_ms, env_snhl, color="#E07A22", lw=1.8, ls="--",
                label=f"SNHL ({20*np.log10(max(np.max(env_snhl),1e-12)/max(np.max(env_nh),1e-12)):+.2f} dB)")
        ax.plot(t_ms, env_chl, color="#B22222", lw=1.8, ls=":",
                label=f"CHL ({20*np.log10(max(np.max(env_chl),1e-12)/max(np.max(env_nh),1e-12)):+.2f} dB)")
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Time (ms)", fontsize=9.5)
        ax.set_ylabel(r"Envelope ($\mu$Pa)", fontsize=9.5)
        ax.set_xlim(0, 35)
        ax.grid(True, ls="--", alpha=0.4)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(fontsize=7.8, frameon=True, facecolor="white", loc="upper right")

    fig.tight_layout()
    fig.savefig(out_png, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_png}, {out_json}")
    return results


if __name__ == "__main__":
    generate_fig14()
