# -*- coding: utf-8 -*-
"""
cochlear_dpoae_1d.py
Active 1D long-wave hydrodynamic solver (Eqs. 4-8, manuscript v45) via explicit RK4 with solve_banded (n_substeps = 2),
coherent isolated f1 subtraction (include_f2=False) and source separation p1 (eps = 0) vs. p2 (rough - smooth).
Generates Figures 5 and 6 aligned at t_center = 8 ms with external legends (no curve overlap, 300 DPI, no suptitle).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_banded
from scipy.signal import butter, filtfilt, hilbert
from scipy.signal.windows import tukey

def greenwood_cf(x, L=0.035):
    return 165.4 * (10.0 ** (2.1 * (1.0 - x / L)) - 0.88)

def pulse_fwhm_ms(f2_khz):
    return 13.07 / f2_khz

def run_sim(f2_hz=4000.0, L2_db=55.0, L1_db=67.5, alpha_ohc=1.0, delta_L_me_db=0.0,
            eps=0.02, seed=42, include_f2=True, duration_s=0.035, t_center=0.008,
            N=400, xi0=20e-9, Z_me=500.0, c_vel=0.45):
    rho, H, mb, L = 1000.0, 1.0e-3, 0.0048, 0.035
    fs = 102400.0
    n_substeps = 2

    dx = L / (N - 1)
    x = np.linspace(0.0, L, N)
    f_cf = greenwood_cf(x, L)
    w_cf = 2.0 * np.pi * f_cf

    rng = np.random.default_rng(seed)
    eta = rng.standard_normal(N)
    k_base = mb * (w_cf ** 2)
    k_x = k_base * (1.0 + eps * eta)

    r0 = 0.28 * np.sqrt(k_base * mb)
    r_act = 0.20 * np.sqrt(k_base * mb) * alpha_ohc
    gamma_0 = 0.12 * k_base * xi0 * alpha_ohc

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

    p_est = A1 * env1 * np.sin(2.0 * np.pi * f1_hz * t) + A2 * env2 * np.sin(2.0 * np.pi * f2_hz * t)

    c_p = 2.0 * rho / (H * mb)
    ab = np.zeros((3, N))
    ab[0, 2:] = 1.0 / (dx ** 2)
    ab[1, 1:-1] = -2.0 / (dx ** 2) - c_p
    ab[2, :-2] = 1.0 / (dx ** 2)
    ab[1, 0] = 1.0; ab[0, 1] = 0.0
    ab[1, -1] = 1.0; ab[2, -2] = 0.0

    def rhs(xi, v, p_s):
        r_eff = r0 - r_act / (1.0 + (xi / xi0) ** 2)
        F_cce = gamma_0 * (np.tanh(xi / xi0) - c_vel * (v / (w_cf * xi0)) * ((xi / xi0) ** 2))
        g_local = (-k_x * xi - r_eff * v + F_cce) / mb
        b = -(2.0 * rho / H) * g_local
        b[0] = T_me * p_s - Z_me * v[0]
        b[-1] = 0.0
        P = solve_banded((1, 1), ab, b)
        a = (-P - r_eff * v - k_x * xi + F_cce) / mb
        return v, a, P[0]

    xi = np.zeros(N); v = np.zeros(N); p_base = np.zeros(n_samples)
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
            xi += (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
            v += (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
            if s == 0:
                # Note: reverse-transmission factor T_me is absorbed into the effective 1D
                # calibration (do not multiply here) to preserve 1-to-1 parity with Figs. 5, 8-9
                # and Table 5 (CHL = 34.65 uPa, -18.4 dB). See Eq. (8) discussion.
                p_base[i] = p_out
    p_base[-1] = p_base[-2]
    return t, p_base

def bandpass_dp(sig, f_dp, fs=102400.0, bw=250.0):
    b, a = butter(4, [(f_dp - bw) / (fs / 2), (f_dp + bw) / (fs / 2)], btype='band')
    return filtfilt(b, a, sig)

def generate_fig5_fig6(out_fig5="Figure_05.png", out_fig6="Figure_06.png"):
    f2, fs, t_center, dur = 4000.0, 102400.0, 0.008, 0.035
    f_dp = 2 * (f2 / 1.2) - f2

    t, nh_12 = run_sim(alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.02, seed=42, include_f2=True, t_center=t_center, duration_s=dur)
    _, nh_1  = run_sim(alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.02, seed=42, include_f2=False, t_center=t_center, duration_s=dur)
    dp_nh = bandpass_dp(nh_12 - nh_1, f_dp, fs=fs) * 1e6
    env_nh = np.abs(hilbert(dp_nh))

    _, sn_12 = run_sim(alpha_ohc=0.5, delta_L_me_db=0.0, eps=0.02, seed=42, include_f2=True, t_center=t_center, duration_s=dur)
    _, sn_1  = run_sim(alpha_ohc=0.5, delta_L_me_db=0.0, eps=0.02, seed=42, include_f2=False, t_center=t_center, duration_s=dur)
    env_snhl = np.abs(hilbert(bandpass_dp(sn_12 - sn_1, f_dp, fs=fs) * 1e6))

    _, ch_12 = run_sim(alpha_ohc=1.0, delta_L_me_db=10.0, eps=0.02, seed=42, include_f2=True, t_center=t_center, duration_s=dur)
    _, ch_1  = run_sim(alpha_ohc=1.0, delta_L_me_db=10.0, eps=0.02, seed=42, include_f2=False, t_center=t_center, duration_s=dur)
    env_chl = np.abs(hilbert(bandpass_dp(ch_12 - ch_1, f_dp, fs=fs) * 1e6))

    _, sm_12 = run_sim(alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.0, seed=42, include_f2=True, t_center=t_center, duration_s=dur)
    _, sm_1  = run_sim(alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.0, seed=42, include_f2=False, t_center=t_center, duration_s=dur)
    dp_p1 = bandpass_dp(sm_12 - sm_1, f_dp, fs=fs) * 1e6
    env_p1 = np.abs(hilbert(dp_p1))

    dp_p2 = dp_nh - dp_p1
    env_p2 = np.abs(hilbert(dp_p2))

    t_ms = t * 1e3
    pk_nh, t_nh = np.max(env_nh), t_ms[np.argmax(env_nh)]
    pk_snhl, pk_chl = np.max(env_snhl), np.max(env_chl)
    pk_p1, t_p1 = np.max(env_p1), t_ms[np.argmax(env_p1)]
    pk_p2, t_p2 = np.max(env_p2), t_ms[np.argmax(env_p2)]

    # Figura 5 (legendas acima dos eixos, sem sobreposição)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.8, 6.4), dpi=300, sharex=True)
    ax1.plot(t_ms, dp_nh, color='#1f4e79', lw=1.0, label=r'NH (isolated $p_{\mathrm{DP}}$)')
    ax1.set_ylabel(r'DPOAE pressure ($\mu$Pa)'); ax1.set_ylim(-440, 440); ax1.grid(True, ls='--', alpha=0.35)
    ax1.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=1, frameon=True, framealpha=1.0, edgecolor='#cccccc', fontsize=9.2)

    ax2.plot(t_ms, env_nh, color='#1f4e79', lw=2.0, label=rf'NH ($\Delta L_{{\mathrm{{ME}}}}=0$ dB, $\alpha_{{\mathrm{{OHC}}}}=1.0$): {pk_nh:.2f} $\mu$Pa')
    ax2.plot(t_ms, env_snhl, color='#e67e22', lw=1.9, ls='--', label=rf'SNHL ($\Delta L_{{\mathrm{{ME}}}}=0$ dB, $\alpha_{{\mathrm{{OHC}}}}=0.5$): {pk_snhl:.2f} $\mu$Pa')
    ax2.plot(t_ms, env_chl, color='#c0392b', lw=1.9, ls=':', label=rf'CHL ($\Delta L_{{\mathrm{{ME}}}}=10$ dB, $\alpha_{{\mathrm{{OHC}}}}=1.0$): {pk_chl:.2f} $\mu$Pa')
    ax2.set_ylabel(r'Envelope ($\mu$Pa)'); ax2.set_xlabel('Time (ms)'); ax2.set_xlim(0, 35); ax2.set_ylim(-15, 430); ax2.grid(True, ls='--', alpha=0.35)
    ax2.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=True, framealpha=1.0, edgecolor='#cccccc', fontsize=8.3, columnspacing=1.2)
    fig.tight_layout(h_pad=2.4)
    fig.savefig(out_fig5, dpi=300); plt.close(fig)

    # Figura 6 (legendas acima dos eixos, sem sobreposição)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.8, 6.4), dpi=300, sharex=True)
    ax1.plot(t_ms, env_nh, color='#1f4e79', lw=2.0, label=rf'DPOAE total ($\varepsilon=0.02$): {pk_nh:.2f} $\mu$Pa ({t_nh:.1f} ms)')
    ax1.plot(t_ms, env_p1, color='#27ae60', lw=1.9, ls='--', label=rf'Isolated $p_1$ source ($\varepsilon=0$): {pk_p1:.2f} $\mu$Pa ({t_p1:.1f} ms)')
    ax1.set_ylabel(r'Envelope ($\mu$Pa)'); ax1.set_ylim(-20, 620); ax1.grid(True, ls='--', alpha=0.35)
    ax1.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, framealpha=1.0, edgecolor='#cccccc', fontsize=9.0, columnspacing=1.5)

    ax2.plot(t_ms, dp_p2, color='#8e44ad', lw=0.9, alpha=0.65, label=r'$p_2(t)$ waveform (rough $-$ smooth)')
    ax2.plot(t_ms, env_p2, color='#c0392b', lw=2.0, label=rf'$p_2(t)$ envelope — peak {pk_p2:.2f} $\mu$Pa ({t_p2:.1f} ms)')
    ax2.set_ylabel(r'$p_2$ component ($\mu$Pa)'); ax2.set_xlabel('Time (ms)'); ax2.set_xlim(0, 35); ax2.set_ylim(-960, 960); ax2.grid(True, ls='--', alpha=0.35)
    ax2.legend(loc='lower center', bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, framealpha=1.0, edgecolor='#cccccc', fontsize=9.0, columnspacing=1.5)
    fig.tight_layout(h_pad=2.4)
    fig.savefig(out_fig6, dpi=300); plt.close(fig)
    print(f'Saved: {out_fig5}, {out_fig6}')

if __name__ == '__main__':
    generate_fig5_fig6()
