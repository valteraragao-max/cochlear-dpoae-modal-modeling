# -*- coding: utf-8 -*-
"""
cochlear_dpoae_2d_dct_rk4.py
Reproducible 2D active hydrodynamic cochlear model (Eqs. 9-12, manuscript v45)
via operador modal DCT-II ortogonal acoplado ao integrador explícito RK4.

Gera automaticamente:
  - Figura_11_2D_p1_p2.png      (separação temporal p1 vs. p2 em f2 = 4 kHz, L2 = 55 dB SPL)
  - Figura_12_2D_patologias.png (isolamento temporal NH, CHL 10 dB e SNHL alpha = 0,5)
  - Figura_13_2D_IO.png         (curvas I/O completas de L2 = 30 a 75 dB SPL, Lei de Bader)
  - metrics_2d_dct.json         (resumo numérico de todas as métricas)

Todos os rótulos internos das figuras seguem o padrão decimal em português (vírgula)
e notação científica/grega (ε, α, ΔL_ME, µPa, f₂, L₂, R²).
"""
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dct, idct
from scipy.signal import butter, filtfilt, hilbert
from scipy.signal.windows import tukey


def fmt_en(val, dec=2):
    """Format floating-point value with decimal point."""
    return f"{val:.{dec}f}"


def greenwood_cf(x, L=0.035):
    """Mapa tonotópico exponencial de Greenwood (1990)."""
    return 165.4 * (10.0 ** (2.1 * (1.0 - x / L)) - 0.88)


def pulse_fwhm_ms(f2_khz):
    """Largura a meia altura do pulso curto em f2 (Bader et al., 2026)."""
    return 13.07 / f2_khz


def bandpass_dp(sig, f_dp, fs=51200.0, bw=250.0):
    """Filtragem passa-banda Butterworth de 4ª ordem (fase zero) centrada em f_DP."""
    b, a = butter(4, [(f_dp - bw) / (fs / 2.0), (f_dp + bw) / (fs / 2.0)], btype="band")
    return filtfilt(b, a, sig)


def run_sim_2d_dct(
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
    n_substeps=1,
    xi0=20e-9,
    Z_me=2.5e5,
    c_vel=0.45,
):
    """
    Active 2D hydrodynamic cochlear solver (Eqs. 9-12, manuscript v45):
      - Impedância modal do fluido 2D: M_n^(2D) = 2*rho / (k_n * tanh(k_n * H))
      - Solução diagonal exata no espaço modal da DCT-II:
            a_n = DCT(F_net - P_basal*(1 - x/L)) / (m_b + M_n^(2D))
      - Decoupled electromotive force (Eq. 12)
    """
    rho, H, mb, L = 1000.0, 1.0e-3, 0.0048, 0.035
    x = np.linspace(0.0, L, N)
    f_cf = greenwood_cf(x, L)
    w_cf = 2.0 * np.pi * f_cf

    # Static micro-roughness on basilar membrane stiffness (Eq. 7)
    rng = np.random.default_rng(seed)
    eta = rng.standard_normal(N)
    k_base = mb * (w_cf ** 2)
    k_x = k_base * (1.0 + eps * eta)

    # Amortecimento passivo basal constante e ganho eletromotor local
    r0 = 0.28 * np.sqrt(k_base * mb)
    r_act = 0.20 * np.sqrt(k_base * mb) * alpha_ohc
    gamma_0 = 0.12 * k_base * xi0

    # Longitudinal modes and 2D effective modal fluid mass (Eq. 10)
    n_modes = np.arange(N, dtype=float)
    k_n = (n_modes + 0.5) * np.pi / L
    M_2d = 2.0 * rho / (k_n * np.tanh(k_n * H))
    inv_modal_mass = 1.0 / (mb + M_2d)
    ramp = 1.0 - x / L

    # Estímulo acústico (pulso curto em f2 com janela de Tukey alpha = 5/9)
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
        r_eff = r0 - r_act / (1.0 + (xi / xi0) ** 2)
        # Eq. (12): velocity-dependent cubic term independent of alpha_OHC
        F_cce = alpha_ohc * gamma_0 * (
            np.tanh(xi / xi0)
            - c_vel * (v / (w_cf * xi0)) * ((xi / xi0) ** 2)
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


def run_pair(f2_hz, L2_db, L1_db, alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.02, seed=42, fs=51200.0):
    """Executa par coerente (f1 + f2) menos (f1 isolado) e extrai f_DP em µPa."""
    f_dp = 2.0 * (f2_hz / 1.2) - f2_hz
    t, sig_12 = run_sim_2d_dct(
        f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
        alpha_ohc=alpha_ohc, delta_L_me_db=delta_L_me_db,
        eps=eps, seed=seed, include_f2=True, fs=fs,
    )
    _, sig_1 = run_sim_2d_dct(
        f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db,
        alpha_ohc=alpha_ohc, delta_L_me_db=delta_L_me_db,
        eps=eps, seed=seed, include_f2=False, fs=fs,
    )
    dp_upa = bandpass_dp(sig_12 - sig_1, f_dp, fs=fs) * 1e6
    env_upa = np.abs(hilbert(dp_upa))
    return t * 1e3, dp_upa, env_upa


def fit_io(L2_arr, amp_arr):
    """Regressão linear I/O: s (µPa/dB), S (dB ref. 1 µPa/dB), L2,EDPT e R²."""
    m, b = np.polyfit(L2_arr, amp_arr, 1)
    y_hat = m * L2_arr + b
    ss_res = np.sum((amp_arr - y_hat) ** 2)
    ss_tot = np.sum((amp_arr - np.mean(amp_arr)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    S_db = 20.0 * np.log10(max(m, 1e-12))
    edpt = -b / m if abs(m) > 1e-12 else 0.0
    return float(m), float(S_db), float(edpt), float(r2)


def generate_figures_11_12_13(
    out_fig11="Figure_11_2D_p1_p2.png",
    out_fig12="Figure_12_2D_pathologies.png",
    out_fig13="Figure_13_2D_IO.png",
    out_json="metrics_2d_dct.json",
):
    f2_hz, L2_ref, L1_ref = 4000.0, 55.0, 67.5
    fs = 51200.0

    # --- Caso de referência (L2 = 55 dB SPL, L1 = 67,5 dB SPL) ---
    t0 = time.perf_counter()
    t_ms, dp_nh, env_nh = run_pair(f2_hz, L2_ref, L1_ref, alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.02, fs=fs)
    t_pair = time.perf_counter() - t0

    _, dp_p1, env_p1 = run_pair(f2_hz, L2_ref, L1_ref, alpha_ohc=1.0, delta_L_me_db=0.0, eps=0.0, fs=fs)
    dp_p2 = dp_nh - dp_p1
    env_p2 = np.abs(hilbert(dp_p2))

    _, _, env_chl = run_pair(f2_hz, L2_ref, L1_ref, alpha_ohc=1.0, delta_L_me_db=10.0, eps=0.02, fs=fs)
    _, _, env_snhl = run_pair(f2_hz, L2_ref, L1_ref, alpha_ohc=0.5, delta_L_me_db=0.0, eps=0.02, fs=fs)

    pk_nh, tau_nh = float(np.max(env_nh)), float(t_ms[np.argmax(env_nh)])
    pk_p1, tau_1 = float(np.max(env_p1)), float(t_ms[np.argmax(env_p1)])
    pk_p2, tau_2 = float(np.max(env_p2)), float(t_ms[np.argmax(env_p2)])
    pk_chl = float(np.max(env_chl))
    pk_snhl = float(np.max(env_snhl))
    chl_drop = 20.0 * np.log10(max(pk_chl, 1e-12) / max(pk_nh, 1e-12))
    snhl_drop = 20.0 * np.log10(max(pk_snhl, 1e-12) / max(pk_nh, 1e-12))

    # --- Figura 11: Separação temporal p1 vs. p2 ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 5.8), dpi=300, sharex=True)
    ax1.plot(t_ms, env_nh, color="#1B365D", lw=2.0,
             label=f"Total DPOAE (ε = 0.02): {fmt_en(pk_nh)} µPa ({fmt_en(tau_nh, 1)} ms)")
    ax1.plot(t_ms, env_p1, color="#27AE60", lw=1.9, ls="--",
             label=f"Isolated p₁ source (ε = 0): {fmt_en(pk_p1)} µPa ({fmt_en(tau_1, 1)} ms)")
    ax1.set_ylabel("Envelope (µPa)", fontsize=10)
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

    ax2.plot(t_ms, dp_p2, color="#8E44AD", lw=0.8, alpha=0.6,
             label="p₂(t) waveform = total − p₁")
    ax2.plot(t_ms, env_p2, color="#C0392B", lw=2.0,
             label=f"p₂(t) envelope: {fmt_en(pk_p2)} µPa ({fmt_en(tau_2, 1)} ms)")
    ax2.set_ylabel("p₂ component (µPa)", fontsize=10)
    ax2.set_xlabel("Time (ms)", fontsize=10)
    ax2.set_xlim(0, 35)
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_fig11, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # --- Figura 12: Isolamento temporal e resposta patológica ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.6, 5.8), dpi=300, sharex=True)
    ax1.plot(t_ms, dp_nh, color="#1B365D", lw=0.9, label="NH (p_DP isolated by f₁ subtraction)")
    ax1.set_ylabel("DPOAE pressure (µPa)", fontsize=10)
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

    ax2.plot(t_ms, env_nh, color="#1B365D", lw=2.0,
             label=f"NH (ΔL_ME = 0 dB, α = 1.0): {fmt_en(pk_nh)} µPa")
    ax2.plot(t_ms, env_snhl, color="#E07A22", lw=1.9, ls="--",
             label=f"SNHL (ΔL_ME = 0 dB, α = 0.5): {fmt_en(pk_snhl)} µPa")
    ax2.plot(t_ms, env_chl, color="#B22222", lw=1.9, ls=":",
             label=f"CHL (ΔL_ME = 10 dB, α = 1.0): {fmt_en(pk_chl)} µPa")
    ax2.set_ylabel("Envelope (µPa)", fontsize=10)
    ax2.set_xlabel("Time (ms)", fontsize=10)
    ax2.set_xlim(0, 35)
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white")

    fig.tight_layout()
    fig.savefig(out_fig12, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # --- Figura 13: Varredura I/O completa (30 a 75 dB SPL, Lei de Bader) ---
    L2_list = np.array([30.0, 40.0, 50.0, 60.0, 70.0, 75.0])
    L1_list = 0.5 * L2_list + 40.0  # Bader et al. (2026), f2 = 4 kHz

    io_nh, io_chl, io_snhl = [], [], []
    for L2v, L1v in zip(L2_list, L1_list):
        io_nh.append(float(np.max(run_pair(f2_hz, L2v, L1v, 1.0, 0.0, 0.02, fs=fs)[2])))
        io_chl.append(float(np.max(run_pair(f2_hz, L2v, L1v, 1.0, 10.0, 0.02, fs=fs)[2])))
        io_snhl.append(float(np.max(run_pair(f2_hz, L2v, L1v, 0.5, 0.0, 0.02, fs=fs)[2])))

    m_nh, S_nh, edpt_nh, r2_nh = fit_io(L2_list, np.array(io_nh))
    m_chl, S_chl, edpt_chl, r2_chl = fit_io(L2_list, np.array(io_chl))
    m_snhl, S_snhl, edpt_snhl, r2_snhl = fit_io(L2_list, np.array(io_snhl))

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=300)
    ax.plot(L2_list, io_nh, "-o", color="#1B365D", lw=2.2, ms=6.5,
            label=f"NH (α = 1.0) | S = {fmt_en(S_nh, 1)} dB, EDPT = {fmt_en(edpt_nh, 1)} dB, R² = {fmt_en(r2_nh, 3)}")
    ax.plot(L2_list, io_snhl, "--s", color="#E07A22", lw=2.0, ms=6.0,
            label=f"SNHL (α = 0.5) | S = {fmt_en(S_snhl, 1)} dB, EDPT = {fmt_en(edpt_snhl, 1)} dB, R² = {fmt_en(r2_snhl, 3)}")
    ax.plot(L2_list, io_chl, ":^", color="#B22222", lw=2.0, ms=6.5,
            label=f"CHL (ΔL_ME = 10 dB) | S = {fmt_en(S_chl, 1)} dB, EDPT = {fmt_en(edpt_chl, 1)} dB, R² = {fmt_en(r2_chl, 3)}")

    L2_fit = np.linspace(28, 77, 100)
    ax.plot(L2_fit, m_nh * (L2_fit - edpt_nh), ":", color="#7A8FA6", lw=1.2, zorder=1)
    ax.axhline(0, color="#AAAAAA", lw=0.7, zorder=0)
    # Title moved to manuscript caption for Hearing Research formatting
    # ax.set_title("I/O Curves in the 2D DCT-RK4 Model (30 to 75 dB SPL, Bader Law, f₂ = 4 kHz)",
    #              fontsize=11.5, fontweight="bold", pad=10)
    ax.set_xlabel("Stimulus level L₂ (dB SPL)", fontsize=10)
    ax.set_ylabel("DPOAE envelope peak (µPa)", fontsize=10)
    ax.set_xlim(28, 77)
    ax.grid(True, ls="--", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_fig13, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    metrics = {
        "t_pair": round(t_pair, 2),
        "nh_peak": round(pk_nh, 3), "nh_t": round(tau_nh, 2),
        "p1_peak": round(pk_p1, 3), "tau1": round(tau_1, 2),
        "p2_peak": round(pk_p2, 3), "tau2": round(tau_2, 2),
        "chl_peak": round(pk_chl, 3), "chl_drop_db": round(chl_drop, 2),
        "snhl_peak": round(pk_snhl, 3), "snhl_drop_db": round(snhl_drop, 2),
        "L2_list": L2_list.tolist(),
        "io_nh": [round(v, 3) for v in io_nh],
        "io_chl": [round(v, 3) for v in io_chl],
        "io_snhl": [round(v, 3) for v in io_snhl],
        "m_nh": round(m_nh, 3), "S_nh": round(S_nh, 2), "edpt_nh": round(edpt_nh, 2), "r2_nh": round(r2_nh, 4),
        "m_chl": round(m_chl, 3), "S_chl": round(S_chl, 2), "edpt_chl": round(edpt_chl, 2), "r2_chl": round(r2_chl, 4),
        "m_snhl": round(m_snhl, 3), "S_snhl": round(S_snhl, 2), "edpt_snhl": round(edpt_snhl, 2), "r2_snhl": round(r2_snhl, 4),
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"Saved: {out_fig11}, {out_fig12}, {out_fig13}, {out_json}")
    return metrics


if __name__ == "__main__":
    generate_figures_11_12_13()
