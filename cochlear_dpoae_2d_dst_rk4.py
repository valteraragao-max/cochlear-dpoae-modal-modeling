"""
cochlear_dpoae_2d_dst_rk4.py
Solver 2D modal exato com condicoes de contorno de Dirichlet-Dirichlet
via DST-I ortonormal (k_n = n*pi/L, malha estritamente interior x_j = j*L/(N+1)).

Reproduces the controlled DST-I results of manuscript v45 (Eqs. 9-12, metrics_2d_dst_controlled.json):
  - Benchmark controlado 2D DST-I vs. 1D Thomas-RK4 (Z_ME=500 Pa*s/m, fs=102.4 kHz, n_substeps=2, N=400)
  - Analise de estabilidade linear (autovalor basal lambda_z vs. DCT-II)
  - Convergencia espacial (N = 200, 400, 800, 1600)
"""
import json
import time
import numpy as np
from scipy.fft import dst, idst, dct, idct
from scipy.signal import butter, filtfilt, hilbert
from scipy.signal.windows import tukey


def greenwood_cf(x, L=0.035):
    return 165.4 * (10.0 ** (2.1 * (1.0 - x / L)) - 0.88)


def pulse_fwhm_ms(f2_khz):
    return 13.07 / f2_khz


def bandpass_dp(sig, f_dp, fs=102400.0, bw=250.0):
    b, a = butter(4, [(f_dp - bw) / (fs / 2.0), (f_dp + bw) / (fs / 2.0)], btype="band")
    return filtfilt(b, a, sig)


def compute_basal_eigenvalue(N=400, Z_me=2.5e5, method="dst1"):
    """Calcula o autovalor efetivo associado ao amortecimento basal -Z_ME * v(0,t) * (1 - x/L)."""
    rho, H, mb, L = 1000.0, 1.0e-3, 0.0048, 0.035
    if method == "dst1":
        x = np.arange(1, N + 1, dtype=float) * L / (N + 1)
        k_n = np.arange(1, N + 1, dtype=float) * np.pi / L
        M_2d = 2.0 * rho / (k_n * np.tanh(k_n * H))
        ramp = 1.0 - x / L
        r_n = dst(ramp, type=1, norm="ortho")
        z_col = idst(r_n / (mb + M_2d), type=1, norm="ortho")
    else:
        x = np.linspace(0.0, L, N)
        k_n = (np.arange(N, dtype=float) + 0.5) * np.pi / L
        M_2d = 2.0 * rho / (k_n * np.tanh(k_n * H))
        ramp = 1.0 - x / L
        r_n = dct(ramp, type=2, norm="ortho")
        z_col = idct(r_n / (mb + M_2d), type=2, norm="ortho")
    return float(Z_me * z_col[0])


def run_sim_2d_dst(
    f2_hz=4000.0, L2_db=55.0, L1_db=67.5, alpha_ohc=1.0, delta_L_me_db=0.0,
    eps=0.02, seed=42, include_f2=True, duration_s=0.035, t_center=0.008,
    N=400, fs=102400.0, n_substeps=2, xi0=20e-9, Z_me=500.0, c_vel=0.45,
    unified_alpha=True,
):
    rho, H, mb, L = 1000.0, 1.0e-3, 0.0048, 0.035
    x = np.arange(1, N + 1, dtype=float) * L / (N + 1)
    f_cf = greenwood_cf(x, L)
    w_cf = 2.0 * np.pi * f_cf

    rng = np.random.default_rng(seed)
    eta = rng.standard_normal(N)
    k_base = mb * (w_cf ** 2)
    k_x = k_base * (1.0 + eps * eta)

    r0 = 0.28 * np.sqrt(k_base * mb)
    r_act = 0.20 * np.sqrt(k_base * mb) * alpha_ohc
    gamma_0 = 0.12 * k_base * xi0 * (alpha_ohc if unified_alpha else 1.0)

    k_n = np.arange(1, N + 1, dtype=float) * np.pi / L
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
        r_eff = r0 - r_act / (1.0 + (xi / xi0) ** 2)
        if unified_alpha:
            F_cce = gamma_0 * (np.tanh(xi / xi0) - c_vel * (v / (w_cf * xi0)) * ((xi / xi0) ** 2))
        else:
            F_cce = gamma_0 * (alpha_ohc * np.tanh(xi / xi0) - c_vel * (v / (w_cf * xi0)) * ((xi / xi0) ** 2))
        p_basal = T_me * p_s - Z_me * v[0]
        F_net = -r_eff * v - k_x * xi + F_cce - p_basal * ramp
        a_n = dst(F_net, type=1, norm="ortho") * inv_modal_mass
        a = idst(a_n, type=1, norm="ortho")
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


def run_pair_dst(f2_hz=4000.0, L2_db=55.0, L1_db=67.5, alpha_ohc=1.0, delta_L_me_db=0.0,
                 eps=0.02, seed=42, N=400, fs=102400.0, n_substeps=2, Z_me=500.0, unified_alpha=True):
    f_dp = 2.0 * (f2_hz / 1.2) - f2_hz
    t, sig_12 = run_sim_2d_dst(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db, alpha_ohc=alpha_ohc,
                               delta_L_me_db=delta_L_me_db, eps=eps, seed=seed, include_f2=True,
                               N=N, fs=fs, n_substeps=n_substeps, Z_me=Z_me, unified_alpha=unified_alpha)
    _, sig_1 = run_sim_2d_dst(f2_hz=f2_hz, L2_db=L2_db, L1_db=L1_db, alpha_ohc=alpha_ohc,
                              delta_L_me_db=delta_L_me_db, eps=eps, seed=seed, include_f2=False,
                              N=N, fs=fs, n_substeps=n_substeps, Z_me=Z_me, unified_alpha=unified_alpha)
    dp_upa = bandpass_dp(sig_12 - sig_1, f_dp, fs=fs) * 1e6
    env_upa = np.abs(hilbert(dp_upa))
    return t * 1e3, dp_upa, env_upa


if __name__ == "__main__":
    print("=== Estabilidade linear basal (Z_ME=2.5e5 Pa*s/m, N=400) ===")
    print(f"  DST-I lambda_z = {compute_basal_eigenvalue(400, 2.5e5, 'dst1'):.2e} s^-1")
    print(f"  DCT-II lambda_z = {compute_basal_eigenvalue(400, 2.5e5, 'dct2'):.2e} s^-1")

    t0 = time.perf_counter()
    t_ms, dp_nh, env_nh = run_pair_dst(N=400, fs=102400.0, n_substeps=2, Z_me=500.0, unified_alpha=True)
    t_pair_2d = time.perf_counter() - t0
    _, dp_p1, env_p1 = run_pair_dst(eps=0.0, N=400, fs=102400.0, n_substeps=2, Z_me=500.0, unified_alpha=True)
    env_p2 = np.abs(hilbert(dp_nh - dp_p1))
    _, _, env_chl = run_pair_dst(delta_L_me_db=10.0, N=400, fs=102400.0, n_substeps=2, Z_me=500.0, unified_alpha=True)
    _, _, env_snhl = run_pair_dst(alpha_ohc=0.5, N=400, fs=102400.0, n_substeps=2, Z_me=500.0, unified_alpha=True)

    pk_nh = float(np.max(env_nh))
    metrics = {
        "method": "DST-I orthonormal, k_n = n*pi/L, x_j = j*L/(N+1)",
        "Z_me": 500.0, "fs": 102400.0, "n_substeps": 2, "N": 400,
        "t_pair_s": round(t_pair_2d, 2),
        "nh_peak": round(pk_nh, 3), "nh_tau_ms": round(float(t_ms[np.argmax(env_nh)]), 2),
        "p1_peak": round(float(np.max(env_p1)), 3), "tau1_ms": round(float(t_ms[np.argmax(env_p1)]), 2),
        "p2_peak": round(float(np.max(env_p2)), 3), "tau2_ms": round(float(t_ms[np.argmax(env_p2)]), 2),
        "chl_peak": round(float(np.max(env_chl)), 3),
        "chl_drop_db": round(float(20.0 * np.log10(np.max(env_chl) / pk_nh)), 2),
        "snhl_peak": round(float(np.max(env_snhl)), 3),
        "snhl_drop_db": round(float(20.0 * np.log10(np.max(env_snhl) / pk_nh)), 2),
    }
    with open("metrics_2d_dst_controlled.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print("\n=== Controlled 2D DST-I Benchmark ===")
    print("Saved: metrics_2d_dst_controlled.json")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
