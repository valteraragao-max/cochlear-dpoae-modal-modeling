# -*- coding: utf-8 -*-
"""
cochlear_dpoae_2d_dst_audited.py
Audited 2D modal-reduced DST-I hydrodynamic DPOAE solver:
  - Eq. (15) sign convention documented explicitly:
      F_cce = +gamma_0 * tanh(xi/xi0) + (r_act / (1 + (xi/xi0)^2)) * v
      Linearized small-displacement stiffness: k_eff = k_x - 0.12 * alpha_OHC * k_base
  - Power separation into restoring (P_restoring) and active damping (P_act_damp)
  - Spatial integration with dx = L / (N + 1) (units: W/m and J/m per unit BM width)
  - Temporal energy integration W = integral P(t) dt and mechanical energy balance
  - Mesh-independence check of power ratios for N = 200, 400, 800
  - Saturation distribution metric: fraction of (node, time) pairs with |xi| > xi0
  - Signed basal coupling eigenvalue audit (lambda_z < 0, reporting |lambda_z| * dt)
  - Full Jacobian spectrum audit at N = 200 (explicit RK4 amplification factor)

Outputs:
  metrics_2d_dst_audited.json
"""
import json
import time
import numpy as np
from scipy.fft import dst, idst
from scipy.signal import butter, filtfilt, hilbert
from scipy.signal.windows import tukey

RHO, H, MB, L = 1000.0, 1.0e-3, 0.0048, 0.035


def greenwood_cf(x, length=L):
    return 165.4 * (10.0 ** (2.1 * (1.0 - x / length)) - 0.88)


def pulse_fwhm_ms(f2_khz):
    return 13.07 / f2_khz


def bandpass_dp(sig, f_dp, fs=51200.0, bw=250.0):
    b, a = butter(4, [(f_dp - bw) / (fs / 2.0), (f_dp + bw) / (fs / 2.0)], btype="band")
    return filtfilt(b, a, sig)


def make_correlated_roughness(x, lc=5e-4, seed=42, n_ref=1600):
    x_ref = np.linspace(0.0, L, n_ref)
    rng = np.random.default_rng(seed)
    w = rng.standard_normal(n_ref)
    dx_ref = x_ref[1] - x_ref[0]
    half = int(np.ceil(4.0 * lc / dx_ref))
    xk = np.arange(-half, half + 1) * dx_ref
    kern = np.exp(-0.5 * (xk / lc) ** 2)
    kern /= np.sqrt(np.sum(kern ** 2))
    eta_ref = np.convolve(w, kern, mode="same")
    eta_ref = (eta_ref - np.mean(eta_ref)) / np.std(eta_ref)
    return np.interp(x, x_ref, eta_ref)


def compute_basal_eigenvalue_signed(N=400, Z_me=500.0):
    """Returns signed negative real basal coupling eigenvalue lambda_z (s^-1)."""
    x = np.arange(1, N + 1, dtype=float) * L / (N + 1)
    k_n = np.arange(1, N + 1, dtype=float) * np.pi / L
    M_2d = 2.0 * RHO / (k_n * np.tanh(k_n * H))
    ramp = 1.0 - x / L
    z_col = idst(dst(ramp, type=1, norm="ortho") / (MB + M_2d), type=1, norm="ortho")
    return float(-Z_me * z_col[0])


def rk4_amp(z):
    return np.abs(1.0 + z + 0.5 * z**2 + (1.0 / 6.0) * z**3 + (1.0 / 24.0) * z**4)


def compute_full_jacobian_stability(
    N=200, Z_me=500.0, alpha_ohc=1.0, r_act_frac=0.26, gamma_frac=0.12, dt=1.0 / (51200.0 * 2)
):
    x = np.arange(1, N + 1, dtype=float) * L / (N + 1)
    w_cf = 2.0 * np.pi * greenwood_cf(x, L)
    k_base = MB * (w_cf ** 2)
    r0 = 0.28 * np.sqrt(k_base * MB)
    r_act = r_act_frac * np.sqrt(k_base * MB) * alpha_ohc

    # Linearized effective stiffness and damping around xi=0, v=0
    k_eff = k_base * (1.0 - gamma_frac * alpha_ohc)
    r_eff = r0 - r_act

    k_n = np.arange(1, N + 1, dtype=float) * np.pi / L
    M_2d = 2.0 * RHO / (k_n * np.tanh(k_n * H))
    inv_m = 1.0 / (MB + M_2d)
    ramp = 1.0 - x / L

    I = np.eye(N)
    Minv = idst(dst(I, axis=0, type=1, norm="ortho") * inv_m[:, None], axis=0, type=1, norm="ortho")

    K_mat = np.diag(k_eff)
    R_mat = np.diag(r_eff)
    R_mat[:, 0] -= Z_me * ramp

    J = np.zeros((2 * N, 2 * N))
    J[:N, N:] = np.eye(N)
    J[N:, :N] = -Minv @ K_mat
    J[N:, N:] = -Minv @ R_mat

    eigs = np.linalg.eigvals(J)
    max_rk4 = float(np.max(rk4_amp(dt * eigs)))
    return {
        "N": N,
        "Z_me_Pa_s_m": float(Z_me),
        "max_real_s_inv": round(float(np.max(eigs.real)), 4),
        "min_real_s_inv": round(float(np.min(eigs.real)), 4),
        "max_abs_imag_s_inv": round(float(np.max(np.abs(eigs.imag))), 2),
        "dt_max_rk4_amp": round(max_rk4, 6),
        "stable": bool(max_rk4 <= 1.0 + 1e-12),
    }


def run_sim_dst_audited(
    f2_hz=4000.0,
    L2_db=55.0,
    L1_db=67.5,
    alpha_ohc=1.0,
    delta_L_me_db=0.0,
    eps=0.0,
    lc=5e-4,
    seed=42,
    include_f2=True,
    active_nl=True,
    duration_s=0.022,
    t_center=0.008,
    N=400,
    fs=51200.0,
    n_substeps=2,
    xi0=5e-9,
    Z_me=500.0,
    r_act_frac=0.26,
    gamma_frac=0.12,
):
    dx = L / (N + 1)
    x = np.arange(1, N + 1, dtype=float) * dx
    f_cf = greenwood_cf(x, L)
    w_cf = 2.0 * np.pi * f_cf

    eta = make_correlated_roughness(x, lc=lc, seed=seed) if eps > 0 else np.zeros(N)
    k_base = MB * (w_cf ** 2)
    k_x = k_base * (1.0 + eps * eta)

    r0 = 0.28 * np.sqrt(k_base * MB)
    r_act = r_act_frac * np.sqrt(k_base * MB) * alpha_ohc
    gamma_0 = gamma_frac * k_base * xi0 * alpha_ohc

    k_n = np.arange(1, N + 1, dtype=float) * np.pi / L
    M_2d = 2.0 * RHO / (k_n * np.tanh(k_n * H))
    inv_modal_mass = 1.0 / (MB + M_2d)
    ramp = 1.0 - x / L

    T_me = 10.0 ** (-delta_L_me_db / 20.0)
    f1_hz = f2_hz / 1.2
    p_ref = 20e-6
    A1 = p_ref * (10.0 ** (L1_db / 20.0)) if L1_db is not None else 0.0
    A2 = p_ref * (10.0 ** (L2_db / 20.0)) if (include_f2 and L2_db is not None) else 0.0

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
        if active_nl:
            ratio = xi / xi0
            F_rest = gamma_0 * np.tanh(ratio)
            F_damp = (r_act / (1.0 + ratio ** 2)) * v
            F_cce = F_rest + F_damp
        else:
            F_rest = 0.0
            F_damp = 0.0
            F_cce = 0.0
        # Spatially integrated powers per unit BM width (W/m)
        P_rest = float(np.sum(F_rest * v) * dx)
        P_act_damp = float(np.sum(F_damp * v) * dx)
        P_diss = float(np.sum(r0 * v * v) * dx)
        p_basal = T_me * p_s - Z_me * v[0]
        P_basal = float(np.sum((-p_basal * ramp) * v) * dx)
        F_net = -r0 * v - k_x * xi + F_cce - p_basal * ramp
        a_n = dst(F_net, type=1, norm="ortho") * inv_modal_mass
        a = idst(a_n, type=1, norm="ortho")
        return v, a, p_basal, P_rest, P_act_damp, P_diss, P_basal

    xi = np.zeros(N)
    v = np.zeros(N)
    p_base = np.zeros(n_samples)
    P_rest_t = np.zeros(n_samples)
    P_damp_t = np.zeros(n_samples)
    P_diss_t = np.zeros(n_samples)
    P_basal_t = np.zeros(n_samples)
    max_xi = 0.0
    sat_count = 0
    total_count = n_samples * N

    for i in range(n_samples - 1):
        p0, p1 = p_est[i], p_est[i + 1]
        for s in range(n_substeps):
            ps_a = p0 + (s / n_substeps) * (p1 - p0)
            ps_m = p0 + ((s + 0.5) / n_substeps) * (p1 - p0)
            ps_b = p0 + ((s + 1.0) / n_substeps) * (p1 - p0)
            k1_x, k1_v, p_out, pr, pdamp, pdiss, pbas = rhs(xi, v, ps_a)
            k2_x, k2_v, _, _, _, _, _ = rhs(xi + 0.5 * dt * k1_x, v + 0.5 * dt * k1_v, ps_m)
            k3_x, k3_v, _, _, _, _, _ = rhs(xi + 0.5 * dt * k2_x, v + 0.5 * dt * k2_v, ps_m)
            k4_x, k4_v, _, _, _, _, _ = rhs(xi + dt * k3_x, v + dt * k3_v, ps_b)
            xi += (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
            v += (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
            if s == 0:
                p_base[i] = T_me * p_out
                P_rest_t[i] = pr
                P_damp_t[i] = pdamp
                P_diss_t[i] = pdiss
                P_basal_t[i] = pbas
                m = float(np.max(np.abs(xi)))
                if m > max_xi:
                    max_xi = m
                sat_count += int(np.sum(np.abs(xi) > xi0))
    p_base[-1] = p_base[-2]

    v_n = dst(v, type=1, norm="ortho")
    E_kin_end = float(0.5 * np.sum((MB + M_2d) * v_n * v_n) * dx)
    E_pot_end = float(0.5 * np.sum(k_x * xi * xi) * dx)

    W_rest = float(np.trapz(P_rest_t, t))
    W_damp = float(np.trapz(P_damp_t, t))
    W_diss = float(np.trapz(P_diss_t, t))
    W_basal = float(np.trapz(P_basal_t, t))
    E_mech_end = E_kin_end + E_pot_end
    W_total_in = W_rest + W_damp + W_basal - W_diss
    balance_err_pct = 100.0 * abs(W_total_in - E_mech_end) / max(W_diss, 1e-30)

    return {
        "t": t,
        "p_base": p_base,
        "energy": {
            "W_rest_J_m": W_rest,
            "W_act_damp_J_m": W_damp,
            "W_diss_J_m": W_diss,
            "W_basal_J_m": W_basal,
            "E_mech_end_J_m": E_mech_end,
            "balance_err_pct": round(balance_err_pct, 4),
            "ratio_damp_pct": round(100.0 * W_damp / max(W_diss, 1e-30), 2),
            "ratio_rest_pct": round(100.0 * W_rest / max(W_diss, 1e-30), 2),
            "ratio_total_pct": round(100.0 * (W_damp + W_rest) / max(W_diss, 1e-30), 2),
            "max_xi_nm": round(max_xi * 1e9, 2),
            "max_ratio_xi0": round(max_xi / xi0, 2),
            "frac_nodes_time_gt_xi0_pct": round(100.0 * sat_count / total_count, 4),
        },
    }


def main():
    t0 = time.time()
    mesh_audit = []
    for N in [200, 400, 800]:
        res = run_sim_dst_audited(N=N, L2_db=55.0, L1_db=67.5, xi0=5e-9, alpha_ohc=1.0, eps=0.0)
        mesh_audit.append({"N": N, **res["energy"]})

    io_power_audit = []
    for L2 in [35.0, 50.0, 60.0, 70.0]:
        L1 = 0.5 * L2 + 40.0
        res = run_sim_dst_audited(N=400, L2_db=L2, L1_db=L1, xi0=5e-9, alpha_ohc=1.0, eps=0.0)
        io_power_audit.append({"L2_dB_SPL": L2, "L1_dB_SPL": L1, **res["energy"]})

    basal_stability = []
    dt_audit = 4.8828125e-6
    for z in [500.0, 5000.0, 2.5e5, 2.5e7]:
        lz = compute_basal_eigenvalue_signed(N=400, Z_me=z)
        dt_mag = abs(lz) * dt_audit
        basal_stability.append({
            "Z_me_Pa_s_m": float(z),
            "lambda_z_signed_s_inv": round(lz, 2),
            "abs_lambda_z_dt": round(dt_mag, 4),
            "status_basal_mode": "Stable" if dt_mag < 2.785 else "Unstable (explicit RK4)",
        })

    jacobian_audit = [
        compute_full_jacobian_stability(N=200, Z_me=z, alpha_ohc=1.0)
        for z in [500.0, 5000.0, 2.5e5]
    ]

    out = {
        "model": "2D Modal-Reduced DST-I Audited",
        "eq15_stiffness_note": "Linearized k_eff = k_x - 0.12 * alpha_OHC * k_base (positive RHS tanh reduces effective stiffness)",
        "units_note": "Power in W/m and Energy in J/m per unit basilar membrane width (dx = L / (N + 1))",
        "mesh_independence_energy_audit_L2_55dB": mesh_audit,
        "io_power_separation_and_saturation_N400_xi0_5nm": io_power_audit,
        "basal_eigenvalue_audit_N400_dt_4.883us": basal_stability,
        "full_jacobian_audit_N200_dt_9.766us": jacobian_audit,
        "elapsed_s": round(time.time() - t0, 2),
    }

    with open("metrics_2d_dst_audited.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Saved metrics_2d_dst_audited.json in", out["elapsed_s"], "s")


if __name__ == "__main__":
    main()
