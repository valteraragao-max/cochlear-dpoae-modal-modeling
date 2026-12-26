# -*- coding: utf-8 -*-
"""
generate_figures_and_json.py
Generates all audited calculations, JSON metrics, and 300-DPI figures
for the 2D modal-reduced DST-I hydrodynamic DPOAE model:
  - Figure_15_active_power_and_io.png
  - Figure_16_single_level_55dB_factorial.png
  - Figure_17_jacobian_and_convergence.png
  - metrics_2d_dst_audited.json (updated with factorial waveforms, I/O sweep, Table 13, 14, 15)
"""
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.fft import dst, idst
from scipy.signal import butter, filtfilt, hilbert
from scipy.signal.windows import tukey

from cochlear_dpoae_2d_dst_audited import (
    RHO, H, MB, L,
    greenwood_cf, pulse_fwhm_ms, bandpass_dp, make_correlated_roughness,
    compute_basal_eigenvalue_signed, compute_full_jacobian_stability,
    run_sim_dst_audited,
)


def run_pair_audited(**kwargs):
    f2_hz = kwargs.get("f2_hz", 4000.0)
    fs = kwargs.get("fs", 51200.0)
    f_dp = 2.0 * (f2_hz / 1.2) - f2_hz
    r12 = run_sim_dst_audited(include_f2=True, **kwargs)
    r1 = run_sim_dst_audited(include_f2=False, **kwargs)
    dp = bandpass_dp(r12["p_base"] - r1["p_base"], f_dp, fs=fs) * 1e6
    an = hilbert(dp)
    env = np.abs(an)
    phase_rad = np.angle(an)
    idx = int(np.argmax(env))
    return {
        "t_ms": r12["t"] * 1000.0,
        "dp_uPa": dp,
        "env_uPa": env,
        "phase_at_peak_deg": float(np.degrees(phase_rad[idx])),
        "peak_uPa": float(env[idx]),
        "latency_ms": float(r12["t"][idx] * 1000.0),
        "energy": r12["energy"],
    }


def fit_io(L2_arr, amp_arr):
    m, b = np.polyfit(L2_arr, amp_arr, 1)
    y_hat = m * L2_arr + b
    ss_res = np.sum((amp_arr - y_hat) ** 2)
    ss_tot = np.sum((amp_arr - np.mean(amp_arr)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    S_db = 20.0 * np.log10(max(m, 1e-12))
    edpt = -b / m if abs(m) > 1e-12 else 0.0
    return float(m), float(S_db), float(edpt), float(r2)


def main():
    t0 = time.time()

    # --- A. Mesh independence energy audit (L2 = 55 dB, L1 = 67.5 dB, xi0 = 5 nm) ---
    mesh_audit = []
    for N in [200, 400, 800]:
        res = run_sim_dst_audited(N=N, L2_db=55.0, L1_db=67.5, xi0=5e-9, alpha_ohc=1.0, eps=0.0)
        mesh_audit.append({"N": N, **res["energy"]})

    # --- B. I/O sweep: NH vs SNHL (L2 = 35, 50, 60, 70 dB SPL, Bader law) ---
    L2_vals = np.array([35.0, 50.0, 60.0, 70.0])
    io_sweep = []
    nh_peaks, snhl_peaks = [], []
    for L2 in L2_vals:
        L1 = 0.5 * L2 + 40.0
        nh = run_pair_audited(L2_db=float(L2), L1_db=float(L1), alpha_ohc=1.0, eps=0.0, N=400, xi0=5e-9)
        sn = run_pair_audited(L2_db=float(L2), L1_db=float(L1), alpha_ohc=0.5, eps=0.0, N=400, xi0=5e-9)
        drop_db = 20.0 * np.log10(max(sn["peak_uPa"], 1e-12) / max(nh["peak_uPa"], 1e-12))
        nh_peaks.append(nh["peak_uPa"])
        snhl_peaks.append(sn["peak_uPa"])
        io_sweep.append({
            "L2_dB_SPL": float(L2),
            "L1_dB_SPL": float(L1),
            "NH_uPa": round(nh["peak_uPa"], 2),
            "SNHL_uPa": round(sn["peak_uPa"], 2),
            "SNHL_minus_NH_dB": round(float(drop_db), 2),
            "NH_energy": nh["energy"],
            "SNHL_energy": sn["energy"],
        })

    nh_peaks_arr = np.array(nh_peaks)
    sn_peaks_arr = np.array(snhl_peaks)
    m_nh, S_nh, edpt_nh, r2_nh = fit_io(L2_vals, nh_peaks_arr)
    m_sn, S_sn, edpt_sn, r2_sn = fit_io(L2_vals, sn_peaks_arr)
    local_slopes_nh = [
        round(float(20 * np.log10(nh_peaks_arr[i+1]/nh_peaks_arr[i]) / (L2_vals[i+1]-L2_vals[i])), 3)
        for i in range(len(L2_vals)-1)
    ]
    local_slopes_sn = [
        round(float(20 * np.log10(sn_peaks_arr[i+1]/sn_peaks_arr[i]) / (L2_vals[i+1]-L2_vals[i])), 3)
        for i in range(len(L2_vals)-1)
    ]

    # --- C. Single-level 55 dB SPL & 2x2 factorial waveforms ---
    kw55 = dict(f2_hz=4000.0, L2_db=55.0, L1_db=67.5, duration_s=0.022, t_center=0.008,
                N=400, fs=51200.0, n_substeps=2, xi0=5e-9, Z_me=500.0, r_act_frac=0.26, gamma_frac=0.12)
    A = run_pair_audited(**kw55, alpha_ohc=1.0, active_nl=False, eps=0.0)
    B = run_pair_audited(**kw55, alpha_ohc=1.0, active_nl=True, eps=0.0)
    C = run_pair_audited(**kw55, alpha_ohc=1.0, active_nl=False, eps=0.02, lc=5e-4)
    D = run_pair_audited(**kw55, alpha_ohc=1.0, active_nl=True, eps=0.02, lc=5e-4)
    SNHL55 = run_pair_audited(**kw55, alpha_ohc=0.5, active_nl=True, eps=0.0)
    CHL55 = run_pair_audited(**kw55, alpha_ohc=1.0, active_nl=True, delta_L_me_db=10.0, eps=0.0)

    t_ms = B["t_ms"]
    p2_op = D["dp_uPa"] - B["dp_uPa"]
    I_int = D["dp_uPa"] - B["dp_uPa"] - C["dp_uPa"] + A["dp_uPa"]
    an_p2 = hilbert(p2_op); env_p2 = np.abs(an_p2); idx_p2 = int(np.argmax(env_p2))
    an_I = hilbert(I_int); env_I = np.abs(an_I); idx_I = int(np.argmax(env_I))

    factorial_summary = {
        "A_smooth_passive": {"peak_uPa": round(A["peak_uPa"], 2), "t_ms": round(A["latency_ms"], 2), "phase_deg": round(A["phase_at_peak_deg"], 1)},
        "B_smooth_active": {"peak_uPa": round(B["peak_uPa"], 2), "t_ms": round(B["latency_ms"], 2), "phase_deg": round(B["phase_at_peak_deg"], 1)},
        "C_rough_passive": {"peak_uPa": round(C["peak_uPa"], 2), "t_ms": round(C["latency_ms"], 2), "phase_deg": round(C["phase_at_peak_deg"], 1)},
        "D_rough_active": {"peak_uPa": round(D["peak_uPa"], 2), "t_ms": round(D["latency_ms"], 2), "phase_deg": round(D["phase_at_peak_deg"], 1)},
        "p2_op_D_minus_B": {"peak_uPa": round(float(env_p2[idx_p2]), 2), "t_ms": round(float(t_ms[idx_p2]), 2), "phase_deg": round(float(np.degrees(np.angle(an_p2[idx_p2]))), 1)},
        "I_int_D_minus_B_minus_C_plus_A": {"peak_uPa": round(float(env_I[idx_I]), 2), "t_ms": round(float(t_ms[idx_I]), 2), "phase_deg": round(float(np.degrees(np.angle(an_I[idx_I]))), 1)},
        "max_abs_diff_waveforms_uPa": round(float(np.max(np.abs(I_int - p2_op))), 3),
    }

    # --- D. Stability audits ---
    dt_audit = 4.8828125e-6
    basal_stability = []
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

    # --- E. Figure 15: Power separation, mesh independence, I/O sweep, saturation ---
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6), dpi=300)

    # (a) Energy ratio breakdown across L2
    ax = axes[0, 0]
    w_damp = [row["NH_energy"]["ratio_damp_pct"] for row in io_sweep]
    w_rest = [row["NH_energy"]["ratio_rest_pct"] for row in io_sweep]
    x_pos = np.arange(len(L2_vals))
    ax.bar(x_pos, w_damp, width=0.55, color="#1B365D", label=r"$W_{\mathrm{act,damp}} / W_{\mathrm{diss}}$")
    ax.bar(x_pos, w_rest, width=0.55, bottom=w_damp, color="#E07A22", label=r"$W_{\mathrm{rest}} / W_{\mathrm{diss}}$")
    ax.set_xticks(x_pos); ax.set_xticklabels([f"{int(v)}" for v in L2_vals])
    ax.set_xlabel(r"Stimulus level $L_2$ (dB SPL)")
    ax.set_ylabel("Energy ratio (%)")
    ax.set_ylim(0, 108)
    ax.set_title("(a) Separated Active Energy vs. Dissipation (NH)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper right", frameon=True, facecolor="white")

    # (b) Mesh independence of energy ratios (L2 = 55 dB)
    ax = axes[0, 1]
    Ns = [str(r["N"]) for r in mesh_audit]
    r_d = [r["ratio_damp_pct"] for r in mesh_audit]
    r_r = [r["ratio_rest_pct"] for r in mesh_audit]
    err_b = [r["balance_err_pct"] for r in mesh_audit]
    xp = np.arange(len(Ns))
    ax.bar(xp - 0.18, r_d, width=0.34, color="#1B365D", label=r"$W_{\mathrm{act,damp}} / W_{\mathrm{diss}}$ (%)")
    ax.bar(xp + 0.18, [x * 100 for x in err_b], width=0.34, color="#27AE60", label=r"Balance error ($\times 100$ %)")
    for i, val in enumerate(r_d):
        ax.text(xp[i] - 0.18, val + 1.5, f"{val:.1f}%", ha="center", fontsize=7.8)
    for i, val in enumerate(err_b):
        ax.text(xp[i] + 0.18, val * 100 + 1.5, f"{val:.2f}%", ha="center", fontsize=7.8)
    ax.set_xticks(xp); ax.set_xticklabels([f"N={n}" for n in Ns])
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 108)
    ax.set_title(r"(b) Spatial Mesh Check ($L_2 = 55$ dB SPL)", fontsize=10, fontweight="bold")
    ax.grid(True, axis="y", ls="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, facecolor="white")

    # (c) I/O sweep NH vs SNHL
    ax = axes[1, 0]
    ax.plot(L2_vals, nh_peaks_arr, "-o", color="#1B365D", lw=2.0, label=rf"NH ($\alpha=1.0$, nom. EDPT={edpt_nh:.1f} dB)")
    ax.plot(L2_vals, sn_peaks_arr, "--s", color="#E07A22", lw=2.0, label=rf"SNHL ($\alpha=0.5$, nom. EDPT={edpt_sn:.1f} dB)")
    ax.set_xlabel(r"Stimulus level $L_2$ (dB SPL)")
    ax.set_ylabel(r"DPOAE envelope peak ($\mu$Pa)")
    ax.set_title(r"(c) I/O Curves (2D DST-I Active, $\xi_0 = 5$ nm)", fontsize=10, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="white")

    # (d) Max displacement ratio vs xi0 = 5 nm
    ax = axes[1, 1]
    max_ratio = [row["NH_energy"]["max_ratio_xi0"] for row in io_sweep]
    frac_gt = [row["NH_energy"]["frac_nodes_time_gt_xi0_pct"] for row in io_sweep]
    ax.plot(L2_vals, max_ratio, "-o", color="#8E44AD", lw=2.0, label=r"$\max|\xi| / \xi_0$")
    ax.axhline(1.0, color="#C0392B", ls=":", lw=1.6, label=r"Saturation threshold ($\xi = \xi_0 = 5$ nm)")
    for i, (lv, mr, fg) in enumerate(zip(L2_vals, max_ratio, frac_gt)):
        ax.annotate(f"{mr:.2f}\n({fg:.2f}% > $\\xi_0$)", (lv, mr), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=7.3)
    ax.set_xlabel(r"Stimulus level $L_2$ (dB SPL)")
    ax.set_ylabel(r"Normalized displacement $\max|\xi|/\xi_0$")
    ax.set_ylim(0, 1.6)
    ax.set_title("(d) Displacement vs. Saturation Scale", fontsize=10, fontweight="bold")
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=7.9, loc="upper left", frameon=True, facecolor="white")

    for ax in axes.flat:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(h_pad=2.2, w_pad=2.2)
    fig.savefig("Figure_15_active_power_and_io.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # --- F. Figure 16: Single-level 55 dB SPL & 2x2 factorial waveforms ---
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.8, 6.4), dpi=300, sharex=True)
    ax1.plot(t_ms, A["env_uPa"], color="#7A8FA6", lw=1.5, ls=":", label=rf"A: Smooth passive ({A['peak_uPa']:.2f} $\mu$Pa, {A['latency_ms']:.2f} ms)")
    ax1.plot(t_ms, B["env_uPa"], color="#27AE60", lw=1.9, ls="--", label=rf"B: Smooth active / $p_1$ ({B['peak_uPa']:.2f} $\mu$Pa, {B['latency_ms']:.2f} ms)")
    ax1.plot(t_ms, C["env_uPa"], color="#8E44AD", lw=1.5, ls="-.", label=rf"C: Rough passive ({C['peak_uPa']:.2f} $\mu$Pa, {C['latency_ms']:.2f} ms)")
    ax1.plot(t_ms, D["env_uPa"], color="#1B365D", lw=2.0, label=rf"D: Rough active ({D['peak_uPa']:.2f} $\mu$Pa, {D['latency_ms']:.2f} ms)")
    ax1.plot(t_ms, SNHL55["env_uPa"], color="#E07A22", lw=1.6, ls="--", label=rf"SNHL $\alpha=0.5$ ({SNHL55['peak_uPa']:.2f} $\mu$Pa)")
    ax1.plot(t_ms, CHL55["env_uPa"], color="#B22222", lw=1.6, ls=":", label=rf"CHL 10 dB ({CHL55['peak_uPa']:.2f} $\mu$Pa)")
    ax1.set_ylabel(r"Envelope ($\mu$Pa)")
    ax1.set_title(r"(a) 2$\times$2 Factorial & Pathology Envelopes ($L_2 = 55$ dB SPL, $N = 400$)", fontsize=10, fontweight="bold")
    ax1.grid(True, ls="--", alpha=0.4)
    ax1.legend(fontsize=7.6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.24), frameon=True, facecolor="white")

    ax2.plot(t_ms, p2_op, color="#1B365D", lw=0.9, alpha=0.7, label=r"$p_{2,\mathrm{op}}(t) = D - B$")
    ax2.plot(t_ms, env_p2, color="#1B365D", lw=1.9, label=rf"env[$D-B$]: {env_p2[idx_p2]:.2f} $\mu$Pa ({t_ms[idx_p2]:.2f} ms)")
    ax2.plot(t_ms, env_I, color="#C0392B", lw=1.8, ls="--", label=rf"env[$D-B-C+A$]: {env_I[idx_I]:.2f} $\mu$Pa ({t_ms[idx_I]:.2f} ms)")
    ax2.set_xlabel("Time (ms)")
    ax2.set_ylabel(r"Difference pressure ($\mu$Pa)")
    ax2.set_xlim(0, 22)
    ax2.set_title(r"(b) Operational Waveform Difference ($D-B$) vs. Interaction ($D-B-C+A$)", fontsize=10, fontweight="bold")
    ax2.grid(True, ls="--", alpha=0.4)
    ax2.legend(fontsize=8.2, ncol=3, loc="upper left", frameon=True, facecolor="white")

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout(h_pad=2.4)
    fig.savefig("Figure_16_single_level_55dB_factorial.png", dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # --- Save comprehensive JSON ---
    out = {
        "model": "2D Modal-Reduced DST-I Audited",
        "eq15_stiffness_note": "Linearized k_eff = k_x - 0.12 * alpha_OHC * k_base (positive RHS tanh reduces effective stiffness)",
        "units_note": "Power in W/m and Energy in J/m per unit basilar membrane width (dx = L / (N + 1))",
        "mesh_independence_energy_audit_L2_55dB": mesh_audit,
        "io_sweep_active_N400_xi0_5nm": io_sweep,
        "io_regression_nominal_EDPT": {
            "NH": {"s_uPa_per_dB": round(m_nh, 3), "S_dB": round(S_nh, 2), "EDPT_nominal_dB_SPL": round(edpt_nh, 2), "R2": round(r2_nh, 4), "local_slopes_dB_per_dB": local_slopes_nh},
            "SNHL": {"s_uPa_per_dB": round(m_sn, 3), "S_dB": round(S_sn, 2), "EDPT_nominal_dB_SPL": round(edpt_sn, 2), "R2": round(r2_sn, 4), "local_slopes_dB_per_dB": local_slopes_sn},
        },
        "table_12_factorial_2x2_waveforms_N400": factorial_summary,
        "table_14_single_level_55dB": {
            "NH_p1_smooth": {"peak_uPa": round(B["peak_uPa"], 2), "tau1_ms": round(B["latency_ms"], 2), **B["energy"]},
            "NH_total_rough": {"peak_uPa": round(D["peak_uPa"], 2), "latency_ms": round(D["latency_ms"], 2), **D["energy"]},
            "NH_p2_op_D_minus_B": factorial_summary["p2_op_D_minus_B"],
            "SNHL_alpha05": {"peak_uPa": round(SNHL55["peak_uPa"], 2), "latency_ms": round(SNHL55["latency_ms"], 2), "delta_vs_NH_dB": round(float(20*np.log10(SNHL55["peak_uPa"]/B["peak_uPa"])), 2)},
            "CHL_10dB": {"peak_uPa": round(CHL55["peak_uPa"], 2), "latency_ms": round(CHL55["latency_ms"], 2), "delta_vs_NH_dB": round(float(20*np.log10(CHL55["peak_uPa"]/B["peak_uPa"])), 2)},
        },
        "basal_eigenvalue_audit_N400_dt_4.883us": basal_stability,
        "full_jacobian_audit_N200_dt_9.766us": jacobian_audit,
        "generated_figures": [
            "Figure_15_active_power_and_io.png",
            "Figure_16_single_level_55dB_factorial.png",
        ],
        "elapsed_s": round(time.time() - t0, 2),
    }
    with open("metrics_2d_dst_audited.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Completed audited generation in {out['elapsed_s']} s")


if __name__ == "__main__":
    main()
