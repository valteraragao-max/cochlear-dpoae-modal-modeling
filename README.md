# cochlear-dpoae-modal-modeling

Source code and reference simulation datasets supporting the comparative 1D/2D hydrodynamic modeling study of short-pulse distortion-product otoacoustic emissions (DPOAEs) at 4 kHz.

## Repository Contents

### Python Scripts
- `script1_normative_bader2026.py`: Clinical normative NH parameters (1–14 kHz, dB IPL) from Bader et al. (2026) (Table 1; Figure 1).
- `script2_stimulus_laws.py`: Analytical stimulus laws for short-pulse width and optimal primary level paths (Eqs. 1–3; Figure 2).
- `script3_abg_benchmark.py`: Clinical benchmark at 4 kHz (S002R vs. S002L) and slope-ratio ABG estimator (Figure 3).
- `cochlear_dpoae_1d.py`: 1D long-wave solver (Thomas + explicit RK4) and coherent f1 subtraction (Figures 5–6).
- `cochlear_dpoae_1d_fig4_fig7.py`: 1D response without f1 subtraction (Figure 4) and constructive vs. destructive p1/p2 interference (Figure 7).
- `compare_io_kummer_vs_bader.py`: Multifrequency comparison between Kummer et al. (1998) and Bader et al. (2026) laws at 2, 4, and 8 kHz (Figures 8–9).
- `stability_analysis_xi0.py`: Sensitivity of 1D I/O curve linearity (R²) and EDPT to saturation scale ξ₀ ∈ {20, 10, 5} nm at 4 kHz (Table 3; Figure 10).
- `cochlear_dpoae_2d_dct_rk4.py`: Historical 2D modal solver via DCT-II (baseline), p1/p2 separation, and 30–75 dB I/O sweep (Figures 11–13; `metrics_2d_dct.json`).
- `cochlear_dpoae_2d_fig14_sensitivity.py`: Exploratory sensitivity analysis comparing Eq. (12) vs. Eqs. (13)–(14) (Figure 14; Table 6).
- `cochlear_dpoae_2d_dst_rk4.py`: Controlled 2D DST-I orthonormal solver with Dirichlet–Dirichlet boundary consistency (`metrics_2d_dst_controlled.json`).
- `cochlear_dpoae_2d_dst_audited.py`: Audited active 2D DST-I solver with Gaussian-correlated roughness (`lc = 0.5 mm`), OHC active power decomposition, mechanical energy balance, and explicit RK4/Jacobian stability audit (Tables 9–15; `metrics_2d_dst_audited.json`).
- `generate_figures_and_json.py`: Generates the unified JSON record and Figures 15–16 from the audited solver.
- `run_all.py`: Unified driver executing the complete audited pipeline.

### Reference Data Files
- `metrics_2d_dct.json`: Consolidated metrics for the historical 2D DCT-II baseline.
- `metrics_2d_dst_controlled.json`: Consolidated metrics for the controlled 2D DST-I benchmark (Eq. 12).
- `metrics_2d_dst_audited.json`: Consolidated metrics for the audited active 2D DST-I formulation.
- `metrics_2d_fig14_sensitivity.json`: Exploratory sensitivity metrics comparing Eq. (12) vs. Eqs. (13)–(14) (Figure 14; Table 6).
  
## Quick Start

```bash
pip install -r requirements.txt
python run_all.py
```

To reproduce the normative plots, historical baselines, and auxiliary figures individually:

```bash
python script1_normative_bader2026.py
python script2_stimulus_laws.py
python script3_abg_benchmark.py
python cochlear_dpoae_1d.py
python cochlear_dpoae_1d_fig4_fig7.py
python compare_io_kummer_vs_bader.py
python stability_analysis_xi0.py
python cochlear_dpoae_2d_dct_rk4.py
python cochlear_dpoae_2d_fig14_sensitivity.py
python cochlear_dpoae_2d_dst_rk4.py
```
