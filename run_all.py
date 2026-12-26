# -*- coding: utf-8 -*-
"""
run_all.py
Unified driver executing the audited 2D DST-I DPOAE pipeline:
  1. Runs cochlear_dpoae_2d_dst_audited.py (energy audit, mesh independence, stability)
  2. Runs generate_figures_and_json.py (I/O sweep, 2x2 factorial, Figures 15-16, JSON)
"""
import cochlear_dpoae_2d_dst_audited
import generate_figures_and_json


def main():
    print("[1/2] Running audited 2D DST-I energy and stability audit...")
    cochlear_dpoae_2d_dst_audited.main()
    print("[2/2] Generating audited JSON bundle and Figures 15-16...")
    generate_figures_and_json.main()
    print("Done. Outputs saved to metrics_2d_dst_audited.json and Figure_15/16 PNGs.")


if __name__ == "__main__":
    main()
