# JEPA Anti-Collapse Research Bundle — v5 (Lopsided 2-Arm + Transfer Gate)

Focused follow-up to v4 following the 70 / 20 / 10 compute split:
1. **`v5_core` (70% focus — `bottleneck_sub_jepa_idm_unroll`):** D=16, proj_m=4, `sub_jepa_gauss + L_idm` + short multi-step unrolled rollout loss (`unroll_horizon = 4`). No new hinges, no `volume_upper_clamp`, no `z_bg` orthogonality penalty.
2. **`v5_ctrl` (20% focus — `sub_jepa_idm_1step`):** Unmodified D=16 `sub_jepa_gauss + L_idm` on the exact same seeds to isolate whether unrolling actually improves rollout MSE without hurting noise rejection or IDM.
3. **`v5_transfer` (10% gate — `--regime impulse`):** Re-runs the same comparison at `dt = 0.45, action_scale = 1.4` as a go/no-go check against single-gauge overfitting.

## Quickstart
```bash
python -m pip install -r requirements.txt
python scripts/run_ablation_v5.py --config configs/v5_two_arm.json
python scripts/run_ablation_v5.py --config configs/v5_two_arm.json --regime impulse --out-dir results_v5_impulse
python scripts/plot_results_v5.py --input results_v5/summary_v5.csv --oracles results_v5/oracles_v5.csv
```
