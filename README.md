# JEPA Anti-Collapse Research Bundle — v2 (Oracle-Calibrated & Failure-Informed)

This **v2** bundle fixes the two benchmark harness bugs discovered during the v1 RTX 5070 Ti audit (`LAB_NOTE.md`), retires the falsified `cjrpt` training terms (`action_jacobian_hinge` and full-ambient `sacreg_backbone_loss`), and introduces **oracle-calibrated falsification gates** plus **explicit inverse-dynamics supervision (`L_idm`)**.

## What Changed From v1 → v2 (Driven by v1 Failures)
1. **Shared observation gauge (`W1, W2`):** Train and test splits now share the exact same nonlinear observation projection `(W1, W2)` per seed—eliminating the OOD re-projection bug that invalidated v1.
2. **Capped-rank / subspace regularization:** Replaces full-ambient `sacreg_backbone_loss` (which drove `RankMe` to ~31.7/32 and absorbed 8D distractor noise at `0.70–0.76 R²`) with:
   - `sub_jepa_gauss`: subspace Gaussian regularization over frozen row-orthonormal random projections (the cleanest v1 winner).
   - `rank_floor_hinge`: a soft floor hinge that stops pushing entropy once effective rank clears a target floor (default `8.0`).
3. **Explicit inverse-dynamics supervision (`L_idm`):** Retires `action_jacobian_hinge` as a training loss (which caused Action-Jacobian Gaming: `idm_probe_r2` collapsed 7.4× when pushed active). Action sensitivity is kept **strictly as a read-only diagnostic**.
4. **Oracle-calibrated gates:** Before running any JEPA model, `run_ablation_v2.py` computes a raw-observation Ridge oracle ceiling on the exact same train/test split and sets relative pass/fail gates alongside absolute sanity checks.
5. **Failure-mode logging:** Every run logs `drift_leak_r2`, `distractor_leak_r2`, `jacobian_sensitivity_diag` (read-only), and `rollout_mse_h10` so you can spot slow-feature shortcuts, noise leakage, or gaming even when `RankMe` looks healthy.

## Bundle Contents
- `docs/HANDOFF_v2.md` — Exact instructions, oracle-calibrated gates, and Drive publishing steps for your Antigravity agent.
- `docs/LESSONS_FROM_V1.md` — Compact post-mortem of what v1 taught us (so the agent never repeats dead ends).
- `scripts/synthetic_world_v2.py` — Shared-`(W1, W2)` hostile 2D physics world with deterministic episode splitting.
- `scripts/models.py` — Clean encoder, projector, residual action predictor, and optional lightweight IDM head.
- `scripts/losses_v2.py` — `vicreg_loss`, `sub_jepa_gauss_loss`, `rank_floor_hinge`, `idm_supervision_loss`, and one-sided `volume_upper_clamp`.
- `scripts/metrics_v2.py` — Frozen-backbone probes (`RankMe`, `dead_dims`, `state_probe_r2`, `drift_leak_r2`, `distractor_leak_r2`, `idm_probe_r2`, `rollout_mse_h10`, and read-only `action_jac_diag`).
- `scripts/run_ablation_v2.py` — Oracle-calibrated 3-seed ablation runner saving `results_v2/summary_v2.csv` and `results_v2/oracles_v2.csv`.
- `scripts/plot_results_v2.py` — Generates `results_v2/diagnostic_dashboard_v2.png` with oracle ceiling reference lines.
- `configs/v2_ablation.json` — Default v2 configuration (60 epochs, 3 seeds, fast on RTX 5070 Ti).

## Quickstart
```bash
python -m pip install -r requirements.txt
python scripts/run_ablation_v2.py --config configs/v2_ablation.json
python scripts/plot_results_v2.py --input results_v2/summary_v2.csv --oracles results_v2/oracles_v2.csv
```
