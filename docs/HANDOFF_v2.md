# HANDOFF_v2.md — Instructions for Antigravity Agent

## Mission
Run the **v2 oracle-calibrated, failure-informed ablation** comparing:
- `baseline_ema` (control)
- `sub_jepa_gauss` (v1 cleanest winner)
- `sub_jepa_idm` (`sub_jepa_gauss` + explicit `L_idm`)
- `rank_floor_idm` (`rank_floor_hinge` capped at target rank 8.0 + explicit `L_idm` + one-sided rollout upper clamp)
- `vicreg_projector` (projector-only control)

## Hard Anti-Cheating Rules
1. Never alter `scripts/synthetic_world_v2.py` to favor one objective.
2. Train and test splits MUST share the exact same `(W1, W2)` matrices per seed (already enforced in `make_shared_world_splits`).
3. Evaluate **all** probes (`state_probe_r2`, `idm_probe_r2`, `drift_leak_r2`, `distractor_leak_r2`) strictly on the **frozen backbone** `encoder(obs)`.
4. Report the raw-observation Ridge oracle baseline alongside every method.
5. Never promote `action_jacobian_hinge` back into a training loss—it stays read-only (`action_jac_diag`).

## Oracle-Calibrated Falsification Gates (v2)
A method **PASSES** a seed only if ALL hold:
- `backbone_rankme >= 5.0` AND `backbone_rankme <= 18.0` (prevents both collapse AND full-ambient noise inflation)
- `state_probe_r2 >= 0.92 * oracle_state_r2` (recovers at least 92% of the raw-obs linear ceiling)
- `idm_probe_r2 >= max(oracle_idm_r2, 0.25)` (beats the raw-obs IDM ceiling instead of memorizing drift)
- `distractor_leak_r2 <= 0.20` (strictly tighter noise rejection than v1's 0.35)
- `rollout_mse_h10 <= 0.20` (bounded multi-step rollout)

## Results Publishing
- Save `results_v2/summary_v2.csv`, `results_v2/oracles_v2.csv`, `results_v2/diagnostic_dashboard_v2.png`, and `results_v2/LAB_NOTE_v2.md`.
- Upload all four artifacts to the `JEPA_AntiCollapse_Research_2026` Google Drive folder and add the concise verdict to the `JEPA Anti-Collapse Research & World Models` notebook.
