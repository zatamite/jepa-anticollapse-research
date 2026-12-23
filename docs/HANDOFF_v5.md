# HANDOFF_v5.md — Instructions for Antigravity Agent

## Mission
Execute the lopsided v5 2-arm ablation on default (`results_v5/`) and impulse (`results_v5_impulse/`) regimes using identical seeds (`0, 1, 2`).

## Decision Rule
- Promote `v5_core` only if it beats `v5_ctrl` on `rollout_mse_h10` AND holds `distractor_leak_r2 <= 0.10` and `idm_probe_r2 >= max(oracle_idm_r2, 0.25)` across both regimes.
- If it wins only on the default `tanh` gauge, stop tuning synthetic losses and pivot to a pixel/patch JEPA stress check.

## Publishing
Upload `results_v5/*`, `results_v5_impulse/*`, and `results_v5/LAB_NOTE_v5.md` to `JEPA_AntiCollapse_Research_2026` on Google Drive.
