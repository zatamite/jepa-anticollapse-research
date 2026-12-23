# HANDOFF_v3.md — Instructions for Antigravity Agent

## Mission
Test whether explicit subspace factorization $z = [z_{\text{ctrl}}, z_{\text{bg}}]$ separates controllable physics from predictable slow background drift on `scripts/synthetic_world_v2.py` (exact same shared `(W1, W2)` splits as v2).

## Hard Anti-Cheating Rules
1. Never alter `scripts/synthetic_world_v2.py`.
2. Evaluate `z_ctrl` probes strictly on the **frozen** `z_ctrl` slice (never on concatenated `[z_ctrl, z_bg]` when scoring control quality!).
3. Report **both** `ctrl_drift_leak_r2` (want LOW) and `bg_drift_r2` (diagnostic: want HIGH, proving drift actually moved into `z_bg` instead of disappearing into noise).
4. Run all 3 seeds (`0, 1, 2`) with identical step budget and optimizer.

## Falsification Gates (v3 — Evaluated on `z_ctrl`)
A factored method **PASSES** a seed only if ALL hold:
- `ctrl_rankme` in `[3.5, 12.0]` (true controllable state is 4D; prevents both collapse and noise inflation)
- `ctrl_state_r2 >= 0.90 * oracle_state_r2`
- `ctrl_idm_r2 >= max(oracle_idm_r2, 0.25)`
- `ctrl_distractor_leak_r2 <= 0.18`
- `ctrl_drift_leak_r2 <= 0.45` (v2 unfactored baseline was `~0.90`!)
- `ctrl_rollout_mse_h10 <= 0.20`

## Results Publishing
- Save `results_v3/summary_v3.csv`, `results_v3/oracles_v3.csv`, `results_v3/diagnostic_dashboard_v3.png`, and `results_v3/LAB_NOTE_v3.md`.
- Upload all artifacts to `JEPA_AntiCollapse_Research_2026` on Google Drive and note the pass/fail verdict in your notebook.
