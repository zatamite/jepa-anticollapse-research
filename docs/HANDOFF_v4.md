# HANDOFF_v4.md — Instructions for Antigravity Agent

## Mission
Run a 4-hypothesis parallel matrix across 3 seeds (`0, 1, 2`) on BOTH:
1. Default hostile regime (`results_v4/`)
2. Impulse-dominated transfer regime (`results_v4_impulse/`, `dt = 0.45`)

## Hard Anti-Cheating Rules
1. Never modify `synthetic_world_v4.py` per method.
2. Evaluate all probes strictly on frozen encoder representations.
3. Keep `volume_upper_clamp` and `rank_floor_hinge` retired.
4. Report both **mean pass rate** and **worst-seed failure reason** (which gate broke on which seed).

## Falsification Gates (v4)
- `backbone_rankme` in `[4.0, 18.0]`
- `state_probe_r2 >= 0.92 * oracle_state_r2`
- `idm_probe_r2 >= max(oracle_idm_r2, 0.25)`
- `distractor_leak_r2 <= 0.18`
- `rollout_mse_h10 <= 0.20`

## Results Publishing
Upload `results_v4/*` and `results_v4_impulse/*` (including `LAB_NOTE_v4.md`) to `JEPA_AntiCollapse_Research_2026` on Google Drive.
