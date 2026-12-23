# HANDOFF.md — Instructions for Antigravity Agent

## Mission
Run a strictly controlled, falsifiable ablation comparing anti-collapse objectives for action-conditioned JEPA world models on `scripts/synthetic_world.py`. Do **not** optimize hyperparameters selectively for `cjrpt`. Every method gets identical architecture, data, seeds, and step budget.

## Hard Anti-Cheating Rules
1. Never alter `synthetic_world.py` to make one loss look better.
2. Always evaluate **frozen backbone** linear/MLP probes (`IDM R²` and `State Probe R²`)—never evaluate on the projector head.
3. Log and report **failures** (e.g., if `cjrpt` overfits noise dims or fails planning regret compared to `sacreg_backbone` or `sub_jepa_gauss`).
4. Run at least 3 seeds (`0, 1, 2`) before drawing any conclusion.

## Falsification Gates (Pass/Fail)
A method **PASSES** the benchmark only if ALL of these hold across 3 seeds:
- `backbone_rankme >= 6.0` (world has true state dim 4 + distractors; below 4 is definite collapse)
- `state_probe_r2 >= 0.90` (encoder actually preserved position/velocity, not just background drift)
- `idm_probe_r2 >= 0.80` (transitions encode action causality, not action-blind smoothing)
- `rollout_mse_h10 <= 0.25` (10-step rollout stays bounded and accurate)
- `distractor_leak_r2 <= 0.35` (representation does not obsess over irrelevant high-variance background noise)

## Next Steps After First Run
1. Inspect `results/summary.csv` and `results/ablation_dashboard.png`.
2. If `cjrpt` fails **any** gate while `sacreg_backbone` or `sub_jepa_gauss` passes, identify *which* term caused it (ablate `lambda_spec`, `lambda_jac`, `lambda_lip` individually).
3. Record findings directly in `results/LAB_NOTE.md`.
