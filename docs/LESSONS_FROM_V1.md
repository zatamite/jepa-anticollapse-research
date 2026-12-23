# LESSONS_FROM_V1.md — What v1 Failure Taught Us

Treating v1 as a diagnostic asset gave us four concrete principles to carry into v2 and future world-model runs:

1. **Always check your measurement gauge first.**
   Instantiating train and test datasets with separate random seeds created two unrelated `(W1, W2)` observation matrices. Every model looked broken until we isolated the split.
2. **High `RankMe` can be a mirage.**
   Full-ambient `sacreg_backbone_loss` achieved `RankMe = 31.7 / 32` while stuffing `0.70–0.76 R²` of unpredictable 8D noise into the representation. Measure **both** `RankMe` and `distractor_leak_r2`.
3. **Never optimize a finite-difference Jacobian hinge directly.**
   When `action_jacobian_hinge` became active, the predictor gamed it by injecting brittle action sensitivity—crashing `idm_probe_r2` (`0.1547 → 0.0209`) and blowing up 10-step rollout MSE ~8×. Keep Jacobian sensitivity **read-only** as a diagnostic.
4. **Calibrate gates against a raw-observation oracle.**
   On the hostile `tanh` observation mapping, raw-observation Ridge only reaches `~0.87` state R² and `~0.17` IDM R². A fixed `0.90 / 0.80` linear-probe gate sets an unreachable ceiling unless anchored to the oracle.
