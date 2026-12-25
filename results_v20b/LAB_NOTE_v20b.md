# v20B — L4 Blur-Early/Sharp-Late Zero-Retrain Fix (Mac #12)

**Verdict:** PRUNED (Modest +5.1 pts, Still < L6)

Applied Mac Priority #12's `sigma=0.85, t_switch=8` smoothing to frozen `v20_L4_6L`. Lifted `L4` from `14.64 ± 10.78%` to `19.77 ± 3.05%` (`3.5x` tighter SD) — still far behind `L6_6L` (`33.44%`).
