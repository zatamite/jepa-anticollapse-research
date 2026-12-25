# v17E — Risk-Averse Same-Budget Ensemble MPPI (Push-T rot_10)

**Verdict:** KEEP (Motivated v17F rot_30)

Isolated `beta_risk` vs horizon `H` on frozen `3 x v17b_looped_2L_x4` (`5.01M` total, `43x3=129` rollouts). `ens3_sb43_b05_H8` (`72.45% / 22.24°`, median `4.63°`) beat `b00_H8` (`57.50% / 34.31°`, `+14.95 pts`) and matched `b00_H12` (`71.53% / 22.98°`) at `1.47x` faster runtime. Raw unnormalized `beta_risk` at `H=12` over-penalized contact disagreement.
