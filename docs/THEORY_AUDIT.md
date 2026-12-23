# THEORY_AUDIT.md — Critical Assessment of Collapse & CJ-RPT

## 1. Three Distinct Failure Modes
1. **Static Representation Collapse:** `E(o_t) = c` (constant). `RankMe -> 1`.
2. **Dimensional / Backbone Collapse:** Projector `P(E(o_t))` looks full-rank, while backbone `E(o_t)` concentrates into a narrow cone (`λ-JEPA`, `arXiv:2609.35288`).
3. **Causal / Dynamics Collapse:** `E(o_t)` has high rank (e.g., tracks irrelevant background flicker or static texture), while `P(z_t, a_t)` ignores `a_t` (`GAWM`, `arXiv:2609.03565v2`).

## 2. Why Our Synthetic Benchmark Is Hostile
`scripts/synthetic_world.py` injects:
- **True physical state (4D):** `(x, y, vx, vy)` of a damped particle driven by continuous 2D force actions `a_t`.
- **Confounded slow drift (4D):** A smooth sinusoidal camera/background drift that is *trivial to predict* (encouraging slow-feature shortcuts).
- **High-variance distractor noise (8D):** Unpredictable stochastic background clutter (penalizing pixel/reconstruction losses and exposing isotropic Gaussian penalties that waste dimensions on noise).

## 3. Honest Critique of CJ-RPT Operators
| Operator | Goal | Known Vulnerability |
|---|---|---|
| `spectral_floor_loss` (Backbone RankMe entropy) | Prevent low-rank backbone collapse | Can spread energy into distractor dimensions if entropy weight `lambda_spec` is too high. |
| `action_jacobian_hinge` | Prevent action-blind predictor | Can be gamed via high-frequency / brittle `a_t` sensitivity that does not match real `o_{t+1}`. Must always be paired with `idm_probe_r2` verification! |
| `lipschitz_rollout_clamp` | Bound multi-step expansion/contraction | Too tight clamps real dynamics; too loose allows exponential drift. |
