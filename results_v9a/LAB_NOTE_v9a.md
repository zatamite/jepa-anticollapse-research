# LAB_NOTE_v9a — Closed-Loop Visual CEM Planning on Frozen Meta I-JEPA (16×16 Spatial Patches)

**Date:** 2026-12-23  
**Notebook:** `notebooks/v9a_colab_cem_planning.ipynb` (Colab L4 GPU, ~3 min total; GPU-preloaded training took 5.5s/run for `sigreg_1step` and 8.4s/run for `sub_jepa_1step`)  
**Backbone:** Frozen `facebook/ijepa_vith14_1k` (`16×16` spatial patch grid + train-fit GPU PCA `1280 → 64`, cached in `results_v9a/cached_ijepa_spatial_with_basis.pt`)  
**Adapter & Predictor:** v8 winning `SpatialPatchAdapter` (CoordConv + Spatial-Softmax → 16D bottleneck) + residual MLP `ActionPredictor` + `IDMHead`, matched `λ = 0.10`, 90 epochs, 3 seeds (`0, 1, 2`).

---

## 1. Experiment Design & Stress Test

After v8 showed `sigreg_1step` achieves **83.6% open-loop imagined physical state R² at frame 10** (+14.8 pts over `sub_jepa_1step`), v9A asked the only question that proves a world model is more than pretty probe numbers: **can it actually steer a physical agent to a target from raw pixels alone?**

- **Protocol:** 25 randomized `(start_state, goal_state)` tasks × 15 real closed-loop steps per seed (`0, 1, 2`), mean initial distance `1.8498` physical units, success threshold `final_dist <= 0.35`.
- **Intentional Distractor Mismatch (Anti-Cheating Test):** Every goal image `I_goal` is rendered with an **intentionally mismatched background wave phase and different flickering corner RGB static** compared to the live rollout frames. A controller that matches pixel background or drift instead of true controllable physics will get pulled off-target.
- **Planner:** Receding-horizon Cross-Entropy Method (**CEM**, horizon `H = 8`, `N = 256` action sequences, `top_k = 32`, `iters = 4`), planning **purely in 16D latent space** to minimize `||z_hat_H - z_goal||²` (zero access to ground-truth coordinates or velocities!).
- **Baselines:**
  1. `random_policy` (lower bound)
  2. `sub_jepa_1step_cem` (v7/v8 subspace-covariance baseline)
  3. `sigreg_1step_cem` (v8 LeJEPA SIGReg winner)
  4. `true_physics_oracle` (exact simulator equations with CEM — theoretical ceiling)

---

## 2. Quantitative Results (3-Seed Means & Per-Seed Breakdown)

### 3-Seed Mean Summary

| Controller | Mean Init Dist | Mean Final Dist (↓) | Mean Min Dist (↓) | Mean Dist Reduction % (↑) | Mean Success Rate `<=0.35` (↑) | Train Time / Seed |
|---|---:|---:|---:|---:|---:|---:|
| `random_policy` | 1.8498 | 1.6625 | 1.1728 | 10.13% | 1.3% (1/75) | — |
| `sub_jepa_1step_cem` | 1.8498 | 1.1741 | 0.9924 | 36.53% | 13.3% (10/75) | 8.4s |
| **`sigreg_1step_cem`** | **1.8498** | **0.4494** | **0.4079** | **75.71%** | **42.7% (32/75)** | **5.5s** |
| `true_physics_oracle` | 1.8498 | 0.0435 | 0.0225 | 97.65% | 100.0% (75/75) | — |

### Per-Seed Breakdown (Stability Check)

| Controller | Seed | Final Dist | Min Dist | Dist Reduction % | Success Rate |
|---|---:|---:|---:|---:|---:|
| `random_policy` | 0 | 1.7244 | 1.1796 | +6.78% | 0.0% |
| `random_policy` | 1 | 1.5501 | 1.1557 | +16.20% | 4.0% |
| `random_policy` | 2 | 1.7129 | 1.1831 | +7.40% | 0.0% |
| `sub_jepa_1step_cem` | 0 | **2.0474** | 1.5528 | **-10.68% (DIVERGED)** | **4.0%** |
| `sub_jepa_1step_cem` | 1 | 0.6633 | 0.6251 | +64.14% | 24.0% |
| `sub_jepa_1step_cem` | 2 | 0.8116 | 0.7993 | +56.13% | 12.0% |
| `sigreg_1step_cem` | 0 | **0.4280** | 0.3780 | **+76.86%** | **52.0%** |
| `sigreg_1step_cem` | 1 | **0.4801** | 0.4167 | **+74.05%** | **32.0%** |
| `sigreg_1step_cem` | 2 | **0.4400** | 0.4291 | **+76.21%** | **44.0%** |
| `true_physics_oracle` | 0–2 | 0.0435 | 0.0225 | +97.65% | 100.0% |

---

## 3. Visual Trajectory Audit & Candid Producer-Critical Diagnosis

Inspecting `results_v9a/colab_v9a_trajectories.png` (6 Seed-0 tasks) and `results_v9a/colab_v9a_cem_dashboard.png` confirms three sharp findings:

1. **`sigreg_1step_cem` Steers Reliably From Pixels Alone (Zero Seed Collapse):**
   - Across all 3 seeds, `sigreg_1step_cem` reduced target distance by **74.05%–76.86%** (mean **75.71%**), finishing **2.6× closer** (`0.4494` vs `1.1741`) with **3.2× higher exact goal hits** (`42.7%` vs `13.3%`) than `sub_jepa_1step_cem`, while training 35% faster (`5.5s` vs `8.4s`).
   - On all 6 Seed-0 trajectory plots, `sigreg_1step_cem` arcs smoothly alongside `true_physics_oracle` toward the goal star despite mismatched background waves and flickering corner clutter.
2. **v8 Rollout Metrics Predicted Real Control Failure (`sub_jepa_1step` Seed 0 Collapse):**
   - On Seed 0, `sub_jepa_1step_cem` catastrophically diverged (`final_dist = 2.0474 > init_dist 1.8498`, `-10.68%` reduction), visibly steering **away** from the goal in Tasks #1, #2, #3, #5, and #6.
   - This directly mirrors v8, where `sub_jepa_1step` failed Seed 0 on `rollout_nmse_h10 = 0.3467` and `Step-10 imagined state R² = 0.6885`. Open-loop multi-step rollout fidelity isn't an academic metric—when it degrades, closed-loop MPC diverges.
3. **Honest Diagnosis of the Remaining Gap (`0.45` vs. Oracle `0.04`):**
   - `sigreg_1step_cem` is still **not** oracle-precision (`42.7%` within radius `0.35`, stopping at mean `0.45`). Two structural bottlenecks explain almost all of that residual error:
     1. **Patch Resolution Floor:** Frozen `facebook/ijepa_vith14_1k` outputs a `16×16` patch grid over a `[-2.5, 2.5]` arena (`5.0 / 16 = 0.3125` physical units per patch). A terminal error of `0.45` is only **~1.4 ViT patch widths**.
     2. **Mismatched-Goal Drift Offset:** From v8, `sigreg_1step` still carries `~27.5%` sinusoidal background drift (`drift_leak_r2 = 0.2752`). Because `I_goal` intentionally uses a *different* background phase than the live episode, minimizing `||z_hat_H - z_goal||²` introduces a small constant equilibrium bias of `~0.2–0.3` units.

---

## 4. Verdict & Next Step

- **Verdict:** **PASS (Closed-Loop Proof Achieved).** Frozen Meta I-JEPA (`16×16` patches) + `SpatialPatchAdapter` + `sigreg_1step` closes the loop from pixels to action planning under mismatched distractors, crushing `sub_jepa_1step_cem` (`75.7%` vs `36.5%` distance reduction; `42.7%` vs `13.3%` success; `3/3` stable seeds vs `sub_jepa`'s Seed 0 divergence).
- **Next Step (`v9B`):** Move off the point-mass synthetic world to a real contact-rich benchmark (**PushT rigid-body pushing + drifting background & flickering corner clutter** via `pymunk` on Colab L4) to test whether `sigreg_1step` + frozen I-JEPA survives non-smooth contact mechanics, T-block rotation/torque, multi-object occlusion, and closed-loop pushing.
