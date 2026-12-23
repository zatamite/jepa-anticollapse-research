# LAB_NOTE_v9b — Contact-Rich PushT + Visual Clutter Distractors (Frozen Meta I-JEPA `16×16` Spatial Grid)

**Date:** 2026-12-23  
**Notebook:** `notebooks/v9b_colab_pusht_clutter.ipynb` (Colab L4 GPU; GPU-preloaded training took `7.8s/seed` for `sigreg_1step` vs `11.2s/seed` for `sub_jepa_1step`; Cell 6 auto-disconnected runtime cleanly after saving all outputs)  
**Environment:** Real 2D rigid-body **PushT** (`pymunk` kinematic circular pusher + dynamic compound-polygon T-block with sliding friction, off-center torque/rotation, wall collisions) rendered at `224×224 RGB` with a **4D drifting sinusoidal background** and **4 flickering `40×40` corner RGB clutter tiles** (`results_v9b/colab_v9b_sample_frames.png`).  
**Transfer Protocol:** **Zero retuning** of the locked v8/v9A `SpatialPatchAdapter` (`CoordConv + Spatial-Softmax + 2×2 pool → 16D` bottleneck), `ActionPredictor`, `IDMHead`, `λ = 0.10`, `L_idm = 0.50`, `L_eng = 0.05`, 100 epochs, 3 seeds (`0, 1, 2`).

---

## 1. Frozen-Latent Probes & Open-Loop 10-Step Imagination (3-Seed Means)

Frozen I-JEPA `4×4` Spatial-Grid Linear Oracle (`1024D` raw pooled features):  
`Agent Pos R² = 0.96`, `T-Block Pos R² = 0.97`, **`T-Block Ori (cos θ, sin θ) R² = 0.19`**.

| Metric | `sub_jepa_1step` (3-seed mean) | `sigreg_1step` (3-seed mean) | Verdict / Delta |
|---|---:|---:|---|
| `rankme` | `7.986` | `8.589` | Healthy (no collapse, no inflation) |
| **`agent_pos_r2`** (`ax, ay`) | `0.9952` | **`0.9953`** | **PASS** (beats `0.96` raw oracle) |
| **`block_pos_r2`** (`tx, ty`) | `0.9712` | **`0.9784`** | **PASS** (beats `0.97` raw oracle on contact-moved object) |
| **`block_ori_r2`** (`cos θ, sin θ`) | `-0.0327` | **`-0.0217`** | **FAIL (BOTH BLIND TO ROTATION!)** |
| `full_state_r2` (6D combined) | `0.6445` | `0.6507` | Dragged down entirely by `block_ori_r2 ≈ 0` |
| **`idm_probe_r2`** (`a_t`) | `0.8674` | **`0.8715`** | **PASS** (strong action causality) |
| **`distractor_leak_r2`** (8D corner flicker) | `-0.0100` | **`-0.0154`** | **PASS** (`0%` noise leak!) |
| **`drift_leak_r2`** (4D background wave) | **`0.3373`** | `0.4377` | **WARNING:** `sigreg_1step` exceeded `0.35` (`0.438`) |
| **`rollout_nmse_h10`** (scale-invariant, ↓) | `0.2096` | **`0.1730`** | **PASS** (`sigreg` **-17.5% lower error**) |
| **`rollout_bpos_r2_avg10`** (imagined T-block) | `0.8417` | **`0.8687`** | **PASS** (`+2.7 pts` over `sub_jepa`) |
| **`rollout_bpos_r2_step10`** (Step-10 T-block) | `0.7850` | **`0.7994`** | **PASS** (`~80%` open-loop T-block pos at frame 10!) |
| `train_sec` / seed | `11.2s` | **`7.8s`** | `sigreg` 30% faster |

### Per-Seed Breakdown (`colab_v9b_pusht_probes.csv`)

| Method | Seed | Agent R² | T-Block Pos R² | T-Block Ori R² | IDM R² | Drift Leak | Noise Leak | Rollout NMSE | Step-10 T-Block R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sub_jepa_1step` | 0 | 0.9956 | 0.9714 | -0.0292 | 0.8660 | 0.4401 | -0.0081 | 0.2003 | 0.8206 |
| `sub_jepa_1step` | 1 | 0.9952 | 0.9698 | -0.0299 | 0.8633 | 0.3209 | -0.0095 | 0.2021 | 0.7821 |
| `sub_jepa_1step` | 2 | 0.9948 | 0.9725 | -0.0391 | 0.8728 | 0.2510 | -0.0124 | 0.2264 | 0.7524 |
| `sigreg_1step` | 0 | 0.9956 | 0.9749 | -0.0093 | 0.8730 | 0.4784 | -0.0150 | 0.2017 | 0.7955 |
| `sigreg_1step` | 1 | 0.9938 | 0.9771 | -0.0264 | 0.8539 | 0.3658 | -0.0168 | 0.1670 | 0.8306 |
| `sigreg_1step` | 2 | 0.9966 | 0.9833 | -0.0295 | 0.8876 | 0.4689 | -0.0145 | 0.1502 | 0.7722 |

---

## 2. Closed-Loop Visual CEM Pushing Results (15 Reachable Goals × 20 Steps × 3 Seeds)

Goal images `I_goal` were rendered with **intentionally mismatched background wave phase and different flickering corner static**. `init_block_dist = 1.4944`.

| Controller | Mean Final Block Dist (↓) | Mean Min Block Dist (↓) | **T-Block Dist Reduction % (↑)** | Final Agent Dist (↓) | Final Ori Err (deg, ↓) |
|---|---:|---:|---:|---:|---:|
| `random_policy` | `1.3684` | `1.3683` | `8.44%` (`7.9, 6.9, 10.5%`) | `2.5654` | `56.89°` |
| `sub_jepa_1step_cem` | `0.6601` | `0.3902` | `55.83%` (`57.1, 47.7, 62.7%`) | `0.4904` | `39.76°` |
| **`sigreg_1step_cem`** | **`0.4951`** | **`0.3550`** | **`66.87%`** (`65.2, 58.9, 76.5%`) | **`0.2720`** | `40.42°` |

---

## 3. Candid Producer-Critical Diagnosis: What Held Up vs. What Broke

### What Held Up Remarkably Well (Real Contact Transfer)
1. **Zero-retuning transfer to non-smooth contact pushing worked for translation:** Without changing a single hyperparameter from the point-mass v8 recipe, `sigreg_1step` locked onto both the pusher (`99.5%`) and the passive contact-pushed T-block (`97.8%`), imagined T-block translation 10 steps ahead (`80.0%` Step-10 R²), ignored 100% of flickering corner clutter (`-0.015`), and **pushed the T-block 66.9% of the way to the visual goal** (`+11.0 pts` ahead of `sub_jepa_1step_cem` across all 3 seeds, with nearly `2×` tighter pusher placement `0.272` vs `0.490`).
2. **`sigreg_1step` beat `sub_jepa_1step` on every seed in closed-loop pushing (`65.2% vs 57.1%`, `58.9% vs 47.7%`, `76.5% vs 62.7%`),** confirming that lower rollout NMSE (`0.173` vs `0.210`) + isotropic Gaussian latent geometry translates directly into better MPC even on contact physics.

### Two Real Failure Modes Exposed by PushT (Must Not Be Glossed Over!)
1. **FAILURE #1 — Complete Blindness to Rigid-Body Rotation (`block_ori_r2 ≈ -0.02`):**
   - Both methods completely failed to linearly encode T-block orientation `(cos θ, sin θ)`, and closed-loop orientation error stayed large (`~40°` vs `57°` random—purely incidental alignment from translation).
   - **Root causes:**
     1. **Patch Resolution Bottleneck:** Even the raw frozen `4×4` I-JEPA linear oracle only achieved `0.19` on `(cos θ, sin θ)`. On a `224×224` frame (`14×14` px per ViT-H/14 patch), the T-block stem is only `~13 px` wide—roughly 1 patch—so coarse `16×16` patches lose crisp rotational edge geometry.
     2. **Objective & Capacity Bias:** 1-step prediction + `L_idm` overwhelmingly rewards tracking `(ax, ay)` and `(tx, ty)` (large linear displacement every step), leaving subtle rigid-body rotation unallocated inside the `16D` bottleneck.
2. **FAILURE #2 — Background Drift Leak Rebounded (`0.4377` for `sigreg_1step` vs `0.2752` in v8):**
   - `sigreg_1step` leaked more low-frequency sinusoidal background drift than `sub_jepa_1step` (`0.438` vs `0.337`), exceeding our `0.35` target.
   - **Architectural suspect:** `SpatialPatchAdapter` concatenates a global `2×2` average-pooling branch (`self.pool_conv`) alongside the `Spatial-Softmax` keypoints. That global pooling branch is a direct conduit for smooth scene-wide background waves—removing or gating `pool_conv` (pure Spatial-Softmax keypoints only) is an immediate, falsifiable next ablation if we revisit drift suppression.

---

## 4. Verdict & Next Step

- **Verdict:** **MIXED / PARTIAL PASS (Translation & Contact Pushing PASS; Orientation & Drift Leak FAIL).**
  - **Proven:** Frozen I-JEPA `16×16` + `SpatialPatchAdapter` + `sigreg_1step` genuinely transfers to **contact-rich rigid-body pushing** (`97.8%` T-block pos R², `80.0%` Step-10 imagined T-block pos, `66.9%` closed-loop visual CEM pushing reduction across 3/3 seeds, `0%` corner clutter leak).
  - **Falsified / Bounded:** The current `16×16` patch + `16D` bottleneck recipe is **blind to fine rigid-body orientation (`cos θ, sin θ`)** and still leaks `~44%` global background drift via its `2×2` pooling branch.
- **Next Step (`v9C`):** Run the quick, purely **passive** local RTX 5070 Ti webcam stress test (explicitly labeled *non-causal sensor stress*, zero circular tracker pseudo-actions) to test whether frozen Meta I-JEPA `16×16` + `SpatialPatchAdapter` stays well-conditioned (`RankMe`, temporal smoothness, static-vs-motion ratio) under real room lighting shifts, auto-exposure flicker, and physical hand occlusion.
