# From Collapse to Contact Torque: A Falsification-First Empirical Study of Action-Conditioned Visual JEPA World Models Under Distractors (`v1–v14`)

**Date:** December 2026  
**DOI:** `https://doi.org/10.5281/zenodo.25582815`  
**Repository:** `https://github.com/zatamite/jepa-anticollapse-research`  
**Compute:** Local NVIDIA RTX 5070 Ti Laptop GPU (`12 GB VRAM`) + Google Colab L4 / A100 GPUs  
**Experimental Discipline:** 17 sequential, pre-registered falsification experiments (`v1–v14`), evaluated across 3 random seeds (`0, 1, 2`) on frozen representations with explicit anti-cheating controls (`raw-obs oracles`, `static-copy baselines`, and `mismatched-clutter closed-loop CEM`).

---

## Abstract

Joint-Embedding Predictive Architectures (JEPAs) promise fast, pixel-free imagination for visual planning, yet suffer from three persistent failure modes under realistic distractors: **(1) representational collapse or noise inflation**, **(2) background-drift contamination**, and **(3) erasure of low-area physical degrees of freedom such as rigid-body rotation**. Through a strictly controlled, falsification-first ablation ladder spanning 17 experiments (`v1–v14`)—moving from synthetic vector worlds to pixel-rendered physics, rigid-body contact pushing (**PushT** via `pymunk` overlaid with 4D drifting sinusoidal backgrounds and 4 flickering neon corner clutter tiles), and a local live-webcam sensor stress test—we document what fails, why it fails, and what survives across seeds:

1. **In compact `16D` learned adapters (`v1–v9C`),** removing global average pooling (`PureSoftmaxAdapter` + `LeJEPA SIGReg` + explicit inverse-dynamics supervision `L_idm`) slashes background drift leak by **6.1×** (`0.465 → 0.076` R²; down from `0.902` in vector JEPA), eliminates corner clutter (`0%` leak), steers point-mass closed-loop visual CEM `75.7%` closer to mismatched-clutter goals (`3.2×` higher success than covariance regularization), and cuts real-webcam auto-exposure jitter `3.45×` at `~125 FPS` on an RTX 5070 Ti.
2. **The JEPA "Lazy Dynamics Shortcut" (`v10–v11`):** Even when frozen visual backbones (`I-JEPA 16×16`: `0.970 R²`, `5.6°`; `DINOv2 16×16 / 24×24`: `0.994 R²`, `2.2°–2.5°`) clearly resolve rigid-body T-block orientation `(cos θ, sin θ)`, **every** unsupervised `16D` bottleneck objective (`PureSoftmax`, 2nd spatial moments, keypoint repulsion, local features, and raw/high-pass next-frame patch decoding) actively erases rotation (`R² ≈ 0.00`, `~80°` error) because `< 1.5%`-area contact torque is drowned out by `75%`-area background dynamics and unnecessary for `L_idm`.
3. **Zero-Supervision Counterfactual Action-Controllability (`CF-Mask` & `CF-Train`, `v12–v14`):** Dropping the `16D` bottleneck in favor of an Action-Conditioned Spatial Patch Transformer (`AdaLN-ViT`) over frozen `DINOv2` patches preserves native rotation visibility, while computing **unsupervised Counterfactual Action-Controllability**
   $$M(F)_{h,w} = \operatorname{Var}_{a \in \mathcal{A}}\!\Big[P_{\text{spatial}}(F, a)_{h,w}\Big]$$
   automatically segments the controllable pusher and T-block (`85.0%` mask concentration; `~0.0` black on all 4 neon clutter corners and the drifting background). Using `M(F)` at planning time (**`CF-Masked CEM`**) boosts closed-loop PushT pushing **+23.0 percentage points over standard DINO-WM** (`60.4% → 83.4%`, `0.100` min distance—sub-half-patch precision). Feeding `1 + 12 · sg(M_union)` back into training (**`CF-Train`**) at `24×24` (`336px`) resolution shatters the open-loop rigid-body rotation wall on **9/9 runs**, reaching **`98.0%` Step-5 (`5.21°` MAE, `96.5%` Δθ correlation)** and **`90.1%` Step-10 (`13.41°` MAE, `89.5%` Δθ correlation)** vs. `25.96° / 47.76°` for the static-copy anti-cheating baseline.

![Master Summary Figure (v1-v14)](results/master_paper_figure.png)

---

## 1. Methodology & Hard Anti-Cheating Rules

To prevent self-deception—the most common failure mode in self-supervised world-model research—every experiment in `v1–v14` obeyed five strict rules:

1. **Frozen-Encoder Evaluation Only:** State, orientation, IDM, drift, and noise probes are fit strictly on frozen representations (never on projector heads or un-frozen encoders) and evaluated on held-out test episodes.
2. **Scale-Invariant Rollout Metrics:** Beginning in v8, raw latent MSE (which can be gamed by shrinking embedding variance) was replaced by **variance-normalized Rollout NMSE** and **Open-Loop Imagined Physical State R²** (decoding physical coordinates/angles from 10-step rolled-out latents).
3. **Anti-Copy Rotation Control (`static_copy_baseline`):** On PushT, predicting zero change (`F_hat(h) = F(0)`) yields non-zero `R²` (`0.766` at `h=5`, `0.402` at `h=10`). A world model is credited with learning contact torque **only** if it beats `static_copy_baseline` on episodes where the T-block rotates `> 15°` AND achieves high positive Pearson correlation between imagined spin `Δθ_hat` and true spin `Δθ`.
4. **Mismatched-Clutter Closed-Loop CEM:** Every closed-loop visual planning goal image `I_goal` is rendered with an **intentionally mismatched background wave phase and different random corner clutter**, preventing pixel/background matching shortcuts.
5. **3-Seed Reporting & Candid Failure Logging:** Every major ablation runs across seeds `0, 1, 2`. Failed hypotheses are documented rather than quietly pruned.

---

## 2. Complete 17-Experiment Falsification Ledger (`v1–v14`)

| Ver. | Domain / Backbone | Core Hypothesis Tested | Key Quantitative Outcome (3-Seed Means) | Verdict |
|---|---|---|---|---|
| **v1** | 32D Synthetic Vector | `cjrpt` vs. `sacreg_backbone` vs. `sub_jepa_gauss` | `cjrpt` hinges dead at default; active `action_jacobian_hinge` triggers Jacobian gaming; caught `W1/W2` split bug. | **Falsified** |
| **v2** | Shared-`(W1,W2)` Vector | Oracle-calibrated `sub_jepa_idm` vs. `rank_floor_idm` | `sub_jepa_idm` passed 2/3 (beating IDM oracle `+57.5%`), but absorbed **`0.902` background drift**. `rank_floor` failed 0/3. | **Partial Pass** |
| **v3** | Shared Vector | Factored subspace `z=[z_ctrl, z_bg]` + `L_ortho` | `factored_ortho` failed 0/3 (*1-step autonomous predictability trap*: `z_bg` steals `s_t` at `0.85`). 16D bottleneck cut noise 6× (`0.0285`). | **Falsified** |
| **v4** | Vector (Default + Impulse) | `16D` bottleneck (`m=4`) vs. `counterfactual_delta` | `bottleneck_sub_jepa_idm` won cross-regime (`5/6`, noise `0.0215`/`0.0056`); `counterfactual_delta` failed (`3/6`). | **Pass (Vector)** |
| **v5** | Vector (Default + Impulse) | Live `H=4` unrolling (`v5_core`) vs. 1-step (`v5_ctrl`) | Live unroll won default (`3/3`), failed impulse (`2/3`). Triggered pivot to real visual pixels. | **Mixed** |
| **v6** | Pixels + Frozen `I-JEPA` | Detached unroll + scratch pixel ViT/CNN + mean-pooled `I-JEPA` | Detached unroll fixed vector impulse (`-40%` MSE). Scratch pixel ViT/CNN & **mean-pooled `I-JEPA` (`1280D`) collapsed (`State -0.27`, `IDM 0.007`)**. | **Falsified (MeanPool)** |
| **v7** | Pixels + `I-JEPA 16×16` | Preserve `16×16` spatial patches + `CoordConv/Spatial-Softmax` | **Breakthrough:** Vaulted frozen `I-JEPA` from `State -0.27 → 0.886`, `IDM -0.01 → 0.641`, `0%` noise leak, drift `0.17–0.23`. | **Breakthrough** |
| **v8** | Pixels + `I-JEPA 16×16` | 2×2 Factorial: `{sub_jepa, sigreg} × {1step, detached_unroll}` | **`sigreg_1step` passed 3/3 (100%):** `State 0.905`, `IDM 0.667`, `0%` noise, **Step-10 imagined state `0.836` (+14.8 pts vs. `sub_jepa`)**. | **3/3 PASS** |
| **v9A** | Pixels + `I-JEPA 16×16` | Closed-loop visual CEM (25 mismatched-clutter goals) | **`sigreg_1step_cem` achieved `75.7%` dist reduction (`42.7%` exact hits, 3/3 stable)** vs. `sub_jepa_1step_cem` (`36.5%`, Seed 0 diverged!). | **PASS** |
| **v9B** | Contact PushT + Clutter | Zero-retuning transfer to rigid-body `pymunk` PushT | `sigreg_1step_cem` pushed T-block **`66.9%`** (3/3 over `sub_jepa` `55.8%`, random `8.4%`), `97.8%` pos R², `0%` corner clutter—**but `0%` rotation & `0.438` drift!** | **Partial Pass** |
| **v9B-2** | Contact PushT + Clutter | Delete `2×2` global `pool_conv` (`PureSoftmaxAdapter`) + 2nd moments | **Drift Problem Solved:** `drift_leak` dropped **6.1× (`0.465 → 0.076`!)**, rollout NMSE dropped **23–31%**, CEM rose to `68.4%`. Rotation still `~0`. | **Breakthrough (Drift)** |
| **v9C** | Live RTX 5070 Ti Webcam | Pure passive non-causal sensor stress (flicker, motion, occlusion) | **`~125 FPS`** local ViT-H/14, **`2.69×` Motion/Flicker SNR (`4.86` vs `1.81`)**. Without actions on 180 frames, `RankMe` collapsed to `2.91` (`NMSE 3.33`). | **Mixed (Boundary)** |
| **v10** | PushT (`I-JEPA` vs `DINOv2`) | Full-res backbone audit (`16×16` vs `24×24`) + diverse keypoints | **Lazy Dynamics Shortcut Exposed:** Frozen `I-JEPA 16×16` (`0.970`, `5.6°`) & `DINOv2 16×16/24×24` (`0.994`, `2.2°`) **see rotation**, yet unsupervised `16D` erases it! | **Diagnostic Key** |
| **v11** | PushT (`I-JEPA` & `DINOv2`) | Frozen next-frame raw & `5×5` high-pass patch decoder from `16D` | **Clean Falsification:** `0/3` decoder arms unlocked rotation (`~87°` error), blew up drift `6.5–8.2×` (`0.49–0.62`), and degraded CEM (`69.5% → 55.8%`). | **Falsified** |
| **v12** | PushT Spatial Patch WM | Drop `16D` bottleneck (`P_spatial` Conv) + **CF Action-Mask `M(F)`** | **Breakthrough:** `M(F)` achieved **`85%` foreground focus** (`0.0` clutter/bg); **`dinov2_16x16_cf_masked_cem` hit `79.4%` (+19.0 pts vs std DINO-WM `60.4%`)**, `91.8%` Step-10 pos. Rotation still blurred at `h=10` (`-0.18`). | **Breakthrough (CF-Mask)** |
| **v13** | PushT `600` eps (`DINOv2`) | Data (`150→600`) × Arch (`Conv→4L ViT`) × Loss (`MSE` vs `L1+Cos H5`) | **`vit600_mse_cf1` hit `82.25%` CEM (`0.116` min dist)**, `94.4%` Step-10 pos, doubled `bori_h5` (`0.26 → 0.53`), flipped `Δθ` corr positive (`+0.12..+0.19`)—still below static copy (`25.7°`). | **Strong Progress** |
| **v14** | PushT `1,200` eps (A100) | 6-layer `AdaLN-ViT` + **Self-Bootstrapped `CF-Train`** + **`24×24` DINOv2** | **Rotation Wall Shattered (9/9 PASS):** `vit24_1200_cf_train` hit **`98.0%` Step-5 (`5.21°`, `96.5%` Δθ corr)**, **`90.1%` Step-10 (`13.41°`, `89.5%` Δθ corr)**, **`97.4%` Step-10 pos**, and **`83.39%` CEM (`0.100` min dist)**! | **DECISIVE PASS** |

---

## 3. Deep Dive: The Three Core Scientific Findings

### Finding 1 — Architectural Drift Immunity in Compact `16D` World Models (`v9B-2`)
For ten consecutive iterations (`v2–v9B`), slow predictable sinusoidal background waves leaked into learned world-model latents (`0.902` in vector worlds; `0.465` in PushT). In `v9B-2`, isolating and deleting the single `2×2` global average-pooling branch (`pool_conv`) from `SpatialPatchAdapter`—leaving **pure `Spatial-Softmax` `(x_k, y_k)` keypoints only (`PureSoftmaxAdapter`)**—produced an immediate, zero-trade-off **6.1× drop in background drift leak**:

| PushT `16D` Adapter (`sigreg_1step`, 3-Seed Means) | `drift_leak_r2` (↓) | `distractor_leak_r2` (↓) | `block_pos_r2` (↑) | `rollout_nmse_h10` (↓) | Step-10 T-Block R² (↑) | Closed-Loop CEM % (↑) |
|---|---:|---:|---:|---:|---:|---:|
| `with_pool_baseline` (`24` kp + `2×2` global pool) | `0.4646` | `-0.0119` | `0.9807` | `0.1766` | `0.7833` | `65.43%` |
| **`pure_softmax_no_pool` (`32` kp, ZERO global pool)** | **`0.0756`** | **`-0.0084`** | `0.9794` | `0.1363` (**-22.8%**) | `0.8025` | **`68.37%`** |
| `pure_softmax_moments` (1st + 2nd spatial moments) | `0.1021` | `-0.0113` | `0.9777` | **`0.1223`** (**-30.7%**) | **`0.8174`** | **`68.36%`** |

On live RTX 5070 Ti webcam footage (`v9C`), `PureSoftmaxAdapter` similarly damped real camera auto-exposure flicker by **3.45×** (`static_step_delta`: `0.1306 → 0.0378`) and increased Motion-to-Flicker SNR by **2.69×** (`1.808 → 4.864`).

### Finding 2 — The JEPA "Lazy Dynamics Shortcut" (`v10–v11`)
In `v10`, full-resolution supervised spatial probing proved that **frozen backbones were never blind to rigid-body rotation**: `I-JEPA 16×16` read T-block angle to `5.63°` (`0.9697 R²`), `DINOv2 16×16` to `2.47°` (`0.9939 R²`), and `DINOv2 24×24` to `2.22°` (`0.9935 R²`). Yet **every** unsupervised `16D` bottleneck model (`v9B`, `v9B-2`, `v10`, `v11`) scored `R² ≈ 0.00` (`~80°` MAE) on rotation.

Why? Two compounding mechanisms:
1. **Self-Referential Erasure:** Under `||P(z_t, a_t) - sg(z_{t+1})||² + L_idm`, `L_idm` only depends on pusher motion `(ax, ay)`. Erasing hard-to-predict discontinuous contact torque `dθ/dt` from `z` lowers self-referential prediction error for free.
2. **The Spatial-Area Variance Trap (`v11`):** Attaching a dense decoder (`Dec(z_hat) -> F_{t+1}`, raw or `5×5` high-pass) to force visual grounding fails because `~75%` of the `16×16` grid is drifting background while rotating the T-block changes `< 1.5%` of patch variance—causing `drift_leak_r2` to explode `6.5–8.2×` (`0.076 → 0.49–0.62`) without recovering rotation.

### Finding 3 — Self-Bootstrapped Counterfactual Action-Controllability (`CF-Mask` & `CF-Train`, `v12–v14`)
Eliminating the `16D` bottleneck—training a 6-layer Action-Conditioned Spatial Patch Transformer (`AdaLN-ViT`) directly on frozen `DINOv2` patch tokens—preserves native `2.2°–2.5°` rotation geometry. To prevent drifting backgrounds from corrupting both **training gradients** and **mismatched-clutter CEM planning** without any external segmenter (SAM) or labels, we compute the predictor's own counterfactual action variance across probe actions $\mathcal{A}$:
$$M(F)_{h,w} = \frac{\operatorname{Var}_{a \in \mathcal{A}}\!\big[P_{\text{spatial}}(F, a)_{h,w}\big]}{\max_{h',w'}\operatorname{Var}_{a \in \mathcal{A}}\!\big[P_{\text{spatial}}(F, a)_{h',w'}\big]}$$

- **Zero-Supervision Segmentation (`v12`):** `M(F)` concentrates **85.0%** of its sensitivity onto the pusher and T-block while assigning `~0.0` (solid black) to all 4 flickering corner tiles and the drifting background (`results_v12/colab_v12_counterfactual_masks.png`).
- **Self-Bootstrapped `CF-Train` (`v14`):** After an 8-epoch warmup, weighting the training rollout loss by $w = 1 + 12 \cdot \operatorname{sg}(\max(M(F_0), M(F_H)))$ (normalized to mean `1.0`) redirects `~75%` of the ViT's gradient capacity onto controllable contact dynamics while keeping background patches anchored on-manifold.

#### Controlled A100 Scaling & `CF-Train` Ablation (`v14`, 120 Held-Out PushT Episodes, 3-Seed Means)

| Arm (`1,200` Contact Eps, 6L `AdaLN-ViT`) | `bpos_h5` / `bpos_h10` | **`bori_h5`** | **`bori_h10`** | **`rot_mae_h5`** (`>15°` eps, ↓) | **`rot_mae_h10`** (↓) | **`Δθ corr h5`** (↑) | **`Δθ corr h10`** (↑) | Std CEM % (↑) | Min Dist (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *`static_copy_baseline`* | *`0.69` / `0.33`* | *`0.766`* | *`0.402`* | *`25.96°`* | *`47.76°`* | *`0.000`* | *`0.000`* | — | — |
| `vit16_1200_uniform` (`16×16`, uniform MSE) | `0.9907` / `0.9688` | `0.9258` | `0.7790` | `10.79°` | `20.38°` | `0.7196` | `0.7910` | `82.90%` | `0.1454` |
| **`vit16_1200_cf_train`** (`16×16` + **`CF-Train`**) | `0.9904` / `0.9701` | `0.9411` | `0.8201` | `9.09°` | `18.14°` | `0.8215` | `0.8081` | `79.54%` | `0.1358` |
| **`vit24_1200_cf_train`** (`24×24` + **`CF-Train`**) | **`0.9920` / `0.9739`** | **`0.9795`** | **`0.9006`** | **`5.21°`** | **`13.41°`** | **`0.9651`** | **`0.8949`** | **`83.39%`** | **`0.1004`** |

---

## 4. Honest Limitations & Explicit Boundaries (Do Not Overclaim)

Scientific credibility depends on stating clearly where these findings **stop**:

1. **Frozen Pretrained Backbone Reliance:** Like DINO-WM and V-JEPA 2-AC, our `v12–v14` spatial world model avoids encoder collapse by keeping pretrained `DINOv2` frozen; this does not solve from-scratch end-to-end visual JEPA pretraining.
2. **Fixed-Camera Assumption for Naive `M(F)`:** Action-variance controllability `Var_a[P(F, a)]` isolates objects cleanly under a stationary camera (tabletop manipulation, fixed industrial cameras). On a **moving egocentric camera** (drones, vehicles), steering moves the entire background, requiring ego-motion compensation before computing `M(F)`.
3. **Planner Horizon Bottleneck on Multi-Phase Reorientation (`v14`):** Although `vit24_1200_cf_train` imagines rigid-body spin to **`5.21°`** (`98.0%` R²), our greedy 6-step Gaussian CEM planner (`n_samples = 96`) only achieved `4–19%` final orientation reduction on `rotation_stress_10` (passing through `13.4°` mid-episode on `standard_15` before over-pushing). Executing non-greedy "back up and orbit around the T-stem" maneuvers requires longer-horizon planning (`H = 12–15` MPPI/waypoint search) or a distilled policy.
4. **Action-Free Small-Video Collapse (`v9C`):** On tiny real-webcam clips (180 frames) with `L_idm` removed, even `PureSoftmax + SIGReg` compressed down to `RankMe = 2.91` and failed post-occlusion cosine recovery (`-0.117`).
5. **Synthetic Distractors & Single Contact Domain:** PushT uses deterministic 2D rigid-body physics with synthetic sinusoidal waves and corner tiles. Verifying `CF-Train` + `CF-Masked CEM` under **real natural-video background clutter** and a second physical domain (e.g., **MuJoCo DMControl**) is the primary next step.
6. **`CF-Train` Wall-Clock Optimization:** Recomputing `M(F)` on every minibatch in `v14` added `~3.7×` training overhead (`592s` vs `162s`); caching `M(F)` per episode and refreshing every 5 epochs is an immediate engineering optimization for future runs.

---

## 5. Reproducibility & Artifact Index

All code, configs, AST-validated Colab notebooks, raw per-seed CSVs, plots, and lab notes (`v1–v14`) are versioned in this repository:

- **Master Consolidated Log (`v1–v14`, 17 notes):** `results/JEPA_MASTER_LAB_LOG.md`
- **Master Summary Figure:** `results/master_paper_figure.png` (generated via `scripts/plot_master_paper_figure.py`)
- **Key Self-Contained Colab Notebooks:**
  - `notebooks/v8_colab_factorial_spatial_ijepa.ipynb` — 2×2 `SIGReg` vs. `sub_jepa` factorial (`3/3` pass)
  - `notebooks/v9a_colab_cem_planning.ipynb` — Closed-loop point-mass visual CEM (`75.7%` vs `36.5%`)
  - `notebooks/v9b2_colab_pusht_ablation.ipynb` — Deleting `pool_conv` (`0.465 → 0.076` drift)
  - `notebooks/v10_colab_pusht_rotation.ipynb` — Exposing the Lazy Dynamics Shortcut
  - `notebooks/v12_colab_spatial_patch_wm.ipynb` — Spatial Patch WM + Counterfactual Action-Mask `M(F)` (`79.4%` vs `60.4%` DINO-WM)
  - `notebooks/v14_colab_a100_cf_train.ipynb` — A100 Self-Bootstrapped `CF-Train` + `24×24` DINOv2 (`98.0%` / `5.2°` torque, `83.4%` CEM)
- **Local RTX 5070 Ti Live Webcam Stress Test:** `scripts/run_v9c_webcam_stress.py` (raw clips gitignored locally for privacy)
