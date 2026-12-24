# From Collapse to Contact Torque and Closed-Loop Reorientation: A Falsification-First Empirical Study of Action-Conditioned Visual JEPA World Models Under Distractors (`v1–v16`, Release `v2.0.0`)

**Author:** Zatam (`zatamite`) — Independent Research  
**Date:** December 23, 2026  
**DOI (Zenodo Concept Record):** [https://doi.org/10.5281/zenodo.25582815](https://doi.org/10.5281/zenodo.25582815)  
**Repository & Raw 3-Seed Artifacts:** [https://github.com/zatamite/jepa-anticollapse-research](https://github.com/zatamite/jepa-anticollapse-research)  
**Formatted PDF Paper (`v2.0.0`):** [`paper/JEPA_Distractor_WorldModels_v2.pdf`](paper/JEPA_Distractor_WorldModels_v2.pdf)  
**Consolidated Raw Chronological Log (`v1–v16`):** [`results/JEPA_MASTER_LAB_LOG.md`](results/JEPA_MASTER_LAB_LOG.md)

---

## Abstract

Joint-Embedding Predictive Architectures (JEPAs) promise fast, pixel-free imagination for visual planning, yet struggle under realistic visual distractors with four recurring failure modes: **(1)** representational collapse or noise inflation, **(2)** background-drift and real-video contamination, **(3)** erasure of low-area physical degrees of freedom such as rigid-body rotation, and **(4)** myopic planner failure on non-convex reorientation maneuvers.

Through **20 sequential, pre-registered falsification experiments (`v1–v16`, 3 random seeds each)** spanning synthetic vector physics, pixel-rendered point-mass control, contact-rich rigid-body pushing (**PushT** via `pymunk` under synthetic waves, flickering neon clutter, **unseen panning real `frgfm/imagenette` photos, and spinning same-color orange decoy blocks**), and a local RTX 5070 Ti live-webcam stress test, we isolate five concrete empirical findings:

1. **Architectural Drift Immunity (`v9B-2`):** In compact `16D` learned adapters (`SpatialPatchAdapter` + `LeJEPA SIGReg` + explicit `L_idm`), deleting a single `2×2` global average-pooling branch (`PureSoftmaxAdapter`) slashes background drift leak by **`6.1×`** (`0.4646 → 0.0756` R²; down from `0.902` in vector JEPA), eliminates corner clutter (`0%`), and boosts closed-loop point-mass visual CEM to **`75.7%`** (`3.2×` higher exact goal hits than covariance regularization, 3/3 stable).
2. **The JEPA "Lazy Dynamics Shortcut" (`v10–v11`):** Although frozen `I-JEPA 16×16` (`0.970` R², `5.63°`) and `DINOv2 16×16/24×24` (`0.994` R², `2.22°–2.47°`) cleanly encode T-block orientation `(cos θ, sin θ)`, every unsupervised `16D` bottleneck erases rotation (`R² ≈ 0.00`, `~80°` MAE) because `<1.5%`-area contact torque loses capacity to `75%`-area background dynamics; dense pixel/high-pass decoders (`v11`) fail `0/3` and explode drift `6.5–8.2×`.
3. **Zero-Supervision Counterfactual Action-Controllability (`v12–v14`):** Dropping the `16D` bottleneck for a 6-layer `AdaLN-ViT` over frozen `DINOv2` patch grids and probing **$M(F) = \operatorname{Var}_{a}[P_{\text{spatial}}(F, a)]$** automatically segments the controllable pusher and T-block (`85%` concentration, `~0.0` on clutter/waves). Bootstrapping `w = 1.0 + 12.0 · sg(M_union)` back into training (**`CF-Train`**) at `24×24` (`336px`) resolution shatters open-loop rigid-body rotation on **9/9 runs**, achieving **`98.0%` Step-5 (`5.21°` MAE, `96.5%` Δθ corr)** and **`90.1%` Step-10 (`13.41°` MAE, `89.5%` Δθ corr)** versus `25.96° / 47.76°` for `static_copy_baseline`. Using 8-epoch cached masks (`v15B`, `v16`) cuts `CF-Train` wall-clock overhead from `3.7×` down to **`1.294×`** (`2.84×` faster) while preserving `5.52°` Step-5 rotation accuracy.
4. **Adversarial Real-Video + Same-Color Decoy Immunity & Two Hidden Diagnostic Laws (`v15`, `v15B`):** Under unseen panning natural photos (`400` train / `60` unseen val) plus **2 spinning, same-color orange decoy blocks**, switching from 1-frame `DINOv2` Layer 12 (`v15`) to **2-frame velocity context `(F_{t-1}, F_t)` + intermediate `DINOv2` Layer 6 + `PCA-128`** (`v15B`) achieves **`0.0416` decoy-to-controllable ratio (`24×` suppression of identical-color moving decoys; `67×` suppression of real photos!)** and beats standard DINO-WM by **`+23.60 percentage points`** in closed-loop CEM (**`58.05%` vs `34.45%`, 3/3 PASS**) at `1.00×` training cost. Stage-0 probing directly exposes **DINOv2 Layer-12 global context bleed** (`L2/L4 = 0.76–0.78` cross-photo invariance vs. `L10 = 0.60`), while our ablation uncovers **Background-Floor Starvation**: lowering `CF-Train`'s off-object weight floor from `1.0` to `0.15` improves open-loop real-video rotation (`18.1°` vs `25.5°`, beating `static_copy` 3/3 across `h=1..10`) *yet* degrades closed-loop CEM (`39.6%` vs `58.1%`) by letting empty goal-location patches drift out of calibration.
5. **Closed-Loop Non-Convex Reorientation Unlocked (`v16`):** Holding the frozen `5.5°` world model 100% identical (zero state supervision) and replacing greedy `H = 6` CEM with **`H = 12` Terminal-Weighted Correlated MPPI** (`0` cost on steps `h = 1..6` + smooth action-space orbital arcs) **passes all pre-registered gates on 3/3 seeds**: `rotation_stress_10` orientation reduction jumps from `20.90% → 57.10%` (**`+36.20 pts`**) and final angle error drops nearly in half (`63.86° → 34.64°`, visually orbiting and locking individual tasks to **`3°–7°`**!) while raising `rotation_stress_10` translation reduction from `67.7% → 83.0%` and holding `standard_15` at `83.20%`. Warm-starting `H = 12` MPPI with a differentiable imagination-trained goal policy (`imagination_policy_mppi`) sets a new all-time `standard_15` record (**`88.73%` dist reduction, `30.43°` final angle**; Seed 1 = `92.0% / 20.1°`).

![Master Summary Figure v2.0.0 (v1-v16)](results/master_paper_figure.png)

---

## 1. Methodology & Hard Anti-Cheating Discipline

Self-supervised world models are easily fooled by latent-scale shrinkage, background-matching shortcuts, and static-copy inertia. Every experiment across `v1–v16` enforced five strict anti-cheating rules:

1. **Frozen-Encoder Probing Only:** State, orientation, IDM, drift, decoy, and noise probes are fit strictly on frozen representations and scored on held-out test episodes—never on projector heads.
2. **Scale-Invariant Rollout Scoring:** Starting in `v8`, raw latent MSE was replaced by variance-normalized Rollout NMSE and open-loop imagined physical state R² (decoding true physical pose from 10-step rolled-out latents).
3. **Static-Copy Anti-Cheating Control:** Copying `F(0)` on PushT still yields `0.71–0.77` R² (`25.9°–27.2°` MAE) at `h = 5` and `0.36–0.40` R² (`46.2°–47.8°`) at `h = 10`. Models are credited with learning torque only when beating `static_copy_baseline` on episodes rotating `>15°` with positive Pearson correlation between imagined $\Delta\hat{\theta}$ and true $\Delta\theta$.
4. **Mismatched-Clutter / Unseen-Photo Closed-Loop Control:** Every goal image `I_goal` is rendered with an intentionally mismatched background wave phase + corner static (`v9A–v14`, `v16`) or a **completely different unseen validation real photo + different spinning same-color decoys** (`v15`, `v15B`).
5. **Pre-Registered Gates & Candid Failure Logging:** All ablations run across 3 seeds (`0, 1, 2`); failed gates (e.g., `v1`, `v3`, `v11`, `v15`, `v15B` `dth_corr_h5 = 0.555 < 0.80`, and `v15B` `w_floor = 0.15` CEM regression) are reported plainly without moving goalposts.

---

## 2. Complete 20-Experiment Falsification Ledger (`v1–v16`)

| Ver. | Domain / Backbone | Hypothesis Tested | Key 3-Seed Empirical Outcome | Verdict |
|---|---|---|---|---|
| **v1** | 32D Vector | `cjrpt` vs `sacreg` vs `sub_jepa` | `cjrpt` hinges dead; active Jacobian hinge caused gaming; caught `W1/W2` split bug. | Falsified |
| **v2** | Shared Vector | Oracle-calibrated `sub_jepa_idm` vs `rank_floor` | `sub_jepa_idm` 2/3 pass (IDM +57.5% vs oracle), but **`0.902` drift leak**. `rank_floor` 0/3. | Partial |
| **v3** | Shared Vector | Factored `z=[z_ctrl, z_bg]` + `L_ortho` | `factored_ortho` 0/3 (*1-step predictability trap*: `z_bg` stole state at `0.85`). 16D cut noise 6×. | Falsified |
| **v4–v5** | Vector (2 Regimes) | 16D bottleneck vs `counterfactual_delta` & live unroll | 16D `sub_jepa_idm` won cross-regime (5/6); live `H=4` unroll hurt impulse → pivot to pixels. | Mixed |
| **v6** | Pixels + `I-JEPA` | Detached unroll; scratch ViT/CNN; mean-pool `I-JEPA` | Detached unroll fixed vector impulse (-40% MSE). Scratch ViT & mean-pool `I-JEPA` collapsed (`-0.27`). | Falsified |
| **v7–v8** | Pixels + `I-JEPA 16×16` | Spatial patch grid + `Spatial-Softmax`; 2×2 `SIGReg` | **Breakthrough:** `sigreg_1step` **3/3 pass**: State `0.905`, IDM `0.667`, `0%` noise, Step-10 R² **`0.836`**. | **3/3 PASS** |
| **v9A** | Pixels + `I-JEPA 16×16` | Closed-loop visual CEM (25 mismatched-clutter goals) | `sigreg_1step_cem` **`75.7%`** (42.7% exact hits, 3/3 stable) vs `sub_jepa` `36.5%` (Seed 0 diverged). | **PASS** |
| **v9B** | Contact PushT | Zero-retuning transfer to `pymunk` PushT + clutter | `sigreg` pushed T-block **`66.9%`** (vs `55.8%` `sub_jepa`, `8.4%` random), `0%` corner clutter—but `0%` ori & `0.438` drift. | Partial |
| **v9B-2** | Contact PushT | Delete `2×2` global `pool_conv` (`PureSoftmaxAdapter`) | **Drift Solved:** `drift_leak` dropped **`6.1×` (`0.465 → 0.076`)**, NMSE `-23–31%`, CEM `68.4%`. Ori `~0`. | **Breakthrough** |
| **v9C** | Live Webcam (5070 Ti) | Pure passive non-causal flicker & occlusion stress | **`~125 FPS`** ViT-H/14, **`2.69×` Motion/Flicker SNR**. Action-free 180 frames collapsed (`RankMe 2.91`). | Boundary |
| **v10** | PushT (`I-JEPA`/`DINOv2`) | Full-res oracle audit + diverse keypoints & local feat | **Lazy Dynamics Shortcut:** Frozen `I-JEPA` (`5.6°`) & `DINOv2` (`2.2°`) see rotation; 16D erases it. | Key Diag. |
| **v11** | PushT (`I-JEPA`/`DINOv2`) | Frozen next-frame raw & `5×5` high-pass decoder | **Falsified (0/3):** Ori `~87°`, drift blew up `6.5–8.2×` (`0.49–0.62`), CEM degraded (`69.5% → 55.8%`). | Falsified |
| **v12** | PushT Spatial WM | Drop 16D bottleneck (`P_spatial`) + **CF Mask `M(F)`** | `M(F)` **`85%` foreground focus**; `dinov2_cf_masked_cem` **`79.4%` (+19.0 pts vs std DINO-WM)**; ori blurred @ `h=10`. | **Breakthrough** |
| **v13** | PushT 600ep (`DINOv2`) | Data (`150→600`) × Arch (`Conv→ViT`) × L1+Cos H5 | `vit600_mse_cf1` **`82.25%` CEM** (`0.116` min dist), `94.4%` Step-10 pos, `2×` `bori_h5` (`0.534`), `+Δθ` corr. | Progress |
| **v14** | PushT 1,200ep (A100) | 6L `AdaLN-ViT` + **Self-Bootstrapped `CF-Train`** + **`24×24`** | **9/9 PASS vs Static-Copy:** **`98.0%` Step-5 (`5.21°`, `96.5%` Δθ corr)**, **`90.1%` Step-10 (`13.41°`)**, **`83.39%` CEM**! | **DECISIVE PASS** |
| **v15** | Real Photos + Decoys (L12) | 1-frame `DINOv2` L12 + 90 real photos + 2 orange decoys | **Gate 1 PASS (`0.145` decoy ratio)**; **Rot & CEM FAILED** (`80.5°`, `+5.9 pts`, `1.44×` speed) → diagnosed 1-frame velocity smear + L12 context bleed. | 1/4 PASS (Diag.) |
| **v15B** | Real Photos + Decoys (L6) | **2-frame `(F_{t-1}, F_t)` + `DINOv2` L6 + `PCA-128` + 400 photos** | **3/4 Gates 3/3 PASS:** **`0.0416` decoy ratio (`24×`!)**, **`1.294×` speed**, **`+23.60 pts` CEM (`58.05%` vs `34.45%`)**; `18.1°/41.1°` rot beats `static_copy` 3/3 (`dth_corr = 0.555 < 0.80`). Uncovered `w_floor=0.15` goal-drift trap! | **3/4 PASS + Law** |
| **v16** | PushT Planner Showdown | 4 planners on frozen `5.5°` cached `CF-Train` WM (3 seeds) | **3/3 PASS ALL GATES:** **`mppi_h12_terminal` = `57.10%` rot red. / `34.64°` (`+36.2 pts`, `-29.2°` vs greedy `H=6` CEM)**; **`imagination_policy_mppi` = `88.73%` Std-15 RECORD (`30.43°`)**! | **3/3 PASS ALL** |

---

## 3. Deep Dive: Gap 1 (`v15 → v15B`) — Real Panning Video, Same-Color Decoys & Two Hidden Laws

### 3.1 Why Naive `DINOv2` Layer 12 + 1-Frame Failed (`v15`), and How `v15B` Fixed It
In `v15`, replacing synthetic sine waves with **90 train / 30 unseen val panning real photos** (`frgfm/imagenette 320px`) plus **2 spinning, same-color orange/terracotta decoy blocks** proved that `M(F)` still cleanly rejected decoys (**`0.145 <= 0.20`, 3/3 PASS**), yet open-loop rotation collapsed (`80.5°` MAE) and mismatched-photo CEM gained only `+5.9 pts` (`33.8%` vs `27.9%`).

`v15B` tested three surgical root-cause fixes under the **exact same 4 pre-registered gates**:
1. **2-Frame Velocity Context `(F_{t-1}, F_t, a_t) -> F_{t+1}` (`SpatialViTWM2Frame`):** Panning background velocity `(vx, vy)` and decoy spin velocity are mathematically unobservable from 1 frame, causing `h = 1` MSE to blur the entire scene. Two frames expose optical flow cleanly while `Var_a[P(F_{t-1}, F_t, a)]` still suppresses uncontrollable panning photos and moving decoys to near-zero!
2. **DINOv2 Intermediate Layer 6 (`hidden_states[6]`) + `PCA-128`:** Stage-0 probing on 20 pairs of identical T-block poses rendered onto completely different unseen validation photos directly measured global background context bleed across DINOv2 layers:
   - **Layer 2:** `0.7759` | **Layer 4:** `0.7581` | **Layer 6 (`v15B`):** **`0.6669`** | Layer 8: `0.6298` | Layer 10: `0.5983` | Layer 12 (`v15`): `0.6333`.
   - Deep ViT self-attention layers bleed global scene identity ("boombox" vs "desk") straight into the T-block's own center patch tokens, breaking goal matching across mismatched photos even inside a clean spatial mask!
3. **`400` Train / `60` Unseen Val Real Photos + 8-Epoch Cached Mask Refresh:** Brought cached `CF-Train` speed overhead down from `1.44×` (`v15`) to **`1.294× <= 1.35×` (3/3 PASS)**.

![v15B Real-Video & Same-Color Decoy Counterfactual Masks](results_v15b/colab_v15b_decoy_masks.png)

### 3.2 `v15B` Quantitative Results & The Background-Floor Starvation Discovery

| `v15B` Arm / Controller (3 Seeds, Unseen Real Photos + 2 Orange Decoys) | `train_sec` (Ratio) | `bpos_h5` | `rot_mae_h5` (`copy=27.16°`) | `rot_mae_h10` (`copy=46.21°`) | `dth_corr_h5` | `decoy / ctrl` (Gate `<=0.20`) | `bg / ctrl` | Adv. CEM % (Gain vs Raw) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `std_dinowm_raw_patch` (Standard DINO-WM) | `339.3s` (`1.00×`) | `0.9627` | `25.50°` | `57.52°` ❌ | `0.427` | — | — | `34.45%` (baseline) |
| **`vit24_l6_uniform + Test-Time M(F)`** | **`339.3s` (`1.00×`)** | `0.9627` | `25.50°` | `57.52°` ❌ | `0.427` | **`0.0416` (`24×`!)** ✅ | **`0.0149` (`67×`!)** | **`58.05%` (`+23.60 pts`, 3/3 PASS!)** ✅ |
| `vit24_l6_cf_train` (`w_floor=0.15`) + `M(F)` | **`439.1s` (`1.294×`)** ✅ | **`0.9674`** | **`18.10°`** ✅ | **`41.05°`** ✅ | `0.555` ❌ | **`0.0759` (`13×`!)** ✅ | `0.0205` (`49×`) | `39.63%` (`+5.18 pts`, goal drift) |

**The Background-Floor Starvation Law:** Why did `vit24_l6_cf_train` beat `uniform` in open-loop rotation across every single horizon `h = 1..10` (`18.1°` vs `25.5°` at `h=5`; `41.1°` vs `57.5°` at `h=10`) yet **lose by `-18.42 pts` in closed-loop CEM** (`39.63%` vs `58.05%`)? Because `v15B` lowered the off-object weight floor from `1.0` (`v14`) down to **`0.15`** (`101×` downweighting), increasing global rollout `patch_nmse` (`0.431 → 0.489` at `h=6`) and nearly doubling decoy-mask bleed (`0.0416 → 0.0759`). During closed-loop planning, `M_goal` scores patches at a **distant empty arena location where the T-block has not arrived yet**—so starving background supervision poisons `M_goal` calibration! Keeping `w_floor = 1.0` (`v14`, `v16`) avoids this trap completely.

---

## 4. Deep Dive: Gap 2 (`v16`) — Cracking Closed-Loop Non-Convex Reorientation

In `v14`, `vit24_1200_cf_train` achieved `5.21°` Step-5 open-loop rotation accuracy, yet greedy `H = 6` CEM stalled at `64°–77°` on `rotation_stress_10` because penalizing steps `h = 1..5` prevents the pusher from backing up and orbiting around the T-stem.

`v16` trained 3 seeds of cached `vit24_1200_cf_train` (`w_floor = 1.0`, 8-epoch mask refresh → **`457.7s/seed`**, **`2.84×` faster than `v14`**, verifying Gate 0 with **`5.52°` Step-5 / `14.99°` Step-10 MAE** and **`0.9466` Δθ correlation**, **3/3 PASS**), froze all weights, and ran a strictly controlled **4-way planner showdown** (zero state supervision, pure `M(F)` patch cost):

| Controller (Identical Frozen `5.5°` WM, 3 Seeds) | `rot_stress` Ori Red % (Gate `>=40%`) | `rot_stress` Final Ori (Gate `<=45°`) | `rot_stress` Dist Red % | `std_15` Dist Red % (Gate `>=75%`) | `std_15` Final Ori | Eval Time (`rot_10`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `cem_h6_greedy` (`v14` baseline) | `20.90%` | `63.86°` | `67.72%` | `83.04%` | `53.87°` | `77.3s` | 0/3 FAIL |
| **`mppi_h12_terminal`** (`H=12`, `0` cost `h=1..6`, AR(1) + orbital arcs) | **`57.10%`** (`+36.2 pts`!) | **`34.64°`** (`-29.2°`!) | **`82.96%`** | **`83.20%`** | `38.65°` | `194.7s` | **3/3 PASS ALL GATES!** |
| `imagination_policy_only` (zero search, frozen-WM imagined `H=8` training) | `42.16%` | `46.69°` | `24.96%` | `71.23%` | `50.19°` | **`2.5s` (`30×` faster)** | 0/3 (Diag.) |
| **`imagination_policy_mppi`** (Policy Warm-Start + `H=12` MPPI) | `44.08%` | `45.15°` | `77.82%` | **`88.73%`** 🏆 | **`30.43°`** 🏆 | `215.8s` | **Std-15 RECORD!** |

![v16 Visual Reorientation Frame Strips](results_v16/colab_v16_reorientation_strips.png)

Visual verification in [`results_v16/colab_v16_reorientation_strips.png`](results_v16/colab_v16_reorientation_strips.png) confirms the mechanism directly: on Rotation-Stress Task 0 (`100°` initial angle error, mismatched clutter), `cem_h6_greedy` jams on the wrong flank at `71°` for the entire episode, whereas **`mppi_h12_terminal`** and **`imagination_policy_mppi`** cleanly orbit around the T-block and park it at **`3°`** alignment! On Task 1 (`43°`), `cem_h6_greedy` rotates the block the *wrong way* to `91°`, while `mppi_h12_terminal` finishes at **`7°`**.

---

## 5. Discussion: Deeper Implications for General JEPA World Models

Across all 20 experiments, our results point to four structural directions beyond anti-collapse regularization (`SIGReg`/`VICReg`) alone:

1. **Predictability $\neq$ Agency (Intrinsic Causal Controllability):** Standard JEPA assumes latent prediction naturally drops noise—but real worlds are full of *predictable* clutter (lighting drift, panning backgrounds, moving bystanders). Self-bootstrapping $M(F) = \operatorname{Var}_a[P(F, a)]$ acts as an intrinsic causal saliency prior (an AI equivalent of biological sensorimotor contingency).
2. **Scaling `M(F)` to Action-Free Internet Video via Latent Actions:** Our passive webcam test (`v9C`) showed that action-free small video collapses (`RankMe = 2.91`). Combining unsupervised **Latent Action Models (`LAM` / Genie-style `z_a`)** with $\operatorname{Var}_{z_a}[P(F, z_a)]$ is a direct path to discovering controllable agents and objects in unlabeled internet video.
3. **Two-Stream Foveated JEPA (Solving Compute & Hazard Blind Spots):** Our `v15B` background-floor starvation trap proves an agent cannot go completely blind to off-object regions (it needs peripheral awareness of empty goal zones and incoming uncontrollable hazards). The natural next architecture splits vision like jumping spiders and human foveated perception: a **cheap low-res peripheral stream** (tracking empty goal regions + uncontrollable looming hazards) paired with a **movable high-res fovea** dynamically aimed by $M(F)$ at the manipulation contact point.
4. **Calibrated Goal-Space Energy Heads & Multi-Layer Backbones:** Using mid-layer visual backbones (`DINOv2` Layer 4–6) eliminates deep-layer context bleed, and replacing raw patch L1 distance with a learned background-invariant energy head $E(F_{\text{imagined}}, F_{\text{goal}})$ should close the remaining real-video rotation gap (`dth_corr_h5 = 0.555` in `v15B`).

---

## 6. Honest Limitations & Scope Boundaries

- **Real-Video Rotation Still Partial (`v15B`):** Under dual unseen real photos + spinning same-color decoys, `vit24_l6_cf_train` beat `static_copy_baseline` 3/3 on MAE across all 10 steps (`18.1°` vs `27.2°` at `h=5`), but `dth_corr_h5 = 0.555` still fell short of the strict `0.80` bar; combining `w_floor = 1.0` + Layer 4 (`0.758` invariance) + distributional/flow-matching heads remains open.
- **Frozen Foundation Backbone:** Spatial patch-token world modeling prevents visual encoder collapse by freezing pretrained `DINOv2`; it does not solve end-to-end pixel JEPA pretraining from scratch.
- **Stationary-Camera Assumption:** Naive $\operatorname{Var}_a[P(F, a)]$ assumes a fixed camera; egocentric moving cameras (vehicles/drones) shift the entire background on steering commands and require ego-motion factorization before computing $M(F)$.
- **2D Contact Domain Scope:** All closed-loop physics benchmarks are 2D rigid-body pushing (`pymunk` PushT) plus one local passive webcam stress test (`v9C`); scaling to 3D robot manipulation (e.g., DMControl, BridgeData/DROID) is the clear next step.
