# LAB_NOTE_v9c — Local RTX 5070 Ti Passive Webcam Flicker, Motion & Occlusion Stress Test (NON-CAUSAL)

**Date:** 2026-12-23  
**Script:** `scripts/run_v9c_webcam_stress.py --auto`  
**Hardware:** Local NVIDIA GeForce RTX 5070 Ti Laptop GPU (`12 GB VRAM`, `torch.bfloat16`), Windows `640×480` webcam center-cropped to `224×224` (`3` conditions × `80` frames @ `10 fps`).  
**Scientific Framing:** Explicitly **NON-CAUSAL PASSIVE SENSOR STRESS TEST** (no ground-truth actions `a_t`, no fake IDM, no circular optical-tracker pseudo-actions). Privacy preserved: raw webcam clips remain strictly local in gitignored `results_v9c/raw_clips/` and are never uploaded.

---

## 1. Real Sensor Input Statistics (Raw Camera Pixels)

| Condition | Frames (Duration) | Mean Luma | Luma Std (Flicker / Shift) | Mean Pixel Step Delta |
|---|---:|---:|---:|---:|
| `static_ambient` | `80` (`7.90s`) | `0.553` | `0.0323` | `0.0074` |
| `foreground_motion` | `80` (`7.90s`) | `0.543` | `0.0301` | `0.0247` (`3.34×` static) |
| `occlusion_lighting` | `80` (`7.90s`) | `0.506` | `0.1890` (`5.85×` static) | `0.0416` (`5.62×` static) |

---

## 2. Frozen Meta I-JEPA (`facebook/ijepa_vith14_1k`) vs. Passive `PureSoftmaxAdapter + SIGReg` (`16D`)

| Metric | `frozen_ijepa_meanpool_1280d` | `pure_softmax_sigreg_16d` (Action-Free!) | Candid Interpretation |
|---|---:|---:|---|
| Local RTX 5070 Ti Throughput | **`119.4–127.5 FPS`** (`86.1` avg incl. warmup) | **`119.4–127.5 FPS`** | **PASS:** Effortless real-time ViT-H/14 inference locally |
| `static_step_delta` (↓ calmer) | `0.1306` | **`0.0378`** (`3.45×` calmer) | **PASS:** Pure Spatial-Softmax strongly dampens real auto-exposure flicker |
| `static_consec_cos` (↑ calmer) | `0.9986` | **`0.9995`** | **PASS** |
| **`motion_to_static_snr` (↑)** | `1.808` | **`4.864`** (**`2.69×` higher!**) | **PASS:** Much sharper foreground-motion vs. room-flicker separation |
| **`rankme_all`** | `51.628` | **`2.905`** (`static 7.35`, `motion 3.16`, `occ 2.17`) | **FAIL (Low-Rank Collapse!):** Without `L_idm` / action diversity on tiny 180-frame clips, `SIGReg (λ=0.10)` collapses to `~2.9D` |
| **`occlusion_recovery_cos` (↑)** | `0.3157` | **`-0.1166`** | **FAIL:** Overfit low-rank 16D adapter did not snap back after lens occlusion + exposure settling |
| **`passive_pred_nmse_h5` (↓)** | `N/A` | **`3.3334`** | **FAIL (Expected):** Action-free hand motion is fundamentally unpredictable over 5 steps |

---

## 3. Candid Producer-Critical Diagnosis

This live webcam stress test delivered **two real engineering wins** and **three honest warnings** that synthetic physics worlds alone would have hidden:

1. **Win #1 — Local Real-Time Feasibility Confirmed (`~125 FPS` on RTX 5070 Ti):** Frozen `facebook/ijepa_vith14_1k` (`630M` params) runs well above `100 FPS` in `bfloat16` on local laptop VRAM once warmed up—plenty of headroom for live 30 Hz closed-loop robotics or real-time visual monitoring.
2. **Win #2 — `PureSoftmaxAdapter` Filters Real Auto-Exposure Flicker (`4.86` vs `1.81` SNR):** Consistent with v9B-2's `6.1×` synthetic drift reduction, removing global pooling cut real camera static jitter by `3.45×` and boosted Motion-to-Flicker SNR by **`2.69×`** over raw mean-pooled I-JEPA.
3. **Failure #1 — Action-Free Low-Rank Collapse on Small Real Video (`RankMe = 2.91`):** With `L_idm` removed (no actions!) and only `180` sequential training frames, `PureSoftmax + SIGReg (λ = 0.10)` collapsed from the healthy `RankMe ≈ 8.4` seen in v8/v9B-2 down to `2.905` (`2.165` during occlusion). **Lesson:** In small-data world models, `SIGReg` needs either active action-causality supervision (`L_idm`), stronger regularization weight, or broad multi-episode visual diversity to maintain full effective rank.
4. **Failure #2 — Passive Prediction Blow-Up (`NMSE = 3.33`):** Unconditioned human motion cannot be predicted 5 steps ahead (`NMSE >> 1.0`), directly confirming our upfront methodological rule: **passive webcam clips test sensor conditioning, never causal world-model physics.**
5. **Failure #3 — Weak Post-Occlusion Recovery (`-0.117` vs `+0.316`):** Combined camera auto-exposure lag after uncovering the lens + low-rank adapter overfitting caused the 16D vector to drift rather than snap back cleanly to the pre-occlusion state.

---

## 4. Overall Research Program Verdict (`v1 → v9C` Complete)

- **Proven & Locked Recipe for Action-Conditioned Visual World Models:**
  - **Frozen `facebook/ijepa_vith14_1k` (`16×16` spatial patches, PCA-64) + `PureSoftmaxAdapter` (NO global `pool_conv`) + `16D` bottleneck + `LeJEPA SIGReg (λ=0.10)` + `L_idm (0.50)` + `L_eng (0.05)` + 1-step predictor.**
  - Delivers `99.7%` agent tracking, `97.9%` passive contact-pushed T-block tracking, `0%` corner clutter leak, **`7.6%` global background drift leak** (down from `90%` in v2–v5 and `46.5%` in v9B), `0.136` 10-step rollout NMSE, `75.7%` closed-loop visual CEM steering (point-mass), and `68.4%` closed-loop visual CEM pushing (contact-rich PushT) under mismatched goal distractors.
- **Explicitly Proven Boundaries (Do Not Overclaim):**
  1. **Fine rigid-body orientation (`cos θ, sin θ`):** Upstream frozen `16×16` ViT-H/14 patches scored `R² = -0.04` (MLP probe) on a 13-pixel T-stem; orientation-critical manipulation needs higher patch resolution (e.g., `518px` DINOv2) or unfrozen upper spatial blocks.
  2. **Action-free / tiny real-video regime (`v9C`):** Without `L_idm` and diverse episodes, the 16D adapter collapses toward `RankMe ≈ 2.9` and degrades under severe camera occlusion/auto-exposure shifts.
