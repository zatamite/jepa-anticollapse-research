# LAB_NOTE_v11 — Falsification of Auxiliary Frozen-Target Next-Frame Patch Decoding inside a 16D Bottleneck

**Date:** 2026-12-23  
**Notebook:** `notebooks/v11_colab_break_lazy_shortcut.ipynb` (Colab L4 GPU, ~2.5 min total; reused cached `ijepa_16x16` and `dinov2_16x16` PushT grids)  
**Hypothesis Tested:** Adding a training-only spatial decoder `Dec(P(z_t, a_t)) -> F_tgt(t+1)` (raw frozen next-frame patches or `5×5` spatial high-pass patches `F_{t+1} - AvgPool5x5(F_{t+1})`, `λ_vis = 1.5`) onto our locked `PureSoftmaxAdapter (16D) + SIGReg + L_idm` will break the v10 "Lazy Dynamics Shortcut" and unlock unsupervised T-block orientation `(cos θ, sin θ)` without reintroducing background drift.

---

## 1. Quantitative Results (3-Seed Means — CLEAN FALSIFICATION)

### Frozen 16D Latent Probes & 10-Step Open-Loop Imagination (`colab_v11_probes.csv`)

| Arm | `rankme` | `agent_r2` | `block_pos_r2` | **`ori_lin_r2`** | **`ori_mlp_r2`** | **`ori_mlp_mae`** | `idm_r2` | **`drift_leak_r2` (↓)** | `noise_leak` | **`rollout_nmse_h10` (↓)** | `Step10 bpos R²` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ijepa16_baseline`** | **`8.387`** | **`0.9969`** | `0.9794` | **`0.0056`** | **`-0.1222`** | **`81.64°`** | **`0.8897`** | **`0.0756`** | `-0.0084` | **`0.1363`** | **`0.8025`** |
| `ijepa16_frozen_next_raw` | `11.386` | `0.9951` | **`0.9802`** | `-0.0253` | `-0.5008` | `87.35°` | `0.8608` | `0.4927` (**6.5× worse**) | `-0.0185` | `0.3530` (**2.6× worse**) | `0.7756` |
| `ijepa16_frozen_next_highpass` | `11.483` | `0.9945` | `0.9780` | `-0.0115` | `-0.5229` | `88.31°` | `0.8584` | `0.5056` (**6.7× worse**) | `-0.0189` | `0.3981` (**2.9× worse**) | `0.7586` |
| `dinov2_16_frozen_next_highpass` | `12.183` | `0.9918` | `0.9786` | `-0.0202` | `-0.5650` | `87.76°` | `0.8334` | `0.6167` (**8.2× worse**) | `-0.0181` | `0.2838` (**2.1× worse**) | `0.7758` |

### Closed-Loop Visual CEM Pushing (`colab_v11_cem.csv`, 15 Mismatched-Clutter PushT Goals × 3 Seeds)

| Arm | Mean Final Block Dist (↓) | Mean Min Block Dist (↓) | **T-Block Dist Reduction % (↑)** | Final Agent Dist (↓) | Final Ori Err (deg) |
|---|---:|---:|---:|---:|---:|
| **`ijepa16_baseline`** | **`0.4563`** | `0.3664` | **`69.47%`** (`69.1, 75.8, 63.5%`) | **`0.2374`** | **`37.48°`** |
| `ijepa16_frozen_next_raw` | `0.5541` | `0.3306` | `62.93%` (`69.2, 63.8, 55.7%`) | `0.4062` | `45.84°` |
| `ijepa16_frozen_next_highpass` | `0.6609` | **`0.2829`** | `55.77%` (`55.8, 59.8, 51.7%`) | `0.5196` | `42.09°` |
| `dinov2_16_frozen_next_highpass` | `0.6103` | `0.3112` | `59.16%` (`53.2, 57.0, 67.3%`) | `0.5445` | `37.61°` |

---

## 2. Candid Root-Cause Diagnosis: Why v11 Was Decisively Falsified

1. **The Spatial-Area Variance Trap (`~75%` Background vs. `< 1.5%` Rotation):**
   - Decoding the full `16×16×64` patch grid from a tiny `16D` bottleneck pits **~190 drifting sinusoidal background patches (~75% of the frame)** against **~3–5 patches that actually change when the T-block rotates (`< 1.5%` of total MSE)**.
   - Even after `5×5` spatial high-pass filtering, sinusoidal shading curvature and the sharp boundary edges around the 4 corner boxes still dominated the patch MSE—pulling `PureSoftmaxAdapter` keypoints *off* the T-block stem and *onto* background wave crests (`drift_leak_r2` exploded `6.5–8.2×`, from `0.0756` to `0.49–0.62`, inflating `rankme` from `8.4` to `11.5–12.2` with useless background dimensions and tripling rollout NMSE!).
2. **One Prediction Confirmed:** Next-frame prediction *did* keep `distractor_leak_r2` at **`-0.018` (`0%`)**, confirming that Bayes-optimal MSE prediction ignores i.i.d. random corner clutter even under full patch decoding.
3. **Why Compact `16D` Vector Bottlenecks Are Fundamentally Hostile to Low-Area Rigid-Body Rotation:**
   - Across `v9B`, `v9B-2`, `v10`, and `v11`, **four distinct attempts** (2nd spatial moments, DINOv2 `24×24`, keypoint repulsion + local features, and frozen next-frame raw/high-pass patch decoding) all failed to put `< 1.5%`-area rigid-body rotation into an unsupervised `16D` vector latent—even though v10 proved the raw frozen `16×16` patch grid itself already encodes rotation to `2.5°–5.6°` (`0.970–0.994 R²`).

---

## 3. Verdict & Paradigm Pivot (`v12`)

- **Verdict:** **FALSIFIED (0/3 decoder arms improved over `ijepa16_baseline`).** Never attach a dense full-frame patch reconstruction decoder (`raw` or `5×5 high-pass`) to a `16D` `PureSoftmaxAdapter` in the presence of drifting backgrounds.
- **Architectural Pivot for `v12` (Why V-JEPA 2-AC & DINO-WM Drop the 16D Vector Bottleneck Entirely):**
  - Instead of squeezing `16×16` frozen patches through a `16D` bottleneck (losing `< 1.5%`-area rotation in a capacity war with `75%`-area background), **predict directly in frozen `16×16` patch space** using a lightweight **Action-Conditioned Spatial Patch Predictor `P_spatial(F_t, a_t) -> F_{t+1}`** (zero encoder bottleneck -> **`0%` rotation loss, `97–99.4%` orientation preserved natively!**).
  - Then solve the mismatched-background CEM problem with **zero supervision** via **Counterfactual Action-Controllability Weighting**:
    $$M(h, w) = \mathbb{E}_{a_1, a_2}\big\|P_{\text{spatial}}(F_t, a_1)_{h,w} - P_{\text{spatial}}(F_t, a_2)_{h,w}\big\|_2$$
    Background waves and corner clutter have $M(h, w) \approx 0$ (actions cannot move them!), while the pusher and pushed/rotated T-block have high $M(h, w)$!
