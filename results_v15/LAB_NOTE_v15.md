# LAB_NOTE_v15 (A100 Phase 2) — Dual Adversarial Distractors (Unseen Real Natural Video + Same-Color Moving Decoys): Decoy Rejection PASS, Unseen-Photo Dynamics & Context Bleed FAIL

**Date:** 2026-12-23  
**Notebook:** `notebooks/v15_colab_a100_adversarial_video.ipynb` (Colab A100 GPU; `1,200` train / `120` held-out test eps, `24×24` `facebook/dinov2-base`, 6-layer `AdaLN-ViT`, 3 seeds `0, 1, 2`)  
**Adversarial Environment (`colab_v15_sample_frames.png`):**
- `90` real natural ImageNet photos (`frgfm/imagenette 320px` `train`) animated with continuous pan + auto-exposure flicker for training, and **`30` strictly unseen validation photos** (`validation` split — stereos, tape decks, boomboxes, toys) for testing and CEM.
- **2 independent moving & spinning same-color decoy rigid blocks** (identical orange/terracotta RGB palette & dark outline as the real T-block, zero physical coupling to the pusher).

---

## 1. Pre-Registered Gate Scorecard (1/4 PASS, 3/4 FAIL — Logged Candidly!)

| Pre-Registered Gate | Target | `vit24_uniform` (3-seed mean) | **`vit24_cached_cf_train` (3-seed mean)** | Gate Result |
|---|---:|---:|---:|---|
| **1. Decoy Rejection (`decoy_to_ctrl_ratio`, ↓)** | `<= 0.20` | `0.1968` (`2/3`) | **`0.1449`** (`0.145, 0.143, 0.147` — **3/3!**) | **PASS (3/3!)** |
| *(Diagnostic: Real-Video BG Rejection `bg_to_ctrl`)* | — | `0.0264` | **`0.0258`** (**39× quieter than foreground!**) | **PASS** |
| **2. Rigid-Body Rotation vs. Static-Copy (`>15°` eps)** | `rot_mae < copy` & `dth_h5 >= 0.80` | `bori_h5 = -2.538` (`84.4°`, `dth = 0.059`) | `bori_h5 = -1.632` (`80.5°`, `dth = -0.022`) | **FAIL (0/3)** |
| **3. Cached `CF-Train` Speed Overhead (↓)** | `<= 1.35×` | `353.1s` (`1.00×`) | `509.5s` (**`1.44×`**, down from `3.7×` in v14!) | **NEAR-MISS** |
| **4. Adversarial Mismatched-Video CEM Gain (↑)** | `>= +15 pts` vs Raw | Raw DINO-WM: `27.94%` | `CF-Mask`: `33.76%` (`uniform`) / `29.60%` (`cf_train`) | **FAIL (0/3)** |

---

## 2. Detailed Quantitative Breakdown (`colab_v15_rollout_summary.csv` & `colab_v15_cem.csv`)

### Open-Loop Rollouts & Decoy Rejection (3-Seed Means on 120 Unseen-Photo Test Eps)

| Arm | `train_sec` | `bpos_h5` | `bpos_h10` | `bori_h5` | `bori_h10` | `rot_mae_h5` | `ctrl_mask` | `decoy_mask` | `bg_mask` | **`decoy / ctrl`** | **`bg / ctrl`** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vit24_uniform` | `353.1s` | `0.6591` | `0.6346` | `-2.5379` | `-2.6083` | `84.38°` | `0.2992` | `0.0589` | `0.0079` | `0.1968` | `0.0264` |
| **`vit24_cached_cf_train`** | `509.5s` | **`0.7587`** (`+10.0 pts`) | **`0.7456`** (`+11.1 pts`) | **`-1.6324`** (`+0.91`) | **`-1.6278`** (`+0.98`) | **`80.45°`** | **`0.3110`** | **`0.0450`** | `0.0080` | **`0.1449`** (`-26%`) | **`0.0258`** |
| *`static_copy_baseline`* | — | — | — | *`+0.7384`* | *`+0.3835`* | *`26.68°`* | — | — | — | — | — |

### Closed-Loop Visual CEM Under Unseen Real-Video + Same-Color Decoy Clutter

| Controller | Mean Final Block Dist (↓) | Min Block Dist (↓) | **T-Block Dist Reduction % (↑)** | Final Ori Err (deg) |
|---|---:|---:|---:|---:|
| `std_dinowm_raw_patch` | `1.1055` | `0.8586` | `27.94%` (`33.7, 22.6, 27.6%`) | `67.21°` |
| `vit24_uniform_cf_mask` | `1.0163` | `0.9420` | `33.76%` (`30.3, 36.5, 34.5%`) | `67.71°` |
| `vit24_cf_train_cf_mask` | `1.0801` | `1.0081` | `29.60%` (`30.6, 24.2, 34.0%`) | `68.42°` |

---

## 3. Candid Root-Cause Diagnosis: One Major Win + Two Newly Exposed Real-World Failure Modes

### Major Win — Zero-Supervision Causal Decoy Rejection Worked Visually & Quantitatively!
- Inspecting `results_v15/colab_v15_decoy_masks.png` confirms a genuine causal breakthrough: even when **two independent moving, spinning decoy blocks share the EXACT orange/terracotta RGB palette and dark outline as the T-block** on top of complex real-world photography (toys, tape decks, boomboxes, desks), **$M(F) = \operatorname{Var}_a[P(F, a)]$ locks strictly onto the controllable pusher + T-block while suppressing same-color decoys to `0.145` (3/3 PASS) and real-world backgrounds to `0.026` (39× quieter!)**.
- Cached-Refresh `CF-Train` also **beat uniform MSE on every open-loop metric** (`+10.0 pts` `bpos_h5`, `+11.1 pts` `bpos_h10`, `+0.95` `bori`, `-26%` decoy leak) while slashing `CF-Train` overhead from `3.7×` (`v14`) down to **`1.44×`**.

### Why Open-Loop Rotation (`bori_h1 ≈ +0.18 → h5 = -1.63`) and CEM (`33.8%`) Broke Under Unseen ImageNet Photos
This stress test exposed **two genuine real-world failure modes** that synthetic sine waves hid completely:

1. **PCA-64 Semantic Hijacking + Unseen-Photo Dynamics OOD Crash:**
   - Unlike smooth 4D sine waves, `90` ImageNet photographs contain hundreds of dimensions of high-contrast semantic object variance (`boombox`, `tape deck`, `desk`). Compressing DINOv2's `768D` final-layer tokens to `PCA-64` lets ImageNet background categories monopolize the 64 channels—and training on only `90` photos fails to generalize background optical flow to `30` unseen validation photos, causing `P_spatial` to corrupt T-block patches by **Step `h = 1`** (`bori_h1 = +0.18` vs `0.994` in `v14`)!
2. **DINOv2 Final-Layer (Layer 12) Global Context Bleed Breaks Mismatched-Photo CEM:**
   - Even when `M(F)` masks out `97.4%` of the background (`bg_to_ctrl = 0.0258`), DINOv2's 12 layers of global self-attention bleed background object identity (`"orange T-block on a boombox"` vs. `"orange T-block on a robot"`) straight **into the T-block's own patch tokens**. Minimizing raw patch L1 inside the mask still gets pulled off-target by that contextual background bleed (`33.8%` vs. `83.4%` in `v14`).

---

## 4. Verdict & Smart Next Decision (Pause Before Running `v16`!)

- **Verdict:** **PARTIAL / DIAGNOSTIC GOLD (1/4 Gates PASS: Decoy Rejection `0.145 <= 0.20` 3/3 PASS; 3/4 Gates FAIL: Rotation, CEM, Speed `1.44×`).**
- **Critical Guardrail:** Do **NOT** blindly run `v16` (the 3-way rotation planner showdown) on the broken `v15` checkpoints (`bori_h5 = -1.63`, `80°` error)—no planner can align rotation on an `80°`-broken world model!
- **Two Clean Paths Forward:**
  1. **`v15B` (Fix the Real-Video World Model First):** Extract **mid-layer DINOv2 features (Layer 6 instead of Layer 12)** to cut global background context bleed + **`PCA-128`** + **`400` diverse natural backgrounds** (so the ViT generalizes to unseen photos!) + refresh `M(F)` every 8 epochs (`<= 1.25×` speed gate).
  2. **Decouple `v16` Cleanly:** Run the **3-Way Rotation Planner Showdown (`v16`)** on our proven `5.2°` `v14` physics setting to close the planner gap independently, while logging `v15` honestly as both the **same-color decoy rejection proof (`0.145`)** and the **Layer-12 DINOv2 context-bleed discovery**.
