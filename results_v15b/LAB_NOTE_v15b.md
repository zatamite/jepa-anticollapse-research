# LAB_NOTE_v15b.md — Surgical Fix Validation: DINOv2 Layer 6 + `PCA-128` + 2-Frame Velocity Context Under Real Moving Video & Same-Color Decoys

**Date:** 2026-12-23  
**Hardware:** Colab A100 High-RAM GPU  
**Notebook:** [`notebooks/v15b_colab_a100_layer6_fix.ipynb`](../notebooks/v15b_colab_a100_layer6_fix.ipynb) (Drive: `1Rlp30R1b5ktpx6bUf5-iPp2ZqKxS4Mv2`)  
**Artifacts:** [`results_v15b/colab_v15b_layer_bleed_audit.csv`](colab_v15b_layer_bleed_audit.csv), [`results_v15b/colab_v15b_rollout_summary.csv`](colab_v15b_rollout_summary.csv), [`results_v15b/colab_v15b_horizon_curves.csv`](colab_v15b_horizon_curves.csv), [`results_v15b/colab_v15b_cem.csv`](colab_v15b_cem.csv), [`results_v15b/colab_v15b_dashboard.png`](colab_v15b_dashboard.png), [`results_v15b/colab_v15b_decoy_masks.png`](colab_v15b_decoy_masks.png)  
**Saved Checkpoints on Drive (`results_v15b/`):** `v15b_vit24_l6_cf_seed{0,1,2}.pt` + `v15b_natural_bgs.npz`

---

## 1. Purpose & Pre-Registered Gates (Zero Goalpost Moving)

`v15B` tested the three surgical fixes diagnosed from `v15`'s failure under real panning `frgfm/imagenette` photos + 2 spinning same-color orange decoy blocks:
1. **2-Frame Velocity Context `(F_{t-1}, F_t, a_t) -> F_{t+1}`** (`SpatialViTWM2Frame`) so panning background velocity and decoy spin/drift are observable instead of smearing `h = 1` MSE.
2. **DINOv2 Intermediate Layer 6 (`hidden_states[6][:, 1:]`) + `PCA-128`** to reduce deep-layer global background context bleed into foreground T-block patch tokens and prevent ImageNet texture hijacking.
3. **400 Train / 60 Unseen Val Natural Photos (`4.4×` v15)** + **8-epoch cached `CF-Train` mask refresh** (`4` refreshes total) + foreground loss weighting `w = 0.15 + 15.0 · sg(M_union)`.

Exact same 4 pre-registered gates as `v15`:
- **Gate 1 (Decoy Rejection):** `decoy_to_ctrl_ratio <= 0.20` across 3 seeds.
- **Gate 2 (Rotation Physics):** Beat `static_copy_baseline` on `>15°`-rotated held-out episodes at **both** `h = 5` and `h = 10`, **AND** `delta_theta_corr_h5 >= 0.80`.
- **Gate 3 (Training Speed):** `train_sec(cf_train) / train_sec(uniform) <= 1.35×`.
- **Gate 4 (Adversarial CEM):** `CF-Masked CEM` beats `Raw-Patch CEM` (standard DINO-WM) by **`>= +15` percentage points** under unseen mismatched real photos + spinning same-color decoys.

---

## 2. Stage-0 Mechanistic Proof: DINOv2 Global Context Bleed Across Layers

Rendering the **identical** T-block and pusher pose on 20 pairs of completely different unseen validation photos (`colab_v15b_layer_bleed_audit.csv`):

| DINOv2 Layer | Identical T-Block Cross-Photo Cosine (↑ = Less Background Bleed) |
| :---: | :---: |
| **Layer 2** | `0.7759` |
| **Layer 4** | `0.7581` |
| **Layer 6 (used in `v15B`)** | **`0.6669`** |
| Layer 8 | `0.6298` |
| Layer 10 | `0.5983` |
| Layer 12 (used in `v15`) | `0.6333` |

**Takeaway:** Confirmed our mechanistic hypothesis directly. Deep self-attention layers (`L8–L12`) bleed global photo identity into the T-block's own center patches, whereas early/mid layers (`L2–L6`) preserve cleaner local object identity across mismatched natural scenes (note: **Layer 4 at `0.7581`** is even cleaner than Layer 6 for future work).

---

## 3. Main Results & Candid Gate Verdict (`3 Seeds: 0, 1, 2`)

### A. Open-Loop Physics, Decoy Rejection & Speed (`colab_v15b_rollout_summary.csv`)

| Arm | `train_sec` (Ratio) | `bpos_h5` | `bpos_h10` | `rot_mae_h5` (`copy=27.16°`) | `rot_mae_h10` (`copy=46.21°`) | `dth_corr_h5` (Gate `>=0.80`) | `decoy / ctrl` (Gate `<=0.20`) | `bg / ctrl` | Gate 1 (Decoy) | Gate 2 (Rot) | Gate 3 (Speed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vit24_l6_uniform` | `339.3s` (`1.00×`) | `0.9627` | `0.9271` | `25.50°` | `57.52°` ❌ | `0.4271` | **`0.0416`** (`24×` quiet!) | **`0.0149`** (`67×`) | **3/3 PASS** | 0/3 FAIL | — |
| `vit24_l6_cf_train` | **`439.1s` (`1.294×`)** | **`0.9674`** | **`0.9394`** | **`18.10°`** ✅ (`-9.06°`) | **`41.05°`** ✅ (`-5.16°`) | `0.5553` ❌ | **`0.0759`** (`13×` quiet!) | **`0.0205`** (`49×`) | **3/3 PASS** | **PARTIAL / 0/3 STRICT** | **3/3 PASS** |

Per-seed `vit24_l6_cf_train` rotation breakdown vs `static_copy_baseline` (`27.16°` at `h=5`, `46.21°` at `h=10`):
- **Seed 0:** `15.80°` at `h=5` (`bori_h5 = 0.7612 > 0.7112`), `41.76°` at `h=10`, `dth_corr_h5 = 0.5749`
- **Seed 1:** `21.40°` at `h=5`, `43.14°` at `h=10`, `dth_corr_h5 = 0.5289`
- **Seed 2:** `17.11°` at `h=5` (`bori_h5 = 0.7825 > 0.7112`), `38.24°` at `h=10`, `dth_corr_h5 = 0.5621`

**Huge Leap from `v15`:**
- **Position `bpos_h5` / `bpos_h10`:** Jumped from `0.759 / 0.746` (`v15`) → **`0.967 / 0.939`** (`v15B`)!
- **Rotation MAE (`h=5` / `h=10`):** Collapsed by **4.4×** at `h=5` (`80.5° → 18.1°`) and **2.1×** at `h=10` (`87.1° → 41.1°`), keeping `vit24_l6_cf_train` **strictly below `static_copy_baseline` across ALL 10 rollout steps (`h = 1..10`) on 3/3 seeds** (while `vit24_l6_uniform` crosses above and blows up to `57.5°`).
- **Candid Failure:** `dth_corr_h5` rose dramatically from `-0.02` (`v15`) to **`0.555`** (`0.67–0.80` at `h = 2`), **but missed the strict pre-registered `>= 0.80` correlation bar at `h = 5`**. Strict Gate 2 is therefore logged candidly as **PARTIAL / 0/3 STRICT FAIL** (3/3 MAE pass vs `static_copy_baseline`, 0/3 `dth_corr_h5 >= 0.80`).

### B. Adversarial Unseen-Photo + Decoy Closed-Loop CEM (`colab_v15b_cem.csv`)

| Controller | Seed 0 | Seed 1 | Seed 2 | Mean Dist Red % | Gain vs Raw DINO-WM | Mean Final Dist | Mean Final Ori Err | Gate 4 (`>= +15 pts`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `std_dinowm_raw_patch` (Raw DINO-WM) | `28.39%` | `38.35%` | `36.62%` | `34.45%` | baseline | `1.0056` | `84.67°` | — |
| **`vit24_l6_uniform_cf_mask` (Uniform WM + Test-Time `M(F)`)** | **`55.49%`** | **`59.43%`** | **`59.23%`** | **`58.05%`** | **`+23.60 pts`** | **`0.6436`** | `73.54°` | **3/3 SMASHING PASS!** |
| `vit24_l6_cf_train_cf_mask` (CF-Train `w_floor=0.15` + `M(F)`) | `36.84%` | `51.18%` | `30.87%` | `39.63%` | `+5.18 pts` | `0.9262` | `71.62°` | 0/3 FAIL |

---

## 4. Major Mechanistic Discovery: The Background-Floor Starvation Trade-Off (`w_floor = 0.15` vs `1.0`)

`v15B` uncovered a clean, unexpected scientific trade-off that would have been invisible without keeping `vit24_l6_uniform_cf_mask` as a controlled baseline:
1. **Why `vit24_l6_uniform_cf_mask` smashed Gate 4 (`58.05%` vs `34.45%`, `+23.60 pts`, 3/3 PASS) AND achieved `0.0416` decoy rejection (`24×` suppression):**
   - Training with uniform patch loss keeps every spatial location on the `24×24` grid well-calibrated—including the **empty background patches where the goal pose `M_goal` sits**!
   - When `M(F) = Var_a[P_spatial(F_{t-1}, F_t, a)]` is applied purely at **test time**, it zeroes out both real moving photos (`0.0149`, `67×` quieter) and moving same-color orange decoys (`0.0416`, `24×` quieter) without destabilizing off-object rollout calibration!
2. **Why `vit24_l6_cf_train` beat `uniform` in open-loop rotation (`18.1°` vs `25.5°` at `h=5`, `41.1°` vs `57.5°` at `h=10`) YET dropped `-18.4 pts` in closed-loop CEM (`39.63%` vs `58.05%`):**
   - Unlike `v14` (which used `w = 1.0 + 12.0 · M`, keeping full `1.0` background supervision), `v15B` aggressively starved off-object patches to **`w_floor = 0.15`** (`101×` downweighting relative to peak `15.15`).
   - As directly confirmed by `colab_v15b_horizon_curves.csv` and `rollout_summary.csv`, starving off-object patches raised global rollout `patch_nmse` (`0.431 → 0.489` at `h=6`) and nearly **doubled** decoy-mask bleed (`0.0416 → 0.0759`). During `H=6` CEM planning, the goal mask `M_goal` scores patches at a **distant arena location where the T-block hasn't arrived yet**—so under-supervised background drift at `M_goal` poisons CEM scoring!
   - **Actionable Design Law:** Never starve `CF-Train` background floor below `1.0` (`w = 1.0 + α · M` keeps goal-location patches calibrated while still boosting foreground rotation); and for pure distractor immunity in planning, **test-time `M(F)` masking on a uniformly-trained 2-frame Layer-6 model already delivers `+23.60 pts` over DINO-WM with `0.042` decoy suppression at zero extra training cost (`1.00×`)**!

---

## 5. Final Verdict & Implication for `v16` (3-Way Rotation Planner Showdown)

- **Gate 1 (Same-Color Moving Decoy Rejection `<= 0.20`):** **3/3 PASS** (`0.0416` uniform / `0.0759` CF-train — visually verified pitch-black decoys in `colab_v15b_decoy_masks.png`).
- **Gate 2 (Rotation Physics vs `static_copy` & `dth_corr_h5 >= 0.80`):** **PARTIAL / 0/3 STRICT** (`vit24_l6_cf_train` beats `static_copy_baseline` on MAE across **3/3 seeds at all 10 horizons `h=1..10`** [`18.1°` vs `27.2°` at `h=5`; `41.1°` vs `46.2°` at `h=10`], `bpos_h5 = 0.967`, but `dth_corr_h5 = 0.555 < 0.80`).
- **Gate 3 (Cached `CF-Train` Speed `<= 1.35×`):** **3/3 PASS** (`1.294×`).
- **Gate 4 (Adversarial Real-Video + Decoy CEM `>= +15 pts`):** **3/3 PASS** (`vit24_l6_uniform_cf_mask` = **`58.05%` vs `34.45%`**, **`+23.60 pts`** across 3/3 seeds!).

**Implication for `v16` (Gap 2 — Closed-Loop Rotation Planner Showdown):**  
Because `v15B`'s `0.15`-floor checkpoint has `41.1°` `h=10` error and `39.6%` CEM due to background-floor starvation, running `v16` directly on `v15B`'s `0.15`-floor checkpoint would **confound** planner failure with background-floor CEM drift. To cleanly isolate **Gap 2 (Greedy `H=6` CEM vs. `H=12` Terminal-Weighted MPPI vs. Imagination-Policy Warm-Started MPPI)** without world-model confounders, `v16` should test all 3 planners on the **exact `v14` `5.2°` clean-rotation world model (`w = 1.0 + 12.0·M`, `96.5%` Δθ corr)** where the world model already predicts rotation accurately and only the planner is the bottleneck!
