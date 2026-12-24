# LAB_NOTE_v16.md — 4-Way Closed-Loop Rotation Planner Showdown: `H=12` Terminal-Weighted MPPI Smashes the Non-Convex Reorientation Wall (3/3 PASS!)

**Date:** 2026-12-23  
**Hardware:** Colab A100 High-RAM GPU  
**Notebook:** [`notebooks/v16_colab_a100_planner_showdown.ipynb`](../notebooks/v16_colab_a100_planner_showdown.ipynb) (Drive: `1YoZ7_DgYqTRRA9N-29jCQZx4czR2kdTd`)  
**Artifacts:** [`results_v16/colab_v16_wm_gate0.csv`](colab_v16_wm_gate0.csv), [`results_v16/colab_v16_planner_cem.csv`](colab_v16_planner_cem.csv), [`results_v16/colab_v16_dashboard.png`](colab_v16_dashboard.png), [`results_v16/colab_v16_reorientation_strips.png`](colab_v16_reorientation_strips.png)  
**Saved Checkpoints on Drive (`results_v16/`):** `v16_vit24_cf_seed{0,1,2}.pt` + `v16_imag_policy_seed{0,1,2}.pt`

---

## 1. Mission & Pre-Registered Gates (Gap 2 — Closing the Planner Bottleneck)

In `v14`, our `24×24` DINOv2 `CF-Train` Spatial ViT (`w = 1.0 + 12.0 · sg(M_union)`) cracked open-loop rigid-body rotation (`5.21°` Step-5 MAE, `96.5%` Δθ correlation), yet closed-loop `rotation_stress_10` remained stuck at `65°–77°` final error under greedy `H = 6` CEM.

`v16` held the frozen world model **100% identical** across all controllers (zero state supervision, pure unsupervised visual `M(F)` patch cost, 3 seeds `0, 1, 2`) and compared 4 planners head-to-head on `standard_15` + `rotation_stress_10`:
1. **`cem_h6_greedy`:** Exact `v14` baseline (`H = 6`, `N = 96`, `iters = 3`, greedy `[1,1,1,1,1,3]` step weights, cold-started white noise).
2. **`mppi_h12_terminal`:** Long-horizon `H = 12` warm-started MPPI (`N = 128`, `iters = 3`) with **zero penalty on steps `h = 1..6`** (`[0,0,0,0,0,0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]` so the pusher is free to back up and orbit around the T-stem!), AR(1) temporally correlated trajectories (`β = 0.65`), and 32 state-free smooth action-space orbital exploration arcs.
3. **`imagination_policy_only`:** Diagnostic ablation — lightweight visual `GoalConditionedSpatialPolicy` trained purely via unlabeled hindsight + `H = 8` differentiable imagination rollouts through the frozen world model (zero test-time search, `30×` faster).
4. **`imagination_policy_mppi`:** Full hybrid — rolls out the imagination policy inside the frozen world model to warm-start `H = 12` terminal-weighted MPPI.

**Pre-Registered Gates (Zero Goalpost Moving):**
- **Gate 0 (World Model Parity):** Cached `vit24_1200_cf_train` (`w_floor = 1.0`, 8-epoch mask refresh) hits `rot_mae_h5 <= 10°` and `dth_corr_h5 >= 0.85` across 3/3 seeds.
- **Gate 1 (`rotation_stress_10`):** Winning planner achieves **`ori_err_reduction_pct >= 40%`** **AND** **`final_ori_err_deg <= 45°`**.
- **Gate 2 (`standard_15` No-Regression):** Keeps **`block_dist_reduction_pct >= 75%`**.

---

## 2. Gate 0 — Cached `CF-Train` World Model Verification (`colab_v16_wm_gate0.csv`)

| Seed | `train_sec` (vs `v14` `1,300s`) | `bpos_h5` | `bpos_h10` | `bori_h5` | `rot_mae_h5` (`copy=25.91°`) | `dth_corr_h5` | `rot_mae_h10` (`copy=47.80°`) | `dth_corr_h10` | Gate 0 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `457.7s` (`2.84×` faster!) | `0.9901` | `0.9693` | `0.9720` | `5.76°` | `0.9525` | `15.23°` | `0.8486` | **PASS** |
| 1 | `457.6s` | `0.9926` | `0.9752` | `0.9817` | `5.07°` | `0.9695` | `15.17°` | `0.8051` | **PASS** |
| 2 | `457.7s` | `0.9912` | `0.9714` | `0.9722` | `5.74°` | `0.9178` | `14.57°` | `0.8692` | **PASS** |
| **Mean** | **`457.7s` (`7.6 min`)** | **`0.9913`** | **`0.9720`** | **`0.9753`** | **`5.52°` (`4.7×` < copy)** | **`0.9466`** | **`14.99°` (`3.2×` < copy)** | **`0.8410`** | **3/3 PASS** |

**Key Confirmation:** Keeping `w_floor = 1.0` (`w = 1.0 + 12.0 · M_union`) with **8-epoch cached masks** cuts `CF-Train` training time by **`2.84×`** (`1,300s → 457.7s` per seed) while reproducing `v14`'s `5.5°` Step-5 / `15.0°` Step-10 rigid-body torque physics verbatim!

---

## 3. Gates 1 & 2 — 4-Way Closed-Loop Planner Showdown (`colab_v16_planner_cem.csv`, 3-Seed Means)

### Suite B: `rotation_stress_10` (`init_ori_err = 80.73°`, `init_dist = 0.9180`)

| Controller | `ori_err_reduction_pct` (Gate `>=40%`) | `final_ori_err_deg` (Gate `<=45°`) | `min_ori_err_deg` | `block_dist_reduction_pct` | `eval_sec` (10 eps) | Gate 1 Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cem_h6_greedy` (`v14` baseline) | `20.90%` (`19.7 / 5.0 / 38.0`) | `63.86°` (`64.9 / 76.7 / 50.1`) | `48.31°` | `67.72%` | `77.3s` | 0/3 FAIL |
| **`mppi_h12_terminal`** | **`57.10%` (`54.2 / 60.0 / 57.1`)** | **`34.64°` (`37.0 / 32.3 / 34.7`)** | **`27.58°`** | **`82.96%`** | `194.7s` | **3/3 SMASHING PASS!** |
| `imagination_policy_only` (zero search) | `42.16%` (`29.6 / 45.2 / 51.7`) | `46.69°` (`56.8 / 44.3 / 39.0`) | `28.35°` | `24.96%` | **`2.5s` (`30×` faster)** | 0/3 FAIL (2/3 rot) |
| `imagination_policy_mppi` (hybrid) | `44.08%` (`63.4 / 30.9 / 38.0`) | `45.15°` (`29.6 / 55.8 / 50.1`) | `29.96°` | `77.82%` | `215.8s` | 1/3 PASS (near-miss `0.15°`) |

### Suite A: `standard_15` (`init_dist = 1.4944`, `init_ori_err = 48.81°`, Gate 2: `>= 75%` Dist Reduction)

| Controller | `block_dist_reduction_pct` (Gate `>=75%`) | `final_block_dist` | `min_block_dist` | `final_ori_err_deg` | `ori_err_reduction_pct` | Gate 2 Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cem_h6_greedy` (`v14` baseline) | `83.04%` (`88.2 / 77.7 / 83.2`) | `0.2535` | `0.1224` | `53.87°` | `-10.37%` (worse!) | 3/3 PASS |
| **`mppi_h12_terminal`** | **`83.20%` (`88.1 / 82.8 / 78.7`)** | `0.2511` | `0.1764` | **`38.65°`** | **`+20.81%`** | **3/3 PASS** |
| `imagination_policy_only` (zero search) | `71.23%` (`70.6 / 76.2 / 66.9`) | `0.4300` | `0.2172` | `50.19°` | `-2.82%` | 1/3 FAIL |
| **`imagination_policy_mppi`** | **`88.73%` (`88.0 / 92.0 / 86.2`)** 🏆 | **`0.1684`** | **`0.1111`** | **`30.43°`** 🏆 | **`+37.65%`** 🏆 | **3/3 PASS (NEW RECORD!)** |

---

## 4. Visual Audit & Mechanistic Analysis (`colab_v16_reorientation_strips.png`)

1. **Visual Proof of Non-Convex Reorientation (`colab_v16_reorientation_strips.png`):**
   - **Rotation-Stress Task 0 (`100°` initial error, completely mismatched background wave & flashing corner clutter):** `cem_h6_greedy` stalls on the wrong side of the T-bar at **`71°`** from `t = 4` through `t = 20`. Both **`mppi_h12_terminal`** and **`imagination_policy_mppi`** smoothly sweep around the T-block and lock it into **`3°` alignment** (`100° → 48° → 3°`) matching both position and orientation!
   - **Rotation-Stress Task 1 (`43°` initial error):** `cem_h6_greedy` pushes from the wrong side, rotating the T-block *away* from the target (`43° → 90° → 91°`). **`mppi_h12_terminal`** orbits cleanly to the top flank and finishes at **`7°` error** (`imagination_policy_mppi`: **`10°`**)!
2. **Why `mppi_h12_terminal` Swept 3/3 on `rotation_stress_10` (`57.1%` / `34.6°`) While `imagination_policy_mppi` Set the All-Time Record on `standard_15` (`88.73%` / `30.4°`):**
   - **Decisive Proof of the Planner Bottleneck:** Changing **nothing** in the frozen world model and replacing greedy `H = 6` CEM with terminal-weighted `H = 12` MPPI (`0` cost on steps 1–6 + AR(1) correlated trajectories + orbital arcs) jumped rotation error reduction by **`+36.2 percentage points` (`20.9% → 57.1%`)**, cut final angle error nearly in half (`63.9° → 34.6°`), and jumped translation reduction on `rotation_stress_10` from `67.7% → 83.0%` across **3/3 seeds**!
   - **Policy-Bias vs. Exploration Trade-Off:** Warm-starting `36/128` MPPI samples around the hindsight+imagination policy (`imagination_policy_mppi`) smashed our all-time `standard_15` record (**`88.73%` dist reduction, `30.4°` final angle**, Seed 1 reaching **`92.0%` / `20.1°`**!) because direct pushing matches the training buffer distribution. On extreme non-convex `rotation_stress_10` orbits (where the pusher must back away against the hindsight prior), allocating `36` samples to the hindsight-anchored policy reduced orbital exploration variance on seeds 1–2 (`55.8° / 50.1°` vs `32.3° / 34.7°` for pure `mppi_h12_terminal`).
   - **Zero-Search Imagination Policy Speed:** Even with **zero test-time search** (`2.5s` vs `77.3s` — **`30×` faster**), `imagination_policy_only` beat `cem_h6_greedy` on `rotation_stress_10` (`42.2%` vs `20.9%`, `46.7°` vs `63.9°`), confirming genuine orientation signal flows through differentiable frozen-WM rollouts!

---

## 5. Final Verdict

- **Gate 0 (Cached `5.5°` World Model):** **3/3 PASS** (`5.52°` at `h=5`, `14.99°` at `h=10`, `2.84×` faster than `v14`).
- **Gate 1 (`rotation_stress_10` `>= 40%` & `<= 45°`):** **3/3 PASS (`mppi_h12_terminal`: `57.10%` reduction, `34.64°` final angle — `+36.2 pts` / `-29.2°` over greedy CEM!)**.
- **Gate 2 (`standard_15` `>= 75%`):** **3/3 PASS (`mppi_h12_terminal`: `83.20%`; `imagination_policy_mppi`: NEW RECORD `88.73%` & `30.43°`!)**.

Both major gaps identified after `v1.0.0` are now thoroughly closed (`v15B` + `v16`)—ready to publish **Release `v2.0.0`** (`REPORT.md`, `paper/main.tex`, `paper/JEPA_Distractor_WorldModels_v2.pdf`, `master_paper_figure.png`, GitHub Release `v2.0.0`, and Zenodo New Version)!
