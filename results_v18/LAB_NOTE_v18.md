# LAB_NOTE_v18.md — First Multi-Domain 3D Proof: Zero-Supervision `M(F)` Transfers to MuJoCo `reacher-hard` Over Unseen Panning Real Photos (`bg_to_ctrl = 0.042`, `Tip R² = 0.931`, `+31.3 pts` MPPI vs. Raw DINO-WM; `64.2%` vs. `65.0%` Gate Near-Miss)

**Date:** 2026-12-24  
**Hardware:** Google Colab **L4 GPU** (3 seeds `0, 1, 2`; `dm_control` installed via `--no-deps` to bypass Python 3.12 `labmaze` build failure)  
**Notebook:** [`notebooks/v18_colab_a100_mujoco_dmcontrol.ipynb`](../notebooks/v18_colab_a100_mujoco_dmcontrol.ipynb) *(generator: [`scripts/build_v18_a100_mujoco_dmcontrol.py`](../scripts/build_v18_a100_mujoco_dmcontrol.py))*  
**Artifacts:** [`results_v18/colab_v18_openloop.csv`](colab_v18_openloop.csv), [`results_v18/colab_v18_horizon_curves.csv`](colab_v18_horizon_curves.csv), [`results_v18/colab_v18_mppi.csv`](colab_v18_mppi.csv), [`results_v18/colab_v18_mujoco_masks.png`](colab_v18_mujoco_masks.png), [`results_v18/colab_v18_trajectory_strips.png`](colab_v18_trajectory_strips.png), [`results_v18/colab_v18_dashboard.png`](colab_v18_dashboard.png)  
**Drive Folder (includes `.pt` checkpoints & `v18_natural_bgs.npz`):** `results_v18` (`1FTSNLSgJUEg6hzPe6tzkMLHMF7U5Uo0C`)

---

## 1. Hypothesis & Setup (Closing the 2D PushT-Only Reviewer Gap)

Every physics test in `v1–v17` used 2D PushT. `v18` transfers the exact zero-supervision recipe — **2-frame `SpatialViTWM2Frame` (`dim=256`, `depth=6`, `heads=8`) + intermediate `DINOv2-base` Layer 6 (`336px → 12×12`, `144` tokens, `PCA-96`) + `M(F) = Var_a[P(F_{t-1}, F_t, a)]` + `w = 1.0 + 8.0 * M_union` (`w_floor = 1.0`, `v15B` fix) + `H=10` terminal-weighted MPPI** — straight onto an **articulated 3D MuJoCo robotic arm (`dm_control` `reacher-hard`)** composited over **unseen panning real natural photos (`frgfm/imagenette` 320px)**.

- **Data:** `1,000` train / `100` held-out test episodes (`EP_LEN = 25`, `ACTION_REPEAT = 2`), composited over `300` train / `50` strictly held-out validation real photos (`460×460` panning crop).
- **Zero Goal-Marker Leakage:** Target dot alpha is `0.0`. For closed-loop MPPI (`20` reachable 3D goals, `20` control steps, `H=10`, `128` samples, `3` iters, AR(1) `β=0.65`, `TERM_WEIGHTS_10 = [0, 0, 0, 0, 0.2, 0.4, 0.7, 1.1, 1.7, 3.5]`), the goal image `I_goal` is rendered on a **completely different unseen real photo** than the live episode.
- **Training:** `35` epochs, `ROLL_H = 3`, `WARMUP_EP = 7`, `REFRESH_EVERY = 7`, `BATCH_EPS = 16`, `SAMPLES_PER_EP = 4`, AdamW `lr = 1e-3`, Cosine schedule.
- **Arms:** `vit12_l6_uniform` (uniform latent MSE) vs. `vit12_l6_cf_train_w1` (cached CF-Train with `w_floor = 1.0`, `cf_alpha = 8.0`).
- **Pre-Registered Falsification Gates (Zero Goalpost Moving):**
  - **Gate 1 (Real-Photo Rejection):** `bg_to_ctrl_ratio <= 0.15` (measured strictly against MuJoCo ground-truth segmentation mask on held-out episodes).
  - **Gate 2 (Open-Loop 3D Articulated Physics):** `tip_r2_h5 >= 0.85` AND `joint_r2_h5 >= 0.80` (vs. `static_copy_baseline`).
  - **Gate 3 (Closed-Loop 3D Control):** `CF-Masked MPPI` beats `std_dinowm_raw_patch` by **`>= +20 percentage points`** AND achieves **`tip_dist_reduction_pct >= 65%`**.

---

## 2. Quantitative Results (`3 Seeds: 0, 1, 2`, Colab L4)

### A. Open-Loop 3D Kinematics & Real-Photo Mask Precision (`colab_v18_openloop.csv`)

| Arm | Seed | `train_sec` | `joint_r2_h5` | `joint_r2_h10` | `tip_r2_h5` | `tip_r2_h10` | `joint_mae_h5` (copy) | `tip_cm_h5` / `h10` | `ctrl_mask` / `bg_mask` | `bg_to_ctrl` | G1 / G2 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `vit12_l6_uniform` | `0` | `170.9` | `0.8590` | `0.6789` | `0.9120` | `0.8273` | `14.37°` (`21.70°`) | `4.10` / `6.67` | `0.3635` / `0.0162` | `0.0446` | ✅ / ✅ |
| `vit12_l6_uniform` | `1` | `169.3` | `0.8736` | `0.7372` | `0.9139` | `0.8483` | `12.94°` (`21.70°`) | `3.81` / `6.03` | `0.3740` / `0.0139` | `0.0373` | ✅ / ✅ |
| `vit12_l6_uniform` | `2` | `170.1` | `0.8736` | `0.7333` | `0.9221` | `0.8434` | `12.90°` (`21.70°`) | `3.63` / `6.11` | `0.3917` / `0.0139` | `0.0356` | ✅ / ✅ |
| **`vit12_l6_uniform` Mean ± SD** | **3** | **`170.1 ± 0.8`** | **`0.8687 ± 0.0084`** | **`0.7165 ± 0.0326`** | **`0.9160 ± 0.0054`** | **`0.8397 ± 0.0110`** | **`13.40° ± 0.84°`** | **`3.85` / `6.27`** | **`0.3764` / `0.0147`** | **`0.0392 ± 0.0048`** | **3/3 / 3/3** |
| `vit12_l6_cf_train_w1` | `0` | `248.5` | `0.9002` | `0.7990` | `0.9309` | `0.8795` | `10.75°` (`21.70°`) | `3.25` / `5.11` | `0.3689` / `0.0167` | `0.0453` | ✅ / ✅ |
| `vit12_l6_cf_train_w1` | `1` | `248.5` | `0.9070` | `0.8144` | `0.9320` | `0.8780` | `10.09°` (`21.70°`) | `3.10` / `5.16` | `0.3797` / `0.0155` | `0.0407` | ✅ / ✅ |
| `vit12_l6_cf_train_w1` | `2` | `248.5` | `0.9074` | `0.8329` | `0.9288` | `0.8889` | `9.97°` (`21.70°`) | `3.23` / `4.91` | `0.4048` / `0.0158` | `0.0390` | ✅ / ✅ |
| **`vit12_l6_cf_train_w1` Mean ± SD** | **3** | **`248.5 ± 0.0`** | **`0.9049 ± 0.0040`** | **`0.8154 ± 0.0170`** | **`0.9306 ± 0.0016`** | **`0.8821 ± 0.0059`** | **`10.27° ± 0.42°`** | **`3.19` / `5.06`** | **`0.3845` / `0.0160`** | **`0.0417 ± 0.0033`** | **3/3 / 3/3** |

*Note:* `cf_train_w1` improves **every single open-loop kinematic metric on 3/3 seeds** over `uniform` (`+3.62 pts` `joint_r2_h5`, **`+9.89 pts` `joint_r2_h10`**, `-3.13°` `joint_mae_h5`, `-1.21 cm` `tip_cm_h10`) at a `1.46×` training-time cost (`248.5s` vs `170.1s` on L4).

### B. Open-Loop Horizon Decay (3-Seed Means, `colab_v18_horizon_curves.csv`)

| Horizon `h` | `uniform` Joint R² | `cf_train_w1` Joint R² | `static_copy` Joint R² | `uniform` Tip R² | `cf_train_w1` Tip R² | `static_copy` Tip R² | `cf_train_w1` Joint MAE / Tip cm |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `h = 1` | `0.9558` | **`0.9577`** | `0.9510` | `0.9681` | **`0.9689`** | `0.9639` | `4.50°` / `1.65 cm` |
| `h = 2` | `0.9269` | **`0.9350`** | `0.9032` | `0.9441` | **`0.9475`** | `0.9256` | `6.22°` / `2.12 cm` |
| `h = 3` | `0.9132` | **`0.9282`** | `0.8634` | `0.9365` | **`0.9423`** | `0.8887` | `7.69°` / `2.48 cm` |
| `h = 5` | `0.8687` | **`0.9049`** | `0.7678` | `0.9160` | **`0.9306`** | `0.7856` | `10.27°` / `3.19 cm` |
| `h = 7` | `0.8068` | **`0.8727`** | `0.6624` | `0.8859` | **`0.9125`** | `0.6677` | `12.63°` / `4.08 cm` |
| `h = 10` | `0.7165` | **`0.8154`** | `0.5074` | `0.8397` | **`0.8821`** | `0.4685` | `16.84°` / `5.06 cm` |

### C. Closed-Loop `H=10` Terminal MPPI Under Unseen Mismatched Real Photos (`colab_v18_mppi.csv`)

| Controller | Arm | Seed | `mppi_sec` | `init_cm` | `final_cm` | `min_cm` | `tip_red_%` (`min_red_%`) | `final_joint_err` | `Δ vs raw` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `std_dinowm_raw_patch` | `uniform` | `0` | `254.4` | `24.57` | `16.61` | `8.48` | `32.41%` (`65.49%`) | `58.70°` | — |
| `std_dinowm_raw_patch` | `uniform` | `1` | `254.4` | `24.57` | `17.17` | `9.26` | `30.14%` (`62.31%`) | `66.42°` | — |
| `std_dinowm_raw_patch` | `uniform` | `2` | `254.4` | `24.57` | `15.68` | `8.14` | `36.21%` (`66.87%`) | `49.07°` | — |
| **`std_dinowm_raw_patch` Mean ± SD** | — | **3** | **`254.4 ± 0.0`** | **`24.57`** | **`16.49 ± 0.75`** | **`8.63 ± 0.57`** | **`32.92% ± 3.07%`** (`64.89%`) | **`58.06° ± 8.69°`** | — |
| `uniform_cf_mask_mppi` | `uniform` | `0` | `256.4` | `24.57` | `8.86` | `5.40` | `63.96%` (`78.02%`) | `30.47°` | **`+31.55 pts`** |
| `uniform_cf_mask_mppi` | `uniform` | `1` | `256.4` | `24.57` | `12.16` | `8.19` | `50.51%` (`66.67%`) | `32.40°` | **`+20.37 pts`** |
| `uniform_cf_mask_mppi` | `uniform` | `2` | `256.5` | `24.57` | `8.81` | `5.57` | `64.14%` (`77.33%`) | `37.91°` | **`+27.93 pts`** |
| **`uniform_cf_mask_mppi` Mean ± SD** | — | **3** | **`256.4 ± 0.1`** | **`24.57`** | **`9.94 ± 1.92`** | **`6.39 ± 1.56`** | **`59.54% ± 7.82%`** (`74.01%`) | **`33.59° ± 3.86°`** | **`+26.62 ± 5.70 pts`** |
| `cf_train_w1_cf_mask_mppi` | `cf_train_w1` | `0` | `256.3` | `24.57` | `10.23` | `6.88` | `58.36%` (`72.00%`) | `31.64°` | **`+25.95 pts`** |
| `cf_train_w1_cf_mask_mppi` | `cf_train_w1` | `1` | `256.1` | `24.57` | `11.91` | `6.87` | `51.53%` (`72.04%`) | `32.35°` | **`+21.39 pts`** |
| `cf_train_w1_cf_mask_mppi` | `cf_train_w1` | `2` | `256.3` | `24.57` | **`4.26`** | **`2.63`** | **`82.65%`** (`89.30%`) | **`17.11°`** | **`+46.44 pts`** |
| **`cf_train_w1_cf_mask_mppi` Mean ± SD** | — | **3** | **`256.2 ± 0.1`** | **`24.57`** | **`8.80 ± 4.02`** | **`5.46 ± 2.45`** | **`64.18% ± 16.36%`** (`77.78%`) | **`27.03° ± 8.60°`** | **`+31.26 ± 13.34 pts`** |

---

## 3. Candid Gate Verdict (Strict, Un-Moved Bars)

| Gate | Pre-Registered Bar | Measured Result (`cf_train_w1` / `uniform`) | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1 (Real-Photo Rejection)** | `bg_to_ctrl_ratio <= 0.15` | `0.0417 ± 0.0033` / `0.0392 ± 0.0048` (~`24×` quieter on unseen real photos than on the 3D robot arm!) | **3/3 PASS ✅** |
| **Gate 2 (Open-Loop 3D Physics)** | `tip_r2_h5 >= 0.85` AND `joint_r2_h5 >= 0.80` | `0.9306` / `0.9049` (`uniform`: `0.9160` / `0.8687`; `static_copy`: `0.7856` / `0.7678`) | **3/3 PASS ✅** |
| **Gate 3A (Margin vs. Raw DINO-WM)** | `Δ >= +20.0 pts` | **`+31.26 pts`** (`+25.95 / +21.39 / +46.44`); `uniform_cf_mask_mppi`: **`+26.62 pts`** (`+31.55 / +20.37 / +27.93`) | **3/3 PASS ✅** |
| **Gate 3B (Absolute Tip Reduction)** | `tip_dist_reduction_pct >= 65.0%` | **`64.18%`** (`58.36 / 51.53 / 82.65`, **missed mean bar by `0.82 pts`**, `1/3` seeds `>= 65%`; `uniform_cf_mask_mppi`: `59.54%`, `0/3`) | **PARTIAL / NEAR-MISS ⚠️** |

**Overall:** **2/3 Full 3/3 Gate Passes + Gate 3 Partial Pass** (3/3 beat raw DINO-WM by `> +20 pts` and cut joint error more than in half from `58.06°` → `27.03°`, while the final-step absolute distance reduction fell `0.82 pts` short of `65.0%` due to end-of-episode oscillation/overshoot).

---

## 4. Visual Audit & Key Diagnostics

1. **`colab_v18_mujoco_masks.png` — Clean Zero-Label 3D Arm Isolation:** Across all 4 held-out episodes overlaid on complex unseen boombox/stereo photos (including high-contrast text `"Radiograbador San"` and orange circular speaker trim in Ep 27 matching the arm's orange hue!), `M(F)` blacks out the entire panning photo (`bg_mask_mean = 0.0160`) and isolates the controllable distal forearm/tip of the 2-link arm. **Important nuance:** `M(F)` focuses heaviest energy on the high-velocity distal forearm/tip (`ctrl_mask_mean = 0.3845`) rather than uniformly illuminating the near-pivot base link (since distal tokens undergo much larger action-induced displacement).
2. **`colab_v18_trajectory_strips.png` — Why `min_cm` Beats `final_cm` (`5.46 cm` vs `8.80 cm`):**
   - **G0 (`std_dinowm_raw` vs `cf_train_w1_cf`):** Raw DINO-WM wanders wildly away (`t=5: 34.0 cm`, `t=10: 31.0 cm`, `t=15: 23.2 cm`) before accidentally sweeping near the goal at `t=20` (`5.2 cm`). `cf_train_w1_cf` drives smoothly and monotonically down (`19.5 → 14.6 → 7.8 → 4.8 → 5.5 cm`), slightly bouncing at `t=20`.
   - **G1:** Raw DINO-WM completely loses the arm over the dark cassette deck photo (`22.0 → 18.7 → 21.7 → 24.5 → 35.8 cm` divergence!). `cf_train_w1_cf` locks straight onto the goal arm pose (`22.0 → 16.1 → 8.8 → 0.5 cm` at `t=15` → `1.6 cm` at `t=20`), visually proving true cross-background pose matching with zero target dot.
3. **Overshoot & Variance Diagnosis (Next Leverage Point, Not Retuning `v18`):** Across all 3 seeds, `cf_train_w1_cf_mask_mppi` achieves **`77.78%` peak (`min_tip_dist`) reduction (`5.46 cm`)** vs **`64.18%` final (`8.80 cm`)** — a `13.6 pt` overshoot/ringing gap caused by zero velocity damping at `t=15..20` in torque-controlled `reacher-hard` (and reflected in high cross-seed SD `±16.36%`: `58.36 / 51.53 / 82.65`). Adding a modest action-smoothness/zero-velocity terminal penalty or 2-frame damping cost in a future `v18B` (without changing `v18`'s recorded numbers) is the obvious engineering test.

---

## 5. Honest Producer-Critical Summary for `v3.0.0`

- **What `v18` genuinely proves:** Our zero-supervision counterfactual-sensitivity pipeline (`M(F)` + Layer-6 DINOv2 + `336px → 12×12` pooling + `w_floor = 1.0` + terminal MPPI) is **not** a 2D PushT fluke. On an articulated 3D MuJoCo robot arm over unseen panning real photos with zero goal-dot leakage, it rejects real photos `24×` (`bg_to_ctrl = 0.0417`), holds `Tip R² = 0.882` and `Joint R² = 0.815` at `h=10`, beats raw DINO-WM by **`+31.26 pts` on 3/3 seeds**, and cuts final joint error from `58.06°` to `27.03°`.
- **What `v18` does NOT yet prove:** Final-step absolute tip-distance reduction averaged `64.18%` (just under the `65.0%` bar, with `16.4%` SD across 3 seeds), so `v3.0.0` must report Gate 3B as an **honest near-miss (`64.18%` final / `77.78%` peak)** alongside the `20`-goal evaluation noise — not claim a clean `3/3` sweep of all gates.
- **Measured L4 Timing (for future budgets):** `vit12_l6_uniform` train `170.1s`/seed (`2.8m`), `vit12_l6_cf_train_w1` train `248.5s`/seed (`4.1m`), `H=10` MPPI (`20` goals, `144` tok) `256.2s`/seed (`4.3m`).
