# LAB_NOTE_v18b.md — Zero-Proprioception Latent-Braking MPPI Falsified (`-11.06 pts` on Paired `heldout_fresh_12`), While Undamped `v18` Smashes Fresh 3D MuJoCo Goals (`77.97%` / `19.01°`, 3/3 > 73%!)

**Date:** 2026-12-24  
**Hardware:** Google Colab **A100 GPU** (zero retraining — reuses frozen `v18_mujoco_cf_seed{0,1,2}.pt` checkpoints & `val_bgs` from `results_v18/`)  
**Notebook:** [`notebooks/v18b_colab_l4_mujoco_braking.ipynb`](../notebooks/v18b_colab_l4_mujoco_braking.ipynb) *(generator: [`scripts/build_v18b_colab_mujoco_braking.py`](../scripts/build_v18b_colab_mujoco_braking.py))*  
**Artifacts:** [`results_v18b/colab_v18b_mppi.csv`](colab_v18b_mppi.csv), [`results_v18b/colab_v18b_settling_curves.csv`](colab_v18b_settling_curves.csv), [`results_v18b/colab_v18b_trajectory_strips.png`](colab_v18b_trajectory_strips.png), [`results_v18b/colab_v18b_dashboard.png`](colab_v18b_dashboard.png)  
**Drive Folder:** `results_v18b` (`14YBIVoKDmNdkjbw1Ag9mlebcchUg6vLa`)

---

## 1. Hypothesis & Pre-Registered Gates

In `v18`, `cf_train_w1_cf_mask_mppi` hit **`77.78%` peak (`5.46 cm`)** tip-distance reduction on 3D MuJoCo `reacher-hard` over unseen panning real photos, yet finished at **`64.18%` (`8.80 cm`, `3.34 cm` overshoot gap)** — missing Gate 3B (`>= 65.0%`) by `0.82 pts`.

`v18B` tested **one single, fixed, zero-proprioception braking fix** (no sweeping, no simulator joint velocities):
- Terminal CF-masked latent-velocity penalty: `VEL_WEIGHTS_10 = [0, 0, 0, 0, 0, 0, 0, 0.40, 0.80, 1.60]` on `||w_m · (f_h - f_{h-1})||₁`.
- Terminal torque penalty: `0.05 * mean(a_{7:10}²)`.

**Pre-Registered Gates (Zero Goalpost Moving):**
- **Gate B1 (Overshoot Reduction):** `overshoot_gap_cm = final - min` shrinks by **`>= 30%`** vs. undamped on `v18_orig_20` (ref `3.34 cm`) **AND** improves vs. undamped on the paired `heldout_fresh_12` suite.
- **Gate B2 (Held-Out Settling):** `latent_brake` beats `undamped` on `heldout_fresh_12` final `tip_dist_reduction_pct` **AND** reaches **`>= 65.0%`** on `v18_orig_20`.

> **Data-Integrity Audit Note (`v18_orig_20` Checksum Mismatch):** `colab_v18b_mppi.csv` recorded `init_tip_dist_cm = 23.48 cm` for `v18_orig_20` rather than `v18`'s `24.57 cm`, and the captured `ORIG20 G0` strip started at `36.1 cm` on a different photo than `v18`'s `19.5 cm` G0. Therefore **`v18_orig_20` is NOT a strict 1-to-1 paired match with `v18`**, and **the strictly paired, same-session `heldout_fresh_12` suite (`init_tip_dist_cm = 22.70 cm` identical across both arms and all 3 seeds) is treated as the primary scientific test.**

---

## 2. Quantitative Results (`3 Seeds: 0, 1, 2`, Colab A100)

| Suite | Controller | Seed | `mppi_sec` | `init_cm` | `final_cm` | `min_cm` | `gap_cm` | `final_red_%` | `peak_red_%` | `joint_err` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`heldout_fresh_12`** *(paired)* | `cf_train_w1_undamped` | `0` | `64.0` | `22.70` | `6.11` | `3.77` | `2.34` | `73.09%` | `83.39%` | `24.13°` |
| **`heldout_fresh_12`** *(paired)* | `cf_train_w1_undamped` | `1` | `63.8` | `22.70` | `3.83` | `2.02` | `1.81` | `83.14%` | `91.11%` | `19.61°` |
| **`heldout_fresh_12`** *(paired)* | `cf_train_w1_undamped` | `2` | `63.7` | `22.70` | `5.06` | `2.85` | `2.21` | `77.69%` | `87.45%` | `13.28°` |
| **`heldout_fresh_12` Mean ± SD** | **`cf_train_w1_undamped`** | **3** | **`63.8 ± 0.2`** | **`22.70`** | **`5.00 ± 1.14`** | **`2.88 ± 0.88`** | **`2.12 ± 0.28`** | **`77.97% ± 5.03%`** | **`87.32% ± 3.86%`** | **`19.01° ± 5.45°`** |
| `heldout_fresh_12` *(paired)* | `cf_train_w1_latent_brake` | `0` | `64.1` | `22.70` | `8.63` | `6.01` | `2.63` | `61.97%` | `73.55%` | `33.25°` |
| `heldout_fresh_12` *(paired)* | `cf_train_w1_latent_brake` | `1` | `63.9` | `22.70` | `7.16` | `5.18` | `1.97` | `68.48%` | `77.17%` | `33.54°` |
| `heldout_fresh_12` *(paired)* | `cf_train_w1_latent_brake` | `2` | `64.2` | `22.70` | `6.75` | `4.68` | `2.07` | `70.27%` | `79.39%` | `21.41°` |
| **`heldout_fresh_12` Mean ± SD** | **`cf_train_w1_latent_brake`** | **3** | **`64.1 ± 0.2`** | **`22.70`** | **`7.51 ± 0.99`** | **`5.29 ± 0.67`** | **`2.22 ± 0.36`** | **`66.91% ± 4.37%`** | **`76.70% ± 2.95%`** | **`29.40° ± 6.92°`** |
| `v18_orig_20` *(unpaired ref*)* | `cf_train_w1_latent_brake` | `0` | `107.0` | `23.48` | `8.61` | `7.25` | `1.37` | `63.31%` | `69.13%` | `32.93°` |
| `v18_orig_20` *(unpaired ref*)* | `cf_train_w1_latent_brake` | `1` | `107.1` | `23.48` | `10.17` | `8.24` | `1.93` | `56.67%` | `64.91%` | `40.17°` |
| `v18_orig_20` *(unpaired ref*)* | `cf_train_w1_latent_brake` | `2` | `106.6` | `23.48` | `9.35` | `7.28` | `2.07` | `60.18%` | `69.00%` | `31.85°` |
| **`v18_orig_20` Mean ± SD** | **`cf_train_w1_latent_brake`** | **3** | **`106.9 ± 0.3`** | **`23.48`** | **`9.38 ± 0.78`** | **`7.59 ± 0.56`** | **`1.79 ± 0.37`** | **`60.05% ± 3.32%`** | **`67.68% ± 2.40%`** | **`34.98° ± 4.52°`** |

*(\*Unpaired note: frozen `v18` `cf_train_w1_undamped` reference was `init = 24.57 cm`, `final = 8.80 cm`, `min = 5.46 cm`, `gap = 3.34 cm`, `final_red = 64.18%`, `peak_red = 77.78%`, `joint_err = 27.03°`.)*

---

## 3. Candid Gate Verdict & Two Major Findings

| Gate | Pre-Registered Bar | Measured Result | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate B1 (Overshoot Reduction)** | `ORIG20` drop `>= 30%` **AND** `FRESH12` `Δgap < 0` | `ORIG20`: `3.34 → 1.79 cm` (`-46.4%`, unpaired & only via early stalling!); **`FRESH12`: `2.12 → 2.22 cm` (`+0.10 cm` WORSE!)** | **FAIL ❌** |
| **Gate B2 (Held-Out Settling)** | `FRESH12` `Δred > 0` **AND** `ORIG20` `>= 65.0%` | **`FRESH12`: `77.97% → 66.91%` (`-11.07 pts` WORSE!)**; `ORIG20`: `60.05%` (`-4.13 pts`) | **FAIL ❌** |

### Why Latent Braking Failed — Clearly Visible in `colab_v18b_dashboard.png`
1. **Premature stalling ("lazy arrival"):** Because `VEL_WEIGHTS_10 = [0.40, 0.80, 1.60]` penalized *all* latent motion on the last 3 imagined steps (`h = 7..9`), MPPI slowed down **starting at `t=4`** before ever reaching the target pose. On `heldout_fresh_12`, `undamped` plunged cleanly from `22.7 cm → 5.2 cm` by `t=10` and held flat to `5.00 cm` (`t=20`), whereas `latent_brake` flattened out prematurely at `7.0–7.5 cm` and worsened final joint error by **`+10.39°` (`19.01° → 29.40°`)**.
2. **Lesson:** Unconditional velocity penalties fight pose arrival whenever the arm hasn't reached the goal yet. If braking is ever revisited, it must be **goal-distance-gated** (active *only* once the latent distance is already small), not unconditional.

### Unexpected Silver Lining: Frozen Undamped `v18` Crushes Fresh 3D MuJoCo Goals!
Even while cleanly falsifying `latent_brake`, the anti-overfitting `heldout_fresh_12` suite delivered the strongest 3D validation result of the entire project:
- The **frozen, unmodified `v18` `cf_train_w1` model (undamped)** hit **`77.97% ± 5.03%`** final tip-distance reduction (**`3/3` seeds `>= 73%`**: `73.09% / 83.14% / 77.69%`), **`87.32%` peak (`2.88 cm`)**, **`5.00 cm` final**, and **`19.01° ± 5.45°` joint error** on unseen mismatched panning real photos with zero goal-dot leakage!
- **Visual proof (`colab_v18b_trajectory_strips.png`):** On `FRESH G1`, both controllers lock the arm tightly against the goal pose across completely different stereo/boombox photos (`undamped`: `14.8 → 0.8 cm` at `t=10` → `2.2 cm` at `t=20` vs. `brake`: `3.6 cm`). On `ORIG20 G0 BRAKE`, even a `36.1 cm` initial distance converges straight to **`1.3 cm` at `t=20`**.

---

## 4. Measured Colab A100 Timing (Zero-Retraining MPPI)

- `12` goals × `1` arm (`144` tok, `H=10` MPPI): **`63.9s` (`5.33s`/goal on A100 — `2.40×` faster than L4's `12.81s`/goal)**
- `20` goals × `1` arm: **`106.9s` (`1.78m`/seed)**
- Total `v18B` evaluation compute (132 total goals, zero training): **`~9.6 min`** on A100.
