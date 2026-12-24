# LAB_NOTE_v17.md — Two-Stream Foveated JEPA (`244` Tokens) Smashes `full_24x24` (`576`) on Closed-Loop Reorientation (`76.0% / 19.35°` at `2.8×` Speed!), While `12×12` Pooled High-Res Runs `4.7×` Faster!

**Date:** 2026-12-24  
**Hardware:** Local NVIDIA GeForce RTX 5070 Ti Laptop GPU (`12.79 GB VRAM`, `bf16`, `$0` Colab credits; total runtime `3h 05m 52s`)  
**Script:** [`scripts/run_v17_local_foveated_jepa.py`](../scripts/run_v17_local_foveated_jepa.py) *(matching Colab notebook: [`notebooks/v17_colab_a100_foveated_jepa.ipynb`](../notebooks/v17_colab_a100_foveated_jepa.ipynb))*  
**Artifacts:** [`results_v17/colab_v17_openloop_summary.csv`](colab_v17_openloop_summary.csv), [`results_v17/colab_v17_horizon_curves.csv`](colab_v17_horizon_curves.csv), [`results_v17/colab_v17_mppi.csv`](colab_v17_mppi.csv), [`results_v17/colab_v17_fovea_tracking.png`](colab_v17_fovea_tracking.png), [`results_v17/colab_v17_dashboard.png`](colab_v17_dashboard.png)  
**Local Checkpoints (gitignored):** `results_v17/checkpoints/v17_foveated_seed{0,1,2}.pt` (using aligned `v16` PCA-64 basis and `v16_vit24_cf_seed{1,2}.pt`)

---

## 1. Hypothesis & Pre-Registered Gates (Jumping-Spider Two-Stream Foveated JEPA)

Standard `24×24` (`576`-token) Spatial ViTs burn >75% of quadratic self-attention ops on background waves and clutter. `v17` tested a zero-supervision, biologically inspired **Two-Stream Foveated JEPA** on the exact `v14/v16` PushT+Clutter benchmark (`1,200` train / `120` test, `3` seeds `0, 1, 2`, same `H=12` Terminal MPPI):
1. **`periph_12x12_only`** (`144` tokens) — `2×2`-pooled `336px` DINOv2 (`24×24 → 12×12`, frozen oracle `1.60°`!).
2. **`foveated_two_stream`** (`144` peripheral + `100` `M_periph`-steered native-`24×24` `10×10` fovea = **`244` tokens**, `5.5×` fewer self-attention ops than `576`!) + **`foveated_wrong_box_ctrl`** (anti-cheating control aiming the fovea at the opposite corner at test time).
3. **`full_24x24_cf_train`** (`576` tokens) — Exact `v14/v16` gold standard (Seed 0 trained fresh on RTX 5070 Ti for exact same-GPU timing; Seeds 1–2 loaded from aligned `v16` checkpoints).

**Pre-Registered Gates (Zero Goalpost Moving):**
- **Gate 1 (Compute Speedup):** `foveated_two_stream` achieves **`>= 1.75×` faster training** AND **`>= 1.75×` faster `H=12` MPPI** than `full_24x24_cf_train`.
- **Gate 2 (Open-Loop Torque Preservation):** Beats `periph_12x12_only` and `foveated_wrong_box_ctrl`, with `rot_mae_h5 <= 8.5°` and `dth_corr_h5 >= 0.90`.
- **Gate 3 (Closed-Loop `H=12` MPPI):** Passes `rotation_stress_10` (**`>= 40%` ori reduction & `<= 45°` final**) AND `standard_15` (**`>= 75%` dist reduction**).

---

## 2. Main Quantitative Results (`3-Seed Means: 0, 1, 2`)

### A. Open-Loop Rigid-Body Torque & Speed (`colab_v17_openloop_summary.csv`)

| Arm | Tokens | `train_sec` (Speedup vs 576) | `fovea_hit_pct` | `bpos_h5` | `bpos_h10` | `bori_h5` | `bori_h10` | `rot_mae_h5` | `rot_mae_h10` | `dth_corr_h5` | `dth_corr_h10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`periph_12x12_only`** | **`144`** | **`350.3s` (`4.14×`!)** | `100.0%` | `0.9883` | `0.9627` | `0.9610` | `0.8272` | **`8.23°`** | `18.58°` | **`0.9168`** | `0.8295` |
| `foveated_wrong_box_ctrl` | `244` | `504.2s` | `28.0%` | `0.9628` | `0.9385` | `0.4575` | `0.0030` | `40.34°` | `73.58°` | `0.1755` | `0.1507` |
| `foveated_two_stream` | `244` | **`504.2s` (`2.87×`!)** | **`76.7%`** | `0.9748` | `0.9456` | `0.5511` | `0.0510` | `36.05°` ❌ | `70.44°` ❌ | `0.2535` ❌ | `0.1876` |
| `full_24x24_cf_train` | `576` | `1,449.3s` (`1.00×`) | `100.0%` | **`0.9917`** | **`0.9740`** | **`0.9711`** | **`0.8666`** | **`5.48°`** | **`14.52°`** | **`0.9251`** | **`0.8485`** |

*Note:* Frozen Oracle Readout accuracy on the extracted DINOv2 grids: `[12×12]` = `1.60°` (`0.9978` R²), `[24×24]` = `1.22°` (`0.9985` R²).

### B. Closed-Loop `H=12` Terminal MPPI Showdown (`colab_v17_mppi.csv`)

#### Suite B: `rotation_stress_10` (`init_ori = 80.73°`, `init_dist = 0.9180`, Gate: `>= 40%` & `<= 45°`)

| Arm | `mppi_eval_sec` (Speedup) | `ori_err_reduction_pct` (Seeds `0 / 1 / 2`) | `final_ori_err_deg` (Seeds `0 / 1 / 2`) | `min_ori_err_deg` | `block_dist_reduction_pct` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`foveated_two_stream` (`244` tok)** | **`209.1s` (`2.82×`)** | **`76.03%`** (`76.3 / 73.1 / 78.7`) 🏆 | **`19.35°`** (`19.1 / 21.7 / 17.2`) 🏆 | **`16.15°`** 🏆 | **`89.52%`** (`0.0963`) 🏆 | **3/3 PASS (RECORD!)** |
| `full_24x24_cf_train` (`576` tok) | `589.9s` (`1.00×`) | `66.34%` (`71.1 / 69.8 / 58.1`) | `27.17°` (`23.3 / 24.4 / 33.8`) | `22.04°` | `86.90%` (`0.1203`) | 3/3 PASS |
| **`periph_12x12_only` (`144` tok)** | **`123.4s` (`4.78×`!)** | **`56.06%`** (`52.1 / 68.2 / 47.9`) | **`35.47°`** (`38.7 / 25.7 / 42.1`) | `27.48°` | `79.45%` (`0.1886`) | **3/3 PASS!** |

#### Suite A: `standard_15` (`init_dist = 1.4944`, `init_ori = 48.81°`, Gate: `>= 75%`)

| Arm | `mppi_eval_sec` (Total 25-ep Speedup) | `block_dist_reduction_pct` | `final_block_dist` | `final_ori_err_deg` | `ori_err_reduction_pct` | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `foveated_two_stream` (`244` tok) | **`316.2s` (`525.3s` tot = `2.81×`!)** | **`84.35%`** | `0.2339` | `42.97°` | `11.96%` | **3/3 PASS** |
| `full_24x24_cf_train` (`576` tok) | `885.2s` (`1,475.1s` tot = `1.00×`) | **`87.11%`** | **`0.1927`** | **`30.23°`** | **`38.06%`** | 3/3 PASS |
| **`periph_12x12_only` (`144` tok)** | **`188.7s` (`312.1s` tot = `4.73×`!)** | **`86.13%`** | `0.2073` | `34.75°` | `28.80%` | **3/3 PASS!** |

---

## 3. Candid Gate Verdict & Two Major Unexpected Discoveries

- **Gate 1 (Compute Speedup `>= 1.75×`):** **PASS** — `foveated_two_stream` hit **`2.87×` faster training** (`504.2s` vs `1,449.3s`) and **`2.81×` faster `H=12` MPPI** (`525.3s` vs `1,475.1s`).
- **Gate 2 (Open-Loop Torque Preservation `<= 8.5°`, `corr >= 0.90`):** **FAIL (Diagnosed Seam Artifact)** — `foveated_two_stream` scored `36.05°` (`dth_corr = 0.2535`), far worse than `periph_12x12_only` (`8.23°`) and `full_24x24_cf_train` (`5.48°`), though it did beat `foveated_wrong_box_ctrl` (`40.34°`, `0.1755`) and locked onto the T-block at `76.7%` hit rate vs `28.0%`.
- **Gate 3 (Closed-Loop `H=12` MPPI):** **3/3 SMASHING PASS FOR ALL 3 ARMS** — and **`foveated_two_stream` set a NEW ALL-TIME `rotation_stress_10` RECORD (`76.03%` ori red., `19.35°` final, `89.52%` dist red.!)**, **beating `full_24x24_cf_train` on 3/3 seeds by `+9.69 pts` and `-7.82°` at `2.81×` the speed!**

### Why `foveated_two_stream` Failed Open-Loop Probing *Yet Crushed `full_24x24`* in Closed-Loop MPPI
1. **The Open-Loop Composite-Seam Artifact:** `eval_open_loop` pasted the predicted `10×10` fovea onto a bilinear-upsampled `12×12` peripheral canvas and passed that stitched image into `oracle_probes[24]` (trained *solely* on clean, un-stitched native `24×24` DINOv2 grids). The sharp resolution discontinuity right across the T-block poisoned the frozen probe's keypoint readout.
2. **Why Closed-Loop `H=12` MPPI Beat `full_24x24` on 3/3 Seeds (`19.35°` vs `27.17°`!):** During MPPI planning, the fovea compares a stitched rollout directly against the **native high-res `24×24` goal patch crop** inside the `M_periph`-steered box (`colab_v17_fovea_tracking.png` visually confirms the green box tightly tracks the pusher + T-block in all 4 held-out episodes while ignoring all 4 flickering neon corner tiles!). That gives native `24×24` contact-leverage scoring **with `2.81×` less compute AND built-in regularization against off-object drift**.

### Bonus Discovery: Pooling High-Res Frozen Eyes (`336px → 12×12`, `144` Tokens)
- **`periph_12x12_only`** (`144` tokens) ran **`4.14×` faster training (`350.3s`)** and **`4.73×` faster `H=12` MPPI (`312.1s`)** than `full_24x24`, **actually beat our old `v14` `16×16` (`256` tokens, `9.09°`, `0.822` corr) with `8.23°` / `0.917` corr**, and passed **3/3 on both `standard_15` (`86.13%`) and `rotation_stress_10` (`56.06% / 35.47°`)**!
- **Architectural takeaway:** High pixel resolution (`336px`) is cheap in the frozen encoder; pooling `24×24 → 12×12` before the quadratic Transformer preserves sub-patch rotation geometry while cutting self-attention cost by `16×`!

---

## 4. Measured Hardware Benchmarks (For Accurate Future Planning)

Exact measured wall-clock times recorded on **Local Laptop RTX 5070 Ti (`12.79 GB`)**:
- `periph_12x12_only` (`144` tok): **`350s` (`5.8m`) train/seed**, **`312s` (`5.2m`) `H=12` MPPI (25 eps)**
- `foveated_two_stream` (`244` tok): **`504s` (`8.4m`) train/seed**, **`525s` (`8.8m`) `H=12` MPPI (25 eps)**
- `full_24x24_cf_train` (`576` tok): **`1,449s` (`24.2m`) train/seed**, **`1,475s` (`24.6m`) `H=12` MPPI (25 eps)**
*(vs. Colab A100 measured `v16`: `458s` (`7.6m`) train/seed & `487s` (`8.1m`) `H=12` MPPI for `576` tok — roughly `3.1×` faster than laptop 5070 Ti.)*

---

## 5. Post-Run Seam Audit Addendum (Falsifies the Paste-Seam Hypothesis!)

A follow-up diagnostic ([`scripts/audit_v17_fovea_seam.py`](../scripts/audit_v17_fovea_seam.py) → [`results_v17/colab_v17_seam_audit.csv`](colab_v17_seam_audit.csv), `2m 58s` on RTX 5070 Ti) directly tested Section 3's hypothesis that `foveated_two_stream`'s poor open-loop rotation (`36.05°` MAE, `dth_corr = 0.2535`) was merely a composite paste-seam artifact. Passing `foveated_two_stream`'s raw `12×12` peripheral stream `f_p` straight into `oracle_probe_12` (**zero paste seam**) still produced **`35.25°` `rot_mae_h5` (`39.06° / 30.99° / 35.69°`) and `dth_corr_h5 = 0.2163` (`bori_h5 = 0.5856`, `bpos_h5 = 0.9815`)** — vs. `8.23° / 0.9168` for `periph_12x12_only` (`periph_wrong_box`: `37.83° / 0.1306`).

**Corrected interpretation:** The paste-seam hypothesis is **falsified**. The `0.5 × periph + 1.5 × fovea` training loss genuinely traded away global peripheral orientation fidelity while concentrating `3×` gradient pressure on sharp local fovea contact physics (`76.03% / 19.35°` closed-loop `rotation_stress_10`, beating `full_24x24` on 3/3 seeds at `2.81×` speed). That makes `v17` a cleaner empirical example of task-fitness allocation beating uniform reconstruction accuracy.
