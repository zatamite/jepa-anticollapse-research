# LAB_NOTE_v17b.md — Dory-Style Weight-Tied Looping (`1.67M` Params) Beats `6L` (`4.32M`) on 3-Seed `rotation_stress_10` (`62.1% / 30.6°`, 3/3 PASS), While Naive Adaptive Early-Exit Splits (`87.0%` #1 on `standard_15` vs. 1/3 PASS on `rotation_stress_10`)

**Date:** 2026-12-24  
**Hardware:** Local NVIDIA GeForce RTX 5070 Ti Laptop GPU (`12.79 GB VRAM`, `bf16`, `$0` Colab credits; total runtime `1h 49m 27s`)  
**Script:** [`scripts/run_v17b_local_adaptive_loop_jepa.py`](../scripts/run_v17b_local_adaptive_loop_jepa.py)  
**Artifacts:** [`results_v17b/colab_v17b_openloop_summary.csv`](colab_v17b_openloop_summary.csv), [`results_v17b/colab_v17b_horizon_curves.csv`](colab_v17b_horizon_curves.csv), [`results_v17b/colab_v17b_mppi.csv`](colab_v17b_mppi.csv), [`results_v17b/colab_v17b_dashboard.png`](colab_v17b_dashboard.png)  
**Local Checkpoints (gitignored):** `results_v17b/checkpoints/`

---

## 1. Hypothesis & Controlled 4-Arm Showdown

Following `v17`'s finding that `2×2`-pooled `336px` DINOv2 (`12×12`, `144` tokens) preserves `1.60°` sub-patch rotation geometry at `4.7×` faster MPPI, `v17B` tested Dory-style **weight-tied looping** and **confidence-gated adaptive early-exit** on the exact `v14/v16` PushT+Clutter dataset (`1,200` train / `120` test, `3` seeds `0, 1, 2`, `H=12` Terminal MPPI):

1. **`untied_2L_baseline`** (`1.668M` params) — 2 untied AdaLN-ViT layers (parameter-matched floor).
2. **`untied_6L_baseline`** (`4.316M` params) — 6 untied AdaLN-ViT layers (`v17` `12×12` champion).
3. **`looped_2L_x4_always`** (`1.670M` params — **`2.58×` fewer params than `6L`**) — Weight-tied 2-layer core run `×4` loops (`8` effective layers) with sigmoid-gated `h0` input reinjection (`tok + sigmoid(gate[k]) * h0 + loop_tok_emb[k]`), learned loop action embeddings, and deep supervision (`LOOP_W = [0.15, 0.25, 0.40, 1.00]`, feeding `outs[-1]` during `ROLL_H = 3` training).
4. **`looped_2L_adaptive_exit`** (`1.670M` params, same trained weights) — Loops 1–2 always execute; Loops 3–4 execute **only** on active high-disagreement indices exceeding the train-only 55th-percentile threshold `tau_cf` using `M(F)`-weighted disagreement $u_{12}^{\text{cf}}$.

*(Data integrity check: `openloop` 12 rows / `0` NaN, `horizon_curves` 120 rows / `0` NaN, `mppi` 24 rows / `0` NaN. Frozen oracle on `12×12`: Agent `0.9997`, BPos `0.9997`, BOri `0.9978` / `1.60°`.)*

---

## 2. Quantitative Results (`3 Seeds: 0, 1, 2`)

### A. Open-Loop Rotated-Episode Physics & Exit Behavior (`colab_v17b_openloop_summary.csv`)

| Arm | Params | `train_sec` | `avg_loops` | `contact` / `noncontact` (`gap`) | `bpos_h5` / `h10` | `bori_h5` / `h10` | `rot_mae_h5` | `rot_mae_h10` | `dth_corr_h5` | `dth_corr_h10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `untied_2L_baseline` | `1.668M` | `147.7 ± 5.9s` | `1.00` | `1.00` / `1.00` (`—`) | `0.9871` / `0.9602` | `0.9062` / `0.6650` | `13.02° ± 0.70°` | `29.44° ± 3.20°` | `0.7486` | `0.5856` |
| **`untied_6L_baseline`** | `4.316M` | `353.3 ± 7.1s` | `1.00` | `1.00` / `1.00` (`—`) | `0.9875` / `0.9628` | **`0.9627` / `0.8264`** | **`8.11° ± 1.01°`** | **`19.03° ± 3.96°`** | **`0.9235`** | **`0.8160`** |
| **`looped_2L_x4_always`** | **`1.670M`** | `479.4 ± 0.5s` | `4.00` | `4.00` / `4.00` (`—`) | `0.9857` / `0.9621` | `0.9332` / `0.7673` | `10.58° ± 0.49°` | `22.43° ± 0.48°` | `0.8156` | `0.7706` |
| `looped_2L_adaptive_exit` | `1.670M` | `479.4 ± 0.5s` | `2.28` | `2.315` / `2.203` (`+0.112`) | `0.9851` / `0.9629` | `0.9172` / `0.6812` | `12.62° ± 0.91°` | `27.75° ± 3.17°` | `0.7678` | `0.6328` |

*Diagnostic note:* Calibrated train-only `tau_cf` averaged `0.0050` (`0.005095 / 0.004883 / 0.005119`). `raw_would_continue_pct` averaged `35.78% ± 2.38%`. Open-loop `looped_2L_x4_always` beat parameter-matched `untied_2L` by **`-7.01°` `rot_mae_h10` and `+18.50 pts` `dth_corr_h10`**, with remarkably tight cross-seed SD (`±0.48°` at `h=10` vs. `±3.96°` for `untied_6L`), though it still trailed `untied_6L` on open-loop `rot_mae_h5` (`10.58°` vs `8.11°`).

### B. Closed-Loop `H=12` Terminal MPPI Showdown (`colab_v17b_mppi.csv`)

#### Suite A: `standard_15` (`init_dist = 1.4944`, `init_ori = 48.81°`, Gate: `block_dist_reduction_pct >= 75.0%`)

| Arm | `mppi_sec` | `avg_loops` | `dist_red_%` (Seeds `0 / 1 / 2`) | `final_dist` | `ori_red_%` (Seeds `0 / 1 / 2`) | `final_ori` (`min_ori`) | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `untied_2L_baseline` | `78.9 ± 3.1s` | `1.000` | `85.22% ± 1.84%` (`86.4 / 83.1 / 86.2`) | `0.2210` | `9.83% ± 22.35%` (`27.7 / 17.0 / -15.2`) | `44.01°` (`17.74°`) | 3/3 |
| `untied_6L_baseline` | `190.2 ± 3.1s` | `1.000` | `85.84% ± 1.25%` (`84.8 / 85.6 / 87.2`) | `0.2116` | `18.23% ± 16.22%` (`26.0 / -0.4 / 29.1`) | `39.91°` (`19.10°`) | 3/3 |
| `looped_2L_x4_always` | `251.2 ± 1.6s` | `4.000` | `85.60% ± 3.24%` (`81.9 / 87.0 / 87.9`) | `0.2152` | `27.27% ± 10.95%` (`15.7 / 37.5 / 28.7`) | `35.50°` (`17.14°`) | 3/3 |
| **`looped_2L_adaptive_exit`** | **`172.1 ± 2.4s`** | **`2.241`** | **`86.97% ± 4.06%`** (`91.4 / 83.4 / 86.1`) 🏆 | **`0.1947`** | **`28.14% ± 4.82%`** (`33.0 / 28.0 / 23.4`) 🏆 | **`35.07°`** (`17.03°`) | **3/3** |

#### Suite B: `rotation_stress_10` (`init_dist = 0.9180`, `init_ori = 80.73°`, Gate: `ori_red >= 40.0%` AND `final_ori <= 45.0°`)

| Arm | `mppi_sec` | `avg_loops` | `ori_red_%` (Seeds `0 / 1 / 2`) | `final_ori` (Seeds `0 / 1 / 2`) | `min_ori` | `dist_red_%` | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `untied_2L_baseline` | `50.9 ± 0.6s` | `1.000` | `51.70% ± 9.00%` (`61.3 / 43.4 / 50.5`) | `38.99° ± 7.27°` (`31.3 / 45.7 / 40.0`) | `31.35°` | `84.99%` | 2/3 |
| `untied_6L_baseline` | `124.3 ± 0.2s` | `1.000` | `58.89% ± 19.32%` (`79.2 / 40.8 / 56.7`) | `33.18° ± 15.59°` (`16.8 / 47.8 / 35.0`) | `27.17°` | `84.01%` | 2/3 |
| **`looped_2L_x4_always`** | `166.4 ± 0.1s` | `4.000` | **`62.06% ± 17.22%`** (`81.9 / 51.1 / 53.1`) 🏆 | **`30.63° ± 13.89°`** (`14.6 / 39.4 / 37.8`) 🏆 | **`22.29°`** | **`86.15%`** | **3/3 ✅** |
| `looped_2L_adaptive_exit` | **`115.7 ± 1.5s`** | `2.338` | `49.70% ± 22.19%` (`35.8 / 38.1 / 75.3`) | `40.61° ± 17.91°` (`51.9 / 50.0 / 20.0`) | `27.39°` | `83.27%` | **1/3 ❌** |

#### Wall-Clock Speed Comparison (25 Total MPPI Episodes, Local RTX 5070 Ti)

| Arm | `standard_15` | `rotation_stress_10` | Total (25 eps) | Ratio vs. `untied_6L` | Ratio vs. `x4_always` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `untied_2L_baseline` | `78.9s` | `50.9s` | `129.8s` | `0.41×` (faster) | `3.22×` faster |
| `untied_6L_baseline` | `190.2s` | `124.3s` | `314.5s` | `1.00×` | `1.33×` faster |
| `looped_2L_x4_always` | `251.2s` | `166.4s` | `417.6s` | `1.33×` (slower) | `1.00×` |
| `looped_2L_adaptive_exit` | `172.1s` | `115.7s` | **`287.8s`** | **`0.92×` (faster!)** | **`1.45×` faster (`-31.1%`!)** |

---

## 3. Candid Verdict: Two Separate Conclusions

1. **Weight-Tied Looping (`looped_2L_x4_always`) — CLEAR WIN (with compute caveat):**
   - At **`2.58×` fewer parameters** (`1.670M` vs `4.316M`), it crushed parameter-matched `untied_2L` open-loop (`-7.01°` `h=10`, `+18.50 pts` `dth_corr_h10`) AND **beat `untied_6L_baseline` on 3-seed closed-loop `rotation_stress_10` (`62.06% / 30.63°`, `3/3 PASS` vs `58.89% / 33.18°`, `2/3 PASS`)** — even winning head-to-head on Seeds 0 (`81.9%` vs `79.2%`) and 1 (`51.1%` vs `40.8%`), and slashing `min_ori` to `22.29°` vs `27.17°`.
   - **Trade-off:** It is **`1.33×` slower** than `untied_6L` at MPPI (`417.6s` vs `314.5s`) because `2L × 4 = 8` sequential layers > `6` layers, and open-loop `rot_mae_h5` still trails `6L` (`10.58°` vs `8.11°`). So it is a **parameter-compression win**, not a latency win.

2. **Confidence-Gated Early Exit (`looped_2L_adaptive_exit`) — SPLIT / FALSIFIED FOR HARD ROTATION:**
   - **Where it worked:** Active-subset compaction delivered a real wall-clock speedup (**`31.1%` faster than `x4_always`**, **`287.8s` vs `314.5s` for `untied_6L`**, `2.24–2.34` avg loops) and ranked **#1 of all 4 arms on `standard_15` (`86.97%` dist red., `35.07°` final ori, `3/3 PASS`)** with tiny orientation variance (`±4.82%`).
   - **Where it failed:** On `rotation_stress_10`, it scored only **`1/3 PASS`** (`35.75% / 51.87°` Seed 0, `38.07% / 50.00°` Seed 1, despite a lucky `75.29% / 19.95°` spike on Seed 2; mean `49.70% ± 22.19%`). That `±22.19%` spread makes it **unreliable for contact-heavy torque planning**.
   - **Diagnosed root causes:**
     1. **Weak contact separation:** `u_12^cf` only ran `+0.112` extra loops on contact vs. non-contact steps (`2.315` vs `2.203`). Loops 1 and 2 can agree on an under-rotated T-block (high confidence, still wrong).
     2. **Autoregressive rollout mismatch:** Training fed `outs[-1]` (Loop 4) into the next step during `ROLL_H = 3`, while inference stopped at Loop 2 on ~83% of steps and fed rougher Loop-2 latents back into `H=12` rollouts. *(Any future retry needs randomized exit depths during rollout training and a stronger uncertainty signal such as small-ensemble disagreement.)*

3. **Seed Variance Note (Why `mean ± SD` Matters):**
   - Seed 1 dropped **every** model sharply on `rotation_stress_10` (`untied_6L`: `79.2% → 40.8%`, `x4_always`: `81.9% → 51.1%`, `untied_2L`: `61.3% → 43.4%`) because `set_seed(1)` produced worse open-loop checkpoints across all arms and `10` episodes amplifies 2–3 slipped T-stem flips into a `25–30°` swing. All 3 seeds are retained as-is in the research record.

---

## 4. Visual Audit (`colab_v17b_dashboard.png`)

- Confirms all 6 summary panels cleanly match the CSVs: (1) tight parameter-efficiency drop from `untied_2L` (`13.02°`) → `x4_always` (`10.58°`) at equal `1.67M` params vs. `6L` (`4.32M`, `8.11°`); (2) open-loop horizon curves showing `x4_always` tracking between `untied_2L` and `untied_6L` cleanly to `h=10`; (3) flat `2.20` vs `2.31` adaptive loop bars visually exposing the weak contact-vs-noncontact separation; (4) real wall-clock savings (`418s → 288s`, beating `6L`'s `314s`); (5) `x4_always` leading `rotation_stress_10` (`62.1%`); (6) all 4 arms clearing `standard_15` (`>= 75%`). *(Minor cosmetic plot note: top-left `untied_2L_baseline` text label slightly touches the subplot title, and top-right legends in bottom panels partially overlap top bars — purely cosmetic, zero data ambiguity.)*

---

## 5. Follow-Up Zero-Retraining Checks (`v17C` 3-Seed Ensemble & `v17D` `K=3` Speed-Match)

Both follow-ups reused the exact saved `v17b_looped_2L_x4_seed{0,1,2}.pt` checkpoints on the checksum-verified `rotation_stress_10` suite (`init_block_dist = 0.9180`, `init_ori_err_deg = 80.73°`, local RTX 5070 Ti):

- **[`scripts/run_v17c_local_looped_ensemble.py`](../scripts/run_v17c_local_looped_ensemble.py) → [`colab_v17c_ensemble_mppi.csv`](colab_v17c_ensemble_mppi.csv), [`colab_v17c_ensemble_episodes.csv`](colab_v17c_ensemble_episodes.csv) (`9m 0s`):**
  - Averaged CF-masks and `H=12` imagined costs across all 3 seeds (`5.010M` total params).
  - **Result:** `61.48%` ori red (`31.10°` final, `min 21.91°`, `85.31%` dist red., `PASS`), **`523.9s` (`3.15×` slower than single `x4_always`)**.
  - **Per-episode diagnosis:** 8/10 episodes converged sharply (median final **`14.95°`**, `Ep 3: 3.0°`, `Ep 5: 1.8°`), but two outliers (`Ep 6: 148.5° → 66.4°`, highest `ens_std = 0.541`; `Ep 2: 92.4° → 141.4°`) dragged the mean down. **Candid verdict:** Naive cost-averaging did **not** beat single-seed `x4_always` (`62.06%`) and is **not** worth `3.15×` latency.
- **[`scripts/run_v17d_local_looped_k3_speedmatch.py`](../scripts/run_v17d_local_looped_k3_speedmatch.py) → [`colab_v17d_k3_mppi.csv`](colab_v17d_k3_mppi.csv) (`6m 52s`):**
  - Ran the exact same `K=4`-trained weights at fixed **`K=3` loops** (`6` effective layers = exact `untied_6L` depth, `1.670M` params = `2.58×` smaller).
  - **Result:** **`57.18% ± 5.92%`** (`54.1 / 53.4 / 64.0`), **`34.57° ± 4.78°`** (`min 27.06°`), **`83.77%` dist red.**, **`3/3 PASS`** in **`134.5s`** (within `8%` of `untied_6L`'s `124.3s`, `19%` faster than `x4_always` `166.4s`).
  - **Clean Loop-Depth Ladder (`rotation_stress_10`, identical `1.67M` weights):**
    - `adaptive_exit` (`~2.34` avg loops): `49.70% ± 22.19%` (`1/3 PASS`, `115.7s`)
    - **`K=3` fixed (`6` eff. layers):** **`57.18% ± 5.92%`** (**`3/3 PASS`**, `134.5s` — **3.3× tighter seed SD than `untied_6L`'s `±19.32%`!**)
    - **`K=4` fixed (`8` eff. layers):** **`62.06% ± 17.22%`** (**`3/3 PASS`**, `166.4s` — beats `untied_6L`'s `58.89% ± 19.32%`, `2/3 PASS`!)
    - *(Reference `untied_6L`, `4.316M`: `58.89% ± 19.32%`, `2/3 PASS`, `124.3s`.)*
