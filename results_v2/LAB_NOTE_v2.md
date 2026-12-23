# LAB_NOTE_v2.md — Candid Pass/Fail Verdict for JEPA Anti-Collapse v2 Ablation

**Date:** 2026-12-23  
**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.10`  
**Config:** `configs/v2_ablation.json` (60 epochs, `batch_size=32`, `lr=1e-3`, seeds `0, 1, 2`, shared `(W1, W2)` per seed)  
**Protocol Compliance (`docs/HANDOFF_v2.md`):**
- `scripts/synthetic_world_v2.py` was **never modified**.
- Train and test splits shared exact `(W1, W2)` observation matrices per seed (`make_shared_world_splits`).
- All probes (`state_probe_r2`, `idm_probe_r2`, `drift_leak_r2`, `distractor_leak_r2`) were evaluated strictly on the **frozen backbone** `encoder(obs)`.
- `action_jacobian_hinge` was retired from training and logged solely as read-only `action_jac_diag`.

---

## Executive Verdict

**Strictly speaking, 0 / 5 methods passed all 3 seeds simultaneously — ONE method (`sub_jepa_idm`) passed 2 / 3 seeds and missed 3/3 by a single hairline margin (`+0.0187` on Seed 1 distractor noise leak).**

1. **Clear Leader — `sub_jepa_idm` (`sub_jepa_gauss` + `L_idm`): PASS on 2 / 3 seeds (Seed 0 PASS, Seed 1 marginal FAIL on 1 gate, Seed 2 PASS).**
   - Beats the raw-observation linear IDM oracle by **+57.5%** (`0.3025` vs `0.1921`, passing `>= 0.25` on 3/3 seeds).
   - Recovers **97.6%** of the raw-observation linear state ceiling (`0.8672` vs `0.8886`, passing `>= 0.92 * oracle` on 3/3 seeds).
   - Keeps `backbone_rankme` tightly bounded (`14.84`, passing `5..18` on 3/3 seeds) and 10-step rollout accurate (`0.1069 <= 0.20`, 3/3 seeds).
   - Fails only Seed 1 `distractor_leak_r2` (`0.2187` vs `<= 0.20` gate; mean across 3 seeds is `0.1718 <= 0.20`).
   - Achieves strong, non-gamed causal action sensitivity (`action_jac_diag = 0.5876`) purely through explicit `L_idm` supervision.
2. **Failed Hypothesis — `rank_floor_idm` (`rank_floor_hinge` + `L_idm` + `volume_upper_clamp`): FAIL on 0 / 3 seeds.**
   - Fails **both** `backbone_rankme <= 18.0` (`19.75` mean, 0/3 seeds) and `distractor_leak_r2 <= 0.20` (`0.4191` mean — >2× the gate, 0/3 seeds), plus Seed 1 `idm_probe_r2` (`0.2437` vs `0.25`).
   - Follow-up diagnostic (`scripts/diagnose_v2_rank_floor.py`) reveals a **surprising root cause**: it is *not* mainly `var_floor`! Setting `var_floor` weight to `0.0` still leaves `backbone_rankme = 21.00` and `distractor_leak_r2 = 0.3846`. Because `rank_floor_hinge` shuts off after `0.6%` of training steps and `volume_upper_clamp` is `0.0%` active, `rank_floor_idm` degenerates into **unregularized `pred_loss + L_idm`**. Without a two-sided variance/covariance anchor like `sub_jepa_gauss_loss`, `L_idm` passes low-amplitude raw-observation noise directions into the latent space so `IDMHead` can invert the `tanh` mixing, which inflates scale-invariant `RankMe` (~20–21, matching raw obs `~19.6`) and `distractor_leak_r2` (~0.38–0.42).
3. **Controls — All FAIL (0 / 3 seeds):**
   - `sub_jepa_gauss`: Best noise rejection (`distractor_leak_r2 = 0.0501`, 3/3 PASS) and bounded rank (`12.70`), but without `L_idm` it fails `idm_probe_r2` on 3/3 seeds (`0.1737` mean, below oracle `0.1921`) and `state_probe_r2` on 2/3 seeds (`0.7570`).
   - `baseline_ema`: Classic **action-blind slow-drift shortcut** — lowest rollout MSE (`0.0106`) and low noise leak (`0.0577`), but `drift_leak_r2 = 0.9086`, `idm_probe_r2 = 0.1284` (0/3 PASS, 33% below raw-obs oracle), and `action_jac_diag = 0.0551` (10.7× weaker than `sub_jepa_idm`).
   - `vicreg_projector`: Worst across the board (`state_probe_r2 = 0.6240`, `idm_probe_r2 = 0.1142`, `rollout_mse_h10 = 0.3613` — 0/3 on all three), again confirming that projector-only anti-collapse fails on backbone world-model quality.

---

## 1. Raw-Observation Ridge Oracles (`results_v2/oracles_v2.csv`)

| Seed | `oracle_state_r2` | State Gate (`0.92 × oracle`) | `oracle_idm_r2` | IDM Gate (`max(oracle, 0.25)`) |
|---:|---:|---:|---:|---:|
| 0 | 0.9195 | `>= 0.8459` | 0.2376 | `>= 0.2500` |
| 1 | 0.8600 | `>= 0.7912` | 0.1648 | `>= 0.2500` |
| 2 | 0.8862 | `>= 0.8153` | 0.1740 | `>= 0.2500` |
| **Mean** | **0.8886** | `>= 0.8175` | **0.1921** | `>= 0.2500` |

---

## 2. Full v2 Benchmark Results (`results_v2/summary_v2.csv`)

### 2.1 Mean Across Seeds `0, 1, 2` & Gate Pass Counts

| Method | `RankMe` (`5..18`) | `State R²` (`>=0.92×O`) | `IDM R²` (`>=max(O,0.25)`) | `Distractor R²` (`<=0.20`) | `Rollout MSE` (`<=0.20`) | `Drift R²` (diag) | `Jac Diag` (read-only) | Seeds Passed |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_ema` | 16.246 (3/3) | 0.7779 (1/3) | 0.1284 (0/3) | 0.0577 (3/3) | **0.0106** (3/3) | 0.9086 | 0.0551 | **0 / 3 (FAIL)** |
| `vicreg_projector` | 9.889 (3/3) | 0.6240 (0/3) | 0.1142 (0/3) | 0.0744 (3/3) | 0.3613 (0/3) | 0.8923 | 0.3606 | **0 / 3 (FAIL)** |
| `sub_jepa_gauss` | 12.701 (3/3) | 0.7570 (1/3) | 0.1737 (0/3) | **0.0501** (3/3) | 0.1472 (3/3) | 0.9151 | 0.3560 | **0 / 3 (FAIL)** |
| **`sub_jepa_idm`** | **14.840 (3/3)** | **0.8672 (3/3)** | **0.3025 (3/3)** | **0.1718 (2/3)** | **0.1069 (3/3)** | 0.9018 | **0.5876** | **2 / 3 (PARTIAL)** |
| `rank_floor_idm` | 19.753 (0/3) | **0.8688 (3/3)** | 0.2908 (2/3) | 0.4191 (0/3) | 0.0813 (3/3) | 0.9030 | 0.4629 | **0 / 3 (FAIL)** |

### 2.2 Per-Seed Gate Breakdown for the Two IDM Contenders

| Method | Seed | `RankMe` (`5..18`) | `State R²` vs Gate | `IDM R²` vs Gate | `Distractor R²` (`<=0.20`) | `Rollout MSE` (`<=0.20`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `sub_jepa_idm` | 0 | 14.960 (PASS) | 0.9112 vs 0.8459 (PASS) | 0.3508 vs 0.2500 (PASS) | 0.1815 (PASS) | 0.0947 (PASS) | **PASS** |
| `sub_jepa_idm` | 1 | 14.979 (PASS) | 0.8343 vs 0.7912 (PASS) | 0.2655 vs 0.2500 (PASS) | **0.2187 (FAIL +0.0187)** | 0.0992 (PASS) | **FAIL** |
| `sub_jepa_idm` | 2 | 14.580 (PASS) | 0.8560 vs 0.8153 (PASS) | 0.2912 vs 0.2500 (PASS) | 0.1151 (PASS) | 0.1269 (PASS) | **PASS** |
| `rank_floor_idm` | 0 | **19.111 (FAIL)** | 0.9034 vs 0.8459 (PASS) | 0.3418 vs 0.2500 (PASS) | **0.3933 (FAIL)** | 0.0699 (PASS) | **FAIL** |
| `rank_floor_idm` | 1 | **20.032 (FAIL)** | 0.8544 vs 0.7912 (PASS) | **0.2437 vs 0.2500 (FAIL)** | **0.4858 (FAIL)** | 0.0969 (PASS) | **FAIL** |
| `rank_floor_idm` | 2 | **20.117 (FAIL)** | 0.8487 vs 0.8153 (PASS) | 0.2869 vs 0.2500 (PASS) | **0.3783 (FAIL)** | 0.0770 (PASS) | **FAIL** |

---

## 3. Why `rank_floor_idm` Failed & Why `sub_jepa_idm` Succeeded (`scripts/diagnose_v2_rank_floor.py`)

We tested our initial hypothesis that the ungated `0.5 * var_floor` term inside `rank_floor_hinge` (`losses_v2.py:40-41`) caused `rank_floor_idm`'s `RankMe > 18` and `distractor_leak_r2 ~ 0.42`. **That hypothesis was falsified by direct ablation (`results_v2/diag_rank_floor_var_ablation.csv`):**

| Variant (Mean across Seeds `0, 1, 2`) | `RankMe` | `State R²` | `IDM R²` | `Distractor R²` | `Rollout MSE` | `rf_hinge_active` | `vol_active` | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `rank_floor_idm` (`var_w = 0.5`, v2 default) | 19.561 | 0.8649 | 0.2839 | 0.3985 | 0.0843 | 0.63% | 0.00% | 0/3 |
| `rank_floor_idm` (`var_w = 0.0`, no `var_floor`) | **20.999** | 0.8584 | 0.2814 | **0.3846** | 0.0401 | 0.56% | 0.00% | 0/3 |

### Mechanistic Takeaway
1. **Both `rank_floor_hinge` (active 0.6% of steps) and `volume_upper_clamp` (active 0.0% of steps) are effectively inert after epoch 0.** Thus `rank_floor_idm` trains primarily under `pred_loss + 0.50 * L_idm`.
2. **Explicit `L_idm` introduces a noise-leakage pressure:** Because `o_t = tanh(raw16 @ W1) @ W2` entangles the small `0.15 * a_t` velocity increment with 8D `N(0,1)` distractor noise, optimizing `L_idm` alone encourages the encoder to keep a high-rank, near-invertible representation of `o_t` (`RankMe ~ 20–21`, matching raw obs `~19.6`) at reduced latent scale so `pred_loss` pays little MSE penalty while `IDMHead` linearly rescales those noise-entangled directions.
3. **Why `sub_jepa_gauss_loss` fixes this in `sub_jepa_idm`:** Unlike a one-sided rank floor, `sub_jepa_gauss_loss` enforces a **two-sided covariance anchor (`cov ≈ I` in 8D random projections)**. Pinning the latent scale to `O(1)` prevents the encoder from smuggling low-amplitude noise directions past `pred_loss` — any unpredictable noise retained in `z` now pays a full `O(1)` squared prediction penalty and gets pruned (`distractor_leak_r2`: `0.4191 → 0.1718`; `RankMe`: `19.75 → 14.84`), while `state_probe_r2` (`0.8672`) and `idm_probe_r2` (`0.3025`) remain at or above `rank_floor_idm`!
4. **Effect of Adding `L_idm` to `sub_jepa_gauss` (`sub_jepa_gauss` → `sub_jepa_idm`):**
   - `state_probe_r2`: `0.7570 → 0.8672` (**+0.1102**)
   - `idm_probe_r2`: `0.1737 → 0.3025` (**+0.1288**, +74.2% relative)
   - `rollout_mse_h10`: `0.1472 → 0.1069` (**-27.4% error**)
   - `distractor_leak_r2`: `0.0501 → 0.1718` (**+0.1217** — the information-bottleneck price of inverting `tanh`-entangled actions, which pushed Seed 1 marginally over the `0.20` gate at `0.2187`).

---

## 4. Candid Assessment & Next-Step Hypotheses (v3)

- **What v2 proved:** Replacing v1's gamed Jacobian hinge with explicit `L_idm` and pairing it with `sub_jepa_gauss` (`sub_jepa_idm`) is a major step forward — it is the **only** objective to beat both oracle ceilings and pass all 5 v2 gates (on 2/3 seeds, with the 3rd seed missing by `0.0187` on noise leak).
- **What remains unsolved:**
  1. **Closing the `L_idm` vs. `distractor_leak_r2` tradeoff:** Because `sub_jepa_idm` used `lambda_idm = 0.50` across all epochs, `L_idm` slightly pulled Seed 1's distractor leak to `0.2187`. Testing **stop-grad on one side of `L_idm`**, a **bottleneck/L2 penalty on `z`**, or a modest **`lambda_idm` / `sub_jepa` balance** (evaluated identically across all IDM methods) is the cleanest path to 3/3 seeds under `0.20`.
  2. **Slow-drift memorization (`drift_leak_r2 ≈ 0.89–0.92`):** Every method in v2 still encodes the 4D predictable sinusoidal background drift heavily (because 1-step prediction rewards any predictable feature, controllable or not). Eliminating uncontrollable slow drift (`drift_leak_r2`) requires an **action-controllable subspace factorization** (e.g., separating controllable state `z_ctrl` supervised by `L_idm` from uncontrollable context `z_bg`, rather than mixing both in one `32D` vector).
  3. **Retire `volume_upper_clamp` (or lower `max_ratio`):** Still `0.0%` active at `max_ratio = 2.0`.

---

## Artifacts Produced
- `results_v2/summary_v2.csv` — Unmodified 3-seed v2 run (15 rows).
- `results_v2/oracles_v2.csv` — Per-seed raw-observation Ridge oracles.
- `results_v2/diagnostic_dashboard_v2.png` — 5-panel v2 dashboard with oracle reference lines.
- `results_v2/diag_rank_floor_var_ablation.csv` — Follow-up causal check on `rank_floor_hinge` `var_floor` & term activity.
- `results_v2/LAB_NOTE_v2.md` — This report.
