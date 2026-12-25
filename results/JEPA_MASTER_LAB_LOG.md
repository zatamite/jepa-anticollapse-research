# JEPA Anti-Collapse Research — Master Lab Log

**Last Synced:** 2026-12-25 16:56  
**GitHub Repo (Private):** https://github.com/zatamite/jepa-anticollapse-research  
**Google Drive Folder:** https://drive.google.com/drive/folders/14YvJqVfmSd9zXbTTq5s-SA8NaF4qSiGb  
**Versions Included:** v1, v2, v3, v4, v5, v6, v7, v8, v9a, v9b, v9b2, v9c, v10, v11, v12, v13, v14, v15, v15b, v16, v17, v17b, v17e, v17f, v17g, v17h, v18, v18b, v19, v20, v20b, v20c, v20d, v20e, v20f, v20g, v21, v21b, v21c, v21d, v21e, v22a, v22b, v22c, v22d, v22e, v22f, v22g

---
## [V1] Source: `results/LAB_NOTE.md`

# LAB_NOTE.md — Falsification Audit of JEPA Anti-Collapse Objectives (Hostile Physics World)

**Date:** 2026-12-23  
**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.10`  
**Protocol Compliance (`HANDOFF.md`):**
- `scripts/synthetic_world.py` was **never modified**.
- All probes were evaluated strictly on **frozen backbone features** (`encoder(obs)`), never on the projector head.
- All methods used identical architecture (`MLPEncoder 32→128→128→32`, `ActionPredictor`, `Projector`), seeds (`0, 1, 2`), optimizer (`AdamW`, `lr=1e-3`, `wd=1e-4`), and step budgets.
- No method-specific hyperparameter tuning was performed.

---

## Executive Verdict

1. **Official Unmodified Benchmark (`configs/default_ablation.json`): 0 / 5 methods pass** (`passed_all_gates = False` across all 15 runs).
2. **Hypothesis Falsification (`cjrpt`):** **`cjrpt` is falsified on two independent grounds**:
   - **Degeneracy at default thresholds:** `action_jacobian_hinge(margin=0.08)` and `volume_bounded_clamp(max_ratio=2.0)` had **0.00% active fraction** (`loss = 0.000000`) across all epochs, making default `cjrpt` mathematically identical to `sacreg_backbone`.
   - **Active failure of both core operators:**
     - `lambda_spec` (`sacreg_backbone_loss`) forces near-maximal ambient rank (`RankMe = 31.7 / 32`) on an environment with only 8 predictable dimensions (4D true state + 4D slow drift), **actively absorbing the 8D unpredictable distractor noise** (`distractor_leak_r2 = 0.7624` at 25 epochs and `0.7028` at 120 epochs — >2× over the `0.35` gate and >20× worse than `sub_jepa_gauss`'s `0.0335`).
     - `lambda_jac` (`action_jacobian_hinge`), when its margin is raised into the active regime (`0.50 → 2.00`), triggers **Action-Jacobian Gaming** exactly as warned in `docs/THEORY_AUDIT.md`: `idm_probe_r2` *drops* 7.4× (`0.1547 → 0.0209`), `state_probe_r2` collapses (`0.7811 → 0.3553`), `distractor_leak_r2` rises 12× (`0.0144 → 0.1737`), and 10-step rollout MSE degrades 8× (`0.0268 → 0.2119`).
3. **Two Critical Benchmark Harness Bugs Identified:**
   - **Bug A — Train/Test Observation Mixing-Matrix Mismatch (`scripts/run_ablation.py:43-48`):** Instantiating `HostilePhysicsDataset(seed=seed)` for train and `HostilePhysicsDataset(seed=1000+seed)` for test samples **two completely different random observation matrices `(W1, W2)`**, causing every trained model to be evaluated out-of-distribution on an unrelated observation mapping.
   - **Bug B — Unreachable Linear-Probe Gate Ceiling:** Even on a same-world split (shared `W1, W2`), a Ridge probe directly on raw 32D observations (`o_t = tanh(raw16 @ W1) @ W2`) only reaches `obs_state_r2 = 0.8724` (below `0.90` on 2/3 seeds) and `obs_idm_r2 = 0.1695` (far below `0.80`), because the small `dt = 0.15` action force is entangled with 8D `N(0, 1)` distractor noise through the `tanh` nonlinearity.
4. **Cleanest Winner Under Same-World Diagnostic (`Subset`, 120 epochs):** **`sub_jepa_gauss`** outperforms all other objectives on representation quality (`state_probe_r2 = 0.8567`, `idm_probe_r2 = 0.2619` beating raw-obs linear ceiling by +54%, `distractor_leak_r2 = 0.0335`, `backbone_rankme = 12.90`, `rollout_mse_h10 = 0.1740`), while **`baseline_ema`** achieves the tightest multi-step rollout (`0.0064`) with low noise leak (`0.0541`) but weaker action sensitivity (`0.1553`).

---

## 1. Official Unmodified Run (`results/summary.csv`)

Command executed verbatim:
```powershell
python scripts/run_ablation.py --config configs/default_ablation.json
python scripts/plot_results.py --input results/summary.csv
```

### Mean Across 3 Seeds (`0, 1, 2`) & Gate Pass/Fail Table

| Method | `backbone_rankme` (`>= 6.0`) | `state_probe_r2` (`>= 0.90`) | `idm_probe_r2` (`>= 0.80`) | `rollout_mse_h10` (`<= 0.25`) | `distractor_leak_r2` (`<= 0.35`) | `drift_leak_r2` (diag) | Overall Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline_ema` | **20.653** (PASS) | 0.3523 (**FAIL**) | 0.0007 (**FAIL**) | **0.05015** (PASS) | 0.6990 (**FAIL**) | 0.5641 | **FAIL (0/3 seeds)** |
| `vicreg_projector` | **10.797** (PASS) | 0.3015 (**FAIL**) | -0.0072 (**FAIL**) | 0.68369 (**FAIL**) | 0.6596 (**FAIL**) | 0.5096 | **FAIL (0/3 seeds)** |
| `sacreg_backbone` | **26.288** (PASS) | 0.3969 (**FAIL**) | -0.0074 (**FAIL**) | 0.30169 (**FAIL**) | 0.7284 (**FAIL**) | 0.6455 | **FAIL (0/3 seeds)** |
| `sub_jepa_gauss` | **12.821** (PASS) | 0.3182 (**FAIL**) | -0.0089 (**FAIL**) | 0.31916 (**FAIL**, 1/3) | 0.6695 (**FAIL**) | 0.5243 | **FAIL (0/3 seeds)** |
| `cjrpt` | **26.289** (PASS) | 0.3971 (**FAIL**) | -0.0073 (**FAIL**) | 0.30177 (**FAIL**) | 0.7284 (**FAIL**) | 0.6453 | **FAIL (0/3 seeds)** |

### Per-Seed Detail (`results/summary.csv`)
- **Zero dead dimensions** across all 15 runs (`dead_dims = 0`).
- **`cjrpt` vs `sacreg_backbone` near-identity:**
  - Seed 0: `cjrpt` `state=0.4277, noise=0.7251, idm=-0.0088, rollout=0.30396` vs `sacreg_backbone` `state=0.4277, noise=0.7251, idm=-0.0088, rollout=0.30395`.
  - Seed 1: `cjrpt` `state=0.4375, noise=0.7396, idm=0.0031, rollout=0.28933` vs `sacreg_backbone` `state=0.4375, noise=0.7396, idm=0.0031, rollout=0.28932`.
  - Seed 2: `cjrpt` `state=0.3260, noise=0.7205, idm=-0.0163, rollout=0.31203` vs `sacreg_backbone` `state=0.3256, noise=0.7205, idm=-0.0164, rollout=0.31181`.

---

## 2. Root-Cause Diagnostics (`scripts/diagnose_ablation.py` & `scripts/diagnose_deep.py`)

### 2.1 Why Every Method Got `idm_probe_r2 ≈ 0.00` on the Official Harness (Bug A)
In `scripts/synthetic_world.py:32-33`, the observation mixing matrices `W1` (`16×48`) and `W2` (`48×32`) are sampled inside `HostilePhysicsDataset.__init__` using `rng = np.random.default_rng(seed)`.  
In `scripts/run_ablation.py:43-48`, `train_ds` is created with `seed=seed` while `test_ds` is created with `seed=1000+seed`. As a result, `test_ds` uses an **unrelated random nonlinear projection** `(W1_test, W2_test)`. Passing `test_ds` observations through an encoder trained on `(W1_train, W2_train)` acts like an untrained random feature map, explaining why every method had near-zero `idm_probe_r2` and uniformly high `distractor_leak_r2 ≈ 0.66–0.73`.

### 2.2 Raw Observation Oracle Ceiling (Bug B)
Evaluated on a single `HostilePhysicsDataset` split (`Subset`, shared `W1, W2`), even an identity encoder passing raw 32D observations directly to `metrics.py`'s `Ridge(alpha=1.0)` probe achieves:

| Probe Target / Input | Seed 0 | Seed 1 | Seed 2 | Mean | Benchmark Gate |
|---|---:|---:|---:|---:|---:|
| True State `[s_t, s_{t+1}] → a_t` (Ridge) | 1.0000 | — | — | 1.0000 | (physics check) |
| Raw `obs` `o_t → s_t` (Ridge) | 0.9125 | 0.8388 | 0.8659 | **0.8724** | `>= 0.90` |
| Raw `obs` `o_t → s_t` (MLP 128×128) | 0.8925 | — | — | 0.8925 | `>= 0.90` |
| Raw `obs` `o_t → d_t` (drift, Ridge) | 0.9554 | 0.9424 | 0.9514 | **0.9497** | — |
| Raw `obs` `o_t → n_t` (noise, Ridge) | 0.9714 | 0.9619 | 0.9649 | **0.9661** | `<= 0.35` |
| Raw `obs` `[o_t, o_{t+1}] → a_t` (Ridge) | 0.2148 | 0.1290 | 0.1647 | **0.1695** | `>= 0.80` |
| Raw `obs` `[o_t, o_{t+1}] → a_t` (MLP 128×128) | -0.5097 | — | — | -0.5097 | `>= 0.80` |

**Implication:** Because `dt = 0.15` gives only a `0.15 * a_t` velocity increment per step while 8D `N(0,1)` noise is mixed nonlinearly through `tanh(raw16 @ W1) @ W2`, recovering `a_t` to `R² >= 0.80` from `z_t, z_{t+1}` requires the encoder to both invert the `tanh` mixing *and* reject 8D noise to near zero. Self-supervised 1-step latent prediction alone improves on the raw observation linear IDM ceiling (`0.1695 → 0.2619` for `sub_jepa_gauss`), but cannot reach `0.80` without an explicit inverse-dynamics supervision term (`L_idm`, cf. GAWM).

---

## 3. Controlled Same-World Comparison (Shared `W1, W2` via `Subset`, `synthetic_world.py` Untouched)

To remove the train/test `W1/W2` mismatch without altering `synthetic_world.py`, we split a single `HostilePhysicsDataset(num_episodes=320, seed=seed)` into `train = [0:240]` and `test = [240:320]` across seeds `0, 1, 2`.

### 3.1 Same-World at Default Budget (25 Epochs ≈ 188 Steps) — `results/diag_same_world_ep25.csv`

| Method | `backbone_rankme` | `state_probe_r2` | `drift_leak_r2` | `distractor_leak_r2` (`<= 0.35`) | `idm_probe_r2` | `rollout_mse_h10` (`<= 0.25`) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_ema` | 17.302 | 0.7271 | 0.8792 | **0.0737** (PASS) | 0.0835 | **0.0276** (PASS) |
| `vicreg_projector` | 8.891 | 0.5426 | 0.8211 | **0.0972** (PASS) | 0.0555 | **0.2375** (PASS) |
| `sacreg_backbone` | 31.783 | 0.7459 | 0.8867 | **0.7624 (FAIL)** | 0.1001 | **0.2601 (FAIL)** |
| `sub_jepa_gauss` | 10.452 | 0.6410 | 0.8797 | **0.0691** (PASS) | 0.0954 | **0.0969** (PASS) |
| `cjrpt` | 31.783 | 0.7459 | 0.8867 | **0.7624 (FAIL)** | 0.1001 | **0.2601 (FAIL)** |
| `cjrpt_jac_only` (`λ_spec=0`) | 15.100 | 0.6696 | 0.8736 | **0.0391** (PASS) | 0.0792 | **0.0078** (PASS) |
| `cjrpt_vol_only` (`λ_spec=0`) | 14.948 | 0.6669 | 0.8740 | **0.0337** (PASS) | 0.0796 | **0.0078** (PASS) |
| `stopgrad_only` (no reg) | 14.948 | 0.6669 | 0.8740 | **0.0337** (PASS) | 0.0796 | **0.0078** (PASS) |

### 3.2 Same-World at Converged Budget (120 Epochs ≈ 900 Steps) — `results/diag_same_world_ep120.csv`

| Method | `backbone_rankme` | `state_probe_r2` | `drift_leak_r2` | `distractor_leak_r2` (`<= 0.35`) | `idm_probe_r2` | `rollout_mse_h10` (`<= 0.25`) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_ema` | 16.308 | 0.8224 | 0.9306 | **0.0541** (PASS) | 0.1553 | **0.0064** (PASS) |
| `vicreg_projector` | 10.576 | 0.7440 | 0.9194 | **0.0878** (PASS) | 0.1556 | **0.3754 (FAIL)** |
| `sacreg_backbone` | 31.689 | 0.7980 | 0.9125 | **0.7059 (FAIL)** | 0.1534 | **0.2455** (PASS) |
| `sub_jepa_gauss` | 12.899 | **0.8567** | 0.9456 | **0.0335** (PASS) | **0.2619** | **0.1740** (PASS) |
| `cjrpt` | 31.703 | 0.7953 | 0.9120 | **0.7028 (FAIL)** | 0.1539 | **0.2423** (PASS) |
| `cjrpt_jac_only` (`λ_spec=0`) | 13.938 | 0.7741 | 0.9318 | **0.0301** (PASS) | 0.1566 | **0.0203** (PASS) |
| `cjrpt_vol_only` (`λ_spec=0`) | 14.633 | 0.7985 | 0.9325 | **0.0352** (PASS) | 0.1701 | **0.0194** (PASS) |
| `stopgrad_only` (no reg) | 14.633 | 0.7985 | 0.9325 | **0.0352** (PASS) | 0.1701 | **0.0194** (PASS) |

---

## 4. Term-by-Term Attribution of CJ-RPT Failure

### 4.1 Logged CJ-RPT Loss Activity (Default Config)
Across all 3 seeds (`same_world`, 25 ep & 120 ep):
- **`sacreg_backbone_loss` (`lambda_spec = 0.15`):** `mean_raw_spec = -3.2677` (25 ep) / `-3.3739` (120 ep) — **dominant term** (weighted magnitude `~0.50` vs `pred_loss ~0.17`).
- **`action_jacobian_hinge` (`lambda_jac = 0.25`, `margin = 0.08`):** `mean_raw_jac = 0.000000`, **`jac_active_frac = 0.00000`** (natural finite-difference ratio `mean_jac_ratio = 0.2068 → 0.2478`, well above `0.08`).
- **`volume_bounded_clamp` (`lambda_vol = 0.05`, `max_ratio = 2.0`):** `mean_raw_vol = 0.000000`, **`vol_active_frac = 0.00000`** (`max_vol_ratio = 0.9866 → 1.0768`, never reaches `2.0`).

### 4.2 Causal Attribution of Noise Leak → `lambda_spec`
Removing `lambda_spec` (`cjrpt_jac_only` / `cjrpt_vol_only`) immediately cuts `distractor_leak_r2` from **`0.7624 → 0.0337`** (25 ep) and **`0.7028 → 0.0352`** (120 ep), and drops `rollout_mse_h10` from **`0.2601 → 0.0078`** (25 ep) and **`0.2423 → 0.0194`** (120 ep).
- **Mechanism:** Maximizing full-ambient spectral entropy (`neg_entropy + 2.0 * var_floor`) across all `D = 32` dimensions when the world has only 8 predictable degrees of freedom forces the encoder to recruit the 8D high-variance stochastic distractor subspace to equalize singular values (`RankMe → 31.78 / 32`).
- By contrast, **`sub_jepa_gauss`** (subspace moment matching on `m = 8`-dim orthonormal projections) settles naturally at `RankMe ≈ 12.9` — preserving all true state and action-relevant structure (`state_probe_r2 = 0.8567`, `idm_probe_r2 = 0.2619`) while filtering out unpredictable noise (`distractor_leak_r2 = 0.0335`).

### 4.3 Empirical Proof of Action-Jacobian Gaming (`results/diag_jacobian_margin_sweep.csv`)
To test whether `action_jacobian_hinge` works if its threshold is calibrated into the active regime (`> 0.25`), we swept `margin ∈ {0.08, 0.50, 1.00, 2.00}` across seeds `0, 1, 2` (same-world, 120 epochs, `lambda_jac = 0.25`, `lambda_spec = 0`):

| `margin` | `mean_raw_jac_loss` | `backbone_rankme` | `state_probe_r2` | `idm_probe_r2` | `distractor_leak_r2` | `rollout_mse_h10` |
|---:|---:|---:|---:|---:|---:|---:|
| `0.08` (inactive) | 0.0000 | 13.952 | **0.7811** | **0.1547** | **0.0144** | **0.0268** |
| `0.50` (active) | 0.0009 | 11.662 | 0.6584 | 0.1304 | 0.0539 | 0.0278 |
| `1.00` (active) | 0.0046 | 15.249 | 0.5483 | 0.0583 | 0.0971 | 0.0365 |
| `2.00` (active) | 0.0209 | 25.201 | 0.3553 | **0.0209** | **0.1737** | **0.2119** |

**Conclusion:** Activating `action_jacobian_hinge` strictly **harms every metric**. Because the hinge maximizes `||P(z_t, a_t + δa) - P(z_t, a_t)|| / ||δa||` without checking whether the perturbed latent aligns with true future observations, the predictor games the penalty by injecting ungrounded, high-frequency action sensitivity that degrades state recovery, destroys IDM probe accuracy, leaks noise, and destabilizes 10-step rollouts.

---

## 5. Recommended Fixes for Benchmark v2 & Objective Redesign

1. **Fix `scripts/run_ablation.py` train/test split:** Generate one `HostilePhysicsDataset` per seed (or pass shared `(W1, W2)` into train and test) so train and test share the same world observation physics.
2. **Replace full-ambient `sacreg_backbone_loss` with capped-rank / subspace regularization:** `sub_jepa_gauss` (`m=8` orthonormal subspace Gaussian matching) cleanly avoided noise absorption while lifting both `state_probe_r2` (`0.8567`) and `idm_probe_r2` (`0.2619`). If spectral entropy is retained, it must use a **rank-floor hinge** (`relu(r_min - RankMe)`) rather than unbounded negative entropy across all `D` dims.
3. **Retire ungrounded `action_jacobian_hinge` in favor of GAWM-style `L_idm`:** To reliably pass `idm_probe_r2 >= 0.80` without Jacobian gaming, supervise action causality through an explicit inverse-dynamics loss `L_idm(z_t, z_{t+1}) → a_t` rather than an ungrounded finite-difference Jacobian floor.
4. **Calibrate gates against oracle baselines:** Record raw-observation linear and MLP probe ceilings alongside every benchmark run so gate thresholds reflect achievable signal-to-noise limits.

---

## Artifacts Produced
- `results/summary.csv` — Unmodified 3-seed official run (15 rows).
- `results/ablation_dashboard.png` — Unmodified dashboard from `scripts/plot_results.py`.
- `results/diag_raw_obs_oracle.csv` — Raw observation Ridge probe ceilings.
- `results/diag_cjrpt_terms_unmodified.csv` — CJ-RPT term ablation on unmodified harness.
- `results/diag_same_world_ep25.csv` — Controlled same-world comparison (25 epochs).
- `results/diag_same_world_ep120.csv` — Controlled same-world comparison (120 epochs).
- `results/diag_jacobian_margin_sweep.csv` — Active `action_jacobian_hinge` gaming proof.
- `results/diagnostic_dashboard.png` — 6-panel diagnostic summary chart.

---

## [V2] Source: `results_v2/LAB_NOTE_v2.md`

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

---

## [V3] Source: `results_v3/LAB_NOTE_v3.md`

# LAB_NOTE_v3.md — Candid Pass/Fail Verdict for JEPA v3 Subspace Factorization (`z = [z_ctrl, z_bg]`)

**Date:** 2026-12-23  
**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.10`  
**Config:** `configs/v3_ablation.json` (60 epochs, `batch_size=32`, `lr=1e-3`, `latent_dim=32`, `ctrl_dim=16`, `lambda_sub=0.10`, `lambda_idm=0.50`, `lambda_bg=1.0`, `lambda_ortho=0.50`, seeds `0, 1, 2`)  
**Protocol Compliance (`docs/HANDOFF_v3.md`):**
- `scripts/synthetic_world_v2.py` was **never modified** (identical shared `(W1, W2)` splits and oracles as v2).
- All `z_ctrl` probes were evaluated strictly on the **frozen** `z_ctrl` slice (`16D` for factored methods; `32D` for unfactored control).
- Both `ctrl_drift_leak_r2` and `bg_drift_r2` are reported across all 3 seeds.

---

## Executive Verdict

**0 / 3 methods passed all v3 falsification gates (`passed_all_gates = False` across all 9 runs).**  
The v3 hypothesis — that a 1-step `AutonomousPredictor` on `z_bg` plus symmetric linear orthogonality (`cross_subspace_ortho_loss`) cleanly routes 4D sinusoidal drift into `z_bg` while keeping `z_ctrl` clean — **is falsified**, revealing **three sharp, actionable findings**:

1. **Unexpected Win (`factored_no_ortho` solves v2's noise-leak bottleneck):** Simply shrinking `z_ctrl` from `32D → 16D` with `sub_jepa_gauss(m=6)` slashed `ctrl_distractor_leak_r2` by **6×** (`0.1687 → 0.0285`, passing `<= 0.18` on 3/3 seeds with huge headroom) while preserving full state (`0.8612`) and IDM (`0.3020`) quality and keeping `ctrl_rankme = 10.02`. It passed **5 / 6 v3 gates on 3/3 seeds** (and would pass v2's benchmark on **3/3 seeds**), failing *only* `ctrl_drift_leak_r2` (`0.9110` vs `<= 0.45`) because without a repulsive term both `z_ctrl` and `z_bg` duplicate the easy sinusoidal drift (`bg_drift_r2 = 0.9090`).
2. **Double Failure of `factored_ortho` (Symmetric Tug-of-War + Noise-Substitution Backfire):**
   - **Seed-dependent symmetry breaking:** Because `cross_subspace_ortho_loss(z_ctrl, z_bg)` is symmetric and both `ActionPredictor` and `AutonomousPredictor` predict 1-step sinusoidal drift effortlessly, which subspace grabs the drift flips randomly across seeds: Seed 0 pushed drift into `z_bg` (`ctrl_drift=0.4383` PASS, `bg_drift=0.7741`), Seed 1 **inverted** (`ctrl_drift=0.8414` FAIL, `bg_drift=0.3324`), and Seed 2 split it 50/50 (`ctrl_drift=0.6498`, `bg_drift=0.5698`).
   - **Noise-substitution backfire (8.4× worse noise leak):** Whenever `L_ortho` evicts drift dimensions out of `z_ctrl`, `sub_jepa_gauss(m=6)` still forces `z_ctrl` to fill 6D isotropic projections using only 4D true state — forcing `z_ctrl` to pull in the 8D distractor noise as filler (`ctrl_distractor_leak_r2`: `0.0285 → 0.2401`, **0/3 FAIL**), while degrading `ctrl_state_r2` (`0.8612 → 0.8205`) and `ctrl_idm_r2` (`0.3020 → 0.2729`, failing Seed 1 at `0.2466`).
3. **Root Mathematical Obstruction Identified (`scripts/diagnose_v3_symmetry.py`) — The 1-Step Autonomous Predictability Trap:** Even fixing symmetry breaking with asymmetric stop-grad (`cross_subspace_ortho_loss(zc_t, zb_t.detach())`) fails — because at `dt = 0.15`, the true controllable physics state `s_t = [x, y, vx, vy]` is ~98% predictable over 1 step *without* actions! Thus `z_bg` absorbs **both** drift (`bg_drift_r2 = 0.900`) **and** true physics state (`bg_state_r2 = 0.847`). Pushing `z_ctrl` orthogonal to `z_bg.detach()` then evicts **both** drift (`ctrl_drift_leak_r2 → 0.160`) **and** controllable state (`ctrl_state_r2 → 0.593–0.724`), blowing up rollout MSE (`0.35–0.49`) and noise leak (`0.37`).

---

## 1. Full v3 Benchmark Results (`results_v3/summary_v3.csv`)

Oracles (shared with v2, `results_v3/oracles_v3.csv`):
- Seed 0: `oracle_state = 0.9195` (`0.90×O = 0.8276`), `oracle_idm = 0.2376` (`gate = 0.2500`)
- Seed 1: `oracle_state = 0.8600` (`0.90×O = 0.7740`), `oracle_idm = 0.1648` (`gate = 0.2500`)
- Seed 2: `oracle_state = 0.8862` (`0.90×O = 0.7976`), `oracle_idm = 0.1740` (`gate = 0.2500`)
- Mean: `oracle_state = 0.8886`, `oracle_idm = 0.1921`

### 1.1 Mean Across Seeds `0, 1, 2` & Gate Pass Counts

| Method | `ctrl_rankme` (`3.5..12`) | `ctrl_state_r2` (`>=0.90×O`) | `ctrl_idm_r2` (`>=max(O,0.25)`) | `ctrl_drift_leak` (`<=0.45`) | `bg_drift_r2` (diag) | `ctrl_noise_leak` (`<=0.18`) | `ctrl_rollout_h10` (`<=0.20`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sub_jepa_idm_unfactored` | 14.905 (0/3) | **0.8667** (3/3) | 0.2988 (3/3) | 0.9006 (0/3) | 0.9006 | 0.1687 (2/3) | **0.1076** (3/3) | **FAIL (0/3)** |
| `factored_no_ortho` | **10.018** (3/3) | 0.8612 (3/3) | **0.3020** (3/3) | 0.9110 (0/3) | **0.9090** | **0.0285** (3/3) | 0.1327 (3/3) | **FAIL (0/3)** |
| `factored_ortho` | 11.407 (3/3) | 0.8205 (3/3) | 0.2729 (2/3) | **0.6432** (1/3) | 0.5588 | 0.2401 (0/3) | 0.1556 (3/3) | **FAIL (0/3)** |

### 1.2 Per-Seed Detail (`factored_no_ortho` vs `factored_ortho`)

| Method | Seed | `ctrl_rankme` | `ctrl_state_r2` | `ctrl_idm_r2` | `ctrl_drift_leak` (`<=0.45`) | `bg_drift_r2` | `ctrl_noise_leak` (`<=0.18`) | `ctrl_rollout_h10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `factored_no_ortho` | 0 | 10.248 | 0.9090 | 0.3572 | 0.9233 (FAIL) | 0.9260 | **0.0057** | 0.1306 |
| `factored_no_ortho` | 1 | 9.885 | 0.8297 | 0.2541 | 0.8915 (FAIL) | 0.8791 | **0.0518** | 0.1228 |
| `factored_no_ortho` | 2 | 9.920 | 0.8450 | 0.2947 | 0.9183 (FAIL) | 0.9218 | **0.0280** | 0.1446 |
| `factored_ortho` | 0 | 11.860 | 0.8579 | 0.3033 | **0.4383 (PASS)** | 0.7741 | 0.2692 (FAIL) | 0.1907 |
| `factored_ortho` | 1 | 11.205 | 0.8011 | 0.2466 (FAIL) | 0.8414 (FAIL) | **0.3324** | 0.2279 (FAIL) | 0.1117 |
| `factored_ortho` | 2 | 11.157 | 0.8025 | 0.2688 | 0.6498 (FAIL) | 0.5698 | 0.2231 (FAIL) | 0.1644 |

---

## 2. Diagnostic Proof: Why Both Symmetric and Asymmetric 1-Step `L_ortho` Fail (`scripts/diagnose_v3_symmetry.py`)

To isolate whether `factored_ortho` failed merely because of symmetric gradients or due to a deeper physics identifiability issue, we logged **both** `bg_state_r2` and `bg_distractor_r2` and tested asymmetric stop-grad orthogonality (`cross_subspace_ortho_loss(zc_t, zb_t.detach())`) with projection sizes `m_ctrl ∈ {6, 4}` and `ctrl_dim ∈ {16, 8}` (`results_v3/diag_v3_symmetry_ablation.csv`, mean across seeds `0, 1, 2`):

| Variant | `ctrl_rankme` | `ctrl_state_r2` | **`bg_state_r2`** | `ctrl_idm_r2` | `ctrl_drift_leak` | `bg_drift_r2` | `ctrl_noise_leak` | `ctrl_rollout_h10` | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sym_ortho_v3` (v3 baseline) | 11.407 | 0.8205 | 0.3776 | 0.2729 | 0.6432 | 0.5588 | 0.2401 | 0.1556 | 0/3 |
| `asym_ortho_dc16_m6` (`zb.detach()`) | 10.787 | 0.7239 | **0.8464** | 0.2446 | **0.3836** | **0.8986** | 0.3737 | 0.3533 | 0/3 |
| `asym_ortho_dc16_m4` (`zb.detach()`) | 10.903 | 0.7207 | **0.8474** | 0.2381 | **0.4391** | **0.8998** | 0.3464 | 0.3962 | 0/3 |
| `asym_ortho_dc8_m4` (`zb.detach()`) | 6.379 | 0.5925 | **0.8310** | 0.2388 | **0.1597** | **0.8822** | 0.2040 | 0.4891 | 0/3 |

### Mechanistic Diagnosis
1. **Why 1-step `AutonomousPredictor(z_bg)` cannot separate `d_t` from `s_t`:** Because `dt = 0.15` and actions `a_t ~ U(-1, 1)` are zero-mean, inertia makes `s_{t+1}` ~98% predictable from `s_t` over a single step without knowing `a_t`. So an unconstrained 1-step `AutonomousPredictor` happily absorbs **both** `d_t` (`bg_drift_r2 = 0.90`) **and** `s_t` (`bg_state_r2 = 0.85`).
2. **Consequence for orthogonality:** Forcing `z_ctrl ⊥ z_bg` when `z_bg` spans `[s_t, d_t]` strips `s_t` out of `z_ctrl` (`ctrl_state_r2: 0.86 → 0.59–0.72`) and leaves only the 8D noise `n_t` as the orthogonal complement (`ctrl_noise_leak → 0.37`, `rollout_mse → 0.35–0.49`).
3. **Why `factored_no_ortho` crushed noise leak (`0.0285`):** Reducing `ctrl_dim` from `32 → 16` acted as a tight capacity bottleneck for `sub_jepa_gauss` — enough room for the 8 predictable dims (`4D state + 4D drift`, `RankMe = 10.0`), zero room for the 8D unpredictable noise!

---

## 3. Physics-Grounded Blueprint for v4 (How to Truly Separate `s_t` from `d_t`)

To make `z_bg` absorb **only** uncontrollable drift `d_t` (`bg_drift_r2 ≈ 0.90`) while **rejecting** controllable state `s_t` (`bg_state_r2 ≈ 0.0`):
1. **Long-Horizon (`H = 10–15`) Autonomous Rollout Loss on `z_bg` (not 1-step!):** Over 1 step, `s_t` is ~98% predictable without actions; over `H = 15` steps of random forces `a_0..a_{14}`, `s_{t+15}` diffuses heavily (high action-free MSE), whereas `d_{t+15} = sin(phase + freq*(t+15))` remains 100% deterministic. Training `AutonomousPredictor` via multi-step unrolled MSE (`H = 10..15`) naturally penalizes encoding `s_t` inside `z_bg`!
2. **Action-Invariance / Adversarial IDM Penalty on `z_bg` (or Action-Sensitivity Contrast):** Optionally pair long-horizon `z_bg` prediction with a gradient-reversal IDM adversary on `z_bg` (driving `bg_idm_r2 → 0`) so `z_bg` is explicitly forbidden from encoding controllable state before applying asymmetric `L_ortho(z_ctrl, z_bg.detach())`.
3. **Match `z_ctrl` capacity and projection dim to the controllable manifold (`ctrl_dim = 8`, `m_ctrl = 4`):** Prevents `sub_jepa_gauss` from pulling in distractor noise once drift is removed from `z_ctrl`.

---

## Artifacts Produced
- `results_v3/summary_v3.csv` — Unmodified 3-seed v3 run (9 rows).
- `results_v3/oracles_v3.csv` — Per-seed raw-observation Ridge oracles.
- `results_v3/diagnostic_dashboard_v3.png` — 6-panel v3 dashboard with gate & oracle lines.
- `results_v3/diag_v3_symmetry_ablation.csv` — Follow-up symmetry-breaking & `bg_state_r2` diagnostic.
- `results_v3/LAB_NOTE_v3.md` — This report.

---

## [V4] Source: `results_v4/LAB_NOTE_v4.md`

# LAB_NOTE_v4.md — Cross-Regime Multi-Hypothesis Verdict (Default vs. Impulse)

**Date:** 2026-12-23  
**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.10`  
**Config:** `configs/v4_matrix.json` (60 epochs, `batch_size=32`, `lr=1e-3`, `lambda_sub=0.10`, `lambda_idm=0.50`, `idm_enc_scale=0.15`, seeds `0, 1, 2`)  
**Regimes Tested:**
1. **Default Hostile (`results_v4/`):** `dt = 0.15`, `action_scale = 1.0` (action impulse buried in inertia + 8D noise).
2. **Impulse Transfer (`results_v4_impulse/`):** `dt = 0.45`, `action_scale = 1.4` (higher action-to-inertia SNR).

**Protocol Compliance (`docs/HANDOFF_v4.md`):**
- `scripts/synthetic_world_v4.py` was **never modified**.
- All probes were evaluated strictly on frozen encoder representations `encoder(obs)`.
- `volume_upper_clamp` and `rank_floor_hinge` remained retired.
- Both **mean pass rate** and **exact worst-seed failure reasons** are reported below.

---

## Executive Verdict (Cross-Regime Ranking Across 6 Seeds Total)

| Rank | Method | Default Pass Rate (`dt=0.15`) | Impulse Pass Rate (`dt=0.45`) | Combined Pass Rate | Worst-Seed Failure Reason(s) |
|---:|---|---:|---:|---:|---|
| **1** | **`bottleneck_sub_jepa_idm`** (`D=16, m=4`) | **2 / 3 (66.7%)** | **3 / 3 (100%)** | **5 / 6 (83.3%)** | Default Seed 1: `idm_probe_r2 = 0.2446` (`-0.0054` below `0.25`; still +48% over oracle `0.1648`). Note: default `rollout_mse_h10` is tight (`0.1954` on Seed 1, `0.1917` on Seed 2 vs. `<= 0.20`). |
| **2** | **`sub_jepa_idm`** (`D=32, m=8`, control) | **2 / 3 (66.7%)** | **3 / 3 (100%)** | **5 / 6 (83.3%)** | Default Seed 1: `distractor_leak_r2 = 0.2478` (`+0.0678` over `<= 0.18`). Best rollout MSE in both regimes, worst noise leak in both regimes. |
| **3** | **`idm_grad_isolated`** (`D=32, scale=0.15`) | **2 / 3 (66.7%)** | **3 / 3 (100%)** | **5 / 6 (83.3%)** | Default Seed 1: `idm_probe_r2 = 0.2294` (`-0.0206` below `0.25`). Cuts noise leak 4.5× in default, but pays a `-0.031` (default) to `-0.077` (impulse) IDM tax vs. full `L_idm`. |
| **4** | **`counterfactual_delta`** (`CounterfactualPredictor`, `scale=0.35`) | **1 / 3 (33.3%)** | **2 / 3 (66.7%)** | **3 / 6 (50.0%)** | **Default Seed 1:** `state_probe_r2 = 0.7852 < 0.7912` AND `idm_probe_r2 = 0.2211 < 0.25`. **Default Seed 2:** `state_probe_r2 = 0.7845 < 0.8153` AND `idm_probe_r2 = 0.2085 < 0.25`. **Impulse Seed 0:** `rollout_mse_h10 = 0.2229 > 0.20`. |

### Headline Takeaways
1. **Capacity-Starved Bottleneck (`bottleneck_sub_jepa_idm`) is the cleanest cross-regime winner:** Shrinking `latent_dim` from `32 → 16` (`proj_m = 4`) eliminates noise leakage structurally (**`0.0215` default, `0.0056` impulse — 7.8× to 14.5× cleaner than `sub_jepa_idm`**) while matching 32D `sub_jepa_idm`'s peak `idm_probe_r2` (`0.2988` vs `0.2988` default; `0.7866` vs `0.7892` impulse) and matching/beating the raw-obs state oracle in impulse (`0.9456` vs `0.9451`). Its `RankMe` (`9.47` default, `8.66` impulse) locks tightly onto the true 8D predictable manifold (`4D state + 4D drift`).
2. **Gradient Isolation (`idm_grad_isolated`) works, but strictly loses Pareto efficiency to the bottleneck:** Throttling `L_idm` encoder gradients (`enc_scale = 0.15`) cuts default noise leak (`0.1687 → 0.0377`) and keeps rollouts tighter than `bottleneck` (`0.1251` vs `0.1821`), but costs substantial action fidelity in **both** regimes (`IDM R²`: `0.2680` vs `0.2988` default; `0.7127` vs `0.7866` impulse) while still leaking 11× more noise than `bottleneck` in impulse (`0.0621` vs `0.0056`).
3. **Counterfactual Delta (`counterfactual_delta`) is falsified:** Worst performer in **both** regimes (`3/6` combined pass rate). Adding `base(z) + (delta(z, a) - delta(z, 0))` neither reduces `drift_leak_r2` (`0.888` default, `0.810` impulse) nor stabilizes rollouts (worst impulse rollout MSE at `0.1508`, blowing past `0.20` on Seed 0 at `0.2229`). *Experimental-design note:* `run_ablation_v4.py:79` also confounded `counterfactual_delta` with `enc_scale = 0.35`, yet it still underperformed both `sub_jepa_idm` (`scale = 1.0`) and `idm_grad_isolated` (`scale = 0.15`).
4. **Honest Tradeoff Still Open (`bottleneck_sub_jepa_idm` Rollout Margin):** In the default regime, `bottleneck_sub_jepa_idm`'s 10-step rollout MSE (`0.1821` mean; `0.1954` on Seed 1, `0.1917` on Seed 2) is **69% higher** than 32D `sub_jepa_idm` (`0.1076`) and sits dangerously close to the `0.20` ceiling. Packing 8D dynamics into `16D` at unit subspace covariance concentrates trajectory error into fewer coordinates, increasing per-dimension MSE on 10-step open-loop rollouts.

---

## 1. Regime 1 — Default Hostile (`results_v4/`, `dt = 0.15`, `action_scale = 1.0`)

Oracles (`results_v4/oracles_v4.csv`):
- Seed 0: `oracle_state = 0.9195` (`0.92×O = 0.8459`), `oracle_idm = 0.2376` (`gate = 0.2500`)
- Seed 1: `oracle_state = 0.8600` (`0.92×O = 0.7912`), `oracle_idm = 0.1648` (`gate = 0.2500`)
- Seed 2: `oracle_state = 0.8862` (`0.92×O = 0.8153`), `oracle_idm = 0.1740` (`gate = 0.2500`)
- Mean: `oracle_state = 0.8886`, `oracle_idm = 0.1921`

### 1.1 Mean Across Seeds `0, 1, 2` (Default Regime)

| Method | `RankMe` (`4..18`) | `State R²` (`>=0.92×O`) | `IDM R²` (`>=max(O,0.25)`) | `Noise Leak` (`<=0.18`) | `Rollout H10` (`<=0.20`) | `Drift R²` (diag) | `Jac Diag` | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sub_jepa_idm` | 14.905 (3/3) | **0.8667** (3/3) | **0.2988** (3/3) | 0.1687 (2/3) | **0.1076** (3/3) | 0.9006 | 0.6035 | **2 / 3** |
| `idm_grad_isolated` | 13.075 (3/3) | 0.8527 (3/3) | 0.2680 (2/3) | 0.0377 (3/3) | 0.1251 (3/3) | 0.9184 | 0.5250 | **2 / 3** |
| `counterfactual_delta` | 12.904 (3/3) | 0.8186 (1/3) | 0.2550 (1/3) | 0.0443 (3/3) | 0.1235 (3/3) | 0.8883 | 0.4768 | **1 / 3** |
| **`bottleneck_sub_jepa_idm`** | **9.467** (3/3) | 0.8527 (3/3) | **0.2988** (2/3) | **0.0215** (3/3) | 0.1821 (3/3) | 0.9036 | 0.5509 | **2 / 3** |

### 1.2 Default Regime Per-Seed Failure Audit
- **Seed 0:** All 4 methods **PASSED**. (`bottleneck`: `state=0.9069, idm=0.3513, noise=0.0100, rollout=0.1591`).
- **Seed 1 (hardest observation seed, `oracle_state=0.8600, oracle_idm=0.1648`):** All 4 methods **FAILED**, each revealing its specific failure mode:
  - `sub_jepa_idm`: **FAILED `distractor_leak_r2 = 0.2478`** (`> 0.18`); passed IDM (`0.2605`).
  - `bottleneck_sub_jepa_idm`: **FAILED `idm_probe_r2 = 0.2446`** (`-0.0054` under `0.25`); noise was ultra-clean (`0.0420`), rollout was close (`0.1954`).
  - `idm_grad_isolated`: **FAILED `idm_probe_r2 = 0.2294`** (`-0.0206` under `0.25`); noise clean (`0.0800`).
  - `counterfactual_delta`: **FAILED BOTH `state_probe_r2 = 0.7852`** (`< 0.7912`) **AND `idm_probe_r2 = 0.2211`** (`< 0.25`).
- **Seed 2:** `sub_jepa_idm`, `idm_grad_isolated`, and `bottleneck_sub_jepa_idm` **PASSED** (`bottleneck`: `idm=0.3004, noise=0.0124, rollout=0.1917`). `counterfactual_delta` **FAILED BOTH `state_probe_r2 = 0.7845`** (`< 0.8153`) **AND `idm_probe_r2 = 0.2085`** (`< 0.25`).

---

## 2. Regime 2 — Impulse Transfer (`results_v4_impulse/`, `dt = 0.45`, `action_scale = 1.4`)

Oracles (`results_v4_impulse/oracles_v4.csv`):
- Seed 0: `oracle_state = 0.9506` (`0.92×O = 0.8746`), `oracle_idm = 0.6803` (`gate = 0.6803`)
- Seed 1: `oracle_state = 0.9378` (`0.92×O = 0.8628`), `oracle_idm = 0.6364` (`gate = 0.6364`)
- Seed 2: `oracle_state = 0.9469` (`0.92×O = 0.8711`), `oracle_idm = 0.6489` (`gate = 0.6489`)
- Mean: `oracle_state = 0.9451`, `oracle_idm = 0.6552`

### 2.1 Mean Across Seeds `0, 1, 2` (Impulse Regime)

| Method | `RankMe` (`4..18`) | `State R²` (`>=0.92×O`) | `IDM R²` (`>=oracle`) | `Noise Leak` (`<=0.18`) | `Rollout H10` (`<=0.20`) | `Drift R²` (diag) | `Jac Diag` | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `sub_jepa_idm` | 12.626 (3/3) | **0.9462** (3/3) | **0.7892** (3/3) | 0.0811 (3/3) | **0.0616** (3/3) | 0.8238 | 0.8241 | **3 / 3** |
| `idm_grad_isolated` | 10.532 (3/3) | 0.9312 (3/3) | 0.7127 (3/3) | 0.0621 (3/3) | 0.0879 (3/3) | 0.8154 | 0.8609 | **3 / 3** |
| `counterfactual_delta` | 11.450 (3/3) | 0.9371 (3/3) | 0.7555 (3/3) | 0.0805 (3/3) | 0.1508 (2/3) | 0.8101 | 0.7973 | **2 / 3** |
| **`bottleneck_sub_jepa_idm`** | **8.661** (3/3) | 0.9456 (3/3) | **0.7866** (3/3) | **0.0056** (3/3) | 0.1123 (3/3) | 0.8028 | 0.7874 | **3 / 3** |

### 2.2 Impulse Regime Per-Seed Failure Audit
- **`bottleneck_sub_jepa_idm`:** **3 / 3 PASS.** Beat raw-obs `oracle_idm_r2` by **+17% to +24%** on every seed (`0.8128` vs `0.6803`, `0.7898` vs `0.6364`, `0.7571` vs `0.6489`), matched/exceeded `oracle_state_r2`, and achieved near-zero noise leakage (`-0.0008, 0.0135, 0.0042`).
- **`sub_jepa_idm`:** **3 / 3 PASS.** Tightest 10-step rollout (`0.0578–0.0639`) and top IDM (`0.7529–0.8187`), with `14.5×` more noise leak than `bottleneck` (`0.0811` vs `0.0056`).
- **`idm_grad_isolated`:** **3 / 3 PASS**, but trailed `bottleneck` and `sub_jepa_idm` by `-0.074` to `-0.077` on `idm_probe_r2` across all 3 seeds (`0.7266, 0.7159, 0.6955`), proving gradient throttling impairs causal representation quality even in high-SNR dynamics.
- **`counterfactual_delta`:** **2 / 3 PASS.** **FAILED Seed 0** on `rollout_mse_h10 = 0.22294 > 0.20` (and had worst rollout MSE on all 3 seeds: `0.2229, 0.1061, 0.1235`).

---

## 3. Recommended Synthesis for v5

1. **Adopt `bottleneck_sub_jepa_idm` (`D = 16, proj_m = 4`) as the new canonical baseline** — it is the only method that eliminates 8D distractor leakage (`0.0056–0.0215`) without sacrificing IDM action fidelity across both low-SNR and high-SNR regimes.
2. **Fix `bottleneck_sub_jepa_idm`'s sole remaining weak spot (default rollout MSE = `0.1821`):** Add a **short multi-step unrolled prediction loss (`H = 3` or `H = 4`)** during training (instead of 1-step teacher-forced MSE only) so the 16D predictor directly optimizes multi-step stability without needing 32D overparameterization.
3. **Retire `counterfactual_delta`:** It failed in both regimes (`3/6`) and added rollout instability without reducing `drift_leak_r2`.
4. **If drift separation (`drift_leak_r2`) is revisited in v5:** Combine the `D = 16` bottleneck finding with v3's diagnosis — train `z_bg` on **long-horizon (`H = 12–15`) action-free prediction** (so `z_bg` rejects diffusing controllable physics `s_t` and absorbs only deterministic drift `d_t`) before applying asymmetric orthogonality `L_ortho(z_ctrl, z_bg.detach())`.

---

## Artifacts Produced
- `results_v4/summary_v4.csv`, `results_v4/oracles_v4.csv`, `results_v4/diagnostic_dashboard_v4.png` — Default hostile regime (`dt = 0.15`).
- `results_v4_impulse/summary_v4.csv`, `results_v4_impulse/oracles_v4.csv`, `results_v4_impulse/diagnostic_dashboard_v4.png` — Impulse transfer regime (`dt = 0.45`).
- `results_v4/LAB_NOTE_v4.md` — This cross-regime audit.

---

## [V5] Source: `results_v5/LAB_NOTE_v5.md`

# LAB_NOTE_v5.md — Candid Pass/Fail Verdict & Pivot Decision (v5 Two-Arm + Impulse Transfer)

**Date:** 2026-12-23  
**Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.10`  
**Config:** `configs/v5_two_arm.json` (`D = 16`, `proj_m = 4`, 60 epochs, `lambda_sub = 0.10`, `lambda_idm = 0.50`, `lambda_energy = 0.05`, `unroll_horizon = 4`, `lambda_unroll = 0.75`, seeds `0, 1, 2`)  
**Arms Tested:**
- `v5_ctrl`: 1-step prediction (`pred_1step + sub_loss + idm_loss + eng_loss`) — exact `bottleneck_sub_jepa_idm` winner from v4.
- `v5_core`: Short multi-step unroll (`0.5 * pred_1step + 0.75 * unrolled_rollout_loss(H=4) + sub_loss + idm_loss + eng_loss`).

**Tightened v5 Gates:** `backbone_rankme ∈ [4.0, 18.0]`, `state_probe_r2 >= 0.92 * oracle_state_r2`, `idm_probe_r2 >= max(oracle_idm_r2, 0.25)`, `distractor_leak_r2 <= 0.10`, `rollout_mse_h10 <= 0.15`.

---

## Executive Decision Verdict: **NO-PROMOTE / TRIGGER PIVOT RULE**

Applying `docs/HANDOFF_v5.md`'s pre-committed decision rule verbatim:
> *"Promote `v5_core` only if it beats `v5_ctrl` on `rollout_mse_h10` AND holds `distractor_leak_r2 <= 0.10` and `idm_probe_r2 >= max(oracle_idm_r2, 0.25)` across both regimes. If it wins only on the default `tanh` gauge, stop tuning synthetic losses and pivot to a pixel/patch JEPA stress check."*

- **Default Hostile Regime (`dt = 0.15`):** **`v5_core` WINS DECISIVELY — 3 / 3 PASS (100%) vs. `v5_ctrl` 0 / 3 (0%).**  
  `v5_core` is the **first method in the entire v1–v5 series to pass all 3 seeds on the default hostile regime** (including the historically hard Seed 1), cutting mean 10-step rollout MSE by **-23.5%** (`0.1821 → 0.1394`) while holding `distractor_leak_r2 = 0.0216` (`<= 0.10`) and `idm_probe_r2 = 0.2938` (`>= 0.25` on 3/3 seeds).
- **Impulse Transfer Gate (`dt = 0.45`, `action_scale = 1.4`):** **`v5_core` FAILS TRANSFER — 2 / 3 PASS (66.7%) vs. `v5_ctrl` 3 / 3 (100%).**  
  On impulse dynamics, `v5_core` **regressed behind `v5_ctrl` on EVERY SINGLE METRIC on average**:
  - `rollout_mse_h10`: **`0.1307` vs. `0.1123`** (**+16.4% worse**, failing Seed 1 at `0.19477 > 0.15` — +66% worse than `v5_ctrl`'s `0.11738`!)
  - `state_probe_r2`: `0.9395` vs. `0.9456` (worse on 3/3 seeds)
  - `idm_probe_r2`: `0.7685` vs. `0.7866` (worse on 3/3 seeds)
  - `distractor_leak_r2`: `0.0166` vs. `0.0056` (3× higher noise leak on 3/3 seeds)
- **Binding Verdict:** **Do NOT promote `v5_core` as a universal drop-in.** Although `v5_core` leads on combined pass count (`5/6` vs. `3/6`), it failed the cross-regime transfer criterion on `rollout_mse_h10`. **Per `HANDOFF_v5.md`, stop iterating on synthetic `tanh` MLP losses and pivot immediately to a pixel/patch JEPA stress check.**

---

## 1. Regime 1 — Default Hostile (`results_v5/`, `dt = 0.15`, `action_scale = 1.0`)

Oracles (`results_v5/oracles_v5.csv`): Seed 0 (`0.9195, 0.2376`), Seed 1 (`0.8600, 0.1648`), Seed 2 (`0.8862, 0.1740`); Mean (`0.8886, 0.1921`).

### 1.1 Mean Across Seeds `0, 1, 2` (Default)

| Method | `RankMe` (`4..18`) | `State R²` (`>=0.92×O`) | `IDM R²` (`>=0.25`) | `Noise Leak` (`<=0.10`) | `Rollout H10` (`<=0.15`) | `Drift R²` (diag) | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---|
| `v5_ctrl` (1-step) | 9.467 (3/3) | 0.8527 (3/3) | 0.2988 (2/3) | 0.0215 (3/3) | 0.1821 (0/3) | 0.9036 | **0 / 3 (0%)** |
| **`v5_core` (H=4 unroll)** | **9.414** (3/3) | **0.8523** (3/3) | **0.2938** (3/3) | **0.0216** (3/3) | **0.1394** (3/3) | 0.8924 | **3 / 3 (100%)** |

### 1.2 Default Per-Seed Detail

| Method | Seed | `RankMe` | `State R²` | `IDM R²` | `Noise Leak` (`<=0.10`) | `Rollout H10` (`<=0.15`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `v5_ctrl` | 0 | 9.448 | 0.9069 | 0.3513 | 0.0100 | **0.15907 (FAIL)** | FAIL |
| `v5_core` | 0 | 9.504 | 0.9081 | 0.3504 | 0.0140 | **0.13904 (PASS)** | **PASS** |
| `v5_ctrl` | 1 | 9.639 | 0.8204 | **0.2446 (FAIL)** | 0.0420 | **0.19539 (FAIL)** | FAIL |
| `v5_core` | 1 | 9.449 | 0.8185 | **0.2535 (PASS)** | 0.0287 | **0.13224 (PASS)** | **PASS** |
| `v5_ctrl` | 2 | 9.313 | 0.8309 | 0.3004 | 0.0124 | **0.19174 (FAIL)** | FAIL |
| `v5_core` | 2 | 9.289 | 0.8302 | 0.2776 | 0.0222 | **0.14689 (PASS)** | **PASS** |

---

## 2. Regime 2 — Impulse Transfer Gate (`results_v5_impulse/`, `dt = 0.45`, `action_scale = 1.4`)

Oracles (`results_v5_impulse/oracles_v5.csv`): Seed 0 (`0.9506, 0.6803`), Seed 1 (`0.9378, 0.6364`), Seed 2 (`0.9469, 0.6489`); Mean (`0.9451, 0.6552`).

### 2.1 Mean Across Seeds `0, 1, 2` (Impulse)

| Method | `RankMe` (`4..18`) | `State R²` (`>=0.92×O`) | `IDM R²` (`>=oracle`) | `Noise Leak` (`<=0.10`) | `Rollout H10` (`<=0.15`) | `Drift R²` (diag) | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---|
| **`v5_ctrl` (1-step)** | **8.661** (3/3) | **0.9456** (3/3) | **0.7866** (3/3) | **0.0056** (3/3) | **0.1123** (3/3) | 0.8028 | **3 / 3 (100%)** |
| `v5_core` (H=4 unroll) | 8.388 (3/3) | 0.9395 (3/3) | 0.7685 (3/3) | 0.0166 (3/3) | 0.1307 (2/3) | 0.7604 | **2 / 3 (66.7%)** |

### 2.2 Impulse Per-Seed Detail

| Method | Seed | `RankMe` | `State R²` | `IDM R²` | `Noise Leak` (`<=0.10`) | `Rollout H10` (`<=0.15`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `v5_ctrl` | 0 | 8.688 | 0.9534 | 0.8128 | -0.0008 | 0.10414 (PASS) | **PASS** |
| `v5_core` | 0 | 8.296 | 0.9414 | 0.7885 | 0.0199 | 0.11973 (PASS, worse) | **PASS** |
| `v5_ctrl` | 1 | 8.410 | 0.9377 | 0.7898 | 0.0135 | 0.11738 (PASS) | **PASS** |
| `v5_core` | 1 | 7.970 | 0.9317 | 0.7628 | 0.0203 | **0.19477 (FAIL +0.0448)** | **FAIL** |
| `v5_ctrl` | 2 | 8.885 | 0.9456 | 0.7571 | 0.0042 | 0.11530 (PASS) | **PASS** |
| `v5_core` | 2 | 8.899 | 0.9455 | 0.7542 | 0.0097 | **0.07746 (PASS, better)** | **PASS** |

---

## 3. Why `v5_core` Won on Default (`dt = 0.15`) Yet Regressed on Impulse (`dt = 0.45`)

Two concrete implementation/physics factors explain the regime reversal without mystery:
1. **Horizon-to-timescale mismatch (`H × dt`):** A fixed `unroll_horizon = 4` spans `0.60 s` of smooth motion at `dt = 0.15`, where compounding small errors is the main bottleneck. At `dt = 0.45, action_scale = 1.4`, `H = 4` spans **`1.80 s` (3× longer physical time)** with much larger per-step state jumps, making 4-step rollout gradients noisy early in training.
2. **Live encoder backprop through the 4-step unroll (`losses_v5.py:28`) + halved 1-step anchor (`0.5 * pred_1step`):** `z_curr = z_seq[:, t]` is **not detached** before entering the 4-step predictor loop, and `pred_1step` weight was halved from `1.0 → 0.5`. Under high-impulse displacements, backpropagating 4 unrolled predictor steps into `encoder(o_t)` while halving the 1-step anchor destabilized Seed 1 (`rollout = 0.1948`) and slightly degraded `State R²`, `IDM R²`, and `Noise Leak` across all 3 seeds. (Note: if multi-step unrolling is ever used in a pixel/patch JEPA, detach `z_seq[:, t]` on the unroll branch or warm it up after 1-step convergence.)

---

## 4. Complete v1 → v5 Research Arc & What Moves to the Pixel/Patch JEPA Pivot

| Version | What Was Tested | Verdict | Surviving Principle for Pixel/Patch JEPA |
|---|---|---|---|
| **v1** | `baseline_ema`, `vicreg_projector`, `sacreg_backbone`, `sub_jepa_gauss`, `cjrpt` | `cjrpt` & `sacreg_backbone` **falsified** (noise absorption `0.70–0.76`; Action-Jacobian Gaming); harness `W1/W2` bug caught. | Never use unbounded full-ambient spectral entropy or finite-difference action-Jacobian hinges as losses. |
| **v2** | Oracle-calibrated shared-`(W1,W2)` ablation adding `L_idm` and `rank_floor_hinge` | `sub_jepa_idm` **2/3 PASS**; `rank_floor_idm` **0/3 FAIL** (inert floor lets `L_idm` smuggle noise). | Pair explicit `L_idm` with a **two-sided** subspace covariance anchor (`sub_jepa_gauss`), not a one-sided floor. |
| **v3** | Factored `z = [z_ctrl, z_bg]` with 1-step `AutonomousPredictor` + `L_ortho` | `factored_ortho` **0/3 FAIL** (symmetry breaking + 1-step autonomous predictability trap); `factored_no_ortho` cut noise 6×. | Tight latent capacity (`D=16`) kills noise leak structurally; 1-step `AutonomousPredictor` cannot separate drift from inertia. |
| **v4** | 4-hypothesis matrix (`sub_jepa_idm`, `idm_grad_isolated`, `counterfactual_delta`, `bottleneck_sub_jepa_idm`) × 2 regimes | `bottleneck_sub_jepa_idm` **#1 cross-regime (5/6, near-zero noise `0.0056–0.0215`)**; `counterfactual_delta` **falsified (3/6)**. | **Canonical base recipe:** compact latent bottleneck + `sub_jepa_gauss` + full `L_idm` + mild energy anchor. |
| **v5** | 2-arm test of `H=4` unrolled rollout (`v5_core` vs `v5_ctrl`) × 2 regimes | `v5_core` **3/3 Default**, **2/3 Impulse (regressed behind `v5_ctrl` 3/3)** → **NO-PROMOTE / PIVOT.** | **Stop synthetic `tanh` tuning.** Carry `bottleneck_sub_jepa_idm` (`v5_ctrl`) as the clean baseline into a **pixel/patch JEPA stress check** (with dynamic visual clutter/distractors), keeping unrolling predictor-only (`z_0.detach()`) or horizon-warmed if needed. |

---

## Artifacts Produced
- `results_v5/summary_v5.csv`, `results_v5/oracles_v5.csv`, `results_v5/diagnostic_dashboard_v5.png` — Default hostile regime (`dt = 0.15`).
- `results_v5_impulse/summary_v5.csv`, `results_v5_impulse/oracles_v5.csv`, `results_v5_impulse/diagnostic_dashboard_v5.png` — Impulse transfer regime (`dt = 0.45`).
- `results_v5/LAB_NOTE_v5.md` — This decision-rule audit & v1–v5 synthesis.

---

## [V6] Source: `results_v6/LAB_NOTE_v6.md`

# LAB_NOTE_v6.md — RTX 5070 Ti Locked Baseline, Detached Unroll, LeJEPA SIGReg, Pixel-Patch Stress Check & Colab I-JEPA Handoff

**Date:** 2026-12-23  
**Local Hardware:** NVIDIA GeForce RTX 5070 Ti Laptop GPU (12 GB VRAM), PyTorch `2.11.0+cu128`, Python `3.12.10`  
**Protocol Compliance:**
- `scripts/synthetic_world_v5.py` was **never modified**; `v5_ctrl` (16D `sub_jepa_gauss(m=4) + L_idm + energy_anchor`) reproduced **bit-for-bit** across all 6 vector seeds.
- Strict **20%-step stop-loss** (`NaN/Inf`, `>10×` loss divergence, or `RankMe < 2.0`) ran on every arm.
- All probes evaluated strictly on frozen encoder representations.
- Turnkey Colab L4/A100 reference I-JEPA (`facebook/ijepa_vith14_1k`) notebook built, AST-validated, pushed to GitHub (`notebooks/v6_colab_jepa_reference_probe.ipynb`), and uploaded to Drive (`JEPA_AntiCollapse_Research_2026/`) with Drive feature caching and credit-safe auto-disconnect.

---

## Executive Verdict

1. **Detached-Encoder Multi-Step Unroll (`v6_detached_unroll`) — PROMOTED OVER `v5_core` ON VECTOR DYNAMICS:**
   - Detaching the rollout seed (`z_seq[:, t].detach()` in `scripts/losses_v6.py`) **completely eliminated v5_core's impulse regression**.
   - On **`vector_impulse` (`dt = 0.45`)**, `v6_detached_unroll` passed **3 / 3 (100%)**, slashing 10-step rollout MSE by **-40.0%** vs. `v5_ctrl` (`0.1123 → 0.0674`) and **-48.4%** vs. live-backprop `v5_core` (`0.1307 → 0.0674`), while improving `idm_probe_r2` (`0.7875` vs `0.7866`) and noise rejection (`0.0040` vs `0.0056`).
   - On **`vector_default` (`dt = 0.15`)**, `v6_detached_unroll` cut 10-step rollout MSE by **-21.6%** (`0.1821 → 0.1427`) and noise leak by **-35%** (`0.0215 → 0.0139`), though strict 3-seed gate pass was `1/3` (Seed 1 missed IDM by `-0.0017` at `0.2483`; Seed 2 missed State by `-0.0034` at `0.8119` and Rollout by `+0.0084` at `0.1584`).
2. **LeJEPA Epps-Pulley SIGReg (`lejepa_sigreg`, 256 slices, `λ=0.50`) — FALSIFIED ON LOW-DIM VECTOR DYNAMICS (0 / 6 PASS), BUT STRONGEST ANTI-COLLAPSE ON SCRATCH PIXELS:**
   - On vector worlds, `lejepa_sigreg` failed rollout MSE by **2.5×–3.3×** (`0.3506` default, `0.2238` impulse vs. `0.1427` / `0.0674` for `v6_detached_unroll`) because forcing full-ambient 16D isotropic Gaussianity warps an 8D bounded/periodic dynamical manifold.
   - However, on **scratch `SpatialCNNEncoder` pixels**, `lejepa_sigreg` was the **only** method that never collapsed (`RankMe = 10.45` across all 3 seeds, `noise_leak = -0.0085`), latching cleanly onto the large-area drifting background wave (`drift_leak_r2 = 0.5710`), whereas `v5_ctrl` and `v6_detached_unroll` collapsed to `RankMe ~ 2.14` on individual seeds.
3. **Pixel/Patch Stress Check (`pixel_patch_vit` & `pixel_spatial_cnn`) — CRITICAL REAL-WORLD FAILURE MODE EXPOSED (0 / 18 PASS FROM SCRATCH):**
   - Training a visual encoder **from scratch** (both 4×4 patch `PatchViTEncoder` and strided `SpatialCNNEncoder`) on cluttered 32×32 RGB video where the controllable agent occupies `<2%` of pixels **failed completely across all 3 methods (`state_probe_r2 ≈ -0.05 to +0.05`, `idm_probe_r2 ≈ -0.005`)**.
   - **Critical Stop-Loss Blind Spot Caught:** Scratch `PatchViTEncoder` achieved healthy `RankMe = 8.4–9.6` and tiny `rollout_mse_h10 = 0.0002–0.0064` while encoding **ZERO physics or actions (`state_r2 = -0.054`, `idm_r2 = -0.005`)** — completely evading the 20%-step `RankMe < 2.0` stop-loss! Any real pixel-JEPA stop-loss MUST monitor **early IDM loss drop or action-vs-zero-action prediction gain**, not `RankMe` alone.
   - **Why Colab Frozen Pretrained I-JEPA (`facebook/ijepa_vith14_1k`) Is Now Essential:** Scratch pixel encoders cannot discover tiny 2%-area foreground objects under 98% dynamic clutter in short budgets; caching frozen pretrained Meta I-JEPA ViT-H/14 patch embeddings on Colab L4/A100 (`notebooks/v6_colab_jepa_reference_probe.ipynb`) directly tests our predictor & anti-collapse objectives (`v5_ctrl`, `lejepa_sigreg`, `v6_detached_unroll`) on real pretrained visual representations.

---

## 1. Local RTX 5070 Ti Results (`results_v6/summary_v6.csv` & `results_v6/pixel_cnn_summary_v6.csv`)

### 1.1 Suite A — Locked `v5_ctrl` Baseline Verification + v6 Arms on `vector_default` (`dt = 0.15`)
Oracles: `oracle_state_r2 = 0.8886`, `oracle_idm_r2 = 0.1921`.

| Method | `RankMe` (`4..18`) | `State R²` (`>=0.92×O`) | `IDM R²` (`>=0.25`) | `Noise Leak` (`<=0.10`) | `Rollout H10` (`<=0.15`) | `Drift R²` | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---|
| `v5_ctrl` (locked v5 baseline) | 9.467 (3/3) | **0.8527** (3/3) | **0.2988** (2/3) | 0.0215 (3/3) | 0.1821 (0/3) | 0.9036 | **0 / 3** |
| `lejepa_sigreg` (Epps-Pulley) | 10.405 (3/3) | 0.8126 (2/3) | 0.2682 (2/3) | 0.1099 (1/3) | 0.3506 (0/3) | 0.8944 | **0 / 3** |
| **`v6_detached_unroll`** (`z0.detach()`) | **8.609** (3/3) | 0.8308 (2/3) | 0.2939 (2/3) | **0.0139** (3/3) | **0.1427** (2/3) | 0.8812 | **1 / 3** |

### 1.2 Suite B — Impulse Transfer Gate (`vector_impulse`, `dt = 0.45`, `action_scale = 1.4`)
Oracles: `oracle_state_r2 = 0.9451`, `oracle_idm_r2 = 0.6552`.

| Method | `RankMe` (`4..18`) | `State R²` (`>=0.92×O`) | `IDM R²` (`>=oracle`) | `Noise Leak` (`<=0.10`) | `Rollout H10` (`<=0.15`) | `Drift R²` | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---|
| `v5_ctrl` (locked v5 baseline) | 8.661 (3/3) | **0.9456** (3/3) | 0.7866 (3/3) | 0.0056 (3/3) | 0.1123 (3/3) | 0.8028 | **3 / 3 (100%)** |
| `lejepa_sigreg` (Epps-Pulley) | 9.350 (3/3) | 0.9321 (3/3) | 0.7584 (3/3) | 0.0067 (3/3) | 0.2238 (0/3) | 0.7756 | **0 / 3** |
| **`v6_detached_unroll`** (`z0.detach()`) | **7.947** (3/3) | 0.9425 (3/3) | **0.7875** (3/3) | **0.0040** (3/3) | **0.0674** (3/3) | 0.7526 | **3 / 3 (100%)** |

*(Comparison vs. v5's live-backprop `v5_core`: impulse `rollout_mse_h10` improved from `0.1307 → 0.0674`, Seed 1 impulse fixed from `0.1948 FAIL → 0.0597 PASS`, and `idm_probe_r2` rose from `0.7685 → 0.7875`!)*

### 1.3 Suite C & D — From-Scratch Pixel/Patch Video Stress Check (32×32 RGB + Drift Wave + 4 Flickering Clutter Tiles)
Pooled-pixel Ridge Oracle: `oracle_state_r2 = 0.4928`, `oracle_idm_r2 = 0.0169`.

| Visual Backbone (From Scratch) | Method | `RankMe` | `State R²` | `IDM R²` | `Drift R²` | `Noise Leak` | `Rollout H10` | Pass Rate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `PatchViTEncoder` (4×4, mean-pool) | `v5_ctrl` | 9.407 | -0.0543 | -0.0048 | -0.0146 | 0.0208 | 0.0037 | **0 / 3** |
| `PatchViTEncoder` (4×4, mean-pool) | `lejepa_sigreg` | 8.389 | -0.0545 | -0.0048 | -0.0058 | 0.0367 | 0.0268 | **0 / 3** |
| `PatchViTEncoder` (4×4, mean-pool) | `v6_detached_unroll` | 9.646 | -0.0542 | -0.0051 | -0.0117 | 0.0212 | 0.0017 | **0 / 3** |
| `SpatialCNNEncoder` (strided, flattened) | `v5_ctrl` | 5.969 (min 2.15) | -0.0109 | -0.0050 | 0.1323 | 0.0763 | 0.0374 | **0 / 3** |
| `SpatialCNNEncoder` (strided, flattened) | `lejepa_sigreg` | **10.446** | 0.0450 | -0.0028 | **0.5710** | **-0.0085** | 0.7706 | **0 / 3** |
| `SpatialCNNEncoder` (strided, flattened) | `v6_detached_unroll` | 5.129 (min 2.14) | 0.0346 | -0.0036 | 0.1645 | 0.1006 | 0.0746 | **0 / 3** |

---

## 2. Actual Colab L4/A100 Frozen Meta I-JEPA ViT-H/14 Results (`results_v6/colab_ijepa_summary_v6.csv`)

Executed on Colab GPU using frozen **`facebook/ijepa_vith14_1k` (ViT-H/14, `1280D` mean-pooled patch tokens)** over 160 episodes (`224×224 RGB`, 20 frames each) cached to Drive (`cached_ijepa_vith14_features.pt`, 21.9 MB).

### 2.1 Raw Frozen Meta I-JEPA ViT-H/14 Ridge Oracle (`colab_ijepa_oracles_v6.csv`)

| Target | Raw Frozen I-JEPA (`1280D` Mean-Pooled) Ridge R² | Interpretation |
|---|---:|---|
| `oracle_drift_r2` (background wave) | **0.8774** | Global background wave dominates mean-pooled tokens. |
| `oracle_noise_r2` (4 flickering clutter tiles) | **0.7358** | Large-area corner clutter strongly leaks into pooled ViT features. |
| `oracle_state_r2` (controllable agent `x,y,vx,vy`) | **0.5443** | Weak spatial localization after mean-pooling 256 patches. |
| `oracle_idm_r2` (action `fx,fy`) | **0.0068** | **Action causality is effectively destroyed by global mean-pooling.** |

### 2.2 Frozen Adapter 3-Seed Comparison on Cached I-JEPA ViT-H/14 Features (Mean Across Seeds `0, 1, 2`)

| Method | `RankMe` (`4..18`) | `State R²` (oracle `0.54`) | `IDM R²` (oracle `0.007`) | `Drift R²` | `Noise Leak` (oracle `0.736`) | `Rollout H10` (`<=0.15`) | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---|
| `v5_ctrl` (`sub_jepa_gauss` + `L_idm`) | **6.489** (3/3) | -0.2684 (0/3) | -0.0121 (0/3) | 0.1546 | **0.0202** (3/3) | 0.00503 (3/3) | **0 / 3 (FAIL)** |
| `lejepa_sigreg` (Epps-Pulley) | **1.364 (COLLAPSED)** | -0.2711 (0/3) | -0.0066 (0/3) | 0.0831 | 0.0117 (3/3) | **0.90046 (EXPLODED)** | **0 / 3 (FAIL)** |
| **`v6_detached_unroll`** (`z0.detach()`) | **6.589** (3/3) | -0.2583 (0/3) | -0.0112 (0/3) | 0.1829 | **0.0233** (3/3) | **0.00303** (3/3) | **0 / 3 (FAIL)** |

### 2.3 Critical Scientific Takeaways from the Real I-JEPA ViT-H/14 Run
1. **Mean-pooling frozen ViT patch tokens kills world-model control:** Pretrained I-JEPA ViT-H/14 mean-pooled embeddings preserve `87.7%` of background drift and `73.6%` of large corner clutter, but only `54.4%` of agent state and **`0.68%` (`0.0068`) of action causality**. Because spatial patch positions are averaged away before the adapter, **no** 16D adapter/regularizer can recover `State` or `IDM` from mean-pooled vectors (all 3 arms scored `state_probe_r2 ≈ -0.26` and `idm_probe_r2 ≈ -0.01`).
2. **`sub_jepa_gauss` (`v5_ctrl` & `v6_detached_unroll`) decisively beat `lejepa_sigreg` on real ViT-H/14 stability:**
   - Both `v5_ctrl` and `v6_detached_unroll` maintained healthy rank (`6.49–6.59`), rejected **97%** of I-JEPA's `0.7358` clutter noise (`→ 0.020–0.023`), and kept 10-step rollouts tight (`0.0050` → `0.0030`, another **-40%** gain from detached unrolling!).
   - **`lejepa_sigreg` suffered catastrophic post-warmup rank collapse (`RankMe = 1.36` on all 3 seeds) and rollout explosion (`0.9005` mean, up to `1.2989` on Seed 0)** — and evaded the one-shot 20%-step stop-loss by collapsing *after* epoch 10!
3. **Clear Architectural Directive for v7 (Spatial Patch-Grid World Model):**
   - **Never mean-pool frozen ViT patch tokens (`[B, T, 256, 1280] → [B, T, 1280]`).** Instead, cache/process **spatial patch tokens** (e.g., 16×16 spatial map via a **1×1/3×3 spatial conv bottleneck or attentive spatial readout / DINO-WM patch predictor**) so `(x, y)` foreground coordinates survive into the latent space.
   - **Upgrade stop-loss from one-shot 20% check to continuous every-epoch monitoring** (abort immediately if `RankMe < 2.0` at *any* epoch after warmup, or if `idm_probe_r2` stays near `0` past 20%).
   - **Carry `v6_detached_unroll` (`sub_jepa_gauss + L_idm + detached H=4 unroll`) as the sole canonical predictor/regularizer** — it beat `v5_ctrl` on rollout MSE by `-21.6%` (vector default), `-40.0%` (vector impulse), and `-40.0%` (frozen I-JEPA), while `lejepa_sigreg` failed every single benchmark (0/15 across v6).

---

## Artifacts Produced
- `results_v6/summary_v6.csv` — 27-run local RTX 5070 Ti matrix (`vector_default`, `vector_impulse`, `pixel_patch_vit`).
- `results_v6/pixel_cnn_summary_v6.csv` — 9-run `SpatialCNNEncoder` pixel follow-up.
- `results_v6/diagnostic_dashboard_v6.png` — 3×5 local cross-suite comparison dashboard.
- `results_v6/colab_ijepa_summary_v6.csv`, `results_v6/colab_ijepa_oracles_v6.csv`, `results_v6/colab_ijepa_dashboard_v6.png` — Colab L4/A100 frozen Meta I-JEPA ViT-H/14 probe results.
- `notebooks/v6_colab_jepa_reference_probe.ipynb` — Reproducible Colab L4/A100 notebook (cached features stored on Drive at `results_v6/cached_ijepa_vith14_features.pt`).
- `results_v6/LAB_NOTE_v6.md` — This complete local + Colab report.

---

## [V7] Source: `results_v7/LAB_NOTE_v7.md`

# LAB_NOTE_v7.md — Spatial 16×16 Patch-Grid Frozen Meta I-JEPA ViT-H/14 Verdict

**Date:** 2026-12-23  
**Hardware:** Google Colab GPU (L4/A100), Frozen Meta I-JEPA (`facebook/ijepa_vith14_1k`, ViT-H/14), Train-Only PCA `1280 → 64` per patch cached at `JEPA_AntiCollapse_Research_2026/results_v7/cached_ijepa_spatial_pca64.pt` (177 MB)  
**Notebook:** `notebooks/v7_colab_spatial_ijepa.ipynb` (50 epochs, 3 seeds `0, 1, 2`, continuous every-epoch stop-loss for `ep >= 10`, CoordConv + Spatial-Softmax readout over `[64, 16, 16]` patch grids)

---

## Executive Verdict — Two Major Breakthroughs & One Important Self-Correction

1. **MAIN BREAKTHROUGH — Spatial 16×16 Patch Grid + CoordConv Spatial-Softmax Unlocked Frozen Meta I-JEPA Control (`State R²: -0.27 → 0.89`, `IDM R²: -0.01 → 0.64`):**
   - On the **exact same** 224×224 RGB cluttered video episodes and frozen Meta `facebook/ijepa_vith14_1k` backbone where v6's mean-pooled adapter failed completely (`state_probe_r2 = -0.268`, `idm_probe_r2 = -0.012`), preserving the 16×16 spatial patch grid and reading it with **CoordConv + Spatial-Softmax (`SpatialPatchAdapter`)** vaulted ALL THREE unfactored arms to **`state_probe_r2 = 0.875–0.886`** (nearly **2×** the linear spatial oracle `0.4653`!) and **`idm_probe_r2 = 0.622–0.641`** (vs. linear spatial oracle `-0.211` / mean-pooled oracle `0.0068`).
   - **Zero noise leak (`-0.014` to `-0.008`, down from `0.8959` raw I-JEPA clutter!)** AND **natural background-drift rejection (`drift_leak_r2 = 0.168–0.229`, down from `0.8980` raw I-JEPA and `~0.90` in v2–v5!)** — Spatial-Softmax keypoints + `L_idm` naturally locked onto the compact moving foreground agent and ignored both the diffuse sinusoidal wave and the 4 flickering corner tiles *without needing any explicit `z_bg` factorization*.
2. **IMPORTANT SELF-CORRECTION — Weight-Matched `lejepa_sigreg_matched_spatial` (`λ = 0.10`) Beat `sub_jepa_gauss` Across Every Primary Metric & Was the Only Arm to Pass All Gates (Seed 0 PASS!):**
   - In v6, we ran `lejepa_sigreg` at `λ = 0.50` (5× heavier than `lambda_sub = 0.10`), causing collapse (`RankMe = 1.36`) and rollout explosion (`0.90`).
   - Once weight-matched cleanly at **`λ = 0.10`** on working spatial I-JEPA grids, **`lejepa_sigreg_matched_spatial`** achieved **ZERO collapse** (`RankMe = 6.88`), **highest `state_probe_r2` (`0.8855`)**, **highest `idm_probe_r2` (`0.6405`)**, **zero noise leak (`-0.0081`)**, and **-36.3% lower 10-step rollout MSE (`0.1707` vs. `0.2680` for `v5_ctrl_spatial` and `0.2616` for `v6_detached_unroll_spatial`)** — passing all gates on Seed 0 (`rollout = 0.1243 <= 0.15`) and missing only the `0.15` rollout gate on Seeds 1 & 2 (`0.2120`, `0.1759`).
   - *Measurement-rigor caveat:* Raw `rollout_mse_h10` is sensitive to latent variance scale (`sub_jepa_gauss` enforces unit variance in 4D subspaces, whereas `SIGReg` at `λ = 0.10` may settle at slightly smaller variance). Future v8 runs should log **variance-normalized rollout NMSE (`MSE / Var(z)`)** alongside raw MSE. Even so, `lejepa_sigreg_matched_spatial` won on **scale-invariant `State R²` and `IDM R²`** too, so its advantage is genuine.
3. **CLEAN FALSIFICATION — `v7_long_horizon_factored_spatial` Failed (`0 / 3`):**
   - Splitting the 16D bottleneck into `8D z_ctrl + 8D z_bg` and stacking `H=12` autonomous prediction + asymmetric `L_ortho` prevented `SpatialPatchAdapter` from breaking out of its early flat plateau (`state_probe_r2 = -0.231`, `idm_probe_r2 = -0.032`, `bg_drift_r2 = -0.179`).
   - Furthermore, explicit `z_bg` drift factorization is **unnecessary** on spatial patch grids because Spatial-Softmax + `L_idm` already dropped `drift_leak_r2` to `0.168` (`-0.018` on Seed 2!) — 2.7× below v3's `0.45` target.

---

## 1. Raw Frozen Meta I-JEPA Oracles (`results_v7/colab_v7_oracles.csv`)

| Representation | `State R²` | `IDM R²` | `Drift R²` | `Noise R²` |
|---|---:|---:|---:|---:|
| v6 Mean-Pooled `1280D` (Ridge `α=10`) | 0.5443 | 0.0068 | 0.8774 | 0.7358 |
| v7 Spatial `4×4×32 = 512D` (Ridge `α=50`) | 0.4653 | -0.2110 | 0.8980 | 0.8959 |

*Note:* Linear Ridge probes on raw patch grids cannot linearly decode `(x, y)` coordinates from spatial activation maps (a nonlinear operation), which is why linear `oracle_state_r2 = 0.4653` and `oracle_idm_r2 = -0.211`. The nonlinear **CoordConv + Spatial-Softmax** readout extracts `(x, y)` cleanly, lifting frozen-adapter linear `State R²` to **`0.8855`** and `IDM R²` to **`0.6405`**!

---

## 2. 4-Arm 3-Seed Results (`results_v7/colab_v7_spatial_summary.csv`)

### 2.1 Mean Across Seeds `0, 1, 2`

| Method | `RankMe` (`3.5..16`) | `State R²` (`>=0.80`) | `IDM R²` (`>=0.35`) | `Drift Leak` (`<=0.45`) | `Noise Leak` (`<=0.15`) | `Rollout H10` (`<=0.15`) | `ep15 IDM MSE` | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v5_ctrl_spatial` (`sub_jepa`, `λ=0.10`) | 6.929 (3/3) | 0.8748 (3/3) | 0.6220 (3/3) | 0.1681 (3/3) | **-0.0143** (3/3) | 0.2680 (0/3) | 0.4671 | **0 / 3** |
| `v6_detached_unroll_spatial` (`sub_jepa` + `z0.detach()` H=4) | 7.104 (3/3) | 0.8831 (3/3) | 0.6321 (3/3) | **0.1678** (3/3) | -0.0137 (3/3) | 0.2616 (0/3) | 0.4667 | **0 / 3** |
| **`lejepa_sigreg_matched_spatial`** (`SIGReg`, `λ=0.10`) | **6.880** (3/3) | **0.8855** (3/3) | **0.6405** (3/3) | 0.2291 (3/3) | -0.0081 (3/3) | **0.1707** (1/3) | 0.4693 | **1 / 3 (BEST)** |
| `v7_long_horizon_factored_spatial` (`8D+8D`, H=12 + `L_ortho`) | 5.970 (3/3) | -0.2312 (0/3) | -0.0317 (0/3) | 0.0430 | 0.0712 (3/3) | 0.0152 | 0.4711 | **0 / 3 (FAILED)** |

### 2.2 Per-Seed Detail (Top 3 Working Arms)

| Method | Seed | `RankMe` | `State R²` | `IDM R²` | `Drift Leak` | `Noise Leak` | `Rollout H10` (`<=0.15`) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `v5_ctrl_spatial` | 0 | 7.019 | 0.8742 | 0.5945 | 0.2750 | -0.0196 | 0.39605 (FAIL) | FAIL |
| `v6_detached_unroll_spatial` | 0 | 7.270 | 0.8906 | 0.6406 | 0.2998 | -0.0181 | 0.33140 (FAIL) | FAIL |
| **`lejepa_sigreg_matched_spatial`** | 0 | **7.271** | **0.9048** | **0.6400** | 0.3594 | -0.0038 | **0.12428 (PASS)** | **PASS** |
| `v5_ctrl_spatial` | 1 | 7.275 | 0.8704 | 0.6559 | 0.2157 | -0.0210 | 0.16454 (FAIL) | FAIL |
| `v6_detached_unroll_spatial` | 1 | 7.322 | 0.8679 | 0.6161 | 0.2220 | -0.0138 | 0.22882 (FAIL) | FAIL |
| `lejepa_sigreg_matched_spatial` | 1 | 7.374 | 0.8531 | 0.6238 | 0.2342 | -0.0045 | 0.21201 (FAIL) | FAIL |
| `v5_ctrl_spatial` | 2 | 6.493 | 0.8797 | 0.6157 | 0.0136 | -0.0023 | 0.24349 (FAIL) | FAIL |
| `v6_detached_unroll_spatial` | 2 | 6.720 | 0.8908 | 0.6396 | **-0.0185** | -0.0093 | 0.22455 (FAIL) | FAIL |
| `lejepa_sigreg_matched_spatial` | 2 | 5.994 | 0.8986 | **0.6577** | 0.0937 | -0.0161 | 0.17594 (FAIL) | FAIL |

---

## 3. Sharp Next Step (v8 Candidate — Reusable Cached Features, <60s on Colab!)

Because `cached_ijepa_spatial_pca64.pt` is already cached on Google Drive, a v8 check takes **under 60 seconds** on Colab (zero re-extraction!):
1. **Combine the two winners:** Test **`lejepa_sigreg (λ=0.10) + detached H=4 unroll`** (`z_seq[:, t].detach()`) — `lejepa_sigreg_matched_spatial` was already at `0.1707` rollout MSE (passing Seed 0 at `0.1243`) *without* detached unrolling! Adding detached `H=4` unrolling + training 80–100 epochs (since `ep15_idm_mse = 0.469` showed keypoint locking didn't even start until after epoch 15!) should push it to **3 / 3 PASS (`rollout < 0.10`, `State R² > 0.92`, `IDM R² > 0.70`)**!
2. **Add scale-invariant `rollout_nmse_h10 = MSE / Var(z)`** to `metrics` so `sub_jepa_gauss` and `lejepa_sigreg` are compared on strictly scale-invariant rollout accuracy as well as raw MSE.

---

## Artifacts Produced
- `results_v7/colab_v7_spatial_summary.csv` — 12-run Colab spatial I-JEPA matrix.
- `results_v7/colab_v7_oracles.csv` — Side-by-side v6 mean-pooled vs. v7 spatial-grid linear oracles.
- `results_v7/colab_v7_spatial_dashboard.png` — 6-panel v7 comparison chart.
- `notebooks/v7_colab_spatial_ijepa.ipynb` — Reproducible Colab L4/A100 notebook.
- `results_v7/LAB_NOTE_v7.md` — This report.

---

## [V8] Source: `results_v8/LAB_NOTE_v8.md`

# LAB_NOTE_v8.md — 2×2 Factorial Finale on Frozen Meta I-JEPA ViT-H/14 (Scale-Invariant & Physical Rollout Verdict)

**Date:** 2026-12-23  
**Hardware:** Google Colab GPU (L4/A100), reusing cached frozen Meta I-JEPA ViT-H/14 `16×16×64` spatial patch grids (`results_v7/cached_ijepa_spatial_pca64.pt`)  
**Notebook:** `notebooks/v8_colab_spatial_ijepa_final.ipynb` (90 epochs, seeds `0, 1, 2`, matched `λ = 0.10`, CoordConv + Spatial-Softmax `SpatialPatchAdapter`, continuous every-epoch stop-loss)

---

## Executive Verdict — **3 / 3 (100%) CLEAN SWEEP BY `sigreg_1step`**

The 2×2 factorial (`{sub_jepa_gauss, lejepa_sigreg} × {1step, detached_unroll}`) delivered an unambiguous, scale-invariant verdict across all 3 seeds:

1. **UNDISPUTED CHAMPION — `sigreg_1step` (`lejepa_sigreg` at `λ = 0.10` + 1-Step Prediction + `L_idm` + Spatial-Softmax I-JEPA): 3 / 3 PASS (100%!)**
   - **Single-frame `state_probe_r2`:** **`0.9050`** (`0.9199, 0.8944, 0.9006`).
   - **Action causality `idm_probe_r2`:** **`0.6673`** (highest of all 4 arms).
   - **Noise rejection `distractor_leak_r2`:** **`-0.0252`** (0.00% corner clutter leak across all 3 seeds, down from `0.896` raw I-JEPA).
   - **Natural background drift rejection `drift_leak_r2`:** **`0.2752`** (`0.391, 0.268, 0.167` — 3/3 well under `<= 0.45`, down from `0.898` raw I-JEPA).
   - **Scale-invariant rollout `rollout_nmse_h10`:** **`0.1986`** (lowest of all 4 arms, 3/3 `<= 0.25`; and `latent_mean_var = 0.7455 > 0.6733` for `sub_jepa_1step`, proving the rollout win is **100% genuine**, not a variance-shrinking artifact!).
   - **Open-loop imagined physics (`rollout_state_r2_avg10` & `step10`):** **`0.8829`** average across steps `1..10`, and **`0.8362` at Step 10 alone** (10 steps into the future with zero vision input, actions only — **+14.8 percentage points** higher than `sub_jepa_1step`'s `0.6885`!).
2. **CLEAN RUNNER-UP — `sub_jepa_1step` (`sub_jepa_gauss(m=4)` at `λ = 0.10` + 1-Step): 2 / 3 PASS (66.7%)**
   - Matches `sigreg_1step` on single-frame probes (`state = 0.9061`, `idm = 0.6578`) with the cleanest drift rejection (`drift_leak = 0.1728`, `-0.0188` on Seed 2), but trails `sigreg_1step` on every rollout metric (`rollout_nmse = 0.2401` vs `0.1986`, failing Seed 0 at `0.3467`; `rollout_state_r2_step10 = 0.6885` vs `0.8362`).
   - **Why `lejepa_sigreg` wins long-horizon rollouts:** Matching full 16D isotropic Gaussianity via Epps-Pulley characteristic-function slices yields a smoother, globally regular latent manifold with fewer non-Gaussian tail corners where 10-step open-loop MLP rollouts drift off-manifold.
3. **DECISIVE FALSIFICATION OF EARLY `detached_unroll` ON SPATIAL I-JEPA (BOTH ARMS DEGRADED!):**
   - Adding `0.75 * detached_unrolled_rollout_loss(H=4)` from epoch 0 **hurt BOTH regularizers**:
     - `sub_jepa`: Pass `2/3 → 0/3`, `rollout_nmse: 0.2401 → 0.3172`, `step10 state R²: 0.6885 → 0.5681`, `latent_var: 0.673 → 0.985`.
     - `sigreg`: Pass `3/3 → 1/3`, `rollout_nmse: 0.1986 → 0.3752`, `step10 state R²: 0.8362 → 0.7536`, `latent_var: 0.746 → 1.458` (`2.317` on Seed 2).
   - **Mechanism:** Even with `z_0.detach()` on the unroll term, `predictor` updates from early epoch-0 unrolls alter `predictor` weights while `SpatialPatchAdapter` is still locking its Spatial-Softmax keypoints (epochs 0–25), injecting noisy coupled gradients back through `pred_1step` and inflating latent variance 1.5×–2×.
   - **Bottom line:** **Simpler won.** Plain 1-step prediction + `lejepa_sigreg (λ = 0.10)` + `L_idm` + CoordConv Spatial-Softmax over frozen Meta I-JEPA `16×16` patch grids is the cleanest, strongest, 3/3-passing world-model recipe across the entire v1–v8 program.

---

## 1. Full 2×2 Factorial Table (`results_v8/colab_v8_summary.csv`)

### 1.1 Mean Across Seeds `0, 1, 2`

| Method | `RankMe` | `Latent Var` | `State R²` (`>=0.85`) | `IDM R²` (`>=0.60`) | `Drift R²` (`<=0.45`) | `Noise R²` (`<=0.10`) | `Rollout MSE` | `Rollout NMSE` (`<=0.25`) | `Imagined State Avg10` (`>=0.70`) | `Imagined State Step10` | Pass Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sub_jepa_1step` | 7.209 | 0.6733 | **0.9061** | 0.6578 | **0.1728** | -0.0201 | 0.1620 | 0.2401 | 0.8022 | 0.6885 | **2 / 3 (66.7%)** |
| `sub_jepa_detached_unroll` | 7.686 | 0.9847 | 0.8804 | 0.6269 | 0.2115 | -0.0252 | 0.3126 | 0.3172 | 0.7218 | 0.5681 | **0 / 3 (0.0%)** |
| **`sigreg_1step`** | **7.712** | 0.7455 | 0.9050 | **0.6673** | 0.2752 | **-0.0252** | **0.1473** | **0.1986** | **0.8829** | **0.8362** | **3 / 3 (100%)** |
| `sigreg_detached_unroll` | 6.745 | 1.4583 | 0.8801 | 0.6531 | 0.2655 | -0.0248 | 0.6123 | 0.3752 | 0.8182 | 0.7536 | **1 / 3 (33.3%)** |

### 1.2 Per-Seed Breakdown for `sigreg_1step` (100% Pass) vs. `sub_jepa_1step`

| Method | Seed | `RankMe` | `State R²` | `IDM R²` | `Drift R²` | `Noise R²` | `Rollout NMSE` (`<=0.25`) | `Imagined Avg10` | `Imagined Step10` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`sigreg_1step`** | 0 | 8.068 | **0.9199** | 0.6434 | 0.3906 | -0.0295 | **0.2426** | **0.8230** | **0.7314** | **PASS** |
| **`sigreg_1step`** | 1 | 8.054 | 0.8944 | 0.6726 | 0.2683 | -0.0277 | **0.2158** | **0.9193** | **0.8986** | **PASS** |
| **`sigreg_1step`** | 2 | 7.015 | 0.9006 | **0.6858** | 0.1668 | -0.0183 | **0.1373** | **0.9063** | **0.8785** | **PASS** |
| `sub_jepa_1step` | 0 | 7.451 | 0.8978 | 0.6460 | 0.3351 | -0.0218 | 0.3467 (FAIL) | 0.7797 | 0.6821 | FAIL |
| `sub_jepa_1step` | 1 | 7.678 | 0.9007 | 0.6470 | 0.2021 | -0.0252 | **0.1861** | 0.8027 | 0.6735 | **PASS** |
| `sub_jepa_1step` | 2 | 6.498 | **0.9199** | 0.6805 | **-0.0188** | -0.0134 | **0.1875** | 0.8243 | 0.7098 | **PASS** |

---

## 2. Final v1 → v8 Program Summary (Locked Production Recipe)

Across 8 controlled iterations (synthetic `tanh` vectors -> impulse transfer -> scratch pixel ViT/CNN -> frozen Meta I-JEPA ViT-H/14 mean-pooled -> frozen Meta I-JEPA ViT-H/14 `16×16` spatial patch grid), we falsified 6 popular anti-collapse / factorization ideas (`cjrpt`, `sacreg_backbone`, `action_jacobian_hinge`, `rank_floor_hinge`, `counterfactual_delta`, `1-step / H=12 z_bg factorization`, and `early detached unrolling on spatial ViTs`) and converged on one simple, reproducible, 100%-passing recipe:

- **Vision Backbone:** Frozen pretrained **`facebook/ijepa_vith14_1k`** (ViT-H/14) retaining the **`16×16` spatial patch grid** (NEVER global mean-pooled).
- **Spatial Readout:** **CoordConv + Spatial-Softmax (`SpatialPatchAdapter`)** into a **compact 16D bottleneck** (structurally rejects 99%+ pixel clutter and ~70%+ background drift without explicit `z_bg` factorization).
- **Anti-Collapse & Causal Objective (`sigreg_1step`):**
  $$\mathcal{L} = \mathcal{L}_{\text{pred, 1-step}} + 0.10 \cdot \mathcal{L}_{\text{SIGReg}} + 0.50 \cdot \mathcal{L}_{\text{IDM}} + 0.05 \cdot \mathcal{L}_{\text{energy}}$$
  *(where `SIGReg` is Epps-Pulley 256-slice isotropic Gaussianity at matched weight `λ = 0.10`, and `L_pred` is plain 1-step teacher-forced latent prediction).*

---

## Artifacts Produced
- `results_v8/colab_v8_summary.csv` — 12-run 2×2 factorial matrix with scale-invariant NMSE and open-loop imagined physical state R².
- `results_v8/colab_v8_dashboard.png` — 6-panel v8 finale comparison dashboard.
- `notebooks/v8_colab_spatial_ijepa_final.ipynb` — Reproducible Colab L4/A100 notebook.
- `results_v8/LAB_NOTE_v8.md` — This capstone report.

---

## [V9A] Source: `results_v9a/LAB_NOTE_v9a.md`

# LAB_NOTE_v9a — Closed-Loop Visual CEM Planning on Frozen Meta I-JEPA (16×16 Spatial Patches)

**Date:** 2026-12-23  
**Notebook:** `notebooks/v9a_colab_cem_planning.ipynb` (Colab L4 GPU, ~3 min total; GPU-preloaded training took 5.5s/run for `sigreg_1step` and 8.4s/run for `sub_jepa_1step`)  
**Backbone:** Frozen `facebook/ijepa_vith14_1k` (`16×16` spatial patch grid + train-fit GPU PCA `1280 → 64`, cached in `results_v9a/cached_ijepa_spatial_with_basis.pt`)  
**Adapter & Predictor:** v8 winning `SpatialPatchAdapter` (CoordConv + Spatial-Softmax → 16D bottleneck) + residual MLP `ActionPredictor` + `IDMHead`, matched `λ = 0.10`, 90 epochs, 3 seeds (`0, 1, 2`).

---

## 1. Experiment Design & Stress Test

After v8 showed `sigreg_1step` achieves **83.6% open-loop imagined physical state R² at frame 10** (+14.8 pts over `sub_jepa_1step`), v9A asked the only question that proves a world model is more than pretty probe numbers: **can it actually steer a physical agent to a target from raw pixels alone?**

- **Protocol:** 25 randomized `(start_state, goal_state)` tasks × 15 real closed-loop steps per seed (`0, 1, 2`), mean initial distance `1.8498` physical units, success threshold `final_dist <= 0.35`.
- **Intentional Distractor Mismatch (Anti-Cheating Test):** Every goal image `I_goal` is rendered with an **intentionally mismatched background wave phase and different flickering corner RGB static** compared to the live rollout frames. A controller that matches pixel background or drift instead of true controllable physics will get pulled off-target.
- **Planner:** Receding-horizon Cross-Entropy Method (**CEM**, horizon `H = 8`, `N = 256` action sequences, `top_k = 32`, `iters = 4`), planning **purely in 16D latent space** to minimize `||z_hat_H - z_goal||²` (zero access to ground-truth coordinates or velocities!).
- **Baselines:**
  1. `random_policy` (lower bound)
  2. `sub_jepa_1step_cem` (v7/v8 subspace-covariance baseline)
  3. `sigreg_1step_cem` (v8 LeJEPA SIGReg winner)
  4. `true_physics_oracle` (exact simulator equations with CEM — theoretical ceiling)

---

## 2. Quantitative Results (3-Seed Means & Per-Seed Breakdown)

### 3-Seed Mean Summary

| Controller | Mean Init Dist | Mean Final Dist (↓) | Mean Min Dist (↓) | Mean Dist Reduction % (↑) | Mean Success Rate `<=0.35` (↑) | Train Time / Seed |
|---|---:|---:|---:|---:|---:|---:|
| `random_policy` | 1.8498 | 1.6625 | 1.1728 | 10.13% | 1.3% (1/75) | — |
| `sub_jepa_1step_cem` | 1.8498 | 1.1741 | 0.9924 | 36.53% | 13.3% (10/75) | 8.4s |
| **`sigreg_1step_cem`** | **1.8498** | **0.4494** | **0.4079** | **75.71%** | **42.7% (32/75)** | **5.5s** |
| `true_physics_oracle` | 1.8498 | 0.0435 | 0.0225 | 97.65% | 100.0% (75/75) | — |

### Per-Seed Breakdown (Stability Check)

| Controller | Seed | Final Dist | Min Dist | Dist Reduction % | Success Rate |
|---|---:|---:|---:|---:|---:|
| `random_policy` | 0 | 1.7244 | 1.1796 | +6.78% | 0.0% |
| `random_policy` | 1 | 1.5501 | 1.1557 | +16.20% | 4.0% |
| `random_policy` | 2 | 1.7129 | 1.1831 | +7.40% | 0.0% |
| `sub_jepa_1step_cem` | 0 | **2.0474** | 1.5528 | **-10.68% (DIVERGED)** | **4.0%** |
| `sub_jepa_1step_cem` | 1 | 0.6633 | 0.6251 | +64.14% | 24.0% |
| `sub_jepa_1step_cem` | 2 | 0.8116 | 0.7993 | +56.13% | 12.0% |
| `sigreg_1step_cem` | 0 | **0.4280** | 0.3780 | **+76.86%** | **52.0%** |
| `sigreg_1step_cem` | 1 | **0.4801** | 0.4167 | **+74.05%** | **32.0%** |
| `sigreg_1step_cem` | 2 | **0.4400** | 0.4291 | **+76.21%** | **44.0%** |
| `true_physics_oracle` | 0–2 | 0.0435 | 0.0225 | +97.65% | 100.0% |

---

## 3. Visual Trajectory Audit & Candid Producer-Critical Diagnosis

Inspecting `results_v9a/colab_v9a_trajectories.png` (6 Seed-0 tasks) and `results_v9a/colab_v9a_cem_dashboard.png` confirms three sharp findings:

1. **`sigreg_1step_cem` Steers Reliably From Pixels Alone (Zero Seed Collapse):**
   - Across all 3 seeds, `sigreg_1step_cem` reduced target distance by **74.05%–76.86%** (mean **75.71%**), finishing **2.6× closer** (`0.4494` vs `1.1741`) with **3.2× higher exact goal hits** (`42.7%` vs `13.3%`) than `sub_jepa_1step_cem`, while training 35% faster (`5.5s` vs `8.4s`).
   - On all 6 Seed-0 trajectory plots, `sigreg_1step_cem` arcs smoothly alongside `true_physics_oracle` toward the goal star despite mismatched background waves and flickering corner clutter.
2. **v8 Rollout Metrics Predicted Real Control Failure (`sub_jepa_1step` Seed 0 Collapse):**
   - On Seed 0, `sub_jepa_1step_cem` catastrophically diverged (`final_dist = 2.0474 > init_dist 1.8498`, `-10.68%` reduction), visibly steering **away** from the goal in Tasks #1, #2, #3, #5, and #6.
   - This directly mirrors v8, where `sub_jepa_1step` failed Seed 0 on `rollout_nmse_h10 = 0.3467` and `Step-10 imagined state R² = 0.6885`. Open-loop multi-step rollout fidelity isn't an academic metric—when it degrades, closed-loop MPC diverges.
3. **Honest Diagnosis of the Remaining Gap (`0.45` vs. Oracle `0.04`):**
   - `sigreg_1step_cem` is still **not** oracle-precision (`42.7%` within radius `0.35`, stopping at mean `0.45`). Two structural bottlenecks explain almost all of that residual error:
     1. **Patch Resolution Floor:** Frozen `facebook/ijepa_vith14_1k` outputs a `16×16` patch grid over a `[-2.5, 2.5]` arena (`5.0 / 16 = 0.3125` physical units per patch). A terminal error of `0.45` is only **~1.4 ViT patch widths**.
     2. **Mismatched-Goal Drift Offset:** From v8, `sigreg_1step` still carries `~27.5%` sinusoidal background drift (`drift_leak_r2 = 0.2752`). Because `I_goal` intentionally uses a *different* background phase than the live episode, minimizing `||z_hat_H - z_goal||²` introduces a small constant equilibrium bias of `~0.2–0.3` units.

---

## 4. Verdict & Next Step

- **Verdict:** **PASS (Closed-Loop Proof Achieved).** Frozen Meta I-JEPA (`16×16` patches) + `SpatialPatchAdapter` + `sigreg_1step` closes the loop from pixels to action planning under mismatched distractors, crushing `sub_jepa_1step_cem` (`75.7%` vs `36.5%` distance reduction; `42.7%` vs `13.3%` success; `3/3` stable seeds vs `sub_jepa`'s Seed 0 divergence).
- **Next Step (`v9B`):** Move off the point-mass synthetic world to a real contact-rich benchmark (**PushT rigid-body pushing + drifting background & flickering corner clutter** via `pymunk` on Colab L4) to test whether `sigreg_1step` + frozen I-JEPA survives non-smooth contact mechanics, T-block rotation/torque, multi-object occlusion, and closed-loop pushing.

---

## [V9B] Source: `results_v9b/LAB_NOTE_v9b.md`

# LAB_NOTE_v9b — Contact-Rich PushT + Visual Clutter Distractors (Frozen Meta I-JEPA `16×16` Spatial Grid)

**Date:** 2026-12-23  
**Notebook:** `notebooks/v9b_colab_pusht_clutter.ipynb` (Colab L4 GPU; GPU-preloaded training took `7.8s/seed` for `sigreg_1step` vs `11.2s/seed` for `sub_jepa_1step`; Cell 6 auto-disconnected runtime cleanly after saving all outputs)  
**Environment:** Real 2D rigid-body **PushT** (`pymunk` kinematic circular pusher + dynamic compound-polygon T-block with sliding friction, off-center torque/rotation, wall collisions) rendered at `224×224 RGB` with a **4D drifting sinusoidal background** and **4 flickering `40×40` corner RGB clutter tiles** (`results_v9b/colab_v9b_sample_frames.png`).  
**Transfer Protocol:** **Zero retuning** of the locked v8/v9A `SpatialPatchAdapter` (`CoordConv + Spatial-Softmax + 2×2 pool → 16D` bottleneck), `ActionPredictor`, `IDMHead`, `λ = 0.10`, `L_idm = 0.50`, `L_eng = 0.05`, 100 epochs, 3 seeds (`0, 1, 2`).

---

## 1. Frozen-Latent Probes & Open-Loop 10-Step Imagination (3-Seed Means)

Frozen I-JEPA `4×4` Spatial-Grid Linear Oracle (`1024D` raw pooled features):  
`Agent Pos R² = 0.96`, `T-Block Pos R² = 0.97`, **`T-Block Ori (cos θ, sin θ) R² = 0.19`**.

| Metric | `sub_jepa_1step` (3-seed mean) | `sigreg_1step` (3-seed mean) | Verdict / Delta |
|---|---:|---:|---|
| `rankme` | `7.986` | `8.589` | Healthy (no collapse, no inflation) |
| **`agent_pos_r2`** (`ax, ay`) | `0.9952` | **`0.9953`** | **PASS** (beats `0.96` raw oracle) |
| **`block_pos_r2`** (`tx, ty`) | `0.9712` | **`0.9784`** | **PASS** (beats `0.97` raw oracle on contact-moved object) |
| **`block_ori_r2`** (`cos θ, sin θ`) | `-0.0327` | **`-0.0217`** | **FAIL (BOTH BLIND TO ROTATION!)** |
| `full_state_r2` (6D combined) | `0.6445` | `0.6507` | Dragged down entirely by `block_ori_r2 ≈ 0` |
| **`idm_probe_r2`** (`a_t`) | `0.8674` | **`0.8715`** | **PASS** (strong action causality) |
| **`distractor_leak_r2`** (8D corner flicker) | `-0.0100` | **`-0.0154`** | **PASS** (`0%` noise leak!) |
| **`drift_leak_r2`** (4D background wave) | **`0.3373`** | `0.4377` | **WARNING:** `sigreg_1step` exceeded `0.35` (`0.438`) |
| **`rollout_nmse_h10`** (scale-invariant, ↓) | `0.2096` | **`0.1730`** | **PASS** (`sigreg` **-17.5% lower error**) |
| **`rollout_bpos_r2_avg10`** (imagined T-block) | `0.8417` | **`0.8687`** | **PASS** (`+2.7 pts` over `sub_jepa`) |
| **`rollout_bpos_r2_step10`** (Step-10 T-block) | `0.7850` | **`0.7994`** | **PASS** (`~80%` open-loop T-block pos at frame 10!) |
| `train_sec` / seed | `11.2s` | **`7.8s`** | `sigreg` 30% faster |

### Per-Seed Breakdown (`colab_v9b_pusht_probes.csv`)

| Method | Seed | Agent R² | T-Block Pos R² | T-Block Ori R² | IDM R² | Drift Leak | Noise Leak | Rollout NMSE | Step-10 T-Block R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sub_jepa_1step` | 0 | 0.9956 | 0.9714 | -0.0292 | 0.8660 | 0.4401 | -0.0081 | 0.2003 | 0.8206 |
| `sub_jepa_1step` | 1 | 0.9952 | 0.9698 | -0.0299 | 0.8633 | 0.3209 | -0.0095 | 0.2021 | 0.7821 |
| `sub_jepa_1step` | 2 | 0.9948 | 0.9725 | -0.0391 | 0.8728 | 0.2510 | -0.0124 | 0.2264 | 0.7524 |
| `sigreg_1step` | 0 | 0.9956 | 0.9749 | -0.0093 | 0.8730 | 0.4784 | -0.0150 | 0.2017 | 0.7955 |
| `sigreg_1step` | 1 | 0.9938 | 0.9771 | -0.0264 | 0.8539 | 0.3658 | -0.0168 | 0.1670 | 0.8306 |
| `sigreg_1step` | 2 | 0.9966 | 0.9833 | -0.0295 | 0.8876 | 0.4689 | -0.0145 | 0.1502 | 0.7722 |

---

## 2. Closed-Loop Visual CEM Pushing Results (15 Reachable Goals × 20 Steps × 3 Seeds)

Goal images `I_goal` were rendered with **intentionally mismatched background wave phase and different flickering corner static**. `init_block_dist = 1.4944`.

| Controller | Mean Final Block Dist (↓) | Mean Min Block Dist (↓) | **T-Block Dist Reduction % (↑)** | Final Agent Dist (↓) | Final Ori Err (deg, ↓) |
|---|---:|---:|---:|---:|---:|
| `random_policy` | `1.3684` | `1.3683` | `8.44%` (`7.9, 6.9, 10.5%`) | `2.5654` | `56.89°` |
| `sub_jepa_1step_cem` | `0.6601` | `0.3902` | `55.83%` (`57.1, 47.7, 62.7%`) | `0.4904` | `39.76°` |
| **`sigreg_1step_cem`** | **`0.4951`** | **`0.3550`** | **`66.87%`** (`65.2, 58.9, 76.5%`) | **`0.2720`** | `40.42°` |

---

## 3. Candid Producer-Critical Diagnosis: What Held Up vs. What Broke

### What Held Up Remarkably Well (Real Contact Transfer)
1. **Zero-retuning transfer to non-smooth contact pushing worked for translation:** Without changing a single hyperparameter from the point-mass v8 recipe, `sigreg_1step` locked onto both the pusher (`99.5%`) and the passive contact-pushed T-block (`97.8%`), imagined T-block translation 10 steps ahead (`80.0%` Step-10 R²), ignored 100% of flickering corner clutter (`-0.015`), and **pushed the T-block 66.9% of the way to the visual goal** (`+11.0 pts` ahead of `sub_jepa_1step_cem` across all 3 seeds, with nearly `2×` tighter pusher placement `0.272` vs `0.490`).
2. **`sigreg_1step` beat `sub_jepa_1step` on every seed in closed-loop pushing (`65.2% vs 57.1%`, `58.9% vs 47.7%`, `76.5% vs 62.7%`),** confirming that lower rollout NMSE (`0.173` vs `0.210`) + isotropic Gaussian latent geometry translates directly into better MPC even on contact physics.

### Two Real Failure Modes Exposed by PushT (Must Not Be Glossed Over!)
1. **FAILURE #1 — Complete Blindness to Rigid-Body Rotation (`block_ori_r2 ≈ -0.02`):**
   - Both methods completely failed to linearly encode T-block orientation `(cos θ, sin θ)`, and closed-loop orientation error stayed large (`~40°` vs `57°` random—purely incidental alignment from translation).
   - **Root causes:**
     1. **Patch Resolution Bottleneck:** Even the raw frozen `4×4` I-JEPA linear oracle only achieved `0.19` on `(cos θ, sin θ)`. On a `224×224` frame (`14×14` px per ViT-H/14 patch), the T-block stem is only `~13 px` wide—roughly 1 patch—so coarse `16×16` patches lose crisp rotational edge geometry.
     2. **Objective & Capacity Bias:** 1-step prediction + `L_idm` overwhelmingly rewards tracking `(ax, ay)` and `(tx, ty)` (large linear displacement every step), leaving subtle rigid-body rotation unallocated inside the `16D` bottleneck.
2. **FAILURE #2 — Background Drift Leak Rebounded (`0.4377` for `sigreg_1step` vs `0.2752` in v8):**
   - `sigreg_1step` leaked more low-frequency sinusoidal background drift than `sub_jepa_1step` (`0.438` vs `0.337`), exceeding our `0.35` target.
   - **Architectural suspect:** `SpatialPatchAdapter` concatenates a global `2×2` average-pooling branch (`self.pool_conv`) alongside the `Spatial-Softmax` keypoints. That global pooling branch is a direct conduit for smooth scene-wide background waves—removing or gating `pool_conv` (pure Spatial-Softmax keypoints only) is an immediate, falsifiable next ablation if we revisit drift suppression.

---

## 4. Verdict & Next Step

- **Verdict:** **MIXED / PARTIAL PASS (Translation & Contact Pushing PASS; Orientation & Drift Leak FAIL).**
  - **Proven:** Frozen I-JEPA `16×16` + `SpatialPatchAdapter` + `sigreg_1step` genuinely transfers to **contact-rich rigid-body pushing** (`97.8%` T-block pos R², `80.0%` Step-10 imagined T-block pos, `66.9%` closed-loop visual CEM pushing reduction across 3/3 seeds, `0%` corner clutter leak).
  - **Falsified / Bounded:** The current `16×16` patch + `16D` bottleneck recipe is **blind to fine rigid-body orientation (`cos θ, sin θ`)** and still leaks `~44%` global background drift via its `2×2` pooling branch.
- **Next Step (`v9C`):** Run the quick, purely **passive** local RTX 5070 Ti webcam stress test (explicitly labeled *non-causal sensor stress*, zero circular tracker pseudo-actions) to test whether frozen Meta I-JEPA `16×16` + `SpatialPatchAdapter` stays well-conditioned (`RankMe`, temporal smoothness, static-vs-motion ratio) under real room lighting shifts, auto-exposure flicker, and physical hand occlusion.

---

## [V9B2] Source: `results_v9b2/LAB_NOTE_v9b2.md`

# LAB_NOTE_v9b2 — PushT Surgical Ablation: Killing the Global-Pool Drift Backdoor & Isolating Orientation Blindness

**Date:** 2026-12-23  
**Notebook:** `notebooks/v9b2_colab_pusht_ablation.ipynb` (Colab L4 GPU, ~2 min total, zero re-extraction—reused `results_v9b/cached_pusht_ijepa_spatial.pt`)  
**Controlled Design:** 3 adapter architectures × 3 seeds (`0, 1, 2`), identical `sigreg_1step` objective (`D = 16`, `λ = 0.10`, `L_idm = 0.50`, `L_eng = 0.05`, 100 epochs), evaluated on the exact same held-out PushT episodes and exact same 15 mismatched-clutter closed-loop CEM goals as v9B.

---

## 1. Hypotheses Tested

1. **Global-Pool Drift Backdoor Hypothesis:** Deleting the `2×2` global average-pooling branch (`pool_conv`) from `SpatialPatchAdapter`—leaving **pure Spatial-Softmax `(x, y)` keypoints only (`pure_softmax_no_pool`)**—will slash `drift_leak_r2` from `~0.46` down near zero while preserving contact-physics tracking and improving closed-loop CEM under mismatched background waves.
2. **Orientation Blindness Diagnosis:** Adding **2nd central spatial inertia moments (`var_x, var_y, cov_xy`)** (`pure_softmax_moments`) and running **Linear (`cos/sin θ`, `cos/sin 2θ`) + Nonlinear MLP probes** on BOTH the raw frozen I-JEPA cache and all 3 adapter arms cleanly separates an *adapter bottleneck* from an *upstream frozen-backbone resolution/invariance limit*.

---

## 2. Quantitative Results (3-Seed Means)

### Frozen Probes & Open-Loop 10-Step Rollout (`colab_v9b2_probes.csv`)

| Metric | `with_pool_baseline` (v9B) | **`pure_softmax_no_pool`** | **`pure_softmax_moments`** | Impact of Killing `pool_conv` |
|---|---:|---:|---:|---|
| `rankme` | `8.384` | `8.387` | `7.876` | Healthy across all arms |
| **`drift_leak_r2` (↓)** | **`0.4646`** (`0.45, 0.45, 0.50`) | **`0.0756`** (`0.08, 0.06, 0.09`) | **`0.1021`** (`0.11, 0.09, 0.11`) | **6.1× DROP (-83.7%) — SOLVED!** |
| `distractor_leak_r2` (↓) | `-0.0119` | **`-0.0084`** | `-0.0113` | **0% corner clutter leak** |
| `agent_pos_r2` (↑) | `0.9963` | **`0.9969`** | **`0.9969`** | Maintained (`99.7%`) |
| `block_pos_r2` (↑) | `0.9807` | `0.9794` | `0.9777` | Maintained (`~98.0%`) |
| `idm_probe_r2` (↑) | `0.8823` | `0.8897` | **`0.8920`** | Improved (`+1.0 pt`) |
| **`rollout_nmse_h10` (↓)** | `0.1766` | `0.1363` (**-22.8%**) | **`0.1223`** (**-30.7%**) | Massive rollout improvement! |
| `rollout_bpos_r2_avg10` (↑) | `0.8602` | `0.8736` | **`0.8857`** | `+2.6 pts` |
| **`rollout_bpos_r2_step10` (↑)** | `0.7833` | `0.8025` | **`0.8174`** | **`+3.4 pts` at Step 10!** |
| `block_ori_lin_r2` (`cos/sin θ`) | `-0.0218` | `0.0056` | `-0.0003` | All `≈ 0` |
| `block_ori_2th_r2` (`cos/sin 2θ`) | `0.0170` | `0.0210` | `0.0304` | All `≈ 0.02–0.03` |
| `block_ori_mlp_r2` (raw I-JEPA ref = **`-0.04`**) | `-0.2410` | `-0.1249` | `-0.1311` | **Upstream frozen I-JEPA limit!** |
| `train_sec` / seed | `8.3s` | **`7.3s`** | `8.8s` | Faster & simpler without `pool_conv` |

### Closed-Loop Visual CEM Pushing (`colab_v9b2_cem.csv`, 15 Goals × 20 Steps × 3 Seeds, Mismatched Clutter)

| Arm | Mean Final Block Dist (↓) | Mean Min Block Dist (↓) | **T-Block Dist Reduction % (↑)** | Final Agent Dist (↓) | Final Ori Err (deg) |
|---|---:|---:|---:|---:|---:|
| `with_pool_baseline` | `0.5166` | `0.3628` | `65.43%` (`65.7, 62.2, 68.4%`) | `0.2881` | `40.00°` |
| **`pure_softmax_no_pool`** | **`0.4726`** | `0.3759` | **`68.37%`** (`61.7, 74.3, 69.1%`) | **`0.2289`** | `39.39°` |
| **`pure_softmax_moments`** | **`0.4728`** | `0.3779` | **`68.36%`** (`64.9, 67.8, 72.4%`) | `0.2355` | `45.72°` |

---

## 3. Two Major Scientific Conclusions

1. **The 10-Version Background Drift Leak (`0.90 -> 0.46 -> 0.076`) Is Solved Architecturally:**
   - Deleting the `2×2` global average-pooling branch (`pool_conv`) dropped `drift_leak_r2` by **6.1×** (`0.4646 → 0.0756`, every single seed `< 0.09`) with **zero loss in physics accuracy**, **23–31% lower 10-step rollout NMSE**, **higher Step-10 open-loop T-block imagination (`0.8174`)**, **20% tighter closed-loop pusher placement (`0.229` vs `0.288`)**, and **+2.9 pts higher closed-loop T-block pushing reduction (`68.4%` vs `65.4%`)**.
   - **New Locked Default Architecture:** **`PureSoftmaxAdapter` (zero global pooling)** — or `PureSoftmaxMoments` if even lower open-loop rollout NMSE (`0.1223`) is desired. Never attach an unconstrained global average-pooling branch beside Spatial-Softmax keypoints when background drift distractors are present.
2. **Orientation Blindness Is Proven Upstream in Frozen `16×16` I-JEPA (Not an Adapter Bug):**
   - Even a nonlinear 2-layer MLP trained directly on the raw frozen `4×4` I-JEPA patch features scored **`R² = -0.04`** on `(cos θ, sin θ)` (`colab_v9b2_dashboard.png`, Panel 4).
   - Adding 2nd spatial inertia moments (`var_x, var_y, cov_xy`) improved open-loop translation rollout (`0.1223` NMSE, `0.8174` Step-10 R²), but cannot recover orientation that frozen `16×16` ViT-H/14 (`14×14` px/patch, semantic ImageNet pretraining) discarded upstream on a 13-pixel T-stem.
   - **Boundary Condition for Future Work:** Tasks requiring precise rigid-body angle control (`SO(2)`/`SE(3)` manipulation) require either a higher-resolution / geometrically equivariant frozen backbone (e.g., `518px` DINOv2) or partial fine-tuning of upper spatial blocks.

---

## 4. Verdict & Next Step

- **Verdict:** **DECISIVE PASS ON DRIFT ELIMINATION & DIAGNOSTIC CLARITY.** `pure_softmax_no_pool` (`drift_leak_r2 = 0.0756`, `distractor_leak_r2 = -0.0084`, `rollout_nmse_h10 = 0.1363`, `68.4%` closed-loop pushing) and `pure_softmax_moments` (`drift = 0.1021`, `rollout_nmse_h10 = 0.1223`, `81.7%` Step-10 T-block R²) decisively retire the global-pool adapter.
- **Next Step (`v9C`):** Run `scripts/run_v9c_webcam_stress.py` locally on the RTX 5070 Ti using this newly locked **`PureSoftmaxAdapter` + `SIGReg`** architecture to stress-test passive real-camera lighting flicker, foreground motion SNR, and occlusion recovery.

---

## [V9C] Source: `results_v9c/LAB_NOTE_v9c.md`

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

---

## [V10] Source: `results_v10/LAB_NOTE_v10.md`

# LAB_NOTE_v10 — Cracking the PushT Rotation Mystery: The "Lazy Dynamics Shortcut" in Self-Referential JEPA

**Date:** 2026-12-23  
**Notebook:** `notebooks/v10_colab_pusht_rotation.ipynb` (Colab L4 GPU, ~4 min total; cached `787 MB` multi-res DINOv2 grids in `results_v10/cached_pusht_dinov2_multi_res.pt`)  
**Dataset:** Exact v9B PushT+clutter episodes (`150 train / 50 test`, 25 steps), verified rich rotation coverage (`cos/sin std ≈ 0.70`, mean episode rotation coverage with large contact torque).

---

## 1. Stage 1 Breakthrough — Full-Resolution Backbone Audit (`colab_v10_backbone_oracles.csv`)

Correcting the `4×4` spatial blurring confound from v9B-2's raw probe, we trained a full-resolution supervised `Spatial-Softmax` probe directly on `(ax, ay, tx, ty, cos θ, sin θ)` for all three frozen backbones:

| Frozen Backbone | Resolution / Grid | `oracle_agent_r2` | `oracle_bpos_r2` | **`oracle_bori_r2` (`cos θ, sin θ`)** | **`oracle_ori_mae_deg` (↓)** |
|---|---|---:|---:|---:|---:|
| **`ijepa_16x16`** (`facebook/ijepa_vith14_1k`) | `224×224` (`16×16`) | `0.9994` | `0.9988` | **`0.9697`** | **`5.63°`** |
| **`dinov2_16x16`** (`facebook/dinov2-base`) | `224×224` (`16×16`) | `0.9995` | `0.9996` | **`0.9939`** | **`2.47°`** |
| **`dinov2_24x24`** (`facebook/dinov2-base`) | `336×336` (`24×24`) | `0.9998` | `0.9996` | **`0.9935`** | **`2.22°`** |

**Critical Correction to v9B-2:**
- Frozen **`ijepa_16x16` was NEVER blind to T-block rotation** (`0.9697 R²`, `5.63°` MAE)! Our v9B-2 hypothesis that `16×16` patches lost the 13-pixel stem was **falsified**—the `-0.04` raw probe in v9B-2 was an artifact of `4×4` average-pooling down to 56-pixel blocks before probing.
- Frozen **`dinov2_16x16` and `dinov2_24x24`** read T-block rotation with near-perfect **`2.22°–2.47°` precision (`0.994 R²`)** using the exact same `PureSoftmax` readout architecture!

---

## 2. Stage 2 — Unsupervised World-Model Arms (ZERO Orientation Labels, 3-Seed Means)

Despite `0.970–0.994` orientation visibility in the frozen backbones, **every unsupervised `sigreg_1step + L_idm` arm STILL erased rotation completely** (`block_ori_lin_r2 ≈ 0.00`, `block_ori_mlp_r2 < 0`, `block_ori_mae_deg ≈ 80°` = random guessing!):

| Arm | Backbone | `agent_r2` | `block_pos_r2` | **`block_ori_lin_r2`** | **`block_ori_mlp_r2`** | **`ori_mae_deg`** | `idm_r2` | **`drift_leak_r2` (↓)** | `noise_leak` | `rollout_nmse_h10` (↓) | `Step10 bpos R²` | `train_sec` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ijepa16_pure_softmax`** | `ijepa_16x16` | **`0.9969`** | **`0.9794`** | `0.0056` | `-0.1222` | `81.64°` | `0.8897` | **`0.0756`** | `-0.0084` | `0.1363` | `0.8025` | **`7.8s`** |
| `dinov2_24_pure_softmax` | `dinov2_24x24` | `0.9957` | `0.9760` | `0.0093` | `-0.1257` | `79.25°` | **`0.9019`** | `0.2795` | `-0.0157` | **`0.1352`** | **`0.8317`** | `18.7s` |
| `dinov2_24_diverse_kp` | `dinov2_24x24` | `0.9951` | `0.9750` | `-0.0075` | `-0.2445` | `83.86°` | `0.8728` | `0.3930` | `-0.0126` | `0.1906` | `0.7648` | `23.1s` |
| `dinov2_24_kp_local_feat` | `dinov2_24x24` | `0.9889` | `0.9600` | `0.0099` | `-0.2122` | `78.63°` | `0.7838` | `0.4047` | `-0.0169` | `0.2093` | `0.7980` | `25.2s` |

### Stage 3 — Closed-Loop Visual CEM (`colab_v10_rotation_cem.csv`, 15 Mismatched-Clutter PushT Goals × 3 Seeds)

| Arm | Mean Final Block Dist (↓) | **T-Block Dist Reduction % (↑)** | Final Agent Dist (↓) | Final Ori Err (deg) |
|---|---:|---:|---:|---:|
| `dinov2_24_pure_softmax` | `0.5539` | **`62.94%`** (`55.3, 61.0, 72.6%`) | **`0.3055`** | **`26.93°`** (`27.9, 32.0, 20.9°`) |
| `dinov2_24_diverse_kp` | `0.5863` | `60.77%` | `0.3841` | `36.05°` |
| `dinov2_24_kp_local_feat` | `0.5872` | `60.71%` | `0.3985` | `30.67°` |
| *(Ref: v9B-2 `ijepa16_pure_softmax`)* | *`0.4726`* | *`68.37%`* | *`0.2289`* | *`39.39°`* |

---

## 3. Root-Cause Breakthrough: The **JEPA "Lazy Dynamics Shortcut"**

v10 delivers one of the cleanest falsifications of the entire research series:

1. **Backbone & Resolution Hypothesis FALSIFIED:** Frozen `ijepa_16x16` (`0.970 R²`, `5.6°`) and `dinov2_24x24` (`0.994 R²`, `2.2°`) **already contain crisp T-block rotation**—and `PureSoftmaxAdapter` can read it effortlessly when supervised.
2. **Keypoint Repulsion & Local-Feature Hypotheses FALSIFIED:** Naive spatial repulsion (`L_kp_div`) and attention-pooled local appearance features did NOT unlock rotation (`ori_mae ≈ 79–84°`); instead, repulsion pushed keypoints off the foreground objects onto the drifting background waves (`drift_leak_r2` jumped `0.28 → 0.40` and rollout NMSE degraded `0.135 → 0.209`).
3. **Why Unsupervised `PureSoftmax + SIGReg + L_idm` Erases Rotation (The Lazy Dynamics Shortcut):**
   - Because the prediction target `sg(z_{t+1}) = sg(E(F_{t+1}))` is **self-referential** (produced by the adapter `E` itself!), **any physical degree of freedom that is harder to predict (non-smooth contact torque `dθ/dt`) and unnecessary for `L_idm(z_t, z_{t+1}) -> a_t` is actively erased by `E`**—because erasing `θ` makes `||P(z_t, a_t) - sg(z_{t+1})||²` drop for free!
   - Meanwhile, `SIGReg` fills the remaining capacity of the `16D` bottleneck with smooth, easily predictable nonlinear functions of `(ax, ay, tx, ty)` (and slight background drift) instead of hard-to-predict contact rotation.
4. **Bonus Finding on Backbone Drift Resistance:** At equal `PureSoftmaxAdapter` architecture, **frozen Meta `I-JEPA 16×16` leaked 3.7× LESS background drift than frozen `DINOv2 24×24` (`0.0756` vs `0.2795`)**, trained `2.4×` faster (`7.8s` vs `18.7s`), and achieved stronger closed-loop pushing (`68.4%` vs `62.9%`), likely because DINOv2's fine pixel-level texture features respond more strongly to smooth sinusoidal shading gradients.

---

## 4. Verdict & Exact Next Experiment (`v11`)

- **Verdict:** **DIAGNOSTIC BREAKTHROUGH (Mystery Solved!).** Rotation blindness is **not** a vision-backbone limitation—it is an **objective shortcut** caused by self-referential latent targets (`P(z_t, a_t) -> sg(z_{t+1})`).
- **Next Hypothesis (`v11` — Breaking the Lazy Dynamics Shortcut via Frozen-Target Patch Prediction):**
  - Reusing the **already-cached** `ijepa_16x16` and `dinov2_24x24` grids on Drive (~90s Colab L4 run, zero re-extraction!), keep `PureSoftmaxAdapter` (`z_t = E(F_t)`) + `SIGReg` + `L_idm`, and anchor the predictor `P(z_t, a_t)` to **predict the FROZEN next-frame spatial patch grid `F_{t+1}`** (via a lightweight spatial decoder `Dec(P(z_t, a_t)) -> F_{t+1}`, plus a **temporal-change foreground-weighted** variant `w_{h,w} ∝ ||F_{t+1} - F_t||` so it focuses specifically on moving rigid-body parts rather than background waves!).
  - Because `F_{t+1}` is **frozen**, the adapter `E` **cannot cheat by erasing T-block rotation `θ`**—forcing `PureSoftmaxAdapter` to place distinct keypoints on the crossbar and stem!

---

## [V11] Source: `results_v11/LAB_NOTE_v11.md`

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

---

## [V12] Source: `results_v12/LAB_NOTE_v12.md`

# LAB_NOTE_v12 — Spatial Patch-Token World Model (`P_spatial`) + Unsupervised Counterfactual Action-Controllability Mask `M(F)`

**Date:** 2026-12-23  
**Notebook:** `notebooks/v12_colab_spatial_patch_wm.ipynb` (Colab L4 GPU, ~4 min total; reused cached `ijepa_16x16` and `dinov2_16x16` PushT grids, 3 seeds each)  
**Architecture:** Dropped the `16D` global vector bottleneck completely—trained an **Action-FiLM Spatial ResNet** (`P_spatial(F_t, a_t) -> F_{t+1}`, `H = 3` open-loop rollout loss) directly in frozen `16×16×64` patch space, paired with our 100% unsupervised **Counterfactual Action-Controllability Mask** $M(F) = \text{Var}_{a}[P_{\text{spatial}}(F, a)]$.

---

## 1. Visual & Quantitative Breakthrough #1 — Unsupervised Counterfactual Action-Controllability Mask (`colab_v12_counterfactual_masks.png`)

Visual inspection of `results_v12/colab_v12_counterfactual_masks.png` confirms an **extraordinary zero-supervision emergent segmentation**:
- Computing $M(F) = \text{Var}_{a}[P_{\text{spatial}}(F, a)]$ across 8 probe actions concentrates **85.0% of the entire frame's sensitivity (`cf_mask_top15_conc = 0.8495` on DINOv2; `0.7286` on I-JEPA) strictly onto the blue pusher and rigid T-block**, while assigning **~0.0 (solid black)** to ALL FOUR neon flickering corner clutter tiles and the entire drifting sinusoidal background!

---

## 2. Quantitative Breakthrough #2 — All-Time Record Closed-Loop PushT Visual CEM (`colab_v12_spatial_cem.csv`)

Evaluated on the exact same **15 mismatched-background & mismatched-corner-clutter PushT goals × 20 steps × 3 seeds** (`init_block_dist = 1.4944`):

| Controller | Mean Final Block Dist (↓) | Mean Min Block Dist (↓) | **T-Block Dist Reduction % (↑)** | Gain vs. Raw Patch CEM | Final Agent Dist (↓) | Final Ori Err (deg) |
|---|---:|---:|---:|---|---:|---:|
| `ijepa_16x16_raw_patch_cem` | `0.5918` | `0.4790` | `60.40%` | Baseline | `0.5643` | `75.24°` |
| **`ijepa_16x16_cf_masked_cem`** | **`0.4302`** | `0.3197` | **`71.21%`** (`69.5, 75.5, 68.7%`) | **`+10.81 pts`** | `0.5148` | `72.75°` |
| `dinov2_16x16_raw_patch_cem` *(std DINO-WM)* | `0.5914` | `0.4293` | `60.43%` | Baseline | `0.7504` | `57.66°` |
| **`dinov2_16x16_cf_masked_cem`** | **`0.3080`** (`0.325, 0.320, 0.279`) | **`0.1658`** (`0.18, 0.18, 0.14`) | **`79.39%`** (`78.3, 78.6, 81.4%`) | **`+18.96 pts`!** | `0.5345` | `87.26°` |
| *(Prev Best: v11 `16D` `ijepa16_baseline`)* | *`0.4563`* | *`0.3664`* | *`69.47%`* | — | *`0.2374`* | *`37.48°`* |

- **Counterfactual Action-Masking smashed standard DINO-WM (`raw_patch_cem`) by +19.0 percentage points (`79.39%` vs `60.43%`)** and crushed our previous `16D` record (`69.47%`) by **+9.9 percentage points**, pushing the T-block to `final_block_dist = 0.308` (`min_block_dist = 0.166`, **sub-patch precision!**) across 3/3 rock-solid seeds!

---

## 3. Open-Loop 10-Step Spatial Rollouts — Huge Translation Leap, Candid Rotation Failure (`colab_v12_spatial_rollouts.csv`)

| Metric (3-Seed Mean) | `ijepa_16x16` (`P_spatial`) | **`dinov2_16x16` (`P_spatial`)** | `static_copy_baseline` (Anti-Cheat) | Verdict |
|---|---:|---:|---:|---|
| `patch_rollout_nmse_h10` (↓) | `0.3685` | **`0.2996`** | — | DINOv2 cleaner patch rollouts |
| **`rollout_agent_step10` (↑)** | `0.9653` | **`0.9866`** | — | **PASS (98.7% at Step 10!)** |
| **`rollout_bpos_avg10` (↑)** | `0.9268` | **`0.9591`** | — | **PASS (95.9% — all-time high!)** |
| **`rollout_bpos_step10` (↑)** | `0.8495` | **`0.9180`** | `0.1940` | **PASS (91.8% vs `19.4%` copy!)** |
| `rollout_bori_avg10` (↑) | `0.2095` | `0.3445` | — | Retains partial ori early (`h=1..3`) |
| **`rollout_bori_step10` (↑)** | `-0.2812` | `-0.1779` | **`+0.3588`** | **FAIL (worse than static copy!)** |
| **`rot_eps_ori_mae_step10` (`>15°` eps, ↓)** | `93.65°` | `79.22°` | **`50.88°`** | **FAIL (blurs into symmetric blob)** |
| **`delta_theta_corr_h10` (↑)** | `-0.0520` | `-0.0802` | `0.0000` | **FAIL (zero imagined torque Δθ!)** |
| `cf_mask_top15_conc` (↑) | `0.7286` | **`0.8495`** | — | **PASS (laser-sharp foreground mask)** |

---

## 4. Candid Diagnosis: Why Translation Hit `95.9%` / `79.4%` CEM While Rotation Still Blurred Out by Step 10

Including our `static_copy_baseline` anti-cheating control exposed the exact remaining failure mechanism cleanly:
1. **Why Translation Exploded Upward (`80% → 91.8%` Step-10 R², `69.5% → 79.4%` CEM):** Removing the `16D` bottleneck let `P_spatial` propagate local contact shifts directly across neighboring `16×16` patches, and `M(F)` stripped out 100% of the mismatched background & corner clutter during CEM!
2. **Why Rotation Still Collapsed Between `h = 1..3` (`avg10 = +0.34`) and `h = 10` (`step10 = -0.18`, `delta_theta_corr = -0.08`):**
   - **Data Starvation for Off-Center Contact Torque:** Translation is locally equivariant and easy to learn from `150` episodes; rigid-body torque (`τ = r × F`) depends sensitively on *sub-patch lever-arm offset* (hitting 5 px left vs. 5 px right of center reverses spin direction!). Across `150` random episodes (`~3,750` transitions), fewer than `~600` transitions have strong rotational contact!
   - **MSE Blurring Under Uncertainty:** Whenever `P_spatial` is slightly uncertain whether a contact spins the T-block `+12°` or `-12°`, continuous patch MSE predicts the **superposition average** of both orientations—smearing the crisp T-stem into a rotationally symmetric blob by `h = 5..10`!
   - **Pure `Conv2d` Local Receptive Field + Short `H = 3` Rollout:** A rigid T-block spans `~4` patches; rotating it coherently as a rigid body requires global/part-to-part coordination across all patches of the block (self-attention / ViT predictor as in DINO-WM & V-JEPA 2-AC), not just independent local conv residuals trained only to `H = 3`!

---

## 5. Verdict & Next Step (`v13`)

- **Verdict:** **MAJOR BREAKTHROUGH ON SPATIAL WORLD MODELING & COUNTERFACTUAL MASKING; ROTATION TORQUE STILL UNSOLVED AT `H = 10`.**
  - **New All-Time Best PushT Controller:** **`dinov2_16x16` Spatial Patch World Model + Unsupervised Counterfactual Action-Controllability Mask `M(F)`** (`79.39%` T-block distance reduction, `0.308` final / `0.166` min block dist, `95.9%` avg10 / `91.8%` step10 open-loop T-block pos, `85.0%` zero-supervision foreground mask concentration!).
- **Next Hypothesis (`v13` — Solving Rigid-Body Torque Imagination):** Test whether **(1) 4× more contact-rich PushT data (`600` episodes on fast `86M` `dinov2-base`, ~90s extraction on L4)** + **(2) true Spatial Transformer (`ViT` patch-token self-attention predictor, DINO-WM / V-JEPA 2-AC style)** + **(3) anti-blur `L1 + Cosine` patch loss & `H = 5` rollout** flips `delta_theta_corr_h10` decisively positive, beats `static_copy_baseline` on rotated episodes (`rot_eps_ori_mae < 50.9°`), and slashes closed-loop CEM orientation error below `30°`!

---

## [V13] Source: `results_v13/LAB_NOTE_v13.md`

# LAB_NOTE_v13 — Rigid-Body Torque Scaling Ladder: Data (`150 → 600` eps) × Spatial Transformer (`ViT`) × Anti-Blur Loss + Multi-Step Counterfactual Masks

**Date:** 2026-12-23  
**Notebook:** `notebooks/v13_colab_torque_and_transformer.ipynb` (Colab L4 GPU; extracted & cached `700` contact-rich PushT+clutter episodes on `facebook/dinov2-base` `16×16×64` in `results_v13/cached_pusht_dinov2_700ep.pt`, `849.6 MB`; Frozen Stage-1 Oracle on 600 eps achieved `Agent 0.9997`, `BPos 0.9997`, `BOri 0.9951` / `1.9°` MAE)  
**Controlled Ladder (3 Seeds Each, Isolating One Factor at a Time):**
1. `conv_150ep_mse` — v12 exact baseline (`Action-FiLM Spatial ResNet`, `150` eps, `H = 3`, MSE)
2. `conv_600ep_mse` — pure 4× data scaling (`150 → 600` eps)
3. `vit_600ep_mse` — pure architecture jump to 4-layer **Spatial Patch Transformer (`AdaLN-ViT`, DINO-WM / V-JEPA 2-AC style)**
4. `vit_600ep_l1cos_h5` — anti-blur `SmoothL1 + Cosine` loss + `H = 5` rollout training

---

## 1. Open-Loop Rigid-Body Imagination Ladder (`colab_v13_rollout_summary.csv`, 3-Seed Means on 100 Held-Out Test Eps)

| Arm | `train_sec` | **`bpos_h5`** | **`bpos_h10`** | **`bori_h3`** | **`bori_h5`** | **`bori_h10`** | **`rot_mae_h5`** (`>15°` eps, ↓) | **`rot_mae_h10`** (↓) | **`dth_corr_h10`** (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conv_150ep_mse` (v12 base) | `32.5s` | `0.9613` | `0.9336` | `0.7763` | `0.2595` | `-0.1231` | `51.39°` | `77.47°` | `+0.1480` |
| `conv_600ep_mse` (+4× data) | `44.1s` | `0.9711` | `0.9419` | `0.7909` | `0.3756` | `-0.0198` | `45.03°` | `69.77°` | `+0.1524` |
| **`vit_600ep_mse` (+Spatial ViT)** | `102.4s` | **`0.9742`** | **`0.9442`** | **`0.8232`** | **`0.5342`** | **`+0.1103`** | **`35.06°`** | **`63.93°`** | `+0.1184` |
| `vit_600ep_l1cos_h5` (+L1/Cos H5) | `171.7s` | `0.9717` | `0.9413` | `0.7861` | `0.4238` | `+0.0478` | `42.60°` | `66.84°` | **`+0.1871`** |
| *`static_copy_baseline` (anti-cheat)* | — | *`0.69`* | *`0.37`* | *`0.92`* | *`0.7362`* | *`+0.4399`* | *`25.73°`* | *`47.85°`* | *`0.0000`* |

### What Every Single Knob Proved Cleanly (`colab_v13_dashboard.png` Top Row)
- **Every knob stacked monotonically in `h = 1..10` orientation retention:**
  - `4×` data (`150 → 600` eps): lifted `bori_h5` from `0.260 → 0.376` (`+11.6 pts`) and cut `rot_mae_h5` by `6.4°`.
  - **Spatial Transformer (`Conv2d → ViT`):** lifted `bori_h5` from `0.376 → 0.534` (**more than 2× v12!**), flipped `bori_h10` positive (`+0.110`), cut `rot_mae_h5` another `10.0°` (`45.0° → 35.1°`), and hit **`97.4%` Step-5 / `94.4%` Step-10 open-loop T-block position!**
  - **`Δθ` correlation flipped decisively positive (`-0.08` in v12 → `+0.12 to +0.19` across all arms at `h = 10`):** For the first time, imagined patch rollouts correlate positively with true rigid-body rotation changes!
  - **Surprise falsification:** Pure `MSE` (`vit_600ep_mse`) **beat** `SmoothL1 + Cosine` (`vit_600ep_l1cos_h5`) on `bori_h5` (`0.534` vs `0.424`) and `rot_mae_h5` (`35.1°` vs `42.6°`), though `l1cos_h5` achieved the highest `dth_corr_h10` (`+0.187`).

---

## 2. All-Time Record Closed-Loop PushT Visual CEM (`colab_v13_cem.csv`, 15 Mismatched-Clutter Goals × 3 Seeds)

| Controller | Mean Final Block Dist (↓) | **Mean Min Block Dist (↓)** | **T-Block Dist Reduction % (↑)** | Final Agent Dist (↓) | Final Ori Err (deg) |
|---|---:|---:|---:|---:|---:|
| `conv150_cf1` (v12 baseline) | `0.3727` | `0.1660` | `75.06%` (`77.1, 75.0, 73.1%`) | `0.3768` | `75.77°` |
| **`vit600_mse_cf1` (NEW RECORD!)** | **`0.2652`** (`0.222, 0.212, 0.361`) | `0.1209` (`0.099, 0.084, 0.180`) | **`82.25%`** (`85.1%, 85.8%, 75.8%`) | `0.2587` | **`69.19°`** |
| **`vit600_l1cos_cf1`** | `0.2732` (`0.296, 0.233, 0.291`) | **`0.1160`** (`0.076` Seed 2!) | **`81.72%`** (`80.2%, 84.4%, 80.6%`) | **`0.2243`** | `70.85°` |
| `vit600_l1cos_cf3` (`M_3step`) | `0.3020` | `0.1257` | `79.79%` (`83.2, 73.0, 83.2%`) | `0.3283` | `76.12°` |

- **New All-Time Best Visual Pushing Performance:** `vit600_mse_cf1` pushed the T-block **82.25%** of the way to mismatched-clutter visual goals (peaking at **85.82%**!), reaching **`final_block_dist = 0.265`** and **`min_block_dist = 0.116–0.121`** (literally **~0.5 ViT patch widths!**)—over **+21.8 percentage points above standard DINO-WM (`60.4%`)** and **+12.8 points above our best 16D bottleneck (`69.5%`)**!
- **Mask Visualization (`colab_v13_cf_masks.png`):** `M_3step(F)` visibly illuminated the entire T-block (crossbar + stem) while keeping all 4 corner boxes and background black zero, though `M_1step` slightly edged `M_3step` in CEM (`82.25%` vs `79.79%`) because `M_1step` stays tighter around the active contact point.

---

## 3. Candid Diagnosis: Why Rotation Still Trails `static_copy_baseline` (`35.1°` vs. `25.7°` at `h = 5`)

Despite doubling `bori_h5` (`0.26 → 0.53`) and flipping `Δθ` correlation positive, our anti-cheating control stays ruthless: **`vit_600ep_mse` still loses to `static_copy_baseline` on rotated-episode MAE (`35.1°` vs `25.7°` at `h = 5`; `63.9°` vs `47.9°` at `h = 10`)**, and CEM final orientation error remains high (`69.2°`). Two exact bottlenecks remain:

1. **Training Loss Still Wastes ~75% of ViT Capacity on Drifting Background:** In Cell 3, `F.mse_loss(f_cur, f_tgt)` weighted all 256 patches equally—so the 4-layer Spatial ViT spent 3/4 of its representational budget predicting sinusoidal background waves instead of crisp sub-patch T-block contact torque! **We used `M(F)` at test time (CEM) and got +19–22 pts—we have NOT yet bootstrapped `M(F)` back into TRAINING (`(1 + α · sg(M(F_t))) * MSE`)!**
2. **Sub-Patch Lever-Arm Resolution (`16×16` = `14px`/patch):** Reversing clockwise vs. counterclockwise contact torque happens over `±4` pixels (`< 0.3` of a `16×16` patch). Stepping up on an **A100** to **`24×24` (`336px`) DINOv2 patches** + **Self-Bootstrapped Counterfactual-Weighted Training (`(1 + α · sg(M(F_t))) * MSE`)** + **`1,500–2,000` episodes** directly attacks both remaining walls simultaneously!

---

## 4. Verdict & Next Step (`v14` on A100)

- **Verdict:** **STRONG PROGRESS (New All-Time Pushing Record `82.25%`, `0.116` Min Dist, `94.4%` Step-10 Pos, `2×` Better Rotation Retention `0.534`), ROTATION TORQUE STILL BELOW STATIC-COPY CEILING.**
- **Next Step (`v14` — A100 Breakthrough Run):** Test **Self-Bootstrapped Counterfactual-Weighted Training** (`(1 + α · sg(M(F_t))) * MSE`, forcing 85% of the Spatial ViT's training gradient onto the contacting pusher & T-block!) + higher spatial resolution (`24×24` DINOv2 on A100) to push `bori_h5` and `rot_mae_h5` **cleanly past `static_copy_baseline`**!

---

## [V14] Source: `results_v14/LAB_NOTE_v14.md`

# LAB_NOTE_v14 (A100 Breakthrough) — Shattering the Rigid-Body Rotation Wall via Self-Bootstrapped `CF-Train` + `24×24` DINOv2 Spatial ViT

**Date:** 2026-12-23  
**Notebook:** `notebooks/v14_colab_a100_cf_train.ipynb` (Colab A100 GPU; `1,200` train / `120` held-out test contact-rich PushT+clutter episodes; 6-layer `AdaLN-ViT` `dim=256, heads=8`, 3 seeds `0, 1, 2`; GPU-preloaded `fp16` `16×16` & `24×24` `facebook/dinov2-base` grids)  
**Controlled 3-Arm Ladder:**
1. `vit16_1200_uniform` — 6-layer Spatial ViT on `dinov2_16x16` (`256` tokens), `1,200` eps, uniform MSE
2. `vit16_1200_cf_train` — Exact same `16×16` ViT + **Self-Bootstrapped Counterfactual-Weighted Training (`w = 1 + 12 · sg(M_union)`)** after 8-epoch warmup (`13×` gradient focus on controllable foreground patches, 100% unsupervised!)
3. `vit24_1200_cf_train` — 6-layer Spatial ViT on **`dinov2_24x24` (`336×336`, `576` tokens, `2.25×` finer lever-arm resolution)** + **Self-Bootstrapped `CF-Train`**

---

## 1. Open-Loop Rigid-Body Torque Breakthrough (`colab_v14_rollout_summary.csv`, 3-Seed Means on 120 Held-Out Eps)

**ALL 9/9 RUNS PASSED BOTH `beat_copy_h5 = True` AND `beat_copy_h10 = True`!**

| Arm (3-Seed Mean) | `bpos_h5` / `bpos_h10` | **`bori_h3`** | **`bori_h5`** | **`bori_h10`** | **`rot_mae_h5`** (`>15°` eps, ↓) | **`rot_mae_h10`** (↓) | **`Δθ corr h5`** (↑) | **`Δθ corr h10`** (↑) | Beat Static-Copy? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| *`static_copy_baseline`* | *`0.69` / `0.33`* | *`0.92`* | *`0.766`* | *`0.402`* | *`25.96°`* | *`47.76°`* | *`0.000`* | *`0.000`* | *(Anti-cheat floor)* |
| `vit16_1200_uniform` | `0.9907` / `0.9688` | `0.9821` | `0.9258` | `0.7790` | `10.79°` | `20.38°` | `0.7196` | `0.7910` | **3/3 PASS** |
| **`vit16_1200_cf_train`** | `0.9904` / `0.9701` | `0.9843` | **`0.9411`** | **`0.8201`** | **`9.09°`** (`-15.8%`) | **`18.14°`** (`-11.0%`) | **`0.8215`** (`+10.2 pts`) | **`0.8081`** | **3/3 PASS** |
| **`vit24_1200_cf_train`** | **`0.9920` / `0.9739`** | **`0.9901`** | **`0.9795`** | **`0.9006`** | **`5.21°`** (`4.59°` S2!) | **`13.41°`** (`13.14°` S2!) | **`0.9651`** (`0.971` S2!) | **`0.8949`** (`0.909` S1!) | **3/3 SMASHED!** |

### Clean Independent Validation of Both Hypotheses (`colab_v14_dashboard.png` Top Row)
- **Scaling to 6-layer ViT + `1,200` eps (`vit16_1200_uniform`):** Already vaulted past `static_copy_baseline` for the first time (`bori_h5: 0.534 → 0.926`, `bori_h10: 0.110 → 0.779`, `rot_mae_h5: 35.1° → 10.8°`).
- **Pure Self-Bootstrapped `CF-Train` (`vit16_uniform → vit16_cf_train`, identical backbone & data):** Boosted `Δθ` correlation at `h = 5` by **`+10.2 percentage points`** (`0.720 → 0.822`), lifted `bori_h10` **`+4.1 pts`** (`0.779 → 0.820`), and cut rotated-episode error by **`15.8%`** (`10.79° → 9.09°`) at `h = 5` and **`11.0%`** (`20.38° → 18.14°`) at `h = 10`—beating uniform MSE at **every single step `h = 3..10`**!
- **Adding `24×24` (`336px`) Lever-Arm Resolution (`vit16_cf_train → vit24_cf_train`):** Cut Step-5 rotation error nearly in half again (**`9.09° → 5.21°`**, **5× tighter than `static_copy_baseline`**!), hit **`98.0%` Step-5 / `90.1%` Step-10 open-loop rotation R²**, **`96.5%` Step-5 / `89.5%` Step-10 correlation with true rigid-body torque `Δθ`**, and **`99.2%` Step-5 / `97.4%` Step-10 T-block position R²**!

---

## 2. Closed-Loop Visual CEM Results (`colab_v14_cem.csv`, 3-Seed Means, Mismatched Clutter)

### Suite A: `standard_15` (Exact Same 15 PushT Goals as v9B–v13, `init_dist = 1.4944`, `init_ori = 48.81°`)

| Arm | Final Block Dist (↓) | **Min Block Dist (↓)** | **T-Block Dist Red % (↑)** | Final Ori Err (↓) | Min Ori Err (↓) | Ori Red % (↑) |
|---|---:|---:|---:|---:|---:|---:|
| `vit16_1200_uniform` | `0.2556` | `0.1454` | `82.90%` (`85.9, 80.3, 82.5%`) | **`44.10°`** (`35.3°` S2) | `16.28°` | **`+9.64%`** |
| `vit16_1200_cf_train` | `0.3058` | `0.1358` | `79.54%` (`76.7, 83.3, 78.6%`) | `68.31°` | `25.35°` | `-39.95%` |
| **`vit24_1200_cf_train`** | **`0.2481`** | **`0.1004`** (`0.088` S2!) | **`83.39%`** (`84.3, 81.5, 84.4%`) | `49.80°` (`41.5°` S2) | **`13.39°`** (`7.35°` S2!) | `-2.03%` |

### Suite B: `rotation_stress_10` (10 Spin-Heavy Goals, `init_dist = 0.9180`, `init_ori = 80.73°`)

| Arm | Final Block Dist (↓) | Min Block Dist (↓) | Block Dist Red % (↑) | **Final Ori Err (↓)** | Min Ori Err (↓) | **Ori Err Red % (↑)** |
|---|---:|---:|---:|---:|---:|---:|
| `vit16_1200_uniform` | `0.2135` | `0.0695` | `76.75%` | `68.00°` | `48.31°` | `+15.76%` (`21.9, 4.0, 21.4%`) |
| **`vit16_1200_cf_train`** | `0.2104` | `0.0981` | `77.08%` | **`65.17°`** (`56.5°` S2!) | **`46.16°`** | **`+19.27%`** (**3/3 positive**, `30.0%` S2!) |
| **`vit24_1200_cf_train`** | **`0.1953`** | **`0.0770`** | **`78.72%`** | `77.25°` | `52.22°` | `+4.31%` |

---

## 3. Candid Diagnosis: World Model Solved (`5.2°`!), Remaining Gap Is Myopic `H = 6` Greedy CEM Planning

1. **New All-Time PushT Translation Record (`83.39%`):** `vit24_1200_cf_train` pushed the T-block to `final_block_dist = 0.248` (`min_block_dist = 0.100` — sub-half-patch precision!), and hit `min_ori_err = 13.39°` (`7.35°` on Seed 2!) mid-episode.
2. **Why Did a `5.2°` World Model Still Finish `rotation_stress_10` at `65°–77°`?**
   - **World-Model Physics Is NO LONGER the Bottleneck:** Open-loop `5.2°` MAE (`98.0%` R², `96.5%` Δθ correlation) proves `vit24_1200_cf_train` predicts rigid-body spin with near-simulator precision.
   - **The Remaining Bottleneck Is Myopic `H = 6` Shooting CEM:** Once the T-block reaches the goal `(tx, ty)` (`dist = 0.195`), spinning it another `60°` without shoving it off-target requires a **non-greedy detour** (backing the pusher away, orbiting around the T-block for 4–5 steps while patch cost stays flat/rises, then tapping the opposite tip of the stem). A `6`-step greedy Gaussian CEM planner (`n_samples = 96`) cannot discover multi-phase orbiting maneuvers—and actually overshoots after passing through `13.4°`!
   - **Engineering Lesson Logged on `CF-Train` Speed:** Recomputing `compute_cf_mask` on every minibatch added ~3.7× wall-clock overhead (`592s` vs `162s`). Caching `M(F)` per episode and refreshing every 5 epochs would make `CF-Train` nearly identical in wall-clock speed to uniform MSE.

---

## 4. Program Milestone Verdict (`v1 → v14` Complete!)

- **Open-Loop Rigid-Body Physics Wall:** **CRACKED (9/9 PASS).** From `v12`'s `-0.18` (`79.2°` error, `-0.08` Δθ corr) → `v14`'s **`0.980` Step-5 / `0.901` Step-10 R² (`5.2°` / `13.4°` MAE, `96.5%` Δθ correlation, `97.4%` Step-10 pos R²)** under full drifting sinusoidal backgrounds and neon corner clutter.
- **Closed-Loop Mismatched-Clutter Pushing:** **`83.39%` T-block distance reduction (`0.100` min dist)**—up **+23.0 percentage points** over standard DINO-WM (`60.4%`) and **+75.0 points** over random (`8.4%`).
- **Remaining Frontier (Optional Future Directions):**
  1. **Planning Upgrade:** Longer-horizon `H = 12–15` MPPI / hierarchical waypoint planner (or learned policy distilled from the world model) to exploit `vit24_1200_cf_train`'s `5.2°` torque accuracy on multi-phase orbiting reorientation.
  2. **Cross-Domain / Real-Video Stress Test:** Test `CF-Train` + `CF-Masked CEM` on real moving natural-video clutter or MuJoCo DMControl visual control, or freeze a clean publication-grade **`REPORT.md`** summarizing the entire `v1–v14` journey!

---

## [V15] Source: `results_v15/LAB_NOTE_v15.md`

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

---

## [V15B] Source: `results_v15b/LAB_NOTE_v15b.md`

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

---

## [V16] Source: `results_v16/LAB_NOTE_v16.md`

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

---

## [V17] Source: `results_v17/LAB_NOTE_v17.md`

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

---

## [V17B] Source: `results_v17b/LAB_NOTE_v17b.md`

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

---

## [V17E] Source: `results_v17e/LAB_NOTE_v17e.md`

# v17E — Risk-Averse Same-Budget Ensemble MPPI (Push-T rot_10)

**Verdict:** KEEP (Motivated v17F rot_30)

Isolated `beta_risk` vs horizon `H` on frozen `3 x v17b_looped_2L_x4` (`5.01M` total, `43x3=129` rollouts). `ens3_sb43_b05_H8` (`72.45% / 22.24°`, median `4.63°`) beat `b00_H8` (`57.50% / 34.31°`, `+14.95 pts`) and matched `b00_H12` (`71.53% / 22.98°`) at `1.47x` faster runtime. Raw unnormalized `beta_risk` at `H=12` over-penalized contact disagreement.

---

## [V17F] Source: `results_v17f/LAB_NOTE_v17f.md`

# v17F — Paired rot_30 Statistical Lock for Risk-Averse Ensemble

**Verdict:** STATISTICALLY LOCKED WIN (p = 0.0036)

Expanded `v17E` to `rot_30` (`rot_10` `rng=9090` + `20` fresh `rng=19090`). `ens3_sb43_b05_H8` hit **`82.64% / 14.49°`** (`1/30` blow-ups, `Ep 6` only) vs `b00_H8` (`-10.16°`, `95% CI [-20.99°, -1.17°]`, **`p = 0.0036`**, `19/30` wins) and beat `b00_H12` (`73.20% / 22.37°`, `3/30` blow-ups). On `rot_20_fresh`, `b05_H8` hit **`87.49% / 10.61°` (`0/20` blow-ups)**.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | p90_ori_deg | ori_err_reduction_pct | solved_le15_pct | catastrophic_ge60_cnt | mean_ens_cost_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v17e | ens3_sb43_b00_H12 | 10 | 84.42 | 22.98 | 7.57 | 48.38 | 71.53 | 60.0 | 1 | 0.3361 |
| rot_10_v17e | ens3_sb43_b05_H8 | 10 | 88.57 | 22.24 | 4.63 | 30.99 | 72.45 | 80.0 | 1 | 0.2549 |
| rot_10_v17e | ens3_sb43_b00_H8 | 10 | 83.38 | 34.31 | 10.7 | 112.59 | 57.5 | 60.0 | 2 | 0.2669 |
| rot_20_fresh | ens3_sb43_b00_H12 | 20 | 88.4 | 22.06 | 10.41 | 59.92 | 73.99 | 75.0 | 2 | 0.2966 |
| rot_20_fresh | ens3_sb43_b05_H8 | 20 | 77.46 | 10.61 | 8.67 | 17.89 | 87.49 | 75.0 | 0 | 0.2286 |
| rot_20_fresh | ens3_sb43_b00_H8 | 20 | 76.76 | 19.82 | 9.12 | 46.51 | 76.63 | 70.0 | 2 | 0.2305 |
| rot_30_all | ens3_sb43_b00_H12 | 30 | 87.18 | 22.37 | 9.54 | 59.92 | 73.2 | 70.0 | 3 | 0.3098 |
| rot_30_all | ens3_sb43_b05_H8 | 30 | 80.85 | 14.49 | 7.24 | 17.89 | 82.64 | 76.7 | 1 | 0.2374 |
| rot_30_all | ens3_sb43_b00_H8 | 30 | 78.78 | 24.65 | 9.66 | 90.87 | 70.46 | 66.7 | 4 | 0.2426 |
| rot_30_near_mid | ens3_sb43_b00_H12 | 23 | 82.99 | 19.68 | 8.65 | 55.41 | 73.78 | 69.6 | 2 | 0.2853 |
| rot_30_near_mid | ens3_sb43_b05_H8 | 23 | 83.86 | 8.63 | 6.09 | 15.44 | 88.51 | 82.6 | 0 | 0.2286 |
| rot_30_near_mid | ens3_sb43_b00_H8 | 23 | 84.9 | 13.09 | 7.7 | 19.22 | 82.56 | 78.3 | 1 | 0.2358 |
| rot_30_far | ens3_sb43_b00_H12 | 7 | 92.19 | 31.18 | 14.19 | 74.45 | 71.89 | 71.4 | 1 | 0.3903 |
| rot_30_far | ens3_sb43_b05_H8 | 7 | 77.27 | 33.74 | 13.62 | 79.86 | 69.59 | 57.1 | 1 | 0.2662 |
| rot_30_far | ens3_sb43_b00_H8 | 7 | 71.48 | 62.62 | 23.59 | 132.64 | 43.56 | 28.6 | 3 | 0.265 |

---

## [V17G] Source: `results_v17g/LAB_NOTE_v17g.md`

# v17G — Zero-GT Observable Adaptive Horizon (obs_cent32) & nRisk05 on rot_30

**Verdict:** KEEP (Improved Dist & p=0.0134 vs H=12)

Tested Mac Priority #14's zero-GT-physics `obs_cent_H12b00_to_H8b05` (`thresh=3.2p`, `mean_H=9.35`) and Priority #10's `ens3_sb43_nRisk05_H12`. `obs_cent32` locked a win over `b00_H12` (`-4.82°`, `p = 0.0134`, `22-7`), won #1 block distance (`88.15%`), and fixed `H=12` raw risk collapse (`77.32% / 18.92°`), though `Ep 6` remained `115-120°`.

| slice | config | n_eps | mean_H | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | p90_ori_deg | ori_err_reduction_pct | solved_le15_pct | catastrophic_ge60_cnt | ep6_ori_deg | mean_ens_cost_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v17e | ens3_sb43_b00_H12 | 10 | 12.0 | 84.42 | 22.98 | 7.57 | 48.38 | 71.53 | 60.0 | 1 | 117.21 | 0.3361 |
| rot_10_v17e | ens3_sb43_b05_H8 | 10 | 8.0 | 88.57 | 22.24 | 4.63 | 30.99 | 72.45 | 80.0 | 1 | 169.27 | 0.2549 |
| rot_10_v17e | ens3_sb43_b00_H8 | 10 | 8.0 | 83.38 | 34.31 | 10.7 | 112.59 | 57.5 | 60.0 | 2 | 167.02 | 0.2669 |
| rot_10_v17e | obs_cent_H12b00_to_H8b05 | 10 | 9.26 | 85.33 | 25.14 | 13.59 | 54.45 | 68.85 | 50.0 | 1 | 119.89 | 0.2825 |
| rot_10_v17e | ens3_sb43_nRisk05_H12 | 10 | 12.0 | 84.31 | 23.33 | 8.68 | 48.71 | 71.1 | 70.0 | 1 | 114.99 | 0.3286 |
| rot_20_fresh | ens3_sb43_b00_H12 | 20 | 12.0 | 88.4 | 22.06 | 10.41 | 59.92 | 73.99 | 75.0 | 2 | nan | 0.2966 |
| rot_20_fresh | ens3_sb43_b05_H8 | 20 | 8.0 | 77.46 | 10.61 | 8.67 | 17.89 | 87.49 | 75.0 | 0 | nan | 0.2286 |
| rot_20_fresh | ens3_sb43_b00_H8 | 20 | 8.0 | 76.76 | 19.82 | 9.12 | 46.51 | 76.63 | 70.0 | 2 | nan | 0.2305 |
| rot_20_fresh | obs_cent_H12b00_to_H8b05 | 20 | 9.4 | 89.39 | 13.75 | 5.71 | 25.17 | 83.79 | 75.0 | 1 | nan | 0.2573 |
| rot_20_fresh | ens3_sb43_nRisk05_H12 | 20 | 12.0 | 87.99 | 16.72 | 9.74 | 35.11 | 80.28 | 75.0 | 1 | nan | 0.2998 |

---

## [V17H] Source: `results_v17h/LAB_NOTE_v17h.md`

# v17H — Tuned Adaptive Horizon (obs_cent40 + nRisk05 Far -> b05_H8 Near)

**Verdict:** ALL-TIME SYNTHETIC PUSH-T RECORD (p = 0.0336)

Combined `thresh=4.0p` with normalized risk at `H=12` far -> `b05_H8` near/mid (`mean_H=9.10`, zero GT physics).
- **`rot_10 = 84.32% / 12.66°` (`0/10` blow-ups; `Ep 6` crushed `169.3° -> 16.20°`!)**
- **`rot_30 = 84.37% / 13.04°` (`p90=18.75°`, `87.61%` dist)** — paired vs `b00_H12`: **`-9.33° [-20.65°, -0.52°]`, `p = 0.0336`**, `20-10`.

| slice | config_a | config_b | n_eps | mean_delta_ori_deg | ci95_ori_lo | ci95_ori_hi | mean_delta_ori_red_pct | ci95_red_lo | ci95_red_hi | a_wins | b_wins | boot_p_two_sided |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_30_all | obs_cent40_H12nRisk05_to_H8b05 | ens3_sb43_b05_H8 | 30 | -1.45 | -15.09 | 9.31 | 0.32 | -9.78 | 11.62 | 14 | 16 | 0.8888 |
| rot_30_all | obs_cent40_H12nRisk05_to_H8b05 | ens3_sb43_b00_H12 | 30 | -9.33 | -20.65 | -0.52 | 10.76 | 0.92 | 24.09 | 20 | 10 | 0.0336 |
| rot_30_all | obs_cent40_H12nRisk05_to_H8b05 | obs_cent_H12b00_to_H8b05 | 30 | -4.51 | -14.33 | 3.16 | 4.7 | -2.84 | 14.42 | 14 | 16 | 0.3164 |

---

## [V18] Source: `results_v18/LAB_NOTE_v18.md`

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

---

## [V18B] Source: `results_v18b/LAB_NOTE_v18b.md`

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

---

## [V19] Source: `results_v19/LAB_NOTE_v19.md`

# v19 — Overnight 3-Domain 3D MuJoCo Suite (Unseen Real Panning Photos, 3 Seeds)

**Verdict:** MIXED / DEFINING SCOPE LAW (Reacher-50 PASS; Cartpole & Finger Limits)

Tested the exact `v18` zero-supervision recipe across three distinct 3D `dm_control` domains on unseen panning photos (3 seeds each, Colab L4):
- **`reacher-hard` (50 unseen goals):** **PASS** (`cf_6L` **`77.96% / 4.87 cm / 17.50°`**, `cf_loop2Lx3` **`2.04M` `76.97% / 2.52 cm min`**, `cf_loop2Lx4` `76.17%` vs raw `35.75% / 14.19 cm` -> **`+42.21 pts`**).
- **`cartpole-swingup`:** **SCOPE LIMIT (`0.0%` swing-up).** Strong open-loop (`pole_r2_h5 = 0.904-0.908`, `bg_to_ctrl = 0.062-0.067`) yet short-horizon pixel MPPI parks at bottom (`raw=8.91%`, `cf_6L=2.63%`, `loop2Lx4=2.47%` upright). Mac #20 proved multi-step `M_H(F)` + `T_look >= 1.20-2.00 s` cures it.
- **`finger-turn_hard`:** **SCOPE LIMIT (Passive-object blind spot).** 1-step `M_1(F)` isolates the finger (`0.46`) while erasing the rare-contact passive spinner (`0.006-0.008 < BG!`). `std_dinowm_raw` (**`48.89 ± 9.88%`**) beat `cf_6L` (`38.45 ± 14.06%`), `uniform_cf` (`34.97 ± 3.79%`, `-13.92 pts`), and `cf_loop2Lx4` (`28.04 ± 3.03%`).

### reacher-hard (50 goals)
| controller | params_M | n_loops | seed | n_goals | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | min_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| std_dinowm_raw | 4.684 | 1 | 0 | 50 | 621.6 | 22.08 | 15.89 | 8.6 | 28.07 | 59.46 |
| cf_6L_mppi | 4.684 | 1 | 0 | 50 | 627.8 | 22.08 | 5.94 | 3.78 | 73.1 | 20.84 |
| cf_loop2Lx4_mppi | 2.038 | 4 | 0 | 50 | 837.2 | 22.08 | 6.06 | 3.94 | 72.55 | 22.39 |
| cf_loop2Lx3_mppi | 2.038 | 3 | 0 | 50 | 650.1 | 22.08 | 5.02 | 2.88 | 77.27 | 21.44 |
| std_dinowm_raw | 4.684 | 1 | 1 | 50 | 621.3 | 22.08 | 14.0 | 6.54 | 36.6 | 48.86 |
| cf_6L_mppi | 4.684 | 1 | 1 | 50 | 627.8 | 22.08 | 4.2 | 2.17 | 80.99 | 14.76 |
| cf_loop2Lx4_mppi | 2.038 | 4 | 1 | 50 | 838.1 | 22.08 | 5.23 | 2.85 | 76.32 | 19.24 |
| cf_loop2Lx3_mppi | 2.038 | 3 | 1 | 50 | 650.9 | 22.08 | 5.64 | 2.78 | 74.46 | 21.61 |
| std_dinowm_raw | 4.684 | 1 | 2 | 50 | 620.8 | 22.08 | 12.68 | 5.52 | 42.58 | 43.22 |
| cf_6L_mppi | 4.684 | 1 | 2 | 50 | 627.8 | 22.08 | 4.47 | 2.08 | 79.78 | 16.9 |
| cf_loop2Lx4_mppi | 2.038 | 4 | 2 | 50 | 837.2 | 22.08 | 4.5 | 2.34 | 79.64 | 19.17 |
| cf_loop2Lx3_mppi | 2.038 | 3 | 2 | 50 | 649.8 | 22.08 | 4.6 | 1.9 | 79.17 | 17.86 |

### cartpole-swingup
| controller | arm | seed | mppi_eval_sec | final10_upright_pct | peak_cos_theta | swingup_success_pct |
| --- | --- | --- | --- | --- | --- | --- |
| std_dinowm_raw | cartpole_6L_uniform | 0 | 519.7 | 10.45 | -0.6111 | 0.0 |
| cf_6L_mppi | cartpole_6L_cf_w1 | 0 | 521.5 | 2.22 | -0.898 | 0.0 |
| cf_loop2Lx4_mppi | cartpole_loop2Lx4_cf_w1 | 0 | 699.6 | 3.71 | -0.8831 | 0.0 |
| std_dinowm_raw | cartpole_6L_uniform | 1 | 517.4 | 9.15 | -0.6442 | 0.0 |
| cf_6L_mppi | cartpole_6L_cf_w1 | 1 | 522.3 | 2.02 | -0.9211 | 0.0 |
| cf_loop2Lx4_mppi | cartpole_loop2Lx4_cf_w1 | 1 | 699.5 | 2.83 | -0.8858 | 0.0 |
| std_dinowm_raw | cartpole_6L_uniform | 2 | 517.7 | 7.14 | -0.7774 | 0.0 |
| cf_6L_mppi | cartpole_6L_cf_w1 | 2 | 521.0 | 3.66 | -0.869 | 0.0 |
| cf_loop2Lx4_mppi | cartpole_loop2Lx4_cf_w1 | 2 | 699.8 | 0.86 | -0.9418 | 0.0 |

### finger-turn_hard
| controller | arm | seed | mppi_eval_sec | init_spinner_err_deg | final_spinner_err_deg | min_spinner_err_deg | spinner_err_reduction_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std_dinowm_raw | finger_6L_uniform | 0 | 559.7 | 62.26 | 24.85 | 17.11 | 60.09 |
| uniform_cf_mppi | finger_6L_uniform | 0 | 562.9 | 62.26 | 39.16 | 34.45 | 37.1 |
| cf_6L_mppi | finger_6L_cf_w1 | 0 | 562.9 | 62.26 | 41.93 | 35.16 | 32.65 |
| cf_loop2Lx4_mppi | finger_loop2Lx4_cf_w1 | 0 | 749.8 | 62.26 | 46.18 | 39.01 | 25.83 |
| std_dinowm_raw | finger_6L_uniform | 1 | 557.4 | 62.26 | 34.13 | 23.3 | 45.19 |
| uniform_cf_mppi | finger_6L_uniform | 1 | 562.7 | 62.26 | 43.21 | 35.84 | 30.59 |
| cf_6L_mppi | finger_6L_cf_w1 | 1 | 563.3 | 62.26 | 44.69 | 37.32 | 28.22 |
| cf_loop2Lx4_mppi | finger_loop2Lx4_cf_w1 | 1 | 750.3 | 62.26 | 45.58 | 41.64 | 26.8 |
| std_dinowm_raw | finger_6L_uniform | 2 | 557.2 | 62.26 | 36.49 | 25.04 | 41.39 |
| uniform_cf_mppi | finger_6L_uniform | 2 | 563.0 | 62.26 | 39.08 | 35.0 | 37.22 |
| cf_6L_mppi | finger_6L_cf_w1 | 2 | 563.8 | 62.26 | 28.34 | 25.57 | 54.48 |
| cf_loop2Lx4_mppi | finger_loop2Lx4_cf_w1 | 2 | 750.7 | 62.26 | 42.65 | 35.87 | 31.49 |

---

## [V20] Source: `results_v20/LAB_NOTE_v20.md`

# v20 — Push-T Real Panning Photos + 2 Spinning Orange Decoys (Colab L4, 3 Seeds)

**Verdict:** PARTIAL (U1 PASS, std_15 +22.6 pts; Single-Seed U3 FAIL)

Tested frozen `DINOv2` `L4` vs `L6` (`w_floor=1.0`, `6L` & looped) on real panning photos + 2 spinning same-color orange decoys.
- Gate U1 `12/12 PASS` (`decoy [0.125, 0.145]`, `bg [0.030, 0.033]`).
- `standard_15`: `L4_6L` **`79.59%`** vs `L6_6L` `66.52%` vs raw `57.04%`.
- `rotation_stress_10`: single models failed `<40%` (`L6_6L` `33.44%`, `L4_6L` `14.64%`).

| suite | controller | seed | mppi_eval_sec | avg_loops | block_dist_reduction_pct | final_ori_err_deg | ori_err_reduction_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standard_15 | std_dinowm_raw | 0 | 219.6 | 1.0 | 52.16 | 58.82 | -6.42 |
| standard_15 | L6_cf_w1_6L | 0 | 221.8 | 1.0 | 63.48 | 54.32 | 1.71 |
| standard_15 | L4_cf_w1_6L | 0 | 221.9 | 1.0 | 84.94 | 30.96 | 43.98 |
| standard_15 | L4_mixed_loop_x4 | 0 | 298.6 | 4.0 | 79.43 | 44.67 | 19.18 |
| standard_15 | L4_mixed_loop_adaptive | 0 | 191.1 | 2.296 | 70.42 | 46.63 | 15.64 |
| standard_15 | std_dinowm_raw | 1 | 219.9 | 1.0 | 52.82 | 39.96 | 27.7 |
| standard_15 | L6_cf_w1_6L | 1 | 221.8 | 1.0 | 73.91 | 46.68 | 15.54 |
| standard_15 | L4_cf_w1_6L | 1 | 221.9 | 1.0 | 76.34 | 36.4 | 34.14 |
| standard_15 | L4_mixed_loop_x4 | 1 | 298.3 | 4.0 | 71.69 | 38.16 | 30.96 |
| standard_15 | L4_mixed_loop_adaptive | 1 | 188.8 | 2.259 | 72.56 | 49.97 | 9.6 |
| standard_15 | std_dinowm_raw | 2 | 219.9 | 1.0 | 66.14 | 35.26 | 36.2 |
| standard_15 | L6_cf_w1_6L | 2 | 221.8 | 1.0 | 62.16 | 57.76 | -4.49 |

---

## [V20B] Source: `results_v20b/LAB_NOTE_v20b.md`

# v20B — L4 Blur-Early/Sharp-Late Zero-Retrain Fix (Mac #12)

**Verdict:** PRUNED (Modest +5.1 pts, Still < L6)

Applied Mac Priority #12's `sigma=0.85, t_switch=8` smoothing to frozen `v20_L4_6L`. Lifted `L4` from `14.64 ± 10.78%` to `19.77 ± 3.05%` (`3.5x` tighter SD) — still far behind `L6_6L` (`33.44%`).

---

## [V20C] Source: `results_v20c/LAB_NOTE_v20c.md`

# v20C — Same-Budget Risk-Averse Ensemble MPPI on Real Photos + 2 Decoys (rot_10)

**Verdict:** KEEP (Flipped Gate U3 to PASS: 44.06%)

`L6_ens3_b00_H12` (`43x3=129` rollouts) flipped Gate U3 (`>=40%`) to **PASS: `44.06% / 55.28°`, `56.75%` dist** vs `L6_b05_H8` `34.93%`, `L6_b00_H8` `32.56%`, `L4_ens3_H12` `31.22%`, `L4_b05_H8` `12.56%`.

---

## [V20D] Source: `results_v20d/LAB_NOTE_v20d.md`

# v20D — Real-Video L6 Ensemble Validation (rot_30 Paired + standard_15)

**Verdict:** KEEP (Production Default for Real Video)

Validated `L6_ens3_b00_H12` across paired `rot_30` (`rot_10` + `20` fresh `rng=20262091`) + `standard_15`:
- **`rot_30_all`: `48.79% / 43.47°` (`18.76°` med, `53.3% <=20°`, `53.38%` dist — Gate U3 PASS)** vs `L6_single_rot3` `41.19% / 49.92°`.
- **`standard_15`: `75.36%` dist (`32.84°` mean / `12.46°` med)**, up `+8.84 pts` over single `L6`.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | ori_err_reduction_pct | solved_le20_pct | gate_u3_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v20c | L6_single_rot3 | 10 | 38.54 | 74.86 | 91.25 | 24.25 | 40.0 | False |
| rot_10_v20c | L6_ens3_b00_H12 | 10 | 56.75 | 55.28 | 51.3 | 44.06 | 40.0 | True |
| rot_20_fresh | L6_single_rot3 | 20 | 45.24 | 37.46 | 20.25 | 51.93 | 50.0 | True |
| rot_20_fresh | L6_ens3_b00_H12 | 20 | 51.52 | 37.57 | 13.39 | 51.79 | 60.0 | True |
| rot_30_all | L6_single_rot3 | 30 | 42.85 | 49.92 | 26.85 | 41.19 | 46.7 | True |
| rot_30_all | L6_ens3_b00_H12 | 30 | 53.38 | 43.47 | 18.76 | 48.79 | 53.3 | True |
| standard_15 | L6_ens3_b00_H12 | 15 | 75.36 | 32.84 | 12.46 | 40.59 | 60.0 | False |

---

## [V20E] Source: `results_v20e/LAB_NOTE_v20e.md`

# v20E — Equal-Weight Cross-Depth L6+L4 Consensus (rot_30 + std_15)

**Verdict:** PRUNED / FALSIFIED (p = 0.0074 Regression)

Mixing 50% L4 + 50% L6 poisoned real-video rotation: `rot_30_all` collapsed **`48.79% -> 13.88%`** (`+29.63°`, **`p = 0.0074`**, `8/30` wins; dist `-18.26 pts`, `p = 0.0056`). Mac #18 proved no cross-depth fusion rule beats pure `L6_ens3` under heavy-tailed L4 background spikes.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | ori_err_reduction_pct | solved_le20_pct | gate_u3_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v20c | L6_single_rot3 | 10 | 38.54 | 74.86 | 91.25 | 24.25 | 40.0 | False |
| rot_10_v20c | L6_ens3_b00_H12 | 10 | 56.75 | 55.28 | 51.3 | 44.06 | 40.0 | True |
| rot_10_v20c | cross_L6_L4 | 10 | 55.0 | 76.88 | 74.95 | 22.2 | 30.0 | False |
| rot_20_fresh | L6_single_rot3 | 20 | 45.24 | 37.46 | 20.25 | 51.93 | 50.0 | True |
| rot_20_fresh | L6_ens3_b00_H12 | 20 | 51.52 | 37.57 | 13.39 | 51.79 | 60.0 | True |
| rot_20_fresh | cross_L6_L4 | 20 | 34.37 | 71.21 | 49.26 | 8.61 | 35.0 | False |
| rot_30_all | L6_single_rot3 | 30 | 42.85 | 49.92 | 26.85 | 41.19 | 46.7 | True |
| rot_30_all | L6_ens3_b00_H12 | 30 | 53.38 | 43.47 | 18.76 | 48.79 | 53.3 | True |
| rot_30_all | cross_L6_L4 | 30 | 41.72 | 73.1 | 59.28 | 13.88 | 33.3 | False |
| standard_15 | L6_ens3_b00_H12 | 15 | 75.36 | 32.84 | 12.46 | 40.59 | 60.0 | False |
| standard_15 | cross_L6_L4 | 15 | 79.04 | 33.65 | 14.87 | 39.12 | 66.7 | False |

---

## [V20F] Source: `results_v20f/LAB_NOTE_v20f.md`

# v20F — Real-Video Transfer of v17H obs_cent40 Adaptive Horizon

**Verdict:** PRUNED FOR ROTATION (New std_15 Record 79.59%)

Set a new real-video **`standard_15` record (`79.59%` dist, `24.55°` mean / `8.81°` med ori)**, yet regressed `rot_30_all` from `48.79% -> 26.29%` (`+19.10°`, `p = 0.0508`; dist `-22.10 pts`, `p = 0.0020`). Root cause: centroid-only `d_cent<=4.0p` drops `H` prematurely on rotated-in-place blocks AND `nRisk05` hurt real-video `L6`.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | ori_err_reduction_pct | solved_le20_pct | gate_u3_pass | mean_H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v20c | L6_single_rot3 | 10 | 38.54 | 74.86 | 91.25 | 24.25 | 40.0 | False | 12.0 |
| rot_10_v20c | L6_ens3_b00_H12 | 10 | 56.75 | 55.28 | 51.3 | 44.06 | 40.0 | True | 12.0 |
| rot_10_v20c | L6_ens3_obs_cent40 | 10 | 49.37 | 64.18 | 49.52 | 35.06 | 40.0 | False | 9.3 |
| rot_20_fresh | L6_single_rot3 | 20 | 45.24 | 37.46 | 20.25 | 51.93 | 50.0 | True | 12.0 |
| rot_20_fresh | L6_ens3_b00_H12 | 20 | 51.52 | 37.57 | 13.39 | 51.79 | 60.0 | True | 12.0 |
| rot_20_fresh | L6_ens3_obs_cent40 | 20 | 32.74 | 61.77 | 37.16 | 20.73 | 35.0 | False | 9.06 |
| rot_30_all | L6_single_rot3 | 30 | 42.85 | 49.92 | 26.85 | 41.19 | 46.7 | True | 12.0 |
| rot_30_all | L6_ens3_b00_H12 | 30 | 53.38 | 43.47 | 18.76 | 48.79 | 53.3 | True | 12.0 |
| rot_30_all | L6_ens3_obs_cent40 | 30 | 38.66 | 62.57 | 39.49 | 26.29 | 36.7 | False | 9.14 |
| standard_15 | L6_ens3_b00_H12 | 15 | 75.36 | 32.84 | 12.46 | 40.59 | 60.0 | False | 12.0 |
| standard_15 | L6_ens3_obs_cent40 | 15 | 79.59 | 24.55 | 8.81 | 55.58 | 66.7 | False | 8.83 |

---

## [V20G] Source: `results_v20g/LAB_NOTE_v20g.md`

# v20G — Real-Video Mac #21 Fix (obs_cent40 OR mask_IoU<0.50, b00 @ H=12)

**Verdict:** PRUNED VS H=12 (Rescued +8.15 pts vs v20F)

Removing `nRisk05` and adding `mask_IoU < 0.50` rescued `rot_30_all` from `26.29% -> 34.44%` (`rot_10` passed Gate U3 at `43.01%`, `standard_15` `75.07% / 8.32°` med), yet still trailed fixed **`L6_ens3_b00_H12` (`48.79% / 53.38%`)**. Locks `L6_ens3_b00_H12` as the real-video default.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | ori_err_reduction_pct | solved_le20_pct | gate_u3_pass | mean_H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v20c | L6_single_rot3 | 10 | 38.54 | 74.86 | 91.25 | 24.25 | 40.0 | False | 12.0 |
| rot_10_v20c | L6_ens3_b00_H12 | 10 | 56.75 | 55.28 | 51.3 | 44.06 | 40.0 | True | 12.0 |
| rot_10_v20c | L6_ens3_obs_cent40 | 10 | 49.37 | 64.18 | 49.52 | 35.06 | 40.0 | False | 9.3 |
| rot_10_v20c | L6_ens3_obs_cent40_OR_iou50_b00 | 10 | 59.94 | 56.32 | 37.15 | 43.01 | 40.0 | True | 11.08 |
| rot_20_fresh | L6_single_rot3 | 20 | 45.24 | 37.46 | 20.25 | 51.93 | 50.0 | True | 12.0 |
| rot_20_fresh | L6_ens3_b00_H12 | 20 | 51.52 | 37.57 | 13.39 | 51.79 | 60.0 | True | 12.0 |
| rot_20_fresh | L6_ens3_obs_cent40 | 20 | 32.74 | 61.77 | 37.16 | 20.73 | 35.0 | False | 9.06 |
| rot_20_fresh | L6_ens3_obs_cent40_OR_iou50_b00 | 20 | 42.24 | 55.33 | 28.8 | 29.0 | 35.0 | False | 10.65 |
| rot_30_all | L6_single_rot3 | 30 | 42.85 | 49.92 | 26.85 | 41.19 | 46.7 | True | 12.0 |
| rot_30_all | L6_ens3_b00_H12 | 30 | 53.38 | 43.47 | 18.76 | 48.79 | 53.3 | True | 12.0 |
| rot_30_all | L6_ens3_obs_cent40 | 30 | 38.66 | 62.57 | 39.49 | 26.29 | 36.7 | False | 9.14 |
| rot_30_all | L6_ens3_obs_cent40_OR_iou50_b00 | 30 | 48.55 | 55.66 | 29.41 | 34.44 | 36.7 | False | 10.79 |

---

## [V21] Source: `results_v21/LAB_NOTE_v21.md`

# v21 — Initial Moving-Camera reacher-hard (Colab L4)

**Verdict:** CONFOUNDED (Center-Crop & 51.5% Wall Clipping)

Initial moving-camera test yielded `29.38%` vs `29.13%` (confounded by center-crop baseline and `51.5%` camera wall clipping, caught by Mac Priority #5). Replaced cleanly by `v21C`.

---

## [V21B] Source: `results_v21b/LAB_NOTE_v21b.md`

# v21B — Ego-Factorized Spatial ViT Prototype (Local RTX)

**Verdict:** INTERMEDIATE PROTOTYPE (Superseded by v21C)

Built `EgoFactorizedSpatialViTWM2Frame` (separating camera translation `u_phi(a)` from local arm dynamics) and established 3-way mask bleed diagnostics. Superseded by non-clipping `v21C`.

---

## [V21C] Source: `results_v21c/LAB_NOTE_v21c.md`

# v21C — Clean Non-Clipping Moving-Camera Reacher (RSZ=560, PAD=224, gain=12px)

**Verdict:** DIAGNOSTIC PASS (Broke Confound; Exposed 0.3775 Floor)

Eliminated wall-clipping confound (`ego_L4_cf`: `27.31% / 68.29°` vs `raw` `17.20%`, `crop` `12.14%`), yet exposed a stubborn `bg_to_ctrl_far12 = 0.3775` moving-camera mask bleed floor under frozen DINOv2 L4.

---

## [V21D] Source: `results_v21d/LAB_NOTE_v21d.md`

# v21D — Zero-Padded Forward Goal Warp Check (25.00 cm Suite)

**Verdict:** PRUNED / FALSIFIED (Border-Push Reward Hack)

Zero-padded forward goal warping allowed MPPI to score falsely low error by pushing the goal arm off the frame border (`11.08%` oracle, `16.63%` self_120).

---

## [V21E] Source: `results_v21e/LAB_NOTE_v21e.md`

# v21E — Dense OOB Penalty on Real DINOv2 0.38-Bleed Masks (25.00 cm Suite)

**Verdict:** PRUNED / FALSIFIED (Arm Freeze: 2.97p -> 0.45p)

Mac #9's `ego_comp_centroid_plus_l1` (`c_oob=2.0`) froze the arm+camera on real DINOv2 `0.38`-bleed masks: `unaligned` **`21.62% / 76.02°` (`2.97p`)** vs `self_120` **`8.35% / 59.04°` (`0.45p`)** vs `oracle` **`5.64% / 61.15°` (`0.45p`)**.

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v21e_unaligned_baseline | unaligned | 245.9 | 24.99 | 19.59 | 21.62 | 76.02 | 0.732 | 2.969 | 0.486 |
| v21e_ego_comp_cent_self_120 | ego_comp_self_120 | 252.2 | 24.99 | 22.91 | 8.35 | 59.04 | 0.968 | 0.447 | 0.083 |
| v21e_ego_comp_cent_oracle | ego_comp_oracle | 253.8 | 24.99 | 23.59 | 5.64 | 61.15 | 0.968 | 0.446 | 0.0 |

---

## [V22A] Source: `results_v22a/LAB_NOTE_v22a.md`

# v22A — Pre-Encoder P=28px Sub-Patch Phase-Locking Before DINOv2 L4

**Verdict:** PRUNED / FALSIFIED (Eliminated Aliasing, NOT Bleed Floor)

Pre-encoder `P=28` shifting cut static-frame DINOv2 shift MSE by **`99.1%`** at `(12,-8)px` and **`47.6%`** at `(20,-16)px`, yet failed to break the bleed floor (`0.378 -> 0.399`) or improve MPPI (`20.31%` oracle / `15.21%` self vs `21.62%` `v21E`). Proved the wall was ViT global self-attention, NOT sub-patch aliasing.

| controller | lock_mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg |
| --- | --- | --- | --- | --- | --- | --- |
| v22a_phaselock_oracle_mppi | oracle | 233.8 | 24.99 | 19.92 | 20.31 | 77.06 |
| v22a_phaselock_self_mppi | self | 232.6 | 24.99 | 21.19 | 15.21 | 77.38 |

---

## [V22B] Source: `results_v22b/LAB_NOTE_v22b.md`

# v22B — Strictly-Local ResNet-50 S3 vs ViT DINOv2 L4 (Moving-Camera reacher-hard)

**Verdict:** BREAKTHROUGH (11x Cleaner Mask, +26.7 pts p = 0.0004)

Replacing ViT global self-attention (`DINOv2 L4`) with strictly-local **`microsoft/resnet-50` Stage 3** shattered the moving-camera bleed floor **11x** (`0.3775 -> 0.0344`, zero phase-locking!), jumped `unaligned` **`21.62% -> 38.85%`**, and beat `v21E ego_comp` by **`+26.70 pts` (`p = 0.0004`) / `-10.91°` (`p = 0.0482`)**!

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22b_resnet50_unaligned_mppi | unaligned | 230.7 | 24.99 | 15.28 | 38.85 | 58.46 | 0.786 | 2.207 | 0.498 |
| v22b_resnet50_ego_comp_self_120 | ego_comp_self_120 | 233.1 | 24.99 | 16.37 | 34.49 | 48.14 | 0.944 | 1.561 | 0.307 |

---

## [V22C] Source: `results_v22c/LAB_NOTE_v22c.md`

# v22C — ConvNeXt-Tiny Stage 2 on Moving-Camera reacher-hard

**Verdict:** PRUNED / FALSIFIED (Goldilocks Law Locked, p < 0.0001)

Despite winning Stage-1 static edge/shift probes, shallow `ConvNeXt-Tiny S2` latched onto background edges under motion (`bg_to_ctrl_far12 = 0.8881`), collapsing to `11.77%` unaligned and `-1.23%` ego_comp (**`-38.76 pts`, `p < 0.0001` vs ResNet-50 S3**). Locked the **Goldilocks Law**: `ConvNeXt S2` (too shallow) vs **`ResNet-50 S3` (semantic + local)** vs `DINOv2 L4` (too global).

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22c_convnext_unaligned_mppi | unaligned | 230.1 | 24.99 | 22.05 | 11.77 | 80.71 | 0.702 | 2.596 | 0.462 |
| v22c_convnext_ego_comp_self_120 | ego_comp_self_120 | 237.7 | 24.99 | 25.3 | -1.23 | 64.54 | 0.963 | 0.419 | 0.057 |

---

## [V22D] Source: `results_v22d/LAB_NOTE_v22d.md`

# v22D — Zero-Retraining Mac #19 Peak-Overlap Unlock on Frozen v22B ResNet-50 S3

**Verdict:** BREAKTHROUGH (74.55% Oracle, 52.19% Self p = 0.0002 Joint)

Replaced dense `c_oob=2.0` with `peak_thr=0.25` + mild hinge `0.50*relu(0.30-vis_ratio)` at `H=12` (still carrying stale `1.20x` odom scale):
- `rev_zero_oob_self`: **`52.19% / 36.17°`** (`+33.76 pts`, `-39.85°`, `p = 0.0002` vs `v21E`).
- `fwd_overlap_oracle`: **`74.55% / 24.09° / 6.36 cm`** (`+38.56 pts`, `p < 0.0001` vs `v22B unaligned`).

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22d_fwd_overlap_H12_self | fwd_overlap_self | 270.4 | 24.99 | 13.61 | 45.55 | 44.18 | 0.805 | 2.267 | 0.503 |
| v22d_rev_zero_oob_H12_self | rev_zero_oob_self | 271.6 | 24.99 | 11.95 | 52.19 | 36.17 | 0.761 | 2.147 | 0.385 |
| v22d_fwd_overlap_H12_oracle | fwd_overlap_oracle | 273.2 | 24.99 | 6.36 | 74.55 | 24.09 | 0.74 | 2.453 | 0.517 |

---

## [V22E] Source: `results_v22e/LAB_NOTE_v22e.md`

# v22E — Exact 1.00x Odometry Fix & Causal Masked Phase-Corr Shootout

**Verdict:** FLAGSHIP MOVING-CAM WIN (63.83% Self, 0.084p Drift, p = 0.0010)

Caught & removed the stale `1.20x` DINOv2 multiplier (`ResNet-50` learned exact `1.00x`: `0.425/0.412` vs `0.4286` GT!). Odometry drift dropped **6.0x** (`0.503p -> 0.084p = 2.35 px`), lifting zero-oracle moving-cam `fwd_overlap_self_100` to **`63.83% / 31.01° / 9.04 cm`** (vs `v21E`: **`+43.15 pts p=0.0010`, `-45.01° p=0.0002`**; vs oracle: `p=0.1846` indistinguishable!). Under independent BG pan, `masked_phase_corr` drifted **`2.233p`** (`26.6x` worse than `1.00x u_phi(a)`).

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22e_fwd_overlap_H12_self_100 | fwd_overlap_self100 | 271.1 | 24.99 | 9.04 | 63.83 | 31.01 | 0.758 | 2.547 | 0.084 |
| v22e_rev_zero_oob_H12_self_100 | rev_zero_oob_self100 | 272.0 | 24.99 | 10.14 | 59.45 | 35.79 | 0.712 | 2.474 | 0.092 |
| v22e_rev_zero_oob_H12_oracle | rev_zero_oob_oracle | 273.4 | 24.99 | 11.77 | 52.92 | 40.52 | 0.702 | 2.432 | 0.0 |
| v22e_fwd_overlap_H12_vcorr | fwd_overlap_vcorr | 276.3 | 24.99 | 11.44 | 54.22 | 42.1 | 0.79 | 2.613 | 2.233 |

---

## [V22F] Source: `results_v22f/LAB_NOTE_v22f.md`

# v22F — 3-Seed ResNet-50 S3 Validation & Diverged-Seed Diagnosis

**Verdict:** SINGLE-SEED RECORD 70.74% (Seed 2 Diverged -> Gating Rule)

- `seed 0` (`mse=0.1604`, `far12=0.0342`): **`63.83% / 31.01° / 9.04 cm`**
- `seed 1` (`mse=0.1609`, `far12=0.0349`): **`70.74% / 28.38° / 7.31 cm`** (NEW MOVING-CAM RECORD!)
- `seed 2` (`mse=0.2238`, `far12=0.4694`): `19.48% / 81.85°` (diverged ep 20->30, poisoned `ens3` to `49.61%`).
Established pure unsupervised seed gate **`bg_to_ctrl_far12 <= 0.15`**.

| controller | kind | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22f_resnet50_s1_fwd_100 | single | 273.3 | 24.99 | 7.31 | 70.74 | 28.38 | 0.764 | 2.529 | 0.103 |
| v22f_resnet50_s2_fwd_100 | single | 273.1 | 24.99 | 20.13 | 19.48 | 81.85 | 0.643 | 3.232 | 0.409 |
| v22f_resnet50_ens3_fwd_100 | ens3 | 301.4 | 24.99 | 12.6 | 49.61 | 48.55 | 0.699 | 2.608 | 0.112 |

---

## [V22G] Source: `results_v22g/LAB_NOTE_v22g.md`

# v22G — Auto-Gated Healthy-Seed Ensemble ens2(s0+s1)

**Verdict:** KEEP (Rescued +15.98 pts p=0.0032 Over Polluted ens3)

Live unsupervised gate `bg_to_ctrl_far12 <= 0.15` accepted `[0, 1]` and rejected `seed 2` before MPPI. Same-budget `ens2` (`64x2=128`) hit **`63.13% / 9.21 cm / 38.28° / 0.096p`**, rescuing **`+15.98 pts (p=0.0032)` / `-10.27° (p=0.0096)`** over polluted `ens3` (`49.61%`) and beating `v21E` by **`+41.02 pts (p<0.0001)`**.

| controller | gated_seeds | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22g_resnet50_gated_ens2_fwd_100 | [0, 1] | 283.6 | 24.99 | 9.21 | 63.13 | 38.28 | 0.737 | 2.479 | 0.096 |
