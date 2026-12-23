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
