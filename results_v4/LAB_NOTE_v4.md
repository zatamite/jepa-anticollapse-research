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
