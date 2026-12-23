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
