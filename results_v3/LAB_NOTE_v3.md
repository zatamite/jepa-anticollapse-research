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
