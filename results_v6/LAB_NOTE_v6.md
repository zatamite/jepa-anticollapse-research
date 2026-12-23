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
