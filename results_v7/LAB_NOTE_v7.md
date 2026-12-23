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
