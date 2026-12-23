# Action-Conditioned Visual JEPA World Models Under Distractors (`v1–v14`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25582815.svg)](https://doi.org/10.5281/zenodo.25582815)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A falsification-first empirical study investigating anti-collapse objectives, background-drift immunity, rigid-body contact torque imagination, and zero-supervision counterfactual action masking in visual JEPA world models.

📕 **Download the formatted 5-page PDF paper:** [`paper/JEPA_Distractor_WorldModels_v1_v14.pdf`](paper/JEPA_Distractor_WorldModels_v1_v14.pdf) *(LaTeX source: [`paper/main.tex`](paper/main.tex))*  
📄 **Read the full Markdown technical report:** [`REPORT.md`](REPORT.md)  
📒 **Complete 17-experiment raw lab log (`v1–v14`):** [`results/JEPA_MASTER_LAB_LOG.md`](results/JEPA_MASTER_LAB_LOG.md)

![Master Summary Figure (v1-v14)](results/master_paper_figure.png)

---

## Headline Empirical Results (3-Seed Means, Zero Orientation Labels)

| Finding | Baseline | Our Result | Experiment |
|---|---:|---:|---|
| **16D Adapter Background Drift Leak (`R²`, ↓)** | `0.4646` (with `2×2` pool) / `0.902` (v2) | **`0.0756`** (`PureSoftmaxAdapter`, **6.1× drop**) | [`v9B-2`](results_v9b2/LAB_NOTE_v9b2.md) |
| **Point-Mass Closed-Loop Visual CEM (↑)** | `36.5%` (`sub_jepa`, Seed 0 diverged) | **`75.7%`** (`sigreg_1step`, 3/3 stable) | [`v9A`](results_v9a/LAB_NOTE_v9a.md) |
| **PushT Closed-Loop Visual CEM Under Mismatched Clutter (↑)** | `60.4%` (Std DINO-WM raw patch L2) | **`83.4%`** (`24×24` ViT + **`CF-Train`** + **`CF-Mask`**, `0.100` min dist) | [`v12`](results_v12/LAB_NOTE_v12.md) → [`v14`](results_v14/LAB_NOTE_v14.md) |
| **Open-Loop Step-5 Rigid-Body Spin Accuracy (`>15°` eps)** | `25.96°` (`static_copy`) / `35.06°` (`v13`) | **`5.21°` MAE** (`98.0%` R², **`96.5%` Δθ corr**) | [`v14`](results_v14/LAB_NOTE_v14.md) |
| **Open-Loop Step-10 Rigid-Body Spin & Position** | `47.76°` / `0.33` (`static_copy`) | **`13.41°` MAE (`90.1%` R²)** & **`97.4%` Pos R²** | [`v14`](results_v14/LAB_NOTE_v14.md) |
| **Local RTX 5070 Ti Live Webcam Flicker Stress** | `1.81` Motion/Flicker SNR (MeanPool) | **`4.86` SNR (`2.69×`) @ `~125 FPS`** *(passive non-causal)* | [`v9C`](results_v9c/LAB_NOTE_v9c.md) |

---

## Core Takeaways
1. **Kill Global Pooling in Compact `16D` Adapters (`v9B-2`):** Removing a single `2×2` average-pooling branch from `SpatialPatchAdapter` cuts background drift leak **6.1×** (`0.465 → 0.076`) while improving rollout accuracy and closed-loop pushing.
2. **The JEPA "Lazy Dynamics Shortcut" (`v10–v11`):** Frozen `I-JEPA 16×16` (`5.6°`) and `DINOv2 16×16/24×24` (`2.2°–2.5°`) natively resolve T-block rotation, yet every unsupervised `16D` bottleneck erases it because `< 1.5%`-area contact torque loses the capacity war against `75%`-area drifting backgrounds.
3. **Self-Bootstrapped Counterfactual Action-Controllability (`v12–v14`):** Computing $M(F) = \operatorname{Var}_{a}[P_{\text{spatial}}(F, a)]$ directly from a frozen-`DINOv2` Spatial `AdaLN-ViT` segments the controllable pusher and T-block with zero supervision (`85%` concentration, `0.0` clutter/bg). Using `M(F)` in **both** training (**`CF-Train`**) and planning (**`CF-Masked CEM`**) beats standard DINO-WM by **+23.0 percentage points** under mismatched distractors and cuts 5-step rigid-body rotation error to **`5.21°`**.

---

## Quickstart & Reproducibility

### Local Synthetic Vector & Webcam Benchmarks
```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Regenerate Master Summary Figure from saved CSVs:
.venv\Scripts\python.exe scripts/plot_master_paper_figure.py
# Local RTX 5070 Ti passive webcam flicker stress test (non-causal):
.venv\Scripts\python.exe scripts/run_v9c_webcam_stress.py
```

### Self-Contained Google Colab Notebooks (`notebooks/`)
- `notebooks/v8_colab_factorial_spatial_ijepa.ipynb` — L4 GPU, ~3 min
- `notebooks/v9a_colab_cem_planning.ipynb` — L4 GPU, ~3 min
- `notebooks/v9b_colab_pusht_clutter.ipynb` & `notebooks/v9b2_colab_pusht_ablation.ipynb` — L4 GPU, ~2–4 min
- `notebooks/v10_colab_pusht_rotation.ipynb` & `notebooks/v11_colab_break_lazy_shortcut.ipynb` — L4 GPU, ~3–4 min
- `notebooks/v12_colab_spatial_patch_wm.ipynb` & `notebooks/v13_colab_torque_and_transformer.ipynb` — L4 GPU
- `notebooks/v14_colab_a100_cf_train.ipynb` — **A100 GPU**, 1,200 PushT episodes, 6-layer `AdaLN-ViT` + `CF-Train`

---

## Repository Structure
- `REPORT.md` — Full publication-grade technical report (`v1–v14`)
- `notebooks/` — Versioned Colab notebooks (`v6–v14`)
- `scripts/` — Local ablation runners, notebook builders, webcam stress test, and plotting scripts
- `results/` through `results_v14/` — Raw per-seed CSVs, diagnostic dashboards, and candid `LAB_NOTE_*.md` verdicts for all 17 experiments
- `results/JEPA_MASTER_LAB_LOG.md` — Auto-consolidated chronological log of all 17 lab notes
