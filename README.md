# Action-Conditioned Visual JEPA World Models Under Distractors (`v1–v16`, Release `v2.0.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25582815.svg)](https://doi.org/10.5281/zenodo.25582815)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A 20-experiment, falsification-first empirical study investigating anti-collapse objectives, background-drift immunity, rigid-body contact torque imagination, real-video same-color decoy rejection, and long-horizon closed-loop reorientation planning in visual JEPA world models.

📕 **Download the formatted PDF paper (`v2.0.0`):** [`paper/JEPA_Distractor_WorldModels_v2.pdf`](paper/JEPA_Distractor_WorldModels_v2.pdf) *(LaTeX source: [`paper/main.tex`](paper/main.tex); archived `v1.0.0` PDF: [`paper/JEPA_Distractor_WorldModels_v1_v14.pdf`](paper/JEPA_Distractor_WorldModels_v1_v14.pdf))*  
📄 **Read the full Markdown technical report (`v1–v16`):** [`REPORT.md`](REPORT.md)  
📒 **Complete 20-experiment raw lab log (`v1–v16`):** [`results/JEPA_MASTER_LAB_LOG.md`](results/JEPA_MASTER_LAB_LOG.md)

![Master Summary Figure v2.0.0 (v1-v16)](results/master_paper_figure.png)

---

## Headline Empirical Results (3-Seed Means, Zero Segmentation or State Supervision)

| Finding | Baseline | Our Result | Experiment |
|---|---:|---:|---|
| **16D Adapter Background Drift Leak (`R²`, ↓)** | `0.4646` (`2×2` pool) / `0.902` (`v2`) | **`0.0756`** (`PureSoftmaxAdapter`, **6.1× drop**) | [`v9B-2`](results_v9b2/LAB_NOTE_v9b2.md) |
| **Point-Mass Closed-Loop Visual CEM (↑)** | `36.5%` (`sub_jepa`, Seed 0 diverged) | **`75.7%`** (`sigreg_1step`, 3/3 stable) | [`v9A`](results_v9a/LAB_NOTE_v9a.md) |
| **Open-Loop Rigid-Body Spin (`>15°` eps, `h=5` / `h=10`)** | `25.96°` / `47.76°` (`static_copy`) | **`5.21°` (`96.5%` Δθ corr)** / **`13.41°` (`90.1%` R²)** | [`v14`](results_v14/LAB_NOTE_v14.md) |
| **Unseen Real Panning Photos + Spinning Same-Color Decoys** | `34.45%` CEM (Std DINO-WM Raw) | **`58.05%` (+23.60 pts, 3/3 PASS!)**, **`0.0416` decoy ratio (`24×` quiet)** | [`v15B`](results_v15b/LAB_NOTE_v15b.md) |
| **Cached `CF-Train` Speed Overhead (`<= 1.35×` Gate)** | `3.7×` (`v14` per-batch recompute) | **`1.294×`** (`v15B`) / **`2.84×` faster** (`v16`, `5.52°` `h=5`) | [`v15B`](results_v15b/LAB_NOTE_v15b.md) → [`v16`](results_v16/LAB_NOTE_v16.md) |
| **Closed-Loop `rotation_stress_10` Reorientation (`v16`)** | `20.90%` / `63.86°` (`H=6` Greedy CEM) | **`57.10%` red. / `34.64°` final (`+36.2 pts`, `-29.2°`, 3/3 PASS!)** | [`v16`](results_v16/LAB_NOTE_v16.md) |
| **Closed-Loop `standard_15` PushT Pushing (`v16` New Record)** | `60.4%` (Std DINO-WM) / `83.0%` (`v14`) | **`88.73%` dist red., `30.43°` ori** (`imagination_policy_mppi`) | [`v16`](results_v16/LAB_NOTE_v16.md) |
| **Local RTX 5070 Ti Live Webcam Flicker Stress** | `1.81` Motion/Flicker SNR (MeanPool) | **`4.86` SNR (`2.69×`) @ `~125 FPS`** *(passive non-causal)* | [`v9C`](results_v9c/LAB_NOTE_v9c.md) |

---

## Five Core Takeaways (`v2.0.0`)
1. **Kill Global Pooling in Compact `16D` Adapters (`v9B-2`):** Removing a single `2×2` average-pooling branch from `SpatialPatchAdapter` cuts background drift leak **6.1×** (`0.465 → 0.076`) while improving rollout accuracy and closed-loop pushing.
2. **The JEPA "Lazy Dynamics Shortcut" (`v10–v11`):** Frozen `I-JEPA 16×16` (`5.6°`) and `DINOv2 16×16/24×24` (`2.2°–2.5°`) natively resolve T-block rotation, yet every unsupervised `16D` bottleneck erases it because `< 1.5%`-area contact torque loses capacity to `75%`-area drifting backgrounds.
3. **Zero-Supervision Counterfactual Action-Controllability (`v12–v15B`):** Probing $M(F) = \operatorname{Var}_{a}[P_{\text{spatial}}(F, a)]$ isolates the controllable pusher and T-block with zero labels—even against **unseen real panning natural photos (`frgfm/imagenette`) and two spinning, same-color orange decoy blocks** (`0.0416` decoy leak = `24×` suppression; `0.0149` real-photo leak = `67×` suppression), beating standard DINO-WM by **`+23.60 percentage points`** (`58.05%` vs `34.45%`, 3/3 PASS) at **`1.00×` training cost**.
4. **Two Hidden Diagnostic Laws (`v15B`):**
   - **DINOv2 Global Context Bleed:** Deep self-attention layers (`L10–L12`) leak background photo identity straight into foreground patch tokens (`L2/L4 = 0.76–0.78` cross-photo invariance vs. `L10 = 0.60`), explaining why mid-layer (`L6`) + 2-frame velocity context unlocked real-video planning.
   - **Background-Floor Starvation:** Dropping `CF-Train`'s off-object loss floor from `1.0` (`v14`) to `0.15` (`v15B`) improved open-loop real-video rotation (`18.1°` vs `25.5°`), *yet* degraded closed-loop CEM (`39.6%` vs `58.1%`) by letting empty goal-location patches drift out of calibration. Keeping `w_floor = 1.0` + 8-epoch cached masks (`v16`) preserves `5.5°` physics at `2.84×` faster training!
5. **Long-Horizon Non-Convex Reorientation Unlocked (`v16`):** Holding the frozen `5.5°` world model 100% fixed and replacing greedy `H = 6` CEM with **`H = 12` Terminal-Weighted Correlated MPPI** (`0` cost on steps `1..6` + smooth orbital arcs) **passed 3/3 seeds**, boosting `rotation_stress_10` orientation reduction from `20.9% → 57.1%` (`63.9° → 34.6°`, visually locking individual episodes down to `3°–7°`!). Adding a differentiable imagination-trained goal policy (`imagination_policy_mppi`) set a new all-time `standard_15` pushing record (**`88.73%`**, `30.4°` final angle).

---

## Quickstart & Reproducibility

### Local Scripts & Figure Generation
```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Regenerate 6-panel v2.0.0 Master Summary Figure from saved CSVs:
.venv\Scripts\python.exe scripts/plot_master_paper_figure.py
# Regenerate v2.0.0 PDF paper (requires local Chrome headless):
.venv\Scripts\python.exe scripts/build_paper_pdf.py
# Local RTX 5070 Ti passive webcam flicker stress test (non-causal):
.venv\Scripts\python.exe scripts/run_v9c_webcam_stress.py
```

### Self-Contained Google Colab Notebooks (`notebooks/`)
- `notebooks/v8_colab_factorial_spatial_ijepa.ipynb` — L4 GPU, ~3 min
- `notebooks/v9a_colab_cem_planning.ipynb`, `v9b_colab_pusht_clutter.ipynb`, `v9b2_colab_pusht_ablation.ipynb` — L4 GPU
- `notebooks/v10_colab_pusht_rotation.ipynb`, `v11_colab_break_lazy_shortcut.ipynb`, `v12_colab_spatial_patch_wm.ipynb`, `v13_colab_torque_and_transformer.ipynb` — L4 GPU
- `notebooks/v14_colab_a100_cf_train.ipynb` — **A100 GPU**, 1,200 PushT eps, 6L `AdaLN-ViT` + `CF-Train` (`5.21°` Step-5 rot)
- `notebooks/v15_colab_a100_real_video_decoys.ipynb` & `notebooks/v15b_colab_a100_layer6_fix.ipynb` — **A100 GPU**, `400` train / `60` unseen val real natural photos + 2 spinning same-color decoys + Layer-6 bleed audit
- `notebooks/v16_colab_a100_planner_showdown.ipynb` — **A100 GPU**, 4-way closed-loop rotation planner showdown (`cem_h6_greedy` vs `mppi_h12_terminal` vs `imagination_policy_only` vs `imagination_policy_mppi`) + visual reorientation frame strips

---

## Repository Structure
- `REPORT.md` — Full publication-grade technical report (`v1–v16`)
- `paper/` — LaTeX source (`main.tex`), `v2.0.0` PDF (`JEPA_Distractor_WorldModels_v2.pdf`), and archived `v1.0.0` PDF
- `notebooks/` — Versioned Colab notebooks (`v6–v16`)
- `scripts/` — Local ablation runners, notebook builders, webcam stress test, figure & PDF builders
- `results/` through `results_v16/` — Raw per-seed CSVs, diagnostic dashboards, visual mask/trajectory strips, and candid `LAB_NOTE_*.md` verdicts for all 20 experiments
- `results/JEPA_MASTER_LAB_LOG.md` — Auto-consolidated chronological log of all 20 lab notes
