# Action-Conditioned Visual JEPA World Models Under Distractors (`v1–v18b`, Release `v3.0.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25582815.svg)](https://doi.org/10.5281/zenodo.25582815)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **24-version**, falsification-first empirical study investigating anti-collapse objectives, background-drift immunity, rigid-body contact torque, real-video same-color decoy rejection, **two-stream foveated perception (`v17`)**, **Dory-style weight-tied looping (`v17B–D`)**, and **3D MuJoCo `dm_control` transfer over unseen panning real photos (`v18/v18B`)** in visual JEPA world models.

📕 **Download the formatted PDF paper (`v3.0.0`):** [`paper/JEPA_Distractor_WorldModels_v3.pdf`](paper/JEPA_Distractor_WorldModels_v3.pdf) *(LaTeX source: [`paper/main.tex`](paper/main.tex); archived: [`v2.0.0`](paper/JEPA_Distractor_WorldModels_v2.pdf), [`v1.0.0`](paper/JEPA_Distractor_WorldModels_v1_v14.pdf))*  
📄 **Read the full Markdown technical report (`v1–v18b`):** [`REPORT.md`](REPORT.md)  
📒 **Complete 24-version raw lab log (`v1–v18b`):** [`results/JEPA_MASTER_LAB_LOG.md`](results/JEPA_MASTER_LAB_LOG.md)

![Master Summary Figure v3.0.0 (v1-v18b)](results/master_paper_figure.png)

---

## Headline Empirical Results (3-Seed Means, Zero Segmentation or State Supervision)

| Finding | Baseline | Our Result | Experiment |
|---|---:|---:|---|
| **16D Adapter Background Drift Leak (`R²`, ↓)** | `0.4646` (`2×2` pool) / `0.902` (`v2`) | **`0.0756`** (`PureSoftmaxAdapter`, **6.1× drop**) | [`v9B-2`](results_v9b2/LAB_NOTE_v9b2.md) |
| **Point-Mass Closed-Loop Visual CEM (↑)** | `36.5%` (`sub_jepa`, Seed 0 diverged) | **`75.7%`** (`sigreg_1step`, 3/3 stable) | [`v9A`](results_v9a/LAB_NOTE_v9a.md) |
| **Open-Loop Rigid-Body Spin (`>15°` eps, `h=5` / `h=10`)** | `25.96°` / `47.76°` (`static_copy`) | **`5.21°` (`96.5%` Δθ corr)** / **`13.41°` (`90.1%` R²)** | [`v14`](results_v14/LAB_NOTE_v14.md) |
| **Unseen Real Panning Photos + Spinning Same-Color Decoys** | `34.45%` CEM (Std DINO-WM Raw) | **`58.05%` (+23.60 pts, 3/3 PASS)**, **`0.0416` decoy (`24×` quiet)** | [`v15B`](results_v15b/LAB_NOTE_v15b.md) |
| **Closed-Loop `standard_15` PushT Pushing (Record)** | `60.4%` (Std DINO-WM) / `83.0%` (`v14`) | **`88.73%` dist red., `30.43°` ori** (`imagination_policy_mppi`) | [`v16`](results_v16/LAB_NOTE_v16.md) |
| **Two-Stream Foveated JEPA (`rotation_stress_10` Record)** | `66.34%` / `27.17°` (`576`-tok `24×24`) | **`76.03%` / `19.35°` (`244` tok, `2.81×` faster MPPI, 3/3!)** | [`v17`](results_v17/LAB_NOTE_v17.md) |
| **Pooled High-Res Eyes (`336px → 12×12`, `144` tok)** | `1,475s` MPPI (`576` tok) | **`312s` (`4.73×` faster!)**, `8.23°` `h=5`, 3/3 PASS | [`v17`](results_v17/LAB_NOTE_v17.md) |
| **Weight-Tied Looping (`2L × 4` / `2L × 3`, `1.67M` params)** | `58.89%` (`4.32M` `6L`, 2/3 pass) | **`62.06% / 30.63°` (`K=4`, 3/3)** & **`57.18% ± 5.9%` (`K=3`, 3/3)** | [`v17B–D`](results_v17b/LAB_NOTE_v17b.md) |
| **3D MuJoCo `reacher-hard` Over Unseen Real Photos** | `32.92%` (`58.06°` raw DINO-WM) | **`0.0417` BG (`24×`)**, **`0.931` Tip R²**, **`+31.3 pts`** (`64.2%` `v18` near-miss / **`77.97%` `19.0°` fresh-12!**) | [`v18/v18B`](results_v18/LAB_NOTE_v18.md) |
| **Local RTX 5070 Ti Live Webcam Flicker Stress** | `1.81` Motion/Flicker SNR (MeanPool) | **`4.86` SNR (`2.69×`) @ `~125 FPS`** *(passive non-causal)* | [`v9C`](results_v9c/LAB_NOTE_v9c.md) |

---

## Core Takeaways (`v3.0.0`)
1. **Kill Global Pooling in Compact `16D` Adapters (`v9B-2`):** Removing a single `2×2` average-pooling branch cuts background drift leak **6.1×** (`0.465 → 0.076`).
2. **Counterfactual Action-Controllability `M(F)` Beats Decoys & Real Video (`v12–v15B`):** Probing $M(F) = \operatorname{Var}_a[P_{\text{spatial}}(F, a)]$ suppresses unseen real photos `67×` and identical-color spinning decoys `24×` (`+23.60 pts` CEM vs. raw DINO-WM). Exposes *DINOv2 Layer-12 global context bleed* and *Background-Floor Starvation* (`w_floor = 0.15` hurts closed-loop CEM).
3. **Long-Horizon Non-Convex Reorientation (`v16`):** Replacing greedy `H=6` CEM with `H=12` terminal-weighted MPPI jumps `rotation_stress_10` from `20.9% → 57.1%` (`63.9° → 34.6°`, 3/3 pass); imagination-policy warm-start sets a `standard_15` record (**`88.73%`**).
4. **Foveation Beats Uniform High-Res (`v17` + Seam Audit):** Steering a native-`24×24` `10×10` fovea with `M_periph` (`244` tok vs `576`) beats `full_24x24` on **3/3 seeds** of `rotation_stress_10` (**`76.03% / 19.35°`** vs `66.34% / 27.17°`) at **`2.81×` speed**. Our seam audit falsified a paste-seam guess (`f_p` alone scored `35.25°` / `0.216` corr), proving task-focused fovea gradient allocation outperformed uniform global accuracy.
5. **Weight-Tied Looping Compresses World Models `2.58×` (`v17B–D`):** Reusing `2` AdaLN-ViT layers (`1.67M` params vs `4.32M` `6L`) with sigmoid-gated `h0` reinjection beats `6L` at `K=4` (`62.06%`, 3/3 pass vs `58.89%`, 2/3) and matches `6L` speed within `8%` at `K=3` with **`3.3×` tighter cross-seed SD** (`57.18% ± 5.92%`, 3/3 pass). Both naive adaptive early exit (`1/3` pass on hard rotation) and naive 3-seed cost averaging (`61.48%` at `3.15×` latency) were cleanly bounded.
6. **Multi-Domain 3D MuJoCo Transfer & Latent-Braking Falsification (`v18–v18B`):** On articulated 3D `dm_control` `reacher-hard` over unseen panning real photos with zero goal-dot leakage, our exact recipe achieves **`0.0417` BG/arm ratio**, **`0.9306` Tip R² / `0.9049` Joint R²**, and **`+31.26 pts` vs. raw DINO-WM** (`64.18%` final / `77.78%` peak honest near-miss on `v18`; **`77.97% / 19.01°` 3/3 on fresh `heldout_fresh_12`!**). Unconditional latent-velocity braking (`v18B`) was cleanly falsified (`-11.07 pts` via premature stalling).

---

## Quickstart & Reproducibility

### Local Scripts & Figure / PDF Generation
```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Regenerate 6-panel v3.0.0 Master Summary Figure from saved CSVs:
.venv\Scripts\python.exe scripts/plot_master_paper_figure.py
# Regenerate v3.0.0 PDF paper (requires local Chrome headless):
.venv\Scripts\python.exe scripts/build_paper_pdf.py
# Rebuild 24-version consolidated master lab log:
.venv\Scripts\python.exe scripts/sync_master_log.py
# Local RTX 5070 Ti experiments (v17, v17B, v17C, v17D):
.venv\Scripts\python.exe scripts/run_v17_local_foveated_jepa.py
.venv\Scripts\python.exe scripts/run_v17b_local_adaptive_loop_jepa.py
.venv\Scripts\python.exe scripts/run_v17c_local_looped_ensemble.py
.venv\Scripts\python.exe scripts/run_v17d_local_looped_k3_speedmatch.py
```

### Self-Contained Google Colab Notebooks (`notebooks/`)
- `notebooks/v8_colab_factorial_spatial_ijepa.ipynb` through `v13_colab_torque_and_transformer.ipynb` — L4 GPU
- `notebooks/v14_colab_a100_cf_train.ipynb` — A100 GPU, `CF-Train` (`5.21°` Step-5 rot)
- `notebooks/v15b_colab_a100_layer6_fix.ipynb` — A100 GPU, unseen real photos + spinning orange decoys + Layer-6 bleed audit
- `notebooks/v16_colab_a100_planner_showdown.ipynb` — A100 GPU, 4-way closed-loop rotation planner showdown
- `notebooks/v17_colab_a100_foveated_jepa.ipynb` — A100/RTX GPU, Two-Stream Foveated JEPA (`244` vs `576` tokens)
- `notebooks/v18_colab_a100_mujoco_dmcontrol.ipynb` — A100/L4 GPU, 3D MuJoCo `reacher-hard` + unseen panning real photos
- `notebooks/v18b_colab_l4_mujoco_braking.ipynb` — A100/L4 GPU, zero-retraining latent-braking ablation & fresh-12 suite

---

## Repository Structure
- `REPORT.md` — Full publication-grade technical report (`v1–v18b`)
- `paper/` — LaTeX source (`main.tex`), `v3.0.0` PDF (`JEPA_Distractor_WorldModels_v3.pdf`), and archived `v2.0.0` / `v1.0.0` PDFs
- `notebooks/` — Versioned Colab notebooks (`v6–v18b`)
- `scripts/` — Local RTX runners, notebook builders, webcam stress test, seam audit, figure & PDF builders
- `results/` through `results_v18b/` — Raw per-seed CSVs, dashboards, mask/trajectory strips, and candid `LAB_NOTE_*.md` verdicts for all 24 versions
- `results/JEPA_MASTER_LAB_LOG.md` — Auto-consolidated chronological log of all 24 lab notes
