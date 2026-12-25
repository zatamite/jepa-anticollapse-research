# Distractor-Immune Visual JEPA World Models (`v1–v22G`, Release `v4.0.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25582815.svg)](https://doi.org/10.5281/zenodo.25582815)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A **48-version**, falsification-first empirical study (+ **22 companion M4 CPU theory & hardware stress audits**) testing what actually works — and what fails — when teaching action-conditioned visual JEPA world models to ignore chaotic real-world backgrounds, spinning same-color decoys, and **moving cameras** across 2D pushing (**PushT**) and 3D articulated robotic control (**MuJoCo `dm_control`: `reacher-hard`, `cartpole-swingup`, `finger-turn_hard`**).

📕 **Download the formatted PDF paper (`v4.0.0`):** [`paper/JEPA_Distractor_WorldModels_v4.pdf`](paper/JEPA_Distractor_WorldModels_v4.pdf) *(LaTeX: [`paper/main.tex`](paper/main.tex); archived: [`v3.0.0`](paper/JEPA_Distractor_WorldModels_v3.pdf), [`v2.0.0`](paper/JEPA_Distractor_WorldModels_v2.pdf), [`v1.0.0`](paper/JEPA_Distractor_WorldModels_v1_v14.pdf))*  
📄 **Full report (Plain-English Abstract + Kept-vs-Pruned Playbook + Academic Deep Dive):** [`REPORT.md`](REPORT.md)  
📒 **Complete 48-version raw chronological lab log (`v1–v22G`):** [`results/JEPA_MASTER_LAB_LOG.md`](results/JEPA_MASTER_LAB_LOG.md)

![Release v4.0.0 Color-Coded Visual Scorecard (v1-v22G)](results/master_paper_figure.png)

---

## Plain-English Headline Takeaways

- **✅ What We Kept (Proven Winners):**
  - **Self-discovering motor mask `M(F)` + `w_floor = 1.0`:** Automatically focuses on your robot while ignoring panning real photos (`67×` quieter) and spinning look-alike decoys (`24×` quieter) — zero human labeling.
  - **Compact `2.04M` looped world model (`2L×3/×4`):** `2.3×–2.6×` smaller than `6L`, matching `77.0%` vs `78.0%` on 50-goal real-photo 3D Reacher.
  - **Synthetic Push-T `v17H` adaptive ensemble:** **`84.4%` (`13.0°`)** on `rot_30`, crushing `Ep 6` from `169° → 16°` (`p = 0.034`).
  - **Real-video + decoy champion `L6_ens3_b00_H12`:** Passes Gate U3 at **`48.8%` `rot_30`** (`75.4%` `std_15`).
  - **Moving-camera Goldilocks breakthrough (`ResNet-50 S3` + peak-overlap + `1.00× u_φ`):** Cut mask bleed **`11×` (`0.378 → 0.034`)** and jumped **100% self-supervised zero-oracle moving-camera 3D control from `8.3%` frozen to `63.8%` (`s0`) / `70.7%` (`s1`, `7.3 cm` from goal)**.
  - **Automatic seed gate (`bg_to_ctrl_far12 ≤ 0.15`):** Rejects diverged training runs before MPPI (`+16.0 pts`, `p = 0.0032` rescue).

- **❌ What We Pruned (Dead Ends & Honest Scope Limits):**
  - `DINOv2 L12` (global context bleed), equal-weight `L6+L4` fusion (`−34.9 pts`), adaptive short horizon on real-photo rotations (`−22.5 pts`), `P=28` phase-locking (`20.3%`), shallow `ConvNeXt-Tiny S2` (`0.888` bleed / `−38.8 pts`), pixel phase-correlation under independent BG pan (`2.23p` drift vs `0.084p`), dense border penalties (`v21E` freeze), unconditional latent braking (`−11.1 pts`), and 1-step `M₁(F)` on passive rare-contact objects (`finger`: `−13.9 pts` vs raw) or multi-swing tasks (`cartpole`: `0%` swing-up).

---

## Key Verified Results (`v4.0.0`)

| Benchmark / Capability | Baseline | `v4.0.0` Result | Significance / Source |
|---|---:|---:|---|
| **16D Adapter BG Drift Leak (`R²`, ↓)** | `0.4646` (`2×2` pool) | **`0.0756` (`6.1×` drop)** | [`v9B-2`](results_v9b2/LAB_NOTE_v9b2.md) |
| **Push-T Real Photos + 2 Decoys (`std_15` / `rot_30`)** | `57.0%` / `41.2%` | **`75.4%` (`79.6%` `v20F`) / `48.8%` (PASS)** | [`v20D–G`](results_v20d/LAB_NOTE_v20d.md) |
| **Push-T Hard Rotations `rot_30` (Synthetic)** | `73.2% / 22.4°` (`b00_H12`) | **`84.4% / 13.0°` (`Ep 6: 16°`)** | `p = 0.0336` ([`v17H`](results_v17h/LAB_NOTE_v17h.md)) |
| **3D MuJoCo `reacher-hard` (50 Unseen Photos)** | `35.8%` (`14.2 cm`) | **`78.0%` (`6L`) / `77.0%` (`2.04M` looped)** | `+42.2 pts` ([`v19`](results_v19/LAB_NOTE_v19.md)) |
| **Moving-Camera 3D Arm (Zero Oracle, `25 cm`)** | `8.3%` frozen / `21.6%` unalign | **`63.8%` (`s0`) / `70.7%` (`s1`, `7.3 cm`)** | `p = 0.0010` ([`v22E–G`](results_v22e/LAB_NOTE_v22e.md)) |
| **Moving-Camera Mask Bleed (`far12`, ↓)** | `0.378` (ViT) / `0.888` (CNX-S2) | **`0.034` (`ResNet-50 S3`, `11×–26×` cleaner)** | [`v22B–C`](results_v22b/LAB_NOTE_v22b.md) |
| **Statistical Rigor (`m = 28` Exact-`p` Tests)** | — | **`14/28` BH-FDR `q<0.05` · `7/28` Holm FWER** | Mac `#22` |

---

## Quickstart & Reproducibility
```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
# Regenerate v4.0.0 color-coded Master Scorecard figure:
.venv\Scripts\python.exe scripts/plot_master_paper_figure.py
# Regenerate 48-version Master Lab Log:
.venv\Scripts\python.exe scripts/generate_phase4_lab_notes.py
.venv\Scripts\python.exe scripts/sync_master_log.py
# Regenerate v4.0.0 PDF paper (requires local Chrome headless):
.venv\Scripts\python.exe scripts/build_paper_pdf.py
```

## License
MIT License — see [`LICENSE`](LICENSE). All trained weights (`*.pt`) and large image caches (`*.npz`) are excluded from git; every CSV, plot, script, Colab notebook, and lab note is tracked cleanly.