# From Collapse to 3D Articulated Control: Foveated, Weight-Tied Looped, and Distractor-Immune Visual JEPA World Models (`v1–v18b`, Release `v3.0.0`)

**Author:** Zatam (`zatamite`) — Independent Research  
**Date:** December 24, 2026  
**DOI (Zenodo Concept Record):** [https://doi.org/10.5281/zenodo.25582815](https://doi.org/10.5281/zenodo.25582815)  
**Repository & Raw 3-Seed Artifacts:** [https://github.com/zatamite/jepa-anticollapse-research](https://github.com/zatamite/jepa-anticollapse-research)  
**Formatted PDF Paper (`v3.0.0`):** [`paper/JEPA_Distractor_WorldModels_v3.pdf`](paper/JEPA_Distractor_WorldModels_v3.pdf)  
**Consolidated Raw Chronological Log (`v1–v18b`, 24 versions):** [`results/JEPA_MASTER_LAB_LOG.md`](results/JEPA_MASTER_LAB_LOG.md)

---

## Abstract

Joint-Embedding Predictive Architectures (JEPAs) promise fast, pixel-free imagination for visual planning, yet struggle under realistic visual distractors with five recurring bottlenecks: **(1)** representational collapse or noise inflation, **(2)** background-drift and real-video contamination, **(3)** erasure of low-area degrees of freedom such as rigid-body rotation, **(4)** quadratic ViT attention overhead and myopic planner failure on non-convex reorientation, and **(5)** transfer beyond 2D PushT to articulated 3D robotic manipulation.

Through **24 sequential, pre-registered falsification versions (`v1–v18b`, 3 random seeds each)** spanning synthetic vector physics, pixel-rendered point-mass control, contact-rich 2D rigid-body pushing (**PushT** via `pymunk` under synthetic waves, flickering neon clutter, **unseen panning real `frgfm/imagenette` photos, and spinning same-color orange decoy blocks**), a local RTX 5070 Ti live-webcam stress test, and **articulated 3D MuJoCo `dm_control` (`reacher-hard`) over unseen panning real photos**, we establish eight core empirical findings:

1. **Architectural Drift Immunity (`v9B-2`):** Deleting a single `2×2` global average-pooling branch from compact `16D` adapters (`PureSoftmaxAdapter` + `SIGReg` + `L_idm`) slashes background drift leak **`6.1×`** (`0.4646 → 0.0756` R²; down from `0.902` in vector JEPA) and boosts point-mass visual CEM to **`75.7%`** (3/3 stable).
2. **The JEPA "Lazy Dynamics Shortcut" (`v10–v11`):** Frozen `I-JEPA 16×16` (`5.63°`) and `DINOv2 16×16/24×24` (`2.22°–2.47°`) natively encode T-block orientation, yet every unsupervised `16D` bottleneck erases it (`~80°` MAE); dense pixel/high-pass decoders (`v11`) fail `0/3` and explode drift `6.5–8.2×`.
3. **Zero-Supervision Counterfactual Action-Controllability (`v12–v14`):** Probing **$M(F) = \operatorname{Var}_{a}[P_{\text{spatial}}(F, a)]$** segments controllable objects automatically (`85%` focus, `~0.0` on clutter/waves). Self-bootstrapped **`CF-Train`** (`w = 1 + 12 · sg(M_union)`) at `24×24` shatters open-loop spin to **`5.21°` Step-5 (`96.5%` Δθ corr)** and **`13.41°` Step-10 (`90.1%` R²)** on 9/9 runs; 8-epoch mask caching (`v15B`, `v16`) cuts overhead to **`1.294×`** (`2.84×` faster).
4. **Real Panning Video + Same-Color Decoy Rejection & Two Hidden Laws (`v15`, `v15B`):** 2-frame velocity context `(F_{t-1}, F_t)` + intermediate `DINOv2` Layer 6 + `PCA-128` achieves **`0.0416` decoy ratio (`24×` quieter on spinning orange decoys; `67×` quieter on real photos)** and beats standard DINO-WM by **`+23.60 pts` CEM (`58.05%` vs `34.45%`, 3/3 pass)** at `1.00×` training cost, while exposing **DINOv2 Layer-12 global context bleed** and **background-floor starvation** (`w_floor = 0.15`).
5. **Closed-Loop Non-Convex Reorientation (`v16`):** Replacing greedy `H=6` CEM with **`H=12` Terminal-Weighted Correlated MPPI** (`0` cost `h=1..6`, orbital arcs) on the frozen `5.5°` world model passes **3/3 seeds** on `rotation_stress_10` (**`57.10%` ori red. / `34.64°`**, `+36.2 pts`, `-29.2°`), while `imagination_policy_mppi` sets a new **`standard_15` record (`88.73%` / `30.43°`)**.
6. **Two-Stream Foveated JEPA (`v17` + Seam Audit):** Steering a native-`24×24` `10×10` fovea using zero-supervision `M_periph` over a `2×2`-pooled `336px → 12×12` peripheral grid (`244` tokens vs `576`) runs **`2.87×` faster to train / `2.81×` faster MPPI** AND **beats `full_24x24` on all 3 seeds of `rotation_stress_10` (`76.03%` ori red. / `19.35°` final / `89.52%` dist red. — new all-time record!)**. Pooled `12×12` alone (`144` tok) runs **`4.73×` faster** (`8.23°` `h=5`, 3/3 pass). A post-run seam audit falsified the paste-seam hypothesis (`f_p` alone scored `35.25°` / `0.216` corr), proving fovea-focused gradient allocation beats uniform global reconstruction.
7. **Weight-Tied Looping & Adaptive-Exit Boundaries (`v17B–D`):** Reusing `2` AdaLN-ViT layers (`1.670M` params — **`2.58×` smaller** than `4.316M` `6L`) with sigmoid-gated `h0` reinjection beats `untied_6L` on 3-seed `rotation_stress_10` at **`K=4` (`62.06% / 30.63°`, 3/3 pass vs `58.89% / 33.18°`, 2/3)** and matches `6L` speed within `8%` at **`K=3` (`134.5s` vs `124.3s`, `57.18% ± 5.92%`, 3/3 pass — `3.3×` tighter seed SD!)**. Naive confidence-gated early exit (`adaptive_exit`) wins `standard_15` (`86.97%`, `31.1%` faster than `K=4`) but fails hard rotation reliability (`1/3` pass, `±22.19%` SD), and naive 3-seed cost averaging (`v17C`) matches `K=4` (`61.48%`) at `3.15×` latency.
8. **Multi-Domain 3D MuJoCo Transfer & Latent-Braking Falsification (`v18`, `v18B`):** Transferring the exact zero-supervision recipe onto articulated 3D `dm_control` `reacher-hard` over unseen panning real photos (zero target-dot leakage) yields **`0.0417` BG/arm ratio (`24×` rejection)**, **`0.9306` Tip R² / `0.9049` Joint R² (`+9.89 pts` `h=10` over uniform)**, and **`+31.26 pts` MPPI vs raw DINO-WM** (`58.06° → 27.03°` joint err). On `v18`, final tip reduction was an **honest near-miss at `64.18%` (`77.78%` peak vs `65.0%` Gate 3B)**; on the fresh paired **`heldout_fresh_12` suite in `v18B`**, frozen undamped `v18` hit **`77.97% ± 5.03%` (`19.01°` joint err, 3/3 > 73%!)**, while unconditional latent-velocity braking was cleanly falsified (`-11.07 pts`, premature stalling).

![Master Summary Figure v3.0.0 (v1-v18b)](results/master_paper_figure.png)

---

## 1. Methodology & Hard Anti-Cheating Discipline

Every experiment across `v1–v18b` enforced five strict anti-cheating rules:

1. **Frozen-Encoder Probing Only:** State, orientation, joint, tip, IDM, drift, decoy, and noise probes are fit strictly on frozen representations and scored on held-out test episodes.
2. **Scale-Invariant Rollout Scoring:** Variance-normalized Rollout NMSE and open-loop decoded physical pose `R²` / `MAE`.
3. **Static-Copy Anti-Cheating Control:** Models are credited with learning physics only when beating `static_copy_baseline` on rotating/moving trajectories with positive delta correlation.
4. **Mismatched-Clutter / Unseen-Photo Closed-Loop Control:** Every goal image `I_goal` is rendered on a different background wave phase, corner static, or **completely different unseen validation real photo** (and zero target dot in MuJoCo `reacher-hard`).
5. **Pre-Registered Gates, Checksums & Candid Failure Logging:** All ablations run across 3 seeds (`0, 1, 2`); failed gates, disproved hypotheses (e.g., `v17` paste-seam guess), and dataset-checksum mismatches (`v18B` `v18_orig_20`: `23.48` vs `24.57 cm`) are reported plainly without moving goalposts.

---

## 2. Complete 24-Version Falsification Ledger (`v1–v18b`)

| Ver. | Domain / Backbone | Hypothesis Tested | Key 3-Seed Empirical Outcome | Verdict |
|---|---|---|---|---|
| **v1–v3** | 32D Vector | `cjrpt`, `rank_floor`, factored `[z_ctrl, z_bg]` | Jacobian hinge gaming; `sub_jepa_idm` `0.902` drift; `factored_ortho` `0/3` (1-step trap). | Falsified |
| **v4–v6** | Vector → Pixels | 16D bottlenecks; scratch ViT; mean-pool `I-JEPA` | Detached unroll fixed vector impulse (-40%); scratch ViT & mean-pool collapsed (`-0.27`). | Mixed |
| **v7–v9A** | Pixels + `I-JEPA 16×16` | Spatial patch grid + `Spatial-Softmax` + `SIGReg` + CEM | `sigreg_1step` **3/3 pass** (State `0.905`, `h=10` `0.836`); **`75.7%` CEM** vs `36.5%`. | **3/3 PASS** |
| **v9B–9B2** | Contact PushT | Transfer to `pymunk` PushT + delete `2×2` `pool_conv` | **`PureSoftmaxAdapter` cut drift `6.1×` (`0.465 → 0.076`)**, `0%` clutter, `68.4%` CEM. | **Breakthrough** |
| **v9C** | Live Webcam (5070 Ti) | Passive non-causal flicker & occlusion stress | **`~125 FPS`**, **`2.69×` Motion/Flicker SNR**; action-free 180 frames collapsed (`RankMe 2.91`). | Boundary |
| **v10–v11** | PushT (`I-JEPA`/`DINOv2`) | Oracle audit + raw / `5×5` high-pass decoders | **Lazy Dynamics Shortcut:** frozen `DINOv2` sees `2.2°`; `16D` erases it; decoders `0/3`. | Key Diag. |
| **v12–v13** | PushT Spatial WM | Drop `16D` + **CF Mask `M(F)`** + 600ep `AdaLN-ViT` | `M(F)` `85%` focus; `CF-Masked CEM` `79.4% → 82.3%` (`+22 pts` vs DINO-WM). | **Breakthrough** |
| **v14** | PushT 1,200ep (A100) | 6L `AdaLN-ViT` + **`CF-Train`** + **`24×24`** | **9/9 PASS:** **`5.21°`** `h=5` (`96.5%` Δθ corr), **`13.41°`** `h=10`, **`83.39%`** CEM. | **DECISIVE PASS** |
| **v15** | Real Photos + Decoys | 1-frame `DINOv2` L12 + 90 real photos + 2 decoys | Decoy gate passed (`0.145`), rot (`80.5°`) & CEM (`+5.9 pts`) failed → smear & L12 bleed. | 1/4 (Diag.) |
| **v15B** | Real Photos + Decoys | **2-frame + L6 + `PCA-128` + 400 photos + cache** | **3/4 PASS:** **`0.0416` decoy (`24×`)**, **`1.294×` speed**, **`+23.60 pts` CEM (`58.1%`)**. | **3/4 PASS + Law** |
| **v16** | PushT Planner Showdown | 4 planners on frozen `5.5°` cached `CF-Train` WM | **3/3 PASS ALL:** **`mppi_h12_terminal` `57.1% / 34.6°`**; **Policy+MPPI `88.73%` Std-15 Record**. | **3/3 PASS ALL** |
| **v17** | PushT Foveation (5070 Ti) | `12×12` periph + `M_periph`-steered `10×10` fovea (`244` tok) | **`76.03% / 19.35°` rot-stress RECORD (`2.81×` faster!)**; `12×12` `4.73×` faster. Seam audit falsified seam guess! | **2/3 + RECORD** |
| **v17B** | PushT Looping (5070 Ti) | Weight-tied `2L × 1..4` (`1.67M`) vs `untied_6L` (`4.32M`) | **`x4_always`: `62.06% / 30.63°` (3/3!)** beats `6L` (`58.89%`, 2/3). `adaptive_exit`: #1 Std-15 (`86.97%`), **1/3 rot-stress**. | **Loop Win / Split** |
| **v17C** | PushT Ensemble (5070 Ti) | 3-seed `looped_2L_x4` cost-averaging (`5.01M`) | `61.48% / 31.10°` (`14.95°` median, 2 outliers), **`523.9s` (`3.15×` slower)** → not worth cost. | Bounded |
| **v17D** | PushT `K=3` (5070 Ti) | Fixed `K=3` loops (`6` eff. layers, `1.67M`) | **`57.18% ± 5.92%` (`3/3 PASS`, `134.5s` ≈ `6L` speed, `3.3×` tighter SD!)**. | **Sweet Spot** |
| **v18** | **3D MuJoCo** (L4) | `reacher-hard` + unseen panning real photos (`144` tok) | **G1/G2/G3A 3/3 PASS:** `0.0417` BG (`24×`), `0.931` Tip R², **`+31.3 pts`** vs raw; `64.18%` G3B near-miss (`77.8%` peak). | **2.5/3 (Near-Miss)** |
| **v18B** | **3D MuJoCo** (A100) | Zero-prop latent-braking MPPI + fresh-12 paired suite | **Brake FAIL (`-11.07 pts` stalling)**; **undamped `v18` hit `77.97% / 19.01°` (3/3 > 73%!) on fresh-12**. | **Falsified + Proof** |

---

## 3. Phase 2 Summary (`v15–v16`): Real Video Decoys & Long-Horizon Reorientation

Detailed tables and figures are archived in [`results_v15b/LAB_NOTE_v15b.md`](results_v15b/LAB_NOTE_v15b.md) and [`results_v16/LAB_NOTE_v16.md`](results_v16/LAB_NOTE_v16.md). Two core laws carried straight into Phase 3:
- **DINOv2 Global Context Bleed (`v15B` Stage-0):** Deep self-attention layers (`L10 = 0.598` cross-photo cosine) leak background identity into foreground tokens relative to `L2/L4/L6` (`0.776 / 0.758 / 0.667`).
- **Background-Floor Starvation (`v15B` → `v16`):** Lowering `CF-Train`'s off-object weight floor to `0.15` improves open-loop rotation (`18.1°` vs `25.5°`) *yet* degrades CEM (`39.6%` vs `58.1%`) by letting empty goal-location patches drift out of calibration; restoring `w_floor = 1.0` with 8-epoch mask caching (`v16`) preserves `5.52°` physics at `2.84×` faster training and unlocks `57.10% / 34.64°` `H=12` MPPI reorientation (3/3 pass) and **`88.73%` `standard_15`** (`imagination_policy_mppi`).

---

## 4. Phase 3 Deep Dive (`v17–v18B`): Foveation, Weight-Tied Looping & 3D MuJoCo Transfer

### 4.1 `v17` — Two-Stream Foveated JEPA & Seam-Audit Falsification (Local RTX 5070 Ti)

Standard `24×24` (`576`-token) Spatial ViTs waste quadratic self-attention on background clutter. `v17` paired a `2×2`-pooled `336px → 12×12` peripheral grid (`144` tok) with a `10×10` native-`24×24` fovea dynamically steered by `M_periph` (**`244` tokens total**, `5.5×` fewer attention ops):

| Arm (`v17`, 3 Seeds, Exact `v14/v16` PushT) | Tokens | `train_sec` (Speedup) | `mppi_sec` (Speedup) | `rot_mae_h5` | `rot_stress_10` Ori Red / Final | `std_15` Dist Red | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|
| `periph_12x12_only` | `144` | **`350.3s` (`4.14×`)** | **`312.1s` (`4.73×`)** | `8.23°` (`0.917`) | `56.06%` / `35.47°` | **`86.13%`** | **3/3 PASS** |
| **`foveated_two_stream`** | **`244`** | **`504.2s` (`2.87×`)** | **`525.3s` (`2.81×`)** | `36.05°` ❌ *(see audit)* | **`76.03%` / `19.35°`** 🏆 (`89.5%` dist) | `84.35%` | **RECORD (3/3!)** |
| `full_24x24_cf_train` | `576` | `1,449.3s` (`1.00×`) | `1,475.1s` (`1.00×`) | **`5.48°`** (`0.925`) | `66.34%` / `27.17°` (`86.9%` dist) | **`87.11%`** | 3/3 PASS |

![v17 Zero-Supervision Fovea Tracking](results_v17/colab_v17_fovea_tracking.png)

**Post-Run Seam Audit Falsified Our Guess:** Initially, we guessed `foveated_two_stream`'s `36.05°` open-loop MAE came from a composite paste seam fed into `oracle_probes[24]`. Running [`scripts/audit_v17_fovea_seam.py`](scripts/audit_v17_fovea_seam.py) directly on raw `12×12` `f_p` (**zero paste seam**) still yielded **`35.25°` (`dth_corr = 0.216`)** vs `8.23° / 0.917` for `periph_12x12_only`. Thus the `0.5 × periph + 1.5 × fovea` loss genuinely sacrificed global peripheral orientation while concentrating `3×` gradient on local contact physics — cleanly demonstrating task-fitness allocation outperforming uniform global accuracy (`76.03%` vs `66.34%`, winning **all 3 seeds**!).

### 4.2 `v17B / v17C / v17D` — Weight-Tied Looping, Adaptive Early-Exit & Ensembles

On pooled `12×12` (`144` tok), `v17B` tested a weight-tied `2`-layer AdaLN-ViT core (`1.670M` params — **`2.58×` smaller** than `4.316M` `6L`) with sigmoid-gated `h0` reinjection and deep supervision (`LOOP_W = [0.15, 0.25, 0.40, 1.00]`), followed by zero-retraining checks for a 3-seed ensemble (`v17C`) and fixed `K=3` speed-matching (`v17D`):

| Arm (`v17B/C/D`, 3 Seeds, `12×12`) | Params | `mppi_sec` (`rot_10`) | `rot_mae` `h=5` / `h=10` | `std_15` Dist Red | `rot_stress_10` Ori Red ± SD / Final | Pass (`rot_10`) |
|---|---:|---:|---:|---:|---:|---|
| `untied_2L_baseline` | `1.668M` | `50.9s` | `13.02°` / `29.44°` | `85.22%` | `51.70% ± 9.00%` / `38.99°` | 2/3 |
| `untied_6L_baseline` | `4.316M` | `124.3s` | **`8.11°` / `19.03°`** | `85.84%` | `58.89% ± 19.32%` / `33.18°` | 2/3 |
| `looped_2L_adaptive_exit` (`~2.34` loops) | `1.670M` | `115.7s` | `12.62°` / `27.75°` | **`86.97%`** 🏆 | `49.70% ± 22.19%` / `40.61°` | **1/3 ❌** |
| **`looped_2L_x3_speedmatch`** (`v17D`) | **`1.670M`** | **`134.5s`** | — | — | **`57.18% ± 5.92%` / `34.57°`** | **3/3 ✅** |
| **`looped_2L_x4_always`** (`v17B`) | **`1.670M`** | `166.4s` | `10.58°` / `22.43°` | `85.60%` | **`62.06% ± 17.22%` / `30.63°`** 🏆 | **3/3 ✅** |
| `looped_2L_x4_ensemble3` (`v17C`) | `5.010M` | `523.9s` | — | — | `61.48%` (`14.95°` med.) / `31.10°` | PASS *(3.15× slow)* |

**Key boundaries established:** Weight-tying genuinely compresses world models `2.58×` (`K=4` beats `6L`; `K=3` matches `6L` speed within `8%` with **`3.3×` tighter seed SD**). Naive confidence-gated early exit (`adaptive_exit`) fails hard rotation because contact separation was only `+0.112` loops (`2.315` vs `2.203`) and training fed Loop-4 latents forward while inference recycled Loop-2 latents. Naive 3-seed cost averaging (`v17C`) nailed 8/10 episodes (`14.95°` median) yet stalled on two outliers (`Ep 2: 141.4°`, `Ep 6: 66.4°`), failing to justify `3.15×` latency.

### 4.3 `v18 / v18B` — First Multi-Domain 3D Proof: MuJoCo `dm_control` (`reacher-hard`) + Unseen Panning Real Photos

Transferring `SpatialViTWM2Frame` + `DINOv2` Layer 6 + `336px → 12×12` (`144` tok, `PCA-96`) + `w_floor = 1.0` + `H=10` terminal MPPI onto **articulated 3D MuJoCo `reacher-hard`** composited over unseen panning `frgfm/imagenette` photos (target dot alpha = `0.0`, mismatched goal photos) confirmed cross-domain generality:

![v18 Zero-Supervision 3D MuJoCo Arm Isolation](results_v18/colab_v18_mujoco_masks.png)

| Experiment / Suite | Controller | `bg_to_ctrl` (`<=0.15`) | `tip_r2` / `joint_r2` (`h=5`) | `final_cm` (`min_cm`) | `final_red_%` (`peak_%`) | `joint_err` | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| **`v18`** (L4, `20` goals) | `std_dinowm_raw_patch` | `0.0392` ✅ | `0.916` / `0.869` | `16.49` (`8.63`) | `32.92%` (`64.89%`) | `58.06°` | Baseline |
| **`v18`** (L4, `20` goals) | `uniform_cf_mask_mppi` | `0.0392` ✅ | `0.916` / `0.869` | `9.94` (`6.39`) | `59.54%` (`+26.6 pts`) | `33.59°` | G1/G2/G3A ✅ |
| **`v18`** (L4, `20` goals) | **`cf_train_w1_cf_mask_mppi`** | **`0.0417` (`24×`)** ✅ | **`0.931` / `0.905`** ✅ | **`8.80` (`5.46`)** | **`64.18%`** (`77.78%` peak) | **`27.03°`** | **G3B Near-Miss (`-0.82`)** |
| **`v18B`** (A100, **`heldout_fresh_12`**) | **`cf_train_w1_undamped` (frozen `v18`)** | — | — | **`5.00` (`2.88`)** | **`77.97% ± 5.03%`** (`87.3%`) | **`19.01°`** | **3/3 > 73% ✅** |
| **`v18B`** (A100, `heldout_fresh_12`) | `cf_train_w1_latent_brake` | — | — | `7.51` (`5.29`) | `66.91% ± 4.37%` (`76.7%`) | `29.40°` | **FAIL (`-11.07 pts`)** |

![v18B 3D MuJoCo Settling Curves and Braking Falsification](results_v18b/colab_v18b_dashboard.png)

- **Honest audit notes:** (1) `v18`'s Gate 3B is kept frozen as an honest near-miss (`64.18%` vs `65.0%`, `±16.36%` SD, `77.78%` peak). (2) `v18B`'s unconditional latent-velocity braking caused premature stalling starting at `t=4` (`-11.07 pts`, `+10.39°` joint error, `+0.10 cm` worse gap on paired `heldout_fresh_12`). (3) `v18B`'s `v18_orig_20` logged `init_tip_dist_cm = 23.48 cm` vs `v18`'s `24.57 cm` (and a different `G0` photo/pose), so it is flagged unpaired; paired `heldout_fresh_12` (`22.70 cm` identical across arms) is the authoritative ablation. (4) On `heldout_fresh_12`, unmodified undamped `v18` hit **`77.97%` (`73.1 / 83.1 / 77.7`) and `19.01°` joint error**!

---

## 5. Honest Limitations & Open Next Steps

- **Real-Video Rotation Still Partial (`v15B`):** `vit24_l6_cf_train` beat `static_copy_baseline` 3/3 on MAE across all 10 steps (`18.1°` vs `27.2°` at `h=5`), but `dth_corr_h5 = 0.555 < 0.80`; pairing `w_floor = 1.0` + Layer 4–6 + foveation (`v17`) on real-photo PushT remains untested.
- **Frozen Foundation Backbone:** Patch-token world modeling prevents visual encoder collapse by freezing pretrained `DINOv2`; end-to-end visual JEPA pretraining from scratch remains open.
- **Stationary-Camera Assumption:** Naive $\operatorname{Var}_a[P(F, a)]$ assumes a fixed camera; egocentric moving cameras require ego-motion factorization before computing `M(F)`.
- **Goal-Distance-Gated Braking & Mixed-Depth Rollout Training:** Both unconditional braking (`v18B`) and naive fixed-depth-trained early exit (`v17B`) were cleanly falsified; distance-gated terminal braking and randomized-exit-depth rollout training are the principled next iterations.
- **Hardware / Sample Variance:** `10`- to `20`-goal evaluation suites amplify bimodal contact flips (`±16%–22%` SD across seeds); larger `50+` goal suites are recommended for follow-up production selection.
