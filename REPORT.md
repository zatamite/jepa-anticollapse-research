# Distractor-Immune Visual JEPA World Models: From Collapse to Moving-Camera 3D Control (`v1–v22G`, Release `v4.0.0`)

**Author:** Zatam (`zatamite`) — Independent Research  
**Date:** December 25, 2026  
**DOI (Zenodo Concept Record):** [https://doi.org/10.5281/zenodo.25582815](https://doi.org/10.5281/zenodo.25582815)  
**Repository & Raw Artifacts:** [https://github.com/zatamite/jepa-anticollapse-research](https://github.com/zatamite/jepa-anticollapse-research)  
**Formatted PDF Paper (`v4.0.0`):** [`paper/JEPA_Distractor_WorldModels_v4.pdf`](paper/JEPA_Distractor_WorldModels_v4.pdf)  
**Consolidated Raw Chronological Log (`v1–v22G`, 48 versions):** [`results/JEPA_MASTER_LAB_LOG.md`](results/JEPA_MASTER_LAB_LOG.md)

---

## Abstract (Plain English)

Teaching a robot to act from camera video sounds simple until the real world shows up: moving shadows, people walking behind the desk, bright decoy objects, and a camera bolted to a moving arm. Most visual "world models" (AI systems that imagine the future before moving) either ignore fine details, get hypnotized by moving backgrounds, or freeze up the moment the camera moves.

Over **48 sequential, falsification-first experiments (`v1–v22G`)** backed by **22 multi-core CPU theory and hardware stress audits**, we asked a blunt question: **what actually works, what secretly breaks, and why?** Whenever an idea failed a fair head-to-head test, we threw it out and documented why instead of hiding it.

The result is a small, practical, distractor-proof visual control recipe that learns *what parts of the scene respond to its own motors* with zero human labeling:
- On **2D pushing with hard flips (`Push-T`)**, our best adaptive ensemble reached **`84.4%` rotation error reduction (`13.0°` final error, crushing the hardest `169°` outlier down to `16°`)**, and on **real panning photos with two spinning same-color decoys**, a pure Layer-6 ensemble passed our `40%` stress bar at **`48.8%` (`75.4%` on standard pushing)**.
- On a **3D articulated robot arm (`reacher-hard`) over unseen panning real photos**, our method jumped **`+42.2` points** over a standard DINO-WM baseline (**`78.0%` vs `35.8%`**), and a **`2.04M`-parameter looped model (`2.3×` smaller)** nearly tied it at **`77.0%`**.
- On a **moving camera** (our hardest wall), we proved why Vision Transformers leaked background motion into the mask (`0.38` bleed), swapped to a **strictly-local CNN (`ResNet-50` Stage 3)** to cut bleed **`11×` (`0.034`)**, fixed a peak-overlap planning objective, and caught a stale `1.20×` odometry multiplier — rocketing **100% self-supervised, zero-oracle moving-camera 3D control from `8.3%` frozen up to `63.8%` (`s0`) and `70.7%` (`s1`, `7.3 cm` from goal)**.
- Just as importantly, we mapped **exact failure limits**: one-step controllability masks cannot see passive objects that rarely get touched (**`finger-turn_hard`**) or swing a pendulum over multiple pumps (**`cartpole-swingup`**) without multi-step lookahead, and a **single bad diverged training seed** can poison an entire ensemble unless gated automatically (`bg_to_ctrl_far12 ≤ 0.15`).

![Release v4.0.0 Color-Coded Visual Scorecard (v1-v22G)](results/master_paper_figure.png)

---

## Key Points: What We Leveraged (Kept Winners) vs. What We Pruned (Dead Ends) — And Why

### ✅ What We Kept & Leveraged (GREEN — Proven Wins)
1. **Kill the global pooling shortcut (`v9B-2`)** — *Cut background drift `6.1×` (`0.465 → 0.076`).*  
   **Why:** A single `2×2` average-pool smeared moving background texture across every patch slot. Removing it forced the network to keep spatial facts separate.
2. **Self-discovering motor mask `M(F)` + `CF-Train` with `w_floor = 1.0` (`v12–v16`, `v19`)** — *`+23.6 pts` on real photos with spinning decoys; `+42.2 pts` on 3D `reacher-hard` (`78.0%`).*  
   **Why:** Wiggling random commands and asking *"which patches actually changed?"* lights up your own robot and leaves TVs, posters, and look-alike decoys dark — zero labeling. Keeping `w_floor = 1.0` prevents empty goal spots from drifting out of focus.
3. **Looped `2L` weight-tied brain (`v17B–D`, `v19`)** — *`2.3×–2.6×` smaller (`1.67M–2.04M` params) with near-identical accuracy (`77.0%` vs `78.0%` on 50-goal 3D Reacher; `62.1%` vs `58.9%` on Push-T).*  
   **Why:** Thinking through the same two physics layers 3–4 times acts like iterative refinement without paying the memory cost of 6 unique layers — ideal for compact edge hardware.
4. **Risk-averse ensemble + adaptive horizon on *synthetic* Push-T (`v17E–H`)** — *All-time record **`84.4%` (`13.0°`)** on `rot_30`; `Ep 6` dropped `169° → 16°` (`p = 0.0336`).*  
   **Why:** Checking 3 independent minds (`43×3=129` rollouts) catches risky guesses before committing. Using a long horizon (`H=12`) when far away and a cautious shorter horizon (`H=8`) up close handles both detours and tight alignment.
5. **Strictly-local `ResNet-50 Stage 3` for moving cameras (`v22B`)** — *Mask bleed dropped **`11×` (`0.378 → 0.034`)**; `+26.7 pts`, `p = 0.0004`.*  
   **Why:** A Vision Transformer lets every patch "talk" to every other patch, so moving your arm leaks ripples into the far corners of the photo. A mid-deep CNN only looks locally, keeping far-away background patches completely calm while still recognizing the arm.
6. **Peak-overlap goal cost + exact `1.00×` neural odometry (`v22D–F`, Mac `#19`)** — *Moving-camera 3D arm jumped **`8.3% → 63.8%` (`s0`) / `70.7%` (`s1`, `7.3 cm`)**, zero oracle.*  
   **Why:** Penalizing every stray pixel that leaves the camera frame froze the arm whenever the camera moved. Focusing strictly on the confident arm peak (`> 0.25`) freed motion, and dropping an outdated `1.20×` multiplier cut odometry drift **`6.0×` (`0.50p → 0.084p`, just `2.35 px`)**.
7. **Automatic unsupervised seed gate `bg_to_ctrl_far12 ≤ 0.15` (`v22F–G`)** — *Rescued **`+16.0 pts` (`p = 0.0032`)**.*  
   **Why:** One diverged seed (`seed 2`) dragged a 3-seed ensemble from `67.3%` down to `49.6%`. Checking background bleed *before* running a single planning rollout catches bad seeds automatically — zero physics ground truth needed.

### ❌ What We Pruned (RED — Dead Ends & Honest Scope Limits)
1. **DINOv2 Layer 12 (`v15` → `v15B`)** — **Why pruned:** Deep self-attention layers mix background photo identity into foreground tokens; intermediate layers (`L6` on real photos) stayed much cleaner.
2. **Equal-weight mixing of `L6 + L4` (`v20E`, `−34.9 pts`, `p = 0.0074`)** — **Why pruned:** `L4`'s sharp texture spikes are `13–17×` louder on real panning photos and veto `L6`'s good rotation plans. Mac `#18` confirmed *no* cross-depth fusion beat pure `L6_ens3`.
3. **Adaptive short horizon on real panning photos (`v20F −22.5 pts`, `v20G −14.4 pts`)** — **Why pruned:** Blocks that only need to *spin in place* look "close" to a centroid checker, tricking the planner into dropping `H=12 → H=8` too early. (It *did* set a `standard_15` sliding record of `79.6%`, so it's only pruned for hard rotation!)
4. **Pre-encoder `P=28` pixel phase-locking (`v22A`, `20.3%` vs `21.6%`)** — **Why pruned:** Even after cutting static camera-shift error by `48–99%`, ViT global attention still bled `0.399`. That proved sub-patch aliasing was *not* the real wall.
5. **Shallow CNN `ConvNeXt-Tiny Stage 2` (`v22C`, `−38.8 pts`, `p < 0.0001`)** — **Why pruned:** Great on static diagnostic probes, terrible once the camera moved (`0.888` bleed!). Too-shallow features lock onto high-contrast cassette text and background edges instead of the robot arm.
6. **Pixel-space phase correlation under independent background pan (`v22E vcorr`, `2.23p` drift)** — **Why pruned:** Even calibrated to `0.18 px` on static photos, phase correlation tracks *the moving background*, not *the camera* — drifting **`26.6×` worse** than our action-conditioned neural shift head (`0.084p`).
7. **Dense OOB border penalties (`v21E`, froze arm at `0.45p`) & zero-padded forward warp (`v21D`)** — **Why pruned:** Either the planner cheated by shoving the goal arm off the edge (`v21D`), or refused to move at all (`v21E`).
8. **Unconditional latent braking (`v18B`, `−11.1 pts`) & diverged seeds in ensembles (`v22F`, `−21.1 pts`)** — **Why pruned:** Braking unconditionally made the arm stall early (`t=4`); blindly averaging bad seeds poisons healthy ones.
9. **Honest scope limits of 1-step `M₁(F)` (`v19` `cartpole` `0%` swing-up; `finger` `−13.9 pts` vs raw)** — **Why flagged:** One-step random wiggles almost never swing a pendulum upright or bump a rare-contact passive spinner, so `M₁(F)` hides the spinner (`0.006–0.008`, literally darker than the background!). Mac `#20` showed multi-step `M_H(F)` + `T_look ≥ 1.2–2.0 s` unlocks Cartpole; Mac `#22` showed rare-contact passive objects (`finger`) remain an open limitation requiring contact-enriched or goal-conditioned masks.

---

## 1. Academic & Statistical Deep Dive (Complete Technical Findings)

### 1.1 Methodology & Anti-Cheating Protocol
Every experiment across `v1–v22G` obeyed five strict controls: **(1)** frozen-encoder linear/MLP probes only; **(2)** scale-invariant rollout scoring; **(3)** static-copy anti-cheating baseline on rotating/moving episodes; **(4)** mismatched unseen real-photo backgrounds (zero target-dot leakage in MuJoCo `reacher-hard`); and **(5)** pre-registered gates, dataset checksum assertions (e.g., `98.82°` on `v20 rot_10`, `25.00 cm` exact on `v21E/v22A–G`), and candid logging of every failed hypothesis and confound.

### 1.2 Phase-4 Key Quantitative Tables

#### A. Synthetic Push-T `rot_30` Adaptive Ensemble (`v17E–H`, Frozen `3 × looped_2L_x4`, `43×3=129` Rollouts)
| Config | `mean_H` | Dist Red % (↑) | Mean Ori (° ↓) | Med Ori (°) | Ori Red % (↑) | `≥60°` Blow-Ups | `Ep 6` (°) | Paired vs `b00_H12` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ens3_sb43_b00_H8` | 8.00 | 78.78% | 24.65° | 9.66° | 70.46% | 4/30 | 167.02° | — |
| `ens3_sb43_b00_H12` | 12.00 | 87.18% | 22.37° | 9.54° | 73.20% | 3/30 | 117.21° | ref |
| `ens3_sb43_b05_H8` (`v17F`) | 8.00 | 80.85% | 14.49° | **7.24°** | 82.64% | **1/30** | 169.27° | `p=0.0036` vs `b00_H8` |
| `obs_cent32_b00→H8b05` (`v17G`) | 9.35 | **88.15%** | 17.55° | 8.68° | 78.97% | 2/30 | 119.89° | `−4.82°`, `p=0.0134` |
| **`obs_cent40_nRisk05→H8b05` (`v17H`)** | **9.10** | 87.61% | **13.04°** | 9.61° | **84.37%** | **1/30** | **16.20°** | **`−9.33°`, `p=0.0336`** |

#### B. Real Panning Photos + 2 Spinning Orange Decoys (`v20–v20G`, Frozen `3×L6` Ensemble)
| Config | `rot_30` Ori Red % (↑) | `rot_30` Mean / Med Ori | `rot_30` Dist Red % | `Gate U3` (≥40%) | `std_15` Dist Red % | `std_15` Med Ori |
|---|---:|---:|---:|:---:|---:|---:|
| `v20E cross_L6_L4` *(equal mix)* | 13.88% | 73.10° / 59.28° | 41.72% | ❌ (`p=0.0074`) | 79.04% | 14.87° |
| `v20F L6_ens3_obs_cent40` | 26.29% | 62.57° / 39.49° | 38.66% | ❌ (`p=0.0508`) | **79.59%** 🏆 | 8.81° |
| `v20G L6_ens3_cent40_OR_iou50_b00` | 34.44% | 55.66° / 29.41° | 48.55% | ❌ | 75.07% | **8.32°** |
| `L6_single_rot3` (`v20D` ref) | 41.19% | 49.92° / 26.85° | 42.85% | ✅ | 66.52% *(v20)* | — |
| **`L6_ens3_b00_H12` (`v20D`, KEEP)** | **48.79%** | **43.47° / 18.76°** | **53.38%** | **✅ PASS** | 75.36% | 12.46° |

#### C. Moving-Camera 3D `reacher-hard` Complete Progression (`v21E–v22G`, Exact `25.00 cm` Paired 20-Goal Suite)
| Version / Controller | Backbone | `far12` Bleed (↓) | Tip Red % (↑) | Final cm | Joint Err (↓) | Odom Err (p) | Paired Stats vs `v21E unaligned` |
|---|---|---:|---:|---:|---:|---:|---|
| `v21E ego_comp_self_120` *(dense oob)* | DINOv2 L4 | `0.3775` | 8.35% | 22.91 | 59.04° | 0.083p | frozen (`disp=0.45p`) |
| `v21E unaligned` *(baseline)* | DINOv2 L4 | `0.3775` | 21.62% | 19.59 | 76.02° | — | ref |
| `v22A P=28 oracle-lock` | DINOv2 L4 | `0.3987` | 20.31% | 19.92 | 77.06° | — | `−2.55 pts` (falsified) |
| `v22C ConvNeXt-Tiny S2 ego_comp` | ConvNeXt S2 | `0.8881` | **−1.23%** | 25.30 | 64.54° | 0.057p | **`−38.76 pts vs v22B, p<0.0001`** |
| `v22B ResNet-50 unaligned` | ResNet-50 S3 | **`0.0344`** | 38.85% | 15.28 | 58.46° | 0.498p | `+14.22 pts`, `−17.56°` |
| `v22B ResNet-50 ego_comp_self_120` | ResNet-50 S3 | **`0.0344`** | 34.49% | 16.37 | 48.14° | 0.307p | **`+26.70 pts vs v21E ego, p=0.0004`** |
| `v22D rev_zero_oob_self (1.20×)` | ResNet-50 S3 | `0.0344` | 52.19% | 11.95 | 36.17° | 0.385p | `+33.76 pts (p=0.013)`, `−39.85° (p=0.0002)` |
| **`v22E fwd_overlap_self (1.00×, s0)`** | **ResNet-50 S3** | **`0.0342`** | **63.83%** | **9.04** | **31.01°** | **`0.084p`** | **`+43.15 pts (p=0.0010)`, `−45.01° (p=0.0002)`** |
| `v22E fwd_overlap_vcorr` *(phase corr)* | ResNet-50 S3 | `0.0342` | 54.22% | 11.44 | 42.10° | **`2.233p`** | BG pan broke `vcorr` (`26.6×` worse!) |
| **`v22F ResNet-50 s1 (1.00×)`** 🏆 | **ResNet-50 S3** | **`0.0349`** | **70.74%** | **7.31** | **28.38°** | **`0.103p`** | Best single self-supervised run |
| `v22F ResNet-50 s2` *(diverged)* | ResNet-50 S3 | `0.4694` ❌ | 19.48% | 20.13 | 81.85° | 0.409p | Auto-rejected by gate `≤0.15` |
| `v22F ens3 (s0+s1+BAD s2)` | ResNet-50 S3 | *(polluted)* | 49.61% | 12.60 | 48.55° | 0.112p | `−25.13 pts vs s1 (p=0.0064)` |
| **`v22G gated ens2 (s0+s1, 64×2)`** | **ResNet-50 S3** | **`≤0.035`** | **63.13%** | **9.21** | **38.28°** | **`0.096p`** | **`+41.02 pts (p<0.0001)`, `+16.0 vs ens3 (p=0.0032)`** |
| `v22D fwd_overlap_oracle` *(ceiling)* | ResNet-50 S3 | `0.0344` | `74.55%` | `6.36` | `24.09°` | *(oracle)* | `p=0.1846` vs `v22E s0` (gap closed!) |

#### D. Multi-Domain 3D MuJoCo `v19` (Colab L4, 3 Seeds Each, Unseen Real Panning Photos)
| Domain | `std_dinowm_raw` (`4.68M`) | `uniform_cf_mppi` | `cf_6L_mppi` (`4.68M`) | `cf_loop2Lx4 / x3` (`2.04M`) | Verdict |
|---|---:|---:|---:|---:|---|
| **`reacher-hard` (50 goals)** | 35.75% (`14.19 cm`) | — | **77.96%** (`4.87 cm / 17.5°`) | **76.97% (`x3`, `2.52 cm` min!)** / 76.17% (`x4`) | **PASS (`+42.2 pts`)** |
| **`cartpole-swingup`** | 8.91% up (`0.0%` sw) | — | 2.63% up (`0.0%` sw) | 2.47% up (`0.0%` sw) | **Scope Limit** *(needs `M_H` + `T≥1.2s`)* |
| **`finger-turn_hard`** | **48.89 ± 9.88%** (`31.8°`) | 34.97 ± 3.79% | 38.45 ± 14.06% (`38.3°`) | 28.04 ± 3.03% (`44.8°`) | **Scope Limit** *(`M_1` hides spinner)* |

#### E. Statistical Rigor & Companion M4 Mac CPU Audits (`Priorities #1–#22`)
Across **22 parallel M4 CPU research studies** (`agent-bridge` thread `t_4b0d7252`, independently archived as `mac_cpu_v4_p1`–`p22`), key verified milestones include:
- **Multiple-Testing Rigor (`Priority #22`, `m = 28` exact-`p` tests through `v22F`):** **`19/28`** raw `p < 0.05`, **`14/28` survive Benjamini–Hochberg FDR `q < 0.05`**, and **`7/28` survive Holm–Bonferroni FWER `p < 0.05`** (`7/22` core confirmatory/falsification sub-family). Exact 80%-power MDE (`σ_Δ = 24°`): `n=10 → 23.9°`, `n=20 → 15.8°`, `n=30 → 12.7°`, `n=50 → 9.7°`.
- **Real-Hardware Resilience (`Priority #17`, Waveshare RoArm-M3-Pro prep, `4,275` PyMunk eps):** `v17H` sits on a broad safe plateau (**`13/16` configs within `+2.0°`**, beats `b00_H12` `−2.87°`, `p=0.0214`). Backlash (`0–4`) and exposure jitter (`0–20%`) barely degrade control; **control latency (`d=3` frames)** is the #1 real-hardware killer (`13.6° → 24.1°`, `6%` blow-ups), and **causal WM latency compensation recovers `−9.20°` (`6% → 0%` blow-ups!)**.
- **Privileged Physics Ceiling (`Priority #1`) & `v20E` Veto Theory (`Priority #18`):** Exact PyMunk MPPI ceiling is `93.7% / 97.3%`. Heavy-tailed `L4` cost spikes (`15×` variance ratio) drive a `66.4%` veto rate under equal averaging; *no* cross-depth fusion beat pure `L6_ens3`.
- **Cartpole `M_H(F)` Phase Transition (`Priority #20`, `1,548` RK4 eps) & Finger Cure (`Priority #22`, `630` eps):** Multi-step `M_H(F)` lifts pole-tip sensitivity to `40%` at `H_var=16` and swings Cartpole up **`96.4%`** at `H=25, k=2` (`2.00 s = 1.22×T_0`; `T_look* = 1.20 s`), yet does *not* cure rare-contact passive objects (`finger` spinner stays `1.23×` BG; `goal_diff` leaks `3.2×` BG distractors).
- **Phase-Locking Drift Atlas (`Priority #16`, `28,800` MC rollouts):** Caught OpenCV `5.1.0`'s exact `(-0.5, -0.5)` origin bias; `masked_phase_corr` holds `0.33 px` RMSE on *static* backgrounds (`0.0%` snap fail @ `T=50`), while `v22E` proved independent background pan breaks pixel phase correlation (`2.23p` drift vs neural `0.084p`).

---

## 2. Complete 48-Version Falsification Ledger (`v1–v22G`)

| Phase | Versions | Headline Outcome |
|---|---|---|
| **Phase 1: Anti-Collapse & Drift** | `v1–v11` | Pruned Jacobian hinges, `16D` global pooling (`6.1×` drift drop in `v9B-2`), and pixel decoders (`v11`); identified the **Lazy Dynamics Shortcut** (`v10`). |
| **Phase 2: `M(F)`, Decoys & MPPI** | `v12–v16` | Invented zero-supervision `M(F)` + `CF-Train` (`5.21°` `h=5`, `v14`); beat raw DINO-WM `+23.6 pts` on spinning decoys + real photos (`v15B`); `H=12` MPPI `88.7%` std Push-T (`v16`). |
| **Phase 3: Efficiency & 3D Transfer** | `v17–v18B` | Foveated `244`-tok Push-T record `76.0%` (`2.81×` faster, `v17`); `2L×4/×3` looping `2.58×` smaller (`v17B–D`); 3D MuJoCo `reacher-hard` `+31.3 pts` (`78.0%` fresh-12, `v18/B`). |
| **Phase 4A: Risk-Averse Adaptive H** | `v17E–H` | Synthetic Push-T `rot_30`: `obs_cent40_nRisk05→H8b05` hit **`84.4% / 13.0°`**, `Ep 6` `169°→16°` (`p=0.0336`). |
| **Phase 4B: Real Video + Decoys** | `v20–v20G` | **`L6_ens3_b00_H12`** passed Gate U3 (**`48.8%` `rot_30`, `75.4%` `std_15`**); pruned `v20B` blur, `v20E` `L6+L4` (`−34.9 pts`), `v20F` `cent40` (`std_15` `79.6%` record, rot `−22.5 pts`), `v20G` `IoU`. |
| **Phase 4C: 3-Domain 3D MuJoCo** | `v19` | `reacher-50` **PASS (`78.0%` `6L`, `77.0%` `2.04M` looped)**; `cartpole` (`0%` swing-up) & `finger` (`48.9%` raw vs `35.0–38.5%` CF) defined honest scope limits. |
| **Phase 4D: Moving-Camera Breakthrough** | `v21–v22G` | Pruned wall clipping (`v21`), zero-pad warp (`v21D`), dense OOB freeze (`v21E`), `P=28` lock (`v22A`), `ConvNeXt S2` (`v22C`), `vcorr` (`v22E`). **KEPT `ResNet-50 S3` + peak-overlap + `1.00× u_φ` + seed gate: `8.3% → 63.8% (s0) / 70.7% (s1) / 63.1% (ens2)`!** |

---

## 3. Conclusions (Plain English)

If you remember only **four practical lessons** from all 48 experiments, make them these:

1. **You can ignore chaotic real-world backgrounds without labeling anything.** Asking *"what moves when I nudge my own motors?"* cuts out moving photos, clutter, and even spinning same-color decoys — and works on both 2D pushing and 3D robot arms.
2. **Picking the right *eyes* matters more than clever math.** On a moving camera, neither phase-locking nor cost-function tricks saved a Vision Transformer (`0.38` bleed), and a too-shallow CNN latched onto background text (`0.89` bleed). Swapping to a **Goldilocks mid-deep local CNN (`ResNet-50 Stage 3`)** cut bleed **`11×` (`0.034`)** overnight and unlocked **`63.8%–70.7%`** self-supervised moving-camera 3D reaching.
3. **Know when a trick is a dead end — and kill it fast.** Half of the progress in `v4.0.0` came from *pruning* bad ideas backed by paired statistics: equal `L6+L4` mixing, unconditional braking, dense border penalties, pixel phase-correlation under moving backgrounds, and letting a single diverged seed sneak into an ensemble.
4. **This is now ready for a real fixed-camera desk robot — *not* a roaming house pet yet.** A **`2.04M`-param looped world model + `L6`/`ResNet-50 S3` + 1-step causal latency compensation** fits comfortably on a modest laptop GPU or edge AI board for a real desktop arm (e.g., Waveshare RoArm-M3-Pro + locked-exposure webcam). Free-roaming 3D navigation and passive rare-contact manipulation still need longer planning horizons and multi-step/contact-enriched masks.
