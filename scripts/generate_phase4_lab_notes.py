"""Generate candid, CSV-grounded LAB_NOTE_v*.md files for all 24 Phase-4 folders (v17e..v22g)."""

from pathlib import Path
import pandas as pd


def write_note(folder: str, filename: str, title: str, verdict: str, body: str):
    p = Path(folder) / filename
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# {title}\n\n**Verdict:** {verdict}\n\n{body.strip()}\n", encoding="utf-8")
    print(f"Wrote {p}")


def df_md(path: str, max_rows: int = 12) -> str:
    p = Path(path)
    if not p.exists():
        return f"*(Missing `{path}`)*"
    df = pd.read_csv(p)
    if len(df) > max_rows:
        df = df.head(max_rows)
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    write_note("results_v17e", "LAB_NOTE_v17e.md", "v17E — Risk-Averse Same-Budget Ensemble MPPI (Push-T rot_10)", "KEEP (Motivated v17F rot_30)", """
Isolated `beta_risk` vs horizon `H` on frozen `3 x v17b_looped_2L_x4` (`5.01M` total, `43x3=129` rollouts). `ens3_sb43_b05_H8` (`72.45% / 22.24°`, median `4.63°`) beat `b00_H8` (`57.50% / 34.31°`, `+14.95 pts`) and matched `b00_H12` (`71.53% / 22.98°`) at `1.47x` faster runtime. Raw unnormalized `beta_risk` at `H=12` over-penalized contact disagreement.
""")
    write_note("results_v17f", "LAB_NOTE_v17f.md", "v17F — Paired rot_30 Statistical Lock for Risk-Averse Ensemble", "STATISTICALLY LOCKED WIN (p = 0.0036)", f"""
Expanded `v17E` to `rot_30` (`rot_10` `rng=9090` + `20` fresh `rng=19090`). `ens3_sb43_b05_H8` hit **`82.64% / 14.49°`** (`1/30` blow-ups, `Ep 6` only) vs `b00_H8` (`-10.16°`, `95% CI [-20.99°, -1.17°]`, **`p = 0.0036`**, `19/30` wins) and beat `b00_H12` (`73.20% / 22.37°`, `3/30` blow-ups). On `rot_20_fresh`, `b05_H8` hit **`87.49% / 10.61°` (`0/20` blow-ups)**.

{df_md("results_v17f/local_v17f_rot30_summary.csv", 15)}
""")
    write_note("results_v17g", "LAB_NOTE_v17g.md", "v17G — Zero-GT Observable Adaptive Horizon (obs_cent32) & nRisk05 on rot_30", "KEEP (Improved Dist & p=0.0134 vs H=12)", f"""
Tested Mac Priority #14's zero-GT-physics `obs_cent_H12b00_to_H8b05` (`thresh=3.2p`, `mean_H=9.35`) and Priority #10's `ens3_sb43_nRisk05_H12`. `obs_cent32` locked a win over `b00_H12` (`-4.82°`, `p = 0.0134`, `22-7`), won #1 block distance (`88.15%`), and fixed `H=12` raw risk collapse (`77.32% / 18.92°`), though `Ep 6` remained `115-120°`.

{df_md("results_v17g/local_v17g_rot30_summary.csv", 10)}
""")
    write_note("results_v17h", "LAB_NOTE_v17h.md", "v17H — Tuned Adaptive Horizon (obs_cent40 + nRisk05 Far -> b05_H8 Near)", "ALL-TIME SYNTHETIC PUSH-T RECORD (p = 0.0336)", f"""
Combined `thresh=4.0p` with normalized risk at `H=12` far -> `b05_H8` near/mid (`mean_H=9.10`, zero GT physics).
- **`rot_10 = 84.32% / 12.66°` (`0/10` blow-ups; `Ep 6` crushed `169.3° -> 16.20°`!)**
- **`rot_30 = 84.37% / 13.04°` (`p90=18.75°`, `87.61%` dist)** — paired vs `b00_H12`: **`-9.33° [-20.65°, -0.52°]`, `p = 0.0336`**, `20-10`.

{df_md("results_v17h/local_v17h_rot30_paired_stats.csv")}
""")
    write_note("results_v19", "LAB_NOTE_v19.md", "v19 — Overnight 3-Domain 3D MuJoCo Suite (Unseen Real Panning Photos, 3 Seeds)", "MIXED / DEFINING SCOPE LAW (Reacher-50 PASS; Cartpole & Finger Limits)", f"""
Tested the exact `v18` zero-supervision recipe across three distinct 3D `dm_control` domains on unseen panning photos (3 seeds each, Colab L4):
- **`reacher-hard` (50 unseen goals):** **PASS** (`cf_6L` **`77.96% / 4.87 cm / 17.50°`**, `cf_loop2Lx3` **`2.04M` `76.97% / 2.52 cm min`**, `cf_loop2Lx4` `76.17%` vs raw `35.75% / 14.19 cm` -> **`+42.21 pts`**).
- **`cartpole-swingup`:** **SCOPE LIMIT (`0.0%` swing-up).** Strong open-loop (`pole_r2_h5 = 0.904-0.908`, `bg_to_ctrl = 0.062-0.067`) yet short-horizon pixel MPPI parks at bottom (`raw=8.91%`, `cf_6L=2.63%`, `loop2Lx4=2.47%` upright). Mac #20 proved multi-step `M_H(F)` + `T_look >= 1.20-2.00 s` cures it.
- **`finger-turn_hard`:** **SCOPE LIMIT (Passive-object blind spot).** 1-step `M_1(F)` isolates the finger (`0.46`) while erasing the rare-contact passive spinner (`0.006-0.008 < BG!`). `std_dinowm_raw` (**`48.89 ± 9.88%`**) beat `cf_6L` (`38.45 ± 14.06%`), `uniform_cf` (`34.97 ± 3.79%`, `-13.92 pts`), and `cf_loop2Lx4` (`28.04 ± 3.03%`).

### reacher-hard (50 goals)
{df_md("results_v19/reacher50/colab_v19_reacher50_mppi.csv", 12)}

### cartpole-swingup
{df_md("results_v19/cartpole/colab_v19_cartpole_mppi.csv", 10)}

### finger-turn_hard
{df_md("results_v19/finger/colab_v19_finger_mppi.csv", 12)}
""")
    write_note("results_v20", "LAB_NOTE_v20.md", "v20 — Push-T Real Panning Photos + 2 Spinning Orange Decoys (Colab L4, 3 Seeds)", "PARTIAL (U1 PASS, std_15 +22.6 pts; Single-Seed U3 FAIL)", f"""
Tested frozen `DINOv2` `L4` vs `L6` (`w_floor=1.0`, `6L` & looped) on real panning photos + 2 spinning same-color orange decoys.
- Gate U1 `12/12 PASS` (`decoy [0.125, 0.145]`, `bg [0.030, 0.033]`).
- `standard_15`: `L4_6L` **`79.59%`** vs `L6_6L` `66.52%` vs raw `57.04%`.
- `rotation_stress_10`: single models failed `<40%` (`L6_6L` `33.44%`, `L4_6L` `14.64%`).

{df_md("results_v20/colab_v20_mppi.csv", 12)}
""")
    write_note("results_v20b", "LAB_NOTE_v20b.md", "v20B — L4 Blur-Early/Sharp-Late Zero-Retrain Fix (Mac #12)", "PRUNED (Modest +5.1 pts, Still < L6)", f"""
Applied Mac Priority #12's `sigma=0.85, t_switch=8` smoothing to frozen `v20_L4_6L`. Lifted `L4` from `14.64 ± 10.78%` to `19.77 ± 3.05%` (`3.5x` tighter SD) — still far behind `L6_6L` (`33.44%`).
""")
    write_note("results_v20c", "LAB_NOTE_v20c.md", "v20C — Same-Budget Risk-Averse Ensemble MPPI on Real Photos + 2 Decoys (rot_10)", "KEEP (Flipped Gate U3 to PASS: 44.06%)", f"""
`L6_ens3_b00_H12` (`43x3=129` rollouts) flipped Gate U3 (`>=40%`) to **PASS: `44.06% / 55.28°`, `56.75%` dist** vs `L6_b05_H8` `34.93%`, `L6_b00_H8` `32.56%`, `L4_ens3_H12` `31.22%`, `L4_b05_H8` `12.56%`.
""")
    write_note("results_v20d", "LAB_NOTE_v20d.md", "v20D — Real-Video L6 Ensemble Validation (rot_30 Paired + standard_15)", "KEEP (Production Default for Real Video)", f"""
Validated `L6_ens3_b00_H12` across paired `rot_30` (`rot_10` + `20` fresh `rng=20262091`) + `standard_15`:
- **`rot_30_all`: `48.79% / 43.47°` (`18.76°` med, `53.3% <=20°`, `53.38%` dist — Gate U3 PASS)** vs `L6_single_rot3` `41.19% / 49.92°`.
- **`standard_15`: `75.36%` dist (`32.84°` mean / `12.46°` med)**, up `+8.84 pts` over single `L6`.

{df_md("results_v20d/local_v20d_summary.csv", 12)}
""")
    write_note("results_v20e", "LAB_NOTE_v20e.md", "v20E — Equal-Weight Cross-Depth L6+L4 Consensus (rot_30 + std_15)", "PRUNED / FALSIFIED (p = 0.0074 Regression)", f"""
Mixing 50% L4 + 50% L6 poisoned real-video rotation: `rot_30_all` collapsed **`48.79% -> 13.88%`** (`+29.63°`, **`p = 0.0074`**, `8/30` wins; dist `-18.26 pts`, `p = 0.0056`). Mac #18 proved no cross-depth fusion rule beats pure `L6_ens3` under heavy-tailed L4 background spikes.

{df_md("results_v20e/local_v20e_summary.csv", 12)}
""")
    write_note("results_v20f", "LAB_NOTE_v20f.md", "v20F — Real-Video Transfer of v17H obs_cent40 Adaptive Horizon", "PRUNED FOR ROTATION (New std_15 Record 79.59%)", f"""
Set a new real-video **`standard_15` record (`79.59%` dist, `24.55°` mean / `8.81°` med ori)**, yet regressed `rot_30_all` from `48.79% -> 26.29%` (`+19.10°`, `p = 0.0508`; dist `-22.10 pts`, `p = 0.0020`). Root cause: centroid-only `d_cent<=4.0p` drops `H` prematurely on rotated-in-place blocks AND `nRisk05` hurt real-video `L6`.

{df_md("results_v20f/local_v20f_summary.csv", 12)}
""")
    write_note("results_v20g", "LAB_NOTE_v20g.md", "v20G — Real-Video Mac #21 Fix (obs_cent40 OR mask_IoU<0.50, b00 @ H=12)", "PRUNED VS H=12 (Rescued +8.15 pts vs v20F)", f"""
Removing `nRisk05` and adding `mask_IoU < 0.50` rescued `rot_30_all` from `26.29% -> 34.44%` (`rot_10` passed Gate U3 at `43.01%`, `standard_15` `75.07% / 8.32°` med), yet still trailed fixed **`L6_ens3_b00_H12` (`48.79% / 53.38%`)**. Locks `L6_ens3_b00_H12` as the real-video default.

{df_md("results_v20g/local_v20g_summary.csv", 12)}
""")
    write_note("results_v21", "LAB_NOTE_v21.md", "v21 — Initial Moving-Camera reacher-hard (Colab L4)", "CONFOUNDED (Center-Crop & 51.5% Wall Clipping)", """
Initial moving-camera test yielded `29.38%` vs `29.13%` (confounded by center-crop baseline and `51.5%` camera wall clipping, caught by Mac Priority #5). Replaced cleanly by `v21C`.
""")
    write_note("results_v21b", "LAB_NOTE_v21b.md", "v21B — Ego-Factorized Spatial ViT Prototype (Local RTX)", "INTERMEDIATE PROTOTYPE (Superseded by v21C)", """
Built `EgoFactorizedSpatialViTWM2Frame` (separating camera translation `u_phi(a)` from local arm dynamics) and established 3-way mask bleed diagnostics. Superseded by non-clipping `v21C`.
""")
    write_note("results_v21c", "LAB_NOTE_v21c.md", "v21C — Clean Non-Clipping Moving-Camera Reacher (RSZ=560, PAD=224, gain=12px)", "DIAGNOSTIC PASS (Broke Confound; Exposed 0.3775 Floor)", """
Eliminated wall-clipping confound (`ego_L4_cf`: `27.31% / 68.29°` vs `raw` `17.20%`, `crop` `12.14%`), yet exposed a stubborn `bg_to_ctrl_far12 = 0.3775` moving-camera mask bleed floor under frozen DINOv2 L4.
""")
    write_note("results_v21d", "LAB_NOTE_v21d.md", "v21D — Zero-Padded Forward Goal Warp Check (25.00 cm Suite)", "PRUNED / FALSIFIED (Border-Push Reward Hack)", """
Zero-padded forward goal warping allowed MPPI to score falsely low error by pushing the goal arm off the frame border (`11.08%` oracle, `16.63%` self_120).
""")
    write_note("results_v21e", "LAB_NOTE_v21e.md", "v21E — Dense OOB Penalty on Real DINOv2 0.38-Bleed Masks (25.00 cm Suite)", "PRUNED / FALSIFIED (Arm Freeze: 2.97p -> 0.45p)", f"""
Mac #9's `ego_comp_centroid_plus_l1` (`c_oob=2.0`) froze the arm+camera on real DINOv2 `0.38`-bleed masks: `unaligned` **`21.62% / 76.02°` (`2.97p`)** vs `self_120` **`8.35% / 59.04°` (`0.45p`)** vs `oracle` **`5.64% / 61.15°` (`0.45p`)**.

{df_md("results_v21e/local_v21e_mppi.csv")}
""")
    write_note("results_v22a", "LAB_NOTE_v22a.md", "v22A — Pre-Encoder P=28px Sub-Patch Phase-Locking Before DINOv2 L4", "PRUNED / FALSIFIED (Eliminated Aliasing, NOT Bleed Floor)", f"""
Pre-encoder `P=28` shifting cut static-frame DINOv2 shift MSE by **`99.1%`** at `(12,-8)px` and **`47.6%`** at `(20,-16)px`, yet failed to break the bleed floor (`0.378 -> 0.399`) or improve MPPI (`20.31%` oracle / `15.21%` self vs `21.62%` `v21E`). Proved the wall was ViT global self-attention, NOT sub-patch aliasing.

{df_md("results_v22a/local_v22a_mppi.csv")}
""")
    write_note("results_v22b", "LAB_NOTE_v22b.md", "v22B — Strictly-Local ResNet-50 S3 vs ViT DINOv2 L4 (Moving-Camera reacher-hard)", "BREAKTHROUGH (11x Cleaner Mask, +26.7 pts p = 0.0004)", f"""
Replacing ViT global self-attention (`DINOv2 L4`) with strictly-local **`microsoft/resnet-50` Stage 3** shattered the moving-camera bleed floor **11x** (`0.3775 -> 0.0344`, zero phase-locking!), jumped `unaligned` **`21.62% -> 38.85%`**, and beat `v21E ego_comp` by **`+26.70 pts` (`p = 0.0004`) / `-10.91°` (`p = 0.0482`)**!

{df_md("results_v22b/local_v22b_mppi.csv")}
""")
    write_note("results_v22c", "LAB_NOTE_v22c.md", "v22C — ConvNeXt-Tiny Stage 2 on Moving-Camera reacher-hard", "PRUNED / FALSIFIED (Goldilocks Law Locked, p < 0.0001)", f"""
Despite winning Stage-1 static edge/shift probes, shallow `ConvNeXt-Tiny S2` latched onto background edges under motion (`bg_to_ctrl_far12 = 0.8881`), collapsing to `11.77%` unaligned and `-1.23%` ego_comp (**`-38.76 pts`, `p < 0.0001` vs ResNet-50 S3**). Locked the **Goldilocks Law**: `ConvNeXt S2` (too shallow) vs **`ResNet-50 S3` (semantic + local)** vs `DINOv2 L4` (too global).

{df_md("results_v22c/local_v22c_mppi.csv")}
""")
    write_note("results_v22d", "LAB_NOTE_v22d.md", "v22D — Zero-Retraining Mac #19 Peak-Overlap Unlock on Frozen v22B ResNet-50 S3", "BREAKTHROUGH (74.55% Oracle, 52.19% Self p = 0.0002 Joint)", f"""
Replaced dense `c_oob=2.0` with `peak_thr=0.25` + mild hinge `0.50*relu(0.30-vis_ratio)` at `H=12` (still carrying stale `1.20x` odom scale):
- `rev_zero_oob_self`: **`52.19% / 36.17°`** (`+33.76 pts`, `-39.85°`, `p = 0.0002` vs `v21E`).
- `fwd_overlap_oracle`: **`74.55% / 24.09° / 6.36 cm`** (`+38.56 pts`, `p < 0.0001` vs `v22B unaligned`).

{df_md("results_v22d/local_v22d_mppi.csv")}
""")
    write_note("results_v22e", "LAB_NOTE_v22e.md", "v22E — Exact 1.00x Odometry Fix & Causal Masked Phase-Corr Shootout", "FLAGSHIP MOVING-CAM WIN (63.83% Self, 0.084p Drift, p = 0.0010)", f"""
Caught & removed the stale `1.20x` DINOv2 multiplier (`ResNet-50` learned exact `1.00x`: `0.425/0.412` vs `0.4286` GT!). Odometry drift dropped **6.0x** (`0.503p -> 0.084p = 2.35 px`), lifting zero-oracle moving-cam `fwd_overlap_self_100` to **`63.83% / 31.01° / 9.04 cm`** (vs `v21E`: **`+43.15 pts p=0.0010`, `-45.01° p=0.0002`**; vs oracle: `p=0.1846` indistinguishable!). Under independent BG pan, `masked_phase_corr` drifted **`2.233p`** (`26.6x` worse than `1.00x u_phi(a)`).

{df_md("results_v22e/local_v22e_mppi.csv")}
""")
    write_note("results_v22f", "LAB_NOTE_v22f.md", "v22F — 3-Seed ResNet-50 S3 Validation & Diverged-Seed Diagnosis", "SINGLE-SEED RECORD 70.74% (Seed 2 Diverged -> Gating Rule)", f"""
- `seed 0` (`mse=0.1604`, `far12=0.0342`): **`63.83% / 31.01° / 9.04 cm`**
- `seed 1` (`mse=0.1609`, `far12=0.0349`): **`70.74% / 28.38° / 7.31 cm`** (NEW MOVING-CAM RECORD!)
- `seed 2` (`mse=0.2238`, `far12=0.4694`): `19.48% / 81.85°` (diverged ep 20->30, poisoned `ens3` to `49.61%`).
Established pure unsupervised seed gate **`bg_to_ctrl_far12 <= 0.15`**.

{df_md("results_v22f/local_v22f_mppi.csv")}
""")
    write_note("results_v22g", "LAB_NOTE_v22g.md", "v22G — Auto-Gated Healthy-Seed Ensemble ens2(s0+s1)", "KEEP (Rescued +15.98 pts p=0.0032 Over Polluted ens3)", f"""
Live unsupervised gate `bg_to_ctrl_far12 <= 0.15` accepted `[0, 1]` and rejected `seed 2` before MPPI. Same-budget `ens2` (`64x2=128`) hit **`63.13% / 9.21 cm / 38.28° / 0.096p`**, rescuing **`+15.98 pts (p=0.0032)` / `-10.27° (p=0.0096)`** over polluted `ens3` (`49.61%`) and beating `v21E` by **`+41.02 pts (p<0.0001)`**.

{df_md("results_v22g/local_v22g_mppi.csv")}
""")


if __name__ == "__main__":
    main()
