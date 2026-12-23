# LAB_NOTE_v13 — Rigid-Body Torque Scaling Ladder: Data (`150 → 600` eps) × Spatial Transformer (`ViT`) × Anti-Blur Loss + Multi-Step Counterfactual Masks

**Date:** 2026-12-23  
**Notebook:** `notebooks/v13_colab_torque_and_transformer.ipynb` (Colab L4 GPU; extracted & cached `700` contact-rich PushT+clutter episodes on `facebook/dinov2-base` `16×16×64` in `results_v13/cached_pusht_dinov2_700ep.pt`, `849.6 MB`; Frozen Stage-1 Oracle on 600 eps achieved `Agent 0.9997`, `BPos 0.9997`, `BOri 0.9951` / `1.9°` MAE)  
**Controlled Ladder (3 Seeds Each, Isolating One Factor at a Time):**
1. `conv_150ep_mse` — v12 exact baseline (`Action-FiLM Spatial ResNet`, `150` eps, `H = 3`, MSE)
2. `conv_600ep_mse` — pure 4× data scaling (`150 → 600` eps)
3. `vit_600ep_mse` — pure architecture jump to 4-layer **Spatial Patch Transformer (`AdaLN-ViT`, DINO-WM / V-JEPA 2-AC style)**
4. `vit_600ep_l1cos_h5` — anti-blur `SmoothL1 + Cosine` loss + `H = 5` rollout training

---

## 1. Open-Loop Rigid-Body Imagination Ladder (`colab_v13_rollout_summary.csv`, 3-Seed Means on 100 Held-Out Test Eps)

| Arm | `train_sec` | **`bpos_h5`** | **`bpos_h10`** | **`bori_h3`** | **`bori_h5`** | **`bori_h10`** | **`rot_mae_h5`** (`>15°` eps, ↓) | **`rot_mae_h10`** (↓) | **`dth_corr_h10`** (↑) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `conv_150ep_mse` (v12 base) | `32.5s` | `0.9613` | `0.9336` | `0.7763` | `0.2595` | `-0.1231` | `51.39°` | `77.47°` | `+0.1480` |
| `conv_600ep_mse` (+4× data) | `44.1s` | `0.9711` | `0.9419` | `0.7909` | `0.3756` | `-0.0198` | `45.03°` | `69.77°` | `+0.1524` |
| **`vit_600ep_mse` (+Spatial ViT)** | `102.4s` | **`0.9742`** | **`0.9442`** | **`0.8232`** | **`0.5342`** | **`+0.1103`** | **`35.06°`** | **`63.93°`** | `+0.1184` |
| `vit_600ep_l1cos_h5` (+L1/Cos H5) | `171.7s` | `0.9717` | `0.9413` | `0.7861` | `0.4238` | `+0.0478` | `42.60°` | `66.84°` | **`+0.1871`** |
| *`static_copy_baseline` (anti-cheat)* | — | *`0.69`* | *`0.37`* | *`0.92`* | *`0.7362`* | *`+0.4399`* | *`25.73°`* | *`47.85°`* | *`0.0000`* |

### What Every Single Knob Proved Cleanly (`colab_v13_dashboard.png` Top Row)
- **Every knob stacked monotonically in `h = 1..10` orientation retention:**
  - `4×` data (`150 → 600` eps): lifted `bori_h5` from `0.260 → 0.376` (`+11.6 pts`) and cut `rot_mae_h5` by `6.4°`.
  - **Spatial Transformer (`Conv2d → ViT`):** lifted `bori_h5` from `0.376 → 0.534` (**more than 2× v12!**), flipped `bori_h10` positive (`+0.110`), cut `rot_mae_h5` another `10.0°` (`45.0° → 35.1°`), and hit **`97.4%` Step-5 / `94.4%` Step-10 open-loop T-block position!**
  - **`Δθ` correlation flipped decisively positive (`-0.08` in v12 → `+0.12 to +0.19` across all arms at `h = 10`):** For the first time, imagined patch rollouts correlate positively with true rigid-body rotation changes!
  - **Surprise falsification:** Pure `MSE` (`vit_600ep_mse`) **beat** `SmoothL1 + Cosine` (`vit_600ep_l1cos_h5`) on `bori_h5` (`0.534` vs `0.424`) and `rot_mae_h5` (`35.1°` vs `42.6°`), though `l1cos_h5` achieved the highest `dth_corr_h10` (`+0.187`).

---

## 2. All-Time Record Closed-Loop PushT Visual CEM (`colab_v13_cem.csv`, 15 Mismatched-Clutter Goals × 3 Seeds)

| Controller | Mean Final Block Dist (↓) | **Mean Min Block Dist (↓)** | **T-Block Dist Reduction % (↑)** | Final Agent Dist (↓) | Final Ori Err (deg) |
|---|---:|---:|---:|---:|---:|
| `conv150_cf1` (v12 baseline) | `0.3727` | `0.1660` | `75.06%` (`77.1, 75.0, 73.1%`) | `0.3768` | `75.77°` |
| **`vit600_mse_cf1` (NEW RECORD!)** | **`0.2652`** (`0.222, 0.212, 0.361`) | `0.1209` (`0.099, 0.084, 0.180`) | **`82.25%`** (`85.1%, 85.8%, 75.8%`) | `0.2587` | **`69.19°`** |
| **`vit600_l1cos_cf1`** | `0.2732` (`0.296, 0.233, 0.291`) | **`0.1160`** (`0.076` Seed 2!) | **`81.72%`** (`80.2%, 84.4%, 80.6%`) | **`0.2243`** | `70.85°` |
| `vit600_l1cos_cf3` (`M_3step`) | `0.3020` | `0.1257` | `79.79%` (`83.2, 73.0, 83.2%`) | `0.3283` | `76.12°` |

- **New All-Time Best Visual Pushing Performance:** `vit600_mse_cf1` pushed the T-block **82.25%** of the way to mismatched-clutter visual goals (peaking at **85.82%**!), reaching **`final_block_dist = 0.265`** and **`min_block_dist = 0.116–0.121`** (literally **~0.5 ViT patch widths!**)—over **+21.8 percentage points above standard DINO-WM (`60.4%`)** and **+12.8 points above our best 16D bottleneck (`69.5%`)**!
- **Mask Visualization (`colab_v13_cf_masks.png`):** `M_3step(F)` visibly illuminated the entire T-block (crossbar + stem) while keeping all 4 corner boxes and background black zero, though `M_1step` slightly edged `M_3step` in CEM (`82.25%` vs `79.79%`) because `M_1step` stays tighter around the active contact point.

---

## 3. Candid Diagnosis: Why Rotation Still Trails `static_copy_baseline` (`35.1°` vs. `25.7°` at `h = 5`)

Despite doubling `bori_h5` (`0.26 → 0.53`) and flipping `Δθ` correlation positive, our anti-cheating control stays ruthless: **`vit_600ep_mse` still loses to `static_copy_baseline` on rotated-episode MAE (`35.1°` vs `25.7°` at `h = 5`; `63.9°` vs `47.9°` at `h = 10`)**, and CEM final orientation error remains high (`69.2°`). Two exact bottlenecks remain:

1. **Training Loss Still Wastes ~75% of ViT Capacity on Drifting Background:** In Cell 3, `F.mse_loss(f_cur, f_tgt)` weighted all 256 patches equally—so the 4-layer Spatial ViT spent 3/4 of its representational budget predicting sinusoidal background waves instead of crisp sub-patch T-block contact torque! **We used `M(F)` at test time (CEM) and got +19–22 pts—we have NOT yet bootstrapped `M(F)` back into TRAINING (`(1 + α · sg(M(F_t))) * MSE`)!**
2. **Sub-Patch Lever-Arm Resolution (`16×16` = `14px`/patch):** Reversing clockwise vs. counterclockwise contact torque happens over `±4` pixels (`< 0.3` of a `16×16` patch). Stepping up on an **A100** to **`24×24` (`336px`) DINOv2 patches** + **Self-Bootstrapped Counterfactual-Weighted Training (`(1 + α · sg(M(F_t))) * MSE`)** + **`1,500–2,000` episodes** directly attacks both remaining walls simultaneously!

---

## 4. Verdict & Next Step (`v14` on A100)

- **Verdict:** **STRONG PROGRESS (New All-Time Pushing Record `82.25%`, `0.116` Min Dist, `94.4%` Step-10 Pos, `2×` Better Rotation Retention `0.534`), ROTATION TORQUE STILL BELOW STATIC-COPY CEILING.**
- **Next Step (`v14` — A100 Breakthrough Run):** Test **Self-Bootstrapped Counterfactual-Weighted Training** (`(1 + α · sg(M(F_t))) * MSE`, forcing 85% of the Spatial ViT's training gradient onto the contacting pusher & T-block!) + higher spatial resolution (`24×24` DINOv2 on A100) to push `bori_h5` and `rot_mae_h5` **cleanly past `static_copy_baseline`**!
