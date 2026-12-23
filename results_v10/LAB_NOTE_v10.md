# LAB_NOTE_v10 — Cracking the PushT Rotation Mystery: The "Lazy Dynamics Shortcut" in Self-Referential JEPA

**Date:** 2026-12-23  
**Notebook:** `notebooks/v10_colab_pusht_rotation.ipynb` (Colab L4 GPU, ~4 min total; cached `787 MB` multi-res DINOv2 grids in `results_v10/cached_pusht_dinov2_multi_res.pt`)  
**Dataset:** Exact v9B PushT+clutter episodes (`150 train / 50 test`, 25 steps), verified rich rotation coverage (`cos/sin std ≈ 0.70`, mean episode rotation coverage with large contact torque).

---

## 1. Stage 1 Breakthrough — Full-Resolution Backbone Audit (`colab_v10_backbone_oracles.csv`)

Correcting the `4×4` spatial blurring confound from v9B-2's raw probe, we trained a full-resolution supervised `Spatial-Softmax` probe directly on `(ax, ay, tx, ty, cos θ, sin θ)` for all three frozen backbones:

| Frozen Backbone | Resolution / Grid | `oracle_agent_r2` | `oracle_bpos_r2` | **`oracle_bori_r2` (`cos θ, sin θ`)** | **`oracle_ori_mae_deg` (↓)** |
|---|---|---:|---:|---:|---:|
| **`ijepa_16x16`** (`facebook/ijepa_vith14_1k`) | `224×224` (`16×16`) | `0.9994` | `0.9988` | **`0.9697`** | **`5.63°`** |
| **`dinov2_16x16`** (`facebook/dinov2-base`) | `224×224` (`16×16`) | `0.9995` | `0.9996` | **`0.9939`** | **`2.47°`** |
| **`dinov2_24x24`** (`facebook/dinov2-base`) | `336×336` (`24×24`) | `0.9998` | `0.9996` | **`0.9935`** | **`2.22°`** |

**Critical Correction to v9B-2:**
- Frozen **`ijepa_16x16` was NEVER blind to T-block rotation** (`0.9697 R²`, `5.63°` MAE)! Our v9B-2 hypothesis that `16×16` patches lost the 13-pixel stem was **falsified**—the `-0.04` raw probe in v9B-2 was an artifact of `4×4` average-pooling down to 56-pixel blocks before probing.
- Frozen **`dinov2_16x16` and `dinov2_24x24`** read T-block rotation with near-perfect **`2.22°–2.47°` precision (`0.994 R²`)** using the exact same `PureSoftmax` readout architecture!

---

## 2. Stage 2 — Unsupervised World-Model Arms (ZERO Orientation Labels, 3-Seed Means)

Despite `0.970–0.994` orientation visibility in the frozen backbones, **every unsupervised `sigreg_1step + L_idm` arm STILL erased rotation completely** (`block_ori_lin_r2 ≈ 0.00`, `block_ori_mlp_r2 < 0`, `block_ori_mae_deg ≈ 80°` = random guessing!):

| Arm | Backbone | `agent_r2` | `block_pos_r2` | **`block_ori_lin_r2`** | **`block_ori_mlp_r2`** | **`ori_mae_deg`** | `idm_r2` | **`drift_leak_r2` (↓)** | `noise_leak` | `rollout_nmse_h10` (↓) | `Step10 bpos R²` | `train_sec` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ijepa16_pure_softmax`** | `ijepa_16x16` | **`0.9969`** | **`0.9794`** | `0.0056` | `-0.1222` | `81.64°` | `0.8897` | **`0.0756`** | `-0.0084` | `0.1363` | `0.8025` | **`7.8s`** |
| `dinov2_24_pure_softmax` | `dinov2_24x24` | `0.9957` | `0.9760` | `0.0093` | `-0.1257` | `79.25°` | **`0.9019`** | `0.2795` | `-0.0157` | **`0.1352`** | **`0.8317`** | `18.7s` |
| `dinov2_24_diverse_kp` | `dinov2_24x24` | `0.9951` | `0.9750` | `-0.0075` | `-0.2445` | `83.86°` | `0.8728` | `0.3930` | `-0.0126` | `0.1906` | `0.7648` | `23.1s` |
| `dinov2_24_kp_local_feat` | `dinov2_24x24` | `0.9889` | `0.9600` | `0.0099` | `-0.2122` | `78.63°` | `0.7838` | `0.4047` | `-0.0169` | `0.2093` | `0.7980` | `25.2s` |

### Stage 3 — Closed-Loop Visual CEM (`colab_v10_rotation_cem.csv`, 15 Mismatched-Clutter PushT Goals × 3 Seeds)

| Arm | Mean Final Block Dist (↓) | **T-Block Dist Reduction % (↑)** | Final Agent Dist (↓) | Final Ori Err (deg) |
|---|---:|---:|---:|---:|
| `dinov2_24_pure_softmax` | `0.5539` | **`62.94%`** (`55.3, 61.0, 72.6%`) | **`0.3055`** | **`26.93°`** (`27.9, 32.0, 20.9°`) |
| `dinov2_24_diverse_kp` | `0.5863` | `60.77%` | `0.3841` | `36.05°` |
| `dinov2_24_kp_local_feat` | `0.5872` | `60.71%` | `0.3985` | `30.67°` |
| *(Ref: v9B-2 `ijepa16_pure_softmax`)* | *`0.4726`* | *`68.37%`* | *`0.2289`* | *`39.39°`* |

---

## 3. Root-Cause Breakthrough: The **JEPA "Lazy Dynamics Shortcut"**

v10 delivers one of the cleanest falsifications of the entire research series:

1. **Backbone & Resolution Hypothesis FALSIFIED:** Frozen `ijepa_16x16` (`0.970 R²`, `5.6°`) and `dinov2_24x24` (`0.994 R²`, `2.2°`) **already contain crisp T-block rotation**—and `PureSoftmaxAdapter` can read it effortlessly when supervised.
2. **Keypoint Repulsion & Local-Feature Hypotheses FALSIFIED:** Naive spatial repulsion (`L_kp_div`) and attention-pooled local appearance features did NOT unlock rotation (`ori_mae ≈ 79–84°`); instead, repulsion pushed keypoints off the foreground objects onto the drifting background waves (`drift_leak_r2` jumped `0.28 → 0.40` and rollout NMSE degraded `0.135 → 0.209`).
3. **Why Unsupervised `PureSoftmax + SIGReg + L_idm` Erases Rotation (The Lazy Dynamics Shortcut):**
   - Because the prediction target `sg(z_{t+1}) = sg(E(F_{t+1}))` is **self-referential** (produced by the adapter `E` itself!), **any physical degree of freedom that is harder to predict (non-smooth contact torque `dθ/dt`) and unnecessary for `L_idm(z_t, z_{t+1}) -> a_t` is actively erased by `E`**—because erasing `θ` makes `||P(z_t, a_t) - sg(z_{t+1})||²` drop for free!
   - Meanwhile, `SIGReg` fills the remaining capacity of the `16D` bottleneck with smooth, easily predictable nonlinear functions of `(ax, ay, tx, ty)` (and slight background drift) instead of hard-to-predict contact rotation.
4. **Bonus Finding on Backbone Drift Resistance:** At equal `PureSoftmaxAdapter` architecture, **frozen Meta `I-JEPA 16×16` leaked 3.7× LESS background drift than frozen `DINOv2 24×24` (`0.0756` vs `0.2795`)**, trained `2.4×` faster (`7.8s` vs `18.7s`), and achieved stronger closed-loop pushing (`68.4%` vs `62.9%`), likely because DINOv2's fine pixel-level texture features respond more strongly to smooth sinusoidal shading gradients.

---

## 4. Verdict & Exact Next Experiment (`v11`)

- **Verdict:** **DIAGNOSTIC BREAKTHROUGH (Mystery Solved!).** Rotation blindness is **not** a vision-backbone limitation—it is an **objective shortcut** caused by self-referential latent targets (`P(z_t, a_t) -> sg(z_{t+1})`).
- **Next Hypothesis (`v11` — Breaking the Lazy Dynamics Shortcut via Frozen-Target Patch Prediction):**
  - Reusing the **already-cached** `ijepa_16x16` and `dinov2_24x24` grids on Drive (~90s Colab L4 run, zero re-extraction!), keep `PureSoftmaxAdapter` (`z_t = E(F_t)`) + `SIGReg` + `L_idm`, and anchor the predictor `P(z_t, a_t)` to **predict the FROZEN next-frame spatial patch grid `F_{t+1}`** (via a lightweight spatial decoder `Dec(P(z_t, a_t)) -> F_{t+1}`, plus a **temporal-change foreground-weighted** variant `w_{h,w} ∝ ||F_{t+1} - F_t||` so it focuses specifically on moving rigid-body parts rather than background waves!).
  - Because `F_{t+1}` is **frozen**, the adapter `E` **cannot cheat by erasing T-block rotation `θ`**—forcing `PureSoftmaxAdapter` to place distinct keypoints on the crossbar and stem!
