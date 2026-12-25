"""JEPA v22F (Local RTX 5070 Ti — 3-Seed Confirmation & Same-Budget Ensemble for v22E ResNet-50 S3):
Upgrades v22E's moving-camera 3D reacher-hard breakthrough (63.83% / 31.01° / 0.084p, 100% self-supervised)
from single seed 0 to a full 3-seed validation + same-budget 3-seed ensemble (43x3=129 rollouts)!

Stages:
  1. Extract exact v21C 1,100-ep moving-camera dataset once via frozen ResNet-50 S3 + cached v22B PCA-96.
  2. Train seed 1 & seed 2 (35 ep, lambda_l1=0.05, CF w_floor=1.0, alpha=8.0), run 3-seed mask bleed
     & 1.00x shift-head calibration audit.
  3. Evaluate 3 paired controllers on exact 25.00 cm 20-goal moving-camera suite (eg_rng=20262135):
       - v22f_resnet50_s1_fwd_100   (seed 1, N=128, H=12, exact 1.00x u_phi)
       - v22f_resnet50_s2_fwd_100   (seed 2, N=128, H=12, exact 1.00x u_phi)
       - v22f_resnet50_ens3_fwd_100 (3-seed ensemble, N=43x3=129, H=12, beta_risk=0.0, exact 1.00x u_phi)
     Combines with seed 0 (v22e_fwd_overlap_H12_self_100) for full 3-seed mean +/- std + 10k bootstrap!

Outputs in results_v22f/:
  - v22f_resnet50_ego_l1_005_cf_seed1.pt
  - v22f_resnet50_ego_l1_005_cf_seed2.pt
  - local_v22f_mask_audit.csv
  - local_v22f_episodes.csv
  - local_v22f_mppi.csv
  - local_v22f_paired_stats.csv
  - local_v22f_dashboard.png
"""

import gc
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v21b_local_ego_factorized import (
    EgoFactorizedSpatialViTWM2Frame,
    compute_ego_res_mask,
    sample_corr_noise,
    count_params_m,
    append_csv_row,
    load_done_keys,
    train_or_load_ego_wm,
)
from run_v21c_local_clean_moving_cam import (
    load_reacher_highres,
    sample_bg_motion_v21c,
    render_composited_v21c,
    step_cam_xy_v21c,
    IMG_HI,
    BG_CANVAS,
    RSZ,
    PAD,
    GT_SHIFT_PATCH,
    PCA_DIM,
    GRID_SZ,
    E_TR,
    E_TE,
    E_TOT,
    E_LEN,
    E_REP,
    LAMBDA_L1,
)
from run_v21d_local_ego_odometry_mppi import warp_mask_zeros, PATCH_PX
from run_v22a_local_subpatch_phaselock import score_mask_3way_v22a
from run_v22b_local_cnn_vs_vit_moving_cam import get_norm_stats, RESNET_ID, CNN_IMG_SZ
from run_v22d_local_resnet50_mppi_unlock import fwd_overlap_cost_parts, E_TW12, PEAK_THR
from run_v22e_local_resnet50_exact_odom_and_vcorr import plan_mppi_v22e

OUT_DIR = "results_v22f"
V21E_EP_CSV = os.path.join("results_v21e", "local_v21e_episodes.csv")
V22B_EP_CSV = os.path.join("results_v22b", "local_v22b_episodes.csv")
V22D_EP_CSV = os.path.join("results_v22d", "local_v22d_episodes.csv")
V22E_EP_CSV = os.path.join("results_v22e", "local_v22e_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def compute_ego_res_mask_ens(models, f_prev, f_cur):
    return sum(compute_ego_res_mask(m, f_prev, f_cur, fast_4=False) for m in models) / len(models)


@torch.no_grad()
def plan_mppi_v22f_ens3(models, f_prev, f_cur, f_goal, m_goal_ens, u_real, state_dict,
                        horizon=12, n_samples=43, iters=3, term_weights=E_TW12,
                        beta=0.65, init_std=0.70):
    """Same-budget 3-seed ensemble (43x3=129 rollouts), exact 1.00x u_phi, fwd_overlap cost."""
    act_dim = models[0].act_dim
    dev = f_cur.device
    G = models[0].grid_sz
    mu = (
        torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
        if state_dict.get("prev_mu") is not None
        else torch.zeros(horizon, act_dim, device=dev)
    )
    std = torch.full((horizon, act_dim), init_std, device=dev)

    m_cur_ens = compute_ego_res_mask_ens(models, f_prev, f_cur)
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg0 = f_goal.expand(n_samples, -1, -1, -1)
    mg0 = m_goal_ens.expand(n_samples, -1, -1, -1)
    mc0 = m_cur_ens.expand(n_samples, -1, -1, -1)
    mg0_p_sum = (mg0 - PEAK_THR).clamp(min=0.0).sum(dim=(1, 2, 3)) + 1e-6
    ones_fov = torch.ones((n_samples, 1, G, G), device=dev, dtype=torch.float32)

    best_seq = mu.clone()
    best_val = float("inf")

    for it in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
        if it > 0:
            acts[0] = best_seq

        fps = [fp0 for _ in models]
        fcs = [fc0 for _ in models]
        m_runs = [mc0.clone() for _ in models]
        u_cums = [u_real.expand(n_samples, 2).clone() for _ in models]
        costs = [torch.zeros(n_samples, device=dev) for _ in models]

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                ah = acts[:, h]
                wh = term_weights[h]
                for mi_idx, m in enumerate(models):
                    fn, _, delta_h, u_j = m.forward_with_parts(fps[mi_idx], fcs[mi_idx], ah)
                    fps[mi_idx], fcs[mi_idx] = fcs[mi_idx], fn

                    m_shift = warp_mask_zeros(m_runs[mi_idx], u_j.float())
                    d_mag = delta_h.float().abs().mean(dim=1, keepdim=True)
                    d_max = d_mag.amax(dim=(2, 3), keepdim=True)
                    d_norm = d_mag / (d_max + 1e-6)
                    alpha_d = (d_max / (d_max + 0.05)).clamp(0.0, 0.45)
                    m_runs[mi_idx] = (1.0 - alpha_d) * m_shift + alpha_d * d_norm
                    u_cums[mi_idx] = u_cums[mi_idx] + u_j.float()

                    if wh > 0.0:
                        c_h, _, _, _ = fwd_overlap_cost_parts(
                            m, fcs[mi_idx], fg0, m_runs[mi_idx], mg0, mg0_p_sum, ones_fov, u_cums[mi_idx]
                        )
                        costs[mi_idx] = costs[mi_idx] + wh * c_h

        cost = torch.stack(costs, dim=0).mean(dim=0)
        mi = int(torch.argmin(cost).item())
        if float(cost[mi].item()) < best_val:
            best_val = float(cost[mi].item())
            best_seq = acts[mi].clone()
        cn = (cost - cost.min()) / (cost.std() + 1e-6)
        weights = F.softmax(-cn / 0.35, dim=0)
        mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        std = torch.sqrt((weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0) + 1e-4).clamp(min=0.06, max=0.80)

    state_dict["prev_mu"] = mu.detach().clone()
    return mu[0].cpu().numpy()


def render_dashboard(df_mask, df_mp_all, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.7))
    fig.suptitle(
        "JEPA v22F: 3-Seed ResNet-50 S3 Validation & Same-Budget Ensemble (Moving-Cam reacher-hard, 25.00 cm Paired)",
        fontsize=12.0, fontweight="bold",
    )

    # Panel 1: 3-seed Mask Bleed Consistency
    ax0 = axes[0]
    xm = np.arange(3)
    wm = 0.25
    metrics = ["bg_to_ctrl_int8", "bg_to_ctrl_full12", "bg_to_ctrl_far12"]
    s_cols = ["#0ea5e9", "#14b8a6", "#10b981"]
    for si in range(3):
        r = df_mask[df_mask["seed"] == si].iloc[0]
        vals = [float(r[m]) for m in metrics]
        bars = ax0.bar(xm + (si - 1) * wm, vals, width=wm, color=s_cols[si], edgecolor="#111827", label=f"Seed {si}")
        for b in bars:
            h = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2, h + 0.010, f"{h:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax0.axhline(0.15, color="#dc2626", linestyle="--", linewidth=1.4, label="Target ≤ 0.15")
    ymax0 = max(0.60, float(df_mask[metrics].to_numpy().max()) * 1.24)
    ax0.set_ylim(0, ymax0)
    ax0.set_xticks(xm)
    ax0.set_xticklabels(["int8", "full12", "far12"], fontsize=9.0)
    ax0.set_ylabel("BG / Ctrl Mask Ratio (↓)")
    ax0.set_title("3-Seed Mask Bleed Consistency")
    ax0.legend(loc="upper right", frameon=True, fontsize=7.2)
    ax0.grid(axis="y", alpha=0.35)

    # Panel 2: Tip Dist Red % across seeds + ens3 + refs
    ax1 = axes[1]
    order = [
        ("v21E DINO\nunaligned*", 21.62, "#94a3b8"),
        ("v22B Res50\nunaligned*", 38.85, "#64748b"),
        ("Res50 s0\n1.00x*", float(df_mp_all[df_mp_all["controller"] == "v22e_fwd_overlap_H12_self_100"]["tip_dist_reduction_pct"].iloc[0]), "#38bdf8"),
        ("Res50 s1\n1.00x", float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_s1_fwd_100"]["tip_dist_reduction_pct"].iloc[0]), "#0ea5e9"),
        ("Res50 s2\n1.00x", float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_s2_fwd_100"]["tip_dist_reduction_pct"].iloc[0]), "#0284c7"),
        ("Res50 ens3\n(43×3)", float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_ens3_fwd_100"]["tip_dist_reduction_pct"].iloc[0]), "#10b981"),
        ("v22D fwd\noracle*", 74.55, "#0f766e"),
    ]
    b1 = ax1.bar([o[0] for o in order], [o[1] for o in order], color=[o[2] for o in order], edgecolor="#111827")
    ymax1 = max(90.0, max(o[1] for o in order) * 1.18)
    ax1.set_ylim(0, ymax1)
    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.tick_params(axis="x", rotation=20, labelsize=7.5)
    ax1.set_ylabel("Tip Distance Reduction % (↑)")
    ax1.set_title("Paired 20-Goal Tip Dist Red %")
    ax1.grid(axis="y", alpha=0.35)

    # Panel 3: Final Joint Error ° & Odom Error
    ax2 = axes[2]
    j_order = [
        ("s0\n1.00x*", float(df_mp_all[df_mp_all["controller"] == "v22e_fwd_overlap_H12_self_100"]["final_joint_err_deg"].iloc[0]),
         float(df_mp_all[df_mp_all["controller"] == "v22e_fwd_overlap_H12_self_100"]["mean_odom_err_patch"].iloc[0])),
        ("s1\n1.00x", float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_s1_fwd_100"]["final_joint_err_deg"].iloc[0]),
         float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_s1_fwd_100"]["mean_odom_err_patch"].iloc[0])),
        ("s2\n1.00x", float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_s2_fwd_100"]["final_joint_err_deg"].iloc[0]),
         float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_s2_fwd_100"]["mean_odom_err_patch"].iloc[0])),
        ("ens3\n(43×3)", float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_ens3_fwd_100"]["final_joint_err_deg"].iloc[0]),
         float(df_mp_all[df_mp_all["controller"] == "v22f_resnet50_ens3_fwd_100"]["mean_odom_err_patch"].iloc[0])),
    ]
    x2 = np.arange(4)
    w2 = 0.35
    bj = ax2.bar(x2 - w2 / 2, [o[1] for o in j_order], width=w2, color="#f43f5e", edgecolor="#111827", label="Joint Err (° ↓)")
    ax2.set_ylim(0, max(54.0, max(o[1] for o in j_order) * 1.40))
    ax2.set_xticks(x2)
    ax2.set_xticklabels([o[0] for o in j_order], fontsize=8.4)
    ax2.set_ylabel("Final Joint Error (° ↓)")
    ax2.set_title("Joint Error & Odometry Drift (3 Seeds + ens3)")
    ax2.grid(axis="y", alpha=0.35)
    for b in bj:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 0.9, f"{h:.1f}°", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2_r = ax2.twinx()
    bo = ax2_r.bar(x2 + w2 / 2, [o[2] for o in j_order], width=w2, color="#cbd5e1", edgecolor="#111827", hatch="//", label="Odom Err (p ↓)")
    ax2_r.set_ylim(0, max(0.22, max(o[2] for o in j_order) * 1.65))
    ax2_r.set_ylabel("Mean Odometry Error (patches ↓)")
    for b in bo:
        h = b.get_height()
        ax2_r.text(b.get_x() + b.get_width() / 2, h + 0.004, f"{h:.3f}p", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, fontsize=7.2, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v22F 3-SEED RESNET-50 S3 VALIDATION & ENSEMBLE ({amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    train_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["train_bgs"]], axis=0)
    val_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["val_bgs"]], axis=0)

    pck = torch.load(os.path.join("results_v22b", "v22b_pca96_resnet50_s3.pt"), map_location=device, weights_only=False)
    pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
    print(f"Loaded cached v22b_pca96_resnet50_s3.pt (scale={sc:.4f})", flush=True)

    res_mean, res_std = get_norm_stats(RESNET_ID, device, amp_dtype)
    resnet_model = AutoModel.from_pretrained(RESNET_ID, dtype=amp_dtype).to(device).eval()
    for p_ in resnet_model.parameters():
        p_.requires_grad = False

    @torch.no_grad()
    def encode_resnet12(frames_336_np):
        x = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        x384 = F.interpolate(x, size=(CNN_IMG_SZ, CNN_IMG_SZ), mode="bilinear", align_corners=False)
        g24 = resnet_model(pixel_values=(x384 - res_mean) / res_std, output_hidden_states=True).hidden_states[3].float().permute(0, 2, 3, 1)
        z24 = (((g24 - pm) @ pp) / sc).permute(0, 3, 1, 2)
        return F.avg_pool2d(z24, kernel_size=2, stride=2).contiguous()

    env_e, cam_e, fg_e = load_reacher_highres(off_sz=640, render_sz=RSZ)
    phys_e = env_e.physics

    def e_reset(q0, q1):
        with phys_e.reset_context():
            phys_e.data.qpos[0] = float(q0)
            phys_e.data.qpos[1] = float(q1)
            phys_e.data.qvel[:] = 0.0
        phys_e.forward()
        tip = phys_e.named.data.geom_xpos["finger", :2]
        return np.array([math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1), float(tip[0]), float(tip[1])], dtype=np.float32)

    def e_step(act2):
        for _ in range(E_REP):
            env_e.step(np.clip(act2, -1.0, 1.0))
        q0, q1 = float(phys_e.data.qpos[0]), float(phys_e.data.qpos[1])
        tip = phys_e.named.data.geom_xpos["finger", :2]
        return np.array([math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1), float(tip[0]), float(tip[1])], dtype=np.float32)

    def render_raw(bank, bg_cfg, t_step, cx, cy):
        big, fg_big = render_composited_v21c(phys_e, cam_e, fg_e, bank, bg_cfg, t_step)
        ix = int(round(np.clip(cx, 0, PAD)))
        iy = int(round(np.clip(cy, 0, PAD)))
        return big[:, iy:iy + IMG_HI, ix:ix + IMG_HI], fg_big[iy:iy + IMG_HI, ix:ix + IMG_HI]

    ckpt0 = os.path.join("results_v22b", "v22b_resnet50_ego_l1_005_cf_seed0.pt")
    ckpt1 = os.path.join(OUT_DIR, "v22f_resnet50_ego_l1_005_cf_seed1.pt")
    ckpt2 = os.path.join(OUT_DIR, "v22f_resnet50_ego_l1_005_cf_seed2.pt")
    mask_csv = os.path.join(OUT_DIR, "local_v22f_mask_audit.csv")
    fast_resume = all(os.path.exists(p) for p in [ckpt0, ckpt1, ckpt2, mask_csv])

    if fast_resume:
        print("\n--- FAST RESUME: All 3 seeds & mask audit cached ---", flush=True)
        models = []
        for s_idx, cp in [(0, ckpt0), (1, ckpt1), (2, ckpt2)]:
            m = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            m.load_state_dict(ck["model_state"])
            m.eval()
            models.append(m)
            print(f"Loaded seed {s_idx}: {os.path.basename(cp)} ({count_params_m(m):.3f}M)", flush=True)
        df_mask = pd.read_csv(mask_csv)
    else:
        print("\n--- STAGE 1: Extracting v21C 1,100-ep Dataset Once (ResNet-50 S3) ---", flush=True)
        env_e.reset()
        rng_e = np.random.default_rng(20262130)
        e_qpos = np.zeros((E_TOT, E_LEN + 1, 2), dtype=np.float32)
        e_cxy = np.zeros((E_TOT, E_LEN + 1, 2), dtype=np.float32)
        e_acts = np.zeros((E_TOT, E_LEN, 2), dtype=np.float32)
        e_bgs = []
        for e in range(E_TOT):
            e_reset(float(rng_e.uniform(-math.pi, math.pi)), float(rng_e.uniform(-2.35, 2.35)))
            e_qpos[e, 0] = phys_e.data.qpos[:2].copy()
            cx, cy = float(rng_e.uniform(72.0, 152.0)), float(rng_e.uniform(72.0, 152.0))
            e_cxy[e, 0] = [cx, cy]
            e_bgs.append(sample_bg_motion_v21c(rng_e, len(train_bgs) if e < E_TR else len(val_bgs)))
            burst = 0
            ba = np.zeros(2, dtype=np.float32)
            for t in range(E_LEN):
                if burst <= 0:
                    ba = rng_e.uniform(-1.0, 1.0, size=2).astype(np.float32)
                    burst = int(rng_e.integers(2, 6))
                act = np.clip(ba + rng_e.normal(0.0, 0.18, size=2), -1.0, 1.0).astype(np.float32)
                burst -= 1
                e_acts[e, t] = act
                e_step(act)
                cx, cy = step_cam_xy_v21c(cx, cy, act)
                e_qpos[e, t + 1] = phys_e.data.qpos[:2].copy()
                e_cxy[e, t + 1] = [cx, cy]

        def render_ep_raw(e, with_masks=False):
            bank = train_bgs if e < E_TR else val_bgs
            cfg = e_bgs[e]
            ims, mks = [], []
            for t in range(E_LEN + 1):
                e_reset(e_qpos[e, t, 0], e_qpos[e, t, 1])
                cx, cy = float(e_cxy[e, t, 0]), float(e_cxy[e, t, 1])
                im, mk = render_raw(bank, cfg, t, cx, cy)
                ims.append(im)
                if with_masks:
                    mks.append(mk)
            return (np.stack(ims), np.stack(mks)) if with_masks else np.stack(ims)

        sf_res = torch.empty((E_TOT, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), device=device, dtype=torch.float16)
        e_fg12 = np.zeros((E_TE, E_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
        t_ex = time.time()
        with torch.no_grad():
            for e in range(0, E_TOT, 4):
                bs = min(4, E_TOT - e)
                ims = []
                for k in range(bs):
                    ek = e + k
                    if ek >= E_TR:
                        imk, mk = render_ep_raw(ek, True)
                        ims.append(imk)
                        e_fg12[ek - E_TR] = F.avg_pool2d(
                            torch.from_numpy(mk.astype(np.float32)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ
                        ).squeeze(1).numpy()
                    else:
                        ims.append(render_ep_raw(ek, False))
                sf_res[e:e + bs] = encode_resnet12(np.concatenate(ims, axis=0)).reshape(bs, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half()
                if (e + bs) % 200 == 0 or (e + bs) == E_TOT:
                    print(f"  extracted {e+bs}/{E_TOT} ({time.time()-t_ex:.1f}s)", flush=True)

        e_ac_tr = torch.from_numpy(e_acts[:E_TR]).to(device=device, dtype=torch.float32)
        sf_tr_g, sf_te_g = sf_res[:E_TR], sf_res[E_TR:]

        print("\n--- STAGE 2: Loading Seed 0 & Training Seeds 1 & 2 ---", flush=True)
        m0 = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
        m0.load_state_dict(torch.load(ckpt0, map_location="cpu", weights_only=False)["model_state"])
        m0.eval()
        m1, t1 = train_or_load_ego_wm(ckpt1, 1, sf_tr_g, e_ac_tr, E_LEN, pm, pp, sc, lambda_l1=LAMBDA_L1, use_cf=True, cf_alpha=8.0)
        m2, t2 = train_or_load_ego_wm(ckpt2, 2, sf_tr_g, e_ac_tr, E_LEN, pm, pp, sc, lambda_l1=LAMBDA_L1, use_cf=True, cf_alpha=8.0)
        print(f"  seed1 ready ({t1:.1f}s) | seed2 ready ({t2:.1f}s)", flush=True)
        models = [m0, m1, m2]

        if os.path.exists(mask_csv):
            os.remove(mask_csv)
        for s_idx, m in enumerate(models):
            r = score_mask_3way_v22a(f"res50_s{s_idx}_M_ego_res", compute_ego_res_mask, m, sf_te_g, e_fg12)
            with torch.no_grad():
                ux = m.predict_shift(torch.tensor([[1.0, 0.0]], device=device))[0].cpu().numpy()
                uy = m.predict_shift(torch.tensor([[0.0, 1.0]], device=device))[0].cpu().numpy()
            r["seed"] = s_idx
            r["ux_x"] = round(float(ux[0]), 4)
            r["uy_y"] = round(float(uy[1]), 4)
            r["gt_shift"] = round(float(GT_SHIFT_PATCH), 4)
            print("  [3-SEED AUDIT]", r, flush=True)
            append_csv_row(mask_csv, r)
        df_mask = pd.read_csv(mask_csv)
        del sf_res
        gc.collect()
        torch.cuda.empty_cache()

    # ---- STAGE 3: Paired 20-Goal 25.00 cm MPPI Shootout (s1, s2, ens3) ----
    env_e.reset()
    print("\n--- STAGE 3: Paired 20-Goal Moving-Cam MPPI (25.00 cm suite, H=12, exact 1.00x u_phi) ---", flush=True)
    eg_rng = np.random.default_rng(20262135)
    e_tasks, e_gframes, d0s = [], [], []
    while len(e_tasks) < 20:
        st0 = e_reset(float(eg_rng.uniform(-math.pi, math.pi)), float(eg_rng.uniform(-2.2, 2.2)))
        qi = phys_e.data.qpos[:2].copy()
        td = eg_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for _ in range(12):
            stg = e_step(np.clip(td + eg_rng.normal(0.0, 0.20, size=2), -1.0, 1.0))
        qg = phys_e.data.qpos[:2].copy()
        d0 = float(np.linalg.norm(st0[4:6] - stg[4:6]))
        if d0 >= 0.14:
            cl = sample_bg_motion_v21c(eg_rng, len(val_bgs))
            cg = sample_bg_motion_v21c(eg_rng, len(val_bgs))
            while cg["bg_idx"] == cl["bg_idx"]:
                cg["bg_idx"] = int(eg_rng.integers(0, len(val_bgs)))
            e_tasks.append((qi, qg, stg, cl, cg))
            d0s.append(d0 * 100.0)
            e_reset(qg[0], qg[1])
            ig, _ = render_raw(val_bgs, cg, 0, PAD / 2.0, PAD / 2.0)
            e_gframes.append(ig)
    mean_d0 = float(np.mean(d0s))
    print(f"[TASK SUITE CHECKSUM] mean_init_tip_dist_cm={mean_d0:.2f} (ref v21E/v22B/v22D/v22E: 25.00 cm)", flush=True)
    assert abs(mean_d0 - 25.00) < 0.05

    e_gf12 = encode_resnet12(np.stack(e_gframes))
    gms_single = [compute_ego_res_mask(m, e_gf12, e_gf12, fast_4=False) for m in models]
    gm_ens = sum(gms_single) / len(gms_single)
    ones1 = torch.ones((1, 1, GRID_SZ, GRID_SZ), device=device, dtype=torch.float32)

    ep_csv = os.path.join(OUT_DIR, "local_v22f_episodes.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v22f_mppi.csv")
    done_ep = load_done_keys(ep_csv, ["controller", "ep"])

    eval_specs = [
        ("v22f_resnet50_s1_fwd_100", "single", 1),
        ("v22f_resnet50_s2_fwd_100", "single", 2),
        ("v22f_resnet50_ens3_fwd_100", "ens3", -1),
    ]
    for cname, kind, s_idx in eval_specs:
        print(f"\n--- Running {cname} (kind={kind}) ---", flush=True)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        tc = time.time()
        for idx, (qi, qg, stg, cl, cg) in enumerate(e_tasks):
            if (cname, str(idx)) in done_ep:
                continue
            env_e.reset()
            st = e_reset(qi[0], qi[1])
            d0 = float(np.linalg.norm(st[4:6] - stg[4:6]))
            hd = [d0]
            cx, cy = PAD / 2.0, PAD / 2.0
            u_real = torch.zeros((1, 2), device=device, dtype=torch.float32)
            fr0, _ = render_raw(val_bgs, cl, 0, cx, cy)
            fp = encode_resnet12(fr0[None])
            fc = fp.clone()
            mg_ep = gm_ens[idx:idx + 1] if kind == "ens3" else gms_single[s_idx][idx:idx + 1]
            mg_ep_sum = float(mg_ep.sum().item()) + 1e-6
            pst = {}
            u_errs, surv_masses, cam_disps = [], [], []
            for t in range(20):
                if kind == "ens3":
                    act = plan_mppi_v22f_ens3(models, fp, fc, e_gf12[idx:idx + 1], mg_ep, u_real, pst)
                else:
                    act, _ = plan_mppi_v22e(
                        models[s_idx], fp, fc, e_gf12[idx:idx + 1], mg_ep, u_real, "fwd_overlap_self100", pst
                    )
                st = e_step(act)
                cx, cy = step_cam_xy_v21c(cx, cy, act)
                with torch.no_grad():
                    a_t = torch.from_numpy(act[None]).to(device=device, dtype=torch.float32)
                    if kind == "ens3":
                        u_step = sum(m.predict_shift(a_t) for m in models) / len(models)
                    else:
                        u_step = models[s_idx].predict_shift(a_t)
                    u_real = u_real + u_step
                    u_gt_np = np.array([(cx - PAD / 2.0) / PATCH_PX, (cy - PAD / 2.0) / PATCH_PX], dtype=np.float32)
                    u_gt_t = torch.from_numpy(u_gt_np[None]).to(device=device, dtype=torch.float32)
                    fov_live = warp_mask_zeros(ones1, -u_gt_t)
                    surv_masses.append(float((mg_ep * fov_live).sum().item() / mg_ep_sum))
                cam_disps.append(float(np.linalg.norm(u_gt_np)))
                u_errs.append(float(np.linalg.norm(u_real[0].cpu().numpy() - u_gt_np)))
                hd.append(float(np.linalg.norm(st[4:6] - stg[4:6])))
                frn, _ = render_raw(val_bgs, cl, t + 1, cx, cy)
                fp, fc = fc, encode_resnet12(frn[None])

            e0 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[0] - qg[0]), math.cos(phys_e.data.qpos[0] - qg[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[1] - qg[1]), math.cos(phys_e.data.qpos[1] - qg[1]))))
            fje_ep = 0.5 * (e0 + e1)
            tip_red_ep = 100.0 * (1.0 - hd[-1] / max(d0, 1e-6))
            append_csv_row(ep_csv, {
                "controller": cname, "kind": kind, "seed": s_idx, "ep": idx,
                "init_tip_dist_cm": round(d0 * 100.0, 2),
                "final_tip_dist_cm": round(hd[-1] * 100.0, 2),
                "tip_dist_reduction_pct": round(tip_red_ep, 2),
                "final_joint_err_deg": round(fje_ep, 2),
                "surviving_mgoal_mass": round(float(np.mean(surv_masses)), 3),
                "mean_cam_disp_patch": round(float(np.mean(cam_disps)), 3),
                "mean_odom_err_patch": round(float(np.mean(u_errs)), 3),
            })
            if (idx + 1) % 5 == 0 or idx == 19:
                print(
                    f"  [ep {idx:2d}/19] d={d0*100:.1f}->{hd[-1]*100:.1f}cm ({tip_red_ep:.1f}%) | "
                    f"jnt={fje_ep:.1f}° | odom={np.mean(u_errs):.3f}p | elapsed={time.time()-tc:.1f}s",
                    flush=True,
                )
        esec = round(time.time() - tc, 1)
        df_ep_c = pd.read_csv(ep_csv)
        sub = df_ep_c[df_ep_c["controller"] == cname]
        mi = float(sub["init_tip_dist_cm"].mean())
        mf = float(sub["final_tip_dist_cm"].mean())
        srow = {
            "controller": cname, "kind": kind, "mppi_eval_sec": esec,
            "init_tip_dist_cm": round(mi, 2), "final_tip_dist_cm": round(mf, 2),
            "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
            "final_joint_err_deg": round(float(sub["final_joint_err_deg"].mean()), 2),
            "surviving_mgoal_mass": round(float(sub["surviving_mgoal_mass"].mean()), 3),
            "mean_cam_disp_patch": round(float(sub["mean_cam_disp_patch"].mean()), 3),
            "mean_odom_err_patch": round(float(sub["mean_odom_err_patch"].mean()), 3),
        }
        print("  [SUMMARY]", srow, flush=True)
        if (cname,) not in load_done_keys(mppi_csv, ["controller"]):
            append_csv_row(mppi_csv, srow)

    df_ep_f = pd.read_csv(ep_csv)
    df_mp_f = pd.read_csv(mppi_csv)
    df_v22e = pd.read_csv(V22E_EP_CSV)
    s0_ep = df_v22e[df_v22e["controller"] == "v22e_fwd_overlap_H12_self_100"].copy()
    mi0, mf0 = float(s0_ep["init_tip_dist_cm"].mean()), float(s0_ep["final_tip_dist_cm"].mean())
    s0_row = pd.DataFrame([{
        "controller": "v22e_fwd_overlap_H12_self_100", "kind": "single_ref", "mppi_eval_sec": 271.1,
        "init_tip_dist_cm": round(mi0, 2), "final_tip_dist_cm": round(mf0, 2),
        "tip_dist_reduction_pct": round(100.0 * (1.0 - mf0 / max(mi0, 1e-6)), 2),
        "final_joint_err_deg": round(float(s0_ep["final_joint_err_deg"].mean()), 2),
        "surviving_mgoal_mass": round(float(s0_ep["surviving_mgoal_mass"].mean()), 3),
        "mean_cam_disp_patch": round(float(s0_ep["mean_cam_disp_patch"].mean()), 3),
        "mean_odom_err_patch": round(float(s0_ep["mean_odom_err_patch"].mean()), 3),
    }])
    df_mp_all = pd.concat([s0_row, df_mp_f], ignore_index=True)

    # 3-seed single summary
    singles = df_mp_all[df_mp_all["controller"].isin([
        "v22e_fwd_overlap_H12_self_100", "v22f_resnet50_s1_fwd_100", "v22f_resnet50_s2_fwd_100"
    ])]
    print("\n--- 3-SEED SINGLE-MODEL SUMMARY (mean +/- std) ---", flush=True)
    print(
        f"  Tip Dist Red %: {singles['tip_dist_reduction_pct'].mean():.2f} +/- {singles['tip_dist_reduction_pct'].std(ddof=1):.2f}%\n"
        f"  Final Joint ° : {singles['final_joint_err_deg'].mean():.2f} +/- {singles['final_joint_err_deg'].std(ddof=1):.2f}°\n"
        f"  Odom Err (p)  : {singles['mean_odom_err_patch'].mean():.3f} +/- {singles['mean_odom_err_patch'].std(ddof=1):.3f}p",
        flush=True,
    )

    def boot_pair(df_a, ca, df_b, cb, rng_boot):
        a = df_a[df_a["controller"] == ca].set_index("ep").sort_index()
        b = df_b[df_b["controller"] == cb].set_index("ep").sort_index()
        dt = (a["tip_dist_reduction_pct"] - b["tip_dist_reduction_pct"]).to_numpy(dtype=np.float64)
        dj = (a["final_joint_err_deg"] - b["final_joint_err_deg"]).to_numpy(dtype=np.float64)
        idx = rng_boot.integers(0, len(a), size=(10000, len(a)))
        bt, bj = dt[idx].mean(axis=1), dj[idx].mean(axis=1)
        return {
            "ctrl_a": ca, "ctrl_b": cb, "n_eps": len(a),
            "delta_tip_red_pct": round(float(dt.mean()), 2),
            "ci95_tip_lo": round(float(np.percentile(bt, 2.5)), 2),
            "ci95_tip_hi": round(float(np.percentile(bt, 97.5)), 2),
            "a_tip_wins": int(np.sum(dt > 0.0)),
            "p_tip_two_sided": round(float(min(1.0, 2.0 * min(np.mean(bt <= 0.0), np.mean(bt >= 0.0)))), 4),
            "delta_joint_err_deg": round(float(dj.mean()), 2),
            "ci95_jnt_lo": round(float(np.percentile(bj, 2.5)), 2),
            "ci95_jnt_hi": round(float(np.percentile(bj, 97.5)), 2),
            "a_jnt_wins": int(np.sum(dj < 0.0)),
            "p_jnt_two_sided": round(float(min(1.0, 2.0 * min(np.mean(bj <= 0.0), np.mean(bj >= 0.0)))), 4),
        }

    # Build paired episode-wise 3-seed average dataframe
    s1_ep = df_ep_f[df_ep_f["controller"] == "v22f_resnet50_s1_fwd_100"].set_index("ep").sort_index()
    s2_ep = df_ep_f[df_ep_f["controller"] == "v22f_resnet50_s2_fwd_100"].set_index("ep").sort_index()
    s0_idx = s0_ep.set_index("ep").sort_index()
    mean3_df = pd.DataFrame({
        "controller": "mean_3seed_single",
        "ep": s0_idx.index,
        "tip_dist_reduction_pct": (s0_idx["tip_dist_reduction_pct"] + s1_ep["tip_dist_reduction_pct"] + s2_ep["tip_dist_reduction_pct"]) / 3.0,
        "final_joint_err_deg": (s0_idx["final_joint_err_deg"] + s1_ep["final_joint_err_deg"] + s2_ep["final_joint_err_deg"]) / 3.0,
    }).reset_index(drop=True)

    rng_boot = np.random.default_rng(2026226)
    stat_rows = []
    df_v21e = pd.read_csv(V21E_EP_CSV) if os.path.exists(V21E_EP_CSV) else None
    df_v22b = pd.read_csv(V22B_EP_CSV) if os.path.exists(V22B_EP_CSV) else None
    df_v22d = pd.read_csv(V22D_EP_CSV) if os.path.exists(V22D_EP_CSV) else None
    ens_name = "v22f_resnet50_ens3_fwd_100"
    if df_v21e is not None:
        stat_rows.append(boot_pair(df_ep_f, ens_name, df_v21e, "v21e_unaligned_baseline", rng_boot))
    if df_v22b is not None:
        stat_rows.append(boot_pair(df_ep_f, ens_name, df_v22b, "v22b_resnet50_unaligned_mppi", rng_boot))
    stat_rows.append(boot_pair(df_ep_f, ens_name, df_v22e, "v22e_fwd_overlap_H12_self_100", rng_boot))
    stat_rows.append(boot_pair(df_ep_f, ens_name, df_ep_f, "v22f_resnet50_s1_fwd_100", rng_boot))
    stat_rows.append(boot_pair(df_ep_f, ens_name, df_ep_f, "v22f_resnet50_s2_fwd_100", rng_boot))
    stat_rows.append(boot_pair(df_ep_f, ens_name, mean3_df, "mean_3seed_single", rng_boot))
    if df_v22d is not None:
        stat_rows.append(boot_pair(df_ep_f, ens_name, df_v22d, "v22d_fwd_overlap_H12_oracle", rng_boot))
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v22f_paired_stats.csv"), index=False)
    print("\n--- PAIRED 10K BOOTSTRAP (ens3 vs refs & individual seeds) ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)

    render_dashboard(df_mask, df_mp_all, os.path.join(OUT_DIR, "local_v22f_dashboard.png"))

    del env_e, models, resnet_model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== v22F COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print(df_mask.to_string(index=False), flush=True)
    print(df_mp_all.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
