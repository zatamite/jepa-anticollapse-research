"""JEPA v22D (Local RTX 5070 Ti — Zero-Retraining Moving-Camera MPPI Unlock on Frozen v22B ResNet-50 S3):
Directly tests Mac Priority #19's breakthrough planner fix on our winning frozen v22B ResNet-50 S3 model
(bg_to_ctrl_far12 = 0.0344, v22b_resnet50_ego_comp_self_120 = 34.49% / 48.14°):

Why v21E/v22B's dense c_oob=2.0 STILL froze coupled arm+camera:
  Even at 0.0344 bleed, un-thresholded BG pixels still contribute ~15% of mg.sum(), AND coupled
  act -> (arm + camera) shifts the viewport away from M_goal immediately, triggering c_oob=2.0
  even with oracle odometry!

Mac #19 Fix (ZERO RETRAINING, +40.60 pts p<0.0001 in sim):
  Threshold masks at peak_thr=0.25, drop dense c_oob=2.0, replace with mild hinge_w=0.50 * relu(0.30 - vis_ratio),
  use pow=1.2 overlap-weighted L1, and evaluate at H=12!

Evaluates 3 paired controllers on the EXACT 25.00 cm 20-goal moving-camera suite (eg_rng=20262135):
  1. v22d_fwd_overlap_H12_self   (Mac #19 #1 winner, 100% self-supervised u_real += 1.20 * u_phi(a))
  2. v22d_rev_zero_oob_H12_self  (reverse-warp companion, peak_thr=0.25, hinge_w=0.50, min_vis=0.30)
  3. v22d_fwd_overlap_H12_oracle (oracle cx,cy to measure exact odometry gap)

Outputs in results_v22d/:
  - local_v22d_episodes.csv
  - local_v22d_mppi.csv
  - local_v22d_paired_stats.csv
  - local_v22d_dashboard.png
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
    CAM_GAIN,
    PCA_DIM,
    GRID_SZ,
    E_REP,
)
from run_v21d_local_ego_odometry_mppi import warp_mask_zeros, PATCH_PX
from run_v22b_local_cnn_vs_vit_moving_cam import get_norm_stats, RESNET_ID, CNN_IMG_SZ

OUT_DIR = "results_v22d"
V21E_EP_CSV = os.path.join("results_v21e", "local_v21e_episodes.csv")
V22B_EP_CSV = os.path.join("results_v22b", "local_v22b_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

E_TW12 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.40, 2.10, 3.50]
PEAK_THR = 0.25
HINGE_W = 0.50
MIN_VIS = 0.30
OV_POW = 1.2

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def fwd_overlap_cost_parts(model, fc, fg0, m_run, mg0, mg0_p_sum, ones_fov, u_h,
                           peak_thr=PEAK_THR, hinge_w=HINGE_W, min_vis=MIN_VIS, ov_pow=OV_POW):
    """Forward-warps goal features & mask into the predicted camera frame (Mac #19 #1 winner)."""
    C = fc.shape[1]
    fg_fwd = model.warp_feat(fg0, u_h)
    mg_fwd = warp_mask_zeros(mg0, u_h)
    fov_f = warp_mask_zeros(ones_fov, u_h)
    mg_p = (mg_fwd - peak_thr).clamp(min=0.0)
    mp_p = (m_run - peak_thr).clamp(min=0.0)
    wm = (0.45 * mp_p + mg_p).clamp(0.0, 1.0).pow(ov_pow) * fov_f
    l1_ov = ((fc.float() - fg_fwd).abs() * wm).sum(dim=(1, 2, 3)) / (C * wm.sum(dim=(1, 2, 3)) + 1e-6)
    vis_ratio = (mg_p * fov_f).sum(dim=(1, 2, 3)) / (mg0_p_sum + 1e-6)
    hinge = hinge_w * F.relu(min_vis - vis_ratio)
    return l1_ov + hinge, l1_ov, hinge, vis_ratio


def rev_zero_oob_cost_parts(model, fc, fg0, m_run, mg0, mg0_p_sum, ones_fov, u_h,
                            peak_thr=PEAK_THR, hinge_w=HINGE_W, min_vis=MIN_VIS, ov_pow=OV_POW):
    """Reverse-warps predicted features & mask back to cam_goal frame with peak-only mild hinge."""
    C = fc.shape[1]
    u_rev = -u_h
    fp_rev = model.warp_feat(fc, u_rev)
    mp_rev = warp_mask_zeros(m_run, u_rev)
    fov_r = warp_mask_zeros(ones_fov, u_rev)
    mg_p = (mg0 - peak_thr).clamp(min=0.0)
    mp_p = (mp_rev - peak_thr).clamp(min=0.0)
    wm = (0.45 * mp_p + mg_p).clamp(0.0, 1.0).pow(ov_pow) * fov_r
    l1_ov = ((fp_rev - fg0).abs() * wm).sum(dim=(1, 2, 3)) / (C * wm.sum(dim=(1, 2, 3)) + 1e-6)
    vis_ratio = (mg_p * fov_r).sum(dim=(1, 2, 3)) / (mg0_p_sum + 1e-6)
    hinge = hinge_w * F.relu(min_vis - vis_ratio)
    return l1_ov + hinge, l1_ov, hinge, vis_ratio


@torch.no_grad()
def plan_mppi_v22d(model, f_prev, f_cur, f_goal, m_goal, u_real, mode, state_dict,
                   cur_cxy=None, horizon=12, n_samples=128, iters=3, term_weights=E_TW12,
                   beta=0.65, init_std=0.70):
    act_dim = model.act_dim
    dev = f_cur.device
    G = model.grid_sz
    mu = (
        torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
        if state_dict.get("prev_mu") is not None
        else torch.zeros(horizon, act_dim, device=dev)
    )
    std = torch.full((horizon, act_dim), init_std, device=dev)

    m_cur = compute_ego_res_mask(model, f_prev, f_cur, fast_4=False)
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg0 = f_goal.expand(n_samples, -1, -1, -1)
    mg0 = m_goal.expand(n_samples, -1, -1, -1)
    mc0 = m_cur.expand(n_samples, -1, -1, -1)
    mg0_p_sum = (mg0 - PEAK_THR).clamp(min=0.0).sum(dim=(1, 2, 3)) + 1e-6
    ones_fov = torch.ones((n_samples, 1, G, G), device=dev, dtype=torch.float32)

    is_oracle = mode.endswith("_oracle")
    is_fwd = mode.startswith("fwd_overlap")

    best_seq = mu.clone()
    best_val = float("inf")

    for it in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
        if it > 0:
            acts[0] = best_seq
        fp, fc = fp0, fc0
        m_run = mc0.clone()
        cost = torch.zeros(n_samples, device=dev)

        if is_oracle:
            cx_h = torch.full((n_samples,), float(cur_cxy[0]), device=dev, dtype=torch.float32)
            cy_h = torch.full((n_samples,), float(cur_cxy[1]), device=dev, dtype=torch.float32)
        else:
            u_cum = u_real.expand(n_samples, 2).clone()

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                ah = acts[:, h]
                fn, _, delta_h, u_j = model.forward_with_parts(fp, fc, ah)
                fp, fc = fc, fn

                m_shift = warp_mask_zeros(m_run, u_j.float())
                d_mag = delta_h.float().abs().mean(dim=1, keepdim=True)
                d_max = d_mag.amax(dim=(2, 3), keepdim=True)
                d_norm = d_mag / (d_max + 1e-6)
                alpha_d = (d_max / (d_max + 0.05)).clamp(0.0, 0.45)
                m_run = (1.0 - alpha_d) * m_shift + alpha_d * d_norm

                if is_oracle:
                    cx_h = (cx_h + CAM_GAIN * ah[:, 0].float()).clamp(0.0, float(PAD))
                    cy_h = (cy_h + CAM_GAIN * ah[:, 1].float()).clamp(0.0, float(PAD))
                    u_h = torch.stack([(cx_h - PAD / 2.0) / PATCH_PX, (cy_h - PAD / 2.0) / PATCH_PX], dim=-1)
                else:
                    u_cum = u_cum + 1.20 * u_j.float()
                    u_h = u_cum

                wh = term_weights[h]
                if wh > 0.0:
                    if is_fwd:
                        c_h, _, _, _ = fwd_overlap_cost_parts(model, fc, fg0, m_run, mg0, mg0_p_sum, ones_fov, u_h)
                    else:
                        c_h, _, _, _ = rev_zero_oob_cost_parts(model, fc, fg0, m_run, mg0, mg0_p_sum, ones_fov, u_h)
                    cost = cost + wh * c_h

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


def render_dashboard(df_mp, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.7))
    fig.suptitle(
        "JEPA v22D: Zero-Retraining Mac #19 Planner Unlock on Frozen v22B ResNet-50 S3 (Paired 25.00 cm Moving-Cam)",
        fontsize=12.0, fontweight="bold",
    )

    r_f_s = df_mp[df_mp["controller"] == "v22d_fwd_overlap_H12_self"].iloc[0]
    r_r_s = df_mp[df_mp["controller"] == "v22d_rev_zero_oob_H12_self"].iloc[0]
    r_f_o = df_mp[df_mp["controller"] == "v22d_fwd_overlap_H12_oracle"].iloc[0]

    lbls = [
        "v21E DINO\nunaligned*", "v21E DINO\ndense oob*",
        "v22B Res50\nunaligned*", "v22B Res50\ndense oob*",
        "v22D fwd\novlp self", "v22D rev\nhinge self", "v22D fwd\novlp oracle",
    ]
    tip_vals = [21.62, 8.35, 38.85, 34.49,
                float(r_f_s["tip_dist_reduction_pct"]),
                float(r_r_s["tip_dist_reduction_pct"]),
                float(r_f_o["tip_dist_reduction_pct"])]
    jnt_vals = [76.02, 59.04, 58.46, 48.14,
                float(r_f_s["final_joint_err_deg"]),
                float(r_r_s["final_joint_err_deg"]),
                float(r_f_o["final_joint_err_deg"])]
    dsp_vals = [2.97, 0.45, 2.21, 1.56,
                float(r_f_s["mean_cam_disp_patch"]),
                float(r_r_s["mean_cam_disp_patch"]),
                float(r_f_o["mean_cam_disp_patch"])]
    cols = ["#94a3b8", "#64748b", "#38bdf8", "#0284c7", "#10b981", "#14b8a6", "#059669"]

    ax0 = axes[0]
    b0 = ax0.bar(lbls, tip_vals, color=cols, edgecolor="#111827")
    ymax0 = max(65.0, max(tip_vals) * 1.24)
    ax0.set_ylim(0, ymax0)
    for r in b0:
        h = r.get_height()
        ax0.text(r.get_x() + r.get_width() / 2, h + ymax0 * 0.018, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax0.tick_params(axis="x", rotation=18, labelsize=7.5)
    ax0.set_ylabel("Tip Distance Reduction % (↑)")
    ax0.set_title("Tip Dist Red % (25.00 cm Suite)")
    ax0.grid(axis="y", alpha=0.35)

    ax1 = axes[1]
    b1 = ax1.bar(lbls, jnt_vals, color=cols, edgecolor="#111827")
    ymax1 = max(92.0, max(jnt_vals) * 1.22)
    ax1.set_ylim(0, ymax1)
    for r in b1:
        h = r.get_height()
        ax1.text(r.get_x() + r.get_width() / 2, h + ymax1 * 0.018, f"{h:.1f}°", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax1.tick_params(axis="x", rotation=18, labelsize=7.5)
    ax1.set_ylabel("Final Joint Error (° ↓)")
    ax1.set_title("Final Joint Error (°)")
    ax1.grid(axis="y", alpha=0.35)

    ax2 = axes[2]
    b2 = ax2.bar(lbls, dsp_vals, color=cols, edgecolor="#111827")
    ymax2 = max(3.8, max(dsp_vals) * 1.25)
    ax2.set_ylim(0, ymax2)
    for r in b2:
        h = r.get_height()
        ax2.text(r.get_x() + r.get_width() / 2, h + ymax2 * 0.018, f"{h:.2f}p", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax2.tick_params(axis="x", rotation=18, labelsize=7.5)
    ax2.set_ylabel("Mean Camera Displacement (patches)")
    ax2.set_title("Motion Unfreeze Check (Cam Disp)")
    ax2.grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v22D ZERO-RETRAINING MAC #19 PLANNER UNLOCK ON FROZEN v22B RESNET-50 S3 ({amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["val_bgs"]], axis=0)

    pck = torch.load(os.path.join("results_v22b", "v22b_pca96_resnet50_s3.pt"), map_location=device, weights_only=False)
    pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
    mdl = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    ck = torch.load(os.path.join("results_v22b", "v22b_resnet50_ego_l1_005_cf_seed0.pt"), map_location="cpu", weights_only=False)
    mdl.load_state_dict(ck["model_state"])
    mdl.eval()
    print(f"Loaded frozen v22b_resnet50_ego_l1_005_cf_seed0.pt ({count_params_m(mdl):.3f}M, PCA scale={sc:.4f})", flush=True)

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

    # Exact paired 20-goal 25.00 cm suite
    env_e.reset()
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
    print(f"[TASK SUITE CHECKSUM] mean_init_tip_dist_cm={mean_d0:.2f} (ref v21E/v22B: 25.00 cm)", flush=True)
    assert abs(mean_d0 - 25.00) < 0.05

    e_gf12 = encode_resnet12(np.stack(e_gframes))
    gm = compute_ego_res_mask(mdl, e_gf12, e_gf12, fast_4=False)
    ones1 = torch.ones((1, 1, GRID_SZ, GRID_SZ), device=device, dtype=torch.float32)

    # Sanity Gate 1: Forward & Reverse Warp Sign Check
    _, qg0, _, _, cg0 = e_tasks[0]
    e_reset(qg0[0], qg0[1])
    im0, _ = render_raw(val_bgs, cg0, 0, PAD / 2.0, PAD / 2.0)
    im1, _ = render_raw(val_bgs, cg0, 0, PAD / 2.0 + PATCH_PX, PAD / 2.0 - PATCH_PX)
    f0 = encode_resnet12(im0[None])
    f1 = encode_resnet12(im1[None])
    u_pos = torch.tensor([[1.0, -1.0]], device=device, dtype=torch.float32)
    with torch.no_grad():
        mse_unw = float((f1 - f0).pow(2).mean().item())
        mse_fwd_good = float((mdl.warp_feat(f0, u_pos) - f1).pow(2).mean().item())
        mse_fwd_bad = float((mdl.warp_feat(f0, -u_pos) - f1).pow(2).mean().item())
        mse_rev_good = float((mdl.warp_feat(f1, -u_pos) - f0).pow(2).mean().item())
        mse_rev_bad = float((mdl.warp_feat(f1, u_pos) - f0).pow(2).mean().item())
    print(
        f"[WARP SIGN CHECK] unw={mse_unw:.4f} | fwd(+U)={mse_fwd_good:.4f} fwd(-U)={mse_fwd_bad:.4f} | "
        f"rev(-U)={mse_rev_good:.4f} rev(+U)={mse_rev_bad:.4f}",
        flush=True,
    )
    assert mse_fwd_good < mse_fwd_bad and mse_fwd_good < mse_unw, "FORWARD WARP SIGN BUG!"
    assert mse_rev_good < mse_rev_bad and mse_rev_good < mse_unw, "REVERSE WARP SIGN BUG!"
    print("[WARP SIGN PASS] both forward (+U) and reverse (-U) warp alignments verified!", flush=True)

    # Sanity Gate 2: OOB Border-Push Immunity Check
    with torch.no_grad():
        mg_s = gm[0:1]
        mg_s_psum = (mg_s - PEAK_THR).clamp(min=0.0).sum(dim=(1, 2, 3)) + 1e-6
        u_in = torch.tensor([[0.0, 0.0]], device=device, dtype=torch.float32)
        u_oob = torch.tensor([[4.0, 4.0]], device=device, dtype=torch.float32)
        f_in, _, hf_in, vf_in = fwd_overlap_cost_parts(mdl, f0, f0, mg_s, mg_s, mg_s_psum, ones1, u_in)
        f_oob, _, hf_oob, vf_oob = fwd_overlap_cost_parts(mdl, f0, f0, mg_s, mg_s, mg_s_psum, ones1, u_oob)
        r_in, _, hr_in, vr_in = rev_zero_oob_cost_parts(mdl, f0, f0, mg_s, mg_s, mg_s_psum, ones1, u_in)
        r_oob, _, hr_oob, vr_oob = rev_zero_oob_cost_parts(mdl, f0, f0, mg_s, mg_s, mg_s_psum, ones1, u_oob)
    print(
        f"[OOB HINGE CHECK] fwd in={float(f_in):.4f}(vis={float(vf_in):.2f}) oob={float(f_oob):.4f}(vis={float(vf_oob):.2f},hinge={float(hf_oob):.3f}) | "
        f"rev in={float(r_in):.4f}(vis={float(vr_in):.2f}) oob={float(r_oob):.4f}(vis={float(vr_oob):.2f},hinge={float(hr_oob):.3f})",
        flush=True,
    )
    assert float(f_oob) > float(f_in) and float(r_oob) > float(r_in), "OOB HINGE CHECK FAILED!"
    print("[OOB HINGE PASS] both objectives penalize full border-push!", flush=True)

    ep_csv = os.path.join(OUT_DIR, "local_v22d_episodes.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v22d_mppi.csv")
    done_ep = load_done_keys(ep_csv, ["controller", "ep"])

    for cname, mode in [
        ("v22d_fwd_overlap_H12_self", "fwd_overlap_self"),
        ("v22d_rev_zero_oob_H12_self", "rev_zero_oob_self"),
        ("v22d_fwd_overlap_H12_oracle", "fwd_overlap_oracle"),
    ]:
        print(f"\n--- Running {cname} (mode={mode}, H=12) ---", flush=True)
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
            mg_ep = gm[idx:idx + 1]
            mg_ep_sum = float(mg_ep.sum().item()) + 1e-6
            pst = {}
            u_errs, surv_masses, cam_disps = [], [], []
            for t in range(20):
                act = plan_mppi_v22d(
                    mdl, fp, fc, e_gf12[idx:idx + 1], mg_ep, u_real, mode, pst, cur_cxy=(cx, cy)
                )
                st = e_step(act)
                cx, cy = step_cam_xy_v21c(cx, cy, act)
                with torch.no_grad():
                    a_t = torch.from_numpy(act[None]).to(device=device, dtype=torch.float32)
                    u_real = u_real + 1.20 * mdl.predict_shift(a_t)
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
                "controller": cname, "mode": mode, "ep": idx,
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
                    f"jnt={fje_ep:.1f}° | mass={np.mean(surv_masses):.2f} | disp={np.mean(cam_disps):.2f}p | "
                    f"elapsed={time.time()-tc:.1f}s",
                    flush=True,
                )
        esec = round(time.time() - tc, 1)
        df_ep_c = pd.read_csv(ep_csv)
        sub = df_ep_c[df_ep_c["controller"] == cname]
        mi = float(sub["init_tip_dist_cm"].mean())
        mf = float(sub["final_tip_dist_cm"].mean())
        srow = {
            "controller": cname, "mode": mode, "mppi_eval_sec": esec,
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

    df_ep_all = pd.read_csv(ep_csv)
    df_mp = pd.read_csv(mppi_csv)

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

    rng_boot = np.random.default_rng(2026224)
    stat_rows = []
    df_v21e = pd.read_csv(V21E_EP_CSV) if os.path.exists(V21E_EP_CSV) else None
    df_v22b = pd.read_csv(V22B_EP_CSV) if os.path.exists(V22B_EP_CSV) else None
    for ca in ["v22d_fwd_overlap_H12_self", "v22d_rev_zero_oob_H12_self", "v22d_fwd_overlap_H12_oracle"]:
        if df_v21e is not None:
            stat_rows.append(boot_pair(df_ep_all, ca, df_v21e, "v21e_unaligned_baseline", rng_boot))
        if df_v22b is not None:
            stat_rows.append(boot_pair(df_ep_all, ca, df_v22b, "v22b_resnet50_unaligned_mppi", rng_boot))
            stat_rows.append(boot_pair(df_ep_all, ca, df_v22b, "v22b_resnet50_ego_comp_self_120", rng_boot))
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v22d_paired_stats.csv"), index=False)
    print("\n--- PAIRED 10K BOOTSTRAP vs v21E & v22B ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)

    render_dashboard(df_mp, os.path.join(OUT_DIR, "local_v22d_dashboard.png"))

    del env_e, mdl, resnet_model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== v22D COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print(df_mp.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
