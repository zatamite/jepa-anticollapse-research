"""JEPA v22E (Local RTX 5070 Ti — Exact 1.00x Odometry Fix & Causal Masked Phase-Corr Shootout):
HUGE catch from inspecting v22B's training log:
  v22B's ResNet-50 S3 shift head already learned EXACT 1.00x camera scale:
    u(+x) = [0.425, 0.008], u(+y) = [0.002, 0.412]  (vs GT 12/28 = 0.4286!)
  Yet v22D inherited the stale 1.20x multiplier from DINOv2 (v21C/v21E) — injecting +20%
  systematic odometry overshoot (0.385-0.503p drift) on EVERY step!

Tests 4 paired controllers on frozen v22B ResNet-50 S3 (ZERO retraining, exact 25.00 cm 20-goal suite):
  1. v22e_fwd_overlap_H12_self_100  (fwd_overlap + pure 1.00 * u_phi(a))
  2. v22e_rev_zero_oob_H12_self_100 (rev_zero_oob + pure 1.00 * u_phi(a))
  3. v22e_rev_zero_oob_H12_oracle   (rev_zero_oob + oracle cx,cy — completes 2x2 table w/ v22D 74.55%)
  4. v22e_fwd_overlap_H12_vcorr     (fwd_overlap + Mac #16 causal masked_phase_corr_using_M(F) for u_real,
                                     1.00 * u_phi(a) inside MPPI rollout — tests BG-pan robustness!)

Outputs in results_v22e/:
  - local_v22e_episodes.csv
  - local_v22e_mppi.csv
  - local_v22e_paired_stats.csv
  - local_v22e_dashboard.png
"""

import gc
import math
import os
import sys
import time

import cv2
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
    GT_SHIFT_PATCH,
    PCA_DIM,
    GRID_SZ,
    E_REP,
)
from run_v21d_local_ego_odometry_mppi import warp_mask_zeros, PATCH_PX
from run_v22b_local_cnn_vs_vit_moving_cam import get_norm_stats, RESNET_ID, CNN_IMG_SZ
from run_v22d_local_resnet50_mppi_unlock import (
    fwd_overlap_cost_parts,
    rev_zero_oob_cost_parts,
    E_TW12,
    PEAK_THR,
)

OUT_DIR = "results_v22e"
V21E_EP_CSV = os.path.join("results_v21e", "local_v21e_episodes.csv")
V22B_EP_CSV = os.path.join("results_v22b", "local_v22b_episodes.csv")
V22D_EP_CSV = os.path.join("results_v22d", "local_v22d_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

HANNING_WIN = cv2.createHanningWindow((IMG_HI, IMG_HI), cv2.CV_32F)


def masked_phase_corr_cam_shift(prev_chw, cur_chw, prev_mask_12, cur_mask_12, zero_bias_xy=(0.0, 0.0)):
    """Strictly causal Mac #16 masked_phase_corr_using_M(F) returning estimated camera pan (dcx_px, dcy_px)."""
    gp = (0.299 * prev_chw[0] + 0.587 * prev_chw[1] + 0.114 * prev_chw[2]).astype(np.float32)
    gc_ = (0.299 * cur_chw[0] + 0.587 * cur_chw[1] + 0.114 * cur_chw[2]).astype(np.float32)
    # Dilated union of foreground masks in 12x12 grid, upsampled to 336x336
    m_union = torch.maximum(prev_mask_12.float(), cur_mask_12.float())
    m_bin = (m_union > 0.25).float()
    m_dil = F.max_pool2d(m_bin, kernel_size=3, stride=1, padding=1)
    m_up = F.interpolate(m_dil, size=(IMG_HI, IMG_HI), mode="nearest")[0, 0].cpu().numpy()
    bg_keep = (m_up < 0.5).astype(np.float32)
    if bg_keep.sum() < 1000.0:
        bg_keep = np.ones((IMG_HI, IMG_HI), dtype=np.float32)

    gp_mean = float((gp * bg_keep).sum() / bg_keep.sum())
    gc_mean = float((gc_ * bg_keep).sum() / bg_keep.sum())
    gp_in = (gp - gp_mean) * bg_keep
    gc_in = (gc_ - gc_mean) * bg_keep
    (sx, sy), resp = cv2.phaseCorrelate(gp_in, gc_in, HANNING_WIN)
    # Camera shift = -(image content shift), corrected by zero-shift OpenCV origin bias
    dcx = -(float(sx) - float(zero_bias_xy[0]))
    dcy = -(float(sy) - float(zero_bias_xy[1]))
    return dcx, dcy, float(resp)


@torch.no_grad()
def plan_mppi_v22e(model, f_prev, f_cur, f_goal, m_goal, u_real, mode, state_dict,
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
                    # Exact 1.00x scale (removes stale DINOv2 1.20x hack!)
                    u_cum = u_cum + u_j.float()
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
    return mu[0].cpu().numpy(), m_cur


def render_dashboard(df_mp, out_path):
    r_f100 = df_mp[df_mp["controller"] == "v22e_fwd_overlap_H12_self_100"].iloc[0]
    r_r100 = df_mp[df_mp["controller"] == "v22e_rev_zero_oob_H12_self_100"].iloc[0]
    r_ror = df_mp[df_mp["controller"] == "v22e_rev_zero_oob_H12_oracle"].iloc[0]
    r_vc = df_mp[df_mp["controller"] == "v22e_fwd_overlap_H12_vcorr"].iloc[0]

    lbls = [
        "v21E DINO\nunaligned*", "v22B Res50\nunaligned*",
        "v22D fwd\n1.20x*", "v22D rev\n1.20x*",
        "v22E fwd\n1.00x", "v22E rev\n1.00x",
        "v22E fwd\nvcorr", "v22D fwd\noracle*", "v22E rev\noracle",
    ]
    tip_vals = [
        21.62, 38.85, 45.55, 52.19,
        float(r_f100["tip_dist_reduction_pct"]),
        float(r_r100["tip_dist_reduction_pct"]),
        float(r_vc["tip_dist_reduction_pct"]),
        74.55,
        float(r_ror["tip_dist_reduction_pct"]),
    ]
    jnt_vals = [
        76.02, 58.46, 44.18, 36.17,
        float(r_f100["final_joint_err_deg"]),
        float(r_r100["final_joint_err_deg"]),
        float(r_vc["final_joint_err_deg"]),
        24.09,
        float(r_ror["final_joint_err_deg"]),
    ]
    odom_vals = [
        0.0, 0.498, 0.503, 0.385,
        float(r_f100["mean_odom_err_patch"]),
        float(r_r100["mean_odom_err_patch"]),
        float(r_vc["mean_odom_err_patch"]),
        0.0, 0.0,
    ]
    cols = ["#94a3b8", "#38bdf8", "#fbbf24", "#f59e0b", "#10b981", "#059669", "#8b5cf6", "#0f766e", "#115e59"]

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.8))
    fig.suptitle(
        "JEPA v22E: Exact 1.00x ResNet-50 Odometry & Causal Phase-Corr on Moving-Cam reacher-hard (25.00 cm Paired)",
        fontsize=12.2, fontweight="bold",
    )

    ax0 = axes[0]
    b0 = ax0.bar(lbls, tip_vals, color=cols, edgecolor="#111827")
    ymax0 = max(88.0, max(tip_vals) * 1.18)
    ax0.set_ylim(0, ymax0)
    for r in b0:
        h = r.get_height()
        ax0.text(r.get_x() + r.get_width() / 2, h + ymax0 * 0.015, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax0.tick_params(axis="x", rotation=22, labelsize=7.2)
    ax0.set_ylabel("Tip Distance Reduction % (↑)")
    ax0.set_title("Tip Dist Red % Progression")
    ax0.grid(axis="y", alpha=0.35)

    ax1 = axes[1]
    b1 = ax1.bar(lbls, jnt_vals, color=cols, edgecolor="#111827")
    ymax1 = max(92.0, max(jnt_vals) * 1.20)
    ax1.set_ylim(0, ymax1)
    for r in b1:
        h = r.get_height()
        ax1.text(r.get_x() + r.get_width() / 2, h + ymax1 * 0.015, f"{h:.1f}°", ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax1.tick_params(axis="x", rotation=22, labelsize=7.2)
    ax1.set_ylabel("Final Joint Error (° ↓)")
    ax1.set_title("Final Joint Error (°)")
    ax1.grid(axis="y", alpha=0.35)

    ax2 = axes[2]
    o_lbls = ["v22D fwd\n1.20x*", "v22D rev\n1.20x*", "v22E fwd\n1.00x", "v22E rev\n1.00x", "v22E fwd\nvcorr"]
    o_vals = [0.503, 0.385, float(r_f100["mean_odom_err_patch"]), float(r_r100["mean_odom_err_patch"]), float(r_vc["mean_odom_err_patch"])]
    o_cols = ["#fbbf24", "#f59e0b", "#10b981", "#059669", "#8b5cf6"]
    b2 = ax2.bar(o_lbls, o_vals, color=o_cols, edgecolor="#111827")
    ymax2 = max(0.75, max(o_vals) * 1.28)
    ax2.set_ylim(0, ymax2)
    for r in b2:
        h = r.get_height()
        ax2.text(r.get_x() + r.get_width() / 2, h + ymax2 * 0.018, f"{h:.3f}p", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax2.tick_params(axis="x", rotation=16, labelsize=8.0)
    ax2.set_ylabel("Mean Odometry Error (patches ↓)")
    ax2.set_title("Causal Odometry Drift (1.20x vs 1.00x vs vcorr)")
    ax2.grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v22E EXACT 1.00x ODOMETRY & CAUSAL MASKED PHASE-CORR ({amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | OpenCV: {cv2.__version__}", flush=True)

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["val_bgs"]], axis=0)

    pck = torch.load(os.path.join("results_v22b", "v22b_pca96_resnet50_s3.pt"), map_location=device, weights_only=False)
    pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
    mdl = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    ck = torch.load(os.path.join("results_v22b", "v22b_resnet50_ego_l1_005_cf_seed0.pt"), map_location="cpu", weights_only=False)
    mdl.load_state_dict(ck["model_state"])
    mdl.eval()
    print(f"Loaded frozen v22b_resnet50_ego_l1_005_cf_seed0.pt ({count_params_m(mdl):.3f}M, PCA scale={sc:.4f})", flush=True)

    # Sanity Check 1: Shift head 1.00x calibration vs GT_SHIFT_PATCH
    with torch.no_grad():
        ux = mdl.predict_shift(torch.tensor([[1.0, 0.0]], device=device))[0].cpu().numpy()
        uy = mdl.predict_shift(torch.tensor([[0.0, 1.0]], device=device))[0].cpu().numpy()
    print(f"[SHIFT HEAD 1.00x] u(+x)={ux.round(4)} | u(+y)={uy.round(4)} | GT={GT_SHIFT_PATCH:.4f} patches", flush=True)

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
    print(f"[TASK SUITE CHECKSUM] mean_init_tip_dist_cm={mean_d0:.2f} (ref v21E/v22B/v22D: 25.00 cm)", flush=True)
    assert abs(mean_d0 - 25.00) < 0.05

    # Sanity Check 2: OpenCV 5.1.0 zero-shift origin bias & masked_phase_corr (+12, -8) calibration
    _, qg0, _, _, cg0 = e_tasks[0]
    e_reset(qg0[0], qg0[1])
    im0, _ = render_raw(val_bgs, cg0, 0, PAD / 2.0, PAD / 2.0)
    im1, _ = render_raw(val_bgs, cg0, 0, PAD / 2.0 + 12.0, PAD / 2.0 - 8.0)
    g0 = (0.299 * im0[0] + 0.587 * im0[1] + 0.114 * im0[2]).astype(np.float32)
    (bx, by), _ = cv2.phaseCorrelate(g0 - g0.mean(), g0 - g0.mean(), HANNING_WIN)
    zero_bias = (float(bx), float(by))
    f0_cal = encode_resnet12(im0[None])
    m0_cal = compute_ego_res_mask(mdl, f0_cal, f0_cal, fast_4=False)
    dx_rec, dy_rec, resp_cal = masked_phase_corr_cam_shift(im0, im1, m0_cal, m0_cal, zero_bias_xy=zero_bias)
    err_cal = math.hypot(dx_rec - 12.0, dy_rec - (-8.0))
    print(
        f"[VCORR CAL] zero_bias=({bx:.4f},{by:.4f}) | target=(12.00,-8.00) | recovered=({dx_rec:.2f},{dy_rec:.2f}) "
        f"| err={err_cal:.3f}px | resp={resp_cal:.3f}",
        flush=True,
    )
    assert err_cal < 0.5, f"masked_phase_corr calibration failed! err={err_cal:.3f}px"
    print("[VCORR CAL PASS] OpenCV 5.1.0 masked_phase_corr exact to <0.5 px!", flush=True)

    e_gf12 = encode_resnet12(np.stack(e_gframes))
    gm = compute_ego_res_mask(mdl, e_gf12, e_gf12, fast_4=False)
    ones1 = torch.ones((1, 1, GRID_SZ, GRID_SZ), device=device, dtype=torch.float32)

    ep_csv = os.path.join(OUT_DIR, "local_v22e_episodes.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v22e_mppi.csv")
    done_ep = load_done_keys(ep_csv, ["controller", "ep"])

    for cname, mode in [
        ("v22e_fwd_overlap_H12_self_100", "fwd_overlap_self100"),
        ("v22e_rev_zero_oob_H12_self_100", "rev_zero_oob_self100"),
        ("v22e_rev_zero_oob_H12_oracle", "rev_zero_oob_oracle"),
        ("v22e_fwd_overlap_H12_vcorr", "fwd_overlap_vcorr"),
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
            fr_prev_np, _ = render_raw(val_bgs, cl, 0, cx, cy)
            fp = encode_resnet12(fr_prev_np[None])
            fc = fp.clone()
            prev_m_cur = compute_ego_res_mask(mdl, fp, fc, fast_4=False)
            mg_ep = gm[idx:idx + 1]
            mg_ep_sum = float(mg_ep.sum().item()) + 1e-6
            pst = {}
            u_errs, surv_masses, cam_disps = [], [], []
            for t in range(20):
                act, m_cur_t = plan_mppi_v22e(
                    mdl, fp, fc, e_gf12[idx:idx + 1], mg_ep, u_real, mode, pst, cur_cxy=(cx, cy)
                )
                st = e_step(act)
                cx, cy = step_cam_xy_v21c(cx, cy, act)
                frn, _ = render_raw(val_bgs, cl, t + 1, cx, cy)
                fn_lat = encode_resnet12(frn[None])
                with torch.no_grad():
                    a_t = torch.from_numpy(act[None]).to(device=device, dtype=torch.float32)
                    if mode == "fwd_overlap_vcorr":
                        m_next = compute_ego_res_mask(mdl, fc, fn_lat, fast_4=False)
                        dcx_px, dcy_px, _ = masked_phase_corr_cam_shift(
                            fr_prev_np, frn, m_cur_t, m_next, zero_bias_xy=zero_bias
                        )
                        u_step = torch.tensor([[dcx_px / PATCH_PX, dcy_px / PATCH_PX]], device=device, dtype=torch.float32)
                        u_real = u_real + u_step
                        prev_m_cur = m_next
                    else:
                        u_real = u_real + mdl.predict_shift(a_t)
                    u_gt_np = np.array([(cx - PAD / 2.0) / PATCH_PX, (cy - PAD / 2.0) / PATCH_PX], dtype=np.float32)
                    u_gt_t = torch.from_numpy(u_gt_np[None]).to(device=device, dtype=torch.float32)
                    fov_live = warp_mask_zeros(ones1, -u_gt_t)
                    surv_masses.append(float((mg_ep * fov_live).sum().item() / mg_ep_sum))
                cam_disps.append(float(np.linalg.norm(u_gt_np)))
                u_errs.append(float(np.linalg.norm(u_real[0].cpu().numpy() - u_gt_np)))
                hd.append(float(np.linalg.norm(st[4:6] - stg[4:6])))
                fr_prev_np = frn
                fp, fc = fc, fn_lat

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
                "mean_odom_err_patch": round(float(np.mean(u_errs)), 3) if not mode.endswith("_oracle") else 0.0,
            })
            if (idx + 1) % 5 == 0 or idx == 19:
                print(
                    f"  [ep {idx:2d}/19] d={d0*100:.1f}->{hd[-1]*100:.1f}cm ({tip_red_ep:.1f}%) | "
                    f"jnt={fje_ep:.1f}° | odom={np.mean(u_errs):.3f}p | disp={np.mean(cam_disps):.2f}p | "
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

    rng_boot = np.random.default_rng(2026225)
    stat_rows = []
    df_v21e = pd.read_csv(V21E_EP_CSV) if os.path.exists(V21E_EP_CSV) else None
    df_v22b = pd.read_csv(V22B_EP_CSV) if os.path.exists(V22B_EP_CSV) else None
    df_v22d = pd.read_csv(V22D_EP_CSV) if os.path.exists(V22D_EP_CSV) else None
    for ca in ["v22e_fwd_overlap_H12_self_100", "v22e_rev_zero_oob_H12_self_100", "v22e_fwd_overlap_H12_vcorr"]:
        if df_v21e is not None:
            stat_rows.append(boot_pair(df_ep_all, ca, df_v21e, "v21e_unaligned_baseline", rng_boot))
        if df_v22b is not None:
            stat_rows.append(boot_pair(df_ep_all, ca, df_v22b, "v22b_resnet50_unaligned_mppi", rng_boot))
        if df_v22d is not None:
            stat_rows.append(boot_pair(df_ep_all, ca, df_v22d, "v22d_fwd_overlap_H12_self", rng_boot))
            stat_rows.append(boot_pair(df_ep_all, ca, df_v22d, "v22d_rev_zero_oob_H12_self", rng_boot))
            stat_rows.append(boot_pair(df_ep_all, ca, df_v22d, "v22d_fwd_overlap_H12_oracle", rng_boot))
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v22e_paired_stats.csv"), index=False)
    print("\n--- PAIRED 10K BOOTSTRAP vs v21E, v22B, & v22D ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)

    render_dashboard(df_mp, os.path.join(OUT_DIR, "local_v22e_dashboard.png"))

    del env_e, mdl, resnet_model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== v22E COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print(df_mp.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
