"""JEPA v22B (Local RTX 5070 Ti — Strictly-Local CNN vs. ViT Global Attention on Moving-Camera reacher-hard):
Directly tests the smoking-gun hypothesis from v22A:
  Even after P=28 pre-encoder phase-locking eliminated 48-99% of static shift error, frozen DINOv2 L4
  still stayed pinned at bg_to_ctrl_far12 = 0.378-0.399 because ViT global self-attention leaks
  arm motion into far background patches!

By contrast, a strictly-local pretrained CNN (microsoft/resnet-50 Stage 3, verified corner_bleed=0.000000)
cannot attend across the frame — background tokens far from the moving arm stay 100% invariant.

Stages:
  1. Zero-training architectural diagnostic (20 real photo pairs, diag_rng=20262211):
     DINOv2 L4 vs ConvNeXt-Tiny Stage 2 vs ResNet-50 Stage 3 on:
       (a) Arm-only far-field attention bleed (static camera, moving arm)
       (b) Camera shift-equivariance MSE at (12,-8) and (20,-16) px (NO phase-locking)
  2. Exact v21C 1,100-ep moving-camera dataset extraction with frozen ResNet-50 Stage 3 -> PCA-96 -> 12x12.
  3. Train exact EgoFactorizedSpatialViTWM2Frame (seed 0, 35 ep, lambda_l1=0.05, CF w_floor=1.0, alpha=8.0)
     + 3-way mask bleed audit (int8 / full12 / far12) vs v21C (0.4145 / 0.3925 / 0.3775) & v22A (0.3987).
  4. Exact paired 20-goal 25.00 cm moving-camera MPPI shootout vs v21E:
     - v22b_resnet50_unaligned_mppi    (mode="unaligned")
     - v22b_resnet50_ego_comp_self_120 (mode="ego_comp_self_120")

Outputs in results_v22b/:
  - local_v22b_arch_diag.csv
  - local_v22b_mask_audit.csv
  - local_v22b_ego_masks.png
  - local_v22b_episodes.csv
  - local_v22b_mppi.csv
  - local_v22b_paired_stats.csv
  - local_v22b_dashboard.png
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
from transformers import AutoImageProcessor, AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v21b_local_ego_factorized import (
    EgoFactorizedSpatialViTWM2Frame,
    compute_cf_mask,
    compute_ego_res_mask,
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
    PCA_DIM,
    GRID_SZ,
    DINO_LAYER,
    DINO_MODEL_ID,
    E_TR,
    E_TE,
    E_TOT,
    E_LEN,
    E_REP,
    LAMBDA_L1,
)
from run_v21d_local_ego_odometry_mppi import warp_mask_zeros, PATCH_PX
from run_v21e_local_reward_hack_fix import plan_mppi_v21e
from run_v22a_local_subpatch_phaselock import warp_feat_12, score_mask_3way_v22a

OUT_DIR = "results_v22b"
V21E_EP_CSV = os.path.join("results_v21e", "local_v21e_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

RESNET_ID = "microsoft/resnet-50"
CONVNEXT_ID = "facebook/convnext-tiny-224"
CNN_IMG_SZ = 384
SEED = 0

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def get_norm_stats(model_id, dev, dtype):
    try:
        proc = AutoImageProcessor.from_pretrained(model_id)
        mean = getattr(proc, "image_mean", None) or [0.485, 0.456, 0.406]
        std = getattr(proc, "image_std", None) or [0.229, 0.224, 0.225]
    except Exception:
        mean = [0.485, 0.456, 0.406]
        std = [0.229, 0.224, 0.225]
    return (
        torch.tensor(mean, device=dev, dtype=dtype).view(1, 3, 1, 1),
        torch.tensor(std, device=dev, dtype=dtype).view(1, 3, 1, 1),
    )


def render_dashboard(df_diag, df_mask, df_mp, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(17.6, 5.7))
    fig.suptitle(
        "JEPA v22B: Strictly-Local CNN (ResNet-50 S3) vs. ViT Global Attention (DINOv2 L4) on Moving-Cam reacher-hard",
        fontsize=12.0, fontweight="bold",
    )

    # Panel 1: Architectural Diagnostic (arm-only far12 bleed & shift MSE)
    ax0 = axes[0]
    b_order = ["dinov2_L4", "convnext_tiny_S2", "resnet50_S3"]
    b_lbls = ["DINOv2\nL4 (ViT)", "ConvNeXt\nTiny S2", "ResNet-50\nS3 (CNN)"]
    x0 = np.arange(len(b_order))
    w0 = 0.26
    sub_arm = df_diag.set_index("backbone").loc[b_order]
    v_bleed = sub_arm["arm_far12_bleed_ratio"].to_numpy()
    v_s12 = sub_arm["shift_12_8_mse"].to_numpy()
    v_s20 = sub_arm["shift_20_16_mse"].to_numpy()
    b0a = ax0.bar(x0 - w0, v_bleed, width=w0, color="#ef4444", edgecolor="#111827", label="Arm far12 bleed")
    b0b = ax0.bar(x0, v_s12, width=w0, color="#3b82f6", edgecolor="#111827", label="Shift (12,-8) MSE")
    b0c = ax0.bar(x0 + w0, v_s20, width=w0, color="#0d9488", edgecolor="#111827", label="Shift (20,-16) MSE")
    ymax0 = max(0.35, float(max(v_bleed.max(), v_s12.max(), v_s20.max())) * 1.38)
    ax0.set_ylim(0, ymax0)
    for bars in (b0a, b0b, b0c):
        for r in bars:
            h = r.get_height()
            ax0.text(r.get_x() + r.get_width() / 2, h + ymax0 * 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax0.set_xticks(x0)
    ax0.set_xticklabels(b_lbls, fontsize=8.3)
    ax0.set_ylabel("Bleed Ratio / Shift MSE (↓ better)")
    ax0.set_title("Stage 1: Zero-Training Arch Diagnostic")
    ax0.legend(loc="upper right", frameon=True, fontsize=7.0)
    ax0.grid(axis="y", alpha=0.35)

    # Panel 2: 3-Way Mask Bleed (v21C vs v22A vs v22B)
    ax1 = axes[1]
    metrics = ["bg_to_ctrl_int8", "bg_to_ctrl_full12", "bg_to_ctrl_far12"]
    m_lbls = ["int8", "full12", "far12"]
    xm = np.arange(3)
    wm = 0.25
    v21c_vals = [0.4145, 0.3925, 0.3775]
    v22a_vals = [0.4402, 0.4214, 0.3987]
    row_b = df_mask[df_mask["arm_mask"] == "v22b_M_ego_res"].iloc[0]
    v22b_vals = [float(row_b[m]) for m in metrics]
    bm1 = ax1.bar(xm - wm, v21c_vals, width=wm, color="#f4a261", edgecolor="#111827", label="v21C DINOv2 L4")
    bm2 = ax1.bar(xm, v22a_vals, width=wm, color="#64748b", edgecolor="#111827", label="v22A DINOv2 P=28")
    bm3 = ax1.bar(xm + wm, v22b_vals, width=wm, color="#10b981", edgecolor="#111827", label="v22B ResNet-50 S3")
    ax1.axhline(0.15, color="#dc2626", linestyle="--", linewidth=1.4, label="Target ≤ 0.15")
    ymax1 = max(0.55, max(v21c_vals + v22a_vals + v22b_vals) * 1.28)
    ax1.set_ylim(0, ymax1)
    for bars in (bm1, bm2, bm3):
        for r in bars:
            h = r.get_height()
            ax1.text(r.get_x() + r.get_width() / 2, h + ymax1 * 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(m_lbls, fontsize=8.8)
    ax1.set_ylabel("BG / Ctrl Mask Ratio (↓)")
    ax1.set_title("Moving-Cam Mask Bleed Floor")
    ax1.legend(loc="upper right", frameon=True, fontsize=6.8)
    ax1.grid(axis="y", alpha=0.35)

    # Panel 3: Paired 20-Goal MPPI (v21E vs v22B)
    ax2 = axes[2]
    row_un = df_mp[df_mp["controller"] == "v22b_resnet50_unaligned_mppi"].iloc[0]
    row_ec = df_mp[df_mp["controller"] == "v22b_resnet50_ego_comp_self_120"].iloc[0]
    p_lbls = ["v21E\nunaligned*", "v21E\ncent self*", "v22B Res50\nunaligned", "v22B Res50\ncent self"]
    tip_vals = [21.62, 8.35, float(row_un["tip_dist_reduction_pct"]), float(row_ec["tip_dist_reduction_pct"])]
    jnt_vals = [76.02, 59.04, float(row_un["final_joint_err_deg"]), float(row_ec["final_joint_err_deg"])]
    x2 = np.arange(4)
    w2 = 0.35
    bt = ax2.bar(x2 - w2 / 2, tip_vals, width=w2, color=["#94a3b8", "#64748b", "#0ea5e9", "#10b981"], edgecolor="#111827", label="Tip Dist Red % (↑)")
    ymax2 = max(48.0, max(tip_vals) * 1.40)
    ax2.set_ylim(0, ymax2)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(p_lbls, fontsize=7.6)
    ax2.set_ylabel("Tip Distance Reduction % (↑)")
    ax2.set_title("Paired 20-Goal MPPI (25.00 cm)")
    ax2.grid(axis="y", alpha=0.35)
    for r in bt:
        h = r.get_height()
        ax2.text(r.get_x() + r.get_width() / 2, h + ymax2 * 0.018, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax2_r = ax2.twinx()
    bj = ax2_r.bar(x2 + w2 / 2, jnt_vals, width=w2, color="#cbd5e1", edgecolor="#111827", hatch="//", label="Joint Err (° ↓)")
    ax2_r.set_ylim(0, max(108.0, max(jnt_vals) * 1.38))
    ax2_r.set_ylabel("Final Joint Error (° ↓)")
    for r in bj:
        h = r.get_height()
        ax2_r.text(r.get_x() + r.get_width() / 2, h + 1.8, f"{h:.1f}°", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, fontsize=7.0, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v22B STRICTLY-LOCAL CNN (RESNET-50 S3) VS VIT ON MOVING-CAM reacher-hard ({amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    train_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["train_bgs"]], axis=0)
    val_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["val_bgs"]], axis=0)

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

    diag_csv = os.path.join(OUT_DIR, "local_v22b_arch_diag.csv")
    pca_path = os.path.join(OUT_DIR, "v22b_pca96_resnet50_s3.pt")
    ckpt_path = os.path.join(OUT_DIR, "v22b_resnet50_ego_l1_005_cf_seed0.pt")
    mask_csv = os.path.join(OUT_DIR, "local_v22b_mask_audit.csv")
    mask_png = os.path.join(OUT_DIR, "local_v22b_ego_masks.png")

    fast_resume = all(os.path.exists(p) for p in [diag_csv, pca_path, ckpt_path, mask_csv, mask_png])

    # ---- STAGE 1: Zero-Training Architectural Diagnostic ----
    if not fast_resume:
        print("\n--- STAGE 1: Zero-Training Arch Diagnostic (DINOv2 L4 vs ConvNeXt-Tiny S2 vs ResNet-50 S3) ---", flush=True)
        dino_mean, dino_std = get_norm_stats(DINO_MODEL_ID, device, amp_dtype)
        cnx_mean, cnx_std = get_norm_stats(CONVNEXT_ID, device, amp_dtype)
        res_mean, res_std = get_norm_stats(RESNET_ID, device, amp_dtype)

        dino_m = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
        cnx_m = AutoModel.from_pretrained(CONVNEXT_ID, dtype=amp_dtype).to(device).eval()
        res_m = AutoModel.from_pretrained(RESNET_ID, dtype=amp_dtype).to(device).eval()
        for mm in (dino_m, cnx_m, res_m):
            for p_ in mm.parameters():
                p_.requires_grad = False

        @torch.no_grad()
        def enc_diag_dino(np_imgs):
            x = torch.from_numpy(np_imgs).to(device=device, dtype=amp_dtype)
            o24 = dino_m(pixel_values=(x - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
            g24 = o24.float().reshape(o24.shape[0], 24, 24, 768).permute(0, 3, 1, 2)
            return F.avg_pool2d(g24, 2, 2).contiguous()

        @torch.no_grad()
        def enc_diag_cnx(np_imgs):
            x = torch.from_numpy(np_imgs).to(device=device, dtype=amp_dtype)
            x384 = F.interpolate(x, size=(CNN_IMG_SZ, CNN_IMG_SZ), mode="bilinear", align_corners=False)
            g48 = cnx_m(pixel_values=(x384 - cnx_mean) / cnx_std, output_hidden_states=True).hidden_states[2].float()
            return F.avg_pool2d(g48, 4, 4).contiguous()

        @torch.no_grad()
        def enc_diag_res(np_imgs):
            x = torch.from_numpy(np_imgs).to(device=device, dtype=amp_dtype)
            x384 = F.interpolate(x, size=(CNN_IMG_SZ, CNN_IMG_SZ), mode="bilinear", align_corners=False)
            g24 = res_m(pixel_values=(x384 - res_mean) / res_std, output_hidden_states=True).hidden_states[3].float()
            return F.avg_pool2d(g24, 2, 2).contiguous()

        env_e.reset()
        diag_rng = np.random.default_rng(20262211)
        pairs_arm = []
        pairs_s12 = []
        pairs_s20 = []
        for _ in range(20):
            cfg = sample_bg_motion_v21c(diag_rng, len(val_bgs))
            q0 = float(diag_rng.uniform(-math.pi, math.pi))
            q1 = float(diag_rng.uniform(-2.0, 2.0))
            e_reset(q0, q1)
            im0, mk0 = render_raw(val_bgs, cfg, 0, 112.0, 112.0)
            im_s12, _ = render_raw(val_bgs, cfg, 0, 112.0 + 12.0, 112.0 - 8.0)
            im_s20, _ = render_raw(val_bgs, cfg, 0, 112.0 + 20.0, 112.0 - 16.0)
            act_d = diag_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            for _s in range(3):
                e_step(act_d)
            im1, mk1 = render_raw(val_bgs, cfg, 0, 112.0, 112.0)
            fg_union = np.maximum(mk0, mk1).astype(np.float32)
            pairs_arm.append((im0, im1, fg_union))
            pairs_s12.append((im0, im_s12))
            pairs_s20.append((im0, im_s20))

        diag_rows = []
        for bname, efn in [("dinov2_L4", enc_diag_dino), ("convnext_tiny_S2", enc_diag_cnx), ("resnet50_S3", enc_diag_res)]:
            bleeds, s12s, s20s = [], [], []
            for (im0, im1, fgu), (_, is12), (_, is20) in zip(pairs_arm, pairs_s12, pairs_s20):
                fs = efn(np.stack([im0, im1, is12, is20], axis=0))
                f0, f1, f12, f20 = fs[0:1], fs[1:2], fs[2:3], fs[3:4]
                # (a) Arm-only far12 bleed ratio
                diff_map = (f1 - f0).abs().mean(dim=1)[0].cpu().numpy()
                fg12 = F.avg_pool2d(torch.from_numpy(fgu).unsqueeze(0).unsqueeze(0), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze().numpy()
                fg_bin = (fg12 > 0.05).astype(np.float32)
                fg_dil = F.max_pool2d(torch.from_numpy(fg_bin).unsqueeze(0).unsqueeze(0), 3, 1, 1).squeeze().numpy() > 0.5
                fm = fg12 > 0.05
                bm_far = (~fg_dil) & (fg12 < 0.02)
                if fm.any() and bm_far.any():
                    bleeds.append(float(diff_map[bm_far].mean() / (diff_map[fm].mean() + 1e-8)))
                # (b) Shift MSE * 100
                f0n = F.normalize(f0, dim=1)
                f12w = warp_feat_12(F.normalize(f12, dim=1), -12.0 / PATCH_PX, 8.0 / PATCH_PX)
                f20w = warp_feat_12(F.normalize(f20, dim=1), -20.0 / PATCH_PX, 16.0 / PATCH_PX)
                s12s.append(float((f0n[:, :, 2:-2, 2:-2] - f12w[:, :, 2:-2, 2:-2]).pow(2).mean().item()) * 100.0)
                s20s.append(float((f0n[:, :, 2:-2, 2:-2] - f20w[:, :, 2:-2, 2:-2]).pow(2).mean().item()) * 100.0)
            row = {
                "backbone": bname,
                "arm_far12_bleed_ratio": round(float(np.mean(bleeds)), 5),
                "shift_12_8_mse": round(float(np.mean(s12s)), 5),
                "shift_20_16_mse": round(float(np.mean(s20s)), 5),
            }
            print("  [ARCH DIAG]", row, flush=True)
            diag_rows.append(row)
        df_diag = pd.DataFrame(diag_rows)
        df_diag.to_csv(diag_csv, index=False)

        del dino_m, cnx_m
        gc.collect()
        torch.cuda.empty_cache()
        resnet_model = res_m
    else:
        print("\n--- FAST RESUME: Stages 1-3 already cached on disk ---", flush=True)
        df_diag = pd.read_csv(diag_csv)
        res_mean, res_std = get_norm_stats(RESNET_ID, device, amp_dtype)
        resnet_model = AutoModel.from_pretrained(RESNET_ID, dtype=amp_dtype).to(device).eval()
        for p_ in resnet_model.parameters():
            p_.requires_grad = False

    @torch.no_grad()
    def encode_resnet_raw24(frames_336_np):
        x = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        x384 = F.interpolate(x, size=(CNN_IMG_SZ, CNN_IMG_SZ), mode="bilinear", align_corners=False)
        return resnet_model(pixel_values=(x384 - res_mean) / res_std, output_hidden_states=True).hidden_states[3].float()

    # ---- STAGE 2 & 3: ResNet-50 S3 Extraction + Training + 3-Way Mask Audit ----
    if fast_resume:
        pck = torch.load(pca_path, map_location=device, weights_only=False)
        pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
        print(f"Loaded cached v22b_pca96_resnet50_s3.pt (scale={sc:.4f})", flush=True)

        @torch.no_grad()
        def encode_resnet12(frames_336_np):
            g24 = encode_resnet_raw24(frames_336_np).permute(0, 2, 3, 1)  # (B, 24, 24, 1024)
            z24 = (((g24 - pm) @ pp) / sc).permute(0, 3, 1, 2)
            return F.avg_pool2d(z24, kernel_size=2, stride=2).contiguous()

        mdl = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mdl.load_state_dict(ck["model_state"])
        mdl.eval()
        print(f"Loaded cached {os.path.basename(ckpt_path)} ({count_params_m(mdl):.3f}M)", flush=True)
        df_mask = pd.read_csv(mask_csv)
    else:
        print("\n--- STAGE 2: Extracting ResNet-50 Stage-3 Moving-Cam Dataset (1,100 eps, NO phase-lock) ---", flush=True)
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

        if os.path.exists(pca_path):
            pck = torch.load(pca_path, map_location=device, weights_only=False)
            pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
            print(f"Loaded cached v22b_pca96_resnet50_s3.pt (scale={sc:.4f})", flush=True)
        else:
            samp = []
            with torch.no_grad():
                for e in range(0, E_TR, 25):
                    g24 = encode_resnet_raw24(render_ep_raw(e, False)).permute(0, 2, 3, 1).reshape(-1, 1024)
                    samp.append(g24[torch.randperm(g24.shape[0], device=device)[:900]])
                X_s = torch.cat(samp, dim=0)
                pm = X_s.mean(dim=0, keepdim=True)
                _, _, V = torch.pca_lowrank(X_s - pm, q=PCA_DIM, center=False)
                pp = V[:, :PCA_DIM].contiguous()
                sc = float(((X_s - pm) @ pp).std().item()) + 1e-6
            torch.save({"pm": pm.cpu(), "pp": pp.cpu(), "pca_scale": sc}, pca_path)
            print(f"Fit & cached v22b_pca96_resnet50_s3.pt (scale={sc:.4f})", flush=True)

        @torch.no_grad()
        def encode_resnet12(frames_336_np):
            g24 = encode_resnet_raw24(frames_336_np).permute(0, 2, 3, 1)
            z24 = (((g24 - pm) @ pp) / sc).permute(0, 3, 1, 2)
            return F.avg_pool2d(z24, kernel_size=2, stride=2).contiguous()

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

        print("\n--- STAGE 3: Training v22b_resnet50_ego_l1_005_cf_seed0.pt ---", flush=True)
        mdl, tr_sec = train_or_load_ego_wm(
            ckpt_path, SEED, sf_tr_g, e_ac_tr, E_LEN, pm, pp, sc,
            lambda_l1=LAMBDA_L1, use_cf=True, cf_alpha=8.0,
        )
        print(f"  Model ready ({count_params_m(mdl):.3f}M, train_sec={tr_sec:.1f}s)", flush=True)

        if os.path.exists(mask_csv):
            os.remove(mask_csv)
        for lbl, mfn in [("v22b_M_naive", compute_cf_mask), ("v22b_M_ego_res", compute_ego_res_mask)]:
            r = score_mask_3way_v22a(lbl, mfn, mdl, sf_te_g, e_fg12)
            print("  [MASK]", r, flush=True)
            append_csv_row(mask_csv, r)
        df_mask = pd.read_csv(mask_csv)

        vis_eps = [0, 12, 25, 42]
        fig, axes = plt.subplots(3, 4, figsize=(15.5, 11.2))
        fig.suptitle("JEPA v22B (Strictly-Local ResNet-50 Stage-3): Mask Isolation Audit", fontsize=12.5, fontweight="bold")
        with torch.no_grad():
            for ci, er in enumerate(vis_eps):
                ea = E_TR + er
                e_reset(e_qpos[ea, 10, 0], e_qpos[ea, 10, 1])
                cx, cy = float(e_cxy[ea, 10, 0]), float(e_cxy[ea, 10, 1])
                im, _ = render_raw(val_bgs, e_bgs[ea], 10, cx, cy)
                axes[0, ci].imshow(np.clip(im.transpose(1, 2, 0), 0.0, 1.0))
                axes[0, ci].set_title(f"ResNet-50 Ep {er}")
                axes[0, ci].axis("off")
                for ri, (rlbl, mfn) in enumerate([("v22b M_naive", compute_cf_mask), ("v22b M_ego_res", compute_ego_res_mask)], 1):
                    mk = mfn(mdl, sf_te_g[er:er + 1, 9].float(), sf_te_g[er:er + 1, 10].float())
                    mu = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                    axes[ri, ci].imshow(np.clip(im.transpose(1, 2, 0), 0.0, 1.0) * 0.25)
                    axes[ri, ci].imshow(mu, cmap="inferno", alpha=0.82)
                    axes[ri, ci].set_title(rlbl)
                    axes[ri, ci].axis("off")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(mask_png, dpi=140)
        plt.close(fig)
        del sf_res

    # ---- STAGE 4: Exact Paired 20-Goal 25.00 cm Moving-Camera MPPI Shootout vs v21E ----
    env_e.reset()
    print("\n--- STAGE 4: Paired 20-Goal Moving-Cam MPPI (25.00 cm suite, exact v21E planner) ---", flush=True)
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
    print(f"[TASK SUITE CHECKSUM] mean_init_tip_dist_cm={mean_d0:.2f} (ref v21E: 25.00 cm)", flush=True)
    assert abs(mean_d0 - 25.00) < 0.05, f"Task suite checksum mismatch: {mean_d0:.2f}"

    e_gf12 = encode_resnet12(np.stack(e_gframes))
    gm = compute_ego_res_mask(mdl, e_gf12, e_gf12, fast_4=False)
    ones1 = torch.ones((1, 1, GRID_SZ, GRID_SZ), device=device, dtype=torch.float32)

    ep_csv = os.path.join(OUT_DIR, "local_v22b_episodes.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v22b_mppi.csv")
    done_ep = load_done_keys(ep_csv, ["controller", "ep"])

    for cname, mode in [
        ("v22b_resnet50_unaligned_mppi", "unaligned"),
        ("v22b_resnet50_ego_comp_self_120", "ego_comp_self_120"),
    ]:
        print(f"\n--- Running {cname} (mode={mode}) ---", flush=True)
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
                act = plan_mppi_v21e(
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

    if os.path.exists(V21E_EP_CSV):
        df_v21e = pd.read_csv(V21E_EP_CSV)
        rng_boot = np.random.default_rng(2026222)
        stat_rows = []
        for ca, cb in [
            ("v22b_resnet50_unaligned_mppi", "v21e_unaligned_baseline"),
            ("v22b_resnet50_ego_comp_self_120", "v21e_ego_comp_cent_self_120"),
            ("v22b_resnet50_ego_comp_self_120", "v21e_unaligned_baseline"),
        ]:
            a = df_ep_all[df_ep_all["controller"] == ca].set_index("ep").sort_index()
            b = df_v21e[df_v21e["controller"] == cb].set_index("ep").sort_index()
            dt = (a["tip_dist_reduction_pct"] - b["tip_dist_reduction_pct"]).to_numpy(dtype=np.float64)
            dj = (a["final_joint_err_deg"] - b["final_joint_err_deg"]).to_numpy(dtype=np.float64)
            idx = rng_boot.integers(0, len(a), size=(10000, len(a)))
            bt, bj = dt[idx].mean(axis=1), dj[idx].mean(axis=1)
            stat_rows.append({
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
            })
        df_stats = pd.DataFrame(stat_rows)
        df_stats.to_csv(os.path.join(OUT_DIR, "local_v22b_paired_stats.csv"), index=False)
        print("\n--- PAIRED 10K BOOTSTRAP vs v21E ---", flush=True)
        print(df_stats.to_string(index=False), flush=True)

    render_dashboard(df_diag, df_mask, df_mp, os.path.join(OUT_DIR, "local_v22b_dashboard.png"))

    del env_e, mdl, resnet_model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== v22B COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print(df_diag.to_string(index=False), flush=True)
    print(df_mask.to_string(index=False), flush=True)
    print(df_mp.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
