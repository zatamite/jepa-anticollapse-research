"""JEPA v22A (Local RTX 5070 Ti — Sub-Patch Phase-Locking BEFORE Frozen DINOv2):
Directly attacks the 0.38 moving-camera background-bleed floor discovered in v21C-v21E.
Because DINOv2 is NOT shift-equivariant, shifting a camera by 12 px moves background textures
across DINOv2's 14 px patch grid at random fractions — creating aliasing that NO post-hoc
latent warp can undo.

Novel Fix (Strictly Causal — uses ONLY pixels inside the 336x336 camera frame!):
  Before feeding frame I_t into frozen DINOv2, shift I_t by the fractional remainder
  (rx, ry) = wrap_half_period(cam_t - cam_0, P=28.0) px via bilinear grid_sample.
  This locks background textures onto exact integer super-patch (28 px) boundaries!

Stages:
  1. Pre-training diagnostic on 20 static-arm photo pairs (d_cam = (12,-8) and (20,-16) px):
     compares unaligned_v21c vs phaselock_P14 vs phaselock_P28 DINOv2 Layer-4 shift MSE.
  2. Full training (seed 0, 35 ep, lambda_l1=0.05, CF w_floor=1.0) on exact v21C 1,100-ep
     non-clipping moving-camera reacher-hard dataset (rng=20262100, RSZ=560, PAD=224, gain=12px).
  3. 3-way mask bleed audit (int8 / full12 / far12) vs v21C (0.4145 / 0.3925 / 0.3775) + 4x3 grid.
  4. Closed-loop 20-goal moving-cam MPPI on exact v21D/v21E 25.00 cm suite (eg_rng=20262135):
     - v22a_phaselock_oracle_mppi (exact cx-cx0 mod 28)
     - v22a_phaselock_self_mppi   (100% self-supervised: u_self_px += 28*1.20*u_phi(a))
     + 10k paired bootstrap vs results_v21e/local_v21e_episodes.csv (v21e_unaligned_baseline).

Outputs in results_v22a/:
  - local_v22a_phaselock_diag.csv
  - local_v22a_mask_audit.csv
  - local_v22a_ego_masks.png
  - local_v22a_episodes.csv
  - local_v22a_mppi.csv
  - local_v22a_paired_stats.csv
  - local_v22a_dashboard.png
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
    CAM_GAIN,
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

OUT_DIR = "results_v22a"
V21E_EP_CSV = os.path.join("results_v21e", "local_v21e_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 0
PERIOD_PX = 28.0  # 336 / 12 super-patch size
PATCH_PX = IMG_HI / GRID_SZ

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def wrap_half_period(val, period=PERIOD_PX):
    """Maps scalar or array shift into [-period/2, +period/2)."""
    return ((val + 0.5 * period) % period) - 0.5 * period


def phase_lock_shift_rgb(img_chw, rx_px, ry_px):
    """Strictly causal sub-patch pixel shift inside a single (3, H, W) frame via bilinear grid_sample."""
    if abs(rx_px) < 1e-5 and abs(ry_px) < 1e-5:
        return img_chw.astype(np.float32)
    t = torch.from_numpy(img_chw).unsqueeze(0).to(device=device, dtype=torch.float32)
    _, _, H, W = t.shape
    lin_y = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    lin_x = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin_y, lin_x, indexing="ij")
    gx = xx - 2.0 * float(rx_px) / max(W - 1, 1)
    gy = yy - 2.0 * float(ry_px) / max(H - 1, 1)
    out = F.grid_sample(t, torch.stack([gx, gy], dim=-1).unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    return out[0].cpu().numpy().astype(np.float32)


def phase_lock_shift_mask(fg_hw, rx_px, ry_px):
    """Nearest-neighbor shift of (H, W) bool/float foreground mask matching phase_lock_shift_rgb."""
    if abs(rx_px) < 1e-5 and abs(ry_px) < 1e-5:
        return fg_hw.astype(np.float32)
    t = torch.from_numpy(fg_hw.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    _, _, H, W = t.shape
    lin_y = torch.linspace(-1.0, 1.0, H, device=device, dtype=torch.float32)
    lin_x = torch.linspace(-1.0, 1.0, W, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin_y, lin_x, indexing="ij")
    gx = xx - 2.0 * float(rx_px) / max(W - 1, 1)
    gy = yy - 2.0 * float(ry_px) / max(H - 1, 1)
    out = F.grid_sample(t, torch.stack([gx, gy], dim=-1).unsqueeze(0), mode="nearest", padding_mode="zeros", align_corners=True)
    return out[0, 0].cpu().numpy().astype(np.float32)


def warp_feat_12(f_grid, dx_patch, dy_patch):
    N, _, G, _ = f_grid.shape
    lin = torch.linspace(-1.0, 1.0, G, device=f_grid.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    scale = 2.0 / max(G - 1, 1)
    gx = xx.unsqueeze(0) + float(dx_patch) * scale
    gy = yy.unsqueeze(0) + float(dy_patch) * scale
    return F.grid_sample(f_grid.float(), torch.stack([gx, gy], dim=-1), mode="bilinear", padding_mode="border", align_corners=True)


def score_mask_3way_v22a(label, mfn, model, sf_te_g, fg12):
    cv_i, bv_i, cv_f, bv_f, cv_far, bv_far = [], [], [], [], [], []
    fg_t = torch.from_numpy((fg12 > 0.20).astype(np.float32)).reshape(-1, 1, GRID_SZ, GRID_SZ)
    fg_dil = F.max_pool2d(fg_t, kernel_size=3, stride=1, padding=1).reshape(E_TE, E_LEN + 1, GRID_SZ, GRID_SZ).numpy() > 0.5
    with torch.no_grad():
        for t_i in [3, 8, 13, 18, 22]:
            mb = mfn(model, sf_te_g[:, t_i - 1].float(), sf_te_g[:, t_i].float())[:, 0].cpu().numpy()
            for ep in range(E_TE):
                fm_f = fg12[ep, t_i] > 0.20
                bm_f = fg12[ep, t_i] < 0.05
                bm_far = (~fg_dil[ep, t_i]) & bm_f
                if fm_f.any() and bm_f.any():
                    cv_f.append(float(mb[ep][fm_f].mean()))
                    bv_f.append(float(mb[ep][bm_f].mean()))
                if fm_f.any() and bm_far.any():
                    cv_far.append(float(mb[ep][fm_f].mean()))
                    bv_far.append(float(mb[ep][bm_far].mean()))
                fm_i = fm_f[2:-2, 2:-2]
                bm_i = bm_f[2:-2, 2:-2]
                mi = mb[ep][2:-2, 2:-2]
                if fm_i.any() and bm_i.any():
                    cv_i.append(float(mi[fm_i].mean()))
                    bv_i.append(float(mi[bm_i].mean()))
    ci, bi = float(np.mean(cv_i)), float(np.mean(bv_i))
    cf, bf = float(np.mean(cv_f)), float(np.mean(bv_f))
    cfar, bfar = float(np.mean(cv_far)), float(np.mean(bv_far))
    return {
        "arm_mask": label,
        "ctrl_int8": round(ci, 4), "bg_int8": round(bi, 4), "bg_to_ctrl_int8": round(bi / (ci + 1e-8), 4),
        "ctrl_full12": round(cf, 4), "bg_full12": round(bf, 4), "bg_to_ctrl_full12": round(bf / (cf + 1e-8), 4),
        "ctrl_far12": round(cfar, 4), "bg_far12": round(bfar, 4), "bg_to_ctrl_far12": round(bfar / (cfar + 1e-8), 4),
    }


@torch.no_grad()
def plan_mppi_v22a(model, f_prev, f_cur, f_goal, m_goal, state_dict,
                   horizon=10, n_samples=128, iters=3, beta=0.65, init_std=0.70):
    tw = [0.0, 0.0, 0.0, 0.0, 0.20, 0.40, 0.70, 1.10, 1.70, 3.50]
    act_dim = model.act_dim
    dev = f_cur.device
    mu = (
        torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
        if state_dict.get("prev_mu") is not None
        else torch.zeros(horizon, act_dim, device=dev)
    )
    std = torch.full((horizon, act_dim), init_std, device=dev)
    m_cur = compute_ego_res_mask(model, f_prev, f_cur, fast_4=False)
    w_m = ((0.45 * m_cur + m_goal).clamp(max=1.0) ** 1.5)
    w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    best_seq = mu.clone()
    best_val = float("inf")
    for it in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
        if it > 0:
            acts[0] = best_seq
        fp, fc = fp0, fc0
        cost = torch.zeros(n_samples, device=dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                fn = model(fp, fc, acts[:, h])
                fp, fc = fc, fn
                wh = tw[h]
                if wh > 0.0:
                    cost = cost + wh * ((fc.float() - fg).abs() * w_m).mean(dim=(1, 2, 3))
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


def render_dashboard(df_diag, df_mask, df_mp, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.6))
    fig.suptitle(
        "JEPA v22A: Sub-Patch Phase-Locking BEFORE Frozen DINOv2 (Moving-Cam reacher-hard, Layer 4, Seed 0)",
        fontsize=12.2, fontweight="bold",
    )

    # Panel 1: DINOv2 Layer-4 Aliasing MSE Diagnostic
    ax0 = axes[0]
    p_lbls = ["12,-8px\nunaligned", "12,-8px\nP=14", "12,-8px\nP=28", "20,-16px\nunaligned", "20,-16px\nP=14", "20,-16px\nP=28"]
    p_vals = df_diag["dino_l4_shift_mse"].to_numpy()
    p_cols = ["#94a3b8", "#60a5fa", "#10b981", "#64748b", "#3b82f6", "#059669"]
    b0 = ax0.bar(p_lbls, p_vals, color=p_cols, edgecolor="#111827")
    ymax0 = max(0.05, float(p_vals.max()) * 1.28)
    ax0.set_ylim(0, ymax0)
    for r in b0:
        h = r.get_height()
        ax0.text(r.get_x() + r.get_width() / 2, h + ymax0 * 0.02, f"{h:.4f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax0.tick_params(axis="x", labelsize=7.4)
    ax0.set_ylabel("Interior DINOv2 L4 Shift MSE (↓)")
    ax0.set_title("Pre-Encoder Aliasing Diagnostic")
    ax0.grid(axis="y", alpha=0.35)

    # Panel 2: 3-Way Mask Bleed (v21C CF vs v22A Phase-Locked CF)
    ax1 = axes[1]
    metrics = ["bg_to_ctrl_int8", "bg_to_ctrl_full12", "bg_to_ctrl_far12"]
    m_lbls = ["int8", "full12", "far12"]
    xm = np.arange(3)
    w = 0.35
    v21c_vals = [0.4145, 0.3925, 0.3775]
    row_v22 = df_mask[df_mask["arm_mask"] == "v22a_M_ego_res"].iloc[0]
    v22a_vals = [float(row_v22[k]) for k in metrics]
    b1a = ax1.bar(xm - w / 2, v21c_vals, width=w, color="#f4a261", edgecolor="#111827", label="v21C CF (unlocked)")
    b1b = ax1.bar(xm + w / 2, v22a_vals, width=w, color="#10b981", edgecolor="#111827", label="v22A CF (P=28 locked)")
    ax1.axhline(0.15, color="#dc2626", linestyle="--", linewidth=1.4, label="Target ≤ 0.15")
    ymax1 = max(0.56, max(v21c_vals + v22a_vals) * 1.28)
    ax1.set_ylim(0, ymax1)
    for r in list(b1a) + list(b1b):
        h = r.get_height()
        ax1.text(r.get_x() + r.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(xm)
    ax1.set_xticklabels(m_lbls, fontsize=9.0)
    ax1.set_ylabel("BG / Ctrl Mask Ratio (↓)")
    ax1.set_title("Moving-Cam Mask Bleed Floor")
    ax1.legend(loc="upper center", frameon=True, fontsize=7.5)
    ax1.grid(axis="y", alpha=0.35)

    # Panel 3: Paired Closed-Loop MPPI (25.00 cm suite)
    ax2 = axes[2]
    mp_lbls = ["v21E\nunaligned*", "v22A\noracle-lock", "v22A\nself-lock"]
    mp_tip = [
        21.62,
        float(df_mp[df_mp["controller"] == "v22a_phaselock_oracle_mppi"]["tip_dist_reduction_pct"].iloc[0]),
        float(df_mp[df_mp["controller"] == "v22a_phaselock_self_mppi"]["tip_dist_reduction_pct"].iloc[0]),
    ]
    mp_jnt = [
        76.02,
        float(df_mp[df_mp["controller"] == "v22a_phaselock_oracle_mppi"]["final_joint_err_deg"].iloc[0]),
        float(df_mp[df_mp["controller"] == "v22a_phaselock_self_mppi"]["final_joint_err_deg"].iloc[0]),
    ]
    xp = np.arange(3)
    bt = ax2.bar(xp - w / 2, mp_tip, width=w, color=["#f4a261", "#0f766e", "#10b981"], edgecolor="#111827", label="Tip Dist Red % (↑)")
    ymax2 = max(48.0, max(mp_tip) * 1.35)
    ax2.set_ylim(0, ymax2)
    ax2.set_ylabel("Tip Dist Reduction % (↑)")
    ax2.set_xticks(xp)
    ax2.set_xticklabels(mp_lbls, fontsize=8.4)
    ax2.set_title("Paired 20-Goal MPPI (25.00 cm)")
    ax2.grid(axis="y", alpha=0.35)
    for r in bt:
        h = r.get_height()
        ax2.text(r.get_x() + r.get_width() / 2, h + ymax2 * 0.02, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    ax2_r = ax2.twinx()
    bj = ax2_r.bar(xp + w / 2, mp_jnt, width=w, color="#cbd5e1", edgecolor="#111827", hatch="//", label="Joint Err (° ↓)")
    ax2_r.set_ylim(0, max(105.0, max(mp_jnt) * 1.28))
    ax2_r.set_ylabel("Final Joint Error (° ↓)")
    for r in bj:
        h = r.get_height()
        ax2_r.text(r.get_x() + r.get_width() / 2, h + 1.8, f"{h:.1f}°", ha="center", va="bottom", fontsize=7.6, fontweight="bold")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, fontsize=7.4)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v22A SUB-PATCH PHASE-LOCKING BEFORE FROZEN DINOV2 ({amp_dtype}) ===", flush=True)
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

    print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...", flush=True)
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_raw_L4_12(frames_336_np):
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(
            pixel_values=(x336 - dino_mean) / dino_std,
            interpolate_pos_encoding=True,
            output_hidden_states=True,
        ).hidden_states[DINO_LAYER][:, 1:]
        g24 = o24.float().reshape(o24.shape[0], 24, 24, 768).permute(0, 3, 1, 2)
        return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

    # ---- STAGE 1: Pre-Training Aliasing Diagnostic on 20 Static-Arm Pairs ----
    diag_csv = os.path.join(OUT_DIR, "local_v22a_phaselock_diag.csv")
    pca_path = os.path.join(OUT_DIR, "v22a_pca96_L4_phaselock.pt")
    ckpt_path = os.path.join(OUT_DIR, "v22a_phaselock_ego_L4_l1_005_cf_seed0.pt")
    mask_csv = os.path.join(OUT_DIR, "local_v22a_mask_audit.csv")
    mask_png = os.path.join(OUT_DIR, "local_v22a_ego_masks.png")

    fast_resume = all(os.path.exists(p) for p in [diag_csv, pca_path, ckpt_path, mask_csv, mask_png])
    if fast_resume:
        print("\n--- FAST RESUME: Stages 1-3 already cached on disk ---", flush=True)
        df_diag = pd.read_csv(diag_csv)
        pck = torch.load(pca_path, map_location=device, weights_only=False)
        pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
        print(f"Loaded cached v22a_pca96_L4_phaselock.pt (scale={sc:.4f})", flush=True)

        @torch.no_grad()
        def encode_pca12(frames_336_np):
            x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
            o24 = dino_model(
                pixel_values=(x336 - dino_mean) / dino_std,
                interpolate_pos_encoding=True,
                output_hidden_states=True,
            ).hidden_states[DINO_LAYER][:, 1:]
            g24 = (((o24.float() - pm) @ pp) / sc).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
            return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

        mdl = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mdl.load_state_dict(ck["model_state"])
        mdl.eval()
        print(f"Loaded cached {os.path.basename(ckpt_path)} ({count_params_m(mdl):.3f}M)", flush=True)
        df_mask = pd.read_csv(mask_csv)
        sf_L4 = None
    else:
        print("\n--- STAGE 1: Pre-Encoder Sub-Patch Phase-Lock Diagnostic (20 static-arm photo pairs) ---", flush=True)
        diag_rng = np.random.default_rng(20262201)
        diag_rows = []
        for dcx, dcy in [(12.0, -8.0), (20.0, -16.0)]:
            errs = {"unaligned": [], "P14": [], "P28": []}
            rgb_err_p28 = []
            for k in range(20):
                cfg = sample_bg_motion_v21c(diag_rng, len(val_bgs))
                e_reset(float(diag_rng.uniform(-math.pi, math.pi)), float(diag_rng.uniform(-2.0, 2.0)))
                im0, _ = render_raw(val_bgs, cfg, 0, 112.0, 112.0)
                im1, _ = render_raw(val_bgs, cfg, 0, 112.0 + dcx, 112.0 + dcy)

                rx14, ry14 = float(wrap_half_period(dcx, 14.0)), float(wrap_half_period(dcy, 14.0))
                rx28, ry28 = float(wrap_half_period(dcx, 28.0)), float(wrap_half_period(dcy, 28.0))
                im1_p14 = phase_lock_shift_rgb(im1, rx14, ry14)
                im1_p28 = phase_lock_shift_rgb(im1, rx28, ry28)

                # Verify interior pixel alignment for P=28 when net shift d - r == 0
                rem_x28, rem_y28 = int(round(dcx - rx28)), int(round(dcy - ry28))
                if rem_x28 == 0 and rem_y28 == 0:
                    rgb_err_p28.append(float(np.mean((im0[:, 32:-32, 32:-32] - im1_p28[:, 32:-32, 32:-32]) ** 2)))

                f_stack = encode_raw_L4_12(np.stack([im0, im1, im1_p14, im1_p28], axis=0))
                f0, fu, fp14, fp28 = f_stack[0:1], f_stack[1:2], f_stack[2:3], f_stack[3:4]
                f0_n = F.normalize(f0, dim=1)
                fu_n = warp_feat_12(F.normalize(fu, dim=1), -dcx / PATCH_PX, -dcy / PATCH_PX)
                fp14_n = warp_feat_12(F.normalize(fp14, dim=1), -(dcx - rx14) / PATCH_PX, -(dcy - ry14) / PATCH_PX)
                fp28_n = warp_feat_12(F.normalize(fp28, dim=1), -(dcx - rx28) / PATCH_PX, -(dcy - ry28) / PATCH_PX)
                errs["unaligned"].append(float((f0_n[:, :, 2:-2, 2:-2] - fu_n[:, :, 2:-2, 2:-2]).pow(2).mean().item()) * 100.0)
                errs["P14"].append(float((f0_n[:, :, 2:-2, 2:-2] - fp14_n[:, :, 2:-2, 2:-2]).pow(2).mean().item()) * 100.0)
                errs["P28"].append(float((f0_n[:, :, 2:-2, 2:-2] - fp28_n[:, :, 2:-2, 2:-2]).pow(2).mean().item()) * 100.0)

            if rgb_err_p28:
                m_rgb = float(np.mean(rgb_err_p28))
                print(f"  [PIXEL ALIGN SANITY ({dcx:.0f},{dcy:.0f})] interior RGB MSE={m_rgb:.6f}", flush=True)
                assert m_rgb < 0.005, f"Phase-lock RGB sign BUG! MSE={m_rgb:.6f}"
            base_m = float(np.mean(errs["unaligned"]))
            for mode_k in ["unaligned", "P14", "P28"]:
                mv = float(np.mean(errs[mode_k]))
                row = {
                    "shift_px": f"({dcx:.0f},{dcy:.0f})",
                    "mode": mode_k,
                    "dino_l4_shift_mse": round(mv, 5),
                    "reduction_vs_unaligned_pct": round(100.0 * (1.0 - mv / max(base_m, 1e-8)), 1),
                }
                print("  [DIAG]", row, flush=True)
                diag_rows.append(row)
        df_diag = pd.DataFrame(diag_rows)
        df_diag.to_csv(diag_csv, index=False)

        # ---- STAGE 2: Exact v21C 1,100-Ep Trajectory Generation + P=28 Phase-Locked Extraction ----
        print("\n--- STAGE 2: Extracting P=28 Phase-Locked Layer-4 Dataset (1,100 eps) ---", flush=True)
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

        def render_ep_locked(e, with_masks=False):
            bank = train_bgs if e < E_TR else val_bgs
            cfg = e_bgs[e]
            cx0, cy0 = float(e_cxy[e, 0, 0]), float(e_cxy[e, 0, 1])
            ims, mks = [], []
            for t in range(E_LEN + 1):
                e_reset(e_qpos[e, t, 0], e_qpos[e, t, 1])
                cx, cy = float(e_cxy[e, t, 0]), float(e_cxy[e, t, 1])
                im, mk = render_raw(bank, cfg, t, cx, cy)
                rx = float(wrap_half_period(cx - cx0, PERIOD_PX))
                ry = float(wrap_half_period(cy - cy0, PERIOD_PX))
                ims.append(phase_lock_shift_rgb(im, rx, ry))
                if with_masks:
                    mks.append(phase_lock_shift_mask(mk, rx, ry))
            return (np.stack(ims), np.stack(mks)) if with_masks else np.stack(ims)

        if os.path.exists(pca_path):
            pck = torch.load(pca_path, map_location=device, weights_only=False)
            pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
            print(f"Loaded cached v22a_pca96_L4_phaselock.pt (scale={sc:.4f})", flush=True)
        else:
            samp = []
            with torch.no_grad():
                for e in range(0, E_TR, 25):
                    x336 = torch.from_numpy(render_ep_locked(e, False)).to(device=device, dtype=amp_dtype)
                    o24 = dino_model(
                        pixel_values=(x336 - dino_mean) / dino_std,
                        interpolate_pos_encoding=True,
                        output_hidden_states=True,
                    ).hidden_states[DINO_LAYER][:, 1:].reshape(-1, 768).float()
                    samp.append(o24[torch.randperm(o24.shape[0], device=device)[:900]])
                X_s = torch.cat(samp, dim=0)
                pm = X_s.mean(dim=0, keepdim=True)
                _, _, V = torch.pca_lowrank(X_s - pm, q=PCA_DIM, center=False)
                pp = V[:, :PCA_DIM].contiguous()
                sc = float(((X_s - pm) @ pp).std().item()) + 1e-6
            torch.save({"pm": pm.cpu(), "pp": pp.cpu(), "pca_scale": sc}, pca_path)
            print(f"Fit & cached v22a_pca96_L4_phaselock.pt (scale={sc:.4f})", flush=True)

        @torch.no_grad()
        def encode_pca12(frames_336_np):
            x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
            o24 = dino_model(
                pixel_values=(x336 - dino_mean) / dino_std,
                interpolate_pos_encoding=True,
                output_hidden_states=True,
            ).hidden_states[DINO_LAYER][:, 1:]
            g24 = (((o24.float() - pm) @ pp) / sc).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
            return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

        sf_L4 = torch.empty((E_TOT, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), device=device, dtype=torch.float16)
        e_fg12 = np.zeros((E_TE, E_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
        t_ex = time.time()
        with torch.no_grad():
            for e in range(0, E_TOT, 4):
                bs = min(4, E_TOT - e)
                ims = []
                for k in range(bs):
                    ek = e + k
                    if ek >= E_TR:
                        imk, mk = render_ep_locked(ek, True)
                        ims.append(imk)
                        e_fg12[ek - E_TR] = F.avg_pool2d(
                            torch.from_numpy(mk.astype(np.float32)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ
                        ).squeeze(1).numpy()
                    else:
                        ims.append(render_ep_locked(ek, False))
                sf_L4[e:e + bs] = encode_pca12(np.concatenate(ims, axis=0)).reshape(bs, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half()
                if (e + bs) % 200 == 0 or (e + bs) == E_TOT:
                    print(f"  extracted {e+bs}/{E_TOT} ({time.time()-t_ex:.1f}s)", flush=True)

        e_ac_tr = torch.from_numpy(e_acts[:E_TR]).to(device=device, dtype=torch.float32)
        sf_tr_g, sf_te_g = sf_L4[:E_TR], sf_L4[E_TR:]

        # Train (or resume) P=28 phase-locked Ego-Factorized WM
        print("\n--- STAGE 3: Training v22a_phaselock_ego_L4_l1_005_cf_seed0.pt ---", flush=True)
        mdl, tr_sec = train_or_load_ego_wm(
            ckpt_path, SEED, sf_tr_g, e_ac_tr, E_LEN, pm, pp, sc,
            lambda_l1=LAMBDA_L1, use_cf=True, cf_alpha=8.0,
        )
        print(f"  Model ready ({count_params_m(mdl):.3f}M, train_sec={tr_sec:.1f}s)", flush=True)

        # 3-way mask bleed audit
        if os.path.exists(mask_csv):
            os.remove(mask_csv)
        for lbl, mfn in [("v22a_M_naive", compute_cf_mask), ("v22a_M_ego_res", compute_ego_res_mask)]:
            r = score_mask_3way_v22a(lbl, mfn, mdl, sf_te_g, e_fg12)
            print("  [MASK]", r, flush=True)
            append_csv_row(mask_csv, r)
        df_mask = pd.read_csv(mask_csv)

        # Visual 4x3 mask grid
        vis_eps = [0, 12, 25, 42]
        fig, axes = plt.subplots(3, 4, figsize=(15.5, 11.2))
        fig.suptitle("JEPA v22A (P=28 Sub-Patch Phase-Locked DINOv2 L4): Mask Isolation Audit", fontsize=12.5, fontweight="bold")
        with torch.no_grad():
            for ci, er in enumerate(vis_eps):
                ea = E_TR + er
                e_reset(e_qpos[ea, 10, 0], e_qpos[ea, 10, 1])
                cx0, cy0 = float(e_cxy[ea, 0, 0]), float(e_cxy[ea, 0, 1])
                cx, cy = float(e_cxy[ea, 10, 0]), float(e_cxy[ea, 10, 1])
                im, _ = render_raw(val_bgs, e_bgs[ea], 10, cx, cy)
                im_l = phase_lock_shift_rgb(im, float(wrap_half_period(cx - cx0, PERIOD_PX)), float(wrap_half_period(cy - cy0, PERIOD_PX)))
                axes[0, ci].imshow(np.clip(im_l.transpose(1, 2, 0), 0.0, 1.0))
                axes[0, ci].set_title(f"Phase-Locked Ep {er}")
                axes[0, ci].axis("off")
                for ri, (rlbl, mfn) in enumerate([("v22a M_naive", compute_cf_mask), ("v22a M_ego_res", compute_ego_res_mask)], 1):
                    mk = mfn(mdl, sf_te_g[er:er + 1, 9].float(), sf_te_g[er:er + 1, 10].float())
                    mu = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
                    axes[ri, ci].imshow(np.clip(im_l.transpose(1, 2, 0), 0.0, 1.0) * 0.25)
                    axes[ri, ci].imshow(mu, cmap="inferno", alpha=0.82)
                    axes[ri, ci].set_title(rlbl)
                    axes[ri, ci].axis("off")
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(mask_png, dpi=140)
        plt.close(fig)

    # ---- STAGE 4: Exact Paired 20-Goal Moving-Cam MPPI (25.00 cm suite, eg_rng=20262135) ----
    env_e.reset()
    print("\n--- STAGE 4: Paired 20-Goal Moving-Cam MPPI (25.00 cm suite) ---", flush=True)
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
    assert abs(mean_d0 - 25.00) < 0.05

    e_gf12 = encode_pca12(np.stack(e_gframes))
    gm = compute_ego_res_mask(mdl, e_gf12, e_gf12, fast_4=False)

    ep_csv = os.path.join(OUT_DIR, "local_v22a_episodes.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v22a_mppi.csv")
    done_ep = load_done_keys(ep_csv, ["controller", "ep"])

    for cname, lock_mode in [
        ("v22a_phaselock_oracle_mppi", "oracle"),
        ("v22a_phaselock_self_mppi", "self"),
    ]:
        print(f"\n--- Running {cname} (lock_mode={lock_mode}) ---", flush=True)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        tc = time.time()
        for idx, (qi, qg, stg, cl, cg) in enumerate(e_tasks):
            if (cname, str(idx)) in done_ep:
                continue
            env_e.reset()
            st = e_reset(qi[0], qi[1])
            d0 = float(np.linalg.norm(st[4:6] - stg[4:6]))
            cx0, cy0 = PAD / 2.0, PAD / 2.0
            cx, cy = cx0, cy0
            u_self_px = np.zeros(2, dtype=np.float32)
            fr0, _ = render_raw(val_bgs, cl, 0, cx, cy)
            fp = encode_pca12(fr0[None])
            fc = fp.clone()
            pst = {}
            for t in range(20):
                act = plan_mppi_v22a(mdl, fp, fc, e_gf12[idx:idx + 1], gm[idx:idx + 1], pst)
                st = e_step(act)
                cx, cy = step_cam_xy_v21c(cx, cy, act)
                with torch.no_grad():
                    a_t = torch.from_numpy(act[None]).to(device=device, dtype=torch.float32)
                    u_self_px = u_self_px + PERIOD_PX * 1.20 * mdl.predict_shift(a_t)[0].cpu().numpy()
                frn, _ = render_raw(val_bgs, cl, t + 1, cx, cy)
                if lock_mode == "oracle":
                    rx = float(wrap_half_period(cx - cx0, PERIOD_PX))
                    ry = float(wrap_half_period(cy - cy0, PERIOD_PX))
                else:
                    rx = float(wrap_half_period(u_self_px[0], PERIOD_PX))
                    ry = float(wrap_half_period(u_self_px[1], PERIOD_PX))
                frn_l = phase_lock_shift_rgb(frn, rx, ry)
                fp, fc = fc, encode_pca12(frn_l[None])
            df_ep = float(np.linalg.norm(st[4:6] - stg[4:6]))
            e0 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[0] - qg[0]), math.cos(phys_e.data.qpos[0] - qg[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[1] - qg[1]), math.cos(phys_e.data.qpos[1] - qg[1]))))
            fje = 0.5 * (e0 + e1)
            append_csv_row(ep_csv, {
                "controller": cname, "ep": idx,
                "init_tip_dist_cm": round(d0 * 100.0, 2),
                "final_tip_dist_cm": round(df_ep * 100.0, 2),
                "tip_dist_reduction_pct": round(100.0 * (1.0 - df_ep / max(d0, 1e-6)), 2),
                "final_joint_err_deg": round(fje, 2),
            })
            if (idx + 1) % 5 == 0 or idx == 19:
                print(f"  [ep {idx:2d}/19] d={d0*100:.1f}->{df_ep*100:.1f}cm | jnt={fje:.1f}° | elapsed={time.time()-tc:.1f}s", flush=True)
        esec = round(time.time() - tc, 1)
        df_ep_c = pd.read_csv(ep_csv)
        sub = df_ep_c[df_ep_c["controller"] == cname]
        mi = float(sub["init_tip_dist_cm"].mean())
        mf = float(sub["final_tip_dist_cm"].mean())
        srow = {
            "controller": cname, "lock_mode": lock_mode, "mppi_eval_sec": esec,
            "init_tip_dist_cm": round(mi, 2), "final_tip_dist_cm": round(mf, 2),
            "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
            "final_joint_err_deg": round(float(sub["final_joint_err_deg"].mean()), 2),
        }
        print("  [SUMMARY]", srow, flush=True)
        if (cname,) not in load_done_keys(mppi_csv, ["controller"]):
            append_csv_row(mppi_csv, srow)

    df_mp = pd.read_csv(mppi_csv)
    df_ep_all = pd.read_csv(ep_csv)

    # Paired 10k bootstrap vs v21e_unaligned_baseline
    if os.path.exists(V21E_EP_CSV):
        df_v21e = pd.read_csv(V21E_EP_CSV)
        b_ref = df_v21e[df_v21e["controller"] == "v21e_unaligned_baseline"].set_index("ep").sort_index()
        rng_boot = np.random.default_rng(202622)
        stat_rows = []
        for cname in ["v22a_phaselock_oracle_mppi", "v22a_phaselock_self_mppi"]:
            a = df_ep_all[df_ep_all["controller"] == cname].set_index("ep").sort_index()
            dt = (a["tip_dist_reduction_pct"] - b_ref["tip_dist_reduction_pct"]).to_numpy(dtype=np.float64)
            dj = (a["final_joint_err_deg"] - b_ref["final_joint_err_deg"]).to_numpy(dtype=np.float64)
            idx = rng_boot.integers(0, len(a), size=(10000, len(a)))
            bt, bj = dt[idx].mean(axis=1), dj[idx].mean(axis=1)
            stat_rows.append({
                "ctrl_a": cname, "ctrl_b": "v21e_unaligned_baseline", "n_eps": len(a),
                "delta_tip_red_pct": round(float(dt.mean()), 2),
                "ci95_tip_lo": round(float(np.percentile(bt, 2.5)), 2),
                "ci95_tip_hi": round(float(np.percentile(bt, 97.5)), 2),
                "a_tip_wins": int(np.sum(dt > 0.0)),
                "delta_joint_err_deg": round(float(dj.mean()), 2),
                "ci95_jnt_lo": round(float(np.percentile(bj, 2.5)), 2),
                "ci95_jnt_hi": round(float(np.percentile(bj, 97.5)), 2),
                "a_jnt_wins": int(np.sum(dj < 0.0)),
            })
        df_stats = pd.DataFrame(stat_rows)
        df_stats.to_csv(os.path.join(OUT_DIR, "local_v22a_paired_stats.csv"), index=False)
        print("\n--- PAIRED 10K BOOTSTRAP vs v21e_unaligned_baseline ---", flush=True)
        print(df_stats.to_string(index=False), flush=True)

    render_dashboard(df_diag, df_mask, df_mp, os.path.join(OUT_DIR, "local_v22a_dashboard.png"))

    del sf_L4, env_e, mdl
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== v22A COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print(df_diag.to_string(index=False), flush=True)
    print(df_mask.to_string(index=False), flush=True)
    print(df_mp.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
