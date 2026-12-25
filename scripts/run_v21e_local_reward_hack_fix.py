"""Local RTX 5070 Ti v21E: Real-DINOv2 Zero-Retraining Validation of Mac Priority #9's
Reward-Hack-Proof Moving-Camera Objective (`ego_comp_centroid_plus_l1`).

Uses exact frozen v21C artifacts & exact v21D 20-goal moving-camera suite (ZERO retraining):
  - results_v21c/v21c_pca96_L4.pt
  - results_v21c/v21c_ego_L4_l1_005_cf_seed0.pt
  - eg_rng=20262135, RSZ=560, PAD=224, gain=12px (checksum init_tip_dist_cm ~ 25.00 cm)

Evaluates 3 paired controllers (~13.0-13.5 min total on RTX 5070 Ti):
  1. v21e_unaligned_baseline      (exact v21C unaligned CF objective — paired 25.00 cm baseline)
  2. v21e_ego_comp_cent_self_120  (ego_comp_centroid_plus_l1, self-supervised 1.20x u_phi odometry)
  3. v21e_ego_comp_cent_oracle    (ego_comp_centroid_plus_l1, exact GT camera pose upper bound)

Outputs in results_v21e/:
  - local_v21e_episodes.csv
  - local_v21e_mppi.csv
  - local_v21e_paired_stats.csv
  - local_v21e_dashboard.png
"""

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
    DINO_LAYER,
    DINO_MODEL_ID,
    E_REP,
)
from run_v21d_local_ego_odometry_mppi import (
    warp_mask_zeros,
    PATCH_PX,
    E_TW10,
)

OUT_DIR = "results_v21e"
os.makedirs(OUT_DIR, exist_ok=True)

C_OOB = 2.0
W_CENT = 0.35

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def mask_centroid(m):
    """Differentiable normalized spatial centroid (N, 2) in [0, 1]^2 for mask (N, 1, G, G)."""
    _, _, G, _ = m.shape
    lin = torch.linspace(0.0, 1.0, G, device=m.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    w = m.float().clamp(min=0.0).squeeze(1)
    s = w.sum(dim=(1, 2)) + 1e-6
    cx = (w * xx.unsqueeze(0)).sum(dim=(1, 2)) / s
    cy = (w * yy.unsqueeze(0)).sum(dim=(1, 2)) / s
    return torch.stack([cx, cy], dim=-1)


def ego_comp_centroid_cost_parts(model, f_pred, f_goal, m_pred, m_goal, w_m, wm_sum, mg_sum, cent_goal, ones_fov, u_hat,
                                 c_oob=C_OOB, w_cent=W_CENT):
    """Reverse-warps predicted features & masks back to cam_goal frame to stop edge-pushing reward hacks."""
    C = f_pred.shape[1]
    u_rev = -u_hat
    fp_rev = model.warp_feat(f_pred, u_rev)
    mp_rev = warp_mask_zeros(m_pred, u_rev)
    fov = warp_mask_zeros(ones_fov, u_rev)
    l1_vis = ((fp_rev - f_goal).abs() * (w_m * fov)).sum(dim=(1, 2, 3)) / (C * wm_sum)
    oob = (m_goal * (1.0 - fov)).sum(dim=(1, 2, 3)) / mg_sum
    cent_err = (mask_centroid(mp_rev) - cent_goal).norm(dim=-1)
    total = l1_vis + c_oob * oob + w_cent * cent_err
    return total, l1_vis, oob, cent_err


@torch.no_grad()
def plan_mppi_v21e(model, f_prev, f_cur, f_goal, m_goal, u_real, mode, state_dict,
                   cur_cxy=None, horizon=10, n_samples=128, iters=3, term_weights=E_TW10,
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

    m_cur = compute_ego_res_mask(model, f_prev, f_cur, fast_4=False)  # (1, 1, G, G)
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg0 = f_goal.expand(n_samples, -1, -1, -1)
    mg0 = m_goal.expand(n_samples, -1, -1, -1)
    mc0 = m_cur.expand(n_samples, -1, -1, -1)

    if mode == "unaligned":
        w_m_un = ((0.45 * mc0 + mg0).clamp(max=1.0) ** 1.5)
        w_m_un = w_m_un / (w_m_un.mean(dim=(2, 3), keepdim=True) + 1e-6)
    else:
        if mode == "ego_comp_oracle":
            u_base = torch.tensor(
                [[(float(cur_cxy[0]) - PAD / 2.0) / PATCH_PX, (float(cur_cxy[1]) - PAD / 2.0) / PATCH_PX]],
                device=dev, dtype=torch.float32,
            ).expand(n_samples, 2)
        else:
            u_base = u_real.expand(n_samples, 2)
        # Critical frame alignment: warp m_cur from cam_t0 into cam_goal once before rollout loop
        mc_rev = warp_mask_zeros(mc0, -u_base)
        w_m = (0.45 * mc_rev + mg0).clamp(0.0, 1.0) ** 1.5
        wm_sum = w_m.sum(dim=(1, 2, 3)) + 1e-6
        mg_sum = mg0.sum(dim=(1, 2, 3)) + 1e-6
        cent_goal = mask_centroid(mg0)
        ones_fov = torch.ones((n_samples, 1, G, G), device=dev, dtype=torch.float32)

    best_seq = mu.clone()
    best_val = float("inf")

    for it in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
        if it > 0:
            acts[0] = best_seq
        fp, fc = fp0, fc0
        cost = torch.zeros(n_samples, device=dev)

        if mode == "ego_comp_oracle":
            cx_h = torch.full((n_samples,), float(cur_cxy[0]), device=dev, dtype=torch.float32)
            cy_h = torch.full((n_samples,), float(cur_cxy[1]), device=dev, dtype=torch.float32)
        elif mode == "ego_comp_self_120":
            u_cum = u_real.expand(n_samples, 2).clone()

        if mode != "unaligned":
            m_run = mc0.clone()

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                ah = acts[:, h]
                fn, _, delta_h, u_j = model.forward_with_parts(fp, fc, ah)
                fp, fc = fc, fn

                if mode != "unaligned":
                    # Zero-extra-pass predicted foreground mask update
                    m_shift = warp_mask_zeros(m_run, u_j.float())
                    d_mag = delta_h.float().abs().mean(dim=1, keepdim=True)
                    d_max = d_mag.amax(dim=(2, 3), keepdim=True)
                    d_norm = d_mag / (d_max + 1e-6)
                    alpha_d = (d_max / (d_max + 0.05)).clamp(0.0, 0.45)
                    m_run = (1.0 - alpha_d) * m_shift + alpha_d * d_norm

                    if mode == "ego_comp_oracle":
                        cx_h = (cx_h + CAM_GAIN * ah[:, 0].float()).clamp(0.0, float(PAD))
                        cy_h = (cy_h + CAM_GAIN * ah[:, 1].float()).clamp(0.0, float(PAD))
                        u_h = torch.stack([(cx_h - PAD / 2.0) / PATCH_PX, (cy_h - PAD / 2.0) / PATCH_PX], dim=-1)
                    else:
                        u_cum = u_cum + 1.20 * u_j.float()
                        u_h = u_cum

                wh = term_weights[h]
                if wh > 0.0:
                    if mode == "unaligned":
                        diff = (fc.float() - fg0).abs() * w_m_un
                        cost = cost + wh * diff.mean(dim=(1, 2, 3))
                    else:
                        c_h, _, _, _ = ego_comp_centroid_cost_parts(
                            model, fc, fg0, m_run, mg0, w_m, wm_sum, mg_sum, cent_goal, ones_fov, u_h
                        )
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


def paired_bootstrap_stats(df_ep, ctrl_a, ctrl_b, rng_boot, n_boot=10000):
    a = df_ep[df_ep["controller"] == ctrl_a].set_index("ep").sort_index()
    b = df_ep[df_ep["controller"] == ctrl_b].set_index("ep").sort_index()
    assert list(a.index) == list(b.index), f"Episode mismatch: {ctrl_a} vs {ctrl_b}"
    n_eps = len(a)
    d_tip = (a["tip_dist_reduction_pct"] - b["tip_dist_reduction_pct"]).to_numpy(dtype=np.float64)
    d_jnt = (a["final_joint_err_deg"] - b["final_joint_err_deg"]).to_numpy(dtype=np.float64)
    idx = rng_boot.integers(0, n_eps, size=(n_boot, n_eps))
    b_tip = d_tip[idx].mean(axis=1)
    b_jnt = d_jnt[idx].mean(axis=1)
    p_tip = float(min(1.0, 2.0 * min(np.mean(b_tip <= 0.0), np.mean(b_tip >= 0.0))))
    p_jnt = float(min(1.0, 2.0 * min(np.mean(b_jnt <= 0.0), np.mean(b_jnt >= 0.0))))
    return {
        "ctrl_a": ctrl_a,
        "ctrl_b": ctrl_b,
        "n_eps": n_eps,
        "delta_tip_red_pct": round(float(d_tip.mean()), 2),
        "ci95_tip_lo": round(float(np.percentile(b_tip, 2.5)), 2),
        "ci95_tip_hi": round(float(np.percentile(b_tip, 97.5)), 2),
        "a_tip_wins": int(np.sum(d_tip > 0.0)),
        "p_tip_two_sided": round(p_tip, 4),
        "delta_joint_err_deg": round(float(d_jnt.mean()), 2),
        "ci95_jnt_lo": round(float(np.percentile(b_jnt, 2.5)), 2),
        "ci95_jnt_hi": round(float(np.percentile(b_jnt, 97.5)), 2),
        "a_jnt_wins": int(np.sum(d_jnt < 0.0)),
        "p_jnt_two_sided": round(p_jnt, 4),
    }


def render_dashboard(df_mp, out_path):
    # Paired comparison against v21D (exact same eg_rng=20262135, 25.00 cm suite)
    refs = pd.DataFrame([
        {"label": "v21D self_120*", "tip_dist_reduction_pct": 16.63, "final_joint_err_deg": 56.93},
        {"label": "v21D oracle*", "tip_dist_reduction_pct": 11.08, "final_joint_err_deg": 61.46},
    ])
    lbl_map = {
        "v21e_unaligned_baseline": "v21E unaligned",
        "v21e_ego_comp_cent_self_120": "v21E cent+L1\nself_120",
        "v21e_ego_comp_cent_oracle": "v21E cent+L1\noracle",
    }
    e_rows = df_mp.copy()
    e_rows["label"] = e_rows["controller"].map(lbl_map)
    df_p = pd.concat([refs, e_rows[["label", "tip_dist_reduction_pct", "final_joint_err_deg"]]], ignore_index=True)
    cols = ["#94a3b8", "#64748b", "#f4a261", "#0ea5e9", "#0f766e"][:len(df_p)]

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.6))
    fig.suptitle(
        "JEPA v21E: Real-DINOv2 Test of Priority #9 Reward-Hack-Proof Objective (Paired 25.00 cm Moving-Cam Suite)",
        fontsize=12.5, fontweight="bold",
    )

    # Panel 1: Tip Dist Reduction %
    ax0 = axes[0]
    ax0.bar(df_p["label"], df_p["tip_dist_reduction_pct"], color=cols, edgecolor="#111827")
    ymax0 = max(45.0, float(df_p["tip_dist_reduction_pct"].max()) * 1.28)
    ax0.set_ylim(min(0.0, float(df_p["tip_dist_reduction_pct"].min()) - 8.0), ymax0)
    ax0.set_title("Tip Dist Reduction % (↑)")
    ax0.tick_params(axis="x", rotation=16, labelsize=8.3)
    for xi, v in enumerate(df_p["tip_dist_reduction_pct"]):
        ax0.text(xi, v + (1.0 if v >= 0 else -2.8), f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax0.axhline(0.0, color="#111827", linewidth=0.8)
    ax0.grid(axis="y", alpha=0.35)

    # Panel 2: Final Joint Error deg
    ax1 = axes[1]
    ax1.bar(df_p["label"], df_p["final_joint_err_deg"], color=cols, edgecolor="#111827")
    ymax1 = max(75.0, float(df_p["final_joint_err_deg"].max()) * 1.22)
    ax1.set_ylim(0, ymax1)
    ax1.set_title("Final Joint Error ° (↓)")
    ax1.tick_params(axis="x", rotation=16, labelsize=8.3)
    for xi, v in enumerate(df_p["final_joint_err_deg"]):
        ax1.text(xi, v + ymax1 * 0.02, f"{v:.1f}°", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.grid(axis="y", alpha=0.35)

    # Panel 3: Reward-Hack Diagnostics (surviving M_goal mass & cam displacement)
    ax2 = axes[2]
    x = np.arange(len(e_rows))
    w = 0.36
    mass_vals = e_rows["surviving_mgoal_mass"].to_numpy()
    disp_vals = e_rows["mean_cam_disp_patch"].to_numpy()
    bm = ax2.bar(x - w / 2, mass_vals, width=w, color="#10b981", edgecolor="#111827", label="Surviving M_goal mass (0-1)")
    ax2.set_ylim(0, 1.25)
    ax2.set_ylabel("Surviving M_goal Mass (↑)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(e_rows["label"], fontsize=8.3)
    ax2.set_title("Reward-Hack Diagnostics (v21E Live)")
    ax2.grid(axis="y", alpha=0.35)
    for rect in bm:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + 0.025, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    ax2_r = ax2.twinx()
    bd = ax2_r.bar(x + w / 2, disp_vals, width=w, color="#f97316", edgecolor="#111827", label="Mean |cam disp| (patches)")
    ax2_r.set_ylim(0, max(4.2, float(disp_vals.max()) * 1.45))
    ax2_r.set_ylabel("Mean Cam Disp (patches)")
    for rect in bd:
        h = rect.get_height()
        ax2_r.text(rect.get_x() + rect.get_width() / 2, h + 0.08, f"{h:.2f}p", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper center", frameon=True, fontsize=7.4, ncol=1)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0 = time.time()
    print(f"=== v21E REAL-DINOV2 REWARD-HACK-PROOF OBJECTIVE VALIDATION (ZERO RETRAINING, {amp_dtype}) ===", flush=True)
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2), flush=True)

    # Load frozen photo bank resized to BG_CANVAS=680
    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["val_bgs"]], axis=0)

    # Load frozen v21C Layer-4 PCA-96 basis & checkpoint
    pck = torch.load(os.path.join("results_v21c", "v21c_pca96_L4.pt"), map_location=device, weights_only=False)
    pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
    mdl = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    ck = torch.load(os.path.join("results_v21c", "v21c_ego_L4_l1_005_cf_seed0.pt"), map_location="cpu", weights_only=False)
    mdl.load_state_dict(ck["model_state"])
    mdl.eval()
    print(f"Loaded frozen v21c_ego_L4_l1_005_cf_seed0.pt ({count_params_m(mdl):.3f}M, PCA scale={sc:.4f})", flush=True)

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

    def render_moving_cam(bank, bg_cfg, t_step, cx, cy):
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
    def encode_12(frames_336_np):
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
        g24 = (((o24.float() - pm) @ pp) / sc).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

    # Exact v21D 20-goal moving-camera task suite (eg_rng=20262135, 25.00 cm)
    eg_rng = np.random.default_rng(20262135)
    e_tasks, e_gframes, init_dists_cm = [], [], []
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
            init_dists_cm.append(d0 * 100.0)
            e_reset(qg[0], qg[1])
            ig, _ = render_moving_cam(val_bgs, cg, 0, PAD / 2.0, PAD / 2.0)
            e_gframes.append(ig)
    mean_d0_cm = float(np.mean(init_dists_cm))
    print(f"[TASK SUITE CHECKSUM] mean_init_tip_dist_cm={mean_d0_cm:.2f} (ref v21D: 25.00 cm)", flush=True)
    assert abs(mean_d0_cm - 25.00) < 0.05, f"Task suite checksum mismatch: {mean_d0_cm:.2f} vs 25.00 cm!"

    e_gframes = np.stack(e_gframes)
    e_gf12 = encode_12(e_gframes)
    gm = compute_ego_res_mask(mdl, e_gf12, e_gf12, fast_4=False)

    # Sanity Check 1: Reverse-warp sign check (c0=(112,112) -> c1=(140,84), U_true=[+1.0, -1.0])
    _, qg0, _, _, cg0 = e_tasks[0]
    e_reset(qg0[0], qg0[1])
    im0, _ = render_moving_cam(val_bgs, cg0, 0, PAD / 2.0, PAD / 2.0)
    im1, _ = render_moving_cam(val_bgs, cg0, 0, PAD / 2.0 + PATCH_PX, PAD / 2.0 - PATCH_PX)
    f0 = encode_12(im0[None])
    f1 = encode_12(im1[None])
    u_pos = torch.tensor([[1.0, -1.0]], device=device, dtype=torch.float32)
    with torch.no_grad():
        mse_unw = float((f1 - f0).pow(2).mean().item())
        mse_rev_good = float((mdl.warp_feat(f1, -u_pos) - f0).pow(2).mean().item())
        mse_rev_bad = float((mdl.warp_feat(f1, u_pos) - f0).pow(2).mean().item())
    print(f"[REV-WARP SIGN CHECK] unw={mse_unw:.4f} | warp(f1,-U_true)={mse_rev_good:.4f} | warp(f1,+U_true)={mse_rev_bad:.4f}", flush=True)
    assert mse_rev_good < mse_rev_bad and mse_rev_good < mse_unw, (
        f"REVERSE SIGN BUG! good={mse_rev_good:.4f} bad={mse_rev_bad:.4f} unw={mse_unw:.4f}"
    )
    print("[REV-WARP SIGN PASS] reverse-warping f1 by -U_true aligns shifted frame back to goal frame!", flush=True)

    # Sanity Check 2: Reward-hack immunity check (u_hat=[0,0] vs u_hat=[4,4] OOB push)
    with torch.no_grad():
        mg_s = gm[0:1]
        wm_s = (1.45 * mg_s).clamp(0.0, 1.0) ** 1.5
        wm_sum_s = wm_s.sum(dim=(1, 2, 3)) + 1e-6
        mg_sum_s = mg_s.sum(dim=(1, 2, 3)) + 1e-6
        cent_s = mask_centroid(mg_s)
        ones_s = torch.ones((1, 1, GRID_SZ, GRID_SZ), device=device, dtype=torch.float32)
        u_in = torch.tensor([[0.0, 0.0]], device=device, dtype=torch.float32)
        u_oob = torch.tensor([[4.0, 4.0]], device=device, dtype=torch.float32)
        tot_in, l1_in, oob_in, ce_in = ego_comp_centroid_cost_parts(
            mdl, f0, f0, mg_s, mg_s, wm_s, wm_sum_s, mg_sum_s, cent_s, ones_s, u_in
        )
        tot_oob, l1_oob, oob_oob, ce_oob = ego_comp_centroid_cost_parts(
            mdl, f0, f0, mg_s, mg_s, wm_s, wm_sum_s, mg_sum_s, cent_s, ones_s, u_oob
        )
    print(
        f"[REWARD-HACK CHECK] in-FOV (0,0): total={float(tot_in):.4f} (l1={float(l1_in):.4f}, oob={float(oob_in):.4f}, cent={float(ce_in):.4f}) | "
        f"OOB (4,4): total={float(tot_oob):.4f} (l1={float(l1_oob):.4f}, oob={float(oob_oob):.4f}, cent={float(ce_oob):.4f})",
        flush=True,
    )
    assert float(tot_oob) > float(tot_in) and float(oob_oob) > 0.5, "REWARD-HACK CHECK FAILED!"
    print("[REWARD-HACK PASS] OOB border-push is heavily penalized!", flush=True)

    ep_csv = os.path.join(OUT_DIR, "local_v21e_episodes.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v21e_mppi.csv")
    done_ep = load_done_keys(ep_csv, ["controller", "ep"])
    ones1 = torch.ones((1, 1, GRID_SZ, GRID_SZ), device=device, dtype=torch.float32)

    CONTROLLERS = [
        ("v21e_unaligned_baseline", "unaligned"),
        ("v21e_ego_comp_cent_self_120", "ego_comp_self_120"),
        ("v21e_ego_comp_cent_oracle", "ego_comp_oracle"),
    ]

    for cname, mode in CONTROLLERS:
        print(f"\n--- Running {cname} (mode={mode}) ---", flush=True)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.synchronize()
        tc = time.time()
        ran_cnt = 0
        for idx, (qi, qg, stg, cl, cg) in enumerate(e_tasks):
            if (cname, str(idx)) in done_ep:
                continue
            st = e_reset(qi[0], qi[1])
            d0 = float(np.linalg.norm(st[4:6] - stg[4:6]))
            hd = [d0]
            cx, cy = PAD / 2.0, PAD / 2.0
            u_real = torch.zeros((1, 2), device=device, dtype=torch.float32)
            fr0, _ = render_moving_cam(val_bgs, cl, 0, cx, cy)
            fp = encode_12(fr0[None])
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
                frn, _ = render_moving_cam(val_bgs, cl, t + 1, cx, cy)
                fp, fc = fc, encode_12(frn[None])

            e0 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[0] - qg[0]), math.cos(phys_e.data.qpos[0] - qg[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[1] - qg[1]), math.cos(phys_e.data.qpos[1] - qg[1]))))
            fje_ep = 0.5 * (e0 + e1)
            tip_red_ep = 100.0 * (1.0 - hd[-1] / max(d0, 1e-6))
            append_csv_row(ep_csv, {
                "controller": cname,
                "mode": mode,
                "ep": idx,
                "init_tip_dist_cm": round(d0 * 100.0, 2),
                "final_tip_dist_cm": round(hd[-1] * 100.0, 2),
                "tip_dist_reduction_pct": round(tip_red_ep, 2),
                "final_joint_err_deg": round(fje_ep, 2),
                "surviving_mgoal_mass": round(float(np.mean(surv_masses)), 3),
                "mean_cam_disp_patch": round(float(np.mean(cam_disps)), 3),
                "mean_odom_err_patch": round(float(np.mean(u_errs)), 3) if mode != "ego_comp_oracle" else 0.0,
            })
            ran_cnt += 1
            if (idx + 1) % 5 == 0 or idx == len(e_tasks) - 1:
                print(
                    f"  [ep {idx:2d}/19] d0={d0*100:.1f}cm -> df={hd[-1]*100:.1f}cm ({tip_red_ep:.1f}%) | "
                    f"jnt={fje_ep:.1f}° | mass={np.mean(surv_masses):.2f} | disp={np.mean(cam_disps):.2f}p | "
                    f"elapsed={time.time()-tc:.1f}s",
                    flush=True,
                )
        torch.cuda.synchronize()
        esec = round(time.time() - tc, 1)
        print(f"  [TIMING] {cname}: {ran_cnt} eps in {esec:.1f}s", flush=True)

        df_ep_cur = pd.read_csv(ep_csv)
        sub = df_ep_cur[df_ep_cur["controller"] == cname]
        if len(sub) == 20:
            mi = float(sub["init_tip_dist_cm"].mean())
            mf = float(sub["final_tip_dist_cm"].mean())
            srow = {
                "controller": cname,
                "mode": mode,
                "mppi_eval_sec": esec,
                "init_tip_dist_cm": round(mi, 2),
                "final_tip_dist_cm": round(mf, 2),
                "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
                "final_joint_err_deg": round(float(sub["final_joint_err_deg"].mean()), 2),
                "surviving_mgoal_mass": round(float(sub["surviving_mgoal_mass"].mean()), 3),
                "mean_cam_disp_patch": round(float(sub["mean_cam_disp_patch"].mean()), 3),
                "mean_odom_err_patch": round(float(sub["mean_odom_err_patch"].mean()), 3),
            }
            print("  [SUMMARY]", srow, flush=True)
            done_sum = load_done_keys(mppi_csv, ["controller"])
            if (cname,) not in done_sum:
                append_csv_row(mppi_csv, srow)

    # Rebuild summary deterministically from episodes if resumed partially
    df_ep = pd.read_csv(ep_csv)
    assert len(df_ep) == 60, f"Expected 60 episode rows, got {len(df_ep)}"
    df_mp = pd.read_csv(mppi_csv)

    # Paired 10k bootstrap across all 20 goals
    rng_boot = np.random.default_rng(2026215)
    stat_rows = [
        paired_bootstrap_stats(df_ep, "v21e_ego_comp_cent_self_120", "v21e_unaligned_baseline", rng_boot),
        paired_bootstrap_stats(df_ep, "v21e_ego_comp_cent_oracle", "v21e_unaligned_baseline", rng_boot),
        paired_bootstrap_stats(df_ep, "v21e_ego_comp_cent_self_120", "v21e_ego_comp_cent_oracle", rng_boot),
    ]
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v21e_paired_stats.csv"), index=False)

    render_dashboard(df_mp, os.path.join(OUT_DIR, "local_v21e_dashboard.png"))

    print(f"\n=== v21E COMPLETE in {(time.time() - t0) / 60.0:.1f} min ===", flush=True)
    print("\n--- SUMMARY ---", flush=True)
    print(df_mp.to_string(index=False), flush=True)
    print("\n--- PAIRED 10K BOOTSTRAP ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
