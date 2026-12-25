"""Local RTX 5070 Ti v21D: Self-Integrated Ego-Odometry Goal Warping (ZERO Retraining!).

Directly tests whether warping F_goal (and M_goal) into the current/predicted ego-centric camera frame
using the world model's OWN learned 2-DOF shift `u_phi(a_t)` solves the PAD=224 disjoint-goal collapse
observed in v21C (where unaligned CF achieved 27.31% / 68.29 deg vs raw 17.20% / 98.37 deg).

Uses exact frozen v21C artifacts (ZERO retraining):
  - results_v21c/v21c_pca96_L4.pt
  - results_v21c/v21c_ego_L4_l1_005_cf_seed0.pt
  - exact v21C 20-goal moving-camera suite (eg_rng=20262135, RSZ=560, PAD=224, gain=12px)

Evaluates 3 controllers (~12 min total on RTX 5070 Ti):
  1. v21d_cf_self_odom      (100% self-supervised u_phi odometry — ZERO GT camera pose!)
  2. v21d_cf_self_odom_120  (1.20x scalar-compensated self-odometry testing u_phi's 0.343/0.416 lag)
  3. v21d_cf_oracle_odom    (exact GT camera-pose goal alignment upper bound)

Outputs in results_v21d/:
  - local_v21d_mppi.csv
  - local_v21d_dashboard.png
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

OUT_DIR = "results_v21d"
os.makedirs(OUT_DIR, exist_ok=True)

PATCH_PX = IMG_HI / GRID_SZ  # 28.0 px/patch
E_TW10 = [0.0, 0.0, 0.0, 0.0, 0.20, 0.40, 0.70, 1.10, 1.70, 3.50]

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def warp_mask_zeros(m, u_xy):
    """Warp mask (N, 1, G, G) by shift u_xy (N, 2) in patch units using zero border padding."""
    N, _, G, _ = m.shape
    lin = torch.linspace(-1.0, 1.0, G, device=m.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    scale = 2.0 / max(G - 1, 1)
    gx = xx.unsqueeze(0) + u_xy[:, 0].view(N, 1, 1) * scale
    gy = yy.unsqueeze(0) + u_xy[:, 1].view(N, 1, 1) * scale
    return F.grid_sample(m.float(), torch.stack([gx, gy], dim=-1), mode="bilinear", padding_mode="zeros", align_corners=True)


@torch.no_grad()
def plan_mppi_ego_odom(model, f_prev, f_cur, f_goal, m_goal, u_real, odom_mode, state_dict,
                       cur_cxy=None, horizon=10, n_samples=128, iters=3, term_weights=E_TW10,
                       beta=0.65, init_std=0.70):
    act_dim = model.act_dim
    dev = f_cur.device
    mu = (torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
          if state_dict.get("prev_mu") is not None else torch.zeros(horizon, act_dim, device=dev))
    std = torch.full((horizon, act_dim), init_std, device=dev)

    m_cur = compute_ego_res_mask(model, f_prev, f_cur, fast_4=False)  # (1, 1, G, G)
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg0 = f_goal.expand(n_samples, -1, -1, -1)
    mg0 = m_goal.expand(n_samples, -1, -1, -1)
    mc0 = m_cur.expand(n_samples, -1, -1, -1)

    best_seq = mu.clone()
    best_val = float("inf")
    scale_fac = 1.20 if odom_mode == "self_odom_scale120" else 1.0

    for it in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
        if it > 0:
            acts[0] = best_seq
        fp, fc = fp0, fc0
        cost = torch.zeros(n_samples, device=dev)

        if odom_mode == "oracle_odom":
            cx_h = torch.full((n_samples,), float(cur_cxy[0]), device=dev, dtype=torch.float32)
            cy_h = torch.full((n_samples,), float(cur_cxy[1]), device=dev, dtype=torch.float32)
        else:
            u_cum = u_real.expand(n_samples, 2).clone()

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                ah = acts[:, h]
                fn, _, _, u_j = model.forward_with_parts(fp, fc, ah)
                fp, fc = fc, fn
                if odom_mode == "oracle_odom":
                    cx_h = (cx_h + CAM_GAIN * ah[:, 0]).clamp(0.0, float(PAD))
                    cy_h = (cy_h + CAM_GAIN * ah[:, 1]).clamp(0.0, float(PAD))
                    u_h = torch.stack([(cx_h - PAD / 2.0) / PATCH_PX, (cy_h - PAD / 2.0) / PATCH_PX], dim=-1)
                else:
                    u_cum = u_cum + scale_fac * u_j
                    u_h = u_cum

                wh = term_weights[h]
                if wh > 0.0:
                    fg_h = model.warp_feat(fg0, u_h)
                    mg_h = warp_mask_zeros(mg0, u_h)
                    wm_h = ((0.45 * mc0 + mg_h).clamp(max=1.0) ** 1.5)
                    wm_h = wm_h / (wm_h.mean(dim=(2, 3), keepdim=True) + 1e-6)
                    diff = (fc.float() - fg_h).abs() * wm_h
                    cost = cost + wh * diff.mean(dim=(1, 2, 3))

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


def main():
    t0 = time.time()
    print(f"=== v21D SELF-INTEGRATED EGO-ODOMETRY GOAL WARPING (ZERO RETRAINING, {amp_dtype}) ===")
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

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
    print(f"Loaded frozen v21c_ego_L4_l1_005_cf_seed0.pt ({count_params_m(mdl):.3f}M, PCA scale={sc:.4f})")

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

    print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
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

    # Exact v21C 20-goal moving-camera task suite (eg_rng=20262135)
    eg_rng = np.random.default_rng(20262135)
    e_tasks, e_gframes = [], []
    while len(e_tasks) < 20:
        st0 = e_reset(float(eg_rng.uniform(-math.pi, math.pi)), float(eg_rng.uniform(-2.2, 2.2)))
        qi = phys_e.data.qpos[:2].copy()
        td = eg_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for _ in range(12):
            stg = e_step(np.clip(td + eg_rng.normal(0.0, 0.20, size=2), -1.0, 1.0))
        qg = phys_e.data.qpos[:2].copy()
        if float(np.linalg.norm(st0[4:6] - stg[4:6])) >= 0.14:
            cl = sample_bg_motion_v21c(eg_rng, len(val_bgs))
            cg = sample_bg_motion_v21c(eg_rng, len(val_bgs))
            while cg["bg_idx"] == cl["bg_idx"]:
                cg["bg_idx"] = int(eg_rng.integers(0, len(val_bgs)))
            e_tasks.append((qi, qg, stg, cl, cg))
            e_reset(qg[0], qg[1])
            ig, _ = render_moving_cam(val_bgs, cg, 0, PAD / 2.0, PAD / 2.0)
            e_gframes.append(ig)
    e_gframes = np.stack(e_gframes)
    e_gf12 = encode_12(e_gframes)
    gm = compute_ego_res_mask(mdl, e_gf12, e_gf12, fast_4=False)

    # Mandatory Sign Sanity Assertion: c0=(112,112) -> c1=(140,84), U_true=[+1.0, -1.0] patches
    _, qg0, _, _, cg0 = e_tasks[0]
    e_reset(qg0[0], qg0[1])
    im0, _ = render_moving_cam(val_bgs, cg0, 0, PAD / 2.0, PAD / 2.0)
    im1, _ = render_moving_cam(val_bgs, cg0, 0, PAD / 2.0 + PATCH_PX, PAD / 2.0 - PATCH_PX)
    f0 = encode_12(im0[None])
    f1 = encode_12(im1[None])
    u_pos = torch.tensor([[1.0, -1.0]], device=device, dtype=torch.float32)
    u_neg = torch.tensor([[-1.0, 1.0]], device=device, dtype=torch.float32)
    with torch.no_grad():
        mse_unw = float((f0 - f1).pow(2).mean().item())
        mse_pos = float((mdl.warp_feat(f0, u_pos) - f1).pow(2).mean().item())
        mse_neg = float((mdl.warp_feat(f0, u_neg) - f1).pow(2).mean().item())
    print(f"[SIGN SANITY CHECK] unw={mse_unw:.4f} | warp(+U_true)={mse_pos:.4f} | warp(-U_true)={mse_neg:.4f}")
    assert mse_pos < mse_neg and mse_pos < mse_unw, f"SIGN BUG! pos={mse_pos:.4f} neg={mse_neg:.4f} unw={mse_unw:.4f}"
    print("[SIGN SANITY PASS] warp_feat(F_goal, +U_true) correctly aligns goal to shifted camera frame!")

    mppi_csv = os.path.join(OUT_DIR, "local_v21d_mppi.csv")
    done_mppi = load_done_keys(mppi_csv, ["controller"])

    for cname, omode in [
        ("v21d_cf_self_odom", "self_odom"),
        ("v21d_cf_self_odom_120", "self_odom_scale120"),
        ("v21d_cf_oracle_odom", "oracle_odom"),
    ]:
        if (cname,) in done_mppi:
            print(f"  [RESUME] Skip {cname}")
            continue
        torch.cuda.synchronize()
        tc = time.time()
        itd, ftd, fje, u_errs = [], [], [], []
        for idx, (qi, qg, stg, cl, cg) in enumerate(e_tasks):
            st = e_reset(qi[0], qi[1])
            d0 = float(np.linalg.norm(st[4:6] - stg[4:6]))
            itd.append(d0)
            hd = [d0]
            cx, cy = PAD / 2.0, PAD / 2.0
            u_real = torch.zeros((1, 2), device=device, dtype=torch.float32)
            fr0, _ = render_moving_cam(val_bgs, cl, 0, cx, cy)
            fp = encode_12(fr0[None])
            fc = fp.clone()
            pst = {}
            for t in range(20):
                act = plan_mppi_ego_odom(mdl, fp, fc, e_gf12[idx:idx + 1], gm[idx:idx + 1],
                                         u_real, omode, pst, cur_cxy=(cx, cy))
                st = e_step(act)
                cx, cy = step_cam_xy_v21c(cx, cy, act)
                with torch.no_grad():
                    a_t = torch.from_numpy(act[None]).to(device=device, dtype=torch.float32)
                    if omode == "self_odom_scale120":
                        u_real = u_real + 1.20 * mdl.predict_shift(a_t)
                    else:
                        u_real = u_real + mdl.predict_shift(a_t)
                u_gt = np.array([(cx - PAD / 2.0) / PATCH_PX, (cy - PAD / 2.0) / PATCH_PX], dtype=np.float32)
                u_errs.append(float(np.linalg.norm(u_real[0].cpu().numpy() - u_gt)))
                hd.append(float(np.linalg.norm(st[4:6] - stg[4:6])))
                frn, _ = render_moving_cam(val_bgs, cl, t + 1, cx, cy)
                fp, fc = fc, encode_12(frn[None])
            ftd.append(hd[-1])
            e0 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[0] - qg[0]), math.cos(phys_e.data.qpos[0] - qg[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[1] - qg[1]), math.cos(phys_e.data.qpos[1] - qg[1]))))
            fje.append(0.5 * (e0 + e1))
        torch.cuda.synchronize()
        esec = round(time.time() - tc, 1)
        mi, mf = float(np.mean(itd) * 100.0), float(np.mean(ftd) * 100.0)
        row = {
            "controller": cname, "odom_mode": omode, "mppi_eval_sec": esec,
            "init_tip_dist_cm": round(mi, 2), "final_tip_dist_cm": round(mf, 2),
            "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
            "final_joint_err_deg": round(float(np.mean(fje)), 2),
            "mean_odom_err_patch": round(float(np.mean(u_errs)), 3) if omode != "oracle_odom" else 0.0,
        }
        print("  [MPPI]", row)
        append_csv_row(mppi_csv, row)

    # Clean 2-panel dashboard comparing v21C baselines vs v21D ego-odometry goal warping
    df_mp = pd.read_csv(mppi_csv)
    refs = pd.DataFrame([
        {"controller": "v21c_raw*", "tip_dist_reduction_pct": 17.20, "final_joint_err_deg": 98.37},
        {"controller": "v21c_crop*", "tip_dist_reduction_pct": 12.14, "final_joint_err_deg": 94.40},
        {"controller": "v21c_cf_unaligned*", "tip_dist_reduction_pct": 27.31, "final_joint_err_deg": 68.29},
    ])
    df_p = pd.concat([refs, df_mp[["controller", "tip_dist_reduction_pct", "final_joint_err_deg"]]], ignore_index=True)
    cols = ["#94a3b8", "#64748b", "#f4a261", "#2a9d8f", "#0f766e", "#264653"][:len(df_p)]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    fig.suptitle("JEPA v21D: Self-Integrated Ego-Odometry Goal Warping (PAD=224, Frozen v21C CF Checkpoint, Seed 0)", fontsize=12.5, fontweight="bold")
    axes[0].bar(df_p["controller"], df_p["tip_dist_reduction_pct"], color=cols, edgecolor="#111827")
    axes[0].set_ylim(0, max(65.0, float(df_p["tip_dist_reduction_pct"].max()) * 1.25))
    axes[0].set_title("Tip Dist Reduction % (↑)")
    axes[0].tick_params(axis="x", rotation=20, labelsize=8.5)
    for xi, v in enumerate(df_p["tip_dist_reduction_pct"]):
        axes[0].text(xi, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[0].grid(axis="y", alpha=0.35)

    axes[1].bar(df_p["controller"], df_p["final_joint_err_deg"], color=cols, edgecolor="#111827")
    axes[1].set_ylim(0, max(115.0, float(df_p["final_joint_err_deg"].max()) * 1.18))
    axes[1].set_title("Final Joint Error deg (↓)")
    axes[1].tick_params(axis="x", rotation=20, labelsize=8.5)
    for xi, v in enumerate(df_p["final_joint_err_deg"]):
        axes[1].text(xi, v + 1.8, f"{v:.1f}°", ha="center", va="bottom", fontsize=8)
    axes[1].grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "local_v21d_dashboard.png"), dpi=140)
    plt.close(fig)

    print(f"\n=== v21D COMPLETE in {(time.time() - t0) / 60.0:.1f} min ===")
    print(df_mp.to_string(index=False))


if __name__ == "__main__":
    main()
