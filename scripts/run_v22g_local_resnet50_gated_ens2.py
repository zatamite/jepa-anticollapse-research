"""JEPA v22G (Local RTX 5070 Ti — Auto-Gated Healthy-Seed Ensemble ens2(s0+s1), ZERO Retraining):
In v22F, diverged seed 2 (bg_to_ctrl_far12=0.4694, train_mse=0.2238) poisoned ens3 (49.61%).
This script enforces the pure unsupervised seed gate (bg_to_ctrl_far12 <= 0.15) BEFORE loading
any model into MPPI — automatically selecting healthy seeds [0, 1] (0.0342, 0.0349) and
rejecting seed 2 (0.4694), then running same-budget ens2 (64x2=128 rollouts, H=12, exact 1.00x
u_phi, fwd_overlap cost) on the exact 25.00 cm paired 20-goal moving-camera suite!

Outputs in results_v22g/:
  - local_v22g_episodes.csv
  - local_v22g_mppi.csv
  - local_v22g_paired_stats.csv
  - local_v22g_dashboard.png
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
    PCA_DIM,
    GRID_SZ,
    E_REP,
)
from run_v21d_local_ego_odometry_mppi import warp_mask_zeros, PATCH_PX
from run_v22b_local_cnn_vs_vit_moving_cam import get_norm_stats, RESNET_ID, CNN_IMG_SZ
from run_v22f_local_resnet50_3seed_ensemble import plan_mppi_v22f_ens3

OUT_DIR = "results_v22g"
GATE_THRESH = 0.15
V22F_MASK_CSV = os.path.join("results_v22f", "local_v22f_mask_audit.csv")
V21E_EP_CSV = os.path.join("results_v21e", "local_v21e_episodes.csv")
V22D_EP_CSV = os.path.join("results_v22d", "local_v22d_episodes.csv")
V22E_EP_CSV = os.path.join("results_v22e", "local_v22e_episodes.csv")
V22F_EP_CSV = os.path.join("results_v22f", "local_v22f_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

CKPT_MAP = {
    0: os.path.join("results_v22b", "v22b_resnet50_ego_l1_005_cf_seed0.pt"),
    1: os.path.join("results_v22f", "v22f_resnet50_ego_l1_005_cf_seed1.pt"),
    2: os.path.join("results_v22f", "v22f_resnet50_ego_l1_005_cf_seed2.pt"),
}

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def render_dashboard(ens2_row, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.4))
    fig.suptitle(
        "JEPA v22G: Auto-Gated Healthy-Seed Ensemble ens2(s0+s1) (bg_to_ctrl_far12 ≤ 0.15, 64×2=128 Rollouts)",
        fontsize=12.0, fontweight="bold",
    )

    lbls = [
        "v21E DINO\nunaligned*", "v22F ens3\n(w/ bad s2)*",
        "Res50 s0\n(v22E)*", "Res50 s1\n(v22F)*",
        "Res50 ens2\n(gated!)", "v22D fwd\noracle*",
    ]
    tip_vals = [21.62, 49.61, 63.83, 70.74, float(ens2_row["tip_dist_reduction_pct"]), 74.55]
    jnt_vals = [76.02, 48.55, 31.01, 28.38, float(ens2_row["final_joint_err_deg"]), 24.09]
    cols = ["#94a3b8", "#f97316", "#38bdf8", "#0ea5e9", "#10b981", "#0f766e"]

    b0 = axes[0].bar(lbls, tip_vals, color=cols, edgecolor="#111827")
    ymax0 = max(90.0, max(tip_vals) * 1.18)
    axes[0].set_ylim(0, ymax0)
    for b in b0:
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[0].tick_params(axis="x", rotation=16, labelsize=8.0)
    axes[0].set_ylabel("Tip Distance Reduction % (↑)")
    axes[0].set_title("Paired 20-Goal Tip Dist Red % (25.00 cm)")
    axes[0].grid(axis="y", alpha=0.35)

    b1 = axes[1].bar(lbls, jnt_vals, color=cols, edgecolor="#111827")
    ymax1 = max(92.0, max(jnt_vals) * 1.20)
    axes[1].set_ylim(0, ymax1)
    for b in b1:
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 1.3, f"{h:.1f}°", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    axes[1].tick_params(axis="x", rotation=16, labelsize=8.0)
    axes[1].set_ylabel("Final Joint Error (° ↓)")
    axes[1].set_title("Final Joint Error (°)")
    axes[1].grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v22G AUTO-GATED HEALTHY-SEED ENSEMBLE ens2(s0+s1) ({amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    df_audit = pd.read_csv(V22F_MASK_CSV)
    accepted_seeds = []
    for _, r in df_audit.sort_values("seed").iterrows():
        s = int(r["seed"])
        bleed = float(r["bg_to_ctrl_far12"])
        status = "ACCEPT" if bleed <= GATE_THRESH else "REJECT"
        print(f"  [UNSUPERVISED SEED GATE] seed={s} | bg_to_ctrl_far12={bleed:.4f} (thr={GATE_THRESH}) -> {status}", flush=True)
        if status == "ACCEPT":
            accepted_seeds.append(s)
    assert accepted_seeds == [0, 1], f"Expected gated seeds [0, 1], got {accepted_seeds}"

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["val_bgs"]], axis=0)

    pck = torch.load(os.path.join("results_v22b", "v22b_pca96_resnet50_s3.pt"), map_location=device, weights_only=False)
    pm, pp, sc = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])

    models = []
    for s in accepted_seeds:
        m = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
        m.load_state_dict(torch.load(CKPT_MAP[s], map_location="cpu", weights_only=False)["model_state"])
        m.eval()
        models.append(m)
        print(f"Loaded healthy seed {s}: {os.path.basename(CKPT_MAP[s])} ({count_params_m(m):.3f}M)", flush=True)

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
    print(f"[TASK SUITE CHECKSUM] mean_init_tip_dist_cm={mean_d0:.2f} (ref 25.00 cm)", flush=True)
    assert abs(mean_d0 - 25.00) < 0.05

    e_gf12 = encode_resnet12(np.stack(e_gframes))
    gm_ens = sum(compute_ego_res_mask(m, e_gf12, e_gf12, fast_4=False) for m in models) / len(models)
    ones1 = torch.ones((1, 1, GRID_SZ, GRID_SZ), device=device, dtype=torch.float32)

    cname = "v22g_resnet50_gated_ens2_fwd_100"
    ep_csv = os.path.join(OUT_DIR, "local_v22g_episodes.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v22g_mppi.csv")
    done_ep = load_done_keys(ep_csv, ["controller", "ep"])

    print(f"\n--- Running {cname} (n_samples=64 x 2 = 128 rollouts, H=12, exact 1.00x u_phi) ---", flush=True)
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
        mg_ep = gm_ens[idx:idx + 1]
        mg_ep_sum = float(mg_ep.sum().item()) + 1e-6
        pst = {}
        u_errs, surv_masses, cam_disps = [], [], []
        for t in range(20):
            act = plan_mppi_v22f_ens3(models, fp, fc, e_gf12[idx:idx + 1], mg_ep, u_real, pst, n_samples=64)
            st = e_step(act)
            cx, cy = step_cam_xy_v21c(cx, cy, act)
            with torch.no_grad():
                a_t = torch.from_numpy(act[None]).to(device=device, dtype=torch.float32)
                u_step = sum(m.predict_shift(a_t) for m in models) / len(models)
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
            "controller": cname, "ep": idx,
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
    df_ep = pd.read_csv(ep_csv)
    mi, mf = float(df_ep["init_tip_dist_cm"].mean()), float(df_ep["final_tip_dist_cm"].mean())
    srow = {
        "controller": cname, "gated_seeds": str(accepted_seeds), "mppi_eval_sec": esec,
        "init_tip_dist_cm": round(mi, 2), "final_tip_dist_cm": round(mf, 2),
        "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
        "final_joint_err_deg": round(float(df_ep["final_joint_err_deg"].mean()), 2),
        "surviving_mgoal_mass": round(float(df_ep["surviving_mgoal_mass"].mean()), 3),
        "mean_cam_disp_patch": round(float(df_ep["mean_cam_disp_patch"].mean()), 3),
        "mean_odom_err_patch": round(float(df_ep["mean_odom_err_patch"].mean()), 3),
    }
    print("  [SUMMARY]", srow, flush=True)
    if (cname,) not in load_done_keys(mppi_csv, ["controller"]):
        append_csv_row(mppi_csv, srow)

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

    rng_boot = np.random.default_rng(2026227)
    stat_rows = [
        boot_pair(df_ep, cname, pd.read_csv(V21E_EP_CSV), "v21e_unaligned_baseline", rng_boot),
        boot_pair(df_ep, cname, pd.read_csv(V22E_EP_CSV), "v22e_fwd_overlap_H12_self_100", rng_boot),
        boot_pair(df_ep, cname, pd.read_csv(V22F_EP_CSV), "v22f_resnet50_s1_fwd_100", rng_boot),
        boot_pair(df_ep, cname, pd.read_csv(V22F_EP_CSV), "v22f_resnet50_ens3_fwd_100", rng_boot),
        boot_pair(df_ep, cname, pd.read_csv(V22D_EP_CSV), "v22d_fwd_overlap_H12_oracle", rng_boot),
    ]
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v22g_paired_stats.csv"), index=False)
    print("\n--- PAIRED 10K BOOTSTRAP ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)

    render_dashboard(srow, os.path.join(OUT_DIR, "local_v22g_dashboard.png"))

    del env_e, models, resnet_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"\n=== v22G COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)


if __name__ == "__main__":
    main()
