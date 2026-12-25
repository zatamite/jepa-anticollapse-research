"""JEPA v20G (Local RTX 5070 Ti — Real-Video Validation of Mac #21 obs_cent40_OR_iou50_b00):
In v20F, obs_cent40_H12nRisk05->H8b05 set a new standard_15 record (79.59% / 8.81° med)
yet hurt rot_30 (48.79% -> 26.29%) for TWO reasons found by Mac Priority #21:
  1. Centroid-only trigger drops H=12->8 prematurely on rotated-in-place blocks.
  2. nRisk05 itself hurt H=12 inside real-video L6 (+4.92°, p=0.0008).

Tests Mac #21's exact zero-GT fix on frozen 3 x v20_L6_6L_cf_w1_seed{0,1,2}.pt (43x3=129 rollouts):
  - If d_cent > 4.0p OR mask_IoU(mc > 0.25, m_goal > 0.25) < 0.50:
      use (H=12, beta_risk=0.0)   [NO nRisk05!]
    else:
      use (H=8, beta_risk=0.5, raw)

Compares directly against v20D (L6_single_rot3, L6_ens3_b00_H12) and v20F (L6_ens3_obs_cent40).

Outputs in results_v20g/:
  - local_v20g_rot30_episodes.csv
  - local_v20g_std15_episodes.csv
  - local_v20g_summary.csv
  - local_v20g_paired_stats.csv
  - local_v20g_dashboard.png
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
from transformers import AutoImageProcessor, AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v20b_local_l4_blur_fix import (
    PushTWorld,
    render_adv_pusht,
    make_adv_tasks,
    sample_corr_noise,
    build_orbital_arcs,
    TERM_WEIGHTS_12,
    append_csv_row,
    load_done_keys,
    DINO_MODEL_ID,
    PCA_DIM,
)
from run_v20c_local_realvideo_ensemble import (
    compute_cf_mask_ens,
    load_layer_ensemble,
    TERM_WEIGHTS_8,
)
from run_v20d_local_realvideo_rot30_std15 import summarize_group, paired_bootstrap_v20d
from run_v17g_local_obs_hadapt_rot30 import obs_cent_hadapt_selector

OUT_DIR = "results_v20g"
CKPT_DIR = os.path.join("results_v20", "checkpoints")
V20D_ROT_CSV = os.path.join("results_v20d", "local_v20d_rot30_episodes.csv")
V20D_STD_CSV = os.path.join("results_v20d", "local_v20d_std15_episodes.csv")
V20F_ROT_CSV = os.path.join("results_v20f", "local_v20f_rot30_episodes.csv")
V20F_STD_CSV = os.path.join("results_v20f", "local_v20f_std15_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

CFG_NAME = "L6_ens3_obs_cent40_OR_iou50_b00"
FAR_THRESH_PATCHES = 4.0
IOU_THRESH = 0.50

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def plan_mppi_v20g(models, f_prev, f_cur, f_goal, m_goal, state_dict, arcs_12, arcs_8,
                   n_samples=43, iters=3, beta_corr=0.65, init_std=0.70):
    act_dim = models[0].act_dim
    dev = f_cur.device

    mc = compute_cf_mask_ens(models, f_prev, f_cur)
    _, _, d_cent = obs_cent_hadapt_selector(mc, m_goal, k=12, far_thresh_patches=FAR_THRESH_PATCHES)
    mc_b = (mc > 0.25).float()
    mg_b = (m_goal > 0.25).float()
    iou = float(((mc_b * mg_b).sum() / ((mc_b + mg_b).clamp(max=1.0).sum() + 1e-6)).item())

    if d_cent > FAR_THRESH_PATCHES or iou < IOU_THRESH:
        horizon, beta_risk = 12, 0.0
    else:
        horizon, beta_risk = 8, 0.5

    tw = TERM_WEIGHTS_12 if horizon == 12 else TERM_WEIGHTS_8
    arcs_full = arcs_12 if horizon == 12 else arcs_8
    arcs = arcs_full[::2] if n_samples == 43 else arcs_full
    n_rem = n_samples - arcs.shape[0]

    prev_mu = state_dict.get("prev_mu")
    if prev_mu is None:
        mu = torch.zeros(horizon, act_dim, device=dev)
    elif prev_mu.shape[0] == horizon:
        mu = torch.cat([prev_mu[1:], prev_mu[-1:]], dim=0).clone()
    elif prev_mu.shape[0] == 12 and horizon == 8:
        mu = prev_mu[1:9].clone()
    elif prev_mu.shape[0] == 8 and horizon == 12:
        mu = torch.cat([prev_mu[1:], prev_mu[-1:].expand(5, -1)], dim=0).clone()
    else:
        mu = torch.zeros(horizon, act_dim, device=dev)

    std = torch.full((horizon, act_dim), init_std, device=dev)
    w_m = ((0.45 * mc + m_goal).clamp(max=1.0) ** 1.5)
    w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)

    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)

    best_seq = mu.clone()
    best_val = float("inf")

    for it in range(iters):
        if it == 0:
            a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_rem, horizon, act_dim, beta_corr, dev=dev)).clamp(-1.0, 1.0)
            a_mu[0] = mu
            acts = torch.cat([arcs, a_mu], dim=0)
        else:
            acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta_corr, dev=dev)).clamp(-1.0, 1.0)
            acts[0] = best_seq

        fps = [fp0 for _ in models]
        fcs = [fc0 for _ in models]
        costs = [torch.zeros(n_samples, device=dev) for _ in models]

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                ah = acts[:, h]
                wh = tw[h]
                for mi_idx, m in enumerate(models):
                    fn = m(fps[mi_idx], fcs[mi_idx], ah)
                    fps[mi_idx], fcs[mi_idx] = fcs[mi_idx], fn
                    if wh > 0.0:
                        costs[mi_idx] = costs[mi_idx] + wh * ((fn.float() - fg).abs() * w_m).mean(dim=(1, 2, 3))

        cost_stack = torch.stack(costs, dim=0)
        c_mean = cost_stack.mean(dim=0)
        c_std = cost_stack.std(dim=0, unbiased=False)
        cost = c_mean + beta_risk * c_std

        mi = int(torch.argmin(cost).item())
        if float(cost[mi].item()) < best_val:
            best_val = float(cost[mi].item())
            best_seq = acts[mi].clone()
        cn = (cost - cost.min()) / (cost.std() + 1e-6)
        weights = F.softmax(-cn / 0.35, dim=0)
        mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        std = torch.sqrt((weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0) + 1e-4).clamp(min=0.06, max=0.80)

    state_dict["prev_mu"] = mu.detach().clone()
    return mu[0].cpu().numpy(), float(horizon), iou


def render_dashboard(df_sum, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.7))
    fig.suptitle(
        "JEPA v20G: Real-Video Mac #21 Fix (obs_cent40 OR mask_IoU<0.50, b00 @ H=12) on Frozen 3×L6 (43×3=129)",
        fontsize=12.0, fontweight="bold",
    )

    cfg_order = ["L6_single_rot3", "L6_ens3_b00_H12", "L6_ens3_obs_cent40", CFG_NAME]
    cfg_lbls = {
        "L6_single_rot3": "L6_single",
        "L6_ens3_b00_H12": "L6_H12_b00",
        "L6_ens3_obs_cent40": "v20F cent40",
        CFG_NAME: "v20G IoU+b00",
    }
    cfg_cols = {
        "L6_single_rot3": "#64748b",
        "L6_ens3_b00_H12": "#0d9488",
        "L6_ens3_obs_cent40": "#f59e0b",
        CFG_NAME: "#10b981",
    }

    ax0 = axes[0]
    s30 = df_sum[df_sum["slice"] == "rot_30_all"].set_index("config").loc[cfg_order]
    b0 = ax0.bar([cfg_lbls[c] for c in cfg_order], s30["ori_err_reduction_pct"].to_numpy(),
                 color=[cfg_cols[c] for c in cfg_order], edgecolor="#111827")
    ax0.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.5, label="Gate U3 (40%)")
    ymax0 = max(62.0, float(s30["ori_err_reduction_pct"].max()) * 1.28)
    ax0.set_ylim(0, ymax0)
    for b in b0:
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax0.tick_params(axis="x", rotation=14, labelsize=8.3)
    ax0.set_ylabel("Rotation Error Reduction % (↑)")
    ax0.set_title("rot_30_all (n=30): Ori Red %")
    ax0.legend(loc="upper left", frameon=True, fontsize=7.6)
    ax0.grid(axis="y", alpha=0.35)

    ax1 = axes[1]
    s_cfgs = ["L6_ens3_b00_H12", "L6_ens3_obs_cent40", CFG_NAME]
    s15 = df_sum[df_sum["slice"] == "standard_15"].set_index("config").loc[s_cfgs]
    lbls1 = ["v20 raw*", "v20 L4_6L*"] + [cfg_lbls[c] for c in s_cfgs]
    vals1 = [57.04, 79.59] + s15["block_dist_reduction_pct"].tolist()
    cols1 = ["#94a3b8", "#60a5fa"] + [cfg_cols[c] for c in s_cfgs]
    b1 = ax1.bar(lbls1, vals1, color=cols1, edgecolor="#111827")
    ax1.set_ylim(0, max(96.0, max(vals1) * 1.18))
    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax1.tick_params(axis="x", rotation=15, labelsize=8.0)
    ax1.set_ylabel("Block Distance Reduction % (↑)")
    ax1.set_title("standard_15 (n=15): Block Dist Red %")
    ax1.grid(axis="y", alpha=0.35)

    ax2 = axes[2]
    x2 = np.arange(len(cfg_order))
    w2 = 0.35
    d_vals = s30["block_dist_reduction_pct"].to_numpy()
    h_vals = s30["mean_H"].to_numpy()
    bd = ax2.bar(x2 - w2 / 2, d_vals, width=w2, color=[cfg_cols[c] for c in cfg_order], edgecolor="#111827", label="Dist Red % (↑)")
    ax2.set_ylim(0, max(78.0, float(d_vals.max()) * 1.32))
    ax2.set_xticks(x2)
    ax2.set_xticklabels([cfg_lbls[c] for c in cfg_order], rotation=14, fontsize=8.0)
    ax2.set_ylabel("Block Distance Reduction % (↑)")
    ax2.set_title("rot_30_all: Dist Red % & Mean H")
    ax2.grid(axis="y", alpha=0.35)
    for b in bd:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax2_r = ax2.twinx()
    bh = ax2_r.bar(x2 + w2 / 2, h_vals, width=w2, color="#cbd5e1", edgecolor="#111827", hatch="//", label="Mean Horizon H")
    ax2_r.set_ylim(0, 17.5)
    ax2_r.set_ylabel("Mean Horizon H (steps)")
    for b in bh:
        h = b.get_height()
        ax2_r.text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, fontsize=7.3, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v20G REAL-VIDEO MAC #21 FIX (obs_cent40 OR mask_IoU<0.50, b00 @ H=12, {amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = z_bg["val_bgs"]
    assert val_bgs.shape == (50, 460, 460, 3)

    pk = torch.load(os.path.join(CKPT_DIR, "v20_pca_L4_L6.pt"), map_location=device, weights_only=False)
    pm6, pp6, sc6 = pk["pm6"].float().to(device), pk["pp6"].float().to(device), float(pk["sc6"])

    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_L6(frames_336_np):
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(
            pixel_values=(x336 - dino_mean) / dino_std,
            interpolate_pos_encoding=True,
            output_hidden_states=True,
        ).hidden_states[6][:, 1:]
        g24 = (((o24.float() - pm6) @ pp6) / sc6).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

    t_rot10 = make_adv_tasks(20262090, 10, True, val_bgs)
    t_rot20 = make_adv_tasks(20262091, 20, True, val_bgs)
    t_std15 = make_adv_tasks(20262015, 15, False, val_bgs)
    oe10 = float(np.mean([abs(math.degrees(math.atan2(math.sin(ic[4] - math.atan2(stg[5], stg[4])), math.cos(ic[4] - math.atan2(stg[5], stg[4]))))) for ic, stg, _, _, _, _ in t_rot10]))
    print(f"CHECKSUM v20_rot10_orig={oe10:.2f}° (ref 98.82°)", flush=True)
    assert abs(oe10 - 98.82) < 0.15

    models, total_m = load_layer_ensemble(6)
    print(f"Loaded 3xL6 ensemble ({total_m:.3f}M total)", flush=True)
    arcs_12 = build_orbital_arcs(12)
    arcs_8 = build_orbital_arcs(8)

    rot_ep_csv = os.path.join(OUT_DIR, "local_v20g_rot30_episodes.csv")
    std_ep_csv = os.path.join(OUT_DIR, "local_v20g_std15_episodes.csv")
    done_rot = load_done_keys(rot_ep_csv, ["config", "ep"])
    done_std = load_done_keys(std_ep_csv, ["config", "ep"])

    rot_all = [(ep, "rot_10_v20c", t) for ep, t in enumerate(t_rot10)] + [(10 + i, "rot_20_fresh", t) for i, t in enumerate(t_rot20)]
    g_rot_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for _, _, t in rot_all])
    gf_rot = encode_L6(g_rot_imgs)
    gm_rot = compute_cf_mask_ens(models, gf_rot, gf_rot)

    print(f"\n--- Eval 1: {CFG_NAME} on rot_30 (ep=0..29) ---", flush=True)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    tc = time.time()
    for gi, (ep, suite_lbl, (ic, stg, d_live, d_goal, bg_live, bg_goal)) in enumerate(rot_all):
        if (CFG_NAME, str(ep)) in done_rot:
            continue
        sim = PushTWorld(*ic)
        st = sim.get_state()
        th_g = math.atan2(stg[5], stg[4])
        bd0 = float(np.linalg.norm(st[2:4] - stg[2:4]))
        oe0 = abs(math.degrees(math.atan2(math.sin(math.atan2(st[5], st[4]) - th_g), math.cos(math.atan2(st[5], st[4]) - th_g))))
        fr0 = render_adv_pusht(st, d_live[0], val_bgs, bg_live, 0)
        fp = encode_L6(fr0[None])
        fc = fp.clone()
        pst = {}
        hs, ious = [], []
        for t in range(20):
            act, h_s, iou_s = plan_mppi_v20g(models, fp, fc, gf_rot[gi:gi + 1], gm_rot[gi:gi + 1], pst, arcs_12, arcs_8)
            hs.append(h_s)
            ious.append(iou_s)
            st = sim.step(act)
            frn = render_adv_pusht(st, d_live[t + 1], val_bgs, bg_live, t + 1)
            fp, fc = fc, encode_L6(frn[None])
        bdf = float(np.linalg.norm(st[2:4] - stg[2:4]))
        oef = abs(math.degrees(math.atan2(math.sin(math.atan2(st[5], st[4]) - th_g), math.cos(math.atan2(st[5], st[4]) - th_g))))
        append_csv_row(rot_ep_csv, {
            "suite": suite_lbl, "config": CFG_NAME, "ep": ep,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
            "mean_H": round(float(np.mean(hs)), 2),
            "mean_iou": round(float(np.mean(ious)), 3),
        })
        if (ep + 1) % 5 == 0 or ep == 29:
            print(f"  [ep {ep:2d}/29] ori={oe0:.1f}°->{oef:.1f}° | mean_H={np.mean(hs):.2f} | iou={np.mean(ious):.2f} | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] rot_30 done in {time.time()-tc:.1f}s", flush=True)

    g_std_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for t in t_std15])
    gf_std = encode_L6(g_std_imgs)
    gm_std = compute_cf_mask_ens(models, gf_std, gf_std)

    print(f"\n--- Eval 2: {CFG_NAME} on standard_15 (ep=0..14) ---", flush=True)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    tc = time.time()
    for ep, (ic, stg, d_live, d_goal, bg_live, bg_goal) in enumerate(t_std15):
        if (CFG_NAME, str(ep)) in done_std:
            continue
        sim = PushTWorld(*ic)
        st = sim.get_state()
        th_g = math.atan2(stg[5], stg[4])
        bd0 = float(np.linalg.norm(st[2:4] - stg[2:4]))
        oe0 = abs(math.degrees(math.atan2(math.sin(math.atan2(st[5], st[4]) - th_g), math.cos(math.atan2(st[5], st[4]) - th_g))))
        fr0 = render_adv_pusht(st, d_live[0], val_bgs, bg_live, 0)
        fp = encode_L6(fr0[None])
        fc = fp.clone()
        pst = {}
        hs, ious = [], []
        for t in range(20):
            act, h_s, iou_s = plan_mppi_v20g(models, fp, fc, gf_std[ep:ep + 1], gm_std[ep:ep + 1], pst, arcs_12, arcs_8)
            hs.append(h_s)
            ious.append(iou_s)
            st = sim.step(act)
            frn = render_adv_pusht(st, d_live[t + 1], val_bgs, bg_live, t + 1)
            fp, fc = fc, encode_L6(frn[None])
        bdf = float(np.linalg.norm(st[2:4] - stg[2:4]))
        oef = abs(math.degrees(math.atan2(math.sin(math.atan2(st[5], st[4]) - th_g), math.cos(math.atan2(st[5], st[4]) - th_g))))
        append_csv_row(std_ep_csv, {
            "suite": "standard_15", "config": CFG_NAME, "ep": ep,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
            "mean_H": round(float(np.mean(hs)), 2),
            "mean_iou": round(float(np.mean(ious)), 3),
        })
        if (ep + 1) % 5 == 0 or ep == 14:
            print(f"  [std ep {ep:2d}/14] d={bd0:.3f}->{bdf:.3f} | mean_H={np.mean(hs):.2f} | iou={np.mean(ious):.2f} | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] standard_15 done in {time.time()-tc:.1f}s", flush=True)

    common = ["suite", "config", "ep", "init_block_dist", "final_block_dist", "init_ori_err_deg", "final_ori_err_deg", "ori_err_reduction_pct"]
    df_rot_all = pd.concat([
        pd.read_csv(V20D_ROT_CSV)[common],
        pd.read_csv(V20F_ROT_CSV)[common],
        pd.read_csv(rot_ep_csv)[common],
    ], ignore_index=True)
    df_std_all = pd.concat([
        pd.read_csv(V20D_STD_CSV)[common],
        pd.read_csv(V20F_STD_CSV)[common],
        pd.read_csv(std_ep_csv)[common],
    ], ignore_index=True)
    df_f_rot = pd.read_csv(V20F_ROT_CSV)
    df_f_std = pd.read_csv(V20F_STD_CSV)
    df_g_rot = pd.read_csv(rot_ep_csv)
    df_g_std = pd.read_csv(std_ep_csv)

    sum_rows = []
    for sl_name, sl_df in [
        ("rot_10_v20c", df_rot_all[df_rot_all["suite"] == "rot_10_v20c"]),
        ("rot_20_fresh", df_rot_all[df_rot_all["suite"] == "rot_20_fresh"]),
        ("rot_30_all", df_rot_all),
        ("standard_15", df_std_all),
    ]:
        for cname in ["L6_single_rot3", "L6_ens3_b00_H12", "L6_ens3_obs_cent40", CFG_NAME]:
            sub = sl_df[sl_df["config"] == cname]
            if len(sub) > 0:
                row = summarize_group(sub, sl_name, cname)
                if cname == CFG_NAME:
                    ref_h = df_g_rot if sl_name != "standard_15" else df_g_std
                    if sl_name in ("rot_10_v20c", "rot_20_fresh"):
                        ref_h = ref_h[ref_h["suite"] == sl_name]
                    row["mean_H"] = round(float(ref_h["mean_H"].mean()), 2)
                elif cname == "L6_ens3_obs_cent40":
                    ref_h = df_f_rot if sl_name != "standard_15" else df_f_std
                    if sl_name in ("rot_10_v20c", "rot_20_fresh"):
                        ref_h = ref_h[ref_h["suite"] == sl_name]
                    row["mean_H"] = round(float(ref_h["mean_H"].mean()), 2)
                else:
                    row["mean_H"] = 12.0
                sum_rows.append(row)
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(OUT_DIR, "local_v20g_summary.csv"), index=False)

    rng_boot = np.random.default_rng(20262097)
    stat_rows = []
    for sl_name, sl_df in [("rot_30_all", df_rot_all), ("standard_15", df_std_all)]:
        for ref_cfg in ["L6_ens3_b00_H12", "L6_ens3_obs_cent40"]:
            st_r = paired_bootstrap_v20d(sl_df, CFG_NAME, ref_cfg, rng_boot)
            st_r["slice"] = sl_name
            stat_rows.append(st_r)
    cols_ord = ["slice"] + [k for k in stat_rows[0].keys() if k != "slice"]
    df_stats = pd.DataFrame(stat_rows)[cols_ord]
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v20g_paired_stats.csv"), index=False)

    render_dashboard(df_sum, os.path.join(OUT_DIR, "local_v20g_dashboard.png"))

    print(f"\n=== v20G COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    print("\n--- PAIRED 10K BOOTSTRAP ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
