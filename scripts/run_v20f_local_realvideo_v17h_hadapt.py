"""JEPA v20F (Local RTX 5070 Ti — Zero-Retraining Real-Video Transfer of v17H obs_cent40 H_adapt):
Tests our all-time synthetic Push-T record planner (v17H: obs_cent40_H12nRisk05_to_H8b05)
on our frozen 3 x v20_L6_6L_cf_w1_seed{0,1,2}.pt ensemble (14.052M, 43x3=129 rollouts) across
exact paired rot_30 (rot_10 rng=20262090 checksum 98.82° + rot_20_fresh rng=20262091) and
standard_15 (rng=20262015) real panning photos + 2 spinning orange decoys.

Compares directly against v20D paired baselines (L6_single_rot3, L6_ens3_b00_H12).

Outputs in results_v20f/:
  - local_v20f_rot30_episodes.csv
  - local_v20f_std15_episodes.csv
  - local_v20f_summary.csv
  - local_v20f_paired_stats.csv
  - local_v20f_dashboard.png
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
from run_v20d_local_realvideo_rot30_std15 import (
    summarize_group,
    paired_bootstrap_v20d,
)
from run_v17g_local_obs_hadapt_rot30 import obs_cent_hadapt_selector

OUT_DIR = "results_v20f"
CKPT_DIR = os.path.join("results_v20", "checkpoints")
V20D_ROT_CSV = os.path.join("results_v20d", "local_v20d_rot30_episodes.csv")
V20D_STD_CSV = os.path.join("results_v20d", "local_v20d_std15_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

CFG_NAME = "L6_ens3_obs_cent40"
FAR_THRESH_PATCHES = 4.0

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def plan_mppi_v20f(models, f_prev, f_cur, f_goal, m_goal, state_dict, arcs_12, arcs_8,
                   n_samples=43, iters=3, beta_corr=0.65, init_std=0.70):
    """v17H obs_cent40_H12nRisk05_to_H8b05 adapted for 2-frame v20 L6_6L ensemble."""
    act_dim = models[0].act_dim
    dev = f_cur.device

    mc = compute_cf_mask_ens(models, f_prev, f_cur)
    horizon, d_cent, _ = obs_cent_hadapt_selector(mc, m_goal, k=12, far_thresh_patches=FAR_THRESH_PATCHES)
    # obs_cent_hadapt_selector returns (12, 0.0, d_cent) if d_cent > thresh else (8, 0.5, d_cent)
    # Override to v17H rule: H=12 -> beta=0.5 norm_risk; H=8 -> beta=0.5 raw risk.
    beta_risk = 0.5
    risk_mode = "norm" if horizon == 12 else "raw"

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
    step_disagreements = []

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
        if risk_mode == "norm":
            cost = c_mean + beta_risk * (c_std / (c_mean.detach() + 0.5))
        else:
            cost = c_mean + beta_risk * c_std
        step_disagreements.append(float(c_std.mean().item()))

        mi = int(torch.argmin(cost).item())
        if float(cost[mi].item()) < best_val:
            best_val = float(cost[mi].item())
            best_seq = acts[mi].clone()
        cn = (cost - cost.min()) / (cost.std() + 1e-6)
        weights = F.softmax(-cn / 0.35, dim=0)
        mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        std = torch.sqrt((weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0) + 1e-4).clamp(min=0.06, max=0.80)

    state_dict["prev_mu"] = mu.detach().clone()
    return mu[0].cpu().numpy(), float(np.mean(step_disagreements)), float(horizon)


def render_dashboard(df_sum, df_rot30_all, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.7))
    fig.suptitle(
        "JEPA v20F: v17H obs_cent40 H_adapt Transfer to Real Panning Photos + 2 Spinning Decoys (Frozen 3xL6, 43x3=129)",
        fontsize=12.0, fontweight="bold",
    )

    # Panel 1: Ori Red % across rot_10 / rot_20_fresh / rot_30_all
    ax0 = axes[0]
    sl_order = ["rot_10_v20c", "rot_20_fresh", "rot_30_all"]
    sl_labels = ["rot_10\n(n=10)", "rot_20_fresh\n(n=20)", "rot_30_all\n(n=30)"]
    cfg_order = ["L6_single_rot3", "L6_ens3_b00_H12", CFG_NAME]
    cfg_lbls = {"L6_single_rot3": "L6_single_rot3", "L6_ens3_b00_H12": "L6_ens3_H12", CFG_NAME: "L6_obs_cent40"}
    cfg_cols = {"L6_single_rot3": "#64748b", "L6_ens3_b00_H12": "#0d9488", CFG_NAME: "#f59e0b"}

    x = np.arange(len(sl_order))
    w = 0.25
    ymax0 = 65.0
    for ci, cname in enumerate(cfg_order):
        vals = [float(df_sum[(df_sum["slice"] == s) & (df_sum["config"] == cname)]["ori_err_reduction_pct"].iloc[0]) for s in sl_order]
        ymax0 = max(ymax0, max(vals) * 1.32)
        bars = ax0.bar(x + (ci - 1) * w, vals, width=w, color=cfg_cols[cname], edgecolor="#111827", label=cfg_lbls[cname])
        for b in bars:
            h = b.get_height()
            ax0.text(b.get_x() + b.get_width() / 2, h + 1.1, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax0.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.5, label="Gate U3 (40%)")
    ax0.set_ylim(0, ymax0)
    ax0.set_xticks(x)
    ax0.set_xticklabels(sl_labels, fontsize=8.8)
    ax0.set_ylabel("Rotation Error Reduction % (↑)")
    ax0.set_title("Real-Video Rot-Stress Ori Red %")
    ax0.legend(loc="upper left", frameon=True, fontsize=7.4, ncol=2)
    ax0.grid(axis="y", alpha=0.35)

    # Panel 2: standard_15 Block Dist Red %
    ax1 = axes[1]
    ens_std = float(df_sum[(df_sum["slice"] == "standard_15") & (df_sum["config"] == "L6_ens3_b00_H12")]["block_dist_reduction_pct"].iloc[0])
    v20f_std = float(df_sum[(df_sum["slice"] == "standard_15") & (df_sum["config"] == CFG_NAME)]["block_dist_reduction_pct"].iloc[0])
    s_lbls = ["v20 raw*", "v20 L6_6L*", "v20 L4_6L*", "L6_ens3_H12", "L6_obs_cent40"]
    s_vals = [57.04, 66.52, 79.59, ens_std, v20f_std]
    s_cols = ["#94a3b8", "#0f766e", "#60a5fa", "#14b8a6", "#f59e0b"]
    b1 = ax1.bar(s_lbls, s_vals, color=s_cols, edgecolor="#111827")
    ymax1 = max(95.0, max(s_vals) * 1.18)
    ax1.set_ylim(0, ymax1)
    for b in b1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax1.tick_params(axis="x", rotation=15, labelsize=8.1)
    ax1.set_ylabel("Block Distance Reduction % (↑)")
    ax1.set_title("Real-Video standard_15 (n=15)")
    ax1.grid(axis="y", alpha=0.35)

    # Panel 3: rot_30_all Block Dist Red % + Median Ori
    ax2 = axes[2]
    x2 = np.arange(len(cfg_order))
    w2 = 0.34
    s30 = df_sum[df_sum["slice"] == "rot_30_all"].set_index("config").loc[cfg_order]
    d_vals = s30["block_dist_reduction_pct"].to_numpy()
    m_vals = s30["median_ori_deg"].to_numpy()
    bd = ax2.bar(x2 - w2 / 2, d_vals, width=w2, color=[cfg_cols[c] for c in cfg_order], edgecolor="#111827", label="Dist Red % (↑)")
    ax2.set_ylim(0, max(78.0, float(d_vals.max()) * 1.32))
    ax2.set_ylabel("Block Distance Reduction % (↑)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([cfg_lbls[c] for c in cfg_order], fontsize=8.4)
    ax2.set_title("rot_30_all: Dist Red % & Median Ori")
    ax2.grid(axis="y", alpha=0.35)
    for b in bd:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    ax2_r = ax2.twinx()
    bm = ax2_r.bar(x2 + w2 / 2, m_vals, width=w2, color="#cbd5e1", edgecolor="#111827", hatch="//", label="Median Ori (° ↓)")
    ax2_r.set_ylim(0, max(60.0, float(m_vals.max()) * 1.55))
    ax2_r.set_ylabel("Median Final Ori Error (° ↓)")
    for b in bm:
        h = b.get_height()
        ax2_r.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}°", ha="center", va="bottom", fontsize=7.3, fontweight="bold")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, fontsize=7.4, ncol=2)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v20F REAL-VIDEO v17H obs_cent40 TRANSFER (ZERO RETRAINING, {amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    assert os.path.exists(V20D_ROT_CSV), f"Missing {V20D_ROT_CSV}"
    assert os.path.exists(V20D_STD_CSV), f"Missing {V20D_STD_CSV}"

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = z_bg["val_bgs"]
    assert val_bgs.shape == (50, 460, 460, 3), f"Unexpected val_bgs shape: {val_bgs.shape}"

    pk = torch.load(os.path.join(CKPT_DIR, "v20_pca_L4_L6.pt"), map_location=device, weights_only=False)
    pm6, pp6, sc6 = pk["pm6"].float().to(device), pk["pp6"].float().to(device), float(pk["sc6"])
    print(f"Loaded v20_pca_L4_L6.pt (L6 scale={sc6:.4f})", flush=True)

    print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...", flush=True)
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

    def check_oe(tlist, label):
        oes = []
        for ic, stg, _, _, _, _ in tlist:
            thg = math.atan2(stg[5], stg[4])
            oes.append(abs(math.degrees(math.atan2(math.sin(ic[4] - thg), math.cos(ic[4] - thg)))))
        m_oe = float(np.mean(oes))
        print(f"CHECKSUM {label}: n={len(tlist)} | mean_oe={m_oe:.2f}°", flush=True)
        return m_oe

    t_rot10 = make_adv_tasks(20262090, 10, True, val_bgs)
    t_rot20 = make_adv_tasks(20262091, 20, True, val_bgs)
    t_std15 = make_adv_tasks(20262015, 15, False, val_bgs)
    oe10 = check_oe(t_rot10, "v20_rot10_orig (rng=20262090)")
    assert abs(oe10 - 98.82) < 0.15, f"rot_10 checksum mismatch: {oe10:.2f}"
    check_oe(t_rot20, "v20_rot20_fresh (rng=20262091)")
    check_oe(t_std15, "v20_std15 (rng=20262015)")

    models, total_m = load_layer_ensemble(6)
    print(f"Loaded 3xL6 ensemble ({total_m:.3f}M total, 43x3=129 rollouts)", flush=True)
    arcs_12 = build_orbital_arcs(12)
    arcs_8 = build_orbital_arcs(8)

    rot_ep_csv = os.path.join(OUT_DIR, "local_v20f_rot30_episodes.csv")
    std_ep_csv = os.path.join(OUT_DIR, "local_v20f_std15_episodes.csv")
    done_rot = load_done_keys(rot_ep_csv, ["config", "ep"])
    done_std = load_done_keys(std_ep_csv, ["config", "ep"])

    rot_all = [(ep, "rot_10_v20c", t) for ep, t in enumerate(t_rot10)] + [(10 + i, "rot_20_fresh", t) for i, t in enumerate(t_rot20)]
    g_rot_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for _, _, t in rot_all])
    gf_rot = encode_L6(g_rot_imgs)
    gm_rot = compute_cf_mask_ens(models, gf_rot, gf_rot)

    print(f"\n--- Eval 1: {CFG_NAME} on rot_30 (ep=0..29, N=43x3=129) ---", flush=True)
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
        hs, dis = [], []
        for t in range(20):
            act, d_s, h_s = plan_mppi_v20f(models, fp, fc, gf_rot[gi:gi + 1], gm_rot[gi:gi + 1], pst, arcs_12, arcs_8)
            hs.append(h_s)
            dis.append(d_s)
            st = sim.step(act)
            frn = render_adv_pusht(st, d_live[t + 1], val_bgs, bg_live, t + 1)
            fp, fc = fc, encode_L6(frn[None])
        bdf = float(np.linalg.norm(st[2:4] - stg[2:4]))
        oef = abs(math.degrees(math.atan2(math.sin(math.atan2(st[5], st[4]) - th_g), math.cos(math.atan2(st[5], st[4]) - th_g))))
        ori_red = 100.0 * (1.0 - oef / max(oe0, 1e-6))
        append_csv_row(rot_ep_csv, {
            "suite": suite_lbl, "config": CFG_NAME, "ep": ep,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(ori_red, 2),
            "mean_H": round(float(np.mean(hs)), 2),
            "mean_disagree": round(float(np.mean(dis)), 5),
        })
        if (ep + 1) % 5 == 0 or ep == 29:
            print(f"  [ep {ep:2d}/29 {CFG_NAME}] ori={oe0:.1f}°->{oef:.1f}° | mean_H={np.mean(hs):.2f} | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] {CFG_NAME} rot_30 done in {time.time()-tc:.1f}s", flush=True)

    g_std_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for t in t_std15])
    gf_std = encode_L6(g_std_imgs)
    gm_std = compute_cf_mask_ens(models, gf_std, gf_std)

    print(f"\n--- Eval 2: {CFG_NAME} on standard_15 (ep=0..14, N=43x3=129) ---", flush=True)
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
        hs, dis = [], []
        for t in range(20):
            act, d_s, h_s = plan_mppi_v20f(models, fp, fc, gf_std[ep:ep + 1], gm_std[ep:ep + 1], pst, arcs_12, arcs_8)
            hs.append(h_s)
            dis.append(d_s)
            st = sim.step(act)
            frn = render_adv_pusht(st, d_live[t + 1], val_bgs, bg_live, t + 1)
            fp, fc = fc, encode_L6(frn[None])
        bdf = float(np.linalg.norm(st[2:4] - stg[2:4]))
        oef = abs(math.degrees(math.atan2(math.sin(math.atan2(st[5], st[4]) - th_g), math.cos(math.atan2(st[5], st[4]) - th_g))))
        ori_red = 100.0 * (1.0 - oef / max(oe0, 1e-6))
        append_csv_row(std_ep_csv, {
            "suite": "standard_15", "config": CFG_NAME, "ep": ep,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(ori_red, 2),
            "mean_H": round(float(np.mean(hs)), 2),
            "mean_disagree": round(float(np.mean(dis)), 5),
        })
        if (ep + 1) % 5 == 0 or ep == 14:
            print(f"  [std ep {ep:2d}/14 {CFG_NAME}] d={bd0:.3f}->{bdf:.3f} | mean_H={np.mean(hs):.2f} | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] {CFG_NAME} standard_15 done in {time.time()-tc:.1f}s", flush=True)

    # Combine with v20D paired baselines
    df_v20d_rot = pd.read_csv(V20D_ROT_CSV)
    df_v20d_std = pd.read_csv(V20D_STD_CSV)
    df_v20f_rot = pd.read_csv(rot_ep_csv)
    df_v20f_std = pd.read_csv(std_ep_csv)

    common_cols = ["suite", "config", "ep", "init_block_dist", "final_block_dist", "init_ori_err_deg", "final_ori_err_deg", "ori_err_reduction_pct"]
    df_rot_all = pd.concat([df_v20d_rot[common_cols], df_v20f_rot[common_cols]], ignore_index=True)
    df_std_all = pd.concat([df_v20d_std[common_cols], df_v20f_std[common_cols]], ignore_index=True)

    sum_rows = []
    for sl_name, sl_df in [
        ("rot_10_v20c", df_rot_all[df_rot_all["suite"] == "rot_10_v20c"]),
        ("rot_20_fresh", df_rot_all[df_rot_all["suite"] == "rot_20_fresh"]),
        ("rot_30_all", df_rot_all),
        ("standard_15", df_std_all),
    ]:
        for cname in ["L6_single_rot3", "L6_ens3_b00_H12", CFG_NAME]:
            sub = sl_df[sl_df["config"] == cname]
            if len(sub) > 0:
                row = summarize_group(sub, sl_name, cname)
                if cname == CFG_NAME:
                    ref_h = df_v20f_rot if sl_name != "standard_15" else df_v20f_std
                    if sl_name in ("rot_10_v20c", "rot_20_fresh"):
                        ref_h = ref_h[ref_h["suite"] == sl_name]
                    row["mean_H"] = round(float(ref_h["mean_H"].mean()), 2)
                else:
                    row["mean_H"] = 12.0
                sum_rows.append(row)
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(OUT_DIR, "local_v20f_summary.csv"), index=False)

    rng_boot = np.random.default_rng(20262099)
    stat_rows = []
    for sl_name, sl_df in [
        ("rot_30_all", df_rot_all),
        ("rot_20_fresh", df_rot_all[df_rot_all["suite"] == "rot_20_fresh"]),
        ("standard_15", df_std_all),
    ]:
        for ref_cfg in ["L6_ens3_b00_H12", "L6_single_rot3"]:
            if len(sl_df[sl_df["config"] == ref_cfg]) == len(sl_df[sl_df["config"] == CFG_NAME]):
                st_r = paired_bootstrap_v20d(sl_df, CFG_NAME, ref_cfg, rng_boot)
                st_r["slice"] = sl_name
                stat_rows.append(st_r)
    cols_ord = ["slice"] + [k for k in stat_rows[0].keys() if k != "slice"]
    df_stats = pd.DataFrame(stat_rows)[cols_ord]
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v20f_paired_stats.csv"), index=False)

    render_dashboard(df_sum, df_rot_all, os.path.join(OUT_DIR, "local_v20f_dashboard.png"))

    print(f"\n=== v20F COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print("\n--- SUMMARY ---", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    print("\n--- PAIRED 10K BOOTSTRAP ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
