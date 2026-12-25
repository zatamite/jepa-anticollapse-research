"""JEPA v20E (Local RTX 5070 Ti — ZERO-Retraining Cross-Depth L4+L6 Split-Brain Consensus):
Tests whether pairing Layer 6's clutter immunity on ugly twists with Layer 4's sharper contact
physics beats pure L6_ens3_b00_H12 (`48.79%` rot_30 / `75.36%` std_15) on the EXACT v20D
real-panning-photo + 2-spinning-decoy suites (`rot_30` + `standard_15`).

Uses all 6 already-frozen Colab v20 checkpoints (ZERO retraining):
  - 3 x v20_L6_6L_cf_w1_seed{0,1,2}.pt (14.052M)
  - 3 x v20_L4_6L_cf_w1_seed{0,1,2}.pt (14.052M)
Single-pass dual-layer DINOv2 extraction (`output_hidden_states=True`).

Planner: `cross_L6_early_L4_late`
  - 32 candidates (16 orbital arcs + 16 correlated Gaussian samples) x 6 models = 192 rollouts
  - z-score normalized ensemble mean cost per depth: z6, z4
  - t_step < 10: 0.75 * z6 + 0.25 * z4
  - t_step >= 10: 0.40 * z6 + 0.60 * z4

Outputs in results_v20e/:
  - local_v20e_rot30_episodes.csv
  - local_v20e_std15_episodes.csv
  - local_v20e_summary.csv
  - local_v20e_paired_stats.csv
  - local_v20e_dashboard.png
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
)
from run_v20d_local_realvideo_rot30_std15 import (
    summarize_group,
    paired_bootstrap_v20d,
)

OUT_DIR = "results_v20e"
CKPT_DIR = os.path.join("results_v20", "checkpoints")
V20D_ROT_CSV = os.path.join("results_v20d", "local_v20d_rot30_episodes.csv")
V20D_STD_CSV = os.path.join("results_v20d", "local_v20d_std15_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def plan_mppi_cross_l6_l4(models_l6, models_l4, f4_p, f4_c, f4_g, m4_g, f6_p, f6_c, f6_g, m6_g,
                          state_dict, arcs_12, t_step, n_samples=32, horizon=12, iters=3,
                          beta_corr=0.65, init_std=0.70):
    act_dim = models_l6[0].act_dim
    dev = f6_c.device
    arcs = arcs_12[::2]  # 16 orbital arcs
    n_rem = n_samples - arcs.shape[0]

    mu = (
        torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
        if state_dict.get("prev_mu") is not None
        else torch.zeros(horizon, act_dim, device=dev)
    )
    std = torch.full((horizon, act_dim), init_std, device=dev)

    mc4 = compute_cf_mask_ens(models_l4, f4_p, f4_c)
    w_m4 = ((0.45 * mc4 + m4_g).clamp(max=1.0) ** 1.5)
    w_m4 = w_m4 / (w_m4.mean(dim=(2, 3), keepdim=True) + 1e-6)

    mc6 = compute_cf_mask_ens(models_l6, f6_p, f6_c)
    w_m6 = ((0.45 * mc6 + m6_g).clamp(max=1.0) ** 1.5)
    w_m6 = w_m6 / (w_m6.mean(dim=(2, 3), keepdim=True) + 1e-6)

    w6_blend, w4_blend = (0.75, 0.25) if t_step < 10 else (0.40, 0.60)

    f4p0 = f4_p.expand(n_samples, -1, -1, -1)
    f4c0 = f4_c.expand(n_samples, -1, -1, -1)
    f4g0 = f4_g.expand(n_samples, -1, -1, -1)
    f6p0 = f6_p.expand(n_samples, -1, -1, -1)
    f6c0 = f6_c.expand(n_samples, -1, -1, -1)
    f6g0 = f6_g.expand(n_samples, -1, -1, -1)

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

        fp4 = [f4p0 for _ in models_l4]
        fc4 = [f4c0 for _ in models_l4]
        c4_list = [torch.zeros(n_samples, device=dev) for _ in models_l4]

        fp6 = [f6p0 for _ in models_l6]
        fc6 = [f6c0 for _ in models_l6]
        c6_list = [torch.zeros(n_samples, device=dev) for _ in models_l6]

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                ah = acts[:, h]
                wh = TERM_WEIGHTS_12[h]
                for i, m in enumerate(models_l6):
                    fn6 = m(fp6[i], fc6[i], ah)
                    fp6[i], fc6[i] = fc6[i], fn6
                    if wh > 0.0:
                        c6_list[i] = c6_list[i] + wh * ((fn6.float() - f6g0).abs() * w_m6).mean(dim=(1, 2, 3))
                for i, m in enumerate(models_l4):
                    fn4 = m(fp4[i], fc4[i], ah)
                    fp4[i], fc4[i] = fc4[i], fn4
                    if wh > 0.0:
                        c4_list[i] = c4_list[i] + wh * ((fn4.float() - f4g0).abs() * w_m4).mean(dim=(1, 2, 3))

        c6 = torch.stack(c6_list, dim=0).mean(dim=0)
        c4 = torch.stack(c4_list, dim=0).mean(dim=0)
        z6 = (c6 - c6.mean()) / (c6.std() + 1e-6)
        z4 = (c4 - c4.mean()) / (c4.std() + 1e-6)
        cost = w6_blend * z6 + w4_blend * z4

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


def render_dashboard(df_sum, df_rot_all, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    fig.suptitle(
        "JEPA v20E: Cross-Depth L6+L4 Split-Brain Consensus on Real Panning Photos + 2 Spinning Decoys",
        fontsize=12.3, fontweight="bold",
    )

    # Panel 1: rot_10, rot_20_fresh, rot_30_all ori red %
    ax0 = axes[0]
    sl_order = ["rot_10_v20c", "rot_20_fresh", "rot_30_all"]
    sl_lbls = ["rot_10\n(n=10)", "rot_20_fresh\n(n=20)", "rot_30_all\n(n=30)"]
    x = np.arange(len(sl_order))
    w = 0.27
    cfgs = ["L6_single_rot3", "L6_ens3_b00_H12", "cross_L6_L4"]
    cols = ["#64748b", "#0d9488", "#f59e0b"]
    names = ["L6_single_rot3", "L6_ens3_H12", "cross_L6+L4"]
    ymax0 = 68.0
    for j, (cf, co, nm) in enumerate(zip(cfgs, cols, names)):
        vals = [float(df_sum[(df_sum["slice"] == s) & (df_sum["config"] == cf)]["ori_err_reduction_pct"].iloc[0]) for s in sl_order]
        ymax0 = max(ymax0, max(vals) * 1.28)
        bs = ax0.bar(x + (j - 1) * w, vals, width=w, color=co, edgecolor="#111827", label=nm)
        for r in bs:
            h = r.get_height()
            ax0.text(r.get_x() + r.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold")
    ax0.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.6, label="Gate U3 (40%)")
    ax0.set_ylim(0, ymax0)
    ax0.set_xticks(x)
    ax0.set_xticklabels(sl_lbls, fontsize=8.6)
    ax0.set_ylabel("Rotation Error Reduction % (↑)")
    ax0.set_title("Real-Video Rot-Stress Ori Red %")
    ax0.legend(loc="upper left", frameon=True, fontsize=7.1, ncol=2)
    ax0.grid(axis="y", alpha=0.35)

    # Panel 2: standard_15 block dist red %
    ax1 = axes[1]
    cr_std = float(df_sum[(df_sum["slice"] == "standard_15") & (df_sum["config"] == "cross_L6_L4")]["block_dist_reduction_pct"].iloc[0])
    s15_lbls = ["v20 raw*", "v20 L6_6L*", "v20 L4_6L*", "L6_ens3", "cross\nL6+L4"]
    s15_vals = [57.04, 66.52, 79.59, 75.36, cr_std]
    s15_cols = ["#94a3b8", "#0f766e", "#60a5fa", "#14b8a6", "#f59e0b"]
    b15 = ax1.bar(s15_lbls, s15_vals, color=s15_cols, edgecolor="#111827")
    ymax1 = max(92.0, max(s15_vals) * 1.18)
    ax1.set_ylim(0, ymax1)
    for r in b15:
        h = r.get_height()
        ax1.text(r.get_x() + r.get_width() / 2, h + ymax1 * 0.02, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_ylabel("Block Distance Reduction % (↑)")
    ax1.set_title("Real-Video standard_15 (n=15)")
    ax1.grid(axis="y", alpha=0.35)

    # Panel 3: rot_30_all Block Dist Red % & Median Ori Error
    ax2 = axes[2]
    xc = np.arange(len(cfgs))
    dst_vals = [float(df_sum[(df_sum["slice"] == "rot_30_all") & (df_sum["config"] == cf)]["block_dist_reduction_pct"].iloc[0]) for cf in cfgs]
    med_vals = [float(df_sum[(df_sum["slice"] == "rot_30_all") & (df_sum["config"] == cf)]["median_ori_deg"].iloc[0]) for cf in cfgs]
    bd = ax2.bar(xc - 0.18, dst_vals, width=0.35, color=cols, edgecolor="#111827", label="Block Dist Red % (↑)")
    ax2.set_ylim(0, max(78.0, max(dst_vals) * 1.32))
    ax2.set_ylabel("Block Distance Red % (↑)")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(names, fontsize=8.4)
    ax2.set_title("rot_30_all: Dist Red % & Median Ori")
    ax2.grid(axis="y", alpha=0.35)
    for r in bd:
        h = r.get_height()
        ax2.text(r.get_x() + r.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax2_r = ax2.twinx()
    bm = ax2_r.bar(xc + 0.18, med_vals, width=0.35, color="#cbd5e1", edgecolor="#111827", hatch="//", label="Median Ori (° ↓)")
    ax2_r.set_ylim(0, max(38.0, max(med_vals) * 1.35))
    ax2_r.set_ylabel("Median Final Ori (° ↓)")
    for r in bm:
        h = r.get_height()
        ax2_r.text(r.get_x() + r.get_width() / 2, h + 0.6, f"{h:.1f}°", ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper center", frameon=True, fontsize=7.4)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v20E CROSS-DEPTH L6+L4 CONSENSUS (ZERO RETRAINING, {amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    assert os.path.exists(V20D_ROT_CSV) and os.path.exists(V20D_STD_CSV), "Missing v20D baseline CSVs!"
    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = z_bg["val_bgs"]
    assert val_bgs.shape == (50, 460, 460, 3)

    pk = torch.load(os.path.join(CKPT_DIR, "v20_pca_L4_L6.pt"), map_location=device, weights_only=False)
    pm4, pp4, sc4 = pk["pm4"].float().to(device), pk["pp4"].float().to(device), float(pk["sc4"])
    pm6, pp6, sc6 = pk["pm6"].float().to(device), pk["pp6"].float().to(device), float(pk["sc6"])
    print(f"Loaded v20_pca_L4_L6.pt | L4={sc4:.4f} | L6={sc6:.4f}", flush=True)

    print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...", flush=True)
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_L4_L6(frames_336_np):
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        hs = dino_model(
            pixel_values=(x336 - dino_mean) / dino_std,
            interpolate_pos_encoding=True,
            output_hidden_states=True,
        ).hidden_states
        o4 = hs[4][:, 1:]
        o6 = hs[6][:, 1:]
        g4 = (((o4.float() - pm4) @ pp4) / sc4).reshape(o4.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        g6 = (((o6.float() - pm6) @ pp6) / sc6).reshape(o6.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(g4, 2, 2).contiguous(), F.avg_pool2d(g6, 2, 2).contiguous()

    t_rot10 = make_adv_tasks(20262090, 10, True, val_bgs)
    t_rot20 = make_adv_tasks(20262091, 20, True, val_bgs)
    t_std15 = make_adv_tasks(20262015, 15, False, val_bgs)
    oe10 = float(np.mean([
        abs(math.degrees(math.atan2(math.sin(ic[4] - math.atan2(stg[5], stg[4])), math.cos(ic[4] - math.atan2(stg[5], stg[4])))))
        for ic, stg, _, _, _, _ in t_rot10
    ]))
    print(f"CHECKSUM v20_rot10_orig={oe10:.2f}° (ref 98.82°)", flush=True)
    assert abs(oe10 - 98.82) < 0.15

    models_l6, m6 = load_layer_ensemble(6)
    models_l4, m4 = load_layer_ensemble(4)
    print(f"Total dual-depth ensemble: {m6 + m4:.3f}M (3xL6 + 3xL4, 32x6=192 rollouts)", flush=True)
    arcs_12 = build_orbital_arcs(12)

    rot_ep_csv = os.path.join(OUT_DIR, "local_v20e_rot30_episodes.csv")
    std_ep_csv = os.path.join(OUT_DIR, "local_v20e_std15_episodes.csv")
    done_rot = load_done_keys(rot_ep_csv, ["config", "ep"])
    done_std = load_done_keys(std_ep_csv, ["config", "ep"])

    rot_all = [(ep, "rot_10_v20c", t) for ep, t in enumerate(t_rot10)] + [(10 + i, "rot_20_fresh", t) for i, t in enumerate(t_rot20)]
    g_rot_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for _, _, t in rot_all])
    gf4_rot, gf6_rot = encode_L4_L6(g_rot_imgs)
    gm4_rot = compute_cf_mask_ens(models_l4, gf4_rot, gf4_rot)
    gm6_rot = compute_cf_mask_ens(models_l6, gf6_rot, gf6_rot)

    cname = "cross_L6_L4"
    print(f"\n--- Eval 1: {cname} on rot_30 (ep=0..29, N=32x6=192) ---", flush=True)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    tc = time.time()
    for idx, (ep_id, suite_name, (ic, stg, dl, _, cl, _)) in enumerate(rot_all):
        if (cname, str(ep_id)) in done_rot:
            continue
        wd = PushTWorld(*ic)
        st = wd.get_state()
        thg = math.atan2(stg[5], stg[4])

        def oe(s_):
            return abs(math.degrees(math.atan2(math.sin(math.atan2(s_[5], s_[4]) - thg), math.cos(math.atan2(s_[5], s_[4]) - thg))))

        bd0, oe0 = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        fr0 = render_adv_pusht(st, dl[0], val_bgs, cl, 0)
        f4p, f6p = encode_L4_L6(fr0[None])
        f4c, f6c = f4p.clone(), f6p.clone()
        pst = {}
        for t in range(20):
            act = plan_mppi_cross_l6_l4(
                models_l6, models_l4, f4p, f4c, gf4_rot[idx:idx + 1], gm4_rot[idx:idx + 1],
                f6p, f6c, gf6_rot[idx:idx + 1], gm6_rot[idx:idx + 1], pst, arcs_12, t_step=t,
            )
            st = wd.step(act)
            frn = render_adv_pusht(st, dl[t + 1], val_bgs, cl, t + 1)
            f4n, f6n = encode_L4_L6(frn[None])
            f4p, f4c = f4c, f4n
            f6p, f6c = f6c, f6n
        bdf, oef = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        append_csv_row(rot_ep_csv, {
            "config": cname, "suite": suite_name, "ep": ep_id, "seed_used": -2,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
            "mean_ens_cost_std": 0.0,
        })
        if (idx + 1) % 5 == 0 or idx == len(rot_all) - 1:
            print(f"  [ep {ep_id:2d}/29 cross] ori={oe0:.1f}°->{oef:.1f}° | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] {cname} rot_30 done in {time.time()-tc:.1f}s", flush=True)

    print(f"\n--- Eval 2: {cname} on standard_15 (ep=0..14, N=32x6=192) ---", flush=True)
    g_std_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for t in t_std15])
    gf4_std, gf6_std = encode_L4_L6(g_std_imgs)
    gm4_std = compute_cf_mask_ens(models_l4, gf4_std, gf4_std)
    gm6_std = compute_cf_mask_ens(models_l6, gf6_std, gf6_std)

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    tc = time.time()
    for ep_id, (ic, stg, dl, _, cl, _) in enumerate(t_std15):
        if (cname, str(ep_id)) in done_std:
            continue
        wd = PushTWorld(*ic)
        st = wd.get_state()
        thg = math.atan2(stg[5], stg[4])

        def oe(s_):
            return abs(math.degrees(math.atan2(math.sin(math.atan2(s_[5], s_[4]) - thg), math.cos(math.atan2(s_[5], s_[4]) - thg))))

        bd0, oe0 = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        fr0 = render_adv_pusht(st, dl[0], val_bgs, cl, 0)
        f4p, f6p = encode_L4_L6(fr0[None])
        f4c, f6c = f4p.clone(), f6p.clone()
        pst = {}
        for t in range(20):
            act = plan_mppi_cross_l6_l4(
                models_l6, models_l4, f4p, f4c, gf4_std[ep_id:ep_id + 1], gm4_std[ep_id:ep_id + 1],
                f6p, f6c, gf6_std[ep_id:ep_id + 1], gm6_std[ep_id:ep_id + 1], pst, arcs_12, t_step=t,
            )
            st = wd.step(act)
            frn = render_adv_pusht(st, dl[t + 1], val_bgs, cl, t + 1)
            f4n, f6n = encode_L4_L6(frn[None])
            f4p, f4c = f4c, f4n
            f6p, f6c = f6c, f6n
        bdf, oef = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        append_csv_row(std_ep_csv, {
            "config": cname, "suite": "standard_15", "ep": ep_id,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
            "mean_ens_cost_std": 0.0,
        })
        if (ep_id + 1) % 5 == 0 or ep_id == len(t_std15) - 1:
            print(f"  [std ep {ep_id:2d}/14 cross] d={bd0:.3f}->{bdf:.3f} | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] {cname} standard_15 done in {time.time()-tc:.1f}s", flush=True)

    df_d_rot = pd.read_csv(V20D_ROT_CSV)
    df_d_std = pd.read_csv(V20D_STD_CSV)
    df_e_rot = pd.read_csv(rot_ep_csv)
    df_e_std = pd.read_csv(std_ep_csv)
    df_rot_all = pd.concat([df_d_rot, df_e_rot], ignore_index=True)
    df_std_all = pd.concat([df_d_std, df_e_std], ignore_index=True)

    sum_rows = []
    for sl_name, sdf in [
        ("rot_10_v20c", df_rot_all[df_rot_all["suite"] == "rot_10_v20c"]),
        ("rot_20_fresh", df_rot_all[df_rot_all["suite"] == "rot_20_fresh"]),
        ("rot_30_all", df_rot_all),
    ]:
        for cf in ["L6_single_rot3", "L6_ens3_b00_H12", cname]:
            sum_rows.append(summarize_group(sdf[sdf["config"] == cf], sl_name, cf))
    for cf in ["L6_ens3_b00_H12", cname]:
        sum_rows.append(summarize_group(df_std_all[df_std_all["config"] == cf], "standard_15", cf))
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(OUT_DIR, "local_v20e_summary.csv"), index=False)

    rng_boot = np.random.default_rng(2026205)
    stat_rows = [
        {"slice": "rot_30_all", **paired_bootstrap_v20d(df_rot_all, cname, "L6_ens3_b00_H12", rng_boot)},
        {"slice": "rot_30_all", **paired_bootstrap_v20d(df_rot_all, cname, "L6_single_rot3", rng_boot)},
        {"slice": "rot_20_fresh", **paired_bootstrap_v20d(df_rot_all[df_rot_all["suite"] == "rot_20_fresh"], cname, "L6_ens3_b00_H12", rng_boot)},
        {"slice": "standard_15", **paired_bootstrap_v20d(df_std_all, cname, "L6_ens3_b00_H12", rng_boot)},
    ]
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v20e_paired_stats.csv"), index=False)

    render_dashboard(df_sum, df_rot_all, os.path.join(OUT_DIR, "local_v20e_dashboard.png"))

    print(f"\n=== v20E COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print("\n--- SUMMARY ---", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    print("\n--- PAIRED 10K BOOTSTRAP ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
