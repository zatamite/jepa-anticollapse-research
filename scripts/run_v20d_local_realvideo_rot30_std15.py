"""JEPA v20D (Local RTX 5070 Ti — Real-Video + 2-Decoy n=30 Lock Test & std_15 Check):
Tests whether v20C's Gate U3 PASS (`L6_ens3_b00_H12`, 44.06% on rot_10) holds up across
n=30 paired episodes (rot_10 + 20 fresh rng=20262091 puzzles) vs single-model L6 (seeds 0,1,2
rotated evenly across episodes), AND checks whether the same L6 ensemble closes the gap
on standard_15 (rng=20262015).

Uses exact frozen Colab v20 Layer-6 checkpoints (ZERO retraining):
  results_v20/checkpoints/v20_L6_6L_cf_w1_seed{0,1,2}.pt (14.052M total, shared PCA-96 basis)

Outputs in results_v20d/:
  - local_v20d_rot30_episodes.csv
  - local_v20d_std15_episodes.csv
  - local_v20d_summary.csv
  - local_v20d_paired_stats.csv
  - local_v20d_dashboard.png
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
    compute_cf_mask,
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
    plan_mppi_ens_v20c,
    load_layer_ensemble,
)

OUT_DIR = "results_v20d"
CKPT_DIR = os.path.join("results_v20", "checkpoints")
V20C_EP_CSV = os.path.join("results_v20c", "local_v20c_episodes.csv")
os.makedirs(OUT_DIR, exist_ok=True)

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def plan_mppi_single_v20(model, f_prev, f_cur, f_goal, m_goal, state_dict, arcs_12,
                         n_samples=128, horizon=12, iters=3, beta_corr=0.65, init_std=0.70):
    """Exact single-model v20 L6_cf_w1_6L MPPI planner (32 orbital arcs + 96 correlated samples)."""
    act_dim = model.act_dim
    dev = f_cur.device
    mu = (
        torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
        if state_dict.get("prev_mu") is not None
        else torch.zeros(horizon, act_dim, device=dev)
    )
    std = torch.full((horizon, act_dim), init_std, device=dev)
    m_cur = compute_cf_mask(model, f_prev, f_cur, fast_4=False)
    w_m = ((0.45 * m_cur + m_goal).clamp(max=1.0) ** 1.5)
    w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    n_rem = n_samples - arcs_12.shape[0]
    best_seq = mu.clone()
    best_val = float("inf")
    for it in range(iters):
        if it == 0:
            a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_rem, horizon, act_dim, beta_corr, dev=dev)).clamp(-1.0, 1.0)
            a_mu[0] = mu
            acts = torch.cat([arcs_12, a_mu], dim=0)
        else:
            acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta_corr, dev=dev)).clamp(-1.0, 1.0)
            acts[0] = best_seq
        fp, fc = fp0, fc0
        cost = torch.zeros(n_samples, device=dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                fn = model(fp, fc, acts[:, h])
                fp, fc = fc, fn
                wh = TERM_WEIGHTS_12[h]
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


def summarize_group(df_sub, slice_name, config_name):
    if len(df_sub) == 0:
        return None
    mi = float(df_sub["init_block_dist"].mean())
    mf = float(df_sub["final_block_dist"].mean())
    ioe = float(df_sub["init_ori_err_deg"].mean())
    foe = float(df_sub["final_ori_err_deg"].mean())
    ori_red = 100.0 * (1.0 - foe / max(ioe, 1e-8))
    fo_vals = df_sub["final_ori_err_deg"].to_numpy(dtype=np.float64)
    return {
        "slice": slice_name,
        "config": config_name,
        "n_eps": len(df_sub),
        "block_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-8)), 2),
        "mean_ori_deg": round(foe, 2),
        "median_ori_deg": round(float(np.median(fo_vals)), 2),
        "ori_err_reduction_pct": round(ori_red, 2),
        "solved_le20_pct": round(100.0 * float(np.mean(fo_vals <= 20.0)), 1),
        "gate_u3_pass": bool(ori_red >= 40.0) if "rot" in slice_name else False,
    }


def paired_bootstrap_v20d(df_slice, cfg_a, cfg_b, rng_boot, n_boot=10000):
    a = df_slice[df_slice["config"] == cfg_a].set_index("ep").sort_index()
    b = df_slice[df_slice["config"] == cfg_b].set_index("ep").sort_index()
    assert list(a.index) == list(b.index), f"Episode mismatch {cfg_a} vs {cfg_b}"
    n_eps = len(a)
    d_ori = (a["final_ori_err_deg"] - b["final_ori_err_deg"]).to_numpy(dtype=np.float64)
    d_red = (a["ori_err_reduction_pct"] - b["ori_err_reduction_pct"]).to_numpy(dtype=np.float64)
    d_dst = (
        100.0 * (1.0 - a["final_block_dist"] / a["init_block_dist"].clip(lower=1e-6))
        - 100.0 * (1.0 - b["final_block_dist"] / b["init_block_dist"].clip(lower=1e-6))
    ).to_numpy(dtype=np.float64)
    idx = rng_boot.integers(0, n_eps, size=(n_boot, n_eps))
    b_ori = d_ori[idx].mean(axis=1)
    b_red = d_red[idx].mean(axis=1)
    b_dst = d_dst[idx].mean(axis=1)
    p_ori = float(min(1.0, 2.0 * min(np.mean(b_ori <= 0.0), np.mean(b_ori >= 0.0))))
    p_dst = float(min(1.0, 2.0 * min(np.mean(b_dst <= 0.0), np.mean(b_dst >= 0.0))))
    return {
        "n_eps": n_eps,
        "cfg_a": cfg_a,
        "cfg_b": cfg_b,
        "delta_ori_deg": round(float(d_ori.mean()), 2),
        "ci95_ori_lo": round(float(np.percentile(b_ori, 2.5)), 2),
        "ci95_ori_hi": round(float(np.percentile(b_ori, 97.5)), 2),
        "a_ori_wins": int(np.sum(d_ori < 0.0)),
        "p_ori_two_sided": round(p_ori, 4),
        "delta_ori_red_pct": round(float(d_red.mean()), 2),
        "ci95_red_lo": round(float(np.percentile(b_red, 2.5)), 2),
        "ci95_red_hi": round(float(np.percentile(b_red, 97.5)), 2),
        "delta_dist_red_pct": round(float(d_dst.mean()), 2),
        "ci95_dst_lo": round(float(np.percentile(b_dst, 2.5)), 2),
        "ci95_dst_hi": round(float(np.percentile(b_dst, 97.5)), 2),
        "a_dst_wins": int(np.sum(d_dst > 0.0)),
        "p_dst_two_sided": round(p_dst, 4),
    }


def render_dashboard(df_sum, df_rot30, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    fig.suptitle(
        "JEPA v20D: Real Panning Photos + 2 Spinning Decoys — L6 Ensemble Validation (rot_30 Paired + standard_15)",
        fontsize=12.4, fontweight="bold",
    )

    # Panel 1: rot_10, rot_20_fresh, rot_30 ori red %
    ax0 = axes[0]
    sl_order = ["rot_10_v20c", "rot_20_fresh", "rot_30_all"]
    sl_labels = ["rot_10\n(v20C, n=10)", "rot_20_fresh\n(n=20)", "rot_30_all\n(n=30)"]
    x = np.arange(len(sl_order))
    w = 0.36
    s_vals = [float(df_sum[(df_sum["slice"] == s) & (df_sum["config"] == "L6_single_rot3")]["ori_err_reduction_pct"].iloc[0]) for s in sl_order]
    e_vals = [float(df_sum[(df_sum["slice"] == s) & (df_sum["config"] == "L6_ens3_b00_H12")]["ori_err_reduction_pct"].iloc[0]) for s in sl_order]
    bs = ax0.bar(x - w / 2, s_vals, width=w, color="#64748b", edgecolor="#111827", label="L6_single_rot3")
    be = ax0.bar(x + w / 2, e_vals, width=w, color="#0d9488", edgecolor="#111827", label="L6_ens3_b00_H12")
    ax0.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.6, label="Gate U3 (40%)")
    ymax0 = max(55.0, float(max(s_vals + e_vals)) * 1.28)
    ax0.set_ylim(0, ymax0)
    for r in list(bs) + list(be):
        h = r.get_height()
        ax0.text(r.get_x() + r.get_width() / 2, h + ymax0 * 0.02, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels(sl_labels, fontsize=8.8)
    ax0.set_ylabel("Rotation Error Reduction % (↑)")
    ax0.set_title("Real-Video Rot-Stress: Single vs. Ensemble")
    ax0.legend(loc="upper left", frameon=True, fontsize=7.8)
    ax0.grid(axis="y", alpha=0.35)

    # Panel 2: standard_15 block dist red % vs Colab v20 references
    ax1 = axes[1]
    ens_std = float(df_sum[(df_sum["slice"] == "standard_15") & (df_sum["config"] == "L6_ens3_b00_H12")]["block_dist_reduction_pct"].iloc[0])
    s15_lbls = ["v20 raw*", "v20 L6_6L*", "v20 L4_6L*", "L6_ens3\n(v20D)"]
    s15_vals = [57.04, 66.52, 79.59, ens_std]
    s15_cols = ["#94a3b8", "#0f766e", "#60a5fa", "#14b8a6"]
    b15 = ax1.bar(s15_lbls, s15_vals, color=s15_cols, edgecolor="#111827")
    ymax1 = max(92.0, float(max(s15_vals)) * 1.18)
    ax1.set_ylim(0, ymax1)
    for r in b15:
        h = r.get_height()
        ax1.text(r.get_x() + r.get_width() / 2, h + ymax1 * 0.02, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("Block Distance Reduction % (↑)")
    ax1.set_title("Real-Video standard_15 (n=15)")
    ax1.grid(axis="y", alpha=0.35)

    # Panel 3: Paired rot_30 scatter (L6_single_rot3 x vs L6_ens3_b00_H12 y)
    ax2 = axes[2]
    pa = df_rot30[df_rot30["config"] == "L6_single_rot3"].set_index("ep").sort_index()
    pb = df_rot30[df_rot30["config"] == "L6_ens3_b00_H12"].set_index("ep").sort_index()
    xv = pa["final_ori_err_deg"].to_numpy()
    yv = pb["final_ori_err_deg"].to_numpy()
    suites = pa["suite"].to_numpy()
    lim = max(180.0, float(max(xv.max(), yv.max())) * 1.06)
    ax2.plot([0, lim], [0, lim], "--", color="#64748b", linewidth=1.3, label="Tie (y = x)")
    m_orig = suites == "rot_10_v20c"
    m_frsh = suites == "rot_20_fresh"
    ax2.scatter(xv[m_orig], yv[m_orig], marker="o", s=58, c="#0ea5e9", edgecolor="#111827", label="rot_10 (v20C)")
    ax2.scatter(xv[m_frsh], yv[m_frsh], marker="^", s=58, c="#0d9488", edgecolor="#111827", label="rot_20_fresh")
    ax2.set_xlim(-5, lim)
    ax2.set_ylim(-5, lim)
    ax2.set_xlabel("L6_single_rot3 Final Ori Error (°)")
    ax2.set_ylabel("L6_ens3_b00_H12 Final Ori Error (° ↓ better)")
    ax2.set_title("Paired rot_30: Below Diagonal = Ensemble Wins")
    ax2.legend(loc="upper left", frameon=True, fontsize=8.0)
    ax2.grid(alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v20D REAL-VIDEO L6 ENSEMBLE VALIDATION (rot_30 + std_15, {amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    assert os.path.exists(V20C_EP_CSV), f"Missing {V20C_EP_CSV}"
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

    def suite_stats(tlist, label):
        ib, io = [], []
        for ic, stg, _, _, _, _ in tlist:
            sim = PushTWorld(*ic)
            st0 = sim.get_state()
            thg = math.atan2(stg[5], stg[4])
            ib.append(float(np.linalg.norm(st0[2:4] - stg[2:4])))
            io.append(abs(math.degrees(math.atan2(math.sin(ic[4] - thg), math.cos(ic[4] - thg)))))
        print(f"CHECKSUM {label}: n={len(tlist)} | mean_bd={float(np.mean(ib)):.4f} | mean_oe={float(np.mean(io)):.2f}°", flush=True)
        return float(np.mean(ib)), float(np.mean(io))

    t_rot10 = make_adv_tasks(20262090, 10, True, val_bgs)
    t_rot20 = make_adv_tasks(20262091, 20, True, val_bgs)
    t_std15 = make_adv_tasks(20262015, 15, False, val_bgs)
    _, oe10 = suite_stats(t_rot10, "v20_rot10_orig (rng=20262090)")
    assert abs(oe10 - 98.82) < 0.15, f"rot_10 checksum mismatch: {oe10:.2f}"
    suite_stats(t_rot20, "v20_rot20_fresh (rng=20262091)")
    suite_stats(t_std15, "v20_std15 (rng=20262015)")

    models, total_m = load_layer_ensemble(6)
    arcs_12 = build_orbital_arcs(12)
    arcs_8 = build_orbital_arcs(8)

    rot_ep_csv = os.path.join(OUT_DIR, "local_v20d_rot30_episodes.csv")
    std_ep_csv = os.path.join(OUT_DIR, "local_v20d_std15_episodes.csv")
    done_rot = load_done_keys(rot_ep_csv, ["config", "ep"])
    done_std = load_done_keys(std_ep_csv, ["config", "ep"])

    rot_all = [(ep, "rot_10_v20c", t) for ep, t in enumerate(t_rot10)] + [(10 + i, "rot_20_fresh", t) for i, t in enumerate(t_rot20)]
    g_rot_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for _, _, t in rot_all])
    gf_rot = encode_L6(g_rot_imgs)
    gm_ens_rot = compute_cf_mask_ens(models, gf_rot, gf_rot)
    gm_single_rot = [compute_cf_mask(m, gf_rot, gf_rot) for m in models]

    # 1. Single-model L6 rotated evenly across seeds 0,1,2 on all 30 rot_30 episodes
    print("\n--- Eval 1: L6_single_rot3 on rot_30 (ep=0..29, models[ep % 3], N=128) ---", flush=True)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    tc = time.time()
    for idx, (ep_id, suite_name, (ic, stg, dl, _, cl, _)) in enumerate(rot_all):
        if ("L6_single_rot3", str(ep_id)) in done_rot:
            continue
        m_idx = ep_id % 3
        wd = PushTWorld(*ic)
        st = wd.get_state()
        thg = math.atan2(stg[5], stg[4])

        def oe(s_):
            return abs(math.degrees(math.atan2(math.sin(math.atan2(s_[5], s_[4]) - thg), math.cos(math.atan2(s_[5], s_[4]) - thg))))

        bd0, oe0 = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        fr0 = render_adv_pusht(st, dl[0], val_bgs, cl, 0)
        fp = encode_L6(fr0[None])
        fc = fp.clone()
        pst = {}
        for t in range(20):
            act = plan_mppi_single_v20(models[m_idx], fp, fc, gf_rot[idx:idx + 1], gm_single_rot[m_idx][idx:idx + 1], pst, arcs_12)
            st = wd.step(act)
            frn = render_adv_pusht(st, dl[t + 1], val_bgs, cl, t + 1)
            fp, fc = fc, encode_L6(frn[None])
        bdf, oef = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        append_csv_row(rot_ep_csv, {
            "config": "L6_single_rot3", "suite": suite_name, "ep": ep_id, "seed_used": m_idx,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
            "mean_ens_cost_std": 0.0,
        })
        if (idx + 1) % 5 == 0 or idx == len(rot_all) - 1:
            print(f"  [ep {ep_id:2d}/29 s{m_idx}] ori={oe0:.1f}°->{oef:.1f}° | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] L6_single_rot3 done in {time.time()-tc:.1f}s", flush=True)

    # 2. L6_ens3_b00_H12 on 20 fresh episodes (ep=10..29) + reuse exact ep=0..9 from v20C
    print("\n--- Eval 2: L6_ens3_b00_H12 on rot_20_fresh (ep=10..29, N=43x3=129) ---", flush=True)
    df_v20c = pd.read_csv(V20C_EP_CSV)
    df_c10 = df_v20c[df_v20c["config"] == "L6_ens3_b00_H12"].sort_values("ep")
    assert len(df_c10) == 10, f"Expected 10 v20C rows, got {len(df_c10)}"
    assert abs(float(df_c10["init_ori_err_deg"].mean()) - 98.82) < 0.15
    for _, r in df_c10.iterrows():
        ep_id = int(r["ep"])
        if ("L6_ens3_b00_H12", str(ep_id)) in done_rot:
            continue
        append_csv_row(rot_ep_csv, {
            "config": "L6_ens3_b00_H12", "suite": "rot_10_v20c", "ep": ep_id, "seed_used": -1,
            "init_block_dist": round(float(r["init_block_dist"]), 4),
            "final_block_dist": round(float(r["final_block_dist"]), 4),
            "init_ori_err_deg": round(float(r["init_ori_err_deg"]), 2),
            "final_ori_err_deg": round(float(r["final_ori_err_deg"]), 2),
            "ori_err_reduction_pct": round(float(r["ori_err_reduction_pct"]), 2),
            "mean_ens_cost_std": round(float(r["mean_ens_cost_std"]), 4),
        })

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    tc = time.time()
    for idx in range(10, len(rot_all)):
        ep_id, suite_name, (ic, stg, dl, _, cl, _) = rot_all[idx]
        if ("L6_ens3_b00_H12", str(ep_id)) in done_rot:
            continue
        wd = PushTWorld(*ic)
        st = wd.get_state()
        thg = math.atan2(stg[5], stg[4])

        def oe(s_):
            return abs(math.degrees(math.atan2(math.sin(math.atan2(s_[5], s_[4]) - thg), math.cos(math.atan2(s_[5], s_[4]) - thg))))

        bd0, oe0 = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        fr0 = render_adv_pusht(st, dl[0], val_bgs, cl, 0)
        fp = encode_L6(fr0[None])
        fc = fp.clone()
        pst = {}
        ep_d = []
        for t in range(20):
            act, d_std = plan_mppi_ens_v20c(
                models, fp, fc, gf_rot[idx:idx + 1], gm_ens_rot[idx:idx + 1], pst, arcs_12, arcs_8,
                n_samples=43, beta_risk=0.0, horizon=12,
            )
            ep_d.append(d_std)
            st = wd.step(act)
            frn = render_adv_pusht(st, dl[t + 1], val_bgs, cl, t + 1)
            fp, fc = fc, encode_L6(frn[None])
        bdf, oef = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        append_csv_row(rot_ep_csv, {
            "config": "L6_ens3_b00_H12", "suite": suite_name, "ep": ep_id, "seed_used": -1,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
            "mean_ens_cost_std": round(float(np.mean(ep_d)), 4),
        })
        if (idx - 9) % 5 == 0 or idx == len(rot_all) - 1:
            print(f"  [ep {ep_id:2d}/29 ens3] ori={oe0:.1f}°->{oef:.1f}° | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] L6_ens3_b00_H12 rot_20_fresh done in {time.time()-tc:.1f}s", flush=True)

    # 3. L6_ens3_b00_H12 on standard_15 (ep=0..14)
    print("\n--- Eval 3: L6_ens3_b00_H12 on standard_15 (ep=0..14, N=43x3=129) ---", flush=True)
    g_std_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for t in t_std15])
    gf_std = encode_L6(g_std_imgs)
    gm_ens_std = compute_cf_mask_ens(models, gf_std, gf_std)

    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    tc = time.time()
    for ep_id, (ic, stg, dl, _, cl, _) in enumerate(t_std15):
        if ("L6_ens3_b00_H12", str(ep_id)) in done_std:
            continue
        wd = PushTWorld(*ic)
        st = wd.get_state()
        thg = math.atan2(stg[5], stg[4])

        def oe(s_):
            return abs(math.degrees(math.atan2(math.sin(math.atan2(s_[5], s_[4]) - thg), math.cos(math.atan2(s_[5], s_[4]) - thg))))

        bd0, oe0 = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        fr0 = render_adv_pusht(st, dl[0], val_bgs, cl, 0)
        fp = encode_L6(fr0[None])
        fc = fp.clone()
        pst = {}
        ep_d = []
        for t in range(20):
            act, d_std = plan_mppi_ens_v20c(
                models, fp, fc, gf_std[ep_id:ep_id + 1], gm_ens_std[ep_id:ep_id + 1], pst, arcs_12, arcs_8,
                n_samples=43, beta_risk=0.0, horizon=12,
            )
            ep_d.append(d_std)
            st = wd.step(act)
            frn = render_adv_pusht(st, dl[t + 1], val_bgs, cl, t + 1)
            fp, fc = fc, encode_L6(frn[None])
        bdf, oef = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
        append_csv_row(std_ep_csv, {
            "config": "L6_ens3_b00_H12", "suite": "standard_15", "ep": ep_id,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
            "mean_ens_cost_std": round(float(np.mean(ep_d)), 4),
        })
        if (ep_id + 1) % 5 == 0 or ep_id == len(t_std15) - 1:
            print(f"  [std ep {ep_id:2d}/14 ens3] d={bd0:.3f}->{bdf:.3f} | elapsed={time.time()-tc:.1f}s", flush=True)
    print(f"  [TIMING] L6_ens3_b00_H12 standard_15 done in {time.time()-tc:.1f}s", flush=True)

    df_rot30 = pd.read_csv(rot_ep_csv)
    df_std15 = pd.read_csv(std_ep_csv)
    assert len(df_rot30) == 60, f"Expected 60 rot30 rows, got {len(df_rot30)}"
    assert len(df_std15) == 15, f"Expected 15 std15 rows, got {len(df_std15)}"

    sum_rows = []
    for sl_name, sdf in [
        ("rot_10_v20c", df_rot30[df_rot30["suite"] == "rot_10_v20c"]),
        ("rot_20_fresh", df_rot30[df_rot30["suite"] == "rot_20_fresh"]),
        ("rot_30_all", df_rot30),
    ]:
        for cname in ["L6_single_rot3", "L6_ens3_b00_H12"]:
            sum_rows.append(summarize_group(sdf[sdf["config"] == cname], sl_name, cname))
    sum_rows.append(summarize_group(df_std15, "standard_15", "L6_ens3_b00_H12"))
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(OUT_DIR, "local_v20d_summary.csv"), index=False)

    rng_boot = np.random.default_rng(2026204)
    stat_rows = [
        {"slice": "rot_30_all", **paired_bootstrap_v20d(df_rot30, "L6_ens3_b00_H12", "L6_single_rot3", rng_boot)},
        {"slice": "rot_20_fresh", **paired_bootstrap_v20d(df_rot30[df_rot30["suite"] == "rot_20_fresh"], "L6_ens3_b00_H12", "L6_single_rot3", rng_boot)},
    ]
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v20d_paired_stats.csv"), index=False)

    render_dashboard(df_sum, df_rot30, os.path.join(OUT_DIR, "local_v20d_dashboard.png"))

    print(f"\n=== v20D COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print("\n--- SUMMARY ---", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    print("\n--- PAIRED 10K BOOTSTRAP ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
