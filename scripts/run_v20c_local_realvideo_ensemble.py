"""JEPA v20C (Local RTX 5070 Ti — Zero-Retraining Risk-Averse Ensemble MPPI on Real Video + Decoys):
Tests whether v17F's statistically locked same-budget risk-averse ensemble MPPI
(43 candidates x 3 seeds = 129 rollouts) transfers from synthetic waves to
v20's real panning photos + 2 spinning orange decoys `rotation_stress_10` suite
(rng=20262090, checksum 98.82 deg) — and whether it flips Gate U3 (>=40%) to PASS!

Evaluates 5 configs across frozen Colab v20 Layer-6 and Layer-4 checkpoints:
  1. L6_ens3_b00_H12  (L6 x 3 = 14.05M, beta=0.0, H=12)
  2. L6_ens3_b05_H8   (L6 x 3 = 14.05M, beta=0.5, H=8)
  3. L6_ens3_b00_H8   (L6 x 3 = 14.05M, beta=0.0, H=8)
  4. L4_ens3_b00_H12  (L4 x 3 = 14.05M, beta=0.0, H=12)
  5. L4_ens3_b05_H8   (L4 x 3 = 14.05M, beta=0.5, H=8)

Outputs in results_v20c/:
  - local_v20c_episodes.csv
  - local_v20c_mppi.csv
  - local_v20c_dashboard.png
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
from transformers import AutoImageProcessor, AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v20b_local_l4_blur_fix import (
    PushTWorld,
    render_adv_pusht,
    make_adv_tasks,
    SpatialViTWM2Frame,
    compute_cf_mask,
    sample_corr_noise,
    build_orbital_arcs,
    TERM_WEIGHTS_12,
    append_csv_row,
    load_done_keys,
    count_params_m,
    DINO_MODEL_ID,
    PCA_DIM,
    GRID_SZ,
)

OUT_DIR = "results_v20c"
CKPT_DIR = os.path.join("results_v20", "checkpoints")
V20_MPPI_CSV = os.path.join("results_v20", "colab_v20_mppi.csv")
os.makedirs(OUT_DIR, exist_ok=True)

TERM_WEIGHTS_8 = [0.0, 0.0, 0.0, 0.15, 0.40, 0.90, 1.70, 3.50]

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def compute_cf_mask_ens(models, f_prev, f_cur):
    return sum(compute_cf_mask(m, f_prev, f_cur, fast_4=False) for m in models) / len(models)


@torch.no_grad()
def plan_mppi_ens_v20c(models, f_prev, f_cur, f_goal, m_goal, state_dict, arcs_12, arcs_8,
                       n_samples=43, beta_risk=0.5, horizon=8, iters=3, beta_corr=0.65, init_std=0.70):
    act_dim = models[0].act_dim
    dev = f_cur.device
    tw = TERM_WEIGHTS_12 if horizon == 12 else TERM_WEIGHTS_8
    arcs_full = arcs_12 if horizon == 12 else arcs_8
    arcs = arcs_full[::2] if n_samples == 43 else arcs_full
    n_rem = n_samples - arcs.shape[0]

    mu = (
        torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
        if state_dict.get("prev_mu") is not None
        else torch.zeros(horizon, act_dim, device=dev)
    )
    std = torch.full((horizon, act_dim), init_std, device=dev)

    mc = compute_cf_mask_ens(models, f_prev, f_cur)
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
    return mu[0].cpu().numpy(), float(np.mean(step_disagreements))


def load_layer_ensemble(layer):
    models = []
    total_m = 0.0
    prefix = "v20_L6_6L_cf_w1" if layer == 6 else "v20_L4_6L_cf_w1"
    for seed in [0, 1, 2]:
        cp = os.path.join(CKPT_DIR, f"{prefix}_seed{seed}.pt")
        m = SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state"])
        m.eval()
        total_m += count_params_m(m)
        models.append(m)
        print(f"Loaded {os.path.basename(cp)} ({count_params_m(m):.3f}M)", flush=True)
    return models, round(total_m, 3)


def render_dashboard(df_c, df_v20_rot, out_path):
    refs = []
    for ctrl, lbl in [
        ("std_dinowm_raw", "v20 raw*"),
        ("L6_cf_w1_6L", "v20 L6_6L*"),
        ("L4_cf_w1_6L", "v20 L4_6L*"),
    ]:
        g = df_v20_rot[df_v20_rot["controller"] == ctrl]
        refs.append({
            "label": lbl,
            "ori_red": float(g["ori_err_reduction_pct"].mean()),
            "dist_red": float(g["block_dist_reduction_pct"].mean()),
        })
    c_rows = []
    for _, r in df_c.iterrows():
        c_rows.append({
            "label": r["config"].replace("_ens3_", "\n"),
            "ori_red": float(r["ori_err_reduction_pct"]),
            "dist_red": float(r["block_dist_reduction_pct"]),
        })
    df_p = pd.DataFrame(refs + c_rows)
    cols = ["#94a3b8", "#0f766e", "#60a5fa", "#14b8a6", "#0d9488", "#2dd4bf", "#3b82f6", "#6366f1"][:len(df_p)]

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.6))
    fig.suptitle(
        "JEPA v20C: Same-Budget Risk-Averse Ensemble MPPI on Real Panning Photos + 2 Spinning Decoys (rot_10, 43x3=129)",
        fontsize=12.3, fontweight="bold",
    )

    ax0 = axes[0]
    bars0 = ax0.bar(df_p["label"], df_p["ori_red"], color=cols, edgecolor="#111827")
    ax0.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.7, label="Gate U3 (40%)")
    ymax0 = max(56.0, float(df_p["ori_red"].max()) * 1.25)
    ax0.set_ylim(0, ymax0)
    ax0.set_title("Rotation Error Reduction % (↑)")
    ax0.tick_params(axis="x", rotation=16, labelsize=8.3)
    for b in bars0:
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, h + ymax0 * 0.02, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax0.legend(loc="upper left", frameon=True, fontsize=8.3)
    ax0.grid(axis="y", alpha=0.35)

    ax1 = axes[1]
    bars1 = ax1.bar(df_p["label"], df_p["dist_red"], color=cols, edgecolor="#111827")
    ymax1 = max(70.0, float(df_p["dist_red"].max()) * 1.22)
    ax1.set_ylim(0, ymax1)
    ax1.set_title("Block Distance Reduction % (↑)")
    ax1.tick_params(axis="x", rotation=16, labelsize=8.3)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + ymax1 * 0.02, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v20C REAL-VIDEO RISK-AVERSE ENSEMBLE MPPI (RTX 5070 Ti, {amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = z_bg["val_bgs"]
    assert val_bgs.shape == (50, 460, 460, 3), f"Unexpected val_bgs shape: {val_bgs.shape}"

    pk = torch.load(os.path.join(CKPT_DIR, "v20_pca_L4_L6.pt"), map_location=device, weights_only=False)
    pca_cfg = {
        4: (pk["pm4"].float().to(device), pk["pp4"].float().to(device), float(pk["sc4"])),
        6: (pk["pm6"].float().to(device), pk["pp6"].float().to(device), float(pk["sc6"])),
    }
    print(f"Loaded v20_pca_L4_L6.pt | L4 scale={pca_cfg[4][2]:.4f} | L6 scale={pca_cfg[6][2]:.4f}", flush=True)

    print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...", flush=True)
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_12(frames_336_np, layer):
        pm, pp, sc = pca_cfg[layer]
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(
            pixel_values=(x336 - dino_mean) / dino_std,
            interpolate_pos_encoding=True,
            output_hidden_states=True,
        ).hidden_states[layer][:, 1:]
        g24 = (((o24.float() - pm) @ pp) / sc).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

    v20_rot10 = make_adv_tasks(20262090, 10, True, val_bgs)
    ib_chk, io_chk = [], []
    for ic, stg, _, _, _, _ in v20_rot10:
        sim = PushTWorld(*ic)
        st0 = sim.get_state()
        thg = math.atan2(stg[5], stg[4])
        ib_chk.append(float(np.linalg.norm(st0[2:4] - stg[2:4])))
        io_chk.append(abs(math.degrees(math.atan2(math.sin(ic[4] - thg), math.cos(ic[4] - thg)))))
    chk_oe = float(np.mean(io_chk))
    print(f"CHECKSUM v20_rot10: init_block_dist={float(np.mean(ib_chk)):.4f} | init_ori_err_deg={chk_oe:.2f}° (ref 98.82°)", flush=True)
    assert abs(chk_oe - 98.82) < 0.15, f"Checksum mismatch: {chk_oe:.2f} vs 98.82!"

    g_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for t in v20_rot10])
    gf_map = {6: encode_12(g_imgs, 6), 4: encode_12(g_imgs, 4)}
    arcs_12 = build_orbital_arcs(12)
    arcs_8 = build_orbital_arcs(8)

    mppi_csv = os.path.join(OUT_DIR, "local_v20c_mppi.csv")
    ep_csv = os.path.join(OUT_DIR, "local_v20c_episodes.csv")
    done_cfg = load_done_keys(mppi_csv, ["config"])

    CONFIGS = [
        ("L6_ens3_b00_H12", 6, 43, 0.0, 12),
        ("L6_ens3_b05_H8",  6, 43, 0.5,  8),
        ("L6_ens3_b00_H8",  6, 43, 0.0,  8),
        ("L4_ens3_b00_H12", 4, 43, 0.0, 12),
        ("L4_ens3_b05_H8",  4, 43, 0.5,  8),
    ]

    for layer in [6, 4]:
        cfgs_l = [c for c in CONFIGS if c[1] == layer]
        if all((c[0],) in done_cfg for c in cfgs_l):
            print(f"  [RESUME] All Layer-{layer} configs already done", flush=True)
            continue
        models, total_m = load_layer_ensemble(layer)
        gf = gf_map[layer]
        gm = compute_cf_mask_ens(models, gf, gf)

        for cname, lyr, nsamp, br, hor in cfgs_l:
            if (cname,) in done_cfg:
                print(f"  [RESUME] Skip {cname}", flush=True)
                continue
            print(f"\n--- Running {cname} (L{lyr}, N={nsamp}x3={nsamp*3}, beta={br}, H={hor}) ---", flush=True)
            torch.manual_seed(0)
            torch.cuda.manual_seed_all(0)
            torch.cuda.synchronize()
            tc = time.time()
            ib, fb, io, fo, disags = [], [], [], [], []
            for idx, (ic, stg, dl, _, cl, _) in enumerate(v20_rot10):
                wd = PushTWorld(*ic)
                st = wd.get_state()
                thg = math.atan2(stg[5], stg[4])

                def oe(s_):
                    return abs(math.degrees(math.atan2(math.sin(math.atan2(s_[5], s_[4]) - thg), math.cos(math.atan2(s_[5], s_[4]) - thg))))

                bd0, oe0 = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
                ib.append(bd0)
                io.append(oe0)
                fr0 = render_adv_pusht(st, dl[0], val_bgs, cl, 0)
                fp = encode_12(fr0[None], lyr)
                fc = fp.clone()
                pst = {}
                ep_d = []
                for t in range(20):
                    act, d_std = plan_mppi_ens_v20c(
                        models, fp, fc, gf[idx:idx + 1], gm[idx:idx + 1], pst, arcs_12, arcs_8,
                        n_samples=nsamp, beta_risk=br, horizon=hor,
                    )
                    ep_d.append(d_std)
                    st = wd.step(act)
                    frn = render_adv_pusht(st, dl[t + 1], val_bgs, cl, t + 1)
                    fp, fc = fc, encode_12(frn[None], lyr)
                bdf, oef = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
                fb.append(bdf)
                fo.append(oef)
                disags.append(float(np.mean(ep_d)))
                append_csv_row(ep_csv, {
                    "config": cname, "layer": lyr, "ep": idx,
                    "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
                    "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
                    "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
                    "mean_ens_cost_std": round(float(np.mean(ep_d)), 4),
                })
            torch.cuda.synchronize()
            esec = round(time.time() - tc, 1)
            mib, mfb, mio, mfo = float(np.mean(ib)), float(np.mean(fb)), float(np.mean(io)), float(np.mean(fo))
            ori_red = 100.0 * (1.0 - mfo / max(mio, 1e-6))
            srow = {
                "config": cname, "layer": lyr, "params_M": total_m, "n_cands": nsamp,
                "total_rollouts": nsamp * 3, "beta_risk": br, "horizon": hor, "mppi_eval_sec": esec,
                "block_dist_reduction_pct": round(100.0 * (1.0 - mfb / mib), 2),
                "final_ori_err_deg": round(mfo, 2),
                "median_ori_err_deg": round(float(np.median(fo)), 2),
                "ori_err_reduction_pct": round(ori_red, 2),
                "solved_le20_cnt": int(sum(1 for v in fo if v <= 20.0)),
                "mean_ens_cost_std": round(float(np.mean(disags)), 4),
                "gate_u3_pass": bool(ori_red >= 40.0),
            }
            print("  [SUMMARY]", srow, flush=True)
            append_csv_row(mppi_csv, srow)

        del models, gm
        gc.collect()
        torch.cuda.empty_cache()

    df_c = pd.read_csv(mppi_csv)
    df_v20 = pd.read_csv(V20_MPPI_CSV)
    df_v20_rot = df_v20[df_v20["suite"] == "rotation_stress_10"].copy()
    render_dashboard(df_c, df_v20_rot, os.path.join(OUT_DIR, "local_v20c_dashboard.png"))

    print(f"\n=== v20C COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print(df_c.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
