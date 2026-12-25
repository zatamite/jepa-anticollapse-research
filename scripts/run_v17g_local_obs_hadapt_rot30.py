"""JEPA v17G (Local RTX 5070 Ti — Zero-Retraining Validation of Mac Priority #14's
Observable Latent/Mask-Gated `H_adapt` & Priority #10's Normalized-Risk `H=12` on `rot_30`).

Evaluates 2 configs across the EXACT rot_30 suite (ep=0..9 rng=9090 + ep=10..29 rng=19090)
using the 3 already-frozen v17B checkpoints (5.010M total, shared PCA-64 basis, 43x3=129 rollouts):
  1. obs_cent_H12b00_to_H8b05 (ZERO GT physics: top-12 peak centroid dist > 3.2p -> b00_H12, else b05_H8)
  2. ens3_sb43_nRisk05_H12    (fixed H=12, normalized risk: c_mean + 0.5 * c_std / (c_mean.detach() + 0.5))

Combines with v17F (b00_H12, b05_H8, b00_H8) for 5-way rot_30 summary, 10k paired bootstrap,
and 3-panel dashboard.

Outputs in results_v17g/:
  - local_v17g_episodes.csv
  - local_v17g_timing.csv
  - local_v17g_rot30_all_episodes.csv
  - local_v17g_rot30_summary.csv
  - local_v17g_rot30_paired_stats.csv
  - local_v17g_rot30_dashboard.png
"""

import csv
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymunk
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel


def count_params_m(model: nn.Module) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 3)


def append_csv_row(csv_path, row_dict):
    exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row_dict)
        f.flush()


def load_done_keys(csv_path, key_cols):
    if not os.path.exists(csv_path):
        return set()
    try:
        df = pd.read_csv(csv_path)
        if len(df) == 0:
            return set()
        return set(tuple(str(r[k]) for k in key_cols) for _, r in df.iterrows())
    except Exception:
        return set()


def obs_cent_hadapt_selector(m_cur, m_goal, k=12, far_thresh_patches=3.2):
    """ZERO GT physics — uses only observable counterfactual masks (1, 1, G, G)!"""
    mc, mg = m_cur.reshape(-1), m_goal.reshape(-1)
    G = int(round(mc.numel() ** 0.5))
    lin = torch.arange(G, device=mc.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    xx, yy = xx.reshape(-1), yy.reshape(-1)

    def cent(m):
        v, i = torch.topk(m, k=k)
        w = v.clamp(min=0.0)
        s = w.sum() + 1e-6
        return torch.stack([(w * xx[i]).sum() / s, (w * yy[i]).sum() / s])

    d_cent = float((cent(mc) - cent(mg)).norm().item())
    return (12, 0.0, d_cent) if d_cent > far_thresh_patches else (8, 0.5, d_cent)


def paired_bootstrap_stats(df_slice, cfg_a, cfg_b, rng_boot, n_boot=10000):
    a = df_slice[df_slice["config"] == cfg_a].set_index("ep").sort_index()
    b = df_slice[df_slice["config"] == cfg_b].set_index("ep").sort_index()
    assert list(a.index) == list(b.index), f"Episode index mismatch for {cfg_a} vs {cfg_b}"
    n_eps = len(a)
    d_ori = (a["final_ori_err_deg"] - b["final_ori_err_deg"]).to_numpy(dtype=np.float64)
    d_red = (a["ori_err_reduction_pct"] - b["ori_err_reduction_pct"]).to_numpy(dtype=np.float64)

    idx = rng_boot.integers(0, n_eps, size=(n_boot, n_eps))
    boot_ori = d_ori[idx].mean(axis=1)
    boot_red = d_red[idx].mean(axis=1)

    p_le = float(np.mean(boot_ori <= 0.0))
    p_ge = float(np.mean(boot_ori >= 0.0))
    boot_p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))

    return {
        "config_a": cfg_a,
        "config_b": cfg_b,
        "n_eps": n_eps,
        "mean_delta_ori_deg": round(float(d_ori.mean()), 2),
        "ci95_ori_lo": round(float(np.percentile(boot_ori, 2.5)), 2),
        "ci95_ori_hi": round(float(np.percentile(boot_ori, 97.5)), 2),
        "mean_delta_ori_red_pct": round(float(d_red.mean()), 2),
        "ci95_red_lo": round(float(np.percentile(boot_red, 2.5)), 2),
        "ci95_red_hi": round(float(np.percentile(boot_red, 97.5)), 2),
        "a_wins": int(np.sum(d_ori < 0.0)),
        "b_wins": int(np.sum(d_ori > 0.0)),
        "boot_p_two_sided": round(boot_p_two, 4),
    }


def summarize_slice(df_slice, slice_name, config_order):
    rows = []
    for cfg in config_order:
        sub = df_slice[df_slice["config"] == cfg]
        if len(sub) == 0:
            continue
        mi = float(sub["init_block_dist"].mean())
        mf = float(sub["final_block_dist"].mean())
        ioe = float(sub["init_ori_err_deg"].mean())
        foe = float(sub["final_ori_err_deg"].mean())
        ori_vals = sub["final_ori_err_deg"].to_numpy(dtype=np.float64)
        ep6_sub = sub[sub["ep"] == 6]
        ep6_val = round(float(ep6_sub["final_ori_err_deg"].iloc[0]), 2) if len(ep6_sub) > 0 else float("nan")
        rows.append({
            "slice": slice_name,
            "config": cfg,
            "n_eps": len(sub),
            "mean_H": round(float(sub["mean_H"].mean()), 2),
            "block_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-8)), 2),
            "mean_ori_deg": round(foe, 2),
            "median_ori_deg": round(float(np.median(ori_vals)), 2),
            "p90_ori_deg": round(float(np.percentile(ori_vals, 90)), 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - foe / max(ioe, 1e-8)), 2),
            "solved_le15_pct": round(100.0 * float(np.mean(ori_vals <= 15.0)), 1),
            "catastrophic_ge60_cnt": int(np.sum(ori_vals >= 60.0)),
            "ep6_ori_deg": ep6_val,
            "mean_ens_cost_std": round(float(sub["mean_ens_cost_std"].mean()), 4),
        })
    return rows


def render_dashboard(df_sum, out_path, config_order):
    short_names = {
        "ens3_sb43_b00_H12": "b00_H12",
        "ens3_sb43_b05_H8": "b05_H8",
        "ens3_sb43_b00_H8": "b00_H8",
        "obs_cent_H12b00_to_H8b05": "obs_H_adapt",
        "ens3_sb43_nRisk05_H12": "nRisk05_H12",
    }
    colors = {
        "ens3_sb43_b00_H12": "#60a5fa",
        "ens3_sb43_b05_H8": "#0ea5e9",
        "ens3_sb43_b00_H8": "#8b5cf6",
        "obs_cent_H12b00_to_H8b05": "#10b981",
        "ens3_sb43_nRisk05_H12": "#f43f5e",
    }
    x = np.arange(len(config_order))
    w = 0.36
    xlabels = [short_names[c] for c in config_order]

    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))
    fig.suptitle(
        "JEPA v17G: Observable H_adapt (12→8) & Normalized Risk H=12 on rot_30 (Frozen 3x Looped 2Lx4, 129 Rollouts)",
        fontsize=12.4, fontweight="bold",
    )

    # Panel 1: rot_30_all Mean & Median Ori Error (+ p90 text)
    ax0 = axes[0]
    s30 = df_sum[df_sum["slice"] == "rot_30_all"].set_index("config").loc[config_order]
    means = s30["mean_ori_deg"].to_numpy()
    meds = s30["median_ori_deg"].to_numpy()
    p90s = s30["p90_ori_deg"].to_numpy()
    b1 = ax0.bar(x - w / 2, means, width=w, color=[colors[c] for c in config_order], edgecolor="#111827", label="Mean Ori (°)")
    b2 = ax0.bar(x + w / 2, meds, width=w, color="#cbd5e1", edgecolor="#111827", hatch="//", label="Median Ori (°)")
    ymax0 = max(36.0, float(means.max()) * 1.44)
    ax0.set_ylim(0, ymax0)
    for rect, pv in zip(b1, p90s):
        h = rect.get_height()
        ax0.text(rect.get_x() + rect.get_width() / 2, h + ymax0 * 0.02, f"{h:.1f}°\np90:{pv:.0f}°",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    for rect in b2:
        h = rect.get_height()
        ax0.text(rect.get_x() + rect.get_width() / 2, h + ymax0 * 0.02, f"{h:.1f}°",
                 ha="center", va="bottom", fontsize=7.2)
    ax0.set_xticks(x)
    ax0.set_xticklabels(xlabels, rotation=16, fontsize=8.4)
    ax0.set_ylabel("Final Orientation Error (° ↓)")
    ax0.set_title("rot_30_all (n=30): Mean, Median & p90")
    ax0.legend(loc="upper center", frameon=True, fontsize=8.0, ncol=2)
    ax0.grid(axis="y", alpha=0.35)

    # Panel 2: Stratified Start Distance (near_mid <= 1.2 vs far > 1.2)
    ax1 = axes[1]
    snm = df_sum[df_sum["slice"] == "rot_30_near_mid"].set_index("config").loc[config_order]
    sfar = df_sum[df_sum["slice"] == "rot_30_far"].set_index("config").loc[config_order]
    n_nm = int(snm["n_eps"].iloc[0])
    n_far = int(sfar["n_eps"].iloc[0])
    nm_vals = snm["mean_ori_deg"].to_numpy()
    far_vals = sfar["mean_ori_deg"].to_numpy()
    bnm = ax1.bar(x - w / 2, nm_vals, width=w, color="#10b981", edgecolor="#111827", label=f"Near/Mid ≤1.2 (n={n_nm})")
    bfar = ax1.bar(x + w / 2, far_vals, width=w, color="#f97316", edgecolor="#111827", label=f"Far >1.2 (n={n_far})")
    ymax1 = max(40.0, float(max(nm_vals.max(), far_vals.max())) * 1.34)
    ax1.set_ylim(0, ymax1)
    for rect in list(bnm) + list(bfar):
        h = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, h + ymax1 * 0.02, f"{h:.1f}°",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, rotation=16, fontsize=8.4)
    ax1.set_ylabel("Mean Final Orientation Error (° ↓)")
    ax1.set_title("Stratified by Start Block Distance")
    ax1.legend(loc="upper center", frameon=True, fontsize=8.0, ncol=2)
    ax1.grid(axis="y", alpha=0.35)

    # Panel 3: Ep 6 Ori Error & Mean Horizon H
    ax2 = axes[2]
    ep6_vals = s30["ep6_ori_deg"].to_numpy()
    mh_vals = s30["mean_H"].to_numpy()
    bep6 = ax2.bar(x - w / 2, ep6_vals, width=w, color=[colors[c] for c in config_order], edgecolor="#111827", label="Ep 6 Final Ori (° ↓)")
    ymax2 = max(195.0, float(ep6_vals.max()) * 1.25)
    ax2.set_ylim(0, ymax2)
    ax2.set_ylabel("Ep 6 Final Ori Error (° ↓)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, rotation=16, fontsize=8.4)
    ax2.set_title("Hard Outlier Ep 6 & Mean Horizon H")
    ax2.grid(axis="y", alpha=0.35)
    for rect in bep6:
        h = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, h + ymax2 * 0.015, f"{h:.0f}°",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    ax2_r = ax2.twinx()
    bh = ax2_r.bar(x + w / 2, mh_vals, width=w, color="#475569", edgecolor="#111827", alpha=0.85, label="Mean Horizon H")
    ax2_r.set_ylim(0, 16.5)
    ax2_r.set_ylabel("Mean Horizon H (steps)")
    for rect in bh:
        h = rect.get_height()
        ax2_r.text(rect.get_x() + rect.get_width() / 2, h + 0.25, f"{h:.2f}",
                   ha="center", va="bottom", fontsize=7.2, fontweight="bold")

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True, fontsize=7.4)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"=== v17G OBSERVABLE H_ADAPT & NORMALIZED RISK (RTX 5070 Ti, {amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    OUT_DIR = "results_v17g"
    CKPT_DIR = os.path.join("results_v17b", "checkpoints")
    V17F_CSV = os.path.join("results_v17f", "local_v17f_rot30_combined_episodes.csv")
    os.makedirs(OUT_DIR, exist_ok=True)
    assert os.path.exists(V17F_CSV), f"Missing {V17F_CSV}"

    DINO_MODEL_ID = "facebook/dinov2-base"
    IMG_HI = 336
    PCA_DIM = 64
    GRID_SZ = 12
    ARENA_HALF = 1.80
    AGENT_LIMIT = 1.55
    STEP_SCALE = 0.28
    DT_STEP = 0.20
    SUBSTEPS = 10
    AGENT_RAD = 0.17
    PLAN_STEPS = 20

    grid_1d = np.linspace(-2.0, 2.0, IMG_HI, dtype=np.float32)
    YY, XX = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    PATCH_P = int(round(40 * IMG_HI / 224.0))
    MARGIN = int(round(12 * IMG_HI / 224.0))
    PATCH_COORDS = [
        (0, 0),
        (0, IMG_HI - PATCH_P),
        (IMG_HI - PATCH_P, 0),
        (IMG_HI - PATCH_P, IMG_HI - PATCH_P),
    ]
    DRIFT_FREQ = np.array([0.07, 0.11, 0.15, 0.19], dtype=np.float32)
    T_BAR_LOCAL = np.array([[-0.42, 0.12], [0.42, 0.12], [0.42, 0.34], [-0.42, 0.34]], dtype=np.float32)
    T_STEM_LOCAL = np.array([[-0.12, -0.44], [0.12, -0.44], [0.12, 0.12], [-0.12, 0.12]], dtype=np.float32)

    class PushTWorld:
        def __init__(self, ax, ay, tx, ty, theta):
            self.space = pymunk.Space()
            self.space.gravity = (0.0, 0.0)
            self.space.damping = 0.02
            w = ARENA_HALF
            for p1, p2 in [((-w, -w), (w, -w)), ((w, -w), (w, w)), ((w, w), (-w, w)), ((-w, w), (-w, -w))]:
                seg = pymunk.Segment(self.space.static_body, p1, p2, 0.05)
                seg.elasticity = 0.2
                seg.friction = 0.5
                self.space.add(seg)
            mass = 1.0
            self.t_body = pymunk.Body(mass, pymunk.moment_for_box(mass, (0.84, 0.78)))
            self.t_body.position = (float(tx), float(ty))
            self.t_body.angle = float(theta)
            bar_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_BAR_LOCAL])
            stem_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_STEM_LOCAL])
            for sh in (bar_shape, stem_shape):
                sh.friction = 0.65
                sh.elasticity = 0.10
            self.space.add(self.t_body, bar_shape, stem_shape)
            self.agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
            self.agent_body.position = (float(ax), float(ay))
            self.agent_shape = pymunk.Circle(self.agent_body, AGENT_RAD)
            self.agent_shape.friction = 0.65
            self.agent_shape.elasticity = 0.05
            self.space.add(self.agent_body, self.agent_shape)

        def get_state(self):
            ax, ay = self.agent_body.position
            tx, ty = self.t_body.position
            th = self.t_body.angle
            return np.array([ax, ay, tx, ty, math.cos(th), math.sin(th)], dtype=np.float32)

        def step(self, action):
            ax, ay = self.agent_body.position
            tgt_x = float(np.clip(ax + float(action[0]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
            tgt_y = float(np.clip(ay + float(action[1]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
            self.agent_body.velocity = ((tgt_x - ax) / DT_STEP, (tgt_y - ay) / DT_STEP)
            dt_sub = DT_STEP / SUBSTEPS
            for _ in range(SUBSTEPS):
                self.space.step(dt_sub)
            self.agent_body.velocity = (0.0, 0.0)
            self.t_body.velocity = (self.t_body.velocity.x * 0.15, self.t_body.velocity.y * 0.15)
            self.t_body.angular_velocity *= 0.15
            return self.get_state()

    def world_to_px336(xy_arr):
        span = IMG_HI - 2 * MARGIN
        u = MARGIN + (xy_arr[..., 0] + ARENA_HALF) / (2.0 * ARENA_HALF) * span
        v = MARGIN + (ARENA_HALF - xy_arr[..., 1]) / (2.0 * ARENA_HALF) * span
        return np.stack([u, v], axis=-1)

    def render_pusht_336(state6, d4, n8):
        bg_r = 0.20 + 0.13 * np.sin(1.2 * XX + 2.0 * d4[0]) * (0.5 + 0.5 * d4[1])
        bg_g = 0.22 + 0.13 * np.cos(1.2 * YY + 2.0 * d4[2])
        bg_b = 0.24 + 0.13 * np.sin(0.9 * (XX + YY) + 2.0 * d4[3])
        frame = np.stack([bg_r, bg_g, bg_b], axis=-1)
        n_clip = np.clip(0.5 + 0.35 * n8, 0.0, 1.0)
        for idx, (r0, c0) in enumerate(PATCH_COORDS):
            frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 0] = n_clip[2 * idx]
            frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 1] = n_clip[2 * idx + 1]
            frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 2] = 0.5 * (n_clip[2 * idx] + n_clip[2 * idx + 1])
        img = Image.fromarray((np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        ax, ay, tx, ty, cth, sth = [float(v) for v in state6]
        rot = np.array([[cth, -sth], [sth, cth]], dtype=np.float32)
        bar_px = [tuple(p) for p in world_to_px336((T_BAR_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
        stem_px = [tuple(p) for p in world_to_px336((T_STEM_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
        draw.polygon(stem_px, fill=(212, 118, 72), outline=(28, 22, 18))
        draw.polygon(bar_px, fill=(246, 174, 45), outline=(28, 22, 18))
        a_px = world_to_px336(np.array([ax, ay], dtype=np.float32))
        r_px = AGENT_RAD / (2.0 * ARENA_HALF) * (IMG_HI - 2 * MARGIN)
        draw.ellipse([a_px[0]-r_px, a_px[1]-r_px, a_px[0]+r_px, a_px[1]+r_px], fill=(42, 165, 245), outline=(245, 250, 255), width=3)
        draw.ellipse([a_px[0]-r_px*0.35, a_px[1]-r_px*0.35, a_px[0]+r_px*0.35, a_px[1]+r_px*0.35], fill=(220, 248, 255))
        return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)

    def sample_safe_init(rng):
        tx = float(rng.uniform(-0.85, 0.85))
        ty = float(rng.uniform(-0.85, 0.85))
        th = float(rng.uniform(-math.pi, math.pi))
        ang = float(rng.uniform(0, 2 * math.pi))
        dist = float(rng.uniform(0.55, 0.90))
        ax = float(np.clip(tx + dist * math.cos(ang), -AGENT_LIMIT, AGENT_LIMIT))
        ay = float(np.clip(ty + dist * math.sin(ang), -AGENT_LIMIT, AGENT_LIMIT))
        return ax, ay, tx, ty, th

    class AdaLNTransformerBlock(nn.Module):
        def __init__(self, dim: int = 256, num_heads: int = 8, act_dim: int = 2):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
            self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
            self.mlp = nn.Sequential(nn.Linear(dim, dim * 3), nn.GELU(), nn.Linear(dim * 3, dim))
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(act_dim, dim * 6))
            nn.init.zeros_(self.ada[1].weight)
            nn.init.zeros_(self.ada[1].bias)

        def forward(self, x, a):
            s1, b1, g1, s2, b2, g2 = self.ada(a).unsqueeze(1).chunk(6, dim=-1)
            h1 = self.norm1(x) * (1.0 + s1) + b1
            attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
            x = x + (0.1 + g1) * attn_out
            h2 = self.norm2(x) * (1.0 + s2) + b2
            return x + (0.1 + g2) * self.mlp(h2)

    class LoopedSpatialViTWM(nn.Module):
        def __init__(self, in_ch: int = 64, grid_sz: int = 12, dim: int = 256, core_depth: int = 2, max_loops: int = 4, num_heads: int = 8, act_dim: int = 2):
            super().__init__()
            self.grid_sz = grid_sz
            self.max_loops = max_loops
            self.in_proj = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
            self.pos_emb = nn.Parameter(torch.randn(1, grid_sz * grid_sz, dim) * 0.02)
            self.loop_tok_emb = nn.Embedding(max_loops, dim)
            self.loop_act_emb = nn.Embedding(max_loops, act_dim)
            self.reinj_gate = nn.Parameter(torch.full((max_loops, dim), -1.1))
            nn.init.normal_(self.loop_tok_emb.weight, std=0.02)
            nn.init.zeros_(self.loop_act_emb.weight)
            self.act_emb = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, act_dim))
            self.core_blocks = nn.ModuleList([AdaLNTransformerBlock(dim, num_heads, act_dim) for _ in range(core_depth)])
            self.out_norm = nn.LayerNorm(dim)
            self.out_proj = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            coords = torch.linspace(-1.0, 1.0, grid_sz)
            yy, xx = torch.meshgrid(coords, coords, indexing="ij")
            self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

        def _encode_init(self, f_t, a_t):
            N = f_t.shape[0]
            G = self.grid_sz
            xy = self.grid_xy.expand(N, -1, -1, -1)
            a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, G, G)
            h0 = self.in_proj(torch.cat([f_t, xy, a_map], dim=1)).flatten(2).transpose(1, 2) + self.pos_emb
            return h0, a_t + self.act_emb(a_t)

        def _decode_delta(self, f_t, tok):
            N = f_t.shape[0]
            G = self.grid_sz
            return f_t + self.out_proj(self.out_norm(tok).transpose(1, 2).reshape(N, -1, G, G))

        def _run_loop(self, tok, h0, a_c, k):
            if k == 0:
                tok = h0 + self.loop_tok_emb.weight[0].view(1, 1, -1)
            else:
                gate_k = torch.sigmoid(self.reinj_gate[k]).view(1, 1, -1)
                tok = tok + gate_k * h0 + self.loop_tok_emb.weight[k].view(1, 1, -1)
            ak = a_c + self.loop_act_emb.weight[k].view(1, -1)
            for blk in self.core_blocks:
                tok = blk(tok, ak)
            return tok

        def forward(self, f_t, a_t, n_loops=None):
            K = self.max_loops if n_loops is None else n_loops
            h0, a_c = self._encode_init(f_t, a_t)
            tok = torch.zeros_like(h0)
            for k in range(K):
                tok = self._run_loop(tok, h0, a_c, k)
            return self._decode_delta(f_t, tok)

    # Load frozen DINOv2-base
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    models = []
    pm24_ref = pp24_ref = None
    total_params_m = 0.0
    for seed in [0, 1, 2]:
        ckpt_path = os.path.join(CKPT_DIR, f"v17b_looped_2L_x4_seed{seed}.pt")
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        pm_s = ck["pm24"].to(device=device, dtype=torch.float32)
        pp_s = ck["pp24"].to(device=device, dtype=torch.float32)
        if pm24_ref is None:
            pm24_ref, pp24_ref = pm_s, pp_s
        else:
            assert torch.allclose(pm_s, pm24_ref, atol=1e-5)
            assert torch.allclose(pp_s, pp24_ref, atol=1e-5)
        m = LoopedSpatialViTWM(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, core_depth=2, max_loops=4, num_heads=8, act_dim=2).to(device)
        m.load_state_dict(ck["model_state"])
        m.eval()
        total_params_m += count_params_m(m)
        models.append(m)
        print(f"Loaded {os.path.basename(ckpt_path)} ({count_params_m(m):.3f}M)", flush=True)
    pm24, pp24 = pm24_ref, pp24_ref
    print(f"Ensemble total params: {total_params_m:.3f}M", flush=True)

    PROBE_ACTS_8 = torch.tensor([
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
    ], device=device, dtype=torch.float32)

    @torch.no_grad()
    def compute_cf_mask(model, f_grid):
        B, C, G, _ = f_grid.shape
        K = PROBE_ACTS_8.shape[0]
        f_rep = f_grid.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
        a_rep = PROBE_ACTS_8.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            preds = model(f_rep, a_rep, n_loops=4).float().reshape(B, K, C, G, G)
        sens = preds.var(dim=1).mean(dim=1, keepdim=True)
        return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

    @torch.no_grad()
    def compute_cf_mask_ens(f_grid):
        return sum(compute_cf_mask(m, f_grid) for m in models) / len(models)

    @torch.no_grad()
    def encode_live_12(frames_336_np):
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        out = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        f24 = ((out.float() - pm24) @ pp24).reshape(out.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(f24, kernel_size=2, stride=2).contiguous()

    def build_orbital_arcs(horizon=12):
        arcs = []
        t_lin = torch.linspace(0.0, 1.0, horizon, device=device)
        for k in range(8):
            ang0 = 2.0 * math.pi * k / 8.0
            for turn in [0.0, 1.35, -1.35, 2.2]:
                ang = ang0 + turn * t_lin
                arcs.append(torch.stack([0.85 * torch.cos(ang), 0.85 * torch.sin(ang)], dim=-1))
        return torch.stack(arcs, dim=0).clamp(-1.0, 1.0)

    ORBITAL_ARCS_12 = build_orbital_arcs(12)
    ORBITAL_ARCS_8 = build_orbital_arcs(8)
    TERM_WEIGHTS_12 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]
    TERM_WEIGHTS_8 = [0.0, 0.0, 0.0, 0.15, 0.40, 0.90, 1.70, 3.50]

    def sample_correlated_noise(n, horizon, beta=0.65):
        eps = torch.randn(n, horizon, 2, device=device)
        out = torch.empty_like(eps)
        scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
        out[:, 0] = eps[:, 0]
        for h in range(1, horizon):
            out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
        return out

    @torch.no_grad()
    def plan_mppi_v17g(f12_c, f12_g, mg_12, state_dict, n_samples=43, mode="obs_hadapt", iters=3):
        mc = compute_cf_mask_ens(f12_c)
        if mode == "obs_hadapt":
            horizon, beta_risk, _ = obs_cent_hadapt_selector(mc, mg_12, k=12, far_thresh_patches=3.2)
            risk_mode = "raw"
        else:
            horizon, beta_risk, risk_mode = 12, 0.5, "norm"

        tw = TERM_WEIGHTS_12 if horizon == 12 else TERM_WEIGHTS_8
        arcs_full = ORBITAL_ARCS_12 if horizon == 12 else ORBITAL_ARCS_8
        arcs = arcs_full[::2] if n_samples == 43 else arcs_full
        n_rem = n_samples - arcs.shape[0]

        prev_mu = state_dict.get("prev_mu")
        if prev_mu is None:
            mu = torch.zeros(horizon, 2, device=device)
        elif prev_mu.shape[0] == horizon:
            mu = torch.cat([prev_mu[1:], prev_mu[-1:]], dim=0).clone()
        elif prev_mu.shape[0] == 12 and horizon == 8:
            mu = prev_mu[1:9].clone()
        elif prev_mu.shape[0] == 8 and horizon == 12:
            mu = torch.cat([prev_mu[1:], prev_mu[-1:].expand(5, -1)], dim=0).clone()
        else:
            mu = torch.zeros(horizon, 2, device=device)

        std = torch.full((horizon, 2), 0.65, device=device)
        w_m = ((0.45 * mc + mg_12).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
        f0 = f12_c.expand(n_samples, -1, -1, -1)
        fg = f12_g.expand(n_samples, -1, -1, -1)

        best_seq = mu.clone()
        best_val = float("inf")
        step_disagreements = []
        for it in range(iters):
            if it == 0:
                a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(n_rem, horizon, 0.65)).clamp(-1.0, 1.0)
                a_mu[0] = mu
                acts = torch.cat([arcs, a_mu], dim=0)
            else:
                acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(n_samples, horizon, 0.65)).clamp(-1.0, 1.0)
                acts[0] = best_seq

            fs = [f0, f0, f0]
            costs = [torch.zeros(n_samples, device=device) for _ in models]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(horizon):
                    ah = acts[:, h]
                    for mi_idx, m in enumerate(models):
                        fs[mi_idx] = m(fs[mi_idx], ah, n_loops=4)
                    w_h = tw[h]
                    if w_h > 0.0:
                        for mi_idx in range(len(models)):
                            costs[mi_idx] = costs[mi_idx] + w_h * ((fs[mi_idx].float() - fg).abs() * w_m).mean(dim=(1, 2, 3))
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
            c_norm = (cost - cost.min()) / (cost.std() + 1e-6)
            weights = F.softmax(-c_norm / 0.35, dim=0)
            mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
            var = (weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0)
            std = torch.sqrt(var + 1e-4).clamp(min=0.06, max=0.75)
        state_dict["prev_mu"] = mu.detach().clone()
        return mu[0].cpu().numpy(), float(np.mean(step_disagreements)), float(horizon)

    def build_rot_tasks(rng_seed, n_tasks):
        rng = np.random.default_rng(rng_seed)
        tasks, bds, oes = [], [], []
        while len(tasks) < n_tasks:
            ax0, ay0, tx0, ty0, th0 = sample_safe_init(rng)
            sim = PushTWorld(ax0, ay0, tx0, ty0, th0)
            st0 = sim.get_state()
            off = rng.normal(0.0, 0.32, size=2).astype(np.float32)
            push_dir = (st0[2:4] + off) - st0[0:2]
            push_dir = push_dir / (float(np.linalg.norm(push_dir)) + 1e-6)
            for _ in range(12):
                st_g = sim.step(np.clip(push_dir + rng.normal(0.0, 0.22, size=2), -1.0, 1.0).astype(np.float32))
            th_g = math.atan2(st_g[5], st_g[4])
            dth_g = abs(math.degrees(math.atan2(math.sin(th_g - th0), math.cos(th_g - th0))))
            if dth_g >= 35.0:
                tasks.append((
                    (ax0, ay0, tx0, ty0, th0), st_g,
                    rng.uniform(0, 2 * math.pi, 4).astype(np.float32),
                    rng.uniform(0, 2 * math.pi, 4).astype(np.float32),
                    rng.normal(0, 1.0, 8).astype(np.float32),
                    rng.normal(0, 1.0, (PLAN_STEPS + 1, 8)).astype(np.float32),
                ))
                bds.append(float(np.linalg.norm(st0[2:4] - st_g[2:4])))
                oes.append(dth_g)
        return tasks, float(np.mean(bds)), float(np.mean(oes))

    t10, bd10, oe10 = build_rot_tasks(9090, 10)
    t20, bd20, oe20 = build_rot_tasks(19090, 20)
    print(f"CHECKSUM rot_10_v17e (rng=9090): bd={bd10:.4f} (ref 0.9180) | oe={oe10:.2f}° (ref 80.73°)", flush=True)
    print(f"CHECKSUM rot_20_fresh (rng=19090): bd={bd20:.4f} (ref 1.0437) | oe={oe20:.2f}° (ref 84.81°)", flush=True)
    assert abs(bd10 - 0.9180) < 0.002 and abs(oe10 - 80.73) < 0.15, "rot_10 checksum mismatch!"
    assert abs(bd20 - 1.0437) < 0.002 and abs(oe20 - 84.81) < 0.15, "rot_20_fresh checksum mismatch!"

    all_tasks = [(ep, "rot_10_v17e", t) for ep, t in enumerate(t10)] + [(10 + i, "rot_20_fresh", t) for i, t in enumerate(t20)]
    g_frames = np.stack([render_pusht_336(t[1], np.sin(t[3]), t[4]) for _, _, t in all_tasks], axis=0)
    g12 = encode_live_12(g_frames)
    mg12 = compute_cf_mask_ens(g12)

    ep_csv = os.path.join(OUT_DIR, "local_v17g_episodes.csv")
    timing_csv = os.path.join(OUT_DIR, "local_v17g_timing.csv")
    done_ep = load_done_keys(ep_csv, ["config", "ep"])

    NEW_CONFIGS = [
        ("obs_cent_H12b00_to_H8b05", "obs_hadapt"),
        ("ens3_sb43_nRisk05_H12", "nRisk_H12"),
    ]

    for cname, mode in NEW_CONFIGS:
        print(f"\n--- Running {cname} on rot_30 (mode={mode}, N=43x3=129) ---", flush=True)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.cuda.synchronize()
        tc = time.time()
        ran_cnt = 0
        for idx, (ep_id, suite_name, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq)) in enumerate(all_tasks):
            if (cname, str(ep_id)) in done_ep:
                continue
            world = PushTWorld(*init_cfg)
            st = world.get_state()
            th_g = math.atan2(st_g[5], st_g[4])

            def oerr(s_):
                th_c = math.atan2(s_[5], s_[4])
                return abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g))))

            bd0, oe0 = float(np.linalg.norm(st[2:4] - st_g[2:4])), oerr(st)
            bhist, ohist, ep_d, ep_h = [bd0], [oe0], [], []
            pstate = {}
            for t in range(PLAN_STEPS):
                fr_t = render_pusht_336(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])
                f12_c = encode_live_12(fr_t[None])
                act, d_std, h_used = plan_mppi_v17g(
                    f12_c, g12[idx:idx + 1], mg12[idx:idx + 1], pstate, n_samples=43, mode=mode
                )
                ep_d.append(d_std)
                ep_h.append(h_used)
                st = world.step(act)
                bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                ohist.append(oerr(st))

            append_csv_row(ep_csv, {
                "config": cname,
                "ep": ep_id,
                "init_block_dist": round(bd0, 4),
                "final_block_dist": round(bhist[-1], 4),
                "init_ori_err_deg": round(oe0, 2),
                "final_ori_err_deg": round(ohist[-1], 2),
                "min_ori_err_deg": round(min(ohist), 2),
                "ori_err_reduction_pct": round(100.0 * (1.0 - ohist[-1] / max(oe0, 1e-6)), 2),
                "mean_ens_cost_std": round(float(np.mean(ep_d)), 4),
                "suite": suite_name,
                "mean_H": round(float(np.mean(ep_h)), 2),
            })
            ran_cnt += 1
            if ep_id == 6 or (idx + 1) % 5 == 0 or idx == len(all_tasks) - 1:
                print(
                    f"  [ep {ep_id:2d}/29] init_d={bd0:.3f} init_ori={oe0:.1f}° -> "
                    f"final_ori={ohist[-1]:.2f}° ({100.0*(1.0-ohist[-1]/max(oe0,1e-6)):.1f}%) | "
                    f"mean_H={np.mean(ep_h):.2f} | elapsed={time.time()-tc:.1f}s",
                    flush=True,
                )
        torch.cuda.synchronize()
        esec = round(time.time() - tc, 1)
        if ran_cnt > 0:
            append_csv_row(timing_csv, {
                "config": cname, "mode": mode, "eps_ran": ran_cnt,
                "eval_sec": esec, "sec_per_ep": round(esec / ran_cnt, 2),
            })
            print(f"  [TIMING] {cname}: {ran_cnt} eps in {esec:.1f}s ({esec / ran_cnt:.2f} s/ep)", flush=True)

    # Combine with v17F (b00_H12, b05_H8, b00_H8)
    df_f = pd.read_csv(V17F_CSV)
    h_map = {"ens3_sb43_b00_H12": 12.0, "ens3_sb43_b05_H8": 8.0, "ens3_sb43_b00_H8": 8.0}
    df_f["mean_H"] = df_f["config"].map(h_map)
    df_g = pd.read_csv(ep_csv)
    assert len(df_g) == 60, f"Expected 60 v17G rows, got {len(df_g)}"
    df_all = pd.concat([df_f, df_g], ignore_index=True)
    assert len(df_all) == 150, f"Expected 150 combined rows, got {len(df_all)}"
    df_all.to_csv(os.path.join(OUT_DIR, "local_v17g_rot30_all_episodes.csv"), index=False)

    config_order = [
        "ens3_sb43_b00_H12",
        "ens3_sb43_b05_H8",
        "ens3_sb43_b00_H8",
        "obs_cent_H12b00_to_H8b05",
        "ens3_sb43_nRisk05_H12",
    ]
    slices = [
        ("rot_10_v17e", df_all[df_all["suite"] == "rot_10_v17e"]),
        ("rot_20_fresh", df_all[df_all["suite"] == "rot_20_fresh"]),
        ("rot_30_all", df_all),
        ("rot_30_near_mid", df_all[df_all["init_block_dist"] <= 1.2]),
        ("rot_30_far", df_all[df_all["init_block_dist"] > 1.2]),
    ]
    sum_rows = []
    for sname, sdf in slices:
        sum_rows.extend(summarize_slice(sdf, sname, config_order))
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(os.path.join(OUT_DIR, "local_v17g_rot30_summary.csv"), index=False)

    rng_boot = np.random.default_rng(2026177)
    pairs = [
        ("obs_cent_H12b00_to_H8b05", "ens3_sb43_b05_H8"),
        ("obs_cent_H12b00_to_H8b05", "ens3_sb43_b00_H12"),
        ("ens3_sb43_nRisk05_H12", "ens3_sb43_b00_H12"),
        ("ens3_sb43_nRisk05_H12", "ens3_sb43_b05_H8"),
    ]
    stat_rows = []
    for ca, cb in pairs:
        row = paired_bootstrap_stats(df_all, ca, cb, rng_boot, n_boot=10000)
        stat_rows.append({"slice": "rot_30_all", **row})
    df_stats = pd.DataFrame(stat_rows)
    df_stats.to_csv(os.path.join(OUT_DIR, "local_v17g_rot30_paired_stats.csv"), index=False)

    render_dashboard(df_sum, os.path.join(OUT_DIR, "local_v17g_rot30_dashboard.png"), config_order)

    print(f"\n=== v17G COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print("\n--- SUMMARY ---", flush=True)
    print(df_sum.to_string(index=False), flush=True)
    print("\n--- PAIRED 10K BOOTSTRAP (rot_30_all) ---", flush=True)
    print(df_stats.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
