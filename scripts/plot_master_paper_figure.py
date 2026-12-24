"""Generate a publication-grade 6-panel Master Figure directly from verified v1..v16 CSV artifacts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.9,
    })

    # Load verified 3-seed CSV artifacts
    v2 = pd.read_csv("results_v2/summary_v2.csv")
    v9b_c = pd.read_csv("results_v9b/colab_v9b_pusht_cem.csv")
    v9b2_p = pd.read_csv("results_v9b2/colab_v9b2_probes.csv")
    v11_c = pd.read_csv("results_v11/colab_v11_cem.csv")
    v12_c = pd.read_csv("results_v12/colab_v12_spatial_cem.csv")
    v13_c = pd.read_csv("results_v13/colab_v13_cem.csv")
    v13_h = pd.read_csv("results_v13/colab_v13_horizon_curves.csv")
    v14_c = pd.read_csv("results_v14/colab_v14_cem.csv")
    v14_h = pd.read_csv("results_v14/colab_v14_horizon_curves.csv")
    v15b_bleed = pd.read_csv("results_v15b/colab_v15b_layer_bleed_audit.csv")
    v15b_c = pd.read_csv("results_v15b/colab_v15b_cem.csv")
    v16_p = pd.read_csv("results_v16/colab_v16_planner_cem.csv")

    fig, axes = plt.subplots(2, 3, figsize=(19.0, 10.6), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Action-Conditioned Visual JEPA World Models Under Distractors — v2.0.0 Empirical Summary (v1–v16, 3-Seed Means)",
        fontsize=13.8, fontweight="bold", y=0.985, color="#111827",
    )

    # ------------------------------------------------------------------
    # Panel A: Killing Background Drift in 16D Adapters (v2 & v9B-2)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    drift_labels = [
        "v2 Vector\nsub_jepa_idm",
        "v9B-2 PushT\nWith 2x2 Pool",
        "v9B-2 PushT\nPureSoftmax\n(Moments)",
        "v9B-2 PushT\nPureSoftmax\n(No Pool)",
    ]
    drift_vals = [
        float(v2[v2["method"] == "sub_jepa_idm"]["drift_leak_r2"].mean()),
        float(v9b2_p[v9b2_p["arm"] == "with_pool_baseline"]["drift_leak_r2"].mean()),
        float(v9b2_p[v9b2_p["arm"] == "pure_softmax_moments"]["drift_leak_r2"].mean()),
        float(v9b2_p[v9b2_p["arm"] == "pure_softmax_no_pool"]["drift_leak_r2"].mean()),
    ]
    drift_cols = ["#9ca3af", "#e76f51", "#f4a261", "#2a9d8f"]
    bars = ax.bar(drift_labels, drift_vals, color=drift_cols, edgecolor="#111827", width=0.58)
    for b, val in zip(bars, drift_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.0)
    ax.set_ylim(0, 1.06)
    ax.set_ylabel("Background Drift Leak R² (↓)")
    ax.set_title("A. 16D Drift Elimination (6.1× Drop)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel B: Closed-Loop PushT Standard-15 Progression (v9B -> v16)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    cem_labels = [
        "Random\n(v9B)",
        "Std DINO\nRaw (v12)",
        "16D Soft\n(v11)",
        "Conv+CF\n(v12)",
        "24x24+CF\nCEM (v14)",
        "H12 MPPI\n(v16)",
        "Pol+MPPI\n(v16)",
    ]
    cem_vals = [
        float(v9b_c[v9b_c["controller"] == "random_policy"]["block_dist_reduction_pct"].mean()),
        float(v12_c[v12_c["controller"] == "dinov2_16x16_raw_patch_cem"]["block_dist_reduction_pct"].mean()),
        float(v11_c[v11_c["arm"] == "ijepa16_baseline"]["block_dist_reduction_pct"].mean()),
        float(v12_c[v12_c["controller"] == "dinov2_16x16_cf_masked_cem"]["block_dist_reduction_pct"].mean()),
        float(v14_c[(v14_c["suite"] == "standard_15") & (v14_c["arm"] == "vit24_1200_cf_train")]["block_dist_reduction_pct"].mean()),
        float(v16_p[(v16_p["suite"] == "standard_15") & (v16_p["controller"] == "mppi_h12_terminal")]["block_dist_reduction_pct"].mean()),
        float(v16_p[(v16_p["suite"] == "standard_15") & (v16_p["controller"] == "imagination_policy_mppi")]["block_dist_reduction_pct"].mean()),
    ]
    cem_cols = ["#9ca3af", "#475569", "#264653", "#2a9d8f", "#f4a261", "#0f766e", "#e76f51"]
    bars = ax.bar(cem_labels, cem_vals, color=cem_cols, edgecolor="#111827", width=0.64)
    for b, val in zip(bars, cem_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=8.4)
    ax.set_ylim(0, 102)
    ax.set_ylabel("T-Block Distance Reduction % (↑)")
    ax.set_title("B. Standard-15 PushT Visual Planning (Mismatched Clutter)")
    ax.tick_params(axis="x", labelsize=7.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel C: Open-Loop Rigid-Body Rotation Wall Shattered (v13 -> v14)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
    v13_agg = v13_h.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()
    v14_agg = v14_h.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()
    s_v13_vit = v13_agg[v13_agg["arm"] == "vit_600ep_mse"]
    s_v14_u16 = v14_agg[v14_agg["arm"] == "vit16_1200_uniform"]
    s_v14_c16 = v14_agg[v14_agg["arm"] == "vit16_1200_cf_train"]
    s_v14_c24 = v14_agg[v14_agg["arm"] == "vit24_1200_cf_train"]

    ax.plot(s_v13_vit["h"], s_v13_vit["rot_eps_mae_deg"], color="#64748b", linestyle="-.", marker="s", linewidth=1.8, label="v13 4L-ViT 600ep (MSE)")
    ax.plot(s_v14_c24["h"], s_v14_c24["copy_rot_eps_mae_deg"], color="#111827", linestyle="--", linewidth=2.2, label="Static-Copy Baseline")
    ax.plot(s_v14_u16["h"], s_v14_u16["rot_eps_mae_deg"], color="#264653", marker="o", linewidth=2.0, label="v14 16x16 Uniform")
    ax.plot(s_v14_c16["h"], s_v14_c16["rot_eps_mae_deg"], color="#2a9d8f", marker="o", linewidth=2.2, label="v14 16x16 + CF-Train")
    ax.plot(s_v14_c24["h"], s_v14_c24["rot_eps_mae_deg"], color="#e76f51", marker="D", linewidth=2.7, label="v14 24x24 + CF-Train (5.2° @ h=5!)")
    ax.set_xlabel("Open-Loop Rollout Horizon h")
    ax.set_ylabel("Rotated-Eps (>15°) Ori MAE deg (↓)")
    ax.set_title("C. Open-Loop Rigid-Body Torque (v13 → v14)")
    ax.set_xticks(range(1, 11))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: v15B Real Moving Photos + Same-Color Spinning Decoys (CEM)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    v15b_labels = [
        "Std DINO-WM\nRaw Patch",
        "Uniform WM +\nTest-Time M(F)\n(0.042 decoy)",
        "CF-Train (0.15\nfloor) + M(F)\n(goal drift)",
    ]
    v15b_vals = [
        float(v15b_c[v15b_c["controller"] == "std_dinowm_raw_patch"]["block_dist_reduction_pct"].mean()),
        float(v15b_c[v15b_c["controller"] == "vit24_l6_uniform_cf_mask"]["block_dist_reduction_pct"].mean()),
        float(v15b_c[v15b_c["controller"] == "vit24_l6_cf_train_cf_mask"]["block_dist_reduction_pct"].mean()),
    ]
    v15b_cols = ["#94a3b8", "#2a9d8f", "#f4a261"]
    bars = ax.bar(v15b_labels, v15b_vals, color=v15b_cols, edgecolor="#111827", width=0.55)
    for b, val in zip(bars, v15b_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.2)
    ax.axhline(v15b_vals[0] + 15.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Gate: Raw + 15 pts (49.5%)")
    ax.set_ylim(0, 72)
    ax.set_ylabel("Adversarial CEM Dist Reduction % (↑)")
    ax.set_title("D. v15B Unseen Real Video + Same-Color Decoys (+23.6 pts!)")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel E: v16 4-Way Closed-Loop Rotation Planner Showdown
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    rot_order = ["cem_h6_greedy", "mppi_h12_terminal", "imagination_policy_only", "imagination_policy_mppi"]
    rot_labels = ["Greedy H=6\nCEM (v14)", "H=12 Terminal\nMPPI (3/3 PASS)", "Imagination\nPolicy Only", "Policy +\nH=12 MPPI"]
    rot_agg = v16_p[v16_p["suite"] == "rotation_stress_10"].groupby("controller").mean(numeric_only=True).reindex(rot_order)
    x = np.arange(len(rot_order))
    w = 0.36
    b1 = ax.bar(x - w / 2, rot_agg["ori_err_reduction_pct"], width=w, color="#264653", edgecolor="#111827", label="Ori Error Reduction % (↑, >=40%)")
    b2 = ax.bar(x + w / 2, rot_agg["final_ori_err_deg"], width=w, color="#e76f51", edgecolor="#111827", label="Final Ori Error deg (↓, <=45°)")
    for b in b1:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    for b in b2:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}°", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(40.0, color="#0f766e", linestyle="--", linewidth=1.2, alpha=0.8)
    ax.axhline(45.0, color="#dc2626", linestyle=":", linewidth=1.3, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(rot_labels, fontsize=8.0)
    ax.set_ylim(0, 76)
    ax.set_ylabel("Percent (%) / Degrees (°)")
    ax.set_title("E. v16 Rotation-Stress Planner Showdown (Frozen 5.5° WM)")
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel F: v15B Stage-0 DINOv2 Global Context Bleed Across Layers
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    ax.plot(v15b_bleed["dino_layer"], v15b_bleed["tblock_cross_bg_cosine"], marker="o", linewidth=2.6, markersize=7.5, color="#1e3a5f")
    for _, row in v15b_bleed.iterrows():
        ax.text(row["dino_layer"], row["tblock_cross_bg_cosine"] + 0.008, f"{row['tblock_cross_bg_cosine']:.3f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax.axvline(6, color="#2a9d8f", linestyle="--", linewidth=1.5, label="v15B Layer 6 (lower bleed)")
    ax.axvline(12, color="#e76f51", linestyle=":", linewidth=1.5, label="v15 Layer 12 (high bleed)")
    ax.set_xlabel("Frozen DINOv2-Base Transformer Layer")
    ax.set_ylabel("Identical T-Block Cross-Photo Cosine (↑ cleaner)")
    ax.set_title("F. DINOv2 Global Context Bleed Audit (v15B Stage-0)")
    ax.set_xticks(v15b_bleed["dino_layer"])
    ax.set_ylim(0.56, 0.82)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=8.0, loc="lower left")

    plt.tight_layout(rect=[0, 0, 1, 0.962])
    out_path = "results/master_paper_figure.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved v2.0.0 6-panel publication master figure: {out_path}")


if __name__ == "__main__":
    main()
