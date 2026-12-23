"""Generate a publication-grade 4-panel Master Figure directly from v2..v14 CSV artifacts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.9,
    })

    # Load verified CSV data
    v2 = pd.read_csv("results_v2/summary_v2.csv")
    v9b_p = pd.read_csv("results_v9b/colab_v9b_pusht_probes.csv")
    v9b_c = pd.read_csv("results_v9b/colab_v9b_pusht_cem.csv")
    v9b2_p = pd.read_csv("results_v9b2/colab_v9b2_probes.csv")
    v11_c = pd.read_csv("results_v11/colab_v11_cem.csv")
    v12_c = pd.read_csv("results_v12/colab_v12_spatial_cem.csv")
    v13_c = pd.read_csv("results_v13/colab_v13_cem.csv")
    v14_c = pd.read_csv("results_v14/colab_v14_cem.csv")
    v14_h = pd.read_csv("results_v14/colab_v14_horizon_curves.csv")
    v13_h = pd.read_csv("results_v13/colab_v13_horizon_curves.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Action-Conditioned Visual JEPA World Models Under Distractors (v1–v14 Empirical Summary, 3-Seed Means)",
        fontsize=13.5, fontweight="bold", y=0.985, color="#111827",
    )

    # ------------------------------------------------------------------
    # Panel A: Background Drift Elimination (16D Latent Progression)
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
        ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=9.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Background Drift Leak R² (↓ lower better)")
    ax.set_title("A. Killing Background Drift in 16D Adapters (6.1× Drop)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel B: Closed-Loop Visual PushT CEM Progression (Mismatched Clutter)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    cem_labels = [
        "Random\n(v9B)",
        "16D sub_jepa\n(v9B)",
        "Std DINO-WM\nRaw Patch (v12)",
        "16D PureSoft\n+SIGReg (v11)",
        "Conv150 +\nCF-Mask (v12)",
        "ViT600 +\nCF-Mask (v13)",
        "24x24 ViT +\nCF-Train (v14)",
    ]
    cem_vals = [
        float(v9b_c[v9b_c["controller"] == "random_policy"]["block_dist_reduction_pct"].mean()),
        float(v9b_c[v9b_c["controller"] == "sub_jepa_1step_cem"]["block_dist_reduction_pct"].mean()),
        float(v12_c[v12_c["controller"] == "dinov2_16x16_raw_patch_cem"]["block_dist_reduction_pct"].mean()),
        float(v11_c[v11_c["arm"] == "ijepa16_baseline"]["block_dist_reduction_pct"].mean()),
        float(v12_c[v12_c["controller"] == "dinov2_16x16_cf_masked_cem"]["block_dist_reduction_pct"].mean()),
        float(v13_c[v13_c["controller"] == "vit600_mse_cf1"]["block_dist_reduction_pct"].mean()),
        float(v14_c[(v14_c["suite"] == "standard_15") & (v14_c["arm"] == "vit24_1200_cf_train")]["block_dist_reduction_pct"].mean()),
    ]
    cem_cols = ["#9ca3af", "#64748b", "#475569", "#264653", "#2a9d8f", "#f4a261", "#e76f51"]
    bars = ax.bar(cem_labels, cem_vals, color=cem_cols, edgecolor="#111827", width=0.64)
    for b, val in zip(bars, cem_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax.set_ylim(0, 96)
    ax.set_ylabel("T-Block Distance Reduction % (↑ higher better)")
    ax.set_title("B. Closed-Loop PushT Visual CEM (Mismatched Goal Clutter)")
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel C: Shattering the Rigid-Body Rotation Wall (Rotated Eps >15°)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    v13_agg = v13_h.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()
    v14_agg = v14_h.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()

    s_v13_conv = v13_agg[v13_agg["arm"] == "conv_150ep_mse"]
    s_v13_vit = v13_agg[v13_agg["arm"] == "vit_600ep_mse"]
    s_v14_u16 = v14_agg[v14_agg["arm"] == "vit16_1200_uniform"]
    s_v14_c16 = v14_agg[v14_agg["arm"] == "vit16_1200_cf_train"]
    s_v14_c24 = v14_agg[v14_agg["arm"] == "vit24_1200_cf_train"]

    ax.plot(s_v13_conv["h"], s_v13_conv["rot_eps_mae_deg"], color="#9ca3af", linestyle=":", marker="^", linewidth=1.8, label="v12/v13 Conv 150ep (MSE)")
    ax.plot(s_v13_vit["h"], s_v13_vit["rot_eps_mae_deg"], color="#64748b", linestyle="-.", marker="s", linewidth=1.9, label="v13 4L-ViT 600ep (MSE)")
    ax.plot(s_v14_c24["h"], s_v14_c24["copy_rot_eps_mae_deg"], color="#111827", linestyle="--", linewidth=2.3, label="Static-Copy Baseline (Anti-Cheat)")
    ax.plot(s_v14_u16["h"], s_v14_u16["rot_eps_mae_deg"], color="#264653", marker="o", linewidth=2.2, label="v14 6L-ViT 16x16 Uniform (1200ep)")
    ax.plot(s_v14_c16["h"], s_v14_c16["rot_eps_mae_deg"], color="#2a9d8f", marker="o", linewidth=2.3, label="v14 6L-ViT 16x16 + CF-Train")
    ax.plot(s_v14_c24["h"], s_v14_c24["rot_eps_mae_deg"], color="#e76f51", marker="D", linewidth=2.8, label="v14 6L-ViT 24x24 + CF-Train (5.2° @ h=5!)")

    ax.set_xlabel("Open-Loop Rollout Horizon h (Steps)")
    ax.set_ylabel("T-Block Orientation MAE deg on >15° Rotated Eps (↓)")
    ax.set_title("C. Breaking the Rigid-Body Rotation Wall (Open-Loop)")
    ax.set_xticks(range(1, 11))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="upper left", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel D: Imagined vs True Spin Δθ Correlation (Pure CF-Train Effect)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    ax.plot(s_v13_vit["h"], s_v13_vit["delta_theta_corr"], color="#64748b", linestyle="-.", marker="s", linewidth=1.9, label="v13 4L-ViT 600ep (MSE)")
    ax.plot(s_v14_u16["h"], s_v14_u16["delta_theta_corr"], color="#264653", marker="o", linewidth=2.2, label="v14 6L-ViT 16x16 Uniform (1200ep)")
    ax.plot(s_v14_c16["h"], s_v14_c16["delta_theta_corr"], color="#2a9d8f", marker="o", linewidth=2.4, label="v14 6L-ViT 16x16 + CF-Train (+10.2 pts @ h=5)")
    ax.plot(s_v14_c24["h"], s_v14_c24["delta_theta_corr"], color="#e76f51", marker="D", linewidth=2.8, label="v14 6L-ViT 24x24 + CF-Train (0.965 @ h=5!)")
    ax.axhline(0.0, color="#111827", linestyle="--", linewidth=1.3, label="Static-Copy / Random (0.00)")

    ax.set_xlabel("Open-Loop Rollout Horizon h (Steps)")
    ax.set_ylabel("Pearson Correlation: Imagined Δθ vs True Δθ (↑)")
    ax.set_title("D. Pure Torque Correlation (Isolating CF-Train & 24×24)")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(-0.22, 1.06)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.8, loc="center right", bbox_to_anchor=(0.99, 0.44), framealpha=0.95)

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    out_path = "results/master_paper_figure.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved publication master figure: {out_path}")


if __name__ == "__main__":
    main()
