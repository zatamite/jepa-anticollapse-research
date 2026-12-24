"""Generate publication-grade 6-panel v3.0.0 Master Figure directly from verified v1..v18b CSV artifacts."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.1,
        "axes.titleweight": "bold",
        "axes.edgecolor": "#374151",
        "axes.linewidth": 0.9,
    })

    # Load verified 3-seed CSV artifacts
    v2 = pd.read_csv("results_v2/summary_v2.csv")
    v9b2_p = pd.read_csv("results_v9b2/colab_v9b2_probes.csv")
    v13_h = pd.read_csv("results_v13/colab_v13_horizon_curves.csv")
    v14_h = pd.read_csv("results_v14/colab_v14_horizon_curves.csv")
    v15b_c = pd.read_csv("results_v15b/colab_v15b_cem.csv")
    v17_h = pd.read_csv("results_v17/colab_v17_horizon_curves.csv")
    v17_m = pd.read_csv("results_v17/colab_v17_mppi.csv")
    v17b_m = pd.read_csv("results_v17b/colab_v17b_mppi.csv")
    v17d_m = pd.read_csv("results_v17b/colab_v17d_k3_mppi.csv")
    v18_m = pd.read_csv("results_v18/colab_v18_mppi.csv")
    v18b_m = pd.read_csv("results_v18b/colab_v18b_mppi.csv")

    fig, axes = plt.subplots(2, 3, figsize=(19.2, 10.8), dpi=180)
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Action-Conditioned Visual JEPA World Models Under Distractors — v3.0.0 Empirical Summary (v1–v18b, 3-Seed Means)",
        fontsize=13.6, fontweight="bold", y=0.985, color="#111827",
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
        ax.text(b.get_x() + b.get_width() / 2, val + 0.025, f"{val:.3f}", ha="center", va="bottom", fontweight="bold", fontsize=8.8)
    ax.set_ylim(0, 1.07)
    ax.set_ylabel("Background Drift Leak R² (↓)")
    ax.set_title("A. 16D Drift Elimination (6.1× Drop, v2 → v9B-2)")
    ax.tick_params(axis="x", labelsize=8.0)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel B: Open-Loop Rigid-Body Torque (v13 -> v14 -> v17 12x12)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    v13_agg = v13_h.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()
    v14_agg = v14_h.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()
    v17_agg = v17_h.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()

    s_v13_vit = v13_agg[v13_agg["arm"] == "vit_600ep_mse"]
    s_v14_u16 = v14_agg[v14_agg["arm"] == "vit16_1200_uniform"]
    s_v14_c24 = v14_agg[v14_agg["arm"] == "vit24_1200_cf_train"]
    s_v17_p12 = v17_agg[v17_agg["arm"] == "periph_12x12_only"]

    ax.plot(s_v13_vit["h"], s_v13_vit["rot_eps_mae_deg"], color="#64748b", linestyle="-.", marker="s", linewidth=1.8, label="v13 4L-ViT 600ep (MSE)")
    ax.plot(s_v14_c24["h"], s_v14_c24["copy_rot_eps_mae_deg"], color="#111827", linestyle="--", linewidth=2.1, label="Static-Copy Baseline")
    ax.plot(s_v14_u16["h"], s_v14_u16["rot_eps_mae_deg"], color="#264653", marker="o", linewidth=2.0, label="v14 16×16 Uniform")
    ax.plot(s_v17_p12["h"], s_v17_p12["rot_eps_mae_deg"], color="#2a9d8f", marker="^", linewidth=2.2, label="v17 12×12 Pooled (8.2° @ 4.7×)")
    ax.plot(s_v14_c24["h"], s_v14_c24["rot_eps_mae_deg"], color="#e76f51", marker="D", linewidth=2.6, label="v14 24×24 CF-Train (5.2° @ h=5)")
    ax.set_xlabel("Open-Loop Rollout Horizon h")
    ax.set_ylabel("Rotated-Eps (>15°) Ori MAE deg (↓)")
    ax.set_title("B. Open-Loop Rigid-Body Torque (v13 → v14 → v17)")
    ax.set_xticks(range(1, 11))
    ax.set_ylim(0, 72)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(fontsize=7.4, loc="upper left", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel C: v15B Real Moving Photos + Same-Color Spinning Decoys (CEM)
    # ------------------------------------------------------------------
    ax = axes[0, 2]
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
    bars = ax.bar(v15b_labels, v15b_vals, color=v15b_cols, edgecolor="#111827", width=0.56)
    for b, val in zip(bars, v15b_vals):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=9.0)
    ax.axhline(v15b_vals[0] + 15.0, color="#dc2626", linestyle="--", linewidth=1.4, label="Gate: Raw + 15 pts (49.5%)")
    ax.set_ylim(0, 74)
    ax.set_ylabel("Adversarial CEM Dist Reduction % (↑)")
    ax.set_title("C. v15B Real Video + Same-Color Decoys (+23.6 pts)")
    ax.tick_params(axis="x", labelsize=8.1)
    ax.legend(fontsize=7.9, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel D: v17 Two-Stream Foveated JEPA (Accuracy vs MPPI Speedup)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    v17_arms = ["periph_12x12_only", "foveated_two_stream", "full_24x24_cf_train"]
    v17_labels = ["Pooled 12×12\n(144 tok)", "Foveated 2-Stream\n(244 tok, RECORD)", "Full 24×24\n(576 tok)"]
    v17_rot = v17_m[v17_m["suite"] == "rotation_stress_10"].groupby("arm")["ori_err_reduction_pct"].mean().reindex(v17_arms)
    v17_fin = v17_m[v17_m["suite"] == "rotation_stress_10"].groupby("arm")["final_ori_err_deg"].mean().reindex(v17_arms)
    v17_tot_sec = v17_m.groupby(["arm", "seed"])["mppi_eval_sec"].sum().groupby("arm").mean().reindex(v17_arms)
    ref_sec = float(v17_tot_sec.loc["full_24x24_cf_train"])
    speedups = [ref_sec / float(v17_tot_sec.loc[a]) for a in v17_arms]

    x = np.arange(len(v17_arms))
    w = 0.36
    ax_r = ax.twinx()
    b_ori = ax.bar(x - w / 2, v17_rot.values, width=w, color=["#2a9d8f", "#e76f51", "#264653"], edgecolor="#111827", label="Rot-Stress Ori Red % (↑)")
    b_spd = ax_r.bar(x + w / 2, speedups, width=w, color="#60a5fa", edgecolor="#111827", alpha=0.88, label="MPPI Speedup vs 576 tok (↑)")
    for b, deg in zip(b_ori, v17_fin.values):
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%\n({deg:.1f}°)", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    for b in b_spd:
        v = b.get_height()
        ax_r.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}×", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1d4ed8")
    ax.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.2, alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(v17_labels, fontsize=8.1)
    ax.set_ylim(0, 102)
    ax_r.set_ylim(0, 6.2)
    ax.set_ylabel("Rotation-Stress Ori Reduction % (↑)")
    ax_r.set_ylabel("MPPI Speedup × (↑)", color="#1d4ed8")
    ax.set_title("D. v17 Two-Stream Foveated JEPA (76.0% @ 2.81× Speed)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend([b_ori, b_spd], ["Rot-Stress Ori Red % (↑)", "MPPI Speedup vs 576 tok (↑)"], fontsize=7.6, loc="upper left", framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel E: v17B/D Weight-Tied Looping (Params vs Rot-Stress & Pass)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    v17b_rot = v17b_m[v17b_m["suite"] == "rotation_stress_10"]
    loop_specs = [
        ("untied_2L\n(1.67M, 2/3)", v17b_rot[v17b_rot["arm"] == "untied_2L_baseline"]["ori_err_reduction_pct"], "#94a3b8"),
        ("untied_6L\n(4.32M, 2/3)", v17b_rot[v17b_rot["arm"] == "untied_6L_baseline"]["ori_err_reduction_pct"], "#264653"),
        ("loop 2L×3\n(1.67M, 3/3)", v17d_m["ori_err_reduction_pct"], "#2a9d8f"),
        ("loop 2L×4\n(1.67M, 3/3)", v17b_rot[v17b_rot["arm"] == "looped_2L_x4_always"]["ori_err_reduction_pct"], "#e76f51"),
        ("adaptive\n(1.67M, 1/3)", v17b_rot[v17b_rot["arm"] == "looped_2L_adaptive_exit"]["ori_err_reduction_pct"], "#f4a261"),
    ]
    l_labels = [s[0] for s in loop_specs]
    l_means = [float(s[1].mean()) for s in loop_specs]
    l_stds = [float(s[1].std()) for s in loop_specs]
    l_cols = [s[2] for s in loop_specs]
    bars = ax.bar(l_labels, l_means, yerr=l_stds, capsize=4, color=l_cols, edgecolor="#111827", width=0.58,
                  error_kw={"elinewidth": 1.2, "ecolor": "#1f2937"})
    for b, m, sd in zip(bars, l_means, l_stds):
        ax.text(b.get_x() + b.get_width() / 2, m + sd + 2.0, f"{m:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=8.0)
    ax.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Gate >= 40% (and <= 45°)")
    ax.set_ylim(0, 96)
    ax.set_ylabel("Rotation-Stress Ori Reduction % (↑)")
    ax.set_title("E. v17B/D Weight-Tied Looping (2.58× Smaller, 3/3 Pass)")
    ax.tick_params(axis="x", labelsize=7.7)
    ax.legend(fontsize=7.6, loc="upper right", framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel F: v18 / v18B 3D MuJoCo reacher-hard + Unseen Real Photos
    # ------------------------------------------------------------------
    ax = axes[1, 2]
    v18_raw = v18_m[v18_m["controller"] == "std_dinowm_raw_patch"]["tip_dist_reduction_pct"]
    v18_uni = v18_m[v18_m["controller"] == "uniform_cf_mask_mppi"]["tip_dist_reduction_pct"]
    v18_cf = v18_m[v18_m["controller"] == "cf_train_w1_cf_mask_mppi"]["tip_dist_reduction_pct"]
    v18b_fu = v18b_m[(v18b_m["suite"] == "heldout_fresh_12") & (v18b_m["controller"] == "cf_train_w1_undamped")]["tip_dist_reduction_pct"]
    v18b_fb = v18b_m[(v18b_m["suite"] == "heldout_fresh_12") & (v18b_m["controller"] == "cf_train_w1_latent_brake")]["tip_dist_reduction_pct"]

    m_labels = [
        "Std DINO\nRaw\n(v18)",
        "Uniform\n+ CF Mask\n(v18)",
        "CF-Train\n+ CF Mask\n(v18*)",
        "Fresh-12\nUndamped\n(v18B)",
        "Fresh-12\nBrake\n(v18B)",
    ]
    m_means = [float(v18_raw.mean()), float(v18_uni.mean()), float(v18_cf.mean()), float(v18b_fu.mean()), float(v18b_fb.mean())]
    m_cols = ["#94a3b8", "#2a9d8f", "#f4a261", "#e76f51", "#64748b"]
    bars = ax.bar(m_labels, m_means, color=m_cols, edgecolor="#111827", width=0.58)
    for b, val in zip(bars, m_means):
        ax.text(b.get_x() + b.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=8.4)
    ax.axhline(65.0, color="#dc2626", linestyle="--", linewidth=1.35, label="v18 Gate 3B (65.0%)")
    ax.set_ylim(0, 95)
    ax.set_ylabel("3D Tip Distance Reduction % (↑)")
    ax.set_title("F. v18/v18B 3D MuJoCo + Real Photos (*77.8% Peak)")
    ax.tick_params(axis="x", labelsize=7.7)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.962])
    out_path = "results/master_paper_figure.png"
    plt.savefig(out_path, dpi=180)
    print(f"Saved v3.0.0 6-panel publication master figure: {out_path}")


if __name__ == "__main__":
    main()
