import os
import pandas as pd
import matplotlib.pyplot as plt


def main():
    df = pd.read_csv("results_v6/summary_v6.csv")
    suites = ["vector_default", "vector_impulse", "pixel_patch_vit"]
    suite_titles = {
        "vector_default": "Vector Default (dt=0.15, Locked v5 Baseline)",
        "vector_impulse": "Vector Impulse (dt=0.45, Transfer Gate)",
        "pixel_patch_vit": "Pixel/Patch ViT World (32x32 RGB + Clutter)",
    }
    methods = ["v5_ctrl", "lejepa_sigreg", "v6_detached_unroll"]
    colors = ["#264653", "#e76f51", "#2a9d8f"]

    metrics = [
        ("backbone_rankme", "RankMe (4..18)", None),
        ("state_probe_r2", "State Probe R²", None),
        ("idm_probe_r2", "IDM Action R²", None),
        ("distractor_leak_r2", "Noise Leak R² (<=0.10)", 0.10),
        ("rollout_mse_h10", "Rollout MSE H10 (<=0.15)", 0.15),
    ]

    fig, axes = plt.subplots(len(suites), len(metrics), figsize=(22, 11.5))
    fig.suptitle("JEPA v6: Locked v5_ctrl vs. LeJEPA SIGReg vs. Detached-Encoder Unroll (Vector & Pixel-Patch ViT)", fontsize=14, fontweight="bold")

    for r, suite in enumerate(suites):
        sub = df[df["suite"] == suite]
        agg = sub.groupby("method").mean(numeric_only=True).reindex(methods)
        o_state = sub["oracle_state_r2"].mean()
        o_idm = sub["oracle_idm_r2"].mean()

        for c, (col, title, ref) in enumerate(metrics):
            ax = axes[r, c]
            agg[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#111827")
            if col == "state_probe_r2":
                ax.axhline(o_state, color="#f59e0b", linestyle="--", linewidth=1.3, label=f"Oracle ({o_state:.2f})")
                ax.legend(fontsize=7.5, loc="lower right")
            elif col == "idm_probe_r2":
                ax.axhline(o_idm, color="#f59e0b", linestyle="--", linewidth=1.3, label=f"Oracle ({o_idm:.2f})")
                ax.legend(fontsize=7.5, loc="lower right")
            elif ref is not None:
                ax.axhline(ref, color="#d62828", linestyle="--", linewidth=1.3, label=f"Gate ({ref})")
                ax.legend(fontsize=7.5, loc="upper right")
            if r == 0:
                ax.set_title(title, fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(suite_titles[suite], fontsize=9, fontweight="bold")
            ax.set_xlabel("")
            ax.tick_params(axis="x", rotation=20, labelsize=8)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    os.makedirs("results_v6", exist_ok=True)
    out = "results_v6/diagnostic_dashboard_v6.png"
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
