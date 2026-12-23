import os
import pandas as pd
import matplotlib.pyplot as plt


def main():
    df_sw = pd.read_csv("results/diag_same_world_ep120.csv")
    df_jac = pd.read_csv("results/diag_jacobian_margin_sweep.csv")

    methods_order = [
        "baseline_ema",
        "vicreg_projector",
        "sacreg_backbone",
        "sub_jepa_gauss",
        "cjrpt",
    ]
    agg = df_sw[df_sw["method"].isin(methods_order)].groupby("method").mean(numeric_only=True).reindex(methods_order)

    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle("JEPA Anti-Collapse Diagnostics: Same-World Split (120 ep) & Action-Jacobian Gaming", fontsize=13, fontweight="bold")

    bar_specs = [
        ("backbone_rankme", "Backbone RankMe (gate >= 6.0)", 6.0, "higher"),
        ("state_probe_r2", "State Probe R² (gate >= 0.90)", 0.90, "higher"),
        ("idm_probe_r2", "IDM Action R² (gate >= 0.80; raw obs = 0.17)", 0.80, "higher"),
        ("distractor_leak_r2", "Distractor Noise Leak R² (gate <= 0.35)", 0.35, "lower"),
        ("rollout_mse_h10", "10-Step Rollout MSE (gate <= 0.25)", 0.25, "lower"),
    ]

    colors = ["#457b9d", "#a8dadc", "#e76f51", "#2a9d8f", "#d62828"]
    for idx, (col, title, gate, _) in enumerate(bar_specs):
        ax = axes[idx // 3, idx % 3]
        agg[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#1f2937")
        ax.axhline(gate, color="#111827", linestyle="--", linewidth=1.2, label=f"Gate ({gate})")
        if col == "idm_probe_r2":
            ax.axhline(0.1695, color="#f59e0b", linestyle=":", linewidth=1.4, label="Raw Obs Ridge (0.17)")
        ax.set_title(title, fontsize=9.5)
        ax.tick_params(axis="x", rotation=28, labelsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=7.5, loc="best")

    # Panel 6: Jacobian margin sweep
    ax_j = axes[1, 2]
    jagg = df_jac.groupby("margin").mean(numeric_only=True)
    ax_j.plot(jagg.index, jagg["state_probe_r2"], marker="o", label="State R²", color="#2a9d8f", linewidth=2)
    ax_j.plot(jagg.index, jagg["idm_probe_r2"], marker="s", label="IDM Action R²", color="#1d3557", linewidth=2)
    ax_j.plot(jagg.index, jagg["distractor_leak_r2"], marker="^", label="Distractor Leak R²", color="#e76f51", linewidth=2)
    ax_j.plot(jagg.index, jagg["rollout_mse_h10"], marker="d", label="Rollout MSE (H=10)", color="#d62828", linewidth=2)
    ax_j.set_title("Action-Jacobian Margin Sweep (Gaming Proof)", fontsize=9.5)
    ax_j.set_xlabel("action_jacobian_hinge margin")
    ax_j.grid(True, linestyle="--", alpha=0.35)
    ax_j.legend(fontsize=7.5, loc="best")

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    out = "results/diagnostic_dashboard.png"
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
