import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="results_v2/summary_v2.csv")
    parser.add_argument("--oracles", type=str, default="results_v2/oracles_v2.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    odf = pd.read_csv(args.oracles)
    agg = df.groupby("method").mean(numeric_only=True)
    o_state = odf["oracle_state_r2"].mean()
    o_idm = odf["oracle_idm_r2"].mean()

    metrics = [
        ("backbone_rankme", "RankMe (gate 5..18)", None),
        ("state_probe_r2", f"State R² (oracle={o_state:.2f})", o_state),
        ("idm_probe_r2", f"IDM R² (oracle={o_idm:.2f})", o_idm),
        ("distractor_leak_r2", "Distractor Leak R² (<=0.20)", 0.20),
        ("rollout_mse_h10", "Rollout MSE H10 (<=0.20)", 0.20),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(22, 4.6))
    fig.suptitle("JEPA Anti-Collapse v2 Ablation (Shared W1/W2 + Oracle-Calibrated)", fontsize=14)
    for ax, (col, title, ref) in zip(axes, metrics):
        agg[col].plot(kind="bar", ax=ax, color="#264653", edgecolor="#111827")
        if ref is not None:
            ax.axhline(ref, color="#e76f51", linestyle="--", linewidth=1.4)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", rotation=30, labelsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    os.makedirs("results_v2", exist_ok=True)
    out = "results_v2/diagnostic_dashboard_v2.png"
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
