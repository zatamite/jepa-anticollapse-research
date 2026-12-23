import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="results/summary.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    agg = df.groupby("method").mean(numeric_only=True)

    metrics = [
        ("backbone_rankme", "Backbone RankMe (higher better, >=6)"),
        ("state_probe_r2", "State Probe R² (higher better, >=0.90)"),
        ("idm_probe_r2", "IDM Action R² (higher better, >=0.80)"),
        ("distractor_leak_r2", "Distractor Noise Leak R² (lower better, <=0.35)"),
        ("rollout_mse_h10", "10-Step Rollout MSE (lower better, <=0.25)"),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(22, 4.5))
    fig.suptitle("JEPA Anti-Collapse Ablation (Hostile Physics World)", fontsize=14)
    for ax, (col, title) in zip(axes, metrics):
        agg[col].plot(kind="bar", ax=ax, color="#2a9d8f", edgecolor="#1f2937")
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    out = "results/ablation_dashboard.png"
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
