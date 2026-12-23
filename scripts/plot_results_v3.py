import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="results_v3/summary_v3.csv")
    parser.add_argument("--oracles", type=str, default="results_v3/oracles_v3.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    odf = pd.read_csv(args.oracles)
    agg = df.groupby("method").mean(numeric_only=True)
    o_state = odf["oracle_state_r2"].mean()
    o_idm = odf["oracle_idm_r2"].mean()

    metrics = [
        ("ctrl_state_r2", f"z_ctrl State R² (oracle={o_state:.2f})", o_state),
        ("ctrl_idm_r2", f"z_ctrl IDM R² (oracle={o_idm:.2f})", o_idm),
        ("ctrl_drift_leak_r2", "z_ctrl Drift Leak R² (<=0.45)", 0.45),
        ("bg_drift_r2", "z_bg Drift R² (diag, higher=absorbed)", None),
        ("ctrl_distractor_leak_r2", "z_ctrl Noise Leak R² (<=0.18)", 0.18),
        ("ctrl_rollout_mse_h10", "z_ctrl Rollout MSE H10 (<=0.20)", 0.20),
    ]

    fig, axes = plt.subplots(1, len(metrics), figsize=(25, 4.6))
    fig.suptitle("JEPA v3 Subspace Factorization: z = [z_ctrl, z_bg]", fontsize=14)
    for ax, (col, title, ref) in zip(axes, metrics):
        agg[col].plot(kind="bar", ax=ax, color="#2a9d8f", edgecolor="#111827")
        if ref is not None:
            ax.axhline(ref, color="#e76f51", linestyle="--", linewidth=1.4)
        ax.set_title(title, fontsize=9)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    os.makedirs("results_v3", exist_ok=True)
    out = "results_v3/diagnostic_dashboard_v3.png"
    plt.savefig(out, dpi=150)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
