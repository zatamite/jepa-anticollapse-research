import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from synthetic_world_v4 import make_shared_world_splits
from models_v4 import MLPEncoder, ActionPredictor, CounterfactualPredictor, IDMHead
from losses_v4 import sub_jepa_gauss_loss, isolated_idm_loss, energy_anchor_loss
from metrics_v4 import compute_raw_obs_oracle, evaluate_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_orthonormal_projections(k: int, d: int, m: int, device):
    mats = []
    for _ in range(k):
        M = torch.randn(d, m, device=device)
        Q, _ = torch.linalg.qr(M)
        mats.append(Q[:, :m])
    return torch.stack(mats, dim=0)


def train_one(method: str, seed: int, train_ds, test_ds, oracle: dict, cfg: dict, device):
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)

    D = 16 if method == "bottleneck_sub_jepa_idm" else cfg["latent_dim"]
    m_proj = 4 if method == "bottleneck_sub_jepa_idm" else cfg["proj_m"]

    encoder = MLPEncoder(cfg["obs_dim"], cfg["hidden_dim"], D).to(device)
    if method == "counterfactual_delta":
        predictor = CounterfactualPredictor(D, 2, cfg["hidden_dim"]).to(device)
    else:
        predictor = ActionPredictor(D, 2, cfg["hidden_dim"]).to(device)
    idm_head = IDMHead(D, 2, 64).to(device)
    proj_mats = make_orthonormal_projections(8, D, min(m_proj, D), device)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

    for _ in range(cfg["epochs"]):
        encoder.train()
        predictor.train()
        idm_head.train()
        for batch in train_loader:
            obs = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            B, Tp1, O = obs.shape
            z_all = encoder(obs.reshape(-1, O)).reshape(B, Tp1, D)
            z_t = z_all[:, :-1].reshape(-1, D)
            z_next_live = z_all[:, 1:].reshape(-1, D)
            a_t = actions.reshape(-1, 2)

            z_hat = predictor(z_t, a_t)
            pred_loss = F.mse_loss(z_hat, z_next_live.detach())
            sub_loss = cfg["lambda_sub"] * sub_jepa_gauss_loss(z_t, proj_mats)

            if method == "sub_jepa_idm":
                idm_loss = cfg["lambda_idm"] * F.mse_loss(idm_head(z_t, z_next_live), a_t)
                loss = pred_loss + sub_loss + idm_loss
            elif method == "idm_grad_isolated":
                idm_loss = cfg["lambda_idm"] * isolated_idm_loss(
                    idm_head, z_t, z_next_live, a_t, enc_scale=cfg["idm_enc_scale"]
                )
                loss = pred_loss + sub_loss + idm_loss
            elif method == "counterfactual_delta":
                idm_loss = cfg["lambda_idm"] * isolated_idm_loss(idm_head, z_t, z_next_live, a_t, enc_scale=0.35)
                loss = pred_loss + sub_loss + idm_loss
            elif method == "bottleneck_sub_jepa_idm":
                idm_loss = cfg["lambda_idm"] * F.mse_loss(idm_head(z_t, z_next_live), a_t)
                loss = pred_loss + sub_loss + idm_loss + 0.05 * energy_anchor_loss(z_t)
            else:
                raise ValueError(f"Unknown method: {method}")

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

    metrics = evaluate_model(encoder, predictor, test_loader, device, horizon=10)
    passed = (
        4.0 <= metrics["backbone_rankme"] <= 18.0
        and metrics["state_probe_r2"] >= 0.92 * oracle["oracle_state_r2"]
        and metrics["idm_probe_r2"] >= max(oracle["oracle_idm_r2"], 0.25)
        and metrics["distractor_leak_r2"] <= 0.18
        and metrics["rollout_mse_h10"] <= 0.20
    )
    metrics.update({
        "method": method,
        "seed": seed,
        "oracle_state_r2": oracle["oracle_state_r2"],
        "oracle_idm_r2": oracle["oracle_idm_r2"],
        "passed_all_gates": passed,
    })
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/v4_matrix.json")
    parser.add_argument("--regime", type=str, default="default", choices=["default", "impulse"])
    parser.add_argument("--out-dir", type=str, default="results_v4")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)

    dt = 0.45 if args.regime == "impulse" else 0.15
    action_scale = 1.4 if args.regime == "impulse" else 1.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running v4 matrix regime={args.regime} (dt={dt}) on device={device}")

    os.makedirs(args.out_dir, exist_ok=True)
    rows, oracle_rows = [], []

    for seed in cfg["seeds"]:
        train_ds, test_ds = make_shared_world_splits(
            train_episodes=cfg["train_episodes"],
            test_episodes=cfg["test_episodes"],
            episode_len=cfg["episode_len"],
            obs_dim=cfg["obs_dim"],
            dt=dt,
            action_scale=action_scale,
            seed=seed,
        )
        oracle = compute_raw_obs_oracle(train_ds, test_ds)
        oracle_rows.append({"seed": seed, **oracle})
        for method in cfg["methods"]:
            res = train_one(method, seed, train_ds, test_ds, oracle, cfg, device)
            print(res)
            rows.append(res)

    df = pd.DataFrame(rows)
    odf = pd.DataFrame(oracle_rows)
    df.to_csv(f"{args.out_dir}/summary_v4.csv", index=False)
    odf.to_csv(f"{args.out_dir}/oracles_v4.csv", index=False)
    print("\n=== Mean across seeds ===")
    print(df.groupby("method").mean(numeric_only=True).round(4))


if __name__ == "__main__":
    main()
