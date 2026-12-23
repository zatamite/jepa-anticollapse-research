import argparse
import copy
import json
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from synthetic_world_v2 import make_shared_world_splits
from models import MLPEncoder, Projector, ActionPredictor, IDMHead
from losses_v2 import (
    vicreg_loss,
    sub_jepa_gauss_loss,
    rank_floor_hinge,
    idm_supervision_loss,
    volume_upper_clamp,
)
from metrics_v2 import compute_raw_obs_oracle, evaluate_model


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
        mats.append(Q)
    return torch.stack(mats, dim=0)


def train_one(method: str, seed: int, train_ds, test_ds, oracle: dict, cfg: dict, device):
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)

    D = cfg["latent_dim"]
    encoder = MLPEncoder(cfg["obs_dim"], cfg["hidden_dim"], D).to(device)
    projector = Projector(D, D).to(device)
    predictor = ActionPredictor(D, 2, cfg["hidden_dim"]).to(device)
    idm_head = IDMHead(D, 2, 64).to(device)
    target_enc = copy.deepcopy(encoder).to(device)
    for p in target_enc.parameters():
        p.requires_grad = False

    proj_mats = make_orthonormal_projections(8, D, 8, device)
    params = (
        list(encoder.parameters())
        + list(projector.parameters())
        + list(predictor.parameters())
        + list(idm_head.parameters())
    )
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

    for epoch in range(cfg["epochs"]):
        encoder.train()
        predictor.train()
        projector.train()
        idm_head.train()

        for batch in train_loader:
            obs = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            B, Tp1, O = obs.shape

            z_all = encoder(obs.reshape(-1, O)).reshape(B, Tp1, D)
            z_t = z_all[:, :-1].reshape(-1, D)
            z_next_live = z_all[:, 1:].reshape(-1, D)
            a_t = actions.reshape(-1, 2)
            z_hat_next = predictor(z_t, a_t)

            if method == "baseline_ema":
                with torch.no_grad():
                    z_tgt = target_enc(obs[:, 1:].reshape(-1, O)).reshape(-1, D)
                loss = F.mse_loss(z_hat_next, z_tgt)
            else:
                z_tgt = z_next_live.detach()
                pred_loss = F.mse_loss(z_hat_next, z_tgt)

                if method == "vicreg_projector":
                    loss = pred_loss + 0.25 * vicreg_loss(projector(z_t))
                elif method == "sub_jepa_gauss":
                    loss = pred_loss + 0.10 * sub_jepa_gauss_loss(z_t, proj_mats)
                elif method == "sub_jepa_idm":
                    reg_sub = 0.10 * sub_jepa_gauss_loss(z_t, proj_mats)
                    reg_idm = cfg["lambda_idm"] * idm_supervision_loss(idm_head, z_t, z_next_live, a_t)
                    loss = pred_loss + reg_sub + reg_idm
                elif method == "rank_floor_idm":
                    reg_rf = cfg["lambda_rank"] * rank_floor_hinge(z_t, target_rank=cfg["target_rank"])
                    reg_idm = cfg["lambda_idm"] * idm_supervision_loss(idm_head, z_t, z_next_live, a_t)
                    reg_vol = cfg["lambda_vol"] * volume_upper_clamp(z_t, z_hat_next)
                    loss = pred_loss + reg_rf + reg_idm + reg_vol
                else:
                    raise ValueError(f"Unknown method: {method}")

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            if method == "baseline_ema":
                with torch.no_grad():
                    for p, tp in zip(encoder.parameters(), target_enc.parameters()):
                        tp.data.mul_(0.99).add_(p.data, alpha=0.01)

    metrics = evaluate_model(encoder, predictor, test_loader, device, horizon=10)
    passed = (
        5.0 <= metrics["backbone_rankme"] <= 18.0
        and metrics["state_probe_r2"] >= 0.92 * oracle["oracle_state_r2"]
        and metrics["idm_probe_r2"] >= max(oracle["oracle_idm_r2"], 0.25)
        and metrics["distractor_leak_r2"] <= 0.20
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
    parser.add_argument("--config", type=str, default="configs/v2_ablation.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running JEPA anti-collapse v2 ablation on device={device}")

    os.makedirs("results_v2", exist_ok=True)
    rows, oracle_rows = [], []

    for seed in cfg["seeds"]:
        train_ds, test_ds = make_shared_world_splits(
            train_episodes=cfg["train_episodes"],
            test_episodes=cfg["test_episodes"],
            episode_len=cfg["episode_len"],
            obs_dim=cfg["obs_dim"],
            seed=seed,
        )
        oracle = compute_raw_obs_oracle(train_ds, test_ds)
        oracle_rows.append({"seed": seed, **oracle})
        print(f"Seed {seed} raw-obs oracle: {oracle}")

        for method in cfg["methods"]:
            res = train_one(method, seed, train_ds, test_ds, oracle, cfg, device)
            print(res)
            rows.append(res)

    df = pd.DataFrame(rows)
    odf = pd.DataFrame(oracle_rows)
    df.to_csv("results_v2/summary_v2.csv", index=False)
    odf.to_csv("results_v2/oracles_v2.csv", index=False)
    print("\n=== Mean across seeds (v2) ===")
    print(df.groupby("method").mean(numeric_only=True).round(4))


if __name__ == "__main__":
    main()
