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

from synthetic_world import HostilePhysicsDataset
from models import MLPEncoder, Projector, ActionPredictor
from losses import (
    vicreg_loss,
    sacreg_backbone_loss,
    sub_jepa_gauss_loss,
    action_jacobian_hinge,
    volume_bounded_clamp,
)
from metrics import evaluate_model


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


def train_one(method: str, seed: int, cfg: dict, device):
    set_seed(seed)
    train_ds = HostilePhysicsDataset(
        num_episodes=cfg["train_episodes"], episode_len=cfg["episode_len"], obs_dim=cfg["obs_dim"], seed=seed
    )
    test_ds = HostilePhysicsDataset(
        num_episodes=cfg["test_episodes"], episode_len=cfg["episode_len"], obs_dim=cfg["obs_dim"], seed=1000 + seed
    )
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)

    D = cfg["latent_dim"]
    encoder = MLPEncoder(cfg["obs_dim"], cfg["hidden_dim"], D).to(device)
    projector = Projector(D, D).to(device)
    predictor = ActionPredictor(D, 2, cfg["hidden_dim"]).to(device)
    target_enc = copy.deepcopy(encoder).to(device)
    for p in target_enc.parameters():
        p.requires_grad = False

    proj_mats = make_orthonormal_projections(8, D, 8, device)
    params = list(encoder.parameters()) + list(projector.parameters()) + list(predictor.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

    for epoch in range(cfg["epochs"]):
        encoder.train()
        predictor.train()
        projector.train()

        for batch in train_loader:
            obs = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            B, Tp1, O = obs.shape
            T = Tp1 - 1

            z_all = encoder(obs.reshape(-1, O)).reshape(B, Tp1, D)
            z_t = z_all[:, :-1].reshape(-1, D)
            a_t = actions.reshape(-1, 2)
            z_hat_next = predictor(z_t, a_t)

            if method == "baseline_ema":
                with torch.no_grad():
                    z_tgt = target_enc(obs[:, 1:].reshape(-1, O)).reshape(-1, D)
                loss = F.mse_loss(z_hat_next, z_tgt)
            else:
                z_tgt = z_all[:, 1:].reshape(-1, D).detach()
                pred_loss = F.mse_loss(z_hat_next, z_tgt)

                if method == "vicreg_projector":
                    p_t = projector(z_t)
                    reg = 0.25 * vicreg_loss(p_t)
                    loss = pred_loss + reg
                elif method == "sacreg_backbone":
                    reg = 0.15 * sacreg_backbone_loss(z_t)
                    loss = pred_loss + reg
                elif method == "sub_jepa_gauss":
                    reg = 0.10 * sub_jepa_gauss_loss(z_t, proj_mats)
                    loss = pred_loss + reg
                elif method == "cjrpt":
                    reg_spec = cfg["lambda_spec"] * sacreg_backbone_loss(z_t)
                    reg_jac = cfg["lambda_jac"] * action_jacobian_hinge(predictor, z_t, a_t, z_hat_next)
                    reg_vol = cfg["lambda_vol"] * volume_bounded_clamp(z_t, z_hat_next)
                    loss = pred_loss + reg_spec + reg_jac + reg_vol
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
        metrics["backbone_rankme"] >= 6.0
        and metrics["state_probe_r2"] >= 0.90
        and metrics["idm_probe_r2"] >= 0.80
        and metrics["rollout_mse_h10"] <= 0.25
        and metrics["distractor_leak_r2"] <= 0.35
    )
    metrics.update({"method": method, "seed": seed, "passed_all_gates": passed})
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default_ablation.json")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running JEPA anti-collapse ablation on device={device}")

    os.makedirs("results", exist_ok=True)
    rows = []
    for method in cfg["methods"]:
        for seed in cfg["seeds"]:
            res = train_one(method, seed, cfg, device)
            print(res)
            rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv("results/summary.csv", index=False)
    print("\n=== Mean across seeds ===")
    print(df.groupby("method").mean(numeric_only=True).round(4))


if __name__ == "__main__":
    main()
