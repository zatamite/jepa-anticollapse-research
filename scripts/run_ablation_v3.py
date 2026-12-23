import argparse
import json
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from synthetic_world_v2 import make_shared_world_splits
from models_v3 import MLPEncoder, ActionPredictor, AutonomousPredictor, IDMHead
from losses_v3 import sub_jepa_gauss_loss, cross_subspace_ortho_loss, idm_supervision_loss
from metrics_v3 import compute_raw_obs_oracle, evaluate_factored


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
    Dc = cfg["ctrl_dim"]
    Db = D - Dc
    unfactored = (method == "sub_jepa_idm_unfactored")

    encoder = MLPEncoder(cfg["obs_dim"], cfg["hidden_dim"], D).to(device)
    if unfactored:
        ctrl_pred = ActionPredictor(D, 2, cfg["hidden_dim"]).to(device)
        idm_head = IDMHead(D, 2, 64).to(device)
        bg_pred = None
        params = list(encoder.parameters()) + list(ctrl_pred.parameters()) + list(idm_head.parameters())
        proj_full = make_orthonormal_projections(8, D, 8, device)
    else:
        ctrl_pred = ActionPredictor(Dc, 2, cfg["hidden_dim"]).to(device)
        bg_pred = AutonomousPredictor(Db, 96).to(device)
        idm_head = IDMHead(Dc, 2, 64).to(device)
        params = (
            list(encoder.parameters())
            + list(ctrl_pred.parameters())
            + list(bg_pred.parameters())
            + list(idm_head.parameters())
        )
        proj_c = make_orthonormal_projections(6, Dc, min(6, Dc), device)
        proj_b = make_orthonormal_projections(6, Db, min(6, Db), device)

    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

    for _ in range(cfg["epochs"]):
        encoder.train()
        ctrl_pred.train()
        idm_head.train()
        if bg_pred is not None:
            bg_pred.train()

        for batch in train_loader:
            obs = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            B, Tp1, O = obs.shape
            z_all = encoder(obs.reshape(-1, O)).reshape(B, Tp1, D)
            a_t = actions.reshape(-1, 2)

            if unfactored:
                z_t = z_all[:, :-1].reshape(-1, D)
                z_next_live = z_all[:, 1:].reshape(-1, D)
                z_hat = ctrl_pred(z_t, a_t)
                loss = (
                    F.mse_loss(z_hat, z_next_live.detach())
                    + cfg["lambda_sub"] * sub_jepa_gauss_loss(z_t, proj_full)
                    + cfg["lambda_idm"] * idm_supervision_loss(idm_head, z_t, z_next_live, a_t)
                )
            else:
                zc_t = z_all[:, :-1, :Dc].reshape(-1, Dc)
                zc_next_live = z_all[:, 1:, :Dc].reshape(-1, Dc)
                zb_t = z_all[:, :-1, Dc:].reshape(-1, Db)
                zb_next_live = z_all[:, 1:, Dc:].reshape(-1, Db)

                zc_hat = ctrl_pred(zc_t, a_t)
                zb_hat = bg_pred(zb_t)

                l_ctrl = F.mse_loss(zc_hat, zc_next_live.detach())
                l_bg = F.mse_loss(zb_hat, zb_next_live.detach())
                l_sub = 0.5 * (sub_jepa_gauss_loss(zc_t, proj_c) + sub_jepa_gauss_loss(zb_t, proj_b))
                l_idm = idm_supervision_loss(idm_head, zc_t, zc_next_live, a_t)
                loss = l_ctrl + cfg["lambda_bg"] * l_bg + cfg["lambda_sub"] * l_sub + cfg["lambda_idm"] * l_idm

                if method == "factored_ortho":
                    loss = loss + cfg["lambda_ortho"] * cross_subspace_ortho_loss(zc_t, zb_t)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

    metrics = evaluate_factored(encoder, ctrl_pred, test_loader, device, Dc, unfactored=unfactored, horizon=10)
    passed = (
        3.5 <= metrics["ctrl_rankme"] <= 12.0
        and metrics["ctrl_state_r2"] >= 0.90 * oracle["oracle_state_r2"]
        and metrics["ctrl_idm_r2"] >= max(oracle["oracle_idm_r2"], 0.25)
        and metrics["ctrl_distractor_leak_r2"] <= 0.18
        and metrics["ctrl_drift_leak_r2"] <= 0.45
        and metrics["ctrl_rollout_mse_h10"] <= 0.20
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
    parser.add_argument("--config", type=str, default="configs/v3_ablation.json")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running JEPA v3 subspace factorization ablation on device={device}")

    os.makedirs("results_v3", exist_ok=True)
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
    df.to_csv("results_v3/summary_v3.csv", index=False)
    odf.to_csv("results_v3/oracles_v3.csv", index=False)
    print("\n=== Mean across seeds (v3) ===")
    print(df.groupby("method").mean(numeric_only=True).round(4))


if __name__ == "__main__":
    main()
