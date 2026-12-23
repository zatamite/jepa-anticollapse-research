import copy
import json
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from synthetic_world import HostilePhysicsDataset
from models import MLPEncoder, Projector, ActionPredictor
from losses import (
    vicreg_loss,
    sacreg_backbone_loss,
    sub_jepa_gauss_loss,
    action_jacobian_hinge,
    volume_bounded_clamp,
)
from metrics import evaluate_model, ridge_r2, compute_rankme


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


def check_gates(m: dict) -> bool:
    return (
        m["backbone_rankme"] >= 6.0
        and m["state_probe_r2"] >= 0.90
        and m["idm_probe_r2"] >= 0.80
        and m["rollout_mse_h10"] <= 0.25
        and m["distractor_leak_r2"] <= 0.35
    )


def eval_raw_obs_oracle(seeds=(0, 1, 2), train_episodes=240, test_episodes=80, episode_len=40, obs_dim=32):
    rows = []
    for seed in seeds:
        ds = HostilePhysicsDataset(
            num_episodes=train_episodes + test_episodes,
            episode_len=episode_len,
            obs_dim=obs_dim,
            seed=seed,
        )
        O = ds.obs[train_episodes:].reshape(-1, obs_dim)
        S = ds.states[train_episodes:].reshape(-1, 4)
        D = ds.drifts[train_episodes:].reshape(-1, 4)
        N = ds.noises[train_episodes:].reshape(-1, 8)
        PO = np.concatenate([ds.obs[train_episodes:, :-1], ds.obs[train_episodes:, 1:]], axis=-1).reshape(-1, 2 * obs_dim)
        A = ds.actions[train_episodes:].reshape(-1, 2)

        split = int(0.7 * len(O))
        psplit = int(0.7 * len(PO))
        rows.append({
            "seed": seed,
            "obs_rankme": round(compute_rankme(O), 3),
            "obs_state_r2": round(ridge_r2(O[:split], S[:split], O[split:], S[split:]), 4),
            "obs_drift_r2": round(ridge_r2(O[:split], D[:split], O[split:], D[split:]), 4),
            "obs_noise_r2": round(ridge_r2(O[:split], N[:split], O[split:], N[split:]), 4),
            "obs_idm_r2": round(ridge_r2(PO[:psplit], A[:psplit], PO[psplit:], A[psplit:]), 4),
        })
    return pd.DataFrame(rows)


def train_variant(
    method: str,
    seed: int,
    cfg: dict,
    device,
    same_world: bool = False,
    epochs: int = None,
    lambda_spec: float = None,
    lambda_jac: float = None,
    lambda_vol: float = None,
    log_terms: bool = False,
):
    set_seed(seed)
    n_epochs = epochs if epochs is not None else cfg["epochs"]
    l_spec = cfg["lambda_spec"] if lambda_spec is None else lambda_spec
    l_jac = cfg["lambda_jac"] if lambda_jac is None else lambda_jac
    l_vol = cfg["lambda_vol"] if lambda_vol is None else lambda_vol

    if same_world:
        # Single HostilePhysicsDataset instance -> shared (W1, W2) mixing matrices
        full_ds = HostilePhysicsDataset(
            num_episodes=cfg["train_episodes"] + cfg["test_episodes"],
            episode_len=cfg["episode_len"],
            obs_dim=cfg["obs_dim"],
            seed=seed,
        )
        train_ds = Subset(full_ds, range(0, cfg["train_episodes"]))
        test_ds = Subset(full_ds, range(cfg["train_episodes"], cfg["train_episodes"] + cfg["test_episodes"]))
    else:
        # Exact original run_ablation.py behavior (separate W1, W2 on test)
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

    term_stats = {
        "pred_loss": [],
        "raw_spec": [],
        "raw_jac": [],
        "raw_vol": [],
        "jac_ratio_mean": [],
        "jac_active_frac": [],
        "vol_ratio_max": [],
        "vol_active_frac": [],
    }

    for epoch in range(n_epochs):
        encoder.train()
        predictor.train()
        projector.train()

        for batch in train_loader:
            obs = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            B, Tp1, O = obs.shape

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
                    loss = pred_loss + 0.25 * vicreg_loss(p_t)
                elif method == "sacreg_backbone":
                    loss = pred_loss + 0.15 * sacreg_backbone_loss(z_t)
                elif method == "sub_jepa_gauss":
                    loss = pred_loss + 0.10 * sub_jepa_gauss_loss(z_t, proj_mats)
                elif method.startswith("cjrpt"):
                    raw_spec = sacreg_backbone_loss(z_t) if l_spec != 0 else torch.tensor(0.0, device=device)
                    raw_jac = action_jacobian_hinge(predictor, z_t, a_t, z_hat_next) if l_jac != 0 else torch.tensor(0.0, device=device)
                    raw_vol = volume_bounded_clamp(z_t, z_hat_next) if l_vol != 0 else torch.tensor(0.0, device=device)
                    loss = pred_loss + l_spec * raw_spec + l_jac * raw_jac + l_vol * raw_vol

                    if log_terms:
                        with torch.no_grad():
                            noise = torch.randn_like(a_t)
                            noise = noise / (noise.norm(dim=-1, keepdim=True) + 1e-8) * 0.05
                            z_pert = predictor(z_t, a_t + noise)
                            j_ratio = (z_pert - z_hat_next).norm(dim=-1) / (0.05 + 1e-8)
                            step_norm = (z_hat_next - z_t).norm(dim=-1)
                            ref_norm = z_t.norm(dim=-1) + 0.5
                            v_ratio = step_norm / ref_norm
                            term_stats["pred_loss"].append(float(pred_loss.item()))
                            term_stats["raw_spec"].append(float(raw_spec.item()))
                            term_stats["raw_jac"].append(float(raw_jac.item()))
                            term_stats["raw_vol"].append(float(raw_vol.item()))
                            term_stats["jac_ratio_mean"].append(float(j_ratio.mean().item()))
                            term_stats["jac_active_frac"].append(float((j_ratio < 0.08).float().mean().item()))
                            term_stats["vol_ratio_max"].append(float(v_ratio.max().item()))
                            term_stats["vol_active_frac"].append(float((v_ratio > 2.0).float().mean().item()))
                elif method == "stopgrad_only":
                    loss = pred_loss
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
    metrics["method"] = method
    metrics["seed"] = seed
    metrics["same_world"] = same_world
    metrics["epochs"] = n_epochs
    metrics["passed_all_gates"] = check_gates(metrics)

    if log_terms:
        metrics["mean_pred_loss"] = round(float(np.mean(term_stats["pred_loss"])), 5)
        metrics["mean_raw_spec"] = round(float(np.mean(term_stats["raw_spec"])), 5)
        metrics["mean_raw_jac"] = round(float(np.mean(term_stats["raw_jac"])), 6)
        metrics["mean_raw_vol"] = round(float(np.mean(term_stats["raw_vol"])), 6)
        metrics["mean_jac_ratio"] = round(float(np.mean(term_stats["jac_ratio_mean"])), 4)
        metrics["jac_active_frac"] = round(float(np.mean(term_stats["jac_active_frac"])), 5)
        metrics["max_vol_ratio"] = round(float(np.max(term_stats["vol_ratio_max"])), 4)
        metrics["vol_active_frac"] = round(float(np.mean(term_stats["vol_active_frac"])), 5)

    return metrics


def main():
    with open("configs/default_ablation.json") as f:
        cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs("results", exist_ok=True)

    print("=== 1. RAW OBSERVATION ORACLE CEILING (Ridge Probe on 32D obs) ===")
    oracle_df = eval_raw_obs_oracle(cfg["seeds"], cfg["train_episodes"], cfg["test_episodes"], cfg["episode_len"], cfg["obs_dim"])
    print(oracle_df.to_string(index=False))
    print("Mean:\n", oracle_df.mean(numeric_only=True).round(4))
    oracle_df.to_csv("results/diag_raw_obs_oracle.csv", index=False)

    print("\n=== 2. CJ-RPT TERM ACTIVITY & INDIVIDUAL TERM ABLATION (Unmodified Harness, 25 epochs) ===")
    cjrpt_variants = [
        ("cjrpt_full", 0.15, 0.25, 0.05),
        ("cjrpt_spec_only", 0.15, 0.0, 0.0),
        ("cjrpt_jac_only", 0.0, 0.25, 0.0),
        ("cjrpt_vol_only", 0.0, 0.0, 0.05),
        ("cjrpt_no_spec", 0.0, 0.25, 0.05),
        ("stopgrad_only", 0.0, 0.0, 0.0),
    ]
    rows_unmod = []
    for name, ls, lj, lv in cjrpt_variants:
        for seed in cfg["seeds"]:
            res = train_variant(
                name, seed, cfg, device,
                same_world=False, epochs=25,
                lambda_spec=ls, lambda_jac=lj, lambda_vol=lv,
                log_terms=(name == "cjrpt_full"),
            )
            rows_unmod.append(res)
    df_unmod = pd.DataFrame(rows_unmod)
    df_unmod.to_csv("results/diag_cjrpt_terms_unmodified.csv", index=False)
    print(df_unmod.groupby("method").mean(numeric_only=True).round(4).to_string())

    print("\n=== 3. SAME-WORLD SPLIT (Shared W1/W2 via Subset, 25 epochs, ALL 5 methods + CJ-RPT terms) ===")
    rows_sw25 = []
    for method in cfg["methods"]:
        for seed in cfg["seeds"]:
            res = train_variant(
                method, seed, cfg, device,
                same_world=True, epochs=25,
                log_terms=(method == "cjrpt"),
            )
            rows_sw25.append(res)
    for name, ls, lj, lv in [("cjrpt_jac_only", 0.0, 0.25, 0.0), ("cjrpt_vol_only", 0.0, 0.0, 0.05), ("stopgrad_only", 0.0, 0.0, 0.0)]:
        for seed in cfg["seeds"]:
            res = train_variant(
                name, seed, cfg, device,
                same_world=True, epochs=25,
                lambda_spec=ls, lambda_jac=lj, lambda_vol=lv,
            )
            rows_sw25.append(res)
    df_sw25 = pd.DataFrame(rows_sw25)
    df_sw25.to_csv("results/diag_same_world_ep25.csv", index=False)
    print(df_sw25.groupby("method").mean(numeric_only=True).round(4).to_string())

    print("\n=== 4. SAME-WORLD SPLIT (Shared W1/W2 via Subset, 120 epochs, ALL 5 methods + stopgrad_only) ===")
    rows_sw120 = []
    for method in cfg["methods"] + ["stopgrad_only", "cjrpt_jac_only", "cjrpt_vol_only"]:
        ls = 0.0 if method in ("cjrpt_jac_only", "cjrpt_vol_only") else None
        lj = 0.25 if method == "cjrpt_jac_only" else (0.0 if method == "cjrpt_vol_only" else None)
        lv = 0.05 if method == "cjrpt_vol_only" else (0.0 if method == "cjrpt_jac_only" else None)
        for seed in cfg["seeds"]:
            res = train_variant(
                method, seed, cfg, device,
                same_world=True, epochs=120,
                lambda_spec=ls, lambda_jac=lj, lambda_vol=lv,
                log_terms=(method == "cjrpt"),
            )
            rows_sw120.append(res)
    df_sw120 = pd.DataFrame(rows_sw120)
    df_sw120.to_csv("results/diag_same_world_ep120.csv", index=False)
    print(df_sw120.groupby("method").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
