import json
import math
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from synthetic_world_v5 import make_shared_world_splits
from models_v5 import MLPEncoder, ActionPredictor, IDMHead
from metrics_v5 import compute_raw_obs_oracle, evaluate_model, compute_rankme, ridge_r2
from losses_v6 import (
    sub_jepa_gauss_loss,
    lejepa_sigreg_loss,
    energy_anchor_loss,
    detached_unrolled_rollout_loss,
)
from pixel_patch_world_v6 import make_pixel_patch_splits, PatchViTEncoder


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


def check_stoploss(loss_val: float, init_loss: float, z_batch: torch.Tensor) -> str | None:
    if not math.isfinite(loss_val):
        return "nan_or_inf_loss"
    if init_loss is not None and loss_val > 10.0 * max(init_loss, 1.0):
        return f"loss_divergence({loss_val:.3f}>10x{init_loss:.3f})"
    with torch.no_grad():
        rm = compute_rankme(z_batch.detach().cpu().numpy())
    if rm < 2.0:
        return f"early_rank_collapse(rankme={rm:.2f}<2.0)"
    return None


def train_vector_arm(method: str, seed: int, regime: str, train_ds, test_ds, oracle: dict, cfg: dict, device):
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)

    D = cfg["latent_dim"]
    m_proj = min(cfg["proj_m"], D)
    encoder = MLPEncoder(cfg["obs_dim"], cfg["hidden_dim"], D).to(device)
    predictor = ActionPredictor(D, 2, cfg["hidden_dim"]).to(device)
    idm_head = IDMHead(D, 2, 64).to(device)
    proj_mats = make_orthonormal_projections(8, D, m_proj, device)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

    total_epochs = cfg["epochs"]
    stoploss_epoch = max(1, int(0.20 * total_epochs))
    init_loss = None
    stoploss_reason = ""

    for ep in range(total_epochs):
        encoder.train(); predictor.train(); idm_head.train()
        last_z, last_loss = None, 0.0
        for batch in train_loader:
            obs = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            B, Tp1, O = obs.shape
            z_all = encoder(obs.reshape(-1, O)).reshape(B, Tp1, D)
            z_t = z_all[:, :-1].reshape(-1, D)
            z_next_live = z_all[:, 1:].reshape(-1, D)
            a_t = actions.reshape(-1, 2)

            pred_1step = F.mse_loss(predictor(z_t, a_t), z_next_live.detach())
            idm_loss = cfg["lambda_idm"] * F.mse_loss(idm_head(z_t, z_next_live), a_t)
            eng_loss = cfg["lambda_energy"] * energy_anchor_loss(z_t)

            if method == "v5_ctrl":
                reg = cfg["lambda_sub"] * sub_jepa_gauss_loss(z_t, proj_mats)
                loss = pred_1step + reg + idm_loss + eng_loss
            elif method == "lejepa_sigreg":
                reg = cfg["lambda_sigreg"] * lejepa_sigreg_loss(z_t, num_slices=256)
                loss = pred_1step + reg + idm_loss + eng_loss
            elif method == "v6_detached_unroll":
                reg = cfg["lambda_sub"] * sub_jepa_gauss_loss(z_t, proj_mats)
                roll_loss = cfg["lambda_unroll"] * detached_unrolled_rollout_loss(
                    predictor, z_all, actions, horizon=cfg["unroll_horizon"]
                )
                loss = pred_1step + roll_loss + reg + idm_loss + eng_loss
            else:
                raise ValueError(f"Unknown method: {method}")

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            last_loss = float(loss.item())
            last_z = z_t
            if init_loss is None:
                init_loss = last_loss

        if ep + 1 == stoploss_epoch:
            reason = check_stoploss(last_loss, init_loss, last_z)
            if reason is not None:
                stoploss_reason = reason
                break

    metrics = evaluate_model(encoder, predictor, test_loader, device, horizon=10)
    passed = (
        stoploss_reason == ""
        and 4.0 <= metrics["backbone_rankme"] <= 18.0
        and metrics["state_probe_r2"] >= 0.92 * oracle["oracle_state_r2"]
        and metrics["idm_probe_r2"] >= max(oracle["oracle_idm_r2"], 0.25)
        and metrics["distractor_leak_r2"] <= 0.10
        and metrics["rollout_mse_h10"] <= 0.15
    )
    metrics.update({
        "suite": f"vector_{regime}",
        "method": method,
        "seed": seed,
        "oracle_state_r2": oracle["oracle_state_r2"],
        "oracle_idm_r2": oracle["oracle_idm_r2"],
        "stoploss_triggered": stoploss_reason,
        "passed_all_gates": passed,
    })
    return metrics


@torch.no_grad()
def compute_pixel_oracle(train_ds, test_ds):
    # Downsampled 8x8 RGB pooled pixel vector (192D) linear Ridge oracle
    def pool(frames):
        # frames: (E, Tp1, 3, 32, 32) -> avg pool 4x4 -> (E, Tp1, 192)
        t = torch.from_numpy(frames)
        E, Tp1, C, H, W = t.shape
        p = F.avg_pool2d(t.reshape(-1, C, H, W), kernel_size=4).reshape(E, Tp1, -1).numpy()
        return p

    P_tr = pool(train_ds.frames)
    P_te = pool(test_ds.frames)
    F_tr = P_tr.reshape(-1, P_tr.shape[-1])
    F_te = P_te.reshape(-1, P_te.shape[-1])
    S_tr = train_ds.states.reshape(-1, 4)
    S_te = test_ds.states.reshape(-1, 4)
    PF_tr = np.concatenate([P_tr[:, :-1], P_tr[:, 1:]], axis=-1).reshape(-1, 2 * P_tr.shape[-1])
    PF_te = np.concatenate([P_te[:, :-1], P_te[:, 1:]], axis=-1).reshape(-1, 2 * P_te.shape[-1])
    A_tr = train_ds.actions.reshape(-1, 2)
    A_te = test_ds.actions.reshape(-1, 2)
    return {
        "oracle_state_r2": round(ridge_r2(F_tr, S_tr, F_te, S_te), 4),
        "oracle_idm_r2": round(ridge_r2(PF_tr, A_tr, PF_te, A_te), 4),
    }


@torch.no_grad()
def evaluate_pixel_model(encoder, predictor, test_loader, device, horizon: int = 10):
    encoder.eval(); predictor.eval()
    all_z, all_s, all_d, all_n, all_pz, all_a = [], [], [], [], [], []
    rollout_mses = []

    for batch in test_loader:
        frames = batch["frames"].to(device)
        actions = batch["actions"].to(device)
        B, Tp1, C, H, W = frames.shape
        z = encoder(frames.reshape(-1, C, H, W)).reshape(B, Tp1, -1)

        all_z.append(z.cpu().numpy().reshape(-1, z.shape[-1]))
        all_s.append(batch["states"].numpy().reshape(-1, 4))
        all_d.append(batch["drifts"].numpy().reshape(-1, 4))
        all_n.append(batch["noises"].numpy().reshape(-1, 8))
        pz = torch.cat([z[:, :-1], z[:, 1:]], dim=-1)
        all_pz.append(pz.cpu().numpy().reshape(-1, pz.shape[-1]))
        all_a.append(actions.cpu().numpy().reshape(-1, 2))

        z_roll = z[:, 0]
        errs = []
        for h in range(min(horizon, actions.shape[1])):
            z_roll = predictor(z_roll, actions[:, h])
            errs.append(((z_roll - z[:, h + 1]) ** 2).mean().item())
        rollout_mses.append(float(np.mean(errs)))

    Z = np.concatenate(all_z, axis=0)
    S = np.concatenate(all_s, axis=0)
    D = np.concatenate(all_d, axis=0)
    N = np.concatenate(all_n, axis=0)
    PZ = np.concatenate(all_pz, axis=0)
    A = np.concatenate(all_a, axis=0)
    sp = int(0.7 * len(Z))
    psp = int(0.7 * len(PZ))

    return {
        "backbone_rankme": round(compute_rankme(Z), 3),
        "state_probe_r2": round(ridge_r2(Z[:sp], S[:sp], Z[sp:], S[sp:]), 4),
        "idm_probe_r2": round(ridge_r2(PZ[:psp], A[:psp], PZ[psp:], A[psp:]), 4),
        "drift_leak_r2": round(ridge_r2(Z[:sp], D[:sp], Z[sp:], D[sp:]), 4),
        "distractor_leak_r2": round(ridge_r2(Z[:sp], N[:sp], Z[sp:], N[sp:]), 4),
        "rollout_mse_h10": round(float(np.mean(rollout_mses)), 5),
    }


def train_pixel_arm(method: str, seed: int, train_ds, test_ds, oracle: dict, cfg: dict, device):
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

    D = cfg["latent_dim"]
    m_proj = min(cfg["proj_m"], D)
    encoder = PatchViTEncoder(img_size=32, patch_size=4, embed_dim=96, latent_dim=D).to(device)
    predictor = ActionPredictor(D, 2, cfg["hidden_dim"]).to(device)
    idm_head = IDMHead(D, 2, 64).to(device)
    proj_mats = make_orthonormal_projections(8, D, m_proj, device)

    params = list(encoder.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

    total_epochs = cfg["pixel_epochs"]
    stoploss_epoch = max(1, int(0.20 * total_epochs))
    init_loss = None
    stoploss_reason = ""

    for ep in range(total_epochs):
        encoder.train(); predictor.train(); idm_head.train()
        last_z, last_loss = None, 0.0
        for batch in train_loader:
            frames = batch["frames"].to(device)
            actions = batch["actions"].to(device)
            B, Tp1, C, H, W = frames.shape
            z_all = encoder(frames.reshape(-1, C, H, W)).reshape(B, Tp1, D)
            z_t = z_all[:, :-1].reshape(-1, D)
            z_next_live = z_all[:, 1:].reshape(-1, D)
            a_t = actions.reshape(-1, 2)

            pred_1step = F.mse_loss(predictor(z_t, a_t), z_next_live.detach())
            idm_loss = cfg["lambda_idm"] * F.mse_loss(idm_head(z_t, z_next_live), a_t)
            eng_loss = cfg["lambda_energy"] * energy_anchor_loss(z_t)

            if method == "v5_ctrl":
                reg = cfg["lambda_sub"] * sub_jepa_gauss_loss(z_t, proj_mats)
                loss = pred_1step + reg + idm_loss + eng_loss
            elif method == "lejepa_sigreg":
                reg = cfg["lambda_sigreg"] * lejepa_sigreg_loss(z_t, num_slices=256)
                loss = pred_1step + reg + idm_loss + eng_loss
            elif method == "v6_detached_unroll":
                reg = cfg["lambda_sub"] * sub_jepa_gauss_loss(z_t, proj_mats)
                roll_loss = cfg["lambda_unroll"] * detached_unrolled_rollout_loss(
                    predictor, z_all, actions, horizon=cfg["unroll_horizon"]
                )
                loss = pred_1step + roll_loss + reg + idm_loss + eng_loss
            else:
                raise ValueError(f"Unknown method: {method}")

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

            last_loss = float(loss.item())
            last_z = z_t
            if init_loss is None:
                init_loss = last_loss

        if ep + 1 == stoploss_epoch:
            reason = check_stoploss(last_loss, init_loss, last_z)
            if reason is not None:
                stoploss_reason = reason
                break

    metrics = evaluate_pixel_model(encoder, predictor, test_loader, device, horizon=10)
    passed = (
        stoploss_reason == ""
        and 4.0 <= metrics["backbone_rankme"] <= 18.0
        and metrics["state_probe_r2"] >= 0.85
        and metrics["idm_probe_r2"] >= 0.65
        and metrics["distractor_leak_r2"] <= 0.10
        and metrics["rollout_mse_h10"] <= 0.15
    )
    metrics.update({
        "suite": "pixel_patch_vit",
        "method": method,
        "seed": seed,
        "oracle_state_r2": oracle["oracle_state_r2"],
        "oracle_idm_r2": oracle["oracle_idm_r2"],
        "stoploss_triggered": stoploss_reason,
        "passed_all_gates": passed,
    })
    return metrics


def main():
    cfg = {
        "methods": ["v5_ctrl", "lejepa_sigreg", "v6_detached_unroll"],
        "seeds": [0, 1, 2],
        "train_episodes": 240,
        "test_episodes": 80,
        "episode_len": 40,
        "obs_dim": 32,
        "hidden_dim": 128,
        "latent_dim": 16,
        "proj_m": 4,
        "batch_size": 32,
        "epochs": 60,
        "pixel_epochs": 25,
        "lr": 0.001,
        "lambda_sub": 0.10,
        "lambda_sigreg": 0.50,
        "lambda_idm": 0.50,
        "lambda_energy": 0.05,
        "unroll_horizon": 4,
        "lambda_unroll": 0.75,
    }
    os.makedirs("results_v6", exist_ok=True)
    with open("configs/v6_local_stress.json", "w") as f:
        json.dump(cfg, f, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running JEPA v6 local RTX 5070 Ti baseline + pixel-patch stress check on device={device}")

    rows = []

    # 1. Locked vector_default & vector_impulse verification + SIGReg + Detached Unroll
    for regime, dt, a_scale in [("default", 0.15, 1.0), ("impulse", 0.45, 1.4)]:
        print(f"\n=== SUITE: vector_{regime} (dt={dt}, action_scale={a_scale}) ===")
        for seed in cfg["seeds"]:
            train_ds, test_ds = make_shared_world_splits(
                train_episodes=cfg["train_episodes"],
                test_episodes=cfg["test_episodes"],
                episode_len=cfg["episode_len"],
                obs_dim=cfg["obs_dim"],
                dt=dt,
                action_scale=a_scale,
                seed=seed,
            )
            oracle = compute_raw_obs_oracle(train_ds, test_ds)
            for method in cfg["methods"]:
                res = train_vector_arm(method, seed, regime, train_ds, test_ds, oracle, cfg, device)
                print(res)
                rows.append(res)

    # 2. Local Pixel / Patch ViT Video Stress Check (32x32 RGB 4x4 patch ViT)
    print("\n=== SUITE: pixel_patch_vit (32x32 RGB frames, 4x4 patch ViT, drift + flickering RGB clutter) ===")
    for seed in cfg["seeds"]:
        tr_px, te_px = make_pixel_patch_splits(seed=seed)
        px_oracle = compute_pixel_oracle(tr_px, te_px)
        print(f"Seed {seed} pooled-pixel Ridge oracle: {px_oracle}")
        for method in cfg["methods"]:
            res = train_pixel_arm(method, seed, tr_px, te_px, px_oracle, cfg, device)
            print(res)
            rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv("results_v6/summary_v6.csv", index=False)
    print("\n=== Mean across seeds by (suite, method) ===")
    print(df.groupby(["suite", "method"]).mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
