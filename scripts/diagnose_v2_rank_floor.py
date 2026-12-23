import json
import os
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from synthetic_world_v2 import make_shared_world_splits
from models import MLPEncoder, ActionPredictor, IDMHead
from losses_v2 import idm_supervision_loss, volume_upper_clamp
from metrics_v2 import compute_raw_obs_oracle, evaluate_model
from run_ablation_v2 import set_seed


def rank_floor_only(z: torch.Tensor, target_rank: float = 8.0, var_weight: float = 0.0, eps: float = 1e-6) -> torch.Tensor:
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(zc.shape[0] - 1, 1)
    eye = torch.eye(cov.shape[0], device=z.device, dtype=z.dtype)
    s = torch.linalg.svdvals(cov + eps * eye)
    p = s / (s.sum() + eps)
    entropy = -(p * (p + eps).log()).sum()
    rankme = torch.exp(entropy)
    var_floor = F.relu(0.4 - torch.sqrt(torch.diag(cov) + eps)).mean()
    return F.relu(target_rank - rankme) + var_weight * var_floor


def main():
    with open("configs/v2_ablation.json") as f:
        cfg = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for variant, vw in [("rank_floor_idm_v2_default (var_w=0.5)", 0.5), ("rank_floor_idm_no_var_floor (var_w=0.0)", 0.0)]:
        for seed in cfg["seeds"]:
            train_ds, test_ds = make_shared_world_splits(
                train_episodes=cfg["train_episodes"],
                test_episodes=cfg["test_episodes"],
                episode_len=cfg["episode_len"],
                obs_dim=cfg["obs_dim"],
                seed=seed,
            )
            oracle = compute_raw_obs_oracle(train_ds, test_ds)
            set_seed(seed)
            train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
            test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)

            D = cfg["latent_dim"]
            encoder = MLPEncoder(cfg["obs_dim"], cfg["hidden_dim"], D).to(device)
            predictor = ActionPredictor(D, 2, cfg["hidden_dim"]).to(device)
            idm_head = IDMHead(D, 2, 64).to(device)
            params = list(encoder.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
            opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

            rf_hinge_active, vol_active = [], []
            for _ in range(cfg["epochs"]):
                encoder.train(); predictor.train(); idm_head.train()
                for batch in train_loader:
                    obs = batch["obs"].to(device)
                    actions = batch["actions"].to(device)
                    B, Tp1, O = obs.shape
                    z_all = encoder(obs.reshape(-1, O)).reshape(B, Tp1, D)
                    z_t = z_all[:, :-1].reshape(-1, D)
                    z_next_live = z_all[:, 1:].reshape(-1, D)
                    a_t = actions.reshape(-1, 2)
                    z_hat_next = predictor(z_t, a_t)

                    pred_loss = F.mse_loss(z_hat_next, z_next_live.detach())
                    reg_rf = cfg["lambda_rank"] * rank_floor_only(z_t, target_rank=cfg["target_rank"], var_weight=vw)
                    reg_idm = cfg["lambda_idm"] * idm_supervision_loss(idm_head, z_t, z_next_live, a_t)
                    reg_vol = cfg["lambda_vol"] * volume_upper_clamp(z_t, z_hat_next)
                    loss = pred_loss + reg_rf + reg_idm + reg_vol

                    with torch.no_grad():
                        zc = z_t - z_t.mean(dim=0, keepdim=True)
                        cov = (zc.T @ zc) / max(zc.shape[0] - 1, 1)
                        s = torch.linalg.svdvals(cov + 1e-6 * torch.eye(D, device=device))
                        p = s / (s.sum() + 1e-6)
                        rm = torch.exp(-(p * (p + 1e-6).log()).sum()).item()
                        rf_hinge_active.append(float(rm < cfg["target_rank"]))
                        vol_active.append(float(reg_vol.item() > 0.0))

                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()

            m = evaluate_model(encoder, predictor, test_loader, device, horizon=10)
            passed = (
                5.0 <= m["backbone_rankme"] <= 18.0
                and m["state_probe_r2"] >= 0.92 * oracle["oracle_state_r2"]
                and m["idm_probe_r2"] >= max(oracle["oracle_idm_r2"], 0.25)
                and m["distractor_leak_r2"] <= 0.20
                and m["rollout_mse_h10"] <= 0.20
            )
            m.update({
                "variant": variant,
                "seed": seed,
                "rf_hinge_active_frac": round(float(sum(rf_hinge_active) / len(rf_hinge_active)), 4),
                "vol_active_frac": round(float(sum(vol_active) / len(vol_active)), 4),
                "passed_all_gates": passed,
            })
            rows.append(m)

    df = pd.DataFrame(rows)
    df.to_csv("results_v2/diag_rank_floor_var_ablation.csv", index=False)
    print(df[["variant", "seed", "backbone_rankme", "state_probe_r2", "idm_probe_r2", "distractor_leak_r2", "rollout_mse_h10", "rf_hinge_active_frac", "vol_active_frac", "passed_all_gates"]].to_string(index=False))
    print("\nMean by variant:")
    print(df.groupby("variant").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
