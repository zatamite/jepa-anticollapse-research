import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from synthetic_world_v2 import make_shared_world_splits
from models_v3 import MLPEncoder, ActionPredictor, AutonomousPredictor, IDMHead
from losses_v3 import sub_jepa_gauss_loss, cross_subspace_ortho_loss, idm_supervision_loss
from metrics_v3 import compute_raw_obs_oracle, compute_rankme, ridge_r2
from run_ablation_v3 import set_seed, make_orthonormal_projections


@torch.no_grad()
def eval_both_subspaces(encoder, ctrl_pred, test_loader, device, ctrl_dim: int, horizon: int = 10):
    encoder.eval()
    ctrl_pred.eval()
    all_zc, all_zb, all_s, all_d, all_n, all_pzc, all_a = [], [], [], [], [], [], []
    rollout_mses = []
    for batch in test_loader:
        obs = batch["obs"].to(device)
        actions = batch["actions"].to(device)
        B, Tp1, O = obs.shape
        z = encoder(obs.reshape(-1, O)).reshape(B, Tp1, -1)
        z_ctrl = z[..., :ctrl_dim]
        z_bg = z[..., ctrl_dim:]
        all_zc.append(z_ctrl.cpu().numpy().reshape(-1, z_ctrl.shape[-1]))
        all_zb.append(z_bg.cpu().numpy().reshape(-1, z_bg.shape[-1]))
        all_s.append(batch["states"].numpy().reshape(-1, 4))
        all_d.append(batch["drifts"].numpy().reshape(-1, 4))
        all_n.append(batch["noises"].numpy().reshape(-1, 8))
        pzc = torch.cat([z_ctrl[:, :-1], z_ctrl[:, 1:]], dim=-1)
        all_pzc.append(pzc.cpu().numpy().reshape(-1, pzc.shape[-1]))
        all_a.append(actions.cpu().numpy().reshape(-1, 2))

        z_roll = z_ctrl[:, 0]
        errs = []
        for h in range(min(horizon, actions.shape[1])):
            z_roll = ctrl_pred(z_roll, actions[:, h])
            errs.append(((z_roll - z_ctrl[:, h + 1]) ** 2).mean().item())
        rollout_mses.append(float(np.mean(errs)))

    ZC = np.concatenate(all_zc, axis=0)
    ZB = np.concatenate(all_zb, axis=0)
    S = np.concatenate(all_s, axis=0)
    D = np.concatenate(all_d, axis=0)
    N = np.concatenate(all_n, axis=0)
    PZC = np.concatenate(all_pzc, axis=0)
    A = np.concatenate(all_a, axis=0)
    sp = int(0.7 * len(ZC))
    psp = int(0.7 * len(PZC))

    return {
        "ctrl_rankme": round(compute_rankme(ZC), 3),
        "bg_rankme": round(compute_rankme(ZB), 3),
        "ctrl_state_r2": round(ridge_r2(ZC[:sp], S[:sp], ZC[sp:], S[sp:]), 4),
        "bg_state_r2": round(ridge_r2(ZB[:sp], S[:sp], ZB[sp:], S[sp:]), 4),
        "ctrl_idm_r2": round(ridge_r2(PZC[:psp], A[:psp], PZC[psp:], A[psp:]), 4),
        "ctrl_drift_leak_r2": round(ridge_r2(ZC[:sp], D[:sp], ZC[sp:], D[sp:]), 4),
        "bg_drift_r2": round(ridge_r2(ZB[:sp], D[:sp], ZB[sp:], D[sp:]), 4),
        "ctrl_distractor_leak_r2": round(ridge_r2(ZC[:sp], N[:sp], ZC[sp:], N[sp:]), 4),
        "bg_distractor_r2": round(ridge_r2(ZB[:sp], N[:sp], ZB[sp:], N[sp:]), 4),
        "ctrl_rollout_mse_h10": round(float(np.mean(rollout_mses)), 5),
    }


def run_variant(variant: str, seed: int, train_ds, test_ds, oracle: dict, cfg: dict, device):
    set_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=cfg["batch_size"], shuffle=False)

    D = cfg["latent_dim"]
    Dc = 8 if variant == "asym_ortho_dc8_m4" else cfg["ctrl_dim"]
    Db = D - Dc
    mc = 4 if "m4" in variant else 6

    encoder = MLPEncoder(cfg["obs_dim"], cfg["hidden_dim"], D).to(device)
    ctrl_pred = ActionPredictor(Dc, 2, cfg["hidden_dim"]).to(device)
    bg_pred = AutonomousPredictor(Db, 96).to(device)
    idm_head = IDMHead(Dc, 2, 64).to(device)
    params = list(encoder.parameters()) + list(ctrl_pred.parameters()) + list(bg_pred.parameters()) + list(idm_head.parameters())

    proj_c = make_orthonormal_projections(6, Dc, mc, device)
    proj_b = make_orthonormal_projections(6, Db, min(6, Db), device)
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

    for _ in range(cfg["epochs"]):
        encoder.train(); ctrl_pred.train(); bg_pred.train(); idm_head.train()
        for batch in train_loader:
            obs = batch["obs"].to(device)
            actions = batch["actions"].to(device)
            B, Tp1, O = obs.shape
            z_all = encoder(obs.reshape(-1, O)).reshape(B, Tp1, D)
            a_t = actions.reshape(-1, 2)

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

            if variant == "sym_ortho_v3":
                loss = loss + cfg["lambda_ortho"] * cross_subspace_ortho_loss(zc_t, zb_t)
            elif variant.startswith("asym_ortho"):
                # Asymmetric: detach z_bg so z_bg freely absorbs autonomous drift while z_ctrl is pushed orthogonal to it
                loss = loss + cfg["lambda_ortho"] * cross_subspace_ortho_loss(zc_t, zb_t.detach())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()

    m = eval_both_subspaces(encoder, ctrl_pred, test_loader, device, Dc, horizon=10)
    passed = (
        3.5 <= m["ctrl_rankme"] <= 12.0
        and m["ctrl_state_r2"] >= 0.90 * oracle["oracle_state_r2"]
        and m["ctrl_idm_r2"] >= max(oracle["oracle_idm_r2"], 0.25)
        and m["ctrl_distractor_leak_r2"] <= 0.18
        and m["ctrl_drift_leak_r2"] <= 0.45
        and m["ctrl_rollout_mse_h10"] <= 0.20
    )
    m.update({"variant": variant, "seed": seed, "passed_v3_gates": passed})
    return m


def main():
    with open("configs/v3_ablation.json") as f:
        cfg = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    variants = ["sym_ortho_v3", "asym_ortho_dc16_m6", "asym_ortho_dc16_m4", "asym_ortho_dc8_m4"]
    rows = []
    for seed in cfg["seeds"]:
        train_ds, test_ds = make_shared_world_splits(
            train_episodes=cfg["train_episodes"],
            test_episodes=cfg["test_episodes"],
            episode_len=cfg["episode_len"],
            obs_dim=cfg["obs_dim"],
            seed=seed,
        )
        oracle = compute_raw_obs_oracle(train_ds, test_ds)
        for v in variants:
            rows.append(run_variant(v, seed, train_ds, test_ds, oracle, cfg, device))

    df = pd.DataFrame(rows)
    df.to_csv("results_v3/diag_v3_symmetry_ablation.csv", index=False)
    cols = ["variant", "seed", "ctrl_rankme", "ctrl_state_r2", "bg_state_r2", "ctrl_idm_r2", "ctrl_drift_leak_r2", "bg_drift_r2", "ctrl_distractor_leak_r2", "ctrl_rollout_mse_h10", "passed_v3_gates"]
    print(df[cols].to_string(index=False))
    print("\nMean by variant:")
    print(df.groupby("variant").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
