import json
import numpy as np
import pandas as pd
import torch
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import Ridge

from synthetic_world import HostilePhysicsDataset
from diagnose_ablation import train_variant, set_seed, check_gates
from models import MLPEncoder, Projector, ActionPredictor
from losses import sacreg_backbone_loss, action_jacobian_hinge, volume_bounded_clamp
from metrics import evaluate_model
from torch.utils.data import DataLoader, Subset
import torch.nn.functional as F


def check_oracle_ceilings():
    print("=== ORACLE CEILINGS (Linear Ridge vs MLP Probe on Raw Obs & True State, Seed 0) ===")
    ds = HostilePhysicsDataset(num_episodes=320, episode_len=40, obs_dim=32, seed=0)
    O = ds.obs[240:].reshape(-1, 32)
    S = ds.states[240:].reshape(-1, 4)
    N = ds.noises[240:].reshape(-1, 8)
    PO = np.concatenate([ds.obs[240:, :-1], ds.obs[240:, 1:]], axis=-1).reshape(-1, 64)
    PS = np.concatenate([ds.states[240:, :-1], ds.states[240:, 1:]], axis=-1).reshape(-1, 8)
    A = ds.actions[240:].reshape(-1, 2)

    split = int(0.7 * len(O))
    psplit = int(0.7 * len(PO))

    r_s_idm = Ridge(alpha=1e-4).fit(PS[:psplit], A[:psplit]).score(PS[psplit:], A[psplit:])
    r_o_state = Ridge(alpha=1.0).fit(O[:split], S[:split]).score(O[split:], S[split:])
    r_o_idm = Ridge(alpha=1.0).fit(PO[:psplit], A[:psplit]).score(PO[psplit:], A[psplit:])

    mlp_o_state = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=300, random_state=0).fit(O[:split], S[:split]).score(O[split:], S[split:])
    mlp_o_idm = MLPRegressor(hidden_layer_sizes=(128, 128), max_iter=300, random_state=0).fit(PO[:psplit], A[:psplit]).score(PO[psplit:], A[psplit:])

    print(f"True State [s_t, s_t+1] -> a_t (Ridge):       {r_s_idm:.4f}")
    print(f"Raw Obs o_t -> s_t (Ridge):                   {r_o_state:.4f}")
    print(f"Raw Obs o_t -> s_t (MLP 128x128):             {mlp_o_state:.4f}")
    print(f"Raw Obs [o_t, o_t+1] -> a_t (Ridge):          {r_o_idm:.4f}")
    print(f"Raw Obs [o_t, o_t+1] -> a_t (MLP 128x128):    {mlp_o_idm:.4f}")


def test_active_jacobian_gaming():
    print("\n=== ACTIVE ACTION-JACOBIAN HINGE TEST (Same-World, 120 epochs, Seed 0,1,2) ===")
    print("Testing whether raising margin above natural ratio (~0.25) helps IDM or causes Jacobian gaming / rollout blowup:")
    with open("configs/default_ablation.json") as f:
        cfg = json.load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = []
    for margin in [0.08, 0.50, 1.00, 2.00]:
        for seed in cfg["seeds"]:
            set_seed(seed)
            full_ds = HostilePhysicsDataset(
                num_episodes=cfg["train_episodes"] + cfg["test_episodes"],
                episode_len=cfg["episode_len"],
                obs_dim=cfg["obs_dim"],
                seed=seed,
            )
            train_loader = DataLoader(Subset(full_ds, range(0, cfg["train_episodes"])), batch_size=cfg["batch_size"], shuffle=True)
            test_loader = DataLoader(Subset(full_ds, range(cfg["train_episodes"], cfg["train_episodes"] + cfg["test_episodes"])), batch_size=cfg["batch_size"], shuffle=False)

            D = cfg["latent_dim"]
            encoder = MLPEncoder(cfg["obs_dim"], cfg["hidden_dim"], D).to(device)
            predictor = ActionPredictor(D, 2, cfg["hidden_dim"]).to(device)
            params = list(encoder.parameters()) + list(predictor.parameters())
            opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=1e-4)

            jac_losses = []
            for epoch in range(120):
                encoder.train(); predictor.train()
                for batch in train_loader:
                    obs = batch["obs"].to(device)
                    actions = batch["actions"].to(device)
                    B, Tp1, O = obs.shape
                    z_all = encoder(obs.reshape(-1, O)).reshape(B, Tp1, D)
                    z_t = z_all[:, :-1].reshape(-1, D)
                    a_t = actions.reshape(-1, 2)
                    z_hat_next = predictor(z_t, a_t)
                    z_tgt = z_all[:, 1:].reshape(-1, D).detach()

                    pred_loss = F.mse_loss(z_hat_next, z_tgt)
                    reg_jac = action_jacobian_hinge(predictor, z_t, a_t, z_hat_next, margin=margin)
                    # Pair with sub_jepa_gauss-style no-noise baseline OR pure stopgrad + jac
                    loss = pred_loss + cfg["lambda_jac"] * reg_jac
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    jac_losses.append(float(reg_jac.item()))

            m = evaluate_model(encoder, predictor, test_loader, device, horizon=10)
            m["margin"] = margin
            m["seed"] = seed
            m["mean_raw_jac_loss"] = round(float(np.mean(jac_losses)), 5)
            rows.append(m)

    df = pd.DataFrame(rows)
    df.to_csv("results/diag_jacobian_margin_sweep.csv", index=False)
    print(df.groupby("margin").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    check_oracle_ceilings()
    test_active_jacobian_gaming()
