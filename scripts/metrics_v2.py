import numpy as np
import torch
from sklearn.linear_model import Ridge


@torch.no_grad()
def compute_rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    zc = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    entropy = -np.sum(p * np.log(p + eps))
    return float(np.exp(entropy))


@torch.no_grad()
def ridge_r2(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> float:
    reg = Ridge(alpha=1.0)
    reg.fit(X_train, y_train)
    return float(reg.score(X_test, y_test))


def compute_raw_obs_oracle(train_ds, test_ds):
    O_tr = train_ds.obs.reshape(-1, train_ds.obs.shape[-1])
    O_te = test_ds.obs.reshape(-1, test_ds.obs.shape[-1])
    S_tr = train_ds.states.reshape(-1, 4)
    S_te = test_ds.states.reshape(-1, 4)
    PO_tr = np.concatenate([train_ds.obs[:, :-1], train_ds.obs[:, 1:]], axis=-1).reshape(-1, 2 * train_ds.obs.shape[-1])
    PO_te = np.concatenate([test_ds.obs[:, :-1], test_ds.obs[:, 1:]], axis=-1).reshape(-1, 2 * test_ds.obs.shape[-1])
    A_tr = train_ds.actions.reshape(-1, 2)
    A_te = test_ds.actions.reshape(-1, 2)
    return {
        "oracle_state_r2": round(ridge_r2(O_tr, S_tr, O_te, S_te), 4),
        "oracle_idm_r2": round(ridge_r2(PO_tr, A_tr, PO_te, A_te), 4),
    }


@torch.no_grad()
def evaluate_model(encoder, predictor, test_loader, device, horizon: int = 10):
    encoder.eval()
    predictor.eval()

    all_z, all_s, all_d, all_n = [], [], [], []
    all_pair_z, all_a = [], []
    rollout_mses, jac_ratios = [], []

    for batch in test_loader:
        obs = batch["obs"].to(device)
        actions = batch["actions"].to(device)
        B, Tp1, O = obs.shape

        z = encoder(obs.reshape(-1, O)).reshape(B, Tp1, -1)
        all_z.append(z.cpu().numpy().reshape(-1, z.shape[-1]))
        all_s.append(batch["states"].numpy().reshape(-1, 4))
        all_d.append(batch["drifts"].numpy().reshape(-1, 4))
        all_n.append(batch["noises"].numpy().reshape(-1, 8))

        pair_z = torch.cat([z[:, :-1], z[:, 1:]], dim=-1)
        all_pair_z.append(pair_z.cpu().numpy().reshape(-1, pair_z.shape[-1]))
        all_a.append(actions.cpu().numpy().reshape(-1, 2))

        # Read-only action Jacobian diagnostic (NOT a loss)
        z0 = z[:, :-1].reshape(-1, z.shape[-1])
        a0 = actions.reshape(-1, 2)
        da = torch.randn_like(a0)
        da = da / (da.norm(dim=-1, keepdim=True) + 1e-8) * 0.05
        ratio = (predictor(z0, a0 + da) - predictor(z0, a0)).norm(dim=-1) / 0.05
        jac_ratios.append(ratio.mean().item())

        # H-step latent rollout error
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
    PZ = np.concatenate(all_pair_z, axis=0)
    A = np.concatenate(all_a, axis=0)

    split = int(0.7 * len(Z))
    psplit = int(0.7 * len(PZ))

    return {
        "backbone_rankme": round(compute_rankme(Z), 3),
        "dead_dims": int((Z.std(axis=0) < 1e-3).sum()),
        "state_probe_r2": round(ridge_r2(Z[:split], S[:split], Z[split:], S[split:]), 4),
        "drift_leak_r2": round(ridge_r2(Z[:split], D[:split], Z[split:], D[split:]), 4),
        "distractor_leak_r2": round(ridge_r2(Z[:split], N[:split], Z[split:], N[split:]), 4),
        "idm_probe_r2": round(ridge_r2(PZ[:psplit], A[:psplit], PZ[psplit:], A[psplit:]), 4),
        "rollout_mse_h10": round(float(np.mean(rollout_mses)), 5),
        "action_jac_diag": round(float(np.mean(jac_ratios)), 4),
    }
