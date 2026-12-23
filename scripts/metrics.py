import numpy as np
import torch
from sklearn.linear_model import Ridge


@torch.no_grad()
def compute_rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    """Effective rank (Garrido et al., 2023): exp(entropy of normalized singular values)."""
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


@torch.no_grad()
def evaluate_model(encoder, predictor, test_loader, device, horizon: int = 10):
    encoder.eval()
    predictor.eval()

    all_z, all_s, all_d, all_n = [], [], [], []
    all_pair_z, all_a = [], []
    rollout_mses = []

    for batch in test_loader:
        obs = batch["obs"].to(device)         # [B, T+1, O]
        actions = batch["actions"].to(device) # [B, T, A]
        states = batch["states"].numpy()
        drifts = batch["drifts"].numpy()
        noises = batch["noises"].numpy()

        B, Tp1, O = obs.shape
        z = encoder(obs.reshape(-1, O)).reshape(B, Tp1, -1)

        all_z.append(z.cpu().numpy().reshape(-1, z.shape[-1]))
        all_s.append(states.reshape(-1, states.shape[-1]))
        all_d.append(drifts.reshape(-1, drifts.shape[-1]))
        all_n.append(noises.reshape(-1, noises.shape[-1]))

        pair_z = torch.cat([z[:, :-1], z[:, 1:]], dim=-1)
        all_pair_z.append(pair_z.cpu().numpy().reshape(-1, pair_z.shape[-1]))
        all_a.append(actions.cpu().numpy().reshape(-1, actions.shape[-1]))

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

    rankme = compute_rankme(Z)
    dead_dims = int((Z.std(axis=0) < 1e-3).sum())
    state_r2 = ridge_r2(Z[:split], S[:split], Z[split:], S[split:])
    drift_r2 = ridge_r2(Z[:split], D[:split], Z[split:], D[split:])
    noise_r2 = ridge_r2(Z[:split], N[:split], Z[split:], N[split:])
    idm_r2 = ridge_r2(PZ[:psplit], A[:psplit], PZ[psplit:], A[psplit:])

    return {
        "backbone_rankme": round(rankme, 3),
        "dead_dims": dead_dims,
        "state_probe_r2": round(state_r2, 4),
        "drift_leak_r2": round(drift_r2, 4),
        "distractor_leak_r2": round(noise_r2, 4),
        "idm_probe_r2": round(idm_r2, 4),
        "rollout_mse_h10": round(float(np.mean(rollout_mses)), 5),
    }
