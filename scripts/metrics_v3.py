import numpy as np
import torch
from sklearn.linear_model import Ridge


@torch.no_grad()
def compute_rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    zc = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))


@torch.no_grad()
def ridge_r2(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> float:
    reg = Ridge(alpha=1.0)
    reg.fit(X_train, y_train)
    return float(reg.score(X_test, y_test))


def compute_raw_obs_oracle(train_ds, test_ds):
    O_tr = train_ds.obs.reshape(-1, train_ds.obs.shape[-1])
    O_te = test_ds.obs.reshape(-1, test_ds.obs.shape[-1])
    S_tr, S_te = train_ds.states.reshape(-1, 4), test_ds.states.reshape(-1, 4)
    PO_tr = np.concatenate([train_ds.obs[:, :-1], train_ds.obs[:, 1:]], axis=-1).reshape(-1, 2 * train_ds.obs.shape[-1])
    PO_te = np.concatenate([test_ds.obs[:, :-1], test_ds.obs[:, 1:]], axis=-1).reshape(-1, 2 * test_ds.obs.shape[-1])
    A_tr, A_te = train_ds.actions.reshape(-1, 2), test_ds.actions.reshape(-1, 2)
    return {
        "oracle_state_r2": round(ridge_r2(O_tr, S_tr, O_te, S_te), 4),
        "oracle_idm_r2": round(ridge_r2(PO_tr, A_tr, PO_te, A_te), 4),
    }


@torch.no_grad()
def evaluate_factored(encoder, ctrl_pred, test_loader, device, ctrl_dim: int, unfactored: bool = False, horizon: int = 10):
    encoder.eval()
    ctrl_pred.eval()

    all_zc, all_zb, all_s, all_d, all_n, all_pzc, all_a = [], [], [], [], [], [], []
    rollout_mses = []

    for batch in test_loader:
        obs = batch["obs"].to(device)
        actions = batch["actions"].to(device)
        B, Tp1, O = obs.shape
        z = encoder(obs.reshape(-1, O)).reshape(B, Tp1, -1)

        if unfactored:
            z_ctrl = z
            z_bg = z
        else:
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
        "ctrl_state_r2": round(ridge_r2(ZC[:sp], S[:sp], ZC[sp:], S[sp:]), 4),
        "ctrl_idm_r2": round(ridge_r2(PZC[:psp], A[:psp], PZC[psp:], A[psp:]), 4),
        "ctrl_drift_leak_r2": round(ridge_r2(ZC[:sp], D[:sp], ZC[sp:], D[sp:]), 4),
        "bg_drift_r2": round(ridge_r2(ZB[:sp], D[:sp], ZB[sp:], D[sp:]), 4),
        "ctrl_distractor_leak_r2": round(ridge_r2(ZC[:sp], N[:sp], ZC[sp:], N[sp:]), 4),
        "ctrl_rollout_mse_h10": round(float(np.mean(rollout_mses)), 5),
    }
