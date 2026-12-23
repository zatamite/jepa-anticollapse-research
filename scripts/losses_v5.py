import torch
import torch.nn.functional as F


def sub_jepa_gauss_loss(z: torch.Tensor, proj_mats: torch.Tensor) -> torch.Tensor:
    total = 0.0
    for k in range(proj_mats.shape[0]):
        u = z @ proj_mats[k]
        u = u - u.mean(dim=0, keepdim=True)
        cov = (u.T @ u) / max(u.shape[0] - 1, 1)
        eye = torch.eye(cov.shape[0], device=z.device, dtype=z.dtype)
        total = total + F.mse_loss(cov, eye)
    return total / proj_mats.shape[0]


def energy_anchor_loss(z: torch.Tensor, target_norm: float = 2.0) -> torch.Tensor:
    rms = torch.sqrt((z ** 2).mean(dim=-1) + 1e-6).mean()
    return F.relu(rms - target_norm).pow(2)


def unrolled_rollout_loss(predictor, z_seq: torch.Tensor, actions: torch.Tensor, horizon: int = 4) -> torch.Tensor:
    """Short unrolled latent rollout loss (no stop-grad along unroll) to reduce exposure bias."""
    B, Tp1, D = z_seq.shape
    T = Tp1 - 1
    H = min(horizon, T)
    losses = []
    for t in range(0, T - H + 1, H):
        z_curr = z_seq[:, t]
        for h in range(H):
            z_curr = predictor(z_curr, actions[:, t + h])
            losses.append(F.mse_loss(z_curr, z_seq[:, t + h + 1].detach()))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=z_seq.device)
