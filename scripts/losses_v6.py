import math
import torch
import torch.nn.functional as F


def sub_jepa_gauss_loss(z: torch.Tensor, proj_mats: torch.Tensor) -> torch.Tensor:
    """v4/v5 locked two-sided subspace Gaussian covariance anchor."""
    total = 0.0
    for k in range(proj_mats.shape[0]):
        u = z @ proj_mats[k]
        u = u - u.mean(dim=0, keepdim=True)
        cov = (u.T @ u) / max(u.shape[0] - 1, 1)
        eye = torch.eye(cov.shape[0], device=z.device, dtype=z.dtype)
        total = total + F.mse_loss(cov, eye)
    return total / proj_mats.shape[0]


def lejepa_sigreg_loss(
    z: torch.Tensor,
    num_slices: int = 256,
    t_max: float = 3.0,
    num_knots: int = 17,
) -> torch.Tensor:
    """
    Sketched Isotropic Gaussian Regularization (SIGReg — LeJEPA, Balestriero & LeCun):
    Epps-Pulley characteristic-function test along M random 1D unit projections,
    matching the projected empirical distribution to N(0, 1) without SVD/inversion.
    """
    B, D = z.shape
    device, dtype = z.device, z.dtype

    # Random unit directions on S^{D-1}
    dirs = torch.randn(D, num_slices, device=device, dtype=dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
    proj = z @ dirs  # [B, M]

    # Symmetric frequency grid t in [-t_max, t_max] with Gaussian weight exp(-t^2 / 2)
    t = torch.linspace(-t_max, t_max, num_knots, device=device, dtype=dtype)  # [K]
    dt = (2.0 * t_max) / max(num_knots - 1, 1)
    weights = torch.exp(-0.5 * (t ** 2)) * dt
    weights[0] *= 0.5
    weights[-1] *= 0.5

    # Empirical characteristic function: E[cos(t*x)] + i E[sin(t*x)]
    # Target N(0,1) CF: exp(-0.5 * t^2) + i * 0
    angles = proj.unsqueeze(-1) * t.view(1, 1, -1)  # [B, M, K]
    ecf_real = torch.cos(angles).mean(dim=0)        # [M, K]
    ecf_imag = torch.sin(angles).mean(dim=0)        # [M, K]
    target_real = torch.exp(-0.5 * (t ** 2)).view(1, -1)  # [1, K]

    diff_sq = (ecf_real - target_real) ** 2 + (ecf_imag ** 2)  # [M, K]
    ep_stat = (diff_sq * weights.view(1, -1)).sum(dim=-1)      # [M]
    return ep_stat.mean()


def energy_anchor_loss(z: torch.Tensor, target_norm: float = 2.0) -> torch.Tensor:
    rms = torch.sqrt((z ** 2).mean(dim=-1) + 1e-6).mean()
    return F.relu(rms - target_norm).pow(2)


def detached_unrolled_rollout_loss(
    predictor,
    z_seq: torch.Tensor,
    actions: torch.Tensor,
    horizon: int = 4,
) -> torch.Tensor:
    """
    Predictor-only multi-step unroll (STRICTLY detached encoder seed z_seq[:, t].detach()):
    Eliminates live encoder backprop through multi-step unrolls that destabilized v5_core
    in the impulse regime while still training the predictor against exposure bias.
    """
    B, Tp1, D = z_seq.shape
    T = Tp1 - 1
    H = min(horizon, T)
    losses = []
    for t in range(0, T - H + 1, H):
        z_curr = z_seq[:, t].detach()
        for h in range(H):
            z_curr = predictor(z_curr, actions[:, t + h])
            losses.append(F.mse_loss(z_curr, z_seq[:, t + h + 1].detach()))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, device=z_seq.device)
