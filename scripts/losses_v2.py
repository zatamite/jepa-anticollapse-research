import torch
import torch.nn.functional as F


def vicreg_loss(z: torch.Tensor, var_weight: float = 1.0, cov_weight: float = 0.04):
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(1.0 - std))
    cov = (z.T @ z) / max(z.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / z.shape[1]
    return var_weight * var_loss + cov_weight * cov_loss


def sub_jepa_gauss_loss(z: torch.Tensor, proj_mats: torch.Tensor) -> torch.Tensor:
    """Subspace Gaussian regularization over frozen row-orthonormal projections."""
    total = 0.0
    for k in range(proj_mats.shape[0]):
        u = z @ proj_mats[k]
        u = u - u.mean(dim=0, keepdim=True)
        cov = (u.T @ u) / max(u.shape[0] - 1, 1)
        eye = torch.eye(cov.shape[0], device=z.device, dtype=z.dtype)
        total = total + F.mse_loss(cov, eye)
    return total / proj_mats.shape[0]


def rank_floor_hinge(z: torch.Tensor, target_rank: float = 8.0, eps: float = 1e-6) -> torch.Tensor:
    """
    Capped-rank anti-collapse objective:
    Stops pushing spectral entropy once effective rank (RankMe) reaches target_rank,
    avoiding v1's full-ambient noise inflation.
    """
    zc = z - z.mean(dim=0, keepdim=True)
    cov = (zc.T @ zc) / max(zc.shape[0] - 1, 1)
    eye = torch.eye(cov.shape[0], device=z.device, dtype=z.dtype)
    s = torch.linalg.svdvals(cov + eps * eye)
    p = s / (s.sum() + eps)
    entropy = -(p * (p + eps).log()).sum()
    rankme = torch.exp(entropy)
    var_floor = F.relu(0.4 - torch.sqrt(torch.diag(cov) + eps)).mean()
    return F.relu(target_rank - rankme) + 0.5 * var_floor


def idm_supervision_loss(idm_head, z_t, z_next, a_t) -> torch.Tensor:
    """Explicit inverse-dynamics supervision replacing the gamed Jacobian hinge."""
    a_pred = idm_head(z_t, z_next)
    return F.mse_loss(a_pred, a_t)


def volume_upper_clamp(z_t, z_hat_next, max_ratio: float = 2.0) -> torch.Tensor:
    """One-sided explosion guard (safe for damped/dissipative physics)."""
    step_norm = (z_hat_next - z_t).norm(dim=-1)
    ref_norm = z_t.norm(dim=-1).detach() + 0.5
    return F.relu(step_norm - max_ratio * ref_norm).pow(2).mean()
