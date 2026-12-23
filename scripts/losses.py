import torch
import torch.nn.functional as F


def vicreg_loss(z: torch.Tensor, sim_weight: float = 0.0, var_weight: float = 1.0, cov_weight: float = 0.04):
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = torch.mean(F.relu(1.0 - std))
    cov = (z.T @ z) / max(z.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / z.shape[1]
    return var_weight * var_loss + cov_weight * cov_loss


def sacreg_backbone_loss(h: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Spectral Anti-Collapse Regularizer applied directly to backbone features h."""
    h_c = h - h.mean(dim=0, keepdim=True)
    cov = (h_c.T @ h_c) / max(h_c.shape[0] - 1, 1)
    eye = torch.eye(cov.shape[0], device=h.device, dtype=h.dtype)
    # Log-det barrier + mild Frobenius norm anchor prevents singular-value cliffing
    s = torch.linalg.svdvals(cov + eps * eye)
    p = s / (s.sum() + eps)
    neg_entropy = (p * (p + eps).log()).sum()
    var_floor = F.relu(0.5 - torch.sqrt(torch.diag(cov) + eps)).mean()
    return neg_entropy + 2.0 * var_floor


def sub_jepa_gauss_loss(z: torch.Tensor, proj_mats: torch.Tensor) -> torch.Tensor:
    """
    Subspace Gaussian regularization (inspired by Sub-JEPA, arXiv:2605.09241v1).
    proj_mats: [K, D, m] frozen row-orthonormal random projections.
    """
    total = 0.0
    for k in range(proj_mats.shape[0]):
        u = z @ proj_mats[k]  # [B, m]
        u = u - u.mean(dim=0, keepdim=True)
        cov = (u.T @ u) / max(u.shape[0] - 1, 1)
        eye = torch.eye(cov.shape[0], device=z.device, dtype=z.dtype)
        # Moment matching to isotropic Gaussian in subspace
        total = total + F.mse_loss(cov, eye)
    return total / proj_mats.shape[0]


def action_jacobian_hinge(predictor, z_t, a_t, z_hat_next, margin: float = 0.08, delta: float = 0.05):
    """Penalizes action-blind predictor transitions via finite-difference Jacobian probe."""
    noise = torch.randn_like(a_t)
    noise = noise / (noise.norm(dim=-1, keepdim=True) + 1e-8) * delta
    z_pert = predictor(z_t, a_t + noise)
    ratio = (z_pert - z_hat_next).norm(dim=-1) / (delta + 1e-8)
    return F.relu(margin - ratio).mean()


def volume_bounded_clamp(z_t, z_hat_next, max_ratio: float = 2.0):
    """Soft upper clamp on step expansion to prevent exploding multi-step rollouts."""
    step_norm = (z_hat_next - z_t).norm(dim=-1)
    ref_norm = z_t.norm(dim=-1).detach() + 0.5
    return F.relu(step_norm - max_ratio * ref_norm).pow(2).mean()
