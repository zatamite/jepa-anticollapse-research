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


def cross_subspace_ortho_loss(z_ctrl: torch.Tensor, z_bg: torch.Tensor) -> torch.Tensor:
    """
    Penalizes linear cross-correlation between centered z_ctrl and z_bg,
    encouraging predictable uncontrollable drift to live exclusively in z_bg.
    """
    zc = z_ctrl - z_ctrl.mean(dim=0, keepdim=True)
    zb = z_bg - z_bg.mean(dim=0, keepdim=True)
    zc = zc / (zc.std(dim=0, keepdim=True) + 1e-4)
    zb = zb / (zb.std(dim=0, keepdim=True) + 1e-4)
    ccov = (zc.T @ zb) / max(zc.shape[0] - 1, 1)
    return (ccov ** 2).mean()


def idm_supervision_loss(idm_head, z_t, z_next, a_t) -> torch.Tensor:
    return F.mse_loss(idm_head(z_t, z_next), a_t)
