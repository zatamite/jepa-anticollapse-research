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


def isolated_idm_loss(idm_head, z_t, z_next, a_t, enc_scale: float = 0.15) -> torch.Tensor:
    """
    Scales encoder gradients from IDMHead so actions still shape z_t/z_next,
    but cannot violently invert tanh to pull in 8D distractor noise.
    """
    zt_mix = enc_scale * z_t + (1.0 - enc_scale) * z_t.detach()
    zn_mix = enc_scale * z_next + (1.0 - enc_scale) * z_next.detach()
    return F.mse_loss(idm_head(zt_mix, zn_mix), a_t)


def energy_anchor_loss(z: torch.Tensor, target_norm: float = 2.0) -> torch.Tensor:
    rms = torch.sqrt((z ** 2).mean(dim=-1) + 1e-6).mean()
    return F.relu(rms - target_norm).pow(2)
