import torch
import torch.nn as nn


class MLPEncoder(nn.Module):
    def __init__(self, obs_dim: int = 32, hidden_dim: int = 128, latent_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, x):
        return self.net(x)


class ActionPredictor(nn.Module):
    def __init__(self, latent_dim: int = 32, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z, a):
        return z + self.net(torch.cat([z, a], dim=-1))


class CounterfactualPredictor(nn.Module):
    """Separates zero-action baseline drift B(z) from intervention delta P(z, a) - P(z, 0)."""
    def __init__(self, latent_dim: int = 32, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.base = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.delta = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z, a):
        zero_a = torch.zeros_like(a)
        dz_a = self.delta(torch.cat([z, a], dim=-1))
        dz_0 = self.delta(torch.cat([z, zero_a], dim=-1))
        return z + self.base(z) + (dz_a - dz_0)


class IDMHead(nn.Module):
    def __init__(self, latent_dim: int = 32, action_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, z_t, z_next):
        return self.net(torch.cat([z_t, z_next], dim=-1))
