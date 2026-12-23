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


class Projector(nn.Module):
    def __init__(self, latent_dim: int = 32, proj_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 2),
            nn.SiLU(),
            nn.Linear(latent_dim * 2, proj_dim),
        )

    def forward(self, z):
        return self.net(z)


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


class IDMHead(nn.Module):
    """Lightweight inverse-dynamics head predicting action a_t from (z_t, z_{t+1})."""
    def __init__(self, latent_dim: int = 32, action_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, z_t, z_next):
        return self.net(torch.cat([z_t, z_next], dim=-1))
