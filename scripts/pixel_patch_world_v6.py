import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset


class PixelPatchPhysicsDataset(Dataset):
    """
    64x64 RGB Video / 3D-Patch Hostile Physics Stress-Check World:
      - Controllable agent: glowing cyan-gold 2D damped spring-particle at (x, y) with velocity (vx, vy)
      - Predictable slow drift (4D): smoothly drifting sinusoidal background stripe/color field
      - Unpredictable visual distractor noise (8D -> 4 flickering high-contrast RGB clutter tiles)
    Tests whether anti-collapse objectives survive real spatial/patch encoding without collapsing
    onto slow background drift or obsessing over high-variance pixel clutter.
    """

    def __init__(self, frames, actions, states, drifts, noises):
        super().__init__()
        self.frames = frames    # (E, T+1, 3, 32, 32) float32 in [0, 1]
        self.actions = actions  # (E, T, 2)
        self.states = states    # (E, T+1, 4)
        self.drifts = drifts    # (E, T+1, 4)
        self.noises = noises    # (E, T+1, 8)

    def __len__(self):
        return self.frames.shape[0]

    def __getitem__(self, idx):
        return {
            "frames": torch.from_numpy(self.frames[idx]),
            "actions": torch.from_numpy(self.actions[idx]),
            "states": torch.from_numpy(self.states[idx]),
            "drifts": torch.from_numpy(self.drifts[idx]),
            "noises": torch.from_numpy(self.noises[idx]),
        }


def make_pixel_patch_splits(
    train_episodes: int = 180,
    test_episodes: int = 60,
    episode_len: int = 24,
    img_size: int = 32,
    damping: float = 0.12,
    dt: float = 0.25,
    action_scale: float = 1.2,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    total = train_episodes + test_episodes
    grid = np.linspace(-2.5, 2.5, img_size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")  # (H, W)

    # Fixed 4 corner distractor patch masks (high-variance flickering RGB clutter)
    p = img_size // 4
    patch_coords = [(0, 0), (0, img_size - p), (img_size - p, 0), (img_size - p, img_size - p)]

    frames_list, actions_list, states_list, drifts_list, noises_list = [], [], [], [], []
    freq = np.array([0.08, 0.12, 0.16, 0.20], dtype=np.float32)

    for _ in range(total):
        s = np.zeros((episode_len + 1, 4), dtype=np.float32)
        a = (rng.uniform(-1.0, 1.0, size=(episode_len, 2)) * action_scale).astype(np.float32)
        s[0, :2] = rng.uniform(-1.2, 1.2, size=2)
        s[0, 2:] = rng.uniform(-0.5, 0.5, size=2)

        phase = rng.uniform(0, 2 * np.pi, size=4).astype(np.float32)
        d = np.zeros((episode_len + 1, 4), dtype=np.float32)
        n = rng.normal(0, 1.0, size=(episode_len + 1, 8)).astype(np.float32)

        for t in range(episode_len):
            x, y, vx, vy = s[t]
            fx, fy = a[t]
            ax = fx - damping * vx - 0.3 * x
            ay = fy - damping * vy - 0.3 * y
            s[t + 1, 2] = vx + dt * ax
            s[t + 1, 3] = vy + dt * ay
            s[t + 1, 0] = np.clip(x + dt * s[t + 1, 2], -2.2, 2.2)
            s[t + 1, 1] = np.clip(y + dt * s[t + 1, 3], -2.2, 2.2)

        ep_frames = np.zeros((episode_len + 1, 3, img_size, img_size), dtype=np.float32)
        for t in range(episode_len + 1):
            d[t] = np.sin(phase + freq * t)
            # 1) Predictable drifting RGB background wave driven by d[t]
            bg_r = 0.25 + 0.15 * np.sin(1.2 * xx + 2.0 * d[t, 0]) * (0.5 + 0.5 * d[t, 1])
            bg_g = 0.25 + 0.15 * np.cos(1.2 * yy + 2.0 * d[t, 2])
            bg_b = 0.25 + 0.15 * np.sin(0.9 * (xx + yy) + 2.0 * d[t, 3])
            frame = np.stack([bg_r, bg_g, bg_b], axis=0)

            # 2) High-variance stochastic RGB distractor clutter tiles driven by n[t]
            n_clip = np.clip(0.5 + 0.35 * n[t], 0.0, 1.0)
            for idx, (r0, c0) in enumerate(patch_coords):
                frame[0, r0:r0 + p, c0:c0 + p] = n_clip[2 * idx]
                frame[1, r0:r0 + p, c0:c0 + p] = n_clip[2 * idx + 1]
                frame[2, r0:r0 + p, c0:c0 + p] = 0.5 * (n_clip[2 * idx] + n_clip[2 * idx + 1])

            # 3) Controllable agent: crisp Gaussian blob at (x, y) + velocity-encoded directional tail
            x, y, vx, vy = s[t]
            dist2 = (xx - x) ** 2 + (yy - y) ** 2
            blob = np.exp(-dist2 / (2.0 * 0.22 ** 2))
            # Subtle motion-blur ghost at previous sub-step so single-frame velocity is visually observable
            tx, ty = x - 0.18 * vx, y - 0.18 * vy
            tail = 0.55 * np.exp(-((xx - tx) ** 2 + (yy - ty) ** 2) / (2.0 * 0.18 ** 2))
            frame[0] = np.clip(frame[0] + 0.85 * blob + 0.45 * tail, 0.0, 1.0)
            frame[1] = np.clip(frame[1] + 0.90 * blob + 0.15 * tail, 0.0, 1.0)
            frame[2] = np.clip(frame[2] + 0.20 * blob + 0.80 * tail, 0.0, 1.0)
            ep_frames[t] = frame

        frames_list.append(ep_frames)
        actions_list.append(a)
        states_list.append(s)
        drifts_list.append(d)
        noises_list.append(n)

    frames = np.stack(frames_list)
    actions = np.stack(actions_list)
    states = np.stack(states_list)
    drifts = np.stack(drifts_list)
    noises = np.stack(noises_list)

    perm = rng.permutation(total)
    tr, te = perm[:train_episodes], perm[train_episodes:]
    return (
        PixelPatchPhysicsDataset(frames[tr], actions[tr], states[tr], drifts[tr], noises[tr]),
        PixelPatchPhysicsDataset(frames[te], actions[te], states[te], drifts[te], noises[te]),
    )


class PatchViTEncoder(nn.Module):
    """
    Lightweight patchifying ViT-style visual encoder for 32x32 RGB frames:
    4x4 non-overlapping patches -> 64 spatial tokens -> 2-layer Transformer -> mean-pooled D-dim latent.
    """

    def __init__(self, img_size: int = 32, patch_size: int = 4, embed_dim: int = 96, latent_dim: int = 16):
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=embed_dim * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N, 3, H, W]
        tok = self.patch_embed(x).flatten(2).transpose(1, 2)  # [N, P, E]
        tok = tok + self.pos_embed
        tok = self.blocks(tok)
        pooled = self.norm(tok).mean(dim=1)
        return self.head(pooled)
