import numpy as np
import torch
from torch.utils.data import Dataset


class SharedWorldPhysicsDataset(Dataset):
    def __init__(self, obs, actions, states, drifts, noises):
        super().__init__()
        self.obs = obs
        self.actions = actions
        self.states = states
        self.drifts = drifts
        self.noises = noises

    def __len__(self):
        return self.obs.shape[0]

    def __getitem__(self, idx):
        return {
            "obs": torch.from_numpy(self.obs[idx]),
            "actions": torch.from_numpy(self.actions[idx]),
            "states": torch.from_numpy(self.states[idx]),
            "drifts": torch.from_numpy(self.drifts[idx]),
            "noises": torch.from_numpy(self.noises[idx]),
        }


def make_shared_world_splits(
    train_episodes: int = 240,
    test_episodes: int = 80,
    episode_len: int = 40,
    obs_dim: int = 32,
    damping: float = 0.12,
    dt: float = 0.15,
    action_scale: float = 1.0,
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    total_episodes = train_episodes + test_episodes
    W1 = rng.normal(0, 1 / np.sqrt(16), size=(16, 48))
    W2 = rng.normal(0, 1 / np.sqrt(48), size=(48, obs_dim))

    def observe(raw16):
        return (np.tanh(raw16 @ W1) @ W2).astype(np.float32)

    states, actions, drifts, noises, obs = [], [], [], [], []
    freq = np.array([0.05, 0.08, 0.11, 0.13])

    for _ in range(total_episodes):
        s = np.zeros((episode_len + 1, 4), dtype=np.float32)
        a = (rng.uniform(-1.0, 1.0, size=(episode_len, 2)) * action_scale).astype(np.float32)
        s[0, :2] = rng.uniform(-1.0, 1.0, size=2)
        s[0, 2:] = rng.uniform(-0.5, 0.5, size=2)

        phase = rng.uniform(0, 2 * np.pi, size=4)
        d = np.zeros((episode_len + 1, 4), dtype=np.float32)
        n = rng.normal(0, 1.0, size=(episode_len + 1, 8)).astype(np.float32)

        for t in range(episode_len):
            x, y, vx, vy = s[t]
            fx, fy = a[t]
            ax = fx - damping * vx - 0.3 * x
            ay = fy - damping * vy - 0.3 * y
            s[t + 1, 2] = vx + dt * ax
            s[t + 1, 3] = vy + dt * ay
            s[t + 1, 0] = x + dt * s[t + 1, 2]
            s[t + 1, 1] = y + dt * s[t + 1, 3]

        for t in range(episode_len + 1):
            d[t] = np.sin(phase + freq * t)

        raw = np.concatenate([s, d, n], axis=-1)
        obs.append(observe(raw))
        states.append(s)
        actions.append(a)
        drifts.append(d)
        noises.append(n)

    obs, actions, states, drifts, noises = map(np.stack, (obs, actions, states, drifts, noises))
    perm = rng.permutation(total_episodes)
    tr_idx, te_idx = perm[:train_episodes], perm[train_episodes:]
    return (
        SharedWorldPhysicsDataset(obs[tr_idx], actions[tr_idx], states[tr_idx], drifts[tr_idx], noises[tr_idx]),
        SharedWorldPhysicsDataset(obs[te_idx], actions[te_idx], states[te_idx], drifts[te_idx], noises[te_idx]),
    )
