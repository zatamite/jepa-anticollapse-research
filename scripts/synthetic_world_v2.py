import numpy as np
import torch
from torch.utils.data import Dataset


class SharedWorldPhysicsDataset(Dataset):
    """
    Hostile 2D damped particle world with:
      - True causal state s_t = [x, y, vx, vy] (4D)
      - Action a_t = [fx, fy] (2D)
      - Slow predictable drift d_t (4D) -> tests slow-feature shortcuts
      - High-variance unpredictable noise n_t (8D) -> tests noise-dimension waste
    Crucial v2 fix: (W1, W2) observation matrices are passed in so train and test
    splits share the EXACT same observation gauge.
    """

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
    seed: int = 0,
):
    rng = np.random.default_rng(seed)
    total_episodes = train_episodes + test_episodes

    # ONE shared nonlinear observation projection per seed
    W1 = rng.normal(0, 1 / np.sqrt(16), size=(16, 48))
    W2 = rng.normal(0, 1 / np.sqrt(48), size=(48, obs_dim))

    def observe(raw16):
        return (np.tanh(raw16 @ W1) @ W2).astype(np.float32)

    states, actions, drifts, noises, obs = [], [], [], [], []
    freq = np.array([0.05, 0.08, 0.11, 0.13])

    for _ in range(total_episodes):
        s = np.zeros((episode_len + 1, 4), dtype=np.float32)
        a = rng.uniform(-1.0, 1.0, size=(episode_len, 2)).astype(np.float32)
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

    obs = np.stack(obs)
    actions = np.stack(actions)
    states = np.stack(states)
    drifts = np.stack(drifts)
    noises = np.stack(noises)

    perm = rng.permutation(total_episodes)
    tr_idx, te_idx = perm[:train_episodes], perm[train_episodes:]

    train_ds = SharedWorldPhysicsDataset(
        obs[tr_idx], actions[tr_idx], states[tr_idx], drifts[tr_idx], noises[tr_idx]
    )
    test_ds = SharedWorldPhysicsDataset(
        obs[te_idx], actions[te_idx], states[te_idx], drifts[te_idx], noises[te_idx]
    )
    return train_ds, test_ds
