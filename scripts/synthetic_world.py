import numpy as np
import torch
from torch.utils.data import Dataset


class HostilePhysicsDataset(Dataset):
    """
    Controlled 2D damped particle world with:
      - True causal state s_t = [x, y, vx, vy] (4D)
      - Action a_t = [fx, fy] (2D)
      - Slow predictable background drift d_t (4D) -> tests slow-feature shortcut
      - High-variance unpredictable noise n_t (8D) -> tests noise-dimension waste
    Observation o_t is a fixed random nonlinear projection into R^obs_dim.
    """

    def __init__(
        self,
        num_episodes: int = 200,
        episode_len: int = 40,
        obs_dim: int = 32,
        damping: float = 0.12,
        dt: float = 0.15,
        seed: int = 42,
    ):
        super().__init__()
        rng = np.random.default_rng(seed)
        self.num_episodes = num_episodes
        self.episode_len = episode_len
        self.obs_dim = obs_dim

        # Fixed mixing matrices (unknown to model)
        W1 = rng.normal(0, 1 / np.sqrt(16), size=(16, 48))
        W2 = rng.normal(0, 1 / np.sqrt(48), size=(48, obs_dim))

        def observe(raw16):
            h = np.tanh(raw16 @ W1)
            return (h @ W2).astype(np.float32)

        states, actions, drifts, noises, obs = [], [], [], [], []
        for _ in range(num_episodes):
            s = np.zeros((episode_len + 1, 4), dtype=np.float32)
            a = rng.uniform(-1.0, 1.0, size=(episode_len, 2)).astype(np.float32)
            s[0, :2] = rng.uniform(-1.0, 1.0, size=2)
            s[0, 2:] = rng.uniform(-0.5, 0.5, size=2)

            phase = rng.uniform(0, 2 * np.pi, size=4)
            freq = np.array([0.05, 0.08, 0.11, 0.13])
            d = np.zeros((episode_len + 1, 4), dtype=np.float32)
            n = rng.normal(0, 1.0, size=(episode_len + 1, 8)).astype(np.float32)

            for t in range(episode_len):
                x, y, vx, vy = s[t]
                fx, fy = a[t]
                # Mild restoring spring + damping + action force
                ax = fx - damping * vx - 0.3 * x
                ay = fy - damping * vy - 0.3 * y
                s[t + 1, 2] = vx + dt * ax
                s[t + 1, 3] = vy + dt * ay
                s[t + 1, 0] = x + dt * s[t + 1, 2]
                s[t + 1, 1] = y + dt * s[t + 1, 3]

            for t in range(episode_len + 1):
                d[t] = np.sin(phase + freq * t)

            raw = np.concatenate([s, d, n], axis=-1)  # (T+1, 16)
            o = observe(raw)
            states.append(s)
            actions.append(a)
            drifts.append(d)
            noises.append(n)
            obs.append(o)

        self.states = np.stack(states)    # (E, T+1, 4)
        self.actions = np.stack(actions)  # (E, T, 2)
        self.drifts = np.stack(drifts)    # (E, T+1, 4)
        self.noises = np.stack(noises)    # (E, T+1, 8)
        self.obs = np.stack(obs)          # (E, T+1, obs_dim)

    def __len__(self):
        return self.num_episodes

    def __getitem__(self, idx):
        return {
            "obs": torch.from_numpy(self.obs[idx]),
            "actions": torch.from_numpy(self.actions[idx]),
            "states": torch.from_numpy(self.states[idx]),
            "drifts": torch.from_numpy(self.drifts[idx]),
            "noises": torch.from_numpy(self.noises[idx]),
        }
