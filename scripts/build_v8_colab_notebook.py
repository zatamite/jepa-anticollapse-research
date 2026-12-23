import json
import os


def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip("\n").splitlines()],
    }


def main():
    cells = [
        md_cell("""# JEPA Anti-Collapse v8 — 2×2 Factorial Finale on Cached Frozen Meta I-JEPA ViT-H/14 (~60s on L4/A100)

**Zero Feature Re-Extraction:** Loads `JEPA_AntiCollapse_Research_2026/results_v7/cached_ijepa_spatial_pca64.pt` directly from Drive and runs a clean **2×2 factorial ablation** (matched `λ = 0.10`, 90 epochs, seeds `0, 1, 2`):

| Arm | Regularizer (`λ = 0.10`) | Predictor Objective |
|---|---|---|
| `sub_jepa_1step` | `sub_jepa_gauss(m=4)` | 1-step MSE |
| `sub_jepa_detached_unroll` | `sub_jepa_gauss(m=4)` | 1-step + detached `H=4` unroll (`z0.detach()`) |
| `sigreg_1step` | `lejepa_sigreg` (Epps-Pulley, 256 slices) | 1-step MSE |
| **`sigreg_detached_unroll`** | **`lejepa_sigreg` (Epps-Pulley, 256 slices)** | **1-step + detached `H=4` unroll (`z0.detach()`)** |

**Two New Scale-Invariant World-Model Gauges (Eliminating Latent-Variance Confounds):**
1. **`rollout_nmse_h10`** = `MSE(z_roll, z_true) / Var(z_true)` (variance-normalized 10-step latent rollout error).
2. **`rollout_state_r2_h10`** = Frozen linear state probe applied to the **open-loop 10-step imagined latent `z_roll(t=10)`** vs. true future physics state `s(t=10)` — directly measuring whether the world model can *actually predict future physics 10 steps ahead from actions alone*.
"""),
        code_cell("""# Cell 1: GPU check, Drive mount, and load cached spatial I-JEPA features from v7
import os, math, time, random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import Ridge

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> L4 or A100.")
print("GPU:", torch.cuda.get_device_name(0))

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
CACHE_PATH = os.path.join(DRIVE_ROOT, "results_v7", "cached_ijepa_spatial_pca64.pt")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v8")
os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(CACHE_PATH):
    raise FileNotFoundError(f"Cached spatial I-JEPA file not found at {CACHE_PATH}. Run v7 Cell 3 once first.")

t0 = time.time()
cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
spatial_feats = cache["spatial_feats"]  # (160, 21, 64, 16, 16) fp16
actions = cache["actions"]
states = cache["states"]
drifts = cache["drifts"]
noises = cache["noises"]
TRAIN_EPS = 120
print(f"Loaded {spatial_feats.shape} from Drive in {time.time() - t0:.2f}s | Output dir: {OUT_DIR}")
"""),
        code_cell("""# Cell 2: Models, losses, and 2x2 factorial training + scale-invariant & physical rollout evaluation
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def compute_rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    zc = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))

class SpatialGridDataset(Dataset):
    def __init__(self, sf, actions, states, drifts, noises):
        self.sf, self.actions, self.states, self.drifts, self.noises = sf, actions, states, drifts, noises
    def __len__(self): return len(self.sf)
    def __getitem__(self, i):
        return {
            "grid": torch.from_numpy(self.sf[i].astype(np.float32)),
            "actions": torch.from_numpy(self.actions[i]),
            "states": torch.from_numpy(self.states[i]),
            "drifts": torch.from_numpy(self.drifts[i]),
            "noises": torch.from_numpy(self.noises[i]),
        }

class SpatialPatchAdapter(nn.Module):
    # CoordConv + Spatial-Softmax readout over frozen I-JEPA 16x16x64 patch grid
    def __init__(self, in_ch: int = 64, latent_dim: int = 16, num_kp: int = 24):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.pool_conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, kernel_size=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * num_kp + 64, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
        )
        coords = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, x):
        N = x.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        logits = self.conv(torch.cat([x, xy], dim=1))
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        exp_x = (probs * xy[:, 0:1]).sum(dim=(2, 3))
        exp_y = (probs * xy[:, 1:2]).sum(dim=(2, 3))
        kp = torch.cat([exp_x, exp_y], dim=-1)
        ctx = self.pool_conv(x)
        return self.head(torch.cat([kp, ctx], dim=-1))

class ActionPredictor(nn.Module):
    def __init__(self, latent_dim: int = 16, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
    def forward(self, z, a): return z + self.net(torch.cat([z, a], dim=-1))

class IDMHead(nn.Module):
    def __init__(self, latent_dim: int = 16, action_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, action_dim))
    def forward(self, zt, zn): return self.net(torch.cat([zt, zn], dim=-1))

def sub_jepa_gauss_loss(z, proj_mats):
    total = 0.0
    for k in range(proj_mats.shape[0]):
        u = z @ proj_mats[k]
        u = u - u.mean(dim=0, keepdim=True)
        cov = (u.T @ u) / max(u.shape[0] - 1, 1)
        total = total + F.mse_loss(cov, torch.eye(cov.shape[0], device=z.device, dtype=z.dtype))
    return total / proj_mats.shape[0]

def lejepa_sigreg_loss(z, num_slices=256, t_max=3.0, num_knots=17):
    B, D = z.shape
    dirs = torch.randn(D, num_slices, device=z.device, dtype=z.dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
    proj = z @ dirs
    t = torch.linspace(-t_max, t_max, num_knots, device=z.device, dtype=z.dtype)
    dt = (2.0 * t_max) / max(num_knots - 1, 1)
    w = torch.exp(-0.5 * t**2) * dt
    w[0] *= 0.5; w[-1] *= 0.5
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
    ecf_r, ecf_i = torch.cos(ang).mean(dim=0), torch.sin(ang).mean(dim=0)
    tgt_r = torch.exp(-0.5 * t**2).view(1, -1)
    return (((ecf_r - tgt_r)**2 + ecf_i**2) * w.view(1, -1)).sum(dim=-1).mean()

def energy_anchor_loss(z, target_norm=2.0):
    rms = torch.sqrt((z**2).mean(dim=-1) + 1e-6).mean()
    return F.relu(rms - target_norm).pow(2)

def detached_unrolled_rollout_loss(predictor, z_seq, actions, horizon=4):
    T = z_seq.shape[1] - 1
    H = min(horizon, T)
    losses = []
    for t in range(0, T - H + 1, H):
        z_curr = z_seq[:, t].detach()
        for h in range(H):
            z_curr = predictor(z_curr, actions[:, t + h])
            losses.append(F.mse_loss(z_curr, z_seq[:, t + h + 1].detach()))
    return torch.stack(losses).mean()

device = torch.device("cuda")
train_ds = SpatialGridDataset(spatial_feats[:TRAIN_EPS], actions[:TRAIN_EPS], states[:TRAIN_EPS], drifts[:TRAIN_EPS], noises[:TRAIN_EPS])
test_ds = SpatialGridDataset(spatial_feats[TRAIN_EPS:], actions[TRAIN_EPS:], states[TRAIN_EPS:], drifts[TRAIN_EPS:], noises[TRAIN_EPS:])

METHODS = [
    "sub_jepa_1step",
    "sub_jepa_detached_unroll",
    "sigreg_1step",
    "sigreg_detached_unroll",
]
EPOCHS = 90
rows = []
t_start = time.time()

for seed in [0, 1, 2]:
    for method in METHODS:
        set_seed(seed)
        tr_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        te_loader = DataLoader(test_ds, batch_size=16, shuffle=False)
        D = 16
        adapter = SpatialPatchAdapter(in_ch=64, latent_dim=D, num_kp=24).to(device)
        predictor = ActionPredictor(D, 2, 128).to(device)
        idm_head = IDMHead(D, 2, 64).to(device)
        proj_mats = torch.stack([torch.linalg.qr(torch.randn(D, 4, device=device))[0][:, :4] for _ in range(8)], dim=0)
        params = list(adapter.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        use_sigreg = method.startswith("sigreg")
        use_unroll = method.endswith("detached_unroll")
        init_loss, stop_reason = None, ""

        for ep in range(EPOCHS):
            adapter.train(); predictor.train(); idm_head.train()
            last_z, last_loss = None, 0.0
            for batch in tr_loader:
                grid = batch["grid"].to(device)
                act = batch["actions"].to(device)
                B, Tp1, C_, H_, W_ = grid.shape
                z_all = adapter(grid.reshape(-1, C_, H_, W_)).reshape(B, Tp1, D)
                z_t = z_all[:, :-1].reshape(-1, D)
                z_next = z_all[:, 1:].reshape(-1, D)
                a_t = act.reshape(-1, 2)

                pred_1 = F.mse_loss(predictor(z_t, a_t), z_next.detach())
                l_idm = 0.50 * F.mse_loss(idm_head(z_t, z_next), a_t)
                l_eng = 0.05 * energy_anchor_loss(z_t)
                l_reg = 0.10 * (lejepa_sigreg_loss(z_t, num_slices=256) if use_sigreg else sub_jepa_gauss_loss(z_t, proj_mats))
                loss = pred_1 + l_reg + l_idm + l_eng
                if use_unroll:
                    loss = loss + 0.75 * detached_unrolled_rollout_loss(predictor, z_all, act, horizon=4)

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                last_loss = float(loss.item()); last_z = z_t
                if init_loss is None: init_loss = last_loss

            if ep + 1 >= 10:
                rm_now = compute_rankme(last_z.detach().cpu().numpy())
                if (not math.isfinite(last_loss)) or last_loss > 10.0 * max(init_loss, 1.0) or rm_now < 2.0:
                    stop_reason = f"ep{ep+1}(loss={last_loss:.3f},rm={rm_now:.2f})"
                    break

        # Evaluate frozen probes + scale-invariant NMSE + open-loop physical rollout State R² at H=10
        adapter.eval(); predictor.eval()
        all_z, all_s, all_d, all_n, all_pz, all_a = [], [], [], [], [], []
        roll_z_seq, roll_s_seq = [], []
        with torch.no_grad():
            for batch in te_loader:
                grid = batch["grid"].to(device); act = batch["actions"].to(device)
                B, Tp1, C_, H_, W_ = grid.shape
                z = adapter(grid.reshape(-1, C_, H_, W_)).reshape(B, Tp1, D)
                all_z.append(z.cpu().numpy().reshape(-1, D))
                all_s.append(batch["states"].numpy().reshape(-1, 4))
                all_d.append(batch["drifts"].numpy().reshape(-1, 4))
                all_n.append(batch["noises"].numpy().reshape(-1, 8))
                all_pz.append(torch.cat([z[:, :-1], z[:, 1:]], dim=-1).cpu().numpy().reshape(-1, 2*D))
                all_a.append(act.cpu().numpy().reshape(-1, 2))

                zr = z[:, 0]
                step_zs, step_ts = [], []
                for h in range(10):
                    zr = predictor(zr, act[:, h])
                    step_zs.append(zr.cpu().numpy())
                    step_ts.append(z[:, h + 1].cpu().numpy())
                roll_z_seq.append((np.stack(step_zs, axis=1), np.stack(step_ts, axis=1)))  # (B, 10, D)
                roll_s_seq.append(batch["states"][:, 1:11].numpy())                       # (B, 10, 4)

        Z = np.concatenate(all_z); S_ = np.concatenate(all_s); D_ = np.concatenate(all_d)
        N_ = np.concatenate(all_n); PZ = np.concatenate(all_pz); A_ = np.concatenate(all_a)
        sp, psp = int(0.7 * len(Z)), int(0.7 * len(PZ))

        state_probe = Ridge(alpha=1.0).fit(Z[:sp], S_[:sp])
        state_r2 = float(state_probe.score(Z[sp:], S_[sp:]))
        idm_r2 = float(Ridge(alpha=1.0).fit(PZ[:psp], A_[:psp]).score(PZ[psp:], A_[psp:]))
        drift_r2 = float(Ridge(alpha=1.0).fit(Z[:sp], D_[:sp]).score(Z[sp:], D_[sp:]))
        noise_r2 = float(Ridge(alpha=1.0).fit(Z[:sp], N_[:sp]).score(Z[sp:], N_[sp:]))

        Z_roll_all = np.concatenate([x[0] for x in roll_z_seq], axis=0)   # (E_te, 10, D)
        Z_true_all = np.concatenate([x[1] for x in roll_z_seq], axis=0)   # (E_te, 10, D)
        S_true_all = np.concatenate(roll_s_seq, axis=0)                   # (E_te, 10, 4)

        raw_mse = float(np.mean((Z_roll_all - Z_true_all) ** 2))
        z_var = float(np.mean(np.var(Z, axis=0)))
        nmse = raw_mse / max(z_var, 1e-8)

        # Physical-space open-loop rollout accuracy across steps 1..10 AND specifically at step H=10
        S_pred_roll = state_probe.predict(Z_roll_all.reshape(-1, D))
        ss_res = np.sum((S_true_all.reshape(-1, 4) - S_pred_roll) ** 2)
        ss_tot = np.sum((S_true_all.reshape(-1, 4) - S_true_all.reshape(-1, 4).mean(axis=0, keepdims=True)) ** 2)
        rollout_state_r2 = float(1.0 - ss_res / max(ss_tot, 1e-8))

        S_pred_h10 = state_probe.predict(Z_roll_all[:, -1, :])
        S_true_h10 = S_true_all[:, -1, :]
        ss_res10 = np.sum((S_true_h10 - S_pred_h10) ** 2)
        ss_tot10 = np.sum((S_true_h10 - S_true_h10.mean(axis=0, keepdims=True)) ** 2)
        rollout_state_r2_step10 = float(1.0 - ss_res10 / max(ss_tot10, 1e-8))

        m = {
            "method": method, "seed": seed,
            "backbone_rankme": round(compute_rankme(Z), 3),
            "latent_mean_var": round(z_var, 4),
            "state_probe_r2": round(state_r2, 4),
            "idm_probe_r2": round(idm_r2, 4),
            "drift_leak_r2": round(drift_r2, 4),
            "distractor_leak_r2": round(noise_r2, 4),
            "rollout_mse_h10": round(raw_mse, 5),
            "rollout_nmse_h10": round(nmse, 4),
            "rollout_state_r2_avg10": round(rollout_state_r2, 4),
            "rollout_state_r2_step10": round(rollout_state_r2_step10, 4),
            "stoploss": stop_reason,
        }
        m["passed_all_gates"] = (
            stop_reason == ""
            and 3.5 <= m["backbone_rankme"] <= 16.0
            and m["state_probe_r2"] >= 0.85
            and m["idm_probe_r2"] >= 0.60
            and m["drift_leak_r2"] <= 0.45
            and m["distractor_leak_r2"] <= 0.10
            and m["rollout_nmse_h10"] <= 0.25
            and m["rollout_state_r2_avg10"] >= 0.70
        )
        print(m)
        rows.append(m)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, "colab_v8_summary.csv"), index=False)
print(f"\\nFinished all 12 runs in {time.time() - t_start:.1f}s")
print("\\n=== Mean across 3 seeds (v8 2x2 Factorial on Frozen Meta I-JEPA ViT-H/14) ===")
print(df.groupby("method").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 3: Plot 6-panel v8 Scale-Invariant & Physical Rollout Dashboard to Drive
agg = df.groupby("method").mean(numeric_only=True).reindex(METHODS)
colors = ["#264653", "#2a9d8f", "#e76f51", "#1d3557"]
metrics = [
    ("state_probe_r2", "Single-Frame State R² (>=0.85)", 0.85),
    ("idm_probe_r2", "IDM Action R² (>=0.60)", 0.60),
    ("drift_leak_r2", "Drift Leak R² (<=0.45)", 0.45),
    ("distractor_leak_r2", "Noise Leak R² (<=0.10)", 0.10),
    ("rollout_nmse_h10", "Scale-Invariant Rollout NMSE (<=0.25)", 0.25),
    ("rollout_state_r2_avg10", "Open-Loop 10-Step Imagined State R² (>=0.70)", 0.70),
]
fig, axes = plt.subplots(1, 6, figsize=(26, 4.7))
fig.suptitle("JEPA v8 Finale: 2x2 Factorial on Frozen Meta I-JEPA ViT-H/14 (90 ep, Scale-Invariant Gauges)", fontsize=13, fontweight="bold")
for ax, (col, title, ref) in zip(axes, metrics):
    agg[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#111827")
    if ref is not None:
        ax.axhline(ref, color="#d62828", linestyle="--", linewidth=1.4)
    ax.set_title(title, fontsize=8.8)
    ax.tick_params(axis="x", rotation=28, labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v8_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved:", dash_path)
"""),
        code_cell("""# Cell 4: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v8 artifacts saved to Drive. Disconnecting runtime to preserve compute credits...")
    time.sleep(3)
    runtime.unassign()
"""),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11.0"},
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "L4"},
        },
        "cells": cells,
    }
    os.makedirs("notebooks", exist_ok=True)
    out = "notebooks/v8_colab_spatial_ijepa_final.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
