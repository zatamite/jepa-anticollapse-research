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
        md_cell("""# JEPA Anti-Collapse v7 — Spatial Patch-Grid Frozen Meta I-JEPA (Colab L4/A100)

**What v7 Tests (Answering Every Lingering Question from v1–v6 in One ~2.5-Min Run):**
1. **Main v7 Hypothesis (Spatial Patch Grid vs. v6 Mean-Pooling):** Preserves the full **16×16 spatial patch grid** from frozen Meta I-JEPA (`facebook/ijepa_vith14_1k`, compressed via train-fit GPU PCA `1280 → 64` per patch, ~110 MB cached to Drive) and reads it with a **CoordConv + Spatial-Softmax Adapter** so `(x, y)` agent coordinates survive instead of being erased by mean-pooling (`oracle_idm_r2 = 0.0068` in v6).
2. **Detached Unroll Verification (`v6_detached_unroll_spatial` vs. `v5_ctrl_spatial`):** Tests whether detached-encoder `H=4` predictor unrolling still cuts rollout MSE by ~20–40% once real visual control works.
3. **Fair Weight-Matched LeJEPA SIGReg Check (`lejepa_sigreg_matched_spatial`, `λ=0.10`):** Settles the v6 reviewer question of whether SIGReg's collapse (`RankMe=1.36`) was caused by `λ=0.50` being 5× heavier than `lambda_sub=0.10`, or whether it is structural.
4. **Long-Horizon Drift Separation (`v7_long_horizon_factored_spatial`):** Directly tests v3's physics-grounded fix for `drift_leak_r2`: splits `z = [z_ctrl (8D), z_bg (8D)]`, trains `z_bg` on **long-horizon `H=12` action-free prediction** (where random actions diffuse `s_{t+12}` while sinusoidal drift `d_{t+12}` stays 100% predictable!) and applies **asymmetric `L_ortho(z_ctrl, z_bg.detach())`**.
5. **Upgraded Continuous Stop-Loss:** Checks every epoch after warmup (`ep >= 10`) for `NaN/Inf`, `>10×` loss blowup, or `RankMe < 2.0`, AND logs early epoch-15 `train_idm_r2` so high-rank zero-signal shortcuts are caught immediately.

**Credit Safety:** Caches spatial features to Drive (`results_v7/cached_ijepa_spatial_pca64.pt`), saves all CSVs/plots to `JEPA_AntiCollapse_Research_2026/results_v7/`, and auto-disconnects (`runtime.unassign()`) when finished.
"""),
        code_cell("""# Cell 1: GPU check, Drive mount, and paths
import os, sys, math, time, json, random
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Colab Runtime -> Change runtime type -> L4 or A100.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v7")
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_PATH = os.path.join(OUT_DIR, "cached_ijepa_spatial_pca64.pt")
print("Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Verify dependencies cleanly without touching Colab's preinstalled pandas/numpy
import importlib.util
if importlib.util.find_spec("transformers") is None:
    get_ipython().system('pip -q install "transformers>=4.46.0,<5.0.0"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import Ridge
from transformers import AutoImageProcessor, AutoModel

print("Dependencies ready.")
"""),
        code_cell("""# Cell 3: Extract & cache frozen Meta I-JEPA ViT-H/14 16x16 SPATIAL patch grids (train-fit PCA 1280->64, ~110 MB)
MODEL_ID = "facebook/ijepa_vith14_1k"
TRAIN_EPS = 120
TEST_EPS = 40
EP_LEN = 20
IMG_SIZE = 224
PCA_DIM = 64
FORCE_RECOMPUTE = False

def generate_rgb_episodes(total_eps=160, ep_len=20, img_size=224, dt=0.25, action_scale=1.2, damping=0.12, seed=42):
    rng = np.random.default_rng(seed)
    grid = np.linspace(-2.5, 2.5, img_size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    p = img_size // 4
    patch_coords = [(0, 0), (0, img_size - p), (img_size - p, 0), (img_size - p, img_size - p)]
    freq = np.array([0.08, 0.12, 0.16, 0.20], dtype=np.float32)

    states = np.zeros((total_eps, ep_len + 1, 4), dtype=np.float32)
    actions = np.zeros((total_eps, ep_len, 2), dtype=np.float32)
    drifts = np.zeros((total_eps, ep_len + 1, 4), dtype=np.float32)
    noises = np.zeros((total_eps, ep_len + 1, 8), dtype=np.float32)

    for e in range(total_eps):
        s = np.zeros((ep_len + 1, 4), dtype=np.float32)
        a = (rng.uniform(-1.0, 1.0, size=(ep_len, 2)) * action_scale).astype(np.float32)
        s[0, :2] = rng.uniform(-1.2, 1.2, size=2)
        s[0, 2:] = rng.uniform(-0.5, 0.5, size=2)
        phase = rng.uniform(0, 2 * np.pi, size=4).astype(np.float32)
        n = rng.normal(0, 1.0, size=(ep_len + 1, 8)).astype(np.float32)
        for t in range(ep_len):
            x, y, vx, vy = s[t]
            fx, fy = a[t]
            s[t + 1, 2] = vx + dt * (fx - damping * vx - 0.3 * x)
            s[t + 1, 3] = vy + dt * (fy - damping * vy - 0.3 * y)
            s[t + 1, 0] = np.clip(x + dt * s[t + 1, 2], -2.2, 2.2)
            s[t + 1, 1] = np.clip(y + dt * s[t + 1, 3], -2.2, 2.2)
        for t in range(ep_len + 1):
            drifts[e, t] = np.sin(phase + freq * t)
        states[e], actions[e], noises[e] = s, a, n

    def render_episode(e):
        ep = np.zeros((ep_len + 1, 3, img_size, img_size), dtype=np.float32)
        for t in range(ep_len + 1):
            d = drifts[e, t]
            n_clip = np.clip(0.5 + 0.35 * noises[e, t], 0.0, 1.0)
            bg_r = 0.25 + 0.15 * np.sin(1.2 * xx + 2.0 * d[0]) * (0.5 + 0.5 * d[1])
            bg_g = 0.25 + 0.15 * np.cos(1.2 * yy + 2.0 * d[2])
            bg_b = 0.25 + 0.15 * np.sin(0.9 * (xx + yy) + 2.0 * d[3])
            frame = np.stack([bg_r, bg_g, bg_b], axis=0)
            for idx, (r0, c0) in enumerate(patch_coords):
                frame[0, r0:r0+p, c0:c0+p] = n_clip[2*idx]
                frame[1, r0:r0+p, c0:c0+p] = n_clip[2*idx+1]
                frame[2, r0:r0+p, c0:c0+p] = 0.5 * (n_clip[2*idx] + n_clip[2*idx+1])
            x, y, vx, vy = states[e, t]
            blob = np.exp(-((xx - x)**2 + (yy - y)**2) / (2.0 * 0.22**2))
            tail = 0.55 * np.exp(-((xx - (x - 0.18*vx))**2 + (yy - (y - 0.18*vy))**2) / (2.0 * 0.18**2))
            frame[0] = np.clip(frame[0] + 0.85 * blob + 0.45 * tail, 0.0, 1.0)
            frame[1] = np.clip(frame[1] + 0.90 * blob + 0.15 * tail, 0.0, 1.0)
            frame[2] = np.clip(frame[2] + 0.20 * blob + 0.80 * tail, 0.0, 1.0)
            ep[t] = frame
        return ep

    return states, actions, drifts, noises, render_episode

if os.path.exists(CACHE_PATH) and not FORCE_RECOMPUTE:
    print("Loading cached spatial I-JEPA patch grids from Drive:", CACHE_PATH)
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
else:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading frozen {MODEL_ID} ({dtype}) for spatial 16x16 patch extraction...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    backbone = AutoModel.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
    for p_ in backbone.parameters():
        p_.requires_grad = False

    mean = torch.tensor(processor.image_mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device=device, dtype=dtype).view(1, 3, 1, 1)

    states, actions, drifts, noises, render_episode = generate_rgb_episodes(
        total_eps=TRAIN_EPS + TEST_EPS, ep_len=EP_LEN, img_size=IMG_SIZE, seed=42
    )

    # Pass 1: fit 64-dim PCA strictly on a subsample of TRAIN patch tokens (zero test leakage)
    print("Pass 1: Fitting train-only 1280->64 PCA basis on frozen I-JEPA patch tokens...")
    sample_tokens = []
    with torch.no_grad():
        for e in range(0, TRAIN_EPS, 3):  # 40 train episodes -> ~215k tokens; subsample to ~40k
            x = torch.from_numpy(render_episode(e)).to(device=device, dtype=dtype)
            x = (x - mean) / std
            out = backbone(pixel_values=x).last_hidden_state  # [T+1, N, 1280]
            if out.shape[1] == 257:
                out = out[:, 1:]
            flat = out.reshape(-1, out.shape[-1]).float()
            idx = torch.randperm(flat.shape[0], device=device)[:1000]
            sample_tokens.append(flat[idx])
        X_fit = torch.cat(sample_tokens, dim=0)  # [~40k, 1280]
        pca_mean = X_fit.mean(dim=0, keepdim=True)
        _, _, V = torch.pca_lowrank(X_fit - pca_mean, q=PCA_DIM, center=False)  # V: [1280, 64]
        pca_proj = V[:, :PCA_DIM].contiguous()
        # Variance explained diagnostic
        proj_var = ((X_fit - pca_mean) @ pca_proj).var(dim=0).sum()
        tot_var = (X_fit - pca_mean).var(dim=0).sum()
        print(f"  Train PCA-64 variance explained: {100.0 * (proj_var / tot_var).item():.1f}% ({time.time() - t0:.1f}s)")

    # Pass 2: extract both spatial [E, T+1, 64, 16, 16] (fp16) and mean-pooled [E, T+1, 1280] (fp16)
    print("Pass 2: Extracting spatial 16x16x64 patch grids for all 160 episodes...")
    spatial_list, mean_list = [], []
    with torch.no_grad():
        for e in range(TRAIN_EPS + TEST_EPS):
            x = torch.from_numpy(render_episode(e)).to(device=device, dtype=dtype)
            x = (x - mean) / std
            out = backbone(pixel_values=x).last_hidden_state
            if out.shape[1] == 257:
                out = out[:, 1:]
            T1, N, D_b = out.shape
            G = int(math.isqrt(N))
            mean_list.append(out.mean(dim=1).half().cpu().numpy())
            p64 = ((out.float() - pca_mean) @ pca_proj).reshape(T1, G, G, PCA_DIM).permute(0, 3, 1, 2)
            spatial_list.append(p64.half().cpu().numpy())
            if (e + 1) % 40 == 0:
                print(f"  Extracted {e + 1}/{TRAIN_EPS + TEST_EPS} episodes ({time.time() - t0:.1f}s)")

    spatial_feats = np.stack(spatial_list)  # (E, T+1, 64, 16, 16) float16
    mean_feats = np.stack(mean_list)        # (E, T+1, 1280) float16
    cache = {
        "model_id": MODEL_ID,
        "spatial_feats": spatial_feats,
        "mean_feats": mean_feats,
        "actions": actions,
        "states": states,
        "drifts": drifts,
        "noises": noises,
    }
    torch.save(cache, CACHE_PATH)
    del backbone, X_fit, sample_tokens
    torch.cuda.empty_cache()
    print(f"Cached spatial {spatial_feats.shape} (~{os.path.getsize(CACHE_PATH)/1e6:.1f} MB) in {time.time() - t0:.1f}s")
"""),
        code_cell("""# Cell 4: Spatial vs Mean-Pooled Oracle Comparison + 4-Arm 3-Seed Ablation with Continuous Stop-Loss
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def compute_rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    zc = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))

def ridge_r2(X_tr, y_tr, X_te, y_te, alpha=10.0) -> float:
    return float(Ridge(alpha=alpha).fit(X_tr, y_tr).score(X_te, y_te))

spatial_feats = cache["spatial_feats"]  # (E, T+1, 64, 16, 16) fp16
mean_feats = cache["mean_feats"]        # (E, T+1, 1280) fp16
actions, states, drifts, noises = cache["actions"], cache["states"], cache["drifts"], cache["noises"]
device = torch.device("cuda")

# --- Oracle 1: v6 Mean-Pooled 1280D Ridge Oracle ---
M_tr = mean_feats[:TRAIN_EPS].astype(np.float32).reshape(-1, mean_feats.shape[-1])
M_te = mean_feats[TRAIN_EPS:].astype(np.float32).reshape(-1, mean_feats.shape[-1])
PM_tr = np.concatenate([mean_feats[:TRAIN_EPS, :-1], mean_feats[:TRAIN_EPS, 1:]], axis=-1).astype(np.float32).reshape(-1, 2*mean_feats.shape[-1])
PM_te = np.concatenate([mean_feats[TRAIN_EPS:, :-1], mean_feats[TRAIN_EPS:, 1:]], axis=-1).astype(np.float32).reshape(-1, 2*mean_feats.shape[-1])
S_tr, S_te = states[:TRAIN_EPS].reshape(-1, 4), states[TRAIN_EPS:].reshape(-1, 4)
D_tr, D_te = drifts[:TRAIN_EPS].reshape(-1, 4), drifts[TRAIN_EPS:].reshape(-1, 4)
N_tr, N_te = noises[:TRAIN_EPS].reshape(-1, 8), noises[TRAIN_EPS:].reshape(-1, 8)
A_tr, A_te = actions[:TRAIN_EPS].reshape(-1, 2), actions[TRAIN_EPS:].reshape(-1, 2)

mean_oracle = {
    "mean_oracle_state_r2": round(ridge_r2(M_tr, S_tr, M_te, S_te, alpha=10.0), 4),
    "mean_oracle_idm_r2": round(ridge_r2(PM_tr, A_tr, PM_te, A_te, alpha=10.0), 4),
    "mean_oracle_drift_r2": round(ridge_r2(M_tr, D_tr, M_te, D_te, alpha=10.0), 4),
    "mean_oracle_noise_r2": round(ridge_r2(M_tr, N_tr, M_te, N_te, alpha=10.0), 4),
}

# --- Oracle 2: v7 Spatial Grid Oracle (4x4 spatial pool of top 32 PCA channels = 512D, preserves (x,y)!) ---
def spatial_pool_512(sf):
    t = torch.from_numpy(sf[:, :, :32].astype(np.float32))  # (E, T+1, 32, 16, 16)
    E_, T1_, C_, H_, W_ = t.shape
    p = F.avg_pool2d(t.reshape(-1, C_, H_, W_), kernel_size=4).reshape(E_, T1_, -1).numpy()  # (E, T+1, 512)
    return p

SP_tr_seq = spatial_pool_512(spatial_feats[:TRAIN_EPS])
SP_te_seq = spatial_pool_512(spatial_feats[TRAIN_EPS:])
SP_tr, SP_te = SP_tr_seq.reshape(-1, 512), SP_te_seq.reshape(-1, 512)
PSP_tr = np.concatenate([SP_tr_seq[:, :-1], SP_tr_seq[:, 1:]], axis=-1).reshape(-1, 1024)
PSP_te = np.concatenate([SP_te_seq[:, :-1], SP_te_seq[:, 1:]], axis=-1).reshape(-1, 1024)

spatial_oracle = {
    "oracle_state_r2": round(ridge_r2(SP_tr, S_tr, SP_te, S_te, alpha=50.0), 4),
    "oracle_idm_r2": round(ridge_r2(PSP_tr, A_tr, PSP_te, A_te, alpha=50.0), 4),
    "oracle_drift_r2": round(ridge_r2(SP_tr, D_tr, SP_te, D_te, alpha=50.0), 4),
    "oracle_noise_r2": round(ridge_r2(SP_tr, N_tr, SP_te, N_te, alpha=50.0), 4),
}
print("v6 Mean-Pooled I-JEPA Oracle:", mean_oracle)
print("v7 Spatial-Grid I-JEPA Oracle:", spatial_oracle)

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
    # CoordConv + Spatial-Softmax readout over frozen I-JEPA 16x16x64 patch grid:
    # Explicitly preserves 2D spatial (x, y) coordinates of foreground objects instead of
    # erasing them via global average pooling.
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
        # Learnable spatial softmax keypoints (2*num_kp coords) + 4x4 downsampled context (num_kp*16? use 2x2=4*num_kp)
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
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))  # [1, 2, 16, 16]

    def forward(self, x):
        # x: [N, 64, 16, 16]
        N = x.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        logits = self.conv(torch.cat([x, xy], dim=1))          # [N, K, 16, 16]
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        exp_x = (probs * xy[:, 0:1]).sum(dim=(2, 3))           # [N, K]
        exp_y = (probs * xy[:, 1:2]).sum(dim=(2, 3))           # [N, K]
        kp = torch.cat([exp_x, exp_y], dim=-1)                 # [N, 2K]
        ctx = self.pool_conv(x)                                # [N, 64]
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

class AutonomousLongPredictor(nn.Module):
    # Action-free long-horizon predictor for uncontrollable drift z_bg(t) -> z_bg(t+H).
    def __init__(self, latent_dim: int = 8, hidden_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
    def forward(self, z_bg): return z_bg + self.net(z_bg)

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

def cross_subspace_ortho_loss(z_ctrl, z_bg_detached):
    zc = z_ctrl - z_ctrl.mean(dim=0, keepdim=True)
    zb = z_bg_detached - z_bg_detached.mean(dim=0, keepdim=True)
    zc = zc / (zc.std(dim=0, keepdim=True) + 1e-4)
    zb = zb / (zb.std(dim=0, keepdim=True) + 1e-4)
    ccov = (zc.T @ zb) / max(zc.shape[0] - 1, 1)
    return (ccov ** 2).mean()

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

train_ds = SpatialGridDataset(spatial_feats[:TRAIN_EPS], actions[:TRAIN_EPS], states[:TRAIN_EPS], drifts[:TRAIN_EPS], noises[:TRAIN_EPS])
test_ds = SpatialGridDataset(spatial_feats[TRAIN_EPS:], actions[TRAIN_EPS:], states[TRAIN_EPS:], drifts[TRAIN_EPS:], noises[TRAIN_EPS:])

METHODS = [
    "v5_ctrl_spatial",
    "v6_detached_unroll_spatial",
    "lejepa_sigreg_matched_spatial",
    "v7_long_horizon_factored_spatial",
]
EPOCHS = 50
rows = []

for seed in [0, 1, 2]:
    for method in METHODS:
        set_seed(seed)
        tr_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
        te_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

        factored = (method == "v7_long_horizon_factored_spatial")
        D = 16
        Dc = 8 if factored else 16
        Db = D - Dc

        adapter = SpatialPatchAdapter(in_ch=PCA_DIM, latent_dim=D, num_kp=24).to(device)
        predictor = ActionPredictor(Dc, 2, 128).to(device)
        idm_head = IDMHead(Dc, 2, 64).to(device)
        bg_pred = AutonomousLongPredictor(Db, 96).to(device) if factored else None

        params = list(adapter.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
        if bg_pred is not None:
            params += list(bg_pred.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        proj_c = torch.stack([torch.linalg.qr(torch.randn(Dc, 4, device=device))[0][:, :4] for _ in range(8)], dim=0)
        proj_b = torch.stack([torch.linalg.qr(torch.randn(Db, 4, device=device))[0][:, :4] for _ in range(8)], dim=0) if factored else None

        init_loss, stop_reason, ep15_idm_mse = None, "", float("nan")
        for ep in range(EPOCHS):
            adapter.train(); predictor.train(); idm_head.train()
            if bg_pred is not None: bg_pred.train()
            last_z, last_loss, ep_idm_mses = None, 0.0, []

            for batch in tr_loader:
                grid = batch["grid"].to(device)  # [B, T+1, 64, 16, 16]
                act = batch["actions"].to(device)
                B, Tp1, C_, H_, W_ = grid.shape
                z_all = adapter(grid.reshape(-1, C_, H_, W_)).reshape(B, Tp1, D)
                a_t = act.reshape(-1, 2)

                if factored:
                    zc_all = z_all[..., :Dc]
                    zb_all = z_all[..., Dc:]
                    zc_t = zc_all[:, :-1].reshape(-1, Dc)
                    zc_next = zc_all[:, 1:].reshape(-1, Dc)
                    zb_t = zb_all[:, :-1].reshape(-1, Db)

                    pred_1 = F.mse_loss(predictor(zc_t, a_t), zc_next.detach())
                    l_roll = 0.75 * detached_unrolled_rollout_loss(predictor, zc_all, act, horizon=4)
                    # Long-horizon H=12 action-free prediction on z_bg (s_{t+12} diffuses, d_{t+12} stays deterministic!)
                    H_bg = 12
                    zb_src = zb_all[:, :-H_bg].reshape(-1, Db)
                    zb_tgt = zb_all[:, H_bg:].reshape(-1, Db).detach()
                    l_bg_long = F.mse_loss(bg_pred(zb_src), zb_tgt)

                    l_sub = 0.10 * 0.5 * (sub_jepa_gauss_loss(zc_t, proj_c) + sub_jepa_gauss_loss(zb_t, proj_b))
                    raw_idm = F.mse_loss(idm_head(zc_t, zc_next), a_t)
                    l_idm = 0.50 * raw_idm
                    l_ortho = 0.50 * cross_subspace_ortho_loss(zc_t, zb_t.detach())
                    l_eng = 0.05 * energy_anchor_loss(z_all.reshape(-1, D))
                    loss = pred_1 + l_roll + 1.0 * l_bg_long + l_sub + l_idm + l_ortho + l_eng
                    last_z = zc_t
                else:
                    z_t = z_all[:, :-1].reshape(-1, D)
                    z_next = z_all[:, 1:].reshape(-1, D)
                    pred_1 = F.mse_loss(predictor(z_t, a_t), z_next.detach())
                    raw_idm = F.mse_loss(idm_head(z_t, z_next), a_t)
                    l_idm = 0.50 * raw_idm
                    l_eng = 0.05 * energy_anchor_loss(z_t)

                    if method == "v5_ctrl_spatial":
                        loss = pred_1 + 0.10 * sub_jepa_gauss_loss(z_t, proj_c) + l_idm + l_eng
                    elif method == "v6_detached_unroll_spatial":
                        l_roll = 0.75 * detached_unrolled_rollout_loss(predictor, z_all, act, horizon=4)
                        loss = pred_1 + l_roll + 0.10 * sub_jepa_gauss_loss(z_t, proj_c) + l_idm + l_eng
                    elif method == "lejepa_sigreg_matched_spatial":
                        # Matched lambda=0.10 to test whether v6 SIGReg collapse was weight-driven or structural
                        loss = pred_1 + 0.10 * lejepa_sigreg_loss(z_t, num_slices=256) + l_idm + l_eng
                    last_z = z_t

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                last_loss = float(loss.item())
                ep_idm_mses.append(float(raw_idm.item()))
                if init_loss is None: init_loss = last_loss

            if ep + 1 == 15:
                ep15_idm_mse = round(float(np.mean(ep_idm_mses)), 4)

            # Continuous every-epoch stop-loss after warmup (ep >= 10)
            if ep + 1 >= 10:
                rm_now = compute_rankme(last_z.detach().cpu().numpy())
                if (not math.isfinite(last_loss)) or last_loss > 10.0 * max(init_loss, 1.0) or rm_now < 2.0:
                    stop_reason = f"ep{ep+1}(loss={last_loss:.3f},rm={rm_now:.2f})"
                    break

        # Evaluate strictly on frozen z_ctrl slice
        adapter.eval(); predictor.eval()
        all_zc, all_zb, all_s, all_d, all_n, all_pzc, all_a, rmses = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for batch in te_loader:
                grid = batch["grid"].to(device); act = batch["actions"].to(device)
                B, Tp1, C_, H_, W_ = grid.shape
                z = adapter(grid.reshape(-1, C_, H_, W_)).reshape(B, Tp1, D)
                zc = z[..., :Dc]
                zb = z[..., Dc:] if factored else z
                all_zc.append(zc.cpu().numpy().reshape(-1, Dc))
                all_zb.append(zb.cpu().numpy().reshape(-1, zb.shape[-1]))
                all_s.append(batch["states"].numpy().reshape(-1, 4))
                all_d.append(batch["drifts"].numpy().reshape(-1, 4))
                all_n.append(batch["noises"].numpy().reshape(-1, 8))
                all_pzc.append(torch.cat([zc[:, :-1], zc[:, 1:]], dim=-1).cpu().numpy().reshape(-1, 2*Dc))
                all_a.append(act.cpu().numpy().reshape(-1, 2))
                zr = zc[:, 0]; errs = []
                for h in range(min(10, act.shape[1])):
                    zr = predictor(zr, act[:, h])
                    errs.append(((zr - zc[:, h+1])**2).mean().item())
                rmses.append(float(np.mean(errs)))

        ZC = np.concatenate(all_zc); ZB = np.concatenate(all_zb)
        S_ = np.concatenate(all_s); D_ = np.concatenate(all_d); N_ = np.concatenate(all_n)
        PZC = np.concatenate(all_pzc); A_ = np.concatenate(all_a)
        sp, psp = int(0.7 * len(ZC)), int(0.7 * len(PZC))

        m = {
            "method": method, "seed": seed,
            "backbone_rankme": round(compute_rankme(ZC), 3),
            "state_probe_r2": round(float(Ridge(alpha=1.0).fit(ZC[:sp], S_[:sp]).score(ZC[sp:], S_[sp:])), 4),
            "idm_probe_r2": round(float(Ridge(alpha=1.0).fit(PZC[:psp], A_[:psp]).score(PZC[psp:], A_[psp:])), 4),
            "drift_leak_r2": round(float(Ridge(alpha=1.0).fit(ZC[:sp], D_[:sp]).score(ZC[sp:], D_[sp:])), 4),
            "bg_drift_r2": round(float(Ridge(alpha=1.0).fit(ZB[:sp], D_[:sp]).score(ZB[sp:], D_[sp:])), 4),
            "bg_state_r2": round(float(Ridge(alpha=1.0).fit(ZB[:sp], S_[:sp]).score(ZB[sp:], S_[sp:])), 4),
            "distractor_leak_r2": round(float(Ridge(alpha=1.0).fit(ZC[:sp], N_[:sp]).score(ZC[sp:], N_[sp:])), 4),
            "rollout_mse_h10": round(float(np.mean(rmses)), 5),
            "ep15_idm_mse": ep15_idm_mse,
            "stoploss": stop_reason,
            **spatial_oracle,
        }
        m["passed_all_gates"] = (
            stop_reason == ""
            and 3.5 <= m["backbone_rankme"] <= 16.0
            and m["state_probe_r2"] >= max(0.80, 0.90 * spatial_oracle["oracle_state_r2"])
            and m["idm_probe_r2"] >= max(0.35, spatial_oracle["oracle_idm_r2"])
            and m["distractor_leak_r2"] <= 0.15
            and m["rollout_mse_h10"] <= 0.15
        )
        print(m)
        rows.append(m)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, "colab_v7_spatial_summary.csv"), index=False)
pd.DataFrame([{**mean_oracle, **spatial_oracle}]).to_csv(os.path.join(OUT_DIR, "colab_v7_oracles.csv"), index=False)
print("\\n=== Mean across 3 seeds (v7 Spatial Patch-Grid Frozen Meta I-JEPA ViT-H/14) ===")
print(df.groupby("method").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot 6-panel v7 Spatial Patch-Grid Dashboard to Drive
agg = df.groupby("method").mean(numeric_only=True).reindex(METHODS)
colors = ["#264653", "#2a9d8f", "#e76f51", "#457b9d"]
metrics = [
    ("backbone_rankme", "RankMe (3.5..16)", None),
    ("state_probe_r2", f"State R² (spatial oracle={spatial_oracle['oracle_state_r2']:.2f})", spatial_oracle["oracle_state_r2"]),
    ("idm_probe_r2", f"IDM R² (spatial oracle={spatial_oracle['oracle_idm_r2']:.2f})", spatial_oracle["oracle_idm_r2"]),
    ("drift_leak_r2", "z_ctrl Drift Leak R² (lower=separated)", 0.45),
    ("distractor_leak_r2", "Noise Leak R² (<=0.15)", 0.15),
    ("rollout_mse_h10", "Rollout MSE H10 (<=0.15)", 0.15),
]
fig, axes = plt.subplots(1, 6, figsize=(26, 4.6))
fig.suptitle("JEPA v7: Spatial 16x16 Patch-Grid Frozen Meta I-JEPA ViT-H/14 (4-Arm Ablation)", fontsize=13, fontweight="bold")
for ax, (col, title, ref) in zip(axes, metrics):
    agg[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#111827")
    if ref is not None:
        ax.axhline(ref, color="#d62828", linestyle="--", linewidth=1.4)
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="x", rotation=28, labelsize=7.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v7_spatial_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True  # Set False to inspect interactively

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v7 spatial I-JEPA artifacts saved to Drive. Disconnecting runtime to protect credits...")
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
    out = "notebooks/v7_colab_spatial_ijepa.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
