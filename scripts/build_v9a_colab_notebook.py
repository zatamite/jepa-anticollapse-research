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
        md_cell("""# JEPA v9A — Closed-Loop Visual CEM Planning Proof (Frozen Meta I-JEPA `16×16` Spatial Grid)

**Scientific Question:** In v8, `sigreg_1step` beat `sub_jepa_1step` by **+14.8 percentage points** on Step-10 open-loop imagined physics (`0.836` vs. `0.689`). Does that actually translate into **better closed-loop visual steering**?

**How This Test Works (Zero Latent-Scale Cheating — Measured in Real Physical Distance):**
1. **GPU-Preloaded Training (~20s total):** Trains `sub_jepa_1step` and `sigreg_1step` (exact v8 winning recipe, `λ = 0.10`, 90 epochs, seeds `0, 1, 2`) with the `16×16×64` spatial I-JEPA grids preloaded directly onto GPU VRAM (no CPU→GPU DataLoader bottleneck!).
2. **True Closed-Loop Visual MPC / CEM (25 test goals × 15 real steps × 3 seeds):**
   - Renders a **goal image `I_goal`** with **DIFFERENT random background wave phase and DIFFERENT random corner static clutter** than the live episode—testing whether the planner truly steers the puck to the goal while ignoring mismatched background/clutter.
   - At every step `t = 0..14`, renders the live `224×224 RGB` frame, encodes it through **frozen Meta I-JEPA (`facebook/ijepa_vith14_1k`) + saved PCA-64 basis + `SpatialPatchAdapter`**, runs **CEM** (`H = 8`, `256` action sequences, `3` iterations) purely in 16D latent space to minimize `||z_roll(H) - z_goal||²`, executes `a_0` in the real physics simulator, and repeats.
3. **Controls:** Compares `random_policy` (lower bound), `true_physics_cem_oracle` (upper bound using exact analytical physics), `sub_jepa_1step_cem`, and `sigreg_1step_cem` on `final_dist`, `min_dist`, and `success_rate` (`dist <= 0.35`).
"""),
        code_cell("""# Cell 1: GPU check, Drive mount, and clean dependency check
import os, math, time, random, importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> L4 or A100.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

if importlib.util.find_spec("transformers") is None:
    get_ipython().system('pip -q install "transformers>=4.46.0,<5.0.0"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v9a")
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_PATH = os.path.join(OUT_DIR, "cached_ijepa_spatial_with_basis.pt")
print("Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Render environment helpers + load frozen Meta I-JEPA ViT-H/14 + cache spatial grids WITH PCA basis
MODEL_ID = "facebook/ijepa_vith14_1k"
TRAIN_EPS = 120
TEST_EPS = 40
EP_LEN = 20
IMG_SIZE = 224
PCA_DIM = 64
DT = 0.25
DAMPING = 0.12
ACTION_SCALE = 1.2
FORCE_RECOMPUTE = False

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

grid_1d = np.linspace(-2.5, 2.5, IMG_SIZE, dtype=np.float32)
YY, XX = np.meshgrid(grid_1d, grid_1d, indexing="ij")
PATCH_P = IMG_SIZE // 4
PATCH_COORDS = [(0, 0), (0, IMG_SIZE - PATCH_P), (IMG_SIZE - PATCH_P, 0), (IMG_SIZE - PATCH_P, IMG_SIZE - PATCH_P)]
DRIFT_FREQ = np.array([0.08, 0.12, 0.16, 0.20], dtype=np.float32)

def step_physics(s, a, dt=DT, damping=DAMPING):
    # s: (..., 4), a: (..., 2)
    x, y, vx, vy = s[..., 0], s[..., 1], s[..., 2], s[..., 3]
    fx, fy = a[..., 0], a[..., 1]
    vx_n = vx + dt * (fx - damping * vx - 0.3 * x)
    vy_n = vy + dt * (fy - damping * vy - 0.3 * y)
    x_n = np.clip(x + dt * vx_n, -2.2, 2.2)
    y_n = np.clip(y + dt * vy_n, -2.2, 2.2)
    return np.stack([x_n, y_n, vx_n, vy_n], axis=-1).astype(np.float32)

def render_single_frame(s, d, n):
    n_clip = np.clip(0.5 + 0.35 * n, 0.0, 1.0)
    bg_r = 0.25 + 0.15 * np.sin(1.2 * XX + 2.0 * d[0]) * (0.5 + 0.5 * d[1])
    bg_g = 0.25 + 0.15 * np.cos(1.2 * YY + 2.0 * d[2])
    bg_b = 0.25 + 0.15 * np.sin(0.9 * (XX + YY) + 2.0 * d[3])
    frame = np.stack([bg_r, bg_g, bg_b], axis=0)
    for idx, (r0, c0) in enumerate(PATCH_COORDS):
        frame[0, r0:r0+PATCH_P, c0:c0+PATCH_P] = n_clip[2*idx]
        frame[1, r0:r0+PATCH_P, c0:c0+PATCH_P] = n_clip[2*idx+1]
        frame[2, r0:r0+PATCH_P, c0:c0+PATCH_P] = 0.5 * (n_clip[2*idx] + n_clip[2*idx+1])
    x, y, vx, vy = s
    blob = np.exp(-((XX - x)**2 + (YY - y)**2) / (2.0 * 0.22**2))
    tail = 0.55 * np.exp(-((XX - (x - 0.18*vx))**2 + (YY - (y - 0.18*vy))**2) / (2.0 * 0.18**2))
    frame[0] = np.clip(frame[0] + 0.85 * blob + 0.45 * tail, 0.0, 1.0)
    frame[1] = np.clip(frame[1] + 0.90 * blob + 0.15 * tail, 0.0, 1.0)
    frame[2] = np.clip(frame[2] + 0.20 * blob + 0.80 * tail, 0.0, 1.0)
    return frame.astype(np.float32)

print(f"Loading frozen {MODEL_ID} ({amp_dtype})...")
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
backbone = AutoModel.from_pretrained(MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in backbone.parameters():
    p_.requires_grad = False
img_mean = torch.tensor(processor.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
img_std = torch.tensor(processor.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

@torch.no_grad()
def encode_frames_to_pca64(frames_np, pca_mean_t, pca_proj_t):
    # frames_np: (N, 3, 224, 224) float32 in [0, 1] -> (N, 64, 16, 16) float32 on GPU
    x = torch.from_numpy(frames_np).to(device=device, dtype=amp_dtype)
    x = (x - img_mean) / img_std
    out = backbone(pixel_values=x).last_hidden_state
    if out.shape[1] == 257:
        out = out[:, 1:]
    N_, P_, D_b = out.shape
    G = int(math.isqrt(P_))
    return ((out.float() - pca_mean_t) @ pca_proj_t).reshape(N_, G, G, PCA_DIM).permute(0, 3, 1, 2).contiguous()

if os.path.exists(CACHE_PATH) and not FORCE_RECOMPUTE:
    print("Loading cached spatial I-JEPA features + PCA basis from Drive:", CACHE_PATH)
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
else:
    t0 = time.time()
    rng = np.random.default_rng(42)
    total = TRAIN_EPS + TEST_EPS
    states = np.zeros((total, EP_LEN + 1, 4), dtype=np.float32)
    actions = np.zeros((total, EP_LEN, 2), dtype=np.float32)
    drifts = np.zeros((total, EP_LEN + 1, 4), dtype=np.float32)
    noises = np.zeros((total, EP_LEN + 1, 8), dtype=np.float32)
    for e in range(total):
        s = np.zeros((EP_LEN + 1, 4), dtype=np.float32)
        a = (rng.uniform(-1.0, 1.0, size=(EP_LEN, 2)) * ACTION_SCALE).astype(np.float32)
        s[0, :2] = rng.uniform(-1.2, 1.2, size=2)
        s[0, 2:] = rng.uniform(-0.5, 0.5, size=2)
        phase = rng.uniform(0, 2 * np.pi, size=4).astype(np.float32)
        n = rng.normal(0, 1.0, size=(EP_LEN + 1, 8)).astype(np.float32)
        for t in range(EP_LEN):
            s[t + 1] = step_physics(s[t], a[t])
        for t in range(EP_LEN + 1):
            drifts[e, t] = np.sin(phase + DRIFT_FREQ * t)
        states[e], actions[e], noises[e] = s, a, n

    def render_ep(e):
        return np.stack([render_single_frame(states[e, t], drifts[e, t], noises[e, t]) for t in range(EP_LEN + 1)], axis=0)

    print("Pass 1: Fitting train-only 1280->64 PCA basis...")
    sample_tokens = []
    with torch.no_grad():
        for e in range(0, TRAIN_EPS, 3):
            x = torch.from_numpy(render_ep(e)).to(device=device, dtype=amp_dtype)
            x = (x - img_mean) / img_std
            out = backbone(pixel_values=x).last_hidden_state
            if out.shape[1] == 257:
                out = out[:, 1:]
            flat = out.reshape(-1, out.shape[-1]).float()
            idx = torch.randperm(flat.shape[0], device=device)[:1000]
            sample_tokens.append(flat[idx])
        X_fit = torch.cat(sample_tokens, dim=0)
        pca_mean_t = X_fit.mean(dim=0, keepdim=True)
        _, _, V = torch.pca_lowrank(X_fit - pca_mean_t, q=PCA_DIM, center=False)
        pca_proj_t = V[:, :PCA_DIM].contiguous()

    print("Pass 2: Extracting spatial 16x16x64 grids for all 160 episodes...")
    spatial_list = []
    for e in range(total):
        p64 = encode_frames_to_pca64(render_ep(e), pca_mean_t, pca_proj_t)
        spatial_list.append(p64.half().cpu().numpy())
        if (e + 1) % 40 == 0:
            print(f"  Extracted {e + 1}/{total} episodes ({time.time() - t0:.1f}s)")

    cache = {
        "spatial_feats": np.stack(spatial_list),
        "actions": actions, "states": states, "drifts": drifts, "noises": noises,
        "pca_mean": pca_mean_t.cpu(), "pca_proj": pca_proj_t.cpu(),
    }
    torch.save(cache, CACHE_PATH)
    print(f"Cached spatial grids + PCA basis to {CACHE_PATH} in {time.time() - t0:.1f}s")

pca_mean_gpu = cache["pca_mean"].to(device=device, dtype=torch.float32)
pca_proj_gpu = cache["pca_proj"].to(device=device, dtype=torch.float32)
# Preload ALL training & test tensors directly onto GPU VRAM for ~10x faster training!
sf_tr_gpu = torch.from_numpy(cache["spatial_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_tr_gpu = torch.from_numpy(cache["actions"][:TRAIN_EPS]).to(device=device, dtype=torch.float32)
sf_te_gpu = torch.from_numpy(cache["spatial_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(cache["actions"][TRAIN_EPS:]).to(device=device, dtype=torch.float32)
print("Preloaded train/test grids onto GPU VRAM:", tuple(sf_tr_gpu.shape), tuple(sf_te_gpu.shape))
"""),
        code_cell("""# Cell 3: Fast GPU-preloaded training (sub_jepa_1step vs sigreg_1step, 3 seeds) + Real Closed-Loop Visual CEM Planning!
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

class SpatialPatchAdapter(nn.Module):
    def __init__(self, in_ch: int = 64, latent_dim: int = 16, num_kp: int = 24):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.pool_conv = nn.Sequential(nn.Conv2d(in_ch, 16, kernel_size=1), nn.SiLU(), nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(2 * num_kp + 64, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, latent_dim))
        coords = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, x):
        N = x.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        logits = self.conv(torch.cat([x, xy], dim=1))
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        kp = torch.cat([(probs * xy[:, 0:1]).sum(dim=(2, 3)), (probs * xy[:, 1:2]).sum(dim=(2, 3))], dim=-1)
        return self.head(torch.cat([kp, self.pool_conv(x)], dim=-1))

class ActionPredictor(nn.Module):
    def __init__(self, latent_dim: int = 16, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim),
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

@torch.no_grad()
def cem_plan_latent(predictor, z_curr, z_goal, horizon=8, n_samples=256, top_k=32, iters=3):
    # Pure latent-space CEM planning (minimizes terminal + terminal-weighted latent L2 distance to z_goal)
    mu = torch.zeros(horizon, 2, device=z_curr.device)
    std = torch.full((horizon, 2), ACTION_SCALE * 0.8, device=z_curr.device)
    z0 = z_curr.expand(n_samples, -1)
    zg = z_goal.expand(n_samples, -1)
    for _ in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, horizon, 2, device=z_curr.device)).clamp(-ACTION_SCALE, ACTION_SCALE)
        z = z0
        cost = torch.zeros(n_samples, device=z_curr.device)
        for h in range(horizon):
            z = predictor(z, acts[:, h])
            # Weight later steps + terminal state so planner arrives AND settles at goal
            w_h = 1.0 if h < horizon - 1 else 3.0
            cost = cost + w_h * ((z - zg) ** 2).mean(dim=-1)
        elite_idx = torch.topk(cost, k=top_k, largest=False).indices
        elites = acts[elite_idx]
        mu = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
    return mu[0].cpu().numpy()

def cem_plan_true_physics(s_curr, s_goal, rng, horizon=8, n_samples=256, top_k=32, iters=3):
    mu = np.zeros((horizon, 2), dtype=np.float32)
    std = np.full((horizon, 2), ACTION_SCALE * 0.8, dtype=np.float32)
    for _ in range(iters):
        acts = np.clip(mu[None] + std[None] * rng.normal(size=(n_samples, horizon, 2)).astype(np.float32), -ACTION_SCALE, ACTION_SCALE)
        s = np.repeat(s_curr[None], n_samples, axis=0)
        cost = np.zeros(n_samples, dtype=np.float32)
        for h in range(horizon):
            s = step_physics(s, acts[:, h])
            w_h = 1.0 if h < horizon - 1 else 3.0
            # Match full state [x, y, vx=0, vy=0] to goal
            cost += w_h * np.sum((s[:, :2] - s_goal[None, :2]) ** 2 + 0.15 * (s[:, 2:] ** 2), axis=-1)
        elites = acts[np.argsort(cost)[:top_k]]
        mu = elites.mean(axis=0)
        std = np.maximum(elites.std(axis=0), 0.05)
    return mu[0]

# Fixed 25 evaluation tasks (start state, goal state, live drift phase, MISMATCHED goal drift phase!)
EVAL_TASKS = 25
PLAN_STEPS = 15
SUCCESS_RAD = 0.35
eval_rng = np.random.default_rng(2026)
tasks = []
for _ in range(EVAL_TASKS):
    s0 = np.array([eval_rng.uniform(-1.5, 1.5), eval_rng.uniform(-1.5, 1.5), eval_rng.uniform(-0.3, 0.3), eval_rng.uniform(-0.3, 0.3)], dtype=np.float32)
    sg = np.array([eval_rng.uniform(-1.5, 1.5), eval_rng.uniform(-1.5, 1.5), 0.0, 0.0], dtype=np.float32)
    # Ensure nontrivial distance >= 1.0
    while np.linalg.norm(s0[:2] - sg[:2]) < 1.0:
        sg[:2] = eval_rng.uniform(-1.5, 1.5, size=2)
    phase_live = eval_rng.uniform(0, 2 * np.pi, size=4).astype(np.float32)
    phase_goal = eval_rng.uniform(0, 2 * np.pi, size=4).astype(np.float32)  # Intentionally mismatched!
    n_goal = eval_rng.normal(0, 1.0, size=8).astype(np.float32)
    n_live_seq = eval_rng.normal(0, 1.0, size=(PLAN_STEPS + 1, 8)).astype(np.float32)
    tasks.append((s0, sg, phase_live, phase_goal, n_goal, n_live_seq))

# Pre-encode the 25 goal images once through frozen Meta I-JEPA -> PCA-64 on GPU!
goal_frames = np.stack([render_single_frame(t[1], np.sin(t[3]), t[4]) for t in tasks], axis=0)
goal_p64_gpu = encode_frames_to_pca64(goal_frames, pca_mean_gpu, pca_proj_gpu)  # (25, 64, 16, 16)

def eval_controller(name, seed, adapter=None, predictor=None):
    rng = np.random.default_rng(100 + seed)
    init_dists, final_dists, min_dists, successes = [], [], [], []
    trajs = []  # store first 6 episodes for visualization
    for idx, (s0, sg, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(tasks):
        s = s0.copy()
        path = [s[:2].copy()]
        init_dists.append(float(np.linalg.norm(s[:2] - sg[:2])))
        if adapter is not None:
            with torch.no_grad():
                z_goal = adapter(goal_p64_gpu[idx:idx+1])

        for t in range(PLAN_STEPS):
            if name == "random_policy":
                a = rng.uniform(-ACTION_SCALE, ACTION_SCALE, size=2).astype(np.float32)
            elif name == "true_physics_oracle":
                a = cem_plan_true_physics(s, sg, rng)
            else:
                d_t = np.sin(phase_live + DRIFT_FREQ * t)
                frame = render_single_frame(s, d_t, n_live_seq[t])[None]
                p64 = encode_frames_to_pca64(frame, pca_mean_gpu, pca_proj_gpu)
                with torch.no_grad():
                    z_t = adapter(p64)
                a = cem_plan_latent(predictor, z_t, z_goal)
            s = step_physics(s, a)
            path.append(s[:2].copy())

        path = np.stack(path, axis=0)
        dists = np.linalg.norm(path - sg[None, :2], axis=-1)
        final_dists.append(float(dists[-1]))
        min_dists.append(float(dists.min()))
        successes.append(float(dists[-1] <= SUCCESS_RAD))
        if idx < 6:
            trajs.append((s0[:2].copy(), sg[:2].copy(), path))
    return {
        "controller": name, "seed": seed,
        "init_dist": round(float(np.mean(init_dists)), 4),
        "final_dist": round(float(np.mean(final_dists)), 4),
        "min_dist": round(float(np.mean(min_dists)), 4),
        "dist_reduction_pct": round(100.0 * (1.0 - float(np.mean(final_dists)) / float(np.mean(init_dists))), 2),
        "success_rate": round(float(np.mean(successes)), 4),
    }, trajs

rows = []
saved_trajs = {}

# Evaluate non-learned baselines once (seed 0..2 for RNG variance)
for base_name in ["random_policy", "true_physics_oracle"]:
    for seed in [0, 1, 2]:
        res, trajs = eval_controller(base_name, seed)
        print(res)
        rows.append(res)
        if seed == 0:
            saved_trajs[base_name] = trajs

# Train & evaluate visual world-model CEM controllers (GPU-preloaded -> ~3s per run!)
EPOCHS = 90
BATCH = 16
for seed in [0, 1, 2]:
    for method in ["sub_jepa_1step", "sigreg_1step"]:
        t_run = time.time()
        set_seed(seed)
        D = 16
        adapter = SpatialPatchAdapter(in_ch=64, latent_dim=D, num_kp=24).to(device)
        predictor = ActionPredictor(D, 2, 128).to(device)
        idm_head = IDMHead(D, 2, 64).to(device)
        proj_mats = torch.stack([torch.linalg.qr(torch.randn(D, 4, device=device))[0][:, :4] for _ in range(8)], dim=0)
        params = list(adapter.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        use_sigreg = (method == "sigreg_1step")
        for ep in range(EPOCHS):
            adapter.train(); predictor.train(); idm_head.train()
            perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, BATCH):
                idx = perm[i:i+BATCH]
                grid = sf_tr_gpu[idx]  # Already on GPU!
                act = ac_tr_gpu[idx]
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
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

        train_sec = time.time() - t_run
        adapter.eval(); predictor.eval()
        res, trajs = eval_controller(f"{method}_cem", seed, adapter=adapter, predictor=predictor)
        res["train_sec"] = round(train_sec, 1)
        print(res)
        rows.append(res)
        if seed == 0:
            saved_trajs[f"{method}_cem"] = trajs

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, "colab_v9a_cem_summary.csv"), index=False)
print("\\n=== Mean across 3 seeds (v9A Closed-Loop Visual CEM Planning, 25 Goals x 15 Steps) ===")
print(df.groupby("controller").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 4: Plot v9A CEM Bar Dashboard + 6-Episode Closed-Loop Visual Trajectories
order = ["random_policy", "sub_jepa_1step_cem", "sigreg_1step_cem", "true_physics_oracle"]
agg = df.groupby("controller").mean(numeric_only=True).reindex(order)
colors = ["#9ca3af", "#264653", "#e76f51", "#2a9d8f"]

fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
fig.suptitle("JEPA v9A: Closed-Loop Visual CEM Planning (Frozen Meta I-JEPA 16x16 + Mismatched Goal Clutter)", fontsize=13, fontweight="bold")
for ax, (col, title) in zip(axes, [
    ("final_dist", "Final Distance to Goal (lower better)"),
    ("dist_reduction_pct", "Distance Reduction % (higher better)"),
    ("success_rate", f"Success Rate (final dist <= {SUCCESS_RAD}, higher better)"),
]):
    agg[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#111827")
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", rotation=22, labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v9a_cem_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()

# 6-episode 2D closed-loop trajectories (Seed 0)
fig2, axes2 = plt.subplots(2, 3, figsize=(14, 9))
fig2.suptitle("Closed-Loop Visual CEM Trajectories (Seed 0 — Live Camera Pixels + Mismatched Goal Background/Clutter)", fontsize=12, fontweight="bold")
styles = {
    "random_policy": ("#9ca3af", ":", "Random"),
    "sub_jepa_1step_cem": ("#264653", "--", "sub_jepa_1step CEM"),
    "sigreg_1step_cem": ("#e76f51", "-", "sigreg_1step CEM"),
    "true_physics_oracle": ("#2a9d8f", "-.", "True Physics Oracle"),
}
for ep_i, ax in enumerate(axes2.flat):
    for ctrl, (col, ls, lbl) in styles.items():
        s0_xy, sg_xy, path = saved_trajs[ctrl][ep_i]
        ax.plot(path[:, 0], path[:, 1], color=col, linestyle=ls, linewidth=2.0, label=lbl)
        ax.scatter(path[-1, 0], path[-1, 1], color=col, s=36, zorder=5)
    ax.scatter(s0_xy[0], s0_xy[1], color="#111827", marker="o", s=70, label="Start", zorder=6)
    ax.scatter(sg_xy[0], sg_xy[1], color="#f59e0b", marker="*", s=160, edgecolor="#111827", label="Goal", zorder=7)
    circle = plt.Circle(sg_xy, SUCCESS_RAD, color="#f59e0b", fill=False, linestyle="--", alpha=0.6)
    ax.add_patch(circle)
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(-2.3, 2.3); ax.set_aspect("equal")
    ax.set_title(f"Goal Task #{ep_i + 1}", fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.3)
    if ep_i == 0:
        ax.legend(fontsize=7.5, loc="best")
plt.tight_layout()
traj_path = os.path.join(OUT_DIR, "colab_v9a_trajectories.png")
plt.savefig(traj_path, dpi=150)
plt.show()
print("Saved:", dash_path, "and", traj_path)
"""),
        code_cell("""# Cell 5: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v9A CEM planning artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v9a_colab_cem_planning.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
