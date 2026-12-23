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
        md_cell("""# JEPA v9B-2 — Fast PushT Surgical Ablation: Killing the Global-Pool Drift Backdoor + Diagnosing Orientation

**Zero Re-Extraction Wait (~90–120s total on Colab L4):** Reuses the existing `results_v9b/cached_pusht_ijepa_spatial.pt` (`242 MB`) already on Drive!

**Two Falsifiable Hypotheses Tested Directly Against v9B Failures:**
1. **Drift Backdoor Hypothesis:** In v9B, `sigreg_1step` leaked `0.438` sinusoidal background drift because `SpatialPatchAdapter` concatenated a global `2×2` average-pooling branch (`pool_conv`) beside the Spatial-Softmax keypoints. Deleting `pool_conv` (**`pure_softmax_no_pool`**) should slash `drift_leak_r2` dramatically (target `<= 0.15`) AND boost closed-loop visual CEM pushing under mismatched goal backgrounds!
2. **Rotation Blindness Hypothesis:** In v9B, `block_ori_r2 (cos θ, sin θ)` was `-0.02`. Is rotation missing because (a) 1st-order Spatial-Softmax centroids discard spatial tilt/elongation, (b) it is encoded *nonlinearly* in keypoint pairs, or (c) frozen `16×16` ViT-H/14 patches fundamentally lose 13-pixel stem orientation?
   - We test **`pure_softmax_moments`** (1st moments `μ_x, μ_y` + 2nd central spatial inertia moments `σ_xx, σ_yy, σ_xy`, zero `pool_conv`!) AND evaluate **Linear R² (`cos θ, sin θ`)**, **2θ Linear R² (`cos 2θ, sin 2θ`)**, and **MLP Probe R²** on both the raw frozen I-JEPA cache and all 3 adapter arms!

**3 Controlled Arms (Exact same `sigreg_1step`, `D = 16`, `λ = 0.10`, `L_idm = 0.50`, `L_eng = 0.05`, 100 epochs, 3 seeds):**
1. `with_pool_baseline` — Exact v9B `SpatialPatchAdapter` (24 keypoints + `2×2` global `pool_conv`)
2. `pure_softmax_no_pool` — **Zero global pool**; pure Spatial-Softmax (32 keypoints -> 64D -> 16D)
3. `pure_softmax_moments` — **Zero global pool**; pure Spatial-Softmax (24 keypoints × `[μ_x, μ_y, σ_xx, σ_yy, σ_xy]` -> 120D -> 16D)
"""),
        code_cell("""# Cell 1: GPU check, clean dependency check, and Drive mount
import os, math, time, random, importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> L4 or A100.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

if importlib.util.find_spec("transformers") is None:
    get_ipython().system('pip -q install "transformers>=4.46.0,<5.0.0"')
if importlib.util.find_spec("pymunk") is None:
    get_ipython().system('pip -q install "pymunk>=6.6.0"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import pymunk
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
V9B_CACHE = os.path.join(DRIVE_ROOT, "results_v9b", "cached_pusht_ijepa_spatial.pt")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v9b2")
os.makedirs(OUT_DIR, exist_ok=True)

if not os.path.exists(V9B_CACHE):
    raise FileNotFoundError(f"Expected cached PushT spatial grids at {V9B_CACHE}. Run v9B first!")
print("Reusing PushT cache:", V9B_CACHE, "| Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Load cached PushT 16x16 spatial grids onto GPU + run raw-cache Linear vs MLP orientation ceiling check
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
MODEL_ID = "facebook/ijepa_vith14_1k"
TRAIN_EPS = 150
TEST_EPS = 50
EP_LEN = 25
IMG_SIZE = 224
PCA_DIM = 64
ARENA_HALF = 1.80
AGENT_LIMIT = 1.55
STEP_SCALE = 0.28
DT_STEP = 0.20
SUBSTEPS = 10
AGENT_RAD = 0.17

t0 = time.time()
cache = torch.load(V9B_CACHE, map_location="cpu", weights_only=False)
pca_mean_gpu = cache["pca_mean"].to(device=device, dtype=torch.float32)
pca_proj_gpu = cache["pca_proj"].to(device=device, dtype=torch.float32)
sf_tr_gpu = torch.from_numpy(cache["spatial_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_tr_gpu = torch.from_numpy(cache["actions"][:TRAIN_EPS]).to(device=device, dtype=torch.float32)
sf_te_gpu = torch.from_numpy(cache["spatial_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(cache["actions"][TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_np = cache["states"][:TRAIN_EPS]
st_te_np = cache["states"][TRAIN_EPS:]
dr_te_np = cache["drifts"][TRAIN_EPS:]
no_te_np = cache["noises"][TRAIN_EPS:]
ac_te_np = cache["actions"][TRAIN_EPS:]
print(f"Loaded cache onto GPU in {time.time() - t0:.1f}s:", tuple(sf_tr_gpu.shape), tuple(sf_te_gpu.shape))

# Diagnostic: How much orientation signal (cos/sin θ vs cos/sin 2θ, Linear vs MLP) exists in raw frozen I-JEPA 4x4 grid?
def ori_2theta(st_arr):
    c, s = st_arr[..., 4], st_arr[..., 5]
    return np.stack([c*c - s*s, 2.0*c*s], axis=-1)

raw_tr_4x4 = F.adaptive_avg_pool2d(sf_tr_gpu.reshape(-1, PCA_DIM, 16, 16), (4, 4)).reshape(TRAIN_EPS * (EP_LEN + 1), -1).cpu().numpy()
raw_te_4x4 = F.adaptive_avg_pool2d(sf_te_gpu.reshape(-1, PCA_DIM, 16, 16), (4, 4)).reshape(TEST_EPS * (EP_LEN + 1), -1).cpu().numpy()
Str = st_tr_np.reshape(-1, 6)
Ste = st_te_np.reshape(-1, 6)

raw_ori_lin = Ridge(alpha=10.0).fit(raw_tr_4x4, Str[:, 4:6]).score(raw_te_4x4, Ste[:, 4:6])
raw_ori2_lin = Ridge(alpha=10.0).fit(raw_tr_4x4, ori_2theta(Str)).score(raw_te_4x4, ori_2theta(Ste))
raw_ori_mlp = MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=80, early_stopping=True, random_state=0).fit(raw_tr_4x4, Str[:, 4:6]).score(raw_te_4x4, Ste[:, 4:6])
print(f"Raw Frozen I-JEPA 4x4 Grid Orientation Ceiling -> Linear cos/sin: {raw_ori_lin:.4f} | Linear cos2/sin2: {raw_ori2_lin:.4f} | MLP cos/sin: {raw_ori_mlp:.4f}")
"""),
        code_cell("""# Cell 3: Train 3 Controlled Adapter Arms with sigreg_1step (3 seeds) + Full Probes (Drift, Ori Linear/MLP, Rollout)
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

class AdapterWithPool(nn.Module):
    # Exact v9B baseline (Spatial-Softmax 24 kp + 2x2 global pool_conv)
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

class AdapterPureSoftmax(nn.Module):
    # ZERO global pooling backdoor: outputs ONLY normalized (x, y) coordinates of 32 learned spatial keypoints!
    def __init__(self, in_ch: int = 64, latent_dim: int = 16, num_kp: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.head = nn.Sequential(nn.Linear(2 * num_kp, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, latent_dim))
        coords = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, x):
        N = x.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        logits = self.conv(torch.cat([x, xy], dim=1))
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        kp = torch.cat([(probs * xy[:, 0:1]).sum(dim=(2, 3)), (probs * xy[:, 1:2]).sum(dim=(2, 3))], dim=-1)
        return self.head(kp)

class AdapterPureSoftmaxMoments(nn.Module):
    # ZERO global pooling backdoor: 1st moments (mu_x, mu_y) + 2nd central inertia moments (var_x, var_y, cov_xy) per keypoint!
    def __init__(self, in_ch: int = 64, latent_dim: int = 16, num_kp: int = 24):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.head = nn.Sequential(nn.Linear(5 * num_kp, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, latent_dim))
        coords = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, x):
        N = x.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        xx = xy[:, 0:1]
        yy = xy[:, 1:2]
        logits = self.conv(torch.cat([x, xy], dim=1))
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        mu_x = (probs * xx).sum(dim=(2, 3))
        mu_y = (probs * yy).sum(dim=(2, 3))
        dx = xx - mu_x.unsqueeze(-1).unsqueeze(-1)
        dy = yy - mu_y.unsqueeze(-1).unsqueeze(-1)
        var_x = (probs * dx * dx).sum(dim=(2, 3))
        var_y = (probs * dy * dy).sum(dim=(2, 3))
        cov_xy = (probs * dx * dy).sum(dim=(2, 3))
        feats = torch.cat([mu_x, mu_y, var_x, var_y, cov_xy], dim=-1)
        return self.head(feats)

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

def compute_rankme(z_np, eps=1e-7):
    zc = z_np - z_np.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))

def ridge_r2(X_tr, y_tr, X_te, y_te):
    return float(Ridge(alpha=1.0).fit(X_tr, y_tr).score(X_te, y_te))

@torch.no_grad()
def eval_arm(adapter, predictor, horizon=10):
    adapter.eval(); predictor.eval()
    B_tr, Tp1, C_, H_, W_ = sf_tr_gpu.shape
    B_te = sf_te_gpu.shape[0]
    z_tr = adapter(sf_tr_gpu.reshape(-1, C_, H_, W_)).reshape(B_tr, Tp1, -1).cpu().numpy()
    z_te_t = adapter(sf_te_gpu.reshape(-1, C_, H_, W_)).reshape(B_te, Tp1, -1)
    z_te = z_te_t.cpu().numpy()

    Ztr = z_tr.reshape(-1, z_tr.shape[-1])
    Zte = z_te.reshape(-1, z_te.shape[-1])
    Dte = dr_te_np.reshape(-1, 4)
    Nte = no_te_np.reshape(-1, 8)

    reg_agent = Ridge(alpha=1.0).fit(Ztr, Str[:, 0:2])
    reg_bpos = Ridge(alpha=1.0).fit(Ztr, Str[:, 2:4])
    reg_bori = Ridge(alpha=1.0).fit(Ztr, Str[:, 4:6])
    reg_bori2 = Ridge(alpha=1.0).fit(Ztr, ori_2theta(Str))
    mlp_bori = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=120, early_stopping=True, random_state=0).fit(Ztr, Str[:, 4:6])

    PZtr = np.concatenate([z_tr[:, :-1], z_tr[:, 1:]], axis=-1).reshape(-1, 2 * z_tr.shape[-1])
    PZte = np.concatenate([z_te[:, :-1], z_te[:, 1:]], axis=-1).reshape(-1, 2 * z_te.shape[-1])
    idm_r2 = ridge_r2(PZtr, cache["actions"][:TRAIN_EPS].reshape(-1, 2), PZte, ac_te_np.reshape(-1, 2))

    sp = int(0.7 * len(Zte))
    drift_r2 = ridge_r2(Zte[:sp], Dte[:sp], Zte[sp:], Dte[sp:])
    noise_r2 = ridge_r2(Zte[:sp], Nte[:sp], Zte[sp:], Nte[sp:])

    z_var = float(np.var(Zte, axis=0).mean()) + 1e-8
    z_roll = z_te_t[:, 0]
    step_mses, bpos_step_r2s = [], []
    for h in range(horizon):
        z_roll = predictor(z_roll, ac_te_gpu[:, h])
        step_mses.append(float(((z_roll - z_te_t[:, h + 1]) ** 2).mean().item()))
        bpos_step_r2s.append(float(reg_bpos.score(z_roll.cpu().numpy(), st_te_np[:, h + 1, 2:4])))

    return {
        "rankme": round(compute_rankme(Zte), 3),
        "agent_pos_r2": round(float(reg_agent.score(Zte, Ste[:, 0:2])), 4),
        "block_pos_r2": round(float(reg_bpos.score(Zte, Ste[:, 2:4])), 4),
        "block_ori_lin_r2": round(float(reg_bori.score(Zte, Ste[:, 4:6])), 4),
        "block_ori_2th_r2": round(float(reg_bori2.score(Zte, ori_2theta(Ste))), 4),
        "block_ori_mlp_r2": round(float(mlp_bori.score(Zte, Ste[:, 4:6])), 4),
        "idm_probe_r2": round(idm_r2, 4),
        "drift_leak_r2": round(drift_r2, 4),
        "distractor_leak_r2": round(noise_r2, 4),
        "rollout_nmse_h10": round(float(np.mean(step_mses)) / z_var, 4),
        "rollout_bpos_r2_avg10": round(float(np.mean(bpos_step_r2s)), 4),
        "rollout_bpos_r2_step10": round(float(bpos_step_r2s[-1]), 4),
    }

ADAPTER_BUILDERS = {
    "with_pool_baseline": lambda: AdapterWithPool(in_ch=PCA_DIM, latent_dim=16, num_kp=24),
    "pure_softmax_no_pool": lambda: AdapterPureSoftmax(in_ch=PCA_DIM, latent_dim=16, num_kp=32),
    "pure_softmax_moments": lambda: AdapterPureSoftmaxMoments(in_ch=PCA_DIM, latent_dim=16, num_kp=24),
}

EPOCHS = 100
BATCH = 16
probe_rows = []
trained_models = {}

for seed in [0, 1, 2]:
    for arm_name, builder in ADAPTER_BUILDERS.items():
        t_run = time.time()
        set_seed(seed)
        adapter = builder().to(device)
        predictor = ActionPredictor(16, 2, 128).to(device)
        idm_head = IDMHead(16, 2, 64).to(device)
        params = list(adapter.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        for ep in range(EPOCHS):
            adapter.train(); predictor.train(); idm_head.train()
            perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, BATCH):
                idx = perm[i:i+BATCH]
                grid = sf_tr_gpu[idx]
                act = ac_tr_gpu[idx]
                B, Tp1, C_, H_, W_ = grid.shape
                z_all = adapter(grid.reshape(-1, C_, H_, W_)).reshape(B, Tp1, 16)
                z_t = z_all[:, :-1].reshape(-1, 16)
                z_next = z_all[:, 1:].reshape(-1, 16)
                a_t = act.reshape(-1, 2)

                loss = (
                    F.mse_loss(predictor(z_t, a_t), z_next.detach())
                    + 0.10 * lejepa_sigreg_loss(z_t, num_slices=256)
                    + 0.50 * F.mse_loss(idm_head(z_t, z_next), a_t)
                    + 0.05 * energy_anchor_loss(z_t)
                )
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

        train_sec = round(time.time() - t_run, 1)
        m = eval_arm(adapter, predictor, horizon=10)
        m.update({"arm": arm_name, "seed": seed, "train_sec": train_sec})
        print(m)
        probe_rows.append(m)
        trained_models[(arm_name, seed)] = (adapter, predictor)

df_probes = pd.DataFrame(probe_rows)
df_probes.to_csv(os.path.join(OUT_DIR, "colab_v9b2_probes.csv"), index=False)
print("\\n=== v9B-2 PushT Surgical Ablation Means (3 seeds) ===")
print(df_probes.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 4: Closed-Loop Visual CEM Pushing Evaluation (Exact Same 15 Mismatched-Clutter PushT Goals as v9B!)
grid_1d = np.linspace(-2.0, 2.0, IMG_SIZE, dtype=np.float32)
YY, XX = np.meshgrid(grid_1d, grid_1d, indexing="ij")
PATCH_P = 40
PATCH_COORDS = [(0, 0), (0, IMG_SIZE - PATCH_P), (IMG_SIZE - PATCH_P, 0), (IMG_SIZE - PATCH_P, IMG_SIZE - PATCH_P)]
DRIFT_FREQ = np.array([0.07, 0.11, 0.15, 0.19], dtype=np.float32)
T_BAR_LOCAL = np.array([[-0.42, 0.12], [0.42, 0.12], [0.42, 0.34], [-0.42, 0.34]], dtype=np.float32)
T_STEM_LOCAL = np.array([[-0.12, -0.44], [0.12, -0.44], [0.12, 0.12], [-0.12, 0.12]], dtype=np.float32)

class PushTWorld:
    def __init__(self, ax, ay, tx, ty, theta):
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 0.02
        w = ARENA_HALF
        for p1, p2 in [((-w, -w), (w, -w)), ((w, -w), (w, w)), ((w, w), (-w, w)), ((-w, w), (-w, -w))]:
            seg = pymunk.Segment(self.space.static_body, p1, p2, 0.05)
            seg.elasticity = 0.2; seg.friction = 0.5
            self.space.add(seg)
        mass = 1.0
        self.t_body = pymunk.Body(mass, pymunk.moment_for_box(mass, (0.84, 0.78)))
        self.t_body.position = (float(tx), float(ty)); self.t_body.angle = float(theta)
        bar_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_BAR_LOCAL])
        stem_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_STEM_LOCAL])
        for sh in (bar_shape, stem_shape):
            sh.friction = 0.65; sh.elasticity = 0.10
        self.space.add(self.t_body, bar_shape, stem_shape)
        self.agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.agent_body.position = (float(ax), float(ay))
        self.agent_shape = pymunk.Circle(self.agent_body, AGENT_RAD)
        self.agent_shape.friction = 0.65; self.agent_shape.elasticity = 0.05
        self.space.add(self.agent_body, self.agent_shape)

    def get_state(self):
        ax, ay = self.agent_body.position
        tx, ty = self.t_body.position
        th = self.t_body.angle
        return np.array([ax, ay, tx, ty, math.cos(th), math.sin(th)], dtype=np.float32)

    def step(self, action):
        ax, ay = self.agent_body.position
        tgt_x = float(np.clip(ax + float(action[0]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
        tgt_y = float(np.clip(ay + float(action[1]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
        self.agent_body.velocity = ((tgt_x - ax) / DT_STEP, (tgt_y - ay) / DT_STEP)
        dt_sub = DT_STEP / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.space.step(dt_sub)
        self.agent_body.velocity = (0.0, 0.0)
        self.t_body.velocity = (self.t_body.velocity.x * 0.15, self.t_body.velocity.y * 0.15)
        self.t_body.angular_velocity *= 0.15
        return self.get_state()

def world_to_px(xy_arr):
    span = IMG_SIZE - 24
    u = 12.0 + (xy_arr[..., 0] + ARENA_HALF) / (2.0 * ARENA_HALF) * span
    v = 12.0 + (ARENA_HALF - xy_arr[..., 1]) / (2.0 * ARENA_HALF) * span
    return np.stack([u, v], axis=-1)

def render_pusht_frame(state6, d4, n8):
    bg_r = 0.20 + 0.13 * np.sin(1.2 * XX + 2.0 * d4[0]) * (0.5 + 0.5 * d4[1])
    bg_g = 0.22 + 0.13 * np.cos(1.2 * YY + 2.0 * d4[2])
    bg_b = 0.24 + 0.13 * np.sin(0.9 * (XX + YY) + 2.0 * d4[3])
    frame = np.stack([bg_r, bg_g, bg_b], axis=-1)
    n_clip = np.clip(0.5 + 0.35 * n8, 0.0, 1.0)
    for idx, (r0, c0) in enumerate(PATCH_COORDS):
        frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 0] = n_clip[2 * idx]
        frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 1] = n_clip[2 * idx + 1]
        frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 2] = 0.5 * (n_clip[2 * idx] + n_clip[2 * idx + 1])
    img = Image.fromarray((np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    ax, ay, tx, ty, cth, sth = [float(v) for v in state6]
    rot = np.array([[cth, -sth], [sth, cth]], dtype=np.float32)
    bar_px = [tuple(p) for p in world_to_px((T_BAR_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    stem_px = [tuple(p) for p in world_to_px((T_STEM_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    draw.polygon(stem_px, fill=(212, 118, 72), outline=(28, 22, 18))
    draw.polygon(bar_px, fill=(246, 174, 45), outline=(28, 22, 18))
    a_px = world_to_px(np.array([ax, ay], dtype=np.float32))
    r_px = AGENT_RAD / (2.0 * ARENA_HALF) * (IMG_SIZE - 24)
    draw.ellipse([a_px[0]-r_px, a_px[1]-r_px, a_px[0]+r_px, a_px[1]+r_px], fill=(42, 165, 245), outline=(245, 250, 255), width=2)
    draw.ellipse([a_px[0]-r_px*0.35, a_px[1]-r_px*0.35, a_px[0]+r_px*0.35, a_px[1]+r_px*0.35], fill=(220, 248, 255))
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)

def sample_safe_init(rng):
    tx = float(rng.uniform(-0.85, 0.85)); ty = float(rng.uniform(-0.85, 0.85))
    th = float(rng.uniform(-math.pi, math.pi)); ang = float(rng.uniform(0, 2 * math.pi))
    dist = float(rng.uniform(0.55, 0.90))
    ax = float(np.clip(tx + dist * math.cos(ang), -AGENT_LIMIT, AGENT_LIMIT))
    ay = float(np.clip(ty + dist * math.sin(ang), -AGENT_LIMIT, AGENT_LIMIT))
    return ax, ay, tx, ty, th

print(f"Loading frozen {MODEL_ID} ({amp_dtype}) for live CEM visual encoding...")
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
backbone = AutoModel.from_pretrained(MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in backbone.parameters():
    p_.requires_grad = False
img_mean = torch.tensor(processor.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
img_std = torch.tensor(processor.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

@torch.no_grad()
def encode_frames_to_pca64(frames_np):
    x = torch.from_numpy(frames_np).to(device=device, dtype=amp_dtype)
    x = (x - img_mean) / img_std
    out = backbone(pixel_values=x).last_hidden_state
    if out.shape[1] == 257:
        out = out[:, 1:]
    N_, P_, D_b = out.shape
    G = int(math.isqrt(P_))
    return ((out.float() - pca_mean_gpu) @ pca_proj_gpu).reshape(N_, G, G, PCA_DIM).permute(0, 3, 1, 2).contiguous()

@torch.no_grad()
def cem_plan_pusht(predictor, z_curr, z_goal, horizon=8, n_samples=256, top_k=32, iters=3):
    mu = torch.zeros(horizon, 2, device=z_curr.device)
    std = torch.full((horizon, 2), 0.75, device=z_curr.device)
    z0 = z_curr.expand(n_samples, -1)
    zg = z_goal.expand(n_samples, -1)
    for _ in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, horizon, 2, device=z_curr.device)).clamp(-1.0, 1.0)
        z = z0
        cost = torch.zeros(n_samples, device=z_curr.device)
        for h in range(horizon):
            z = predictor(z, acts[:, h])
            w_h = 1.0 if h < horizon - 1 else 3.0
            cost = cost + w_h * ((z - zg) ** 2).mean(dim=-1)
        elites = acts[torch.topk(cost, k=top_k, largest=False).indices]
        mu = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
    return mu[0].cpu().numpy()

# Exact same RNG seed (2026) and 15 tasks as v9B for apples-to-apples comparison!
CEM_TASKS = 15
PLAN_STEPS = 20
cem_rng = np.random.default_rng(2026)
pusht_tasks = []
while len(pusht_tasks) < CEM_TASKS:
    ax0, ay0, tx0, ty0, th0 = sample_safe_init(cem_rng)
    sim = PushTWorld(ax0, ay0, tx0, ty0, th0)
    st0 = sim.get_state()
    push_vec = st0[2:4] - st0[0:2]
    push_dir = push_vec / (float(np.linalg.norm(push_vec)) + 1e-6)
    for _ in range(10):
        a = np.clip(push_dir + cem_rng.normal(0.0, 0.25, size=2), -1.0, 1.0).astype(np.float32)
        st_g = sim.step(a)
    if float(np.linalg.norm(st0[2:4] - st_g[2:4])) >= 0.35:
        phase_live = cem_rng.uniform(0, 2 * math.pi, size=4).astype(np.float32)
        phase_goal = cem_rng.uniform(0, 2 * math.pi, size=4).astype(np.float32)
        n_goal = cem_rng.normal(0, 1.0, size=8).astype(np.float32)
        n_live_seq = cem_rng.normal(0, 1.0, size=(PLAN_STEPS + 1, 8)).astype(np.float32)
        pusht_tasks.append(((ax0, ay0, tx0, ty0, th0), st_g, phase_live, phase_goal, n_goal, n_live_seq))

goal_frames = np.stack([render_pusht_frame(t[1], np.sin(t[3]), t[4]) for t in pusht_tasks], axis=0)
goal_p64_gpu = encode_frames_to_pca64(goal_frames)

cem_rows = []
for seed in [0, 1, 2]:
    for arm_name in ADAPTER_BUILDERS.keys():
        ad, pr = trained_models[(arm_name, seed)]
        ad.eval(); pr.eval()
        init_bdists, final_bdists, min_bdists, final_adists, ori_errs = [], [], [], [], []
        for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(pusht_tasks):
            world = PushTWorld(*init_cfg)
            st = world.get_state()
            init_bdists.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            bdist_hist = [init_bdists[-1]]
            with torch.no_grad():
                z_goal = ad(goal_p64_gpu[idx:idx+1])
            for t in range(PLAN_STEPS):
                d_t = np.sin(phase_live + DRIFT_FREQ * t)
                p64 = encode_frames_to_pca64(render_pusht_frame(st, d_t, n_live_seq[t])[None])
                with torch.no_grad():
                    z_t = ad(p64)
                st = world.step(cem_plan_pusht(pr, z_t, z_goal))
                bdist_hist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            final_bdists.append(bdist_hist[-1])
            min_bdists.append(min(bdist_hist))
            final_adists.append(float(np.linalg.norm(st[0:2] - st_g[0:2])))
            th_cur = math.atan2(st[5], st[4]); th_g = math.atan2(st_g[5], st_g[4])
            ori_errs.append(abs(math.degrees(math.atan2(math.sin(th_cur - th_g), math.cos(th_cur - th_g)))))
        mean_init, mean_final = float(np.mean(init_bdists)), float(np.mean(final_bdists))
        res = {
            "arm": arm_name, "seed": seed,
            "init_block_dist": round(mean_init, 4),
            "final_block_dist": round(mean_final, 4),
            "min_block_dist": round(float(np.mean(min_bdists)), 4),
            "block_dist_reduction_pct": round(100.0 * (1.0 - mean_final / mean_init), 2),
            "final_agent_dist": round(float(np.mean(final_adists)), 4),
            "final_ori_err_deg": round(float(np.mean(ori_errs)), 2),
        }
        print(res)
        cem_rows.append(res)

df_cem = pd.DataFrame(cem_rows)
df_cem.to_csv(os.path.join(OUT_DIR, "colab_v9b2_cem.csv"), index=False)
print("\\n=== v9B-2 Closed-Loop Visual CEM Pushing Means (3 seeds, 15 Tasks x 20 Steps) ===")
print(df_cem.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot v9B-2 Drift-Elimination & Orientation Diagnostic Dashboard
order = ["with_pool_baseline", "pure_softmax_no_pool", "pure_softmax_moments"]
agg_p = df_probes.groupby("arm").mean(numeric_only=True).reindex(order)
agg_c = df_cem.groupby("arm").mean(numeric_only=True).reindex(order)
colors = ["#264653", "#2a9d8f", "#e76f51"]

fig, axes = plt.subplots(2, 4, figsize=(21, 9.2))
fig.suptitle("JEPA v9B-2: Killing Global-Pool Drift Backdoor + Spatial Inertia Moments on PushT (sigreg_1step)", fontsize=14, fontweight="bold")

specs = [
    ("drift_leak_r2", "Background Drift Leak R² (LOWER better!)", 0.15),
    ("distractor_leak_r2", "Corner Clutter Leak R² (lower better)", 0.10),
    ("block_pos_r2", "T-Block Pos R² (higher better)", 0.97),
    ("block_ori_mlp_r2", "T-Block Ori MLP Probe R² (higher better)", raw_ori_mlp),
    ("rollout_nmse_h10", "Rollout NMSE H10 (lower better)", 0.20),
    ("rollout_bpos_r2_step10", "Open-Loop Step-10 T-Block Pos R²", 0.80),
]
for ax, (col, title, ref) in zip(axes.flat[:6], specs):
    agg_p[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#111827")
    ax.axhline(ref, color="#dc2626", linestyle="--", linewidth=1.3, label=f"ref={ref:.2f}")
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", rotation=18, labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

ax7 = axes.flat[6]
agg_c["block_dist_reduction_pct"].plot(kind="bar", ax=ax7, color=colors, edgecolor="#111827")
ax7.set_title("Closed-Loop CEM: T-Block Dist Reduction % (↑)", fontsize=9.5)
ax7.tick_params(axis="x", rotation=18, labelsize=8.5)
ax7.grid(axis="y", linestyle="--", alpha=0.35)

ax8 = axes.flat[7]
agg_c["final_block_dist"].plot(kind="bar", ax=ax8, color=colors, edgecolor="#111827")
ax8.set_title("Closed-Loop CEM: Final Block Dist (↓)", fontsize=9.5)
ax8.tick_params(axis="x", rotation=18, labelsize=8.5)
ax8.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v9b2_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved dashboard:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v9B-2 surgical ablation artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v9b2_colab_pusht_ablation.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
