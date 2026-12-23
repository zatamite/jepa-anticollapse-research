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
        md_cell("""# JEPA v11 — Breaking the "Lazy Dynamics Shortcut" via High-Pass Frozen-Target Next-Frame Prediction

**Zero Re-Extraction (~2.5 min total on Colab L4):** Reuses BOTH `results_v9b/cached_pusht_ijepa_spatial.pt` (`ijepa_16x16`) and `results_v10/cached_pusht_dinov2_multi_res.pt` (`dinov2_16x16`) already on Drive!

**The Scientific Hypothesis (Directly Answering v10):**
In v10, we proved that frozen `ijepa_16x16` (`0.970 R²`, `5.6°`) and `dinov2_16x16` (`0.994 R²`, `2.5°`) **already see T-block rotation clearly**, yet every self-referential `P(z_t, a_t) -> sg(z_{t+1}) + SIGReg + L_idm` world model **actively erased rotation** (`R² ≈ 0.00`, `~80°` error) because erasing hard-to-predict contact torque lowers `||P(z_t, a_t) - sg(z_{t+1})||²` for free!

**How v11 Breaks the Shortcut (ZERO Orientation Labels, ZERO Global Pooling):**
We keep our locked `PureSoftmaxAdapter` (`32` keypoints → `16D` bottleneck) + `SIGReg` + `L_idm`, and add a lightweight training-only spatial decoder `Dec(P(z_t, a_t)) -> F_tgt(t+1)` anchored to the **FROZEN next-frame `16×16` patch grid**:
1. **Why next-frame frozen `F_{t+1}`?** Because `F_{t+1}` is frozen, the adapter **cannot cheat by deleting T-block rotation `θ`**—and because random corner clutter at `t+1` is unpredictable from `t`, its Bayes-optimal MSE prediction is `0` (`0%` corner clutter leak!).
2. **Why `5×5` Spatial High-Pass (`F_hp = F - AvgPool5x5(F)`)?** Smooth drifting sinusoidal background waves have near-zero local high-pass energy and subtract straight out, while the sharp localized edges of the pusher, orange crossbar, and terracotta stem survive at full strength!

**4 Controlled Arms (3 Seeds Each, Identical `D = 16`, `λ_sigreg = 0.10`, `L_idm = 0.50`, `L_eng = 0.05`, 100 Epochs):**
1. `ijepa16_baseline` — v9B-2/v10 baseline (self-referential latent JEPA only)
2. `ijepa16_frozen_next_raw` — + uniform frozen next-frame `F_{t+1}` decoder (`λ_vis = 1.0`)
3. `ijepa16_frozen_next_highpass` — + **5×5 spatial high-pass** frozen next-frame `F_hp(t+1)` decoder (`λ_vis = 1.0`)
4. `dinov2_16_frozen_next_highpass` — exact same high-pass frozen next-frame decoder on **`dinov2_16x16`** (`2.47°` oracle ceiling!)
"""),
        code_cell("""# Cell 1: GPU check, clean installs, and Drive mount
import os, gc, math, time, random, importlib.util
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
V10_CACHE = os.path.join(DRIVE_ROOT, "results_v10", "cached_pusht_dinov2_multi_res.pt")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v11")
os.makedirs(OUT_DIR, exist_ok=True)

for p in (V9B_CACHE, V10_CACHE):
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing required cache: {p}")
print("Caches verified! Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Preload BOTH cached 16x16 spatial backbones (ijepa_16x16 & dinov2_16x16) onto GPU VRAM
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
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
v9b = torch.load(V9B_CACHE, map_location="cpu", weights_only=False)
v10 = torch.load(V10_CACHE, map_location="cpu", weights_only=False)

states = v9b["states"]
actions = v9b["actions"]
drifts = v9b["drifts"]
noises = v9b["noises"]

grids_tr = {
    "ijepa_16x16": torch.from_numpy(v9b["spatial_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32),
    "dinov2_16x16": torch.from_numpy(v10["dino16_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32),
}
grids_te = {
    "ijepa_16x16": torch.from_numpy(v9b["spatial_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32),
    "dinov2_16x16": torch.from_numpy(v10["dino16_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32),
}
pca_bases = {
    "ijepa_16x16": (v9b["pca_mean"].to(device=device, dtype=torch.float32), v9b["pca_proj"].to(device=device, dtype=torch.float32)),
    "dinov2_16x16": (v10["dino16_pca_mean"].to(device=device, dtype=torch.float32), v10["dino16_pca_proj"].to(device=device, dtype=torch.float32)),
}
ac_tr_gpu = torch.from_numpy(actions[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_np, st_te_np = states[:TRAIN_EPS], states[TRAIN_EPS:]
dr_te_np, no_te_np, ac_te_np = drifts[TRAIN_EPS:], noises[TRAIN_EPS:], actions[TRAIN_EPS:]

# Free large CPU dicts
del v9b, v10
gc.collect()
print(f"Preloaded ijepa_16x16 & dinov2_16x16 onto GPU in {time.time() - t0:.1f}s:", tuple(grids_tr["ijepa_16x16"].shape), tuple(grids_tr["dinov2_16x16"].shape))
"""),
        code_cell("""# Cell 3: Train 4 Controlled Arms (3 Seeds) — Breaking the Lazy Dynamics Shortcut with High-Pass Frozen-Target Prediction
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

class PureSoftmaxAdapter(nn.Module):
    # Locked v9B-2 encoder: ZERO global pool, 32 localized (x, y) keypoints -> 16D bottleneck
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

class SpatialPatchDecoder(nn.Module):
    # Training-only auxiliary decoder: maps 16D predicted latent z_hat_{t+1} -> 16x16x64 frozen patch grid
    def __init__(self, latent_dim: int = 16, out_ch: int = 64):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(latent_dim, 128 * 4 * 4), nn.SiLU())
        self.up = nn.Sequential(
            nn.ConvTranspose2d(128, 96, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, 96), nn.SiLU(),
            nn.ConvTranspose2d(96, 64, kernel_size=4, stride=2, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, z):
        h = self.fc(z).view(z.shape[0], 128, 4, 4)
        return self.up(h)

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

def spatial_highpass(f_grid):
    # Subtracts 5x5 local spatial average (zero-supervision suppression of smooth drifting sinusoidal waves!)
    smooth = F.avg_pool2d(f_grid, kernel_size=5, stride=1, padding=2)
    return f_grid - smooth

def normalized_patch_mse(pred_grid, tgt_grid):
    return F.mse_loss(pred_grid, tgt_grid) / (tgt_grid.var() + 1e-6)

def compute_rankme(z_np, eps=1e-7):
    zc = z_np - z_np.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))

def ridge_r2(X_tr, y_tr, X_te, y_te):
    return float(Ridge(alpha=1.0).fit(X_tr, y_tr).score(X_te, y_te))

Str = st_tr_np.reshape(-1, 6)
Ste = st_te_np.reshape(-1, 6)
Dte = dr_te_np.reshape(-1, 4)
Nte = no_te_np.reshape(-1, 8)

@torch.no_grad()
def encode_batched(adapter, g_tensor, chunk=512):
    B_, T_, C_, H_, W_ = g_tensor.shape
    flat = g_tensor.reshape(-1, C_, H_, W_)
    outs = [adapter(flat[i:i+chunk]) for i in range(0, flat.shape[0], chunk)]
    return torch.cat(outs, dim=0).reshape(B_, T_, -1)

@torch.no_grad()
def eval_arm(adapter, predictor, g_tr, g_te, horizon=10):
    adapter.eval(); predictor.eval()
    z_tr = encode_batched(adapter, g_tr).cpu().numpy()
    z_te_t = encode_batched(adapter, g_te)
    z_te = z_te_t.cpu().numpy()

    Ztr = z_tr.reshape(-1, z_tr.shape[-1])
    Zte = z_te.reshape(-1, z_te.shape[-1])
    reg_agent = Ridge(alpha=1.0).fit(Ztr, Str[:, 0:2])
    reg_bpos = Ridge(alpha=1.0).fit(Ztr, Str[:, 2:4])
    reg_bori = Ridge(alpha=1.0).fit(Ztr, Str[:, 4:6])
    mlp_bori = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=150, early_stopping=True, random_state=0).fit(Ztr, Str[:, 4:6])

    ori_lin_p = reg_bori.predict(Zte)
    ori_mlp_p = mlp_bori.predict(Zte)
    a_t = np.arctan2(Ste[:, 5], Ste[:, 4])
    a_lin = np.arctan2(ori_lin_p[:, 1], ori_lin_p[:, 0])
    a_mlp = np.arctan2(ori_mlp_p[:, 1], ori_mlp_p[:, 0])
    mae_lin = float(np.degrees(np.abs(np.arctan2(np.sin(a_t - a_lin), np.cos(a_t - a_lin)))).mean())
    mae_mlp = float(np.degrees(np.abs(np.arctan2(np.sin(a_t - a_mlp), np.cos(a_t - a_mlp)))).mean())

    PZtr = np.concatenate([z_tr[:, :-1], z_tr[:, 1:]], axis=-1).reshape(-1, 2 * z_tr.shape[-1])
    PZte = np.concatenate([z_te[:, :-1], z_te[:, 1:]], axis=-1).reshape(-1, 2 * z_te.shape[-1])
    idm_r2 = ridge_r2(PZtr, actions[:TRAIN_EPS].reshape(-1, 2), PZte, ac_te_np.reshape(-1, 2))

    sp = int(0.7 * len(Zte))
    drift_r2 = ridge_r2(Zte[:sp], Dte[:sp], Zte[sp:], Dte[sp:])
    noise_r2 = ridge_r2(Zte[:sp], Nte[:sp], Zte[sp:], Nte[sp:])

    z_var = float(np.var(Zte, axis=0).mean()) + 1e-8
    z_roll = z_te_t[:, 0]
    step_mses, bpos_r2s, bori_lin_r2s, bori_mlp_r2s = [], [], [], []
    for h in range(horizon):
        z_roll = predictor(z_roll, ac_te_gpu[:, h])
        step_mses.append(float(((z_roll - z_te_t[:, h + 1]) ** 2).mean().item()))
        zr_np = z_roll.cpu().numpy()
        bpos_r2s.append(float(reg_bpos.score(zr_np, st_te_np[:, h + 1, 2:4])))
        bori_lin_r2s.append(float(reg_bori.score(zr_np, st_te_np[:, h + 1, 4:6])))
        bori_mlp_r2s.append(float(mlp_bori.score(zr_np, st_te_np[:, h + 1, 4:6])))

    return {
        "rankme": round(compute_rankme(Zte), 3),
        "agent_pos_r2": round(float(reg_agent.score(Zte, Ste[:, 0:2])), 4),
        "block_pos_r2": round(float(reg_bpos.score(Zte, Ste[:, 2:4])), 4),
        "block_ori_lin_r2": round(float(reg_bori.score(Zte, Ste[:, 4:6])), 4),
        "block_ori_mlp_r2": round(float(mlp_bori.score(Zte, Ste[:, 4:6])), 4),
        "ori_lin_mae_deg": round(mae_lin, 2),
        "ori_mlp_mae_deg": round(mae_mlp, 2),
        "idm_probe_r2": round(idm_r2, 4),
        "drift_leak_r2": round(drift_r2, 4),
        "distractor_leak_r2": round(noise_r2, 4),
        "rollout_nmse_h10": round(float(np.mean(step_mses)) / z_var, 4),
        "rollout_bpos_step10": round(float(bpos_r2s[-1]), 4),
        "rollout_bori_mlp_avg10": round(float(np.mean(bori_mlp_r2s)), 4),
        "rollout_bori_mlp_step10": round(float(bori_mlp_r2s[-1]), 4),
    }

# (arm_name, backbone_key, target_mode, lambda_vis)
ARMS = [
    ("ijepa16_baseline",              "ijepa_16x16",  "none",     0.0),
    ("ijepa16_frozen_next_raw",       "ijepa_16x16",  "raw",      1.5),
    ("ijepa16_frozen_next_highpass",  "ijepa_16x16",  "highpass", 1.5),
    ("dinov2_16_frozen_next_highpass","dinov2_16x16", "highpass", 1.5),
]

EPOCHS = 100
BATCH = 16
probe_rows = []
trained_models = {}

for seed in [0, 1, 2]:
    for arm_name, bkey, tgt_mode, lam_vis in ARMS:
        t_run = time.time()
        set_seed(seed)
        g_tr, g_te = grids_tr[bkey], grids_te[bkey]
        adapter = PureSoftmaxAdapter(in_ch=PCA_DIM, latent_dim=16, num_kp=32).to(device)
        predictor = ActionPredictor(16, 2, 128).to(device)
        idm_head = IDMHead(16, 2, 64).to(device)
        decoder = SpatialPatchDecoder(latent_dim=16, out_ch=PCA_DIM).to(device) if lam_vis > 0 else None

        params = list(adapter.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
        if decoder is not None:
            params += list(decoder.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        for ep in range(EPOCHS):
            adapter.train(); predictor.train(); idm_head.train()
            if decoder is not None:
                decoder.train()
            perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, BATCH):
                idx = perm[i:i+BATCH]
                grid = g_tr[idx]
                act = ac_tr_gpu[idx]
                B, Tp1, C_, H_, W_ = grid.shape
                z_all = adapter(grid.reshape(-1, C_, H_, W_)).reshape(B, Tp1, 16)
                z_t = z_all[:, :-1].reshape(-1, 16)
                z_next = z_all[:, 1:].reshape(-1, 16)
                a_t = act.reshape(-1, 2)
                z_hat = predictor(z_t, a_t)

                loss = (
                    F.mse_loss(z_hat, z_next.detach())
                    + 0.10 * lejepa_sigreg_loss(z_t, num_slices=256)
                    + 0.50 * F.mse_loss(idm_head(z_t, z_next), a_t)
                    + 0.05 * energy_anchor_loss(z_t)
                )
                if decoder is not None:
                    f_next = grid[:, 1:].reshape(-1, C_, H_, W_)
                    f_tgt = spatial_highpass(f_next) if tgt_mode == "highpass" else f_next
                    # Predict frozen next-frame spatial patches from predicted latent z_hat (gradient flows into adapter + predictor!)
                    loss = loss + lam_vis * normalized_patch_mse(decoder(z_hat), f_tgt)

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

        train_sec = round(time.time() - t_run, 1)
        m = eval_arm(adapter, predictor, g_tr, g_te, horizon=10)
        m.update({"arm": arm_name, "backbone": bkey, "seed": seed, "train_sec": train_sec})
        print(m)
        probe_rows.append(m)
        trained_models[(arm_name, seed)] = (adapter, predictor, bkey)

df_probes = pd.DataFrame(probe_rows)
df_probes.to_csv(os.path.join(OUT_DIR, "colab_v11_probes.csv"), index=False)
print("\\n=== v11 Frozen-Target Next-Frame Prediction Means (3 seeds) ===")
print(df_probes.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 4: Closed-Loop Visual CEM Pushing & Rotation Alignment (Exact 15 Mismatched-Clutter PushT Goals!)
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

def run_cem_for_backbone(bkey, model_id, arm_names):
    print(f"Loading frozen {model_id} for live CEM on {arm_names}...")
    proc = AutoImageProcessor.from_pretrained(model_id)
    bb = AutoModel.from_pretrained(model_id, torch_dtype=amp_dtype).to(device).eval()
    for p_ in bb.parameters():
        p_.requires_grad = False
    im_m = torch.tensor(proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    im_s = torch.tensor(proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    pm, pp = pca_bases[bkey]
    is_dino = ("dinov2" in model_id)

    @torch.no_grad()
    def enc(frames_np):
        x = (torch.from_numpy(frames_np).to(device=device, dtype=amp_dtype) - im_m) / im_s
        out = bb(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:] if is_dino else bb(pixel_values=x).last_hidden_state
        if not is_dino and out.shape[1] == 257:
            out = out[:, 1:]
        return ((out.float() - pm) @ pp).reshape(out.shape[0], 16, 16, PCA_DIM).permute(0, 3, 1, 2).contiguous()

    goal_p64 = enc(goal_frames)
    out_rows = []
    for seed in [0, 1, 2]:
        for arm_name in arm_names:
            ad, pr, _ = trained_models[(arm_name, seed)]
            ad.eval(); pr.eval()
            init_bd, final_bd, min_bd, final_ad, ori_es = [], [], [], [], []
            for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(pusht_tasks):
                world = PushTWorld(*init_cfg)
                st = world.get_state()
                init_bd.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                bhist = [init_bd[-1]]
                with torch.no_grad():
                    z_goal = ad(goal_p64[idx:idx+1])
                for t in range(PLAN_STEPS):
                    p64 = enc(render_pusht_frame(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])[None])
                    with torch.no_grad():
                        z_t = ad(p64)
                    st = world.step(cem_plan_pusht(pr, z_t, z_goal))
                    bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                final_bd.append(bhist[-1]); min_bd.append(min(bhist))
                final_ad.append(float(np.linalg.norm(st[0:2] - st_g[0:2])))
                th_c = math.atan2(st[5], st[4]); th_g = math.atan2(st_g[5], st_g[4])
                ori_es.append(abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g)))))
            mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
            r = {
                "arm": arm_name, "seed": seed,
                "init_block_dist": round(mi, 4), "final_block_dist": round(mf, 4),
                "min_block_dist": round(float(np.mean(min_bd)), 4),
                "block_dist_reduction_pct": round(100.0 * (1.0 - mf / mi), 2),
                "final_agent_dist": round(float(np.mean(final_ad)), 4),
                "final_ori_err_deg": round(float(np.mean(ori_es)), 2),
            }
            print(r)
            out_rows.append(r)
    del bb; torch.cuda.empty_cache()
    return out_rows

cem_rows = []
cem_rows += run_cem_for_backbone("ijepa_16x16", "facebook/ijepa_vith14_1k", ["ijepa16_baseline", "ijepa16_frozen_next_raw", "ijepa16_frozen_next_highpass"])
cem_rows += run_cem_for_backbone("dinov2_16x16", "facebook/dinov2-base", ["dinov2_16_frozen_next_highpass"])

df_cem = pd.DataFrame(cem_rows)
df_cem.to_csv(os.path.join(OUT_DIR, "colab_v11_cem.csv"), index=False)
print("\\n=== v11 Closed-Loop Visual CEM Means (3 seeds, 15 Tasks x 20 Steps) ===")
print(df_cem.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot v11 Dashboard (Breaking Lazy Dynamics Shortcut: Rotation Unlocked vs Drift Kept Low!)
order = ["ijepa16_baseline", "ijepa16_frozen_next_raw", "ijepa16_frozen_next_highpass", "dinov2_16_frozen_next_highpass"]
agg_p = df_probes.groupby("arm").mean(numeric_only=True).reindex(order)
agg_c = df_cem.groupby("arm").mean(numeric_only=True).reindex(order)
colors = ["#6b7280", "#264653", "#2a9d8f", "#e76f51"]

fig, axes = plt.subplots(2, 4, figsize=(22, 9.5))
fig.suptitle("JEPA v11: Breaking the Lazy Dynamics Shortcut via High-Pass Frozen-Target Next-Frame Prediction", fontsize=14, fontweight="bold")

for ax, (col, title, ref) in zip(axes.flat[:6], [
    ("block_ori_mlp_r2", "T-Block Rotation MLP R² (↑ UNLOCKED?)", 0.50),
    ("ori_mlp_mae_deg", "T-Block Rotation MAE deg (↓ lower better)", 30.0),
    ("rollout_bori_mlp_avg10", "Open-Loop 10-Step Imagined Ori R² (↑)", 0.30),
    ("drift_leak_r2", "Background Drift Leak R² (↓ <=0.15)", 0.15),
    ("distractor_leak_r2", "Corner Clutter Leak R² (↓ ~0.0)", 0.05),
    ("rollout_nmse_h10", "Rollout NMSE H10 (↓)", 0.15),
]):
    agg_p[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#111827")
    ax.axhline(ref, color="#dc2626", linestyle="--", linewidth=1.2, label=f"ref={ref}")
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", rotation=22, labelsize=8); ax.grid(axis="y", linestyle="--", alpha=0.35)

for ax, (col, title) in zip(axes.flat[6:], [
    ("block_dist_reduction_pct", "Closed-Loop CEM: T-Block Dist Reduction % (↑)"),
    ("final_ori_err_deg", "Closed-Loop CEM: Final Ori Error deg (↓)"),
]):
    agg_c[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#111827")
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", rotation=22, labelsize=8); ax.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v11_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved dashboard:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v11 artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v11_colab_break_lazy_shortcut.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
