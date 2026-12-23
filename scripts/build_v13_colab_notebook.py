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
        md_cell("""# JEPA v13 — Cracking Rigid-Body Torque Imagination: Data Scaling (`150 → 600` eps) × Spatial Transformer (`ViT`) × Anti-Blur `L1+Cosine` Loss

**Smart Order of Operations (Isolating One Knob at a Time, ~7 min on Colab L4):**
In v12, dropping the `16D` bottleneck + adding our unsupervised Counterfactual Action-Controllability Mask `M(F)` smashed our all-time PushT record (**`79.4%` CEM reduction**, **`0.166` min dist**, **`91.8%` Step-10 open-loop T-block pos**)—yet open-loop rotation still blurred out between `h = 3` (`+0.34`) and `h = 10` (`-0.18`).

v13 isolates **exact root causes** in clean causal order on `dinov2_16x16` (`facebook/dinov2-base`, `600` train / `100` held-out test episodes):
1. **`conv_150ep_mse`** — v12 exact baseline (`Action-FiLM Spatial ResNet`, `150` eps, `H = 3`, MSE).
2. **`conv_600ep_mse`** — **Pure Data Scaling (`4×` contact episodes: `150 → 600`)**, identical `Conv2d` architecture & MSE loss.
3. **`vit_600ep_mse`** — **Pure Architecture Upgrade:** true **Spatial Patch Transformer (`ViT` patch self-attention + AdaLN action conditioning, DINO-WM / V-JEPA 2-AC style)** on `600` eps with MSE.
4. **`vit_600ep_l1cos_h5`** — **Anti-Blur Objective + Horizon:** Spatial Transformer on `600` eps with **median-seeking `SmoothL1 + Cosine-Direction` patch loss** (prevents MSE averaging of `±Δθ` spin uncertainty!) + **`H = 5` rollout training**.

**Strict Anti-Cheating Diagnostics:**
- Logs **full step-by-step `h = 1..10` open-loop curves** (`bori_r2(h)`, `rot_eps_ori_mae(h)`, `delta_theta_corr(h)`) right against **`static_copy_baseline(h)`** on the `>15°` contact-rotated test episodes!
- Tests **Multi-Step Counterfactual Mask `M_3step(F)`** (lights up the *entire* rotating T-block crossbar + stem!) vs. 1-step `M_1step(F)` in closed-loop PushT visual CEM!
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
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v13")
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_PATH = os.path.join(OUT_DIR, "cached_pusht_dinov2_700ep.pt")
print("Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Simulate 700 Contact-Rich PushT+Clutter Episodes (600 Train / 100 Test) + Extract & Cache DINOv2 16x16 + Train Frozen Oracle Probe
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
DINO_MODEL_ID = "facebook/dinov2-base"
TRAIN_EPS = 600
TEST_EPS = 100
TOTAL_EPS = TRAIN_EPS + TEST_EPS
EP_LEN = 25
IMG_SIZE = 224
PCA_DIM = 64
ARENA_HALF = 1.80
AGENT_LIMIT = 1.55
STEP_SCALE = 0.28
DT_STEP = 0.20
SUBSTEPS = 10
AGENT_RAD = 0.17
FORCE_RECOMPUTE = False

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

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
        ax, ay = self.agent_body.position; tx, ty = self.t_body.position; th = self.t_body.angle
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

print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

@torch.no_grad()
def encode_dino16(frames_np, pm, pp):
    x = (torch.from_numpy(frames_np).to(device=device, dtype=amp_dtype) - dino_mean) / dino_std
    out = dino_model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
    return ((out.float() - pm) @ pp).reshape(out.shape[0], 16, 16, PCA_DIM).permute(0, 3, 1, 2).contiguous()

if os.path.exists(CACHE_PATH) and not FORCE_RECOMPUTE:
    print("Loading 700-ep DINOv2 PushT cache from Drive:", CACHE_PATH)
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
else:
    t0 = time.time()
    rng = np.random.default_rng(1337)
    states = np.zeros((TOTAL_EPS, EP_LEN + 1, 6), dtype=np.float32)
    actions = np.zeros((TOTAL_EPS, EP_LEN, 2), dtype=np.float32)
    drifts = np.zeros((TOTAL_EPS, EP_LEN + 1, 4), dtype=np.float32)
    noises = np.zeros((TOTAL_EPS, EP_LEN + 1, 8), dtype=np.float32)

    for e in range(TOTAL_EPS):
        ax0, ay0, tx0, ty0, th0 = sample_safe_init(rng)
        world = PushTWorld(ax0, ay0, tx0, ty0, th0)
        states[e, 0] = world.get_state()
        phase = rng.uniform(0, 2 * math.pi, size=4).astype(np.float32)
        noises[e] = rng.normal(0, 1.0, size=(EP_LEN + 1, 8)).astype(np.float32)
        for t in range(EP_LEN + 1):
            drifts[e, t] = np.sin(phase + DRIFT_FREQ * t)
        push_burst = 0
        burst_dir = np.zeros(2, dtype=np.float32)
        for t in range(EP_LEN):
            st = states[e, t]
            if push_burst <= 0:
                if rng.random() < 0.74:
                    # Aim slightly off-center (random lever-arm offset!) to generate rich translation + torque contacts
                    off_xy = rng.normal(0.0, 0.25, size=2).astype(np.float32)
                    vec = (st[2:4] + off_xy) - st[0:2]
                    burst_dir = vec / (float(np.linalg.norm(vec)) + 1e-6)
                    push_burst = int(rng.integers(3, 7))
                else:
                    burst_dir = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                    push_burst = int(rng.integers(1, 3))
            act = np.clip(burst_dir * rng.uniform(0.55, 1.0) + rng.normal(0.0, 0.18, size=2), -1.0, 1.0).astype(np.float32)
            push_burst -= 1
            actions[e, t] = act
            states[e, t + 1] = world.step(act)

    print(f"Simulated {TOTAL_EPS} PushT episodes in {time.time() - t0:.1f}s. Pass 1: Train-only PCA-64 basis...")
    def render_ep(e):
        return np.stack([render_pusht_frame(states[e, t], drifts[e, t], noises[e, t]) for t in range(EP_LEN + 1)], axis=0)

    samp = []
    with torch.no_grad():
        for e in range(0, TRAIN_EPS, 10):
            x = (torch.from_numpy(render_ep(e)).to(device=device, dtype=amp_dtype) - dino_mean) / dino_std
            out = dino_model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
            flat = out.reshape(-1, out.shape[-1]).float()
            samp.append(flat[torch.randperm(flat.shape[0], device=device)[:800]])
        X_fit = torch.cat(samp, dim=0)
        pm = X_fit.mean(dim=0, keepdim=True)
        _, _, V = torch.pca_lowrank(X_fit - pm, q=PCA_DIM, center=False)
        pp = V[:, :PCA_DIM].contiguous()

    print(f"Pass 2: Extracting DINOv2 16x16x64 grids for {TOTAL_EPS} episodes (batched 2 eps = 52 frames)...")
    grids = []
    for e in range(0, TOTAL_EPS, 2):
        batch_fr = np.concatenate([render_ep(e), render_ep(e + 1)], axis=0)
        g64 = encode_dino16(batch_fr, pm, pp).half().cpu().numpy().reshape(2, EP_LEN + 1, PCA_DIM, 16, 16)
        grids.append(g64[0]); grids.append(g64[1])
        if (e + 2) % 100 == 0:
            print(f"  Extracted {e + 2}/{TOTAL_EPS} episodes ({time.time() - t0:.1f}s)")

    cache = {
        "spatial_feats": np.stack(grids),
        "actions": actions, "states": states, "drifts": drifts, "noises": noises,
        "pca_mean": pm.cpu(), "pca_proj": pp.cpu(),
    }
    torch.save(cache, CACHE_PATH)
    print(f"Saved 700-ep cache to {CACHE_PATH} in {time.time() - t0:.1f}s")

pca_mean_gpu = cache["pca_mean"].to(device=device, dtype=torch.float32)
pca_proj_gpu = cache["pca_proj"].to(device=device, dtype=torch.float32)
sf_tr_gpu = torch.from_numpy(cache["spatial_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32)
sf_te_gpu = torch.from_numpy(cache["spatial_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32)
ac_tr_gpu = torch.from_numpy(cache["actions"][:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(cache["actions"][TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_gpu = torch.from_numpy(cache["states"][:TRAIN_EPS]).to(device=device, dtype=torch.float32)
st_te_np = cache["states"][TRAIN_EPS:]
dr_te_np = cache["drifts"][TRAIN_EPS:]
no_te_np = cache["noises"][TRAIN_EPS:]
del cache; gc.collect()
print("Preloaded 600 train + 100 test DINOv2 grids on GPU:", tuple(sf_tr_gpu.shape), tuple(sf_te_gpu.shape))

# Diagnostic-only Frozen Oracle Probe trained on 600 train episodes (reads true physical state & angle from any 16x16 grid!)
class FrozenOracleReadout(nn.Module):
    def __init__(self, in_ch: int = 64, num_kp: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.head = nn.Sequential(nn.Linear(2 * num_kp, 128), nn.SiLU(), nn.Linear(128, 6))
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

def r2_np(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    return float(np.mean(1.0 - ss_res / ss_tot))

def ang_mae_deg(y_true_cs, y_pred_cs):
    a_t = np.arctan2(y_true_cs[:, 1], y_true_cs[:, 0])
    a_p = np.arctan2(y_pred_cs[:, 1], y_pred_cs[:, 0])
    return float(np.degrees(np.abs(np.arctan2(np.sin(a_t - a_p), np.cos(a_t - a_p)))).mean())

set_seed(0)
oracle_probe = FrozenOracleReadout(in_ch=PCA_DIM, num_kp=32).to(device)
opt_o = torch.optim.AdamW(oracle_probe.parameters(), lr=2e-3, weight_decay=1e-4)
Xtr_o = sf_tr_gpu.reshape(-1, PCA_DIM, 16, 16)
Ytr_o = st_tr_gpu.reshape(-1, 6)
for ep in range(30):
    oracle_probe.train()
    perm = torch.randperm(Xtr_o.shape[0], device=device)
    for i in range(0, Xtr_o.shape[0], 256):
        idx = perm[i:i+256]
        loss = F.mse_loss(oracle_probe(Xtr_o[idx]), Ytr_o[idx])
        opt_o.zero_grad(); loss.backward(); opt_o.step()
oracle_probe.eval()
for p_ in oracle_probe.parameters():
    p_.requires_grad = False

with torch.no_grad():
    Yp_o = torch.cat([oracle_probe(sf_te_gpu[i:i+20].reshape(-1, PCA_DIM, 16, 16)) for i in range(0, TEST_EPS, 20)], dim=0).cpu().numpy()
Yte_o = st_te_np.reshape(-1, 6)
print(f"Frozen Oracle (600ep) -> Agent R²: {r2_np(Yte_o[:,0:2], Yp_o[:,0:2]):.4f} | BPos R²: {r2_np(Yte_o[:,2:4], Yp_o[:,2:4]):.4f} | BOri R²: {r2_np(Yte_o[:,4:6], Yp_o[:,4:6]):.4f} ({ang_mae_deg(Yte_o[:,4:6], Yp_o[:,4:6]):.2f} deg)")

# Identify contact-rotated test episodes (>15 deg rotation over steps 0..10)
th_te = np.arctan2(st_te_np[:, :, 5], st_te_np[:, :, 4])
dth_10 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 10] - th_te[:, 0]), np.cos(th_te[:, 10] - th_te[:, 0]))))
rot_ep_mask = dth_10 > 15.0
print(f"Held-out test episodes rotating >15 deg in 10 steps: {rot_ep_mask.sum()}/{TEST_EPS} (mean rot: {dth_10[rot_ep_mask].mean():.1f} deg)")
"""),
        code_cell("""# Cell 3: Controlled 4-Arm Ablation (3 Seeds) — Data (150->600) x Architecture (Conv2d->ViT Transformer) x Anti-Blur Loss (L1+Cos, H=5)
class FiLMResBlock(nn.Module):
    def __init__(self, ch: int, act_dim: int = 2, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, ch)
        self.film = nn.Linear(act_dim, ch * 2)

    def forward(self, x, a):
        gb = self.film(a).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = F.silu(self.gn1(self.conv1(x)) * (1.0 + gamma) + beta)
        return F.silu(x + self.gn2(self.conv2(h)))

class SpatialConvWM(nn.Module):
    def __init__(self, in_ch: int = 64, hidden_ch: int = 128, act_dim: int = 2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, hidden_ch, kernel_size=3, padding=1), nn.GroupNorm(8, hidden_ch), nn.SiLU())
        self.blocks = nn.ModuleList([FiLMResBlock(hidden_ch, act_dim, d) for d in (1, 2, 1, 2)])
        self.head = nn.Conv2d(hidden_ch, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
        coords = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, f_t, a_t):
        N = f_t.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, 16, 16)
        h = self.stem(torch.cat([f_t, xy, a_map], dim=1))
        for blk in self.blocks:
            h = blk(h, a_t)
        return f_t + self.head(h)

class AdaLNTransformerBlock(nn.Module):
    # True Spatial Patch Transformer block (DINO-WM / V-JEPA 2-AC style) with AdaLN-Zero action conditioning
    def __init__(self, dim: int = 192, num_heads: int = 6, act_dim: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 3), nn.GELU(), nn.Linear(dim * 3, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(act_dim, dim * 6))
        nn.init.zeros_(self.ada[1].weight); nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, a):
        s1, b1, g1, s2, b2, g2 = self.ada(a).unsqueeze(1).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + s1) + b1
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + (0.1 + g1) * attn_out
        h2 = self.norm2(x) * (1.0 + s2) + b2
        x = x + (0.1 + g2) * self.mlp(h2)
        return x

class SpatialViTWM(nn.Module):
    # Global patch-to-patch self-attention over all 256 (16x16) frozen DINOv2 tokens + local conv stem for crisp edges!
    def __init__(self, in_ch: int = 64, dim: int = 192, depth: int = 4, num_heads: int = 6, act_dim: int = 2):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
        self.pos_emb = nn.Parameter(torch.randn(1, 256, dim) * 0.02)
        self.act_emb = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, act_dim))
        self.blocks = nn.ModuleList([AdaLNTransformerBlock(dim, num_heads, act_dim) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)
        coords = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, f_t, a_t):
        N = f_t.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, 16, 16)
        h = self.in_proj(torch.cat([f_t, xy, a_map], dim=1))
        tok = h.flatten(2).transpose(1, 2) + self.pos_emb  # (N, 256, dim)
        a_c = a_t + self.act_emb(a_t)
        for blk in self.blocks:
            tok = blk(tok, a_c)
        tok = self.out_norm(tok).transpose(1, 2).reshape(N, -1, 16, 16)
        return f_t + self.out_proj(tok)

def anti_blur_patch_loss(f_pred, f_tgt):
    # SmoothL1 (median-seeking -> preserves sharp rotating T-stem edges!) + token-wise Cosine direction loss!
    l_l1 = F.smooth_l1_loss(f_pred, f_tgt, beta=0.25)
    cos = F.cosine_similarity(f_pred, f_tgt, dim=1).mean()
    return l_l1 + 0.50 * (1.0 - cos)

@torch.no_grad()
def eval_horizon_curves(model, horizon=10):
    model.eval()
    f_var = float(sf_te_gpu.var(dim=(0, 1, 3, 4)).mean().item()) + 1e-8
    y0_pred = oracle_probe(sf_te_gpu[:, 0]).cpu().numpy()
    th0_gt = np.arctan2(st_te_np[:, 0, 5], st_te_np[:, 0, 4])
    th0_pr = np.arctan2(y0_pred[:, 5], y0_pred[:, 4])

    f_roll = sf_te_gpu[:, 0]
    per_h = []
    for h in range(1, horizon + 1):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            f_roll = model(f_roll, ac_te_gpu[:, h - 1]).float()
        pmse = float(((f_roll - sf_te_gpu[:, h]) ** 2).mean().item()) / f_var
        yp = oracle_probe(f_roll).cpu().numpy()
        gt = st_te_np[:, h]

        th_gt = np.arctan2(gt[:, 5], gt[:, 4])
        th_pr = np.arctan2(yp[:, 5], yp[:, 4])
        dth_gt = np.arctan2(np.sin(th_gt - th0_gt), np.cos(th_gt - th0_gt))
        dth_pr = np.arctan2(np.sin(th_pr - th0_pr), np.cos(th_pr - th0_pr))
        corr = float(np.corrcoef(dth_gt, dth_pr)[0, 1]) if np.std(dth_pr) > 1e-6 else 0.0

        per_h.append({
            "h": h,
            "patch_nmse": round(pmse, 4),
            "agent_r2": round(r2_np(gt[:, 0:2], yp[:, 0:2]), 4),
            "bpos_r2": round(r2_np(gt[:, 2:4], yp[:, 2:4]), 4),
            "copy_bpos_r2": round(r2_np(gt[:, 2:4], y0_pred[:, 2:4]), 4),
            "bori_r2": round(r2_np(gt[:, 4:6], yp[:, 4:6]), 4),
            "copy_bori_r2": round(r2_np(gt[:, 4:6], y0_pred[:, 4:6]), 4),
            "ori_mae_deg": round(ang_mae_deg(gt[:, 4:6], yp[:, 4:6]), 2),
            "copy_ori_mae_deg": round(ang_mae_deg(gt[:, 4:6], y0_pred[:, 4:6]), 2),
            "rot_eps_mae_deg": round(ang_mae_deg(gt[rot_ep_mask, 4:6], yp[rot_ep_mask, 4:6]), 2),
            "copy_rot_eps_mae_deg": round(ang_mae_deg(gt[rot_ep_mask, 4:6], y0_pred[rot_ep_mask, 4:6]), 2),
            "delta_theta_corr": round(corr, 4),
        })
    return per_h

# Order of operations: isolate Data (150->600), Architecture (Conv->ViT), and Anti-Blur Loss+Horizon (L1+Cos, H=5)
ARMS = [
    ("conv_150ep_mse",    "conv", 150, 3, "mse",   65),
    ("conv_600ep_mse",    "conv", 600, 3, "mse",   40),
    ("vit_600ep_mse",     "vit",  600, 3, "mse",   40),
    ("vit_600ep_l1cos_h5","vit",  600, 5, "l1cos", 40),
]

BATCH = 16
curve_rows = []
summary_rows = []
trained_models = {}

for seed in [0, 1, 2]:
    for arm_name, arch, n_ep, roll_h, loss_type, epochs in ARMS:
        t_run = time.time()
        set_seed(seed)
        model = (SpatialConvWM(PCA_DIM, 128, 2) if arch == "conv" else SpatialViTWM(PCA_DIM, 192, 4, 6, 2)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3 if arch == "vit" else 1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        seq_sub = sf_tr_gpu[:n_ep]
        act_sub = ac_tr_gpu[:n_ep]
        samples_per_ep = 8 if n_ep == 150 else 4

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(n_ep, device=device)
            for i in range(0, n_ep, BATCH):
                idx = perm[i:i+BATCH]
                seq = seq_sub[idx]
                act = act_sub[idx]
                B = seq.shape[0]
                t_starts = torch.randint(0, EP_LEN - roll_h + 1, (B, samples_per_ep), device=device)
                b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, samples_per_ep)
                f_cur = seq[b_idx, t_starts].reshape(-1, PCA_DIM, 16, 16)
                loss = 0.0
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    for h in range(roll_h):
                        a_h = act[b_idx, t_starts + h].reshape(-1, 2)
                        f_tgt = seq[b_idx, t_starts + h + 1].reshape(-1, PCA_DIM, 16, 16)
                        f_cur = model(f_cur, a_h)
                        step_l = anti_blur_patch_loss(f_cur, f_tgt) if loss_type == "l1cos" else F.mse_loss(f_cur, f_tgt)
                        loss = loss + step_l / roll_h
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()

        train_sec = round(time.time() - t_run, 1)
        per_h = eval_horizon_curves(model, horizon=10)
        for r in per_h:
            curve_rows.append({"arm": arm_name, "seed": seed, **r})
        h3, h5, h10 = per_h[2], per_h[4], per_h[9]
        srow = {
            "arm": arm_name, "seed": seed, "train_sec": train_sec,
            "bpos_h5": h5["bpos_r2"], "bpos_h10": h10["bpos_r2"],
            "bori_h3": h3["bori_r2"], "bori_h5": h5["bori_r2"], "bori_h10": h10["bori_r2"],
            "copy_bori_h5": h5["copy_bori_r2"], "copy_bori_h10": h10["copy_bori_r2"],
            "rot_mae_h5": h5["rot_eps_mae_deg"], "copy_rot_mae_h5": h5["copy_rot_eps_mae_deg"],
            "rot_mae_h10": h10["rot_eps_mae_deg"], "copy_rot_mae_h10": h10["copy_rot_eps_mae_deg"],
            "dth_corr_h3": h3["delta_theta_corr"], "dth_corr_h5": h5["delta_theta_corr"], "dth_corr_h10": h10["delta_theta_corr"],
        }
        print(srow)
        summary_rows.append(srow)
        trained_models[(arm_name, seed)] = model

df_curves = pd.DataFrame(curve_rows)
df_sum = pd.DataFrame(summary_rows)
df_curves.to_csv(os.path.join(OUT_DIR, "colab_v13_horizon_curves.csv"), index=False)
df_sum.to_csv(os.path.join(OUT_DIR, "colab_v13_rollout_summary.csv"), index=False)
print("\\n=== v13 Open-Loop Rigid-Body Torque Imagination Means (3 seeds) ===")
print(df_sum.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 4: Multi-Step Counterfactual Mask M_3step(F) Visualization + Closed-Loop PushT Visual CEM!
PROBE_ACTS = torch.tensor([
    [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
    [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
], device=device, dtype=torch.float32)

@torch.no_grad()
def compute_cf_mask(model, f_grid, steps=1):
    # steps=1: immediate action sensitivity; steps=3: 3-step push-burst sensitivity (illuminates ENTIRE rotating T-block!)
    B = f_grid.shape[0]
    K = PROBE_ACTS.shape[0]
    f_cur = f_grid.unsqueeze(1).expand(B, K, PCA_DIM, 16, 16).reshape(B * K, PCA_DIM, 16, 16)
    a_rep = PROBE_ACTS.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
    sens_total = 0.0
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        for s_i in range(steps):
            f_cur = model(f_cur, a_rep)
            var_map = f_cur.float().reshape(B, K, PCA_DIM, 16, 16).var(dim=1).mean(dim=1, keepdim=True)
            sens_total = sens_total + var_map / (var_map.amax(dim=(2, 3), keepdim=True) + 1e-8)
    sens = sens_total / steps
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

# Visual comparison of 1-step vs 3-step Counterfactual Mask on 4 held-out test frames (vit_600ep_l1cos_h5, Seed 0)
fig_m, ax_m = plt.subplots(3, 4, figsize=(16, 10.5))
fig_m.suptitle("v13 Unsupervised Counterfactual Mask: 1-Step M_1step(F) vs 3-Step M_3step(F) (Spatial ViT, Seed 0)", fontsize=12.5, fontweight="bold")
vis_m = trained_models[("vit_600ep_l1cos_h5", 0)]
for col_i, ep_i in enumerate([0, 4, 9, 15]):
    fr = render_pusht_frame(st_te_np[ep_i, 5], dr_te_np[ep_i, 5], no_te_np[ep_i, 5])
    m1 = compute_cf_mask(vis_m, sf_te_gpu[ep_i:ep_i+1, 5], steps=1)[0, 0].cpu().numpy()
    m3 = compute_cf_mask(vis_m, sf_te_gpu[ep_i:ep_i+1, 5], steps=3)[0, 0].cpu().numpy()
    ax_m[0, col_i].imshow(fr.transpose(1, 2, 0)); ax_m[0, col_i].set_title(f"Test Ep {ep_i} Raw Frame", fontsize=9); ax_m[0, col_i].axis("off")
    ax_m[1, col_i].imshow(fr.transpose(1, 2, 0), alpha=0.45); ax_m[1, col_i].imshow(m1, cmap="inferno", alpha=0.75, extent=(0, 224, 224, 0), interpolation="bilinear")
    ax_m[1, col_i].set_title("M_1step(F)", fontsize=9); ax_m[1, col_i].axis("off")
    ax_m[2, col_i].imshow(fr.transpose(1, 2, 0), alpha=0.45); ax_m[2, col_i].imshow(m3, cmap="inferno", alpha=0.75, extent=(0, 224, 224, 0), interpolation="bilinear")
    ax_m[2, col_i].set_title("M_3step(F) (Full T-Block Reach)", fontsize=9); ax_m[2, col_i].axis("off")
plt.tight_layout()
mask_path = os.path.join(OUT_DIR, "colab_v13_cf_masks.png")
plt.savefig(mask_path, dpi=150)
plt.show()
print("Saved mask comparison:", mask_path)

@torch.no_grad()
def cem_plan_v13(model, f_curr, f_goal, mask_goal, mask_steps=3, horizon=6, n_samples=64, top_k=10, iters=3):
    mu = torch.zeros(horizon, 2, device=f_curr.device)
    std = torch.full((horizon, 2), 0.75, device=f_curr.device)
    f0 = f_curr.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    m_cur = compute_cf_mask(model, f_curr, steps=mask_steps)
    w_mask = ((m_cur + mask_goal).clamp(max=1.0) ** 1.5)
    w_mask = w_mask / (w_mask.mean(dim=(2, 3), keepdim=True) + 1e-6)

    for _ in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, horizon, 2, device=f_curr.device)).clamp(-1.0, 1.0)
        f = f0
        cost = torch.zeros(n_samples, device=f_curr.device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                f = model(f, acts[:, h])
                w_h = 1.0 if h < horizon - 1 else 3.0
                diff = (f.float() - fg).abs()
                cost = cost + w_h * (diff * w_mask).mean(dim=(1, 2, 3))
        elites = acts[torch.topk(cost, k=top_k, largest=False).indices]
        mu = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
    return mu[0].cpu().numpy()

# Exact same 15 PushT mismatched-clutter goals as v9B..v12!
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
goal_p64 = encode_dino16(goal_frames, pca_mean_gpu, pca_proj_gpu)

CEM_CONFIGS = [
    ("conv_150ep_mse",    1, "conv150_cf1"),
    ("vit_600ep_mse",     1, "vit600_mse_cf1"),
    ("vit_600ep_l1cos_h5",1, "vit600_l1cos_cf1"),
    ("vit_600ep_l1cos_h5",3, "vit600_l1cos_cf3"),
]

cem_rows = []
for seed in [0, 1, 2]:
    for arm_name, m_steps, label in CEM_CONFIGS:
        model = trained_models[(arm_name, seed)]
        model.eval()
        g_masks = compute_cf_mask(model, goal_p64, steps=m_steps)
        init_bd, final_bd, min_bd, final_ad, ori_es = [], [], [], [], []
        for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(pusht_tasks):
            world = PushTWorld(*init_cfg)
            st = world.get_state()
            init_bd.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            bhist = [init_bd[-1]]
            fg = goal_p64[idx:idx+1]; mg = g_masks[idx:idx+1]
            for t in range(PLAN_STEPS):
                fc = encode_dino16(render_pusht_frame(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])[None], pca_mean_gpu, pca_proj_gpu)
                st = world.step(cem_plan_v13(model, fc, fg, mg, mask_steps=m_steps))
                bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            final_bd.append(bhist[-1]); min_bd.append(min(bhist))
            final_ad.append(float(np.linalg.norm(st[0:2] - st_g[0:2])))
            th_c = math.atan2(st[5], st[4]); th_g = math.atan2(st_g[5], st_g[4])
            ori_es.append(abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g)))))
        mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
        r = {
            "controller": label, "arm": arm_name, "mask_steps": m_steps, "seed": seed,
            "init_block_dist": round(mi, 4), "final_block_dist": round(mf, 4),
            "min_block_dist": round(float(np.mean(min_bd)), 4),
            "block_dist_reduction_pct": round(100.0 * (1.0 - mf / mi), 2),
            "final_agent_dist": round(float(np.mean(final_ad)), 4),
            "final_ori_err_deg": round(float(np.mean(ori_es)), 2),
        }
        print(r)
        cem_rows.append(r)

df_cem = pd.DataFrame(cem_rows)
df_cem.to_csv(os.path.join(OUT_DIR, "colab_v13_cem.csv"), index=False)
print("\\n=== v13 Closed-Loop Visual CEM Means (3 seeds, 15 Mismatched-Clutter PushT Goals) ===")
print(df_cem.groupby("controller").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot v13 Dashboard — Full h=1..10 Rotation Horizon Curves + Closed-Loop CEM!
arm_order = ["conv_150ep_mse", "conv_600ep_mse", "vit_600ep_mse", "vit_600ep_l1cos_h5"]
arm_colors = {"conv_150ep_mse": "#6b7280", "conv_600ep_mse": "#264653", "vit_600ep_mse": "#2a9d8f", "vit_600ep_l1cos_h5": "#e76f51"}
c_agg = df_curves.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()

fig, axes = plt.subplots(2, 4, figsize=(22, 9.6))
fig.suptitle("JEPA v13: Rigid-Body Torque Horizon Curves (150->600 eps x Conv->ViT x Anti-Blur L1+Cos H5)", fontsize=14, fontweight="bold")

# Top Row: Full h=1..10 Open-Loop Imagination Curves vs Static-Copy Baseline!
for ax, (col, copy_col, title) in zip(axes.flat[:4], [
    ("bori_r2", "copy_bori_r2", "Open-Loop T-Block Ori R² vs Horizon h (↑)"),
    ("rot_eps_mae_deg", "copy_rot_eps_mae_deg", "Rotated-Eps (>15°) Ori MAE deg vs h (↓)"),
    ("delta_theta_corr", None, "Imagined vs True Δθ Correlation vs h (↑)"),
    ("bpos_r2", "copy_bpos_r2", "Open-Loop T-Block Pos R² vs Horizon h (↑)"),
]):
    for arm in arm_order:
        sub = c_agg[c_agg["arm"] == arm]
        ax.plot(sub["h"], sub[col], marker="o", linewidth=2.2, color=arm_colors[arm], label=arm)
    if copy_col is not None:
        sub0 = c_agg[c_agg["arm"] == arm_order[0]]
        ax.plot(sub0["h"], sub0[copy_col], linestyle="--", linewidth=2.0, color="#111827", label="static_copy_baseline")
    else:
        ax.axhline(0.0, color="#111827", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Open-Loop Rollout Step h"); ax.set_title(title, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35); ax.legend(fontsize=7.5, loc="best")

# Bottom Row: Closed-Loop CEM Comparison (Translation + Rotation!)
cem_order = ["conv150_cf1", "vit600_mse_cf1", "vit600_l1cos_cf1", "vit600_l1cos_cf3"]
agg_c = df_cem.groupby("controller").mean(numeric_only=True).reindex(cem_order)
bar_cols = ["#6b7280", "#2a9d8f", "#f4a261", "#e76f51"]
for ax, (col, title) in zip(axes.flat[4:], [
    ("block_dist_reduction_pct", "CEM: T-Block Dist Reduction % (↑)"),
    ("final_block_dist", "CEM: Final T-Block Dist (↓)"),
    ("final_ori_err_deg", "CEM: Final T-Block Ori Error deg (↓)"),
    ("min_block_dist", "CEM: Min T-Block Dist (↓)"),
]):
    agg_c[col].plot(kind="bar", ax=ax, color=bar_cols, edgecolor="#111827")
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", rotation=20, labelsize=8.5); ax.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v13_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved dashboard:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v13 torque & Spatial ViT artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v13_colab_torque_and_transformer.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
