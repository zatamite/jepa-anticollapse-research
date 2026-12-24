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
        md_cell("""# JEPA v16 (A100 Gap-2 Showdown) — 3-Way Closed-Loop Rotation Planner Showdown on Frozen `5.2°` `CF-Train` World Model

**Recommended Runtime:** **Colab A100 GPU** (~35–40 min total; saves trained world-model & policy checkpoints + frame strips to Drive `results_v16/`; auto-disconnects when done).

**The Exact Gap-2 Scientific Question:**
In `v14`, our `24×24` DINOv2 `CF-Train` Spatial ViT (`w = 1.0 + 12.0 · sg(M_union)`) broke the rigid-body rotation wall (`5.21°` Step-5 MAE, `13.41°` Step-10 MAE, `96.5%` Δθ correlation, `83.4%` standard PushT CEM), **yet `rotation_stress_10` still ended at `65°–77°` final orientation error** despite passing through low-angle states mid-episode!
Why? Because **myopic `H = 6` greedy CEM** penalizes intermediate steps (`h = 1..5`) and samples uncorrelated white noise—making it unable to back up, orbit around the T-stem, and apply torque from the opposite side!

**Controlled 4-Way Closed-Loop Planner Showdown (100% Identical Frozen World Model, ZERO State Supervision, Pure Visual `M(F)` Patch Cost, 3 Seeds `0, 1, 2`):**
1. **`cem_h6_greedy`** — Exact `v14` baseline (`H = 6`, `N = 96`, `iters = 3`, greedy cost `[1,1,1,1,1,3]`, cold-started uncorrelated Gaussian).
2. **`mppi_h12_terminal`** — Long-horizon (`H = 12`, `N = 128`, `iters = 3`) **Terminal-Weighted Warm-Started MPPI** with **zero penalty on steps `h = 1..6`** (`[0,0,0,0,0,0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]`), temporally-correlated AR(1) action trajectories (`β = 0.65`), and smooth action-space orbital exploration arcs (zero state info!).
3. **`imagination_policy_only`** — Lightweight Goal-Conditioned Spatial Policy `π_θ(F_curr, F_goal) -> a_t` trained purely via unlabeled hindsight + **differentiable imagination rollouts (`H = 8`) through the frozen world model** using unsupervised `M_goal` patch loss (diagnostic ablation: zero test-time search!).
4. **`imagination_policy_mppi`** — Full **Imagination-Policy Warm-Started `H = 12` Terminal MPPI** (rolls out `π_θ` inside the frozen world model to warm-start `H = 12` MPPI trajectories + orbital exploration!).

**Pre-Registered Falsification Gates (Zero Goalpost Moving):**
- **Gate 0 (World Model Verification):** Cached `vit24_1200_cf_train` matches `v14`'s clean rotation physics (`rot_mae_h5 <= 10°`, `dth_corr_h5 >= 0.85`, beats `static_copy_baseline` 3/3).
- **Gate 1 (Rotation Reorientation Breakthrough on `rotation_stress_10`):** Winning long-horizon planner achieves **`ori_err_reduction_pct >= 40%`** AND **`final_ori_err_deg <= 45°`** (vs. `cem_h6_greedy` stuck around `~65°–77°`)!
- **Gate 2 (No Translation Regression on `standard_15`):** Keeps **`block_dist_reduction_pct >= 75%`**!
"""),
        code_cell("""# Cell 1: A100 GPU check, clean installs, and Drive mount
import os, gc, math, time, random, importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> A100 GPU.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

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
from torch.utils.checkpoint import checkpoint
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v16")
os.makedirs(OUT_DIR, exist_ok=True)
print("Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Exact v14 PushT+Clutter Dataset (1,200 Train / 120 Test) + 24x24 DINOv2 PCA-64 Grids + Frozen Oracle Probe
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
DINO_MODEL_ID = "facebook/dinov2-base"
TRAIN_EPS = 1200
TEST_EPS = 120
TOTAL_EPS = TRAIN_EPS + TEST_EPS
EP_LEN = 25
IMG_HI = 336
PCA_DIM = 64
ARENA_HALF = 1.80
AGENT_LIMIT = 1.55
STEP_SCALE = 0.28
DT_STEP = 0.20
SUBSTEPS = 10
AGENT_RAD = 0.17

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

grid_1d = np.linspace(-2.0, 2.0, IMG_HI, dtype=np.float32)
YY, XX = np.meshgrid(grid_1d, grid_1d, indexing="ij")
PATCH_P = int(round(40 * IMG_HI / 224.0))
MARGIN = int(round(12 * IMG_HI / 224.0))
PATCH_COORDS = [(0, 0), (0, IMG_HI - PATCH_P), (IMG_HI - PATCH_P, 0), (IMG_HI - PATCH_P, IMG_HI - PATCH_P)]
DRIFT_FREQ = np.array([0.07, 0.11, 0.15, 0.19], dtype=np.float32)
T_BAR_LOCAL = np.array([[-0.42, 0.12], [0.42, 0.12], [0.42, 0.34], [-0.42, 0.34]], dtype=np.float32)
T_STEM_LOCAL = np.array([[-0.12, -0.44], [0.12, -0.44], [0.12, 0.12], [-0.12, 0.12]], dtype=np.float32)

class PushTWorld:
    def __init__(self, ax, ay, tx, ty, theta):
        self.space = pymunk.Space(); self.space.gravity = (0.0, 0.0); self.space.damping = 0.02
        w = ARENA_HALF
        for p1, p2 in [((-w, -w), (w, -w)), ((w, -w), (w, w)), ((w, w), (-w, w)), ((-w, w), (-w, -w))]:
            seg = pymunk.Segment(self.space.static_body, p1, p2, 0.05); seg.elasticity = 0.2; seg.friction = 0.5
            self.space.add(seg)
        mass = 1.0
        self.t_body = pymunk.Body(mass, pymunk.moment_for_box(mass, (0.84, 0.78)))
        self.t_body.position = (float(tx), float(ty)); self.t_body.angle = float(theta)
        bar_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_BAR_LOCAL])
        stem_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_STEM_LOCAL])
        for sh in (bar_shape, stem_shape):
            sh.friction = 0.65; sh.elasticity = 0.10
        self.space.add(self.t_body, bar_shape, stem_shape)
        self.agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC); self.agent_body.position = (float(ax), float(ay))
        self.agent_shape = pymunk.Circle(self.agent_body, AGENT_RAD); self.agent_shape.friction = 0.65; self.agent_shape.elasticity = 0.05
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

def world_to_px336(xy_arr):
    span = IMG_HI - 2 * MARGIN
    u = MARGIN + (xy_arr[..., 0] + ARENA_HALF) / (2.0 * ARENA_HALF) * span
    v = MARGIN + (ARENA_HALF - xy_arr[..., 1]) / (2.0 * ARENA_HALF) * span
    return np.stack([u, v], axis=-1)

def render_pusht_336(state6, d4, n8):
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
    bar_px = [tuple(p) for p in world_to_px336((T_BAR_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    stem_px = [tuple(p) for p in world_to_px336((T_STEM_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    draw.polygon(stem_px, fill=(212, 118, 72), outline=(28, 22, 18))
    draw.polygon(bar_px, fill=(246, 174, 45), outline=(28, 22, 18))
    a_px = world_to_px336(np.array([ax, ay], dtype=np.float32))
    r_px = AGENT_RAD / (2.0 * ARENA_HALF) * (IMG_HI - 2 * MARGIN)
    draw.ellipse([a_px[0]-r_px, a_px[1]-r_px, a_px[0]+r_px, a_px[1]+r_px], fill=(42, 165, 245), outline=(245, 250, 255), width=3)
    draw.ellipse([a_px[0]-r_px*0.35, a_px[1]-r_px*0.35, a_px[0]+r_px*0.35, a_px[1]+r_px*0.35], fill=(220, 248, 255))
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)

def sample_safe_init(rng):
    tx = float(rng.uniform(-0.85, 0.85)); ty = float(rng.uniform(-0.85, 0.85))
    th = float(rng.uniform(-math.pi, math.pi)); ang = float(rng.uniform(0, 2 * math.pi))
    dist = float(rng.uniform(0.55, 0.90))
    ax = float(np.clip(tx + dist * math.cos(ang), -AGENT_LIMIT, AGENT_LIMIT))
    ay = float(np.clip(ty + dist * math.sin(ang), -AGENT_LIMIT, AGENT_LIMIT))
    return ax, ay, tx, ty, th

t0 = time.time()
rng = np.random.default_rng(202614)  # Exact v14 dataset seed!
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
    push_burst = 0; burst_dir = np.zeros(2, dtype=np.float32)
    for t in range(EP_LEN):
        st = states[e, t]
        if push_burst <= 0:
            if rng.random() < 0.78:
                off_xy = rng.normal(0.0, 0.28, size=2).astype(np.float32)
                vec = (st[2:4] + off_xy) - st[0:2]
                burst_dir = vec / (float(np.linalg.norm(vec)) + 1e-6)
                push_burst = int(rng.integers(3, 7))
            else:
                burst_dir = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                push_burst = int(rng.integers(1, 3))
        act = np.clip(burst_dir * rng.uniform(0.55, 1.0) + rng.normal(0.0, 0.16, size=2), -1.0, 1.0).astype(np.float32)
        push_burst -= 1
        actions[e, t] = act
        states[e, t + 1] = world.step(act)

print(f"Simulated {TOTAL_EPS} exact v14 PushT episodes in {time.time() - t0:.1f}s")

print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

def render_ep_336(e):
    return np.stack([render_pusht_336(states[e, t], drifts[e, t], noises[e, t]) for t in range(EP_LEN + 1)], axis=0)

print("Pass 1: Fitting train-only PCA-64 basis for 24x24 DINOv2...")
samp24 = []
with torch.no_grad():
    for e in range(0, TRAIN_EPS, 20):
        x336 = torch.from_numpy(render_ep_336(e)).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:].reshape(-1, 768).float()
        samp24.append(o24[torch.randperm(o24.shape[0], device=device)[:800]])
    X24 = torch.cat(samp24, dim=0); pm24 = X24.mean(dim=0, keepdim=True)
    _, _, V24 = torch.pca_lowrank(X24 - pm24, q=PCA_DIM, center=False); pp24 = V24[:, :PCA_DIM].contiguous()

sf24_all = torch.empty((TOTAL_EPS, EP_LEN + 1, PCA_DIM, 24, 24), device=device, dtype=torch.float16)
print(f"Pass 2: Extracting 24x24 DINOv2 PCA-64 grids for {TOTAL_EPS} eps directly onto A100 VRAM (~2.5 GB)...")
t_ex = time.time()
with torch.no_grad():
    for e in range(0, TOTAL_EPS, 4):
        bs = min(4, TOTAL_EPS - e)
        batch_np = np.concatenate([render_ep_336(e + k) for k in range(bs)], axis=0)
        x336 = torch.from_numpy(batch_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        sf24_all[e:e+bs] = ((o24.float() - pm24) @ pp24).reshape(bs, EP_LEN + 1, 24, 24, PCA_DIM).permute(0, 1, 4, 2, 3).half()
        if (e + bs) % 200 == 0 or (e + bs) == TOTAL_EPS:
            print(f"  Extracted {e + bs}/{TOTAL_EPS} eps ({time.time() - t_ex:.1f}s)")

ac_tr_gpu = torch.from_numpy(actions[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_gpu = torch.from_numpy(states[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
st_te_np = states[TRAIN_EPS:]

# Diagnostic-only Frozen Oracle Probe (never used during planning!)
class FrozenOracleReadout(nn.Module):
    def __init__(self, in_ch: int = 64, grid_sz: int = 24, num_kp: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.head = nn.Sequential(nn.Linear(2 * num_kp, 128), nn.SiLU(), nn.Linear(128, 6))
        coords = torch.linspace(-1.0, 1.0, grid_sz)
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
oracle_probe = FrozenOracleReadout(in_ch=PCA_DIM, grid_sz=24, num_kp=32).to(device)
opt_o = torch.optim.AdamW(oracle_probe.parameters(), lr=2e-3, weight_decay=1e-4)
Xtr_o = sf24_all[:TRAIN_EPS].reshape(-1, PCA_DIM, 24, 24)
Ytr_o = st_tr_gpu.reshape(-1, 6)
for ep in range(25):
    oracle_probe.train()
    perm = torch.randperm(Xtr_o.shape[0], device=device)
    for i in range(0, Xtr_o.shape[0], 256):
        idx = perm[i:i+256]
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            loss = F.mse_loss(oracle_probe(Xtr_o[idx].float()), Ytr_o[idx])
        opt_o.zero_grad(); loss.backward(); opt_o.step()
oracle_probe.eval()
for p_ in oracle_probe.parameters():
    p_.requires_grad = False
with torch.no_grad():
    Yp_o = torch.cat([oracle_probe(sf24_all[TRAIN_EPS+i:TRAIN_EPS+i+20].reshape(-1, PCA_DIM, 24, 24).float()) for i in range(0, TEST_EPS, 20)], dim=0).cpu().numpy()
Yte_o = st_te_np.reshape(-1, 6)
print(f"Frozen Oracle [24x24] -> Agent: {r2_np(Yte_o[:,0:2], Yp_o[:,0:2]):.4f} | BPos: {r2_np(Yte_o[:,2:4], Yp_o[:,2:4]):.4f} | BOri: {r2_np(Yte_o[:,4:6], Yp_o[:,4:6]):.4f} ({ang_mae_deg(Yte_o[:,4:6], Yp_o[:,4:6]):.2f} deg)")

th_te = np.arctan2(st_te_np[:, :, 5], st_te_np[:, :, 4])
dth_10 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 10] - th_te[:, 0]), np.cos(th_te[:, 10] - th_te[:, 0]))))
rot_ep_mask = dth_10 > 15.0
print(f"Held-out test eps rotating >15 deg in 10 steps: {rot_ep_mask.sum()}/{TEST_EPS} (mean rot h10={dth_10[rot_ep_mask].mean():.1f} deg)")
"""),
        code_cell("""# Cell 3: Train/Load 3 Seeds of Frozen 24x24 CF-Train World Model (w = 1.0 + 12.0*M, 8-Epoch Cached Refresh) + Verify Gate 0 (5 deg Rotation!)
class AdaLNTransformerBlock(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 8, act_dim: int = 2):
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
        return x + (0.1 + g2) * self.mlp(h2)

class SpatialViTWM(nn.Module):
    def __init__(self, in_ch: int = 64, grid_sz: int = 24, dim: int = 256, depth: int = 6, num_heads: int = 8, act_dim: int = 2):
        super().__init__()
        self.grid_sz = grid_sz
        self.in_proj = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
        self.pos_emb = nn.Parameter(torch.randn(1, grid_sz * grid_sz, dim) * 0.02)
        self.act_emb = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, act_dim))
        self.blocks = nn.ModuleList([AdaLNTransformerBlock(dim, num_heads, act_dim) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)
        coords = torch.linspace(-1.0, 1.0, grid_sz)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, f_t, a_t):
        N = f_t.shape[0]; G = self.grid_sz
        xy = self.grid_xy.expand(N, -1, -1, -1)
        a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, G, G)
        h = self.in_proj(torch.cat([f_t, xy, a_map], dim=1))
        tok = h.flatten(2).transpose(1, 2) + self.pos_emb
        a_c = a_t + self.act_emb(a_t)
        for blk in self.blocks:
            tok = blk(tok, a_c)
        tok = self.out_norm(tok).transpose(1, 2).reshape(N, -1, G, G)
        return f_t + self.out_proj(tok)

PROBE_ACTS_4 = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=device, dtype=torch.float32)
PROBE_ACTS_8 = torch.tensor([
    [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
    [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
], device=device, dtype=torch.float32)

@torch.no_grad()
def compute_cf_mask(model, f_grid, fast_4=False):
    B, C, G, _ = f_grid.shape
    pa = PROBE_ACTS_4 if fast_4 else PROBE_ACTS_8
    K = pa.shape[0]
    f_rep = f_grid.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_rep = pa.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        preds = model(f_rep, a_rep).float().reshape(B, K, C, G, G)
    sens = preds.var(dim=1).mean(dim=1, keepdim=True)
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

@torch.no_grad()
def refresh_cached_masks(model, sf_tr_fp16, chunk_frames=64):
    model.eval()
    N_ep, Tp1, C, G, _ = sf_tr_fp16.shape
    flat = sf_tr_fp16.reshape(-1, C, G, G)
    out_m = torch.empty((flat.shape[0], 1, G, G), device=device, dtype=torch.float16)
    for i in range(0, flat.shape[0], chunk_frames):
        out_m[i:i+chunk_frames] = compute_cf_mask(model, flat[i:i+chunk_frames].float(), fast_4=True).half()
    model.train()
    return out_m.reshape(N_ep, Tp1, 1, G, G)

@torch.no_grad()
def eval_wm_gate0(model, horizon=10):
    model.eval()
    sf_te = sf24_all[TRAIN_EPS:]
    y0_pred = oracle_probe(sf_te[:, 0].float()).cpu().numpy()
    th0_gt = np.arctan2(st_te_np[:, 0, 5], st_te_np[:, 0, 4])
    th0_pr = np.arctan2(y0_pred[:, 5], y0_pred[:, 4])
    f_roll = sf_te[:, 0].float()
    res = {}
    for h in range(1, horizon + 1):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            f_roll = model(f_roll, ac_te_gpu[:, h - 1]).float()
        if h in (5, 10):
            yp = oracle_probe(f_roll).cpu().numpy(); gt = st_te_np[:, h]
            th_gt = np.arctan2(gt[:, 5], gt[:, 4]); th_pr = np.arctan2(yp[:, 5], yp[:, 4])
            dth_gt = np.arctan2(np.sin(th_gt - th0_gt), np.cos(th_gt - th0_gt))
            dth_pr = np.arctan2(np.sin(th_pr - th0_pr), np.cos(th_pr - th0_pr))
            corr = float(np.corrcoef(dth_gt, dth_pr)[0, 1]) if np.std(dth_pr) > 1e-6 else 0.0
            res[f"bpos_h{h}"] = round(r2_np(gt[:, 2:4], yp[:, 2:4]), 4)
            res[f"bori_h{h}"] = round(r2_np(gt[:, 4:6], yp[:, 4:6]), 4)
            res[f"rot_mae_h{h}"] = round(ang_mae_deg(gt[rot_ep_mask, 4:6], yp[rot_ep_mask, 4:6]), 2)
            res[f"copy_rot_mae_h{h}"] = round(ang_mae_deg(gt[rot_ep_mask, 4:6], y0_pred[rot_ep_mask, 4:6]), 2)
            res[f"dth_corr_h{h}"] = round(corr, 4)
    return res

EPOCHS = 38
ROLL_H = 3
WARMUP_EP = 8
REFRESH_EVERY = 8
BATCH_EPS = 12
SAMPLES_PER_EP = 4
CF_ALPHA = 12.0
sf_tr = sf24_all[:TRAIN_EPS]

wm_models = {}
wm_rows = []
for seed in [0, 1, 2]:
    ckpt_path = os.path.join(OUT_DIR, f"v16_vit24_cf_seed{seed}.pt")
    set_seed(seed)
    model = SpatialViTWM(in_ch=PCA_DIM, grid_sz=24, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    if os.path.exists(ckpt_path):
        print(f"Loading existing v16 world-model checkpoint for seed {seed}: {ckpt_path}")
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        train_sec = ck.get("train_sec", 0.0)
    else:
        t_run = time.time()
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        cached_masks = None
        for ep in range(EPOCHS):
            if ep >= WARMUP_EP and ((ep - WARMUP_EP) % REFRESH_EVERY == 0):
                cached_masks = refresh_cached_masks(model, sf_tr)
            model.train()
            perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, BATCH_EPS):
                idx = perm[i:i+BATCH_EPS]
                seq = sf_tr[idx]; act = ac_tr_gpu[idx]; B = seq.shape[0]
                t_starts = torch.randint(0, EP_LEN - ROLL_H + 1, (B, SAMPLES_PER_EP), device=device)
                b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, SAMPLES_PER_EP)
                f_cur = seq[b_idx, t_starts].reshape(-1, PCA_DIM, 24, 24).float()
                if cached_masks is not None:
                    m_seq = cached_masks[idx]
                    m_0 = m_seq[b_idx, t_starts].reshape(-1, 1, 24, 24).float()
                    m_e = m_seq[b_idx, t_starts + ROLL_H].reshape(-1, 1, 24, 24).float()
                    # Full 1.0 background floor (exact v14 formula — avoids v15B's 0.15 goal-drift bug!)
                    w_map = 1.0 + CF_ALPHA * torch.maximum(m_0, m_e)
                    w_map = w_map / (w_map.mean(dim=(2, 3), keepdim=True) + 1e-6)
                else:
                    w_map = None
                loss = 0.0
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    for h in range(ROLL_H):
                        a_h = act[b_idx, t_starts + h].reshape(-1, 2)
                        f_tgt = seq[b_idx, t_starts + h + 1].reshape(-1, PCA_DIM, 24, 24).float()
                        f_cur = model(f_cur, a_h)
                        err2 = (f_cur - f_tgt) ** 2
                        if w_map is not None:
                            err2 = err2 * w_map
                        loss = loss + err2.mean() / ROLL_H
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()
        train_sec = round(time.time() - t_run, 1)
        torch.save({"model_state": model.state_dict(), "pm24": pm24.cpu(), "pp24": pp24.cpu(), "train_sec": train_sec}, ckpt_path)
        print(f"Saved frozen world-model checkpoint -> {ckpt_path} ({train_sec}s)")
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad = False
    g0 = eval_wm_gate0(model, horizon=10)
    g0.update({"seed": seed, "train_sec": train_sec, "pass_gate0": (g0["rot_mae_h5"] <= 10.0 and g0["dth_corr_h5"] >= 0.85)})
    print(f"[Gate 0 World Model Seed {seed}]", g0)
    wm_rows.append(g0)
    wm_models[seed] = model

pd.DataFrame(wm_rows).to_csv(os.path.join(OUT_DIR, "colab_v16_wm_gate0.csv"), index=False)
"""),
        code_cell("""# Cell 4: Train Goal-Conditioned Imagination Policy pi_theta(F_curr, F_goal) Purely on Unlabeled Buffer + Frozen World Model Imagination!
class GoalConditionedSpatialPolicy(nn.Module):
    # Purely visual: takes (f_curr, f_goal, f_goal - f_curr, coord_xy) -> action in [-1, 1]^2 (ZERO state labels!)
    def __init__(self, in_ch: int = 64, grid_sz: int = 24, num_kp: int = 32):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(in_ch * 3 + 2, 128, kernel_size=3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.GroupNorm(8, 128), nn.SiLU(),
        )
        self.kp_head = nn.Conv2d(128, num_kp, kernel_size=1)
        self.pool_head = nn.Conv2d(128, 64, kernel_size=1)
        self.mlp = nn.Sequential(
            nn.Linear(2 * num_kp + 64, 256), nn.SiLU(),
            nn.Linear(256, 128), nn.SiLU(),
            nn.Linear(128, 2),
        )
        coords = torch.linspace(-1.0, 1.0, grid_sz)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, f_curr, f_goal):
        N = f_curr.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        h = self.enc(torch.cat([f_curr, f_goal, f_goal - f_curr, xy], dim=1))
        logits = self.kp_head(h)
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        kp = torch.cat([(probs * xy[:, 0:1]).sum(dim=(2, 3)), (probs * xy[:, 1:2]).sum(dim=(2, 3))], dim=-1)
        gp = self.pool_head(h).mean(dim=(2, 3))
        return torch.tanh(self.mlp(torch.cat([kp, gp], dim=-1)))

def wm_step_ckpt(wm, f_in, a_in):
    return checkpoint(lambda f_, a_: wm(f_, a_), f_in, a_in, use_reentrant=False)

policy_models = {}
for seed in [0, 1, 2]:
    wm = wm_models[seed]
    wm.eval()
    pol_path = os.path.join(OUT_DIR, f"v16_imag_policy_seed{seed}.pt")
    set_seed(seed + 100)
    pol = GoalConditionedSpatialPolicy(in_ch=PCA_DIM, grid_sz=24, num_kp=32).to(device)
    if os.path.exists(pol_path):
        print(f"Loading existing imagination policy for seed {seed}")
        pol.load_state_dict(torch.load(pol_path, map_location=device, weights_only=False))
    else:
        t_p = time.time()
        opt_p = torch.optim.AdamW(pol.parameters(), lr=1.5e-3, weight_decay=1e-4)
        # Phase 1: Self-Supervised Hindsight Goal-Conditioned Pretraining on Unlabeled Buffer (100% Zero State Labels!)
        pol.train()
        for step in range(450):
            ep_i = torch.randint(0, TRAIN_EPS, (128,), device=device)
            t0_i = torch.randint(0, EP_LEN - 2, (128,), device=device)
            dt_i = torch.randint(1, 15, (128,), device=device)
            tg_i = torch.clamp(t0_i + dt_i, max=EP_LEN)
            fc = sf_tr[ep_i, t0_i].float()
            fg = sf_tr[ep_i, tg_i].float()
            a_gt = ac_tr_gpu[ep_i, t0_i]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss_bc = F.mse_loss(pol(fc, fg), a_gt)
            opt_p.zero_grad(); loss_bc.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt_p.step()

        # Phase 2: Differentiable Imagination Fine-Tuning through Frozen SpatialViTWM (H=8 imagined steps, M_goal weighted!)
        # Teaches the policy to steer & re-approach directly to minimize terminal unsupervised M(F) goal error!
        opt_imag = torch.optim.AdamW(pol.parameters(), lr=3.0e-4, weight_decay=1e-4)
        IMAG_H = 8
        IMAG_W = [0.0, 0.0, 0.0, 0.1, 0.2, 0.4, 0.8, 2.0]
        for step in range(140):
            ep_i = torch.randint(0, TRAIN_EPS, (20,), device=device)
            t0_i = torch.randint(0, EP_LEN - 10, (20,), device=device)
            dt_i = torch.randint(5, 16, (20,), device=device)
            tg_i = torch.clamp(t0_i + dt_i, max=EP_LEN)
            f_cur = sf_tr[ep_i, t0_i].float()
            fg = sf_tr[ep_i, tg_i].float()
            with torch.no_grad():
                m_g = compute_cf_mask(wm, fg, fast_4=True)
                m_0 = compute_cf_mask(wm, f_cur, fast_4=True)
                w_m = ((0.4 * m_0 + m_g).clamp(max=1.0) ** 1.5)
                w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
            loss_im = 0.0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(IMAG_H):
                    a_h = pol(f_cur, fg)
                    f_cur = wm_step_ckpt(wm, f_cur, a_h)
                    if IMAG_W[h] > 0.0:
                        loss_im = loss_im + IMAG_W[h] * ((f_cur.float() - fg).abs() * w_m).mean()
            # Tiny hindsight anchor so policy never exploits world-model out-of-distribution actions!
            a_gt0 = ac_tr_gpu[ep_i, t0_i]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss_anchor = 0.15 * F.mse_loss(pol(sf_tr[ep_i, t0_i].float(), fg), a_gt0)
            loss_tot = loss_im + loss_anchor
            opt_imag.zero_grad(); loss_tot.backward()
            torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0); opt_imag.step()
        torch.save(pol.state_dict(), pol_path)
        print(f"Trained & saved Imagination Policy seed {seed} in {time.time() - t_p:.1f}s (final imag_loss={loss_im.item():.4f})")
    pol.eval()
    for p_ in pol.parameters():
        p_.requires_grad = False
    policy_models[seed] = pol
"""),
        code_cell("""# Cell 5: 4-Way Closed-Loop Planner Showdown (standard_15 + rotation_stress_10, 3 Seeds) + Visual Reorientation Strips!
@torch.no_grad()
def encode_live(frames_336_np):
    x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
    out = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
    return ((out.float() - pm24) @ pp24).reshape(out.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2).contiguous()

# Precompute 32 smooth action-space orbital exploration arcs over H=12 (100% state-free! Back-out + sweep CW/CCW!)
def build_orbital_arcs(horizon=12, device=device):
    arcs = []
    # 8 compass pull-back directions x 4 sweeps (straight, CW-orbit, CCW-orbit, sharp-hook)
    t_lin = torch.linspace(0.0, 1.0, horizon, device=device)
    for k in range(8):
        ang0 = 2.0 * math.pi * k / 8.0
        for turn in [0.0, 1.35, -1.35, 2.2]:
            ang = ang0 + turn * t_lin
            mag = 0.85 * torch.ones_like(t_lin)
            arc = torch.stack([mag * torch.cos(ang), mag * torch.sin(ang)], dim=-1)
            arcs.append(arc)
    return torch.stack(arcs, dim=0).clamp(-1.0, 1.0)  # (32, H, 2)

ORBITAL_ARCS_12 = build_orbital_arcs(12, device)
TERM_WEIGHTS_12 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]

def sample_correlated_noise(n, horizon, beta=0.65, device=device):
    eps = torch.randn(n, horizon, 2, device=device)
    out = torch.empty_like(eps)
    scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
    out[:, 0] = eps[:, 0]
    for h in range(1, horizon):
        out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
    return out

# Controller 1: Exact v14 Greedy H=6 CEM Baseline
@torch.no_grad()
def plan_cem_h6_greedy(model, f_curr, f_goal, mask_goal, state_dict=None):
    horizon, n_samples, top_k, iters = 6, 96, 12, 3
    mu = torch.zeros(horizon, 2, device=device)
    std = torch.full((horizon, 2), 0.75, device=device)
    f0 = f_curr.expand(n_samples, -1, -1, -1); fg = f_goal.expand(n_samples, -1, -1, -1)
    m_cur = compute_cf_mask(model, f_curr, fast_4=False)
    w_mask = ((m_cur + mask_goal).clamp(max=1.0) ** 1.5)
    w_mask = w_mask / (w_mask.mean(dim=(2, 3), keepdim=True) + 1e-6)
    for _ in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, horizon, 2, device=device)).clamp(-1.0, 1.0)
        f = f0; cost = torch.zeros(n_samples, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                f = model(f, acts[:, h])
                w_h = 1.0 if h < horizon - 1 else 3.0
                cost = cost + w_h * ((f.float() - fg).abs() * w_mask).mean(dim=(1, 2, 3))
        elites = acts[torch.topk(cost, k=top_k, largest=False).indices]
        mu = elites.mean(dim=0); std = elites.std(dim=0).clamp(min=0.05)
    return mu[0].cpu().numpy()

# Helper: Unroll Imagination Policy inside Frozen World Model for H=12 to get a smart policy-guided action plan!
@torch.no_grad()
def policy_imagined_plan(model, pol, f_curr, f_goal, horizon=12):
    f = f_curr
    acts = []
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        for _ in range(horizon):
            a = pol(f.float(), f_goal)
            acts.append(a[0].float())
            f = model(f.float(), a.float())
    return torch.stack(acts, dim=0).clamp(-1.0, 1.0)  # (H, 2)

# Controllers 2 & 4: Long-Horizon H=12 Terminal-Weighted Warm-Started MPPI (with or without Imagination-Policy Warm-Start!)
@torch.no_grad()
def plan_mppi_h12(model, f_curr, f_goal, mask_goal, state_dict, pol=None):
    horizon, n_samples, iters = 12, 128, 3
    if state_dict.get("prev_mu") is not None:
        mu = torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
    else:
        mu = torch.zeros(horizon, 2, device=device)
    std = torch.full((horizon, 2), 0.65, device=device)

    pi_plan = policy_imagined_plan(model, pol, f_curr, f_goal, horizon=horizon) if pol is not None else None
    f0 = f_curr.expand(n_samples, -1, -1, -1); fg = f_goal.expand(n_samples, -1, -1, -1)
    m_cur = compute_cf_mask(model, f_curr, fast_4=False)
    # Emphasize goal-pose T-block footprint (mask_goal) while keeping current T-block visibility — 100% unsupervised!
    w_mask = ((0.45 * m_cur + mask_goal).clamp(max=1.0) ** 1.5)
    w_mask = w_mask / (w_mask.mean(dim=(2, 3), keepdim=True) + 1e-6)

    best_act_seq = mu.clone()
    best_cost_val = float("inf")

    for it in range(iters):
        if it == 0:
            if pi_plan is not None:
                # 32 orbital arcs + 36 perturbed around policy rollout + 60 perturbed around warm-started mu!
                a_orb = ORBITAL_ARCS_12
                a_pi = (pi_plan.unsqueeze(0) + 0.35 * sample_correlated_noise(36, horizon, 0.65, device)).clamp(-1.0, 1.0)
                a_pi[0] = pi_plan
                a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(60, horizon, 0.65, device)).clamp(-1.0, 1.0)
                a_mu[0] = mu
                acts = torch.cat([a_orb, a_pi, a_mu], dim=0)
            else:
                # 32 orbital arcs + 96 correlated warm-started samples!
                a_orb = ORBITAL_ARCS_12
                a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(96, horizon, 0.65, device)).clamp(-1.0, 1.0)
                a_mu[0] = mu
                acts = torch.cat([a_orb, a_mu], dim=0)
        else:
            acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(n_samples, horizon, 0.65, device)).clamp(-1.0, 1.0)
            acts[0] = best_act_seq

        f = f0; cost = torch.zeros(n_samples, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                f = model(f, acts[:, h])
                w_h = TERM_WEIGHTS_12[h]
                if w_h > 0.0:
                    cost = cost + w_h * ((f.float() - fg).abs() * w_mask).mean(dim=(1, 2, 3))

        min_idx = int(torch.argmin(cost).item())
        if float(cost[min_idx].item()) < best_cost_val:
            best_cost_val = float(cost[min_idx].item())
            best_act_seq = acts[min_idx].clone()

        # MPPI softmax-weighted mean & std update (temperature normalized by cost std for scale invariance!)
        c_norm = (cost - cost.min()) / (cost.std() + 1e-6)
        weights = F.softmax(-c_norm / 0.35, dim=0)
        mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        var = (weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0)
        std = torch.sqrt(var + 1e-4).clamp(min=0.06, max=0.75)

    state_dict["prev_mu"] = mu.detach().clone()
    return mu[0].cpu().numpy()

# Exact same Suite A (standard_15, seed 2026) and Suite B (rotation_stress_10, seed 9090) as v14!
PLAN_STEPS = 20
cem_rng = np.random.default_rng(2026)
std_tasks = []
while len(std_tasks) < 15:
    ax0, ay0, tx0, ty0, th0 = sample_safe_init(cem_rng)
    sim = PushTWorld(ax0, ay0, tx0, ty0, th0); st0 = sim.get_state()
    push_dir = (st0[2:4] - st0[0:2]) / (float(np.linalg.norm(st0[2:4] - st0[0:2])) + 1e-6)
    for _ in range(10):
        st_g = sim.step(np.clip(push_dir + cem_rng.normal(0.0, 0.25, size=2), -1.0, 1.0).astype(np.float32))
    if float(np.linalg.norm(st0[2:4] - st_g[2:4])) >= 0.35:
        std_tasks.append(((ax0, ay0, tx0, ty0, th0), st_g, cem_rng.uniform(0, 2*math.pi, 4).astype(np.float32),
                          cem_rng.uniform(0, 2*math.pi, 4).astype(np.float32), cem_rng.normal(0, 1.0, 8).astype(np.float32),
                          cem_rng.normal(0, 1.0, (PLAN_STEPS + 1, 8)).astype(np.float32)))

rot_rng = np.random.default_rng(9090)
rot_tasks = []
while len(rot_tasks) < 10:
    ax0, ay0, tx0, ty0, th0 = sample_safe_init(rot_rng)
    sim = PushTWorld(ax0, ay0, tx0, ty0, th0); st0 = sim.get_state()
    off = rot_rng.normal(0.0, 0.32, size=2).astype(np.float32)
    push_dir = ((st0[2:4] + off) - st0[0:2]); push_dir = push_dir / (float(np.linalg.norm(push_dir)) + 1e-6)
    for _ in range(12):
        st_g = sim.step(np.clip(push_dir + rot_rng.normal(0.0, 0.22, size=2), -1.0, 1.0).astype(np.float32))
    dth_g = abs(math.degrees(math.atan2(math.sin(math.atan2(st_g[5], st_g[4]) - th0), math.cos(math.atan2(st_g[5], st_g[4]) - th0))))
    if dth_g >= 35.0:
        rot_tasks.append(((ax0, ay0, tx0, ty0, th0), st_g, rot_rng.uniform(0, 2*math.pi, 4).astype(np.float32),
                          rot_rng.uniform(0, 2*math.pi, 4).astype(np.float32), rot_rng.normal(0, 1.0, 8).astype(np.float32),
                          rot_rng.normal(0, 1.0, (PLAN_STEPS + 1, 8)).astype(np.float32)))

CONTROLLERS = ["cem_h6_greedy", "mppi_h12_terminal", "imagination_policy_only", "imagination_policy_mppi"]
strip_captures = {}  # Capture visual frame strips on seed 0, rot_tasks indices [0, 1, 2]!

def eval_suite(suite_name, task_list):
    g_frames = np.stack([render_pusht_336(t[1], np.sin(t[3]), t[4]) for t in task_list], axis=0)
    g_p64 = encode_live(g_frames)
    rows = []
    for seed in [0, 1, 2]:
        wm = wm_models[seed]; pol = policy_models[seed]
        g_masks = compute_cf_mask(wm, g_p64, fast_4=False)
        for ctrl in CONTROLLERS:
            t_c = time.time()
            init_bd, final_bd, min_bd, init_oe, final_oe, min_oe = [], [], [], [], [], []
            for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(task_list):
                world = PushTWorld(*init_cfg); st = world.get_state()
                th_g = math.atan2(st_g[5], st_g[4])
                def oerr(s_):
                    th_c = math.atan2(s_[5], s_[4])
                    return abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g))))
                init_bd.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                init_oe.append(oerr(st))
                bhist = [init_bd[-1]]; ohist = [init_oe[-1]]
                fg = g_p64[idx:idx+1]; mg = g_masks[idx:idx+1]
                pstate = {}
                capture = (suite_name == "rotation_stress_10" and seed == 0 and idx in (0, 1, 2) and ctrl in ("cem_h6_greedy", "mppi_h12_terminal", "imagination_policy_mppi"))
                frames_cap = []
                for t in range(PLAN_STEPS):
                    fr_t = render_pusht_336(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])
                    if capture and t in (0, 4, 8, 12, 16):
                        frames_cap.append((t, fr_t.transpose(1, 2, 0), oerr(st)))
                    fc = encode_live(fr_t[None])
                    if ctrl == "cem_h6_greedy":
                        act = plan_cem_h6_greedy(wm, fc, fg, mg)
                    elif ctrl == "mppi_h12_terminal":
                        act = plan_mppi_h12(wm, fc, fg, mg, pstate, pol=None)
                    elif ctrl == "imagination_policy_only":
                        act = pol(fc, fg)[0].float().cpu().numpy()
                    else:
                        act = plan_mppi_h12(wm, fc, fg, mg, pstate, pol=pol)
                    st = world.step(act)
                    bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                    ohist.append(oerr(st))
                if capture:
                    fr_end = render_pusht_336(st, np.sin(phase_live + DRIFT_FREQ * PLAN_STEPS), n_live_seq[PLAN_STEPS])
                    frames_cap.append((PLAN_STEPS, fr_end.transpose(1, 2, 0), oerr(st)))
                    strip_captures[(idx, ctrl)] = (frames_cap, g_frames[idx].transpose(1, 2, 0))
                final_bd.append(bhist[-1]); min_bd.append(min(bhist))
                final_oe.append(ohist[-1]); min_oe.append(min(ohist))
            mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
            ioe, foe = float(np.mean(init_oe)), float(np.mean(final_oe))
            r = {
                "suite": suite_name, "controller": ctrl, "seed": seed, "eval_sec": round(time.time() - t_c, 1),
                "init_block_dist": round(mi, 4), "final_block_dist": round(mf, 4),
                "min_block_dist": round(float(np.mean(min_bd)), 4),
                "block_dist_reduction_pct": round(100.0 * (1.0 - mf / mi), 2),
                "init_ori_err_deg": round(ioe, 2), "final_ori_err_deg": round(foe, 2),
                "min_ori_err_deg": round(float(np.mean(min_oe)), 2),
                "ori_err_reduction_pct": round(100.0 * (1.0 - foe / max(ioe, 1e-6)), 2),
            }
            print(r)
            rows.append(r)
    return rows

all_rows = eval_suite("standard_15", std_tasks) + eval_suite("rotation_stress_10", rot_tasks)
df_plan = pd.DataFrame(all_rows)
df_plan.to_csv(os.path.join(OUT_DIR, "colab_v16_planner_cem.csv"), index=False)
print("\\n=== v16 4-Way Closed-Loop Planner Showdown Means (3 Seeds) ===")
print(df_plan.groupby(["suite", "controller"]).mean(numeric_only=True).round(4).to_string())

# Save Visual Reorientation Frame Strips (Greedy H=6 CEM vs H=12 MPPI vs Imagination-Policy MPPI!)
fig, axes = plt.subplots(6, 7, figsize=(20, 17))
fig.suptitle("JEPA v16 Visual Reorientation Strips (Rotation-Stress Tasks 0 & 1, Seed 0 — Mismatched Clutter)", fontsize=14, fontweight="bold")
row_i = 0
for task_idx in [0, 1]:
    for ctrl in ["cem_h6_greedy", "mppi_h12_terminal", "imagination_policy_mppi"]:
        caps, g_rgb = strip_captures[(task_idx, ctrl)]
        for col_i, (t_step, rgb, oerr_deg) in enumerate(caps):
            axes[row_i, col_i].imshow(rgb)
            axes[row_i, col_i].set_title(f"t={t_step} ({oerr_deg:.0f}°)" if col_i > 0 else f"T{task_idx} {ctrl}\\nt=0 ({oerr_deg:.0f}°)", fontsize=8)
            axes[row_i, col_i].axis("off")
        axes[row_i, 6].imshow(g_rgb)
        axes[row_i, 6].set_title("GOAL POSE\\n(diff clutter)", fontsize=8, fontweight="bold")
        axes[row_i, 6].axis("off")
        row_i += 1
plt.tight_layout()
strip_path = os.path.join(OUT_DIR, "colab_v16_reorientation_strips.png")
plt.savefig(strip_path, dpi=140)
plt.show()
print("Saved visual reorientation strips:", strip_path)
"""),
        code_cell("""# Cell 6: Plot v16 Showdown Dashboard + Pre-Registered Gate Verdict
order = CONTROLLERS
colors = ["#94a3b8", "#264653", "#e9c46a", "#e76f51"]
std_m = df_plan[df_plan["suite"] == "standard_15"].groupby("controller").mean(numeric_only=True).reindex(order)
rot_m = df_plan[df_plan["suite"] == "rotation_stress_10"].groupby("controller").mean(numeric_only=True).reindex(order)

fig, axes = plt.subplots(2, 3, figsize=(19, 9.5))
fig.suptitle("JEPA v16 (A100): 4-Way Closed-Loop Rotation Planner Showdown (Frozen 5.2° CF-Train World Model)", fontsize=14, fontweight="bold")

panels = [
    (axes[0, 0], rot_m, "ori_err_reduction_pct", "Rot-Stress: Ori Error Reduction % (↑, Gate >=40%)", 40.0),
    (axes[0, 1], rot_m, "final_ori_err_deg",     "Rot-Stress: Final Ori Error deg (↓, Gate <=45°)", 45.0),
    (axes[0, 2], rot_m, "block_dist_reduction_pct", "Rot-Stress: T-Block Dist Reduction % (↑)", None),
    (axes[1, 0], std_m, "block_dist_reduction_pct", "Std-15: T-Block Dist Reduction % (↑, Gate >=75%)", 75.0),
    (axes[1, 1], std_m, "final_ori_err_deg",     "Std-15: Final Ori Error deg (↓)", None),
    (axes[1, 2], rot_m, "min_ori_err_deg",       "Rot-Stress: Min Ori Error Reached deg (↓)", None),
]
for ax, df_p, col, title, gate in panels:
    df_p[col].plot(kind="bar", ax=ax, color=colors, edgecolor="#111827")
    if gate is not None:
        ax.axhline(gate, color="#dc2626", linestyle="--", linewidth=1.6, label=f"gate={gate}")
        ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10); ax.tick_params(axis="x", rotation=18, labelsize=8.5); ax.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v16_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved v16 dashboard:", dash_path)

for ctrl in order:
    r_red = float(rot_m.loc[ctrl, "ori_err_reduction_pct"])
    r_deg = float(rot_m.loc[ctrl, "final_ori_err_deg"])
    s_red = float(std_m.loc[ctrl, "block_dist_reduction_pct"])
    ok = (r_red >= 40.0) and (r_deg <= 45.0) and (s_red >= 75.0)
    print(f"VERDICT [{ctrl:24s}] RotRed={r_red:6.2f}% | RotFinal={r_deg:5.2f} deg | StdRed={s_red:6.2f}% -> {'PASS ALL GATES' if ok else 'FAIL'}")
"""),
        code_cell("""# Cell 7: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v16 A100 planner artifacts & checkpoints saved to Drive. Disconnecting runtime...")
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
            "colab": {"provenance": [], "gpuType": "A100"},
        },
        "cells": cells,
    }
    os.makedirs("notebooks", exist_ok=True)
    out = "notebooks/v16_colab_a100_planner_showdown.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
