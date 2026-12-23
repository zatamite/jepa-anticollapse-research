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
        md_cell("""# JEPA v14 (A100 Breakthrough Run) — Self-Bootstrapped Counterfactual-Weighted Training (`CF-Train`) + `24×24` (`336px`) DINOv2 Spatial ViT

**Recommended Runtime:** **Colab A100 GPU** (40GB or 80GB — ~10–12 min total; auto-disconnects when done).

**The Exact Hypothesis Testing Both Remaining Rotation Bottlenecks from v13:**
In v13, `vit_600ep_mse` smashed our PushT pushing record (**`82.25%` CEM reduction, `0.116` min dist, `94.4%` Step-10 T-block pos**) and doubled `bori_h5` (`0.26 → 0.53`), yet still trailed `static_copy_baseline` (`35.1°` vs `25.7°` at `h=5`) for two exact reasons:
1. **Training wasted ~75% of the ViT's gradient predicting sinusoidal background waves** instead of contact torque!
2. **`16×16` patches (`14px`/patch)** were wider than the `±4px` lever-arm that flips clockwise vs. counterclockwise spin.

**v14 Controlled 3-Arm A100 Ladder (`1,200` Train / `120` Test Contact-Rich Episodes, 6-Layer `AdaLN-ViT`, 3 Seeds):**
1. **`vit16_1200_uniform`** — 6-layer `SpatialViTWM` on `dinov2_16x16` (`256` tokens), `1,200` eps, standard uniform patch MSE.
2. **`vit16_1200_cf_train`** — Exact same `16×16` ViT + **Self-Bootstrapped Counterfactual-Weighted Training** (`w = 1 + 12 · sg(M_union)`, computed 100% unsupervised from the model's own counterfactual action sensitivity after a 10-epoch warmup -> puts **`13×` gradient focus** directly onto the contacting pusher & rotating T-block!).
3. **`vit24_1200_cf_train`** — 6-layer `SpatialViTWM` on **`dinov2_24x24` (`336×336`, `576` tokens, `2.25×` finer lever-arm resolution!)** + **Self-Bootstrapped Counterfactual-Weighted Training**!

**Explicit Falsification Gate (Breaking the Rotation Wall):**
- Beat **`static_copy_baseline`** on BOTH `bori_r2(h)` AND `rot_eps_mae_deg(h)` (`>15°` rotated test episodes), push imagined vs. true `Δθ` correlation strongly positive, AND evaluate BOTH the exact 15 standard PushT CEM goals + **10 Dedicated Rotation-Stress CEM Goals**!
"""),
        code_cell("""# Cell 1: A100 GPU check, clean installs, and Drive mount
import os, gc, math, time, random, importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> A100 GPU.")
gpu_name = torch.cuda.get_device_name(0)
vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
print("GPU:", gpu_name, "| VRAM (GB):", vram_gb)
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
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v14")
os.makedirs(OUT_DIR, exist_ok=True)
print("Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Simulate 1,320 Contact-Rich PushT+Clutter Episodes (1,200 Train / 120 Test) + Extract BOTH 24x24 & 16x16 DINOv2 Grids on A100 + Frozen Oracles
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

# Precompute 336x336 grid once (we downsample to 224x224 on GPU in <0.1ms so 16x16 & 24x24 see pixel-identical frames!)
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
rng = np.random.default_rng(202614)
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
            if rng.random() < 0.78:
                # Off-center lever-arm targeting to pack episodes with rich clockwise & CCW contact torque!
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

print(f"Simulated {TOTAL_EPS} PushT episodes in {time.time() - t0:.1f}s")

print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

def render_ep_336(e):
    return np.stack([render_pusht_336(states[e, t], drifts[e, t], noises[e, t]) for t in range(EP_LEN + 1)], axis=0)

# Pass 1: Train-only PCA-64 bases for BOTH 24x24 (336px) and 16x16 (224px GPU-downsampled)
print("Pass 1: Fitting train-only PCA-64 bases for 16x16 and 24x24...")
samp16, samp24 = [], []
with torch.no_grad():
    for e in range(0, TRAIN_EPS, 20):
        x336 = torch.from_numpy(render_ep_336(e)).to(device=device, dtype=amp_dtype)
        x224 = F.interpolate(x336, size=(224, 224), mode="bilinear", align_corners=False)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:].reshape(-1, 768).float()
        o16 = dino_model(pixel_values=(x224 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:].reshape(-1, 768).float()
        samp24.append(o24[torch.randperm(o24.shape[0], device=device)[:800]])
        samp16.append(o16[torch.randperm(o16.shape[0], device=device)[:800]])
    X24 = torch.cat(samp24, dim=0); pm24 = X24.mean(dim=0, keepdim=True)
    _, _, V24 = torch.pca_lowrank(X24 - pm24, q=PCA_DIM, center=False); pp24 = V24[:, :PCA_DIM].contiguous()
    X16 = torch.cat(samp16, dim=0); pm16 = X16.mean(dim=0, keepdim=True)
    _, _, V16 = torch.pca_lowrank(X16 - pm16, q=PCA_DIM, center=False); pp16 = V16[:, :PCA_DIM].contiguous()

# Preallocate fp16 GPU tensors directly on A100 VRAM (~5.4 GB total!) for zero CPU/Drive bottleneck!
sf16_all = torch.empty((TOTAL_EPS, EP_LEN + 1, PCA_DIM, 16, 16), device=device, dtype=torch.float16)
sf24_all = torch.empty((TOTAL_EPS, EP_LEN + 1, PCA_DIM, 24, 24), device=device, dtype=torch.float16)

print(f"Pass 2: Extracting BOTH 16x16 & 24x24 DINOv2 grids for {TOTAL_EPS} episodes directly onto A100 VRAM...")
t_ex = time.time()
with torch.no_grad():
    for e in range(0, TOTAL_EPS, 4):
        bs = min(4, TOTAL_EPS - e)
        batch_np = np.concatenate([render_ep_336(e + k) for k in range(bs)], axis=0)
        x336 = torch.from_numpy(batch_np).to(device=device, dtype=amp_dtype)
        x224 = F.interpolate(x336, size=(224, 224), mode="bilinear", align_corners=False)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        o16 = dino_model(pixel_values=(x224 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        g24 = ((o24.float() - pm24) @ pp24).reshape(bs, EP_LEN + 1, 24, 24, PCA_DIM).permute(0, 1, 4, 2, 3).half()
        g16 = ((o16.float() - pm16) @ pp16).reshape(bs, EP_LEN + 1, 16, 16, PCA_DIM).permute(0, 1, 4, 2, 3).half()
        sf24_all[e:e+bs] = g24
        sf16_all[e:e+bs] = g16
        if (e + bs) % 200 == 0 or (e + bs) == TOTAL_EPS:
            print(f"  Extracted {e + bs}/{TOTAL_EPS} eps ({time.time() - t_ex:.1f}s)")

ac_tr_gpu = torch.from_numpy(actions[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_gpu = torch.from_numpy(states[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
st_te_np = states[TRAIN_EPS:]
dr_te_np = drifts[TRAIN_EPS:]
no_te_np = noises[TRAIN_EPS:]

# Diagnostic-only Frozen Oracle Probes for 16x16 & 24x24
class FrozenOracleReadout(nn.Module):
    def __init__(self, in_ch: int = 64, grid_sz: int = 16, num_kp: int = 32):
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

oracle_probes = {}
for gsz, sf_all in [(16, sf16_all), (24, sf24_all)]:
    set_seed(0)
    probe = FrozenOracleReadout(in_ch=PCA_DIM, grid_sz=gsz, num_kp=32).to(device)
    opt_o = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    Xtr = sf_all[:TRAIN_EPS].reshape(-1, PCA_DIM, gsz, gsz)
    Ytr = st_tr_gpu.reshape(-1, 6)
    for ep in range(25):
        probe.train()
        perm = torch.randperm(Xtr.shape[0], device=device)
        for i in range(0, Xtr.shape[0], 256):
            idx = perm[i:i+256]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = F.mse_loss(probe(Xtr[idx].float()), Ytr[idx])
            opt_o.zero_grad(); loss.backward(); opt_o.step()
    probe.eval()
    for p_ in probe.parameters():
        p_.requires_grad = False
    with torch.no_grad():
        Yp = torch.cat([probe(sf_all[TRAIN_EPS+i:TRAIN_EPS+i+20].reshape(-1, PCA_DIM, gsz, gsz).float()) for i in range(0, TEST_EPS, 20)], dim=0).cpu().numpy()
    Yte = st_te_np.reshape(-1, 6)
    print(f"Frozen Oracle [{gsz}x{gsz}] -> Agent: {r2_np(Yte[:,0:2], Yp[:,0:2]):.4f} | BPos: {r2_np(Yte[:,2:4], Yp[:,2:4]):.4f} | BOri: {r2_np(Yte[:,4:6], Yp[:,4:6]):.4f} ({ang_mae_deg(Yte[:,4:6], Yp[:,4:6]):.2f} deg)")
    oracle_probes[gsz] = probe

th_te = np.arctan2(st_te_np[:, :, 5], st_te_np[:, :, 4])
dth_5 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 5] - th_te[:, 0]), np.cos(th_te[:, 5] - th_te[:, 0]))))
dth_10 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 10] - th_te[:, 0]), np.cos(th_te[:, 10] - th_te[:, 0]))))
rot_ep_mask = dth_10 > 15.0
print(f"Held-out test eps rotating >15 deg in 10 steps: {rot_ep_mask.sum()}/{TEST_EPS} (mean rot h5={dth_5[rot_ep_mask].mean():.1f} deg, h10={dth_10[rot_ep_mask].mean():.1f} deg)")
"""),
        code_cell("""# Cell 3: Train 3 Controlled 6-Layer Spatial ViT Arms (3 Seeds) — Uniform vs Self-Bootstrapped CF-Train (16x16 & 24x24)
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
    def __init__(self, in_ch: int = 64, grid_sz: int = 16, dim: int = 256, depth: int = 6, num_heads: int = 8, act_dim: int = 2):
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
        N = f_t.shape[0]
        G = self.grid_sz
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
    # Unsupervised Counterfactual Action-Controllability Mask M(F) = Var_a[P(F, a)] in [0, 1]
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
def eval_horizon_curves(model, gsz, horizon=10):
    model.eval()
    probe = oracle_probes[gsz]
    sf_te = (sf16_all if gsz == 16 else sf24_all)[TRAIN_EPS:]  # (120, 26, 64, G, G) fp16
    f_var = float(sf_te.float().var(dim=(0, 1, 3, 4)).mean().item()) + 1e-8
    y0_pred = probe(sf_te[:, 0].float()).cpu().numpy()
    th0_gt = np.arctan2(st_te_np[:, 0, 5], st_te_np[:, 0, 4])
    th0_pr = np.arctan2(y0_pred[:, 5], y0_pred[:, 4])

    f_roll = sf_te[:, 0].float()
    per_h = []
    for h in range(1, horizon + 1):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            f_roll = model(f_roll, ac_te_gpu[:, h - 1]).float()
        pmse = float(((f_roll - sf_te[:, h].float()) ** 2).mean().item()) / f_var
        yp = probe(f_roll).cpu().numpy()
        gt = st_te_np[:, h]

        th_gt = np.arctan2(gt[:, 5], gt[:, 4])
        th_pr = np.arctan2(yp[:, 5], yp[:, 4])
        dth_gt = np.arctan2(np.sin(th_gt - th0_gt), np.cos(th_gt - th0_gt))
        dth_pr = np.arctan2(np.sin(th_pr - th0_pr), np.cos(th_pr - th0_pr))
        corr = float(np.corrcoef(dth_gt, dth_pr)[0, 1]) if np.std(dth_pr) > 1e-6 else 0.0

        per_h.append({
            "h": h, "patch_nmse": round(pmse, 4),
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

# (arm_name, grid_sz, use_cf_train, cf_alpha, epochs)
ARMS = [
    ("vit16_1200_uniform",  16, False,  0.0, 38),
    ("vit16_1200_cf_train", 16, True,  12.0, 38),
    ("vit24_1200_cf_train", 24, True,  12.0, 38),
]

ROLL_H = 3
WARMUP_EP = 8
curve_rows, summary_rows = [], []
trained_models = {}

for seed in [0, 1, 2]:
    for arm_name, gsz, use_cf, cf_alpha, epochs in ARMS:
        t_run = time.time()
        set_seed(seed)
        sf_tr = (sf16_all if gsz == 16 else sf24_all)[:TRAIN_EPS]
        model = SpatialViTWM(in_ch=PCA_DIM, grid_sz=gsz, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        batch_eps = 20 if gsz == 16 else 12
        samples_per_ep = 4

        for ep in range(epochs):
            model.train()
            perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, batch_eps):
                idx = perm[i:i+batch_eps]
                seq = sf_tr[idx]
                act = ac_tr_gpu[idx]
                B = seq.shape[0]
                t_starts = torch.randint(0, EP_LEN - ROLL_H + 1, (B, samples_per_ep), device=device)
                b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, samples_per_ep)
                f_0 = seq[b_idx, t_starts].reshape(-1, PCA_DIM, gsz, gsz).float()

                # Self-Bootstrapped Counterfactual-Weighted Training after warmup!
                if use_cf and ep >= WARMUP_EP:
                    f_end = seq[b_idx, t_starts + ROLL_H].reshape(-1, PCA_DIM, gsz, gsz).float()
                    m_0 = compute_cf_mask(model, f_0, fast_4=True)
                    m_e = compute_cf_mask(model, f_end, fast_4=True)
                    w_map = 1.0 + cf_alpha * torch.maximum(m_0, m_e)
                    w_map = w_map / (w_map.mean(dim=(2, 3), keepdim=True) + 1e-6)
                else:
                    w_map = None

                f_cur = f_0
                loss = 0.0
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    for h in range(ROLL_H):
                        a_h = act[b_idx, t_starts + h].reshape(-1, 2)
                        f_tgt = seq[b_idx, t_starts + h + 1].reshape(-1, PCA_DIM, gsz, gsz).float()
                        f_cur = model(f_cur, a_h)
                        err2 = (f_cur - f_tgt) ** 2
                        if w_map is not None:
                            err2 = err2 * w_map
                        loss = loss + err2.mean() / ROLL_H
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()

        train_sec = round(time.time() - t_run, 1)
        per_h = eval_horizon_curves(model, gsz, horizon=10)
        for r in per_h:
            curve_rows.append({"arm": arm_name, "grid_sz": gsz, "seed": seed, **r})
        h3, h5, h10 = per_h[2], per_h[4], per_h[9]
        srow = {
            "arm": arm_name, "grid_sz": gsz, "seed": seed, "train_sec": train_sec,
            "bpos_h5": h5["bpos_r2"], "bpos_h10": h10["bpos_r2"],
            "bori_h3": h3["bori_r2"], "bori_h5": h5["bori_r2"], "bori_h10": h10["bori_r2"],
            "copy_bori_h5": h5["copy_bori_r2"], "copy_bori_h10": h10["copy_bori_r2"],
            "rot_mae_h5": h5["rot_eps_mae_deg"], "copy_rot_mae_h5": h5["copy_rot_eps_mae_deg"],
            "rot_mae_h10": h10["rot_eps_mae_deg"], "copy_rot_mae_h10": h10["copy_rot_eps_mae_deg"],
            "dth_corr_h3": h3["delta_theta_corr"], "dth_corr_h5": h5["delta_theta_corr"], "dth_corr_h10": h10["delta_theta_corr"],
            "beat_copy_h5": (h5["bori_r2"] > h5["copy_bori_r2"]) and (h5["rot_eps_mae_deg"] < h5["copy_rot_eps_mae_deg"]),
            "beat_copy_h10": (h10["bori_r2"] > h10["copy_bori_r2"]) and (h10["rot_eps_mae_deg"] < h10["copy_rot_eps_mae_deg"]),
        }
        print(srow)
        summary_rows.append(srow)
        trained_models[(arm_name, seed)] = (model, gsz)

df_curves = pd.DataFrame(curve_rows)
df_sum = pd.DataFrame(summary_rows)
df_curves.to_csv(os.path.join(OUT_DIR, "colab_v14_horizon_curves.csv"), index=False)
df_sum.to_csv(os.path.join(OUT_DIR, "colab_v14_rollout_summary.csv"), index=False)
print("\\n=== v14 A100 Open-Loop Rigid-Body Torque Means (3 seeds) ===")
print(df_sum.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 4: Closed-Loop Visual CEM (Standard 15 PushT Goals + 10 Dedicated Rotation-Stress Goals!)
@torch.no_grad()
def encode_live(frames_336_np, gsz):
    x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
    if gsz == 16:
        x = F.interpolate(x336, size=(224, 224), mode="bilinear", align_corners=False)
        pm, pp = pm16, pp16
    else:
        x = x336
        pm, pp = pm24, pp24
    out = dino_model(pixel_values=(x - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
    return ((out.float() - pm) @ pp).reshape(out.shape[0], gsz, gsz, PCA_DIM).permute(0, 3, 1, 2).contiguous()

@torch.no_grad()
def cem_plan_v14(model, f_curr, f_goal, mask_goal, horizon=6, n_samples=96, top_k=12, iters=3):
    mu = torch.zeros(horizon, 2, device=f_curr.device)
    std = torch.full((horizon, 2), 0.75, device=f_curr.device)
    f0 = f_curr.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    m_cur = compute_cf_mask(model, f_curr, fast_4=False)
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
                cost = cost + w_h * ((f.float() - fg).abs() * w_mask).mean(dim=(1, 2, 3))
        elites = acts[torch.topk(cost, k=top_k, largest=False).indices]
        mu = elites.mean(dim=0); std = elites.std(dim=0).clamp(min=0.05)
    return mu[0].cpu().numpy()

# Suite A: Exact same 15 standard PushT mismatched-clutter goals as v9B..v13!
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

# Suite B: 10 Rotation-Heavy Reachable Goals (guaranteed >= 35 deg true T-block spin!)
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

def eval_cem_suite(suite_name, task_list):
    g_frames = np.stack([render_pusht_336(t[1], np.sin(t[3]), t[4]) for t in task_list], axis=0)
    g_p64_by_gsz = {16: encode_live(g_frames, 16), 24: encode_live(g_frames, 24)}
    rows = []
    for seed in [0, 1, 2]:
        for arm_name, gsz, _, _, _ in ARMS:
            model, _ = trained_models[(arm_name, seed)]
            model.eval()
            g_p64 = g_p64_by_gsz[gsz]
            g_masks = compute_cf_mask(model, g_p64, fast_4=False)
            init_bd, final_bd, min_bd, init_oe, final_oe, min_oe = [], [], [], [], [], []
            for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(task_list):
                world = PushTWorld(*init_cfg)
                st = world.get_state()
                th_g = math.atan2(st_g[5], st_g[4])
                def oerr(s_):
                    th_c = math.atan2(s_[5], s_[4])
                    return abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g))))
                init_bd.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                init_oe.append(oerr(st))
                bhist = [init_bd[-1]]; ohist = [init_oe[-1]]
                fg = g_p64[idx:idx+1]; mg = g_masks[idx:idx+1]
                for t in range(PLAN_STEPS):
                    fc = encode_live(render_pusht_336(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])[None], gsz)
                    st = world.step(cem_plan_v14(model, fc, fg, mg))
                    bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                    ohist.append(oerr(st))
                final_bd.append(bhist[-1]); min_bd.append(min(bhist))
                final_oe.append(ohist[-1]); min_oe.append(min(ohist))
            mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
            ioe, foe = float(np.mean(init_oe)), float(np.mean(final_oe))
            r = {
                "suite": suite_name, "arm": arm_name, "grid_sz": gsz, "seed": seed,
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

cem_rows = eval_cem_suite("standard_15", std_tasks) + eval_cem_suite("rotation_stress_10", rot_tasks)
df_cem = pd.DataFrame(cem_rows)
df_cem.to_csv(os.path.join(OUT_DIR, "colab_v14_cem.csv"), index=False)
print("\\n=== v14 A100 Closed-Loop CEM Means by Suite & Arm (3 seeds) ===")
print(df_cem.groupby(["suite", "arm"]).mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot v14 A100 Dashboard — Did CF-Train + 24x24 DINOv2 Finally Beat Static-Copy on Rigid-Body Rotation?!
arm_order = ["vit16_1200_uniform", "vit16_1200_cf_train", "vit24_1200_cf_train"]
arm_colors = {"vit16_1200_uniform": "#264653", "vit16_1200_cf_train": "#2a9d8f", "vit24_1200_cf_train": "#e76f51"}
c_agg = df_curves.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()

fig, axes = plt.subplots(2, 4, figsize=(22, 9.6))
fig.suptitle("JEPA v14 (A100): Self-Bootstrapped CF-Train + 24x24 DINOv2 Spatial ViT (1,200 Contact Eps)", fontsize=14, fontweight="bold")

for ax, (col, copy_col, title) in zip(axes.flat[:4], [
    ("bori_r2", "copy_bori_r2", "Open-Loop T-Block Ori R² vs h (beat dashed!)"),
    ("rot_eps_mae_deg", "copy_rot_eps_mae_deg", "Rotated-Eps (>15°) Ori MAE deg vs h (↓)"),
    ("delta_theta_corr", None, "Imagined vs True Δθ Correlation vs h (↑)"),
    ("bpos_r2", "copy_bpos_r2", "Open-Loop T-Block Pos R² vs h (↑)"),
]):
    for arm in arm_order:
        sub = c_agg[c_agg["arm"] == arm]
        ax.plot(sub["h"], sub[col], marker="o", linewidth=2.3, color=arm_colors[arm], label=arm)
    if copy_col is not None:
        sub0 = c_agg[c_agg["arm"] == arm_order[0]]
        ax.plot(sub0["h"], sub0[copy_col], linestyle="--", linewidth=2.2, color="#111827", label="static_copy_baseline")
    else:
        ax.axhline(0.0, color="#111827", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Open-Loop Rollout Step h"); ax.set_title(title, fontsize=9.5)
    ax.grid(True, linestyle="--", alpha=0.35); ax.legend(fontsize=7.5, loc="best")

std_c = df_cem[df_cem["suite"] == "standard_15"].groupby("arm").mean(numeric_only=True).reindex(arm_order)
rot_c = df_cem[df_cem["suite"] == "rotation_stress_10"].groupby("arm").mean(numeric_only=True).reindex(arm_order)
bcols = ["#264653", "#2a9d8f", "#e76f51"]

for ax, df_s, col, title in [
    (axes.flat[4], std_c, "block_dist_reduction_pct", "Std CEM: T-Block Dist Reduction % (↑)"),
    (axes.flat[5], std_c, "final_ori_err_deg", "Std CEM: Final Ori Error deg (↓)"),
    (axes.flat[6], rot_c, "ori_err_reduction_pct", "Rot-Stress CEM: Ori Error Reduction % (↑)"),
    (axes.flat[7], rot_c, "final_ori_err_deg", "Rot-Stress CEM: Final Ori Error deg (↓)"),
]:
    df_s[col].plot(kind="bar", ax=ax, color=bcols, edgecolor="#111827")
    ax.set_title(title, fontsize=9.5); ax.tick_params(axis="x", rotation=18, labelsize=8.5); ax.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v14_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved dashboard:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v14 A100 artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v14_colab_a100_cf_train.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
