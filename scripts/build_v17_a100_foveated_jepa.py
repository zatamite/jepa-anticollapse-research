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
        md_cell("""# JEPA v17 (A100 Novel Architecture) — Two-Stream Foveated JEPA: `M_periph`-Steered Dynamic Fovea (`244` Tokens vs. `576`)

**Recommended Runtime:** **Colab A100 GPU** (~30–35 min total; saves foveated checkpoints, tracking overlays, and speed/accuracy benchmarks to Drive `results_v17/`; auto-disconnects when done).

**The Jumping-Spider / Dynamic Foveated Rendering Hypothesis:**
Standard spatial JEPA world models (`v14/v16`) burn equal high-resolution `24×24` (`576`-token) ViT compute across the entire screen—wasting >75% of quadratic self-attention FLOPs on drifting wallpaper and clutter. Yet `v15B` proved we cannot simply starve the background (`w_floor = 0.15` broke closed-loop goal matching!).
Biology solves this with **two streams**:
1. **Cheap Peripheral Stream (`12×12` = `144` tokens):** Always observes the entire arena at coarse resolution (keeping empty goal zones calibrated and spotting uncontrollable motion) and computes zero-supervision `M_periph(F) = Var_a[P_periph(F, a)]` in ~1 ms!
2. **Steerable High-Res Fovea (`10×10` crop = `100` tokens at native `24×24` density):** Automatically aimed at `M_periph(F)`'s controllability centroid `(r0, c0)` — **ZERO labels, ZERO object detectors!**
3. **Joint Cross-Stream `AdaLN-ViT` (`144 + 100 = 244` tokens vs. `576`):** `2.36×` fewer tokens and **`5.5×` fewer self-attention ops (`244² / 576² = 0.179`)**, fusing global peripheral awareness with razor-sharp local contact geometry in one unified pass!

**Controlled 3-Arm A100 Showdown (Exact `v14/v16` PushT+Clutter Dataset, 3 Seeds `0, 1, 2`, Same `H=12` Terminal MPPI):**
1. **`periph_12x12_only`** (`144` tokens) — Fast low-res floor (proves coarse peripheral alone loses fine rotation torque).
2. **`foveated_two_stream`** (`144 + 100 = 244` tokens) — Zero-supervision `M_periph`-steered dynamic fovea + peripheral stream (plus **Anti-Cheating Wrong-Box Control** aiming the fovea at the opposite corner at test time!).
3. **`full_24x24_cf_train`** (`576` tokens) — Our `v14/v16` gold standard (`5.5°` Step-5 rot, `57.1%` / `34.6°` `H=12` MPPI).

**Pre-Registered Falsification Gates (Zero Goalpost Moving):**
- **Gate 1 (Compute Speedup):** `foveated_two_stream` achieves **`>= 1.75×` faster training** AND **`>= 1.75×` faster `H=12` MPPI planning** than `full_24x24_cf_train` on the same A100 GPU.
- **Gate 2 (Open-Loop Torque Preservation):** Beats `periph_12x12_only` decisively, beats `foveated_wrong_box_ctrl` decisively (proving `M_periph` eye-tracking works!), AND stays within `<= 2.5°` of `full_24x24` at `h=5` (`rot_mae_h5 <= 8.5°`, `dth_corr_h5 >= 0.90`).
- **Gate 3 (Closed-Loop `H=12` MPPI):** Passes `rotation_stress_10` (**`>= 40%` ori reduction & `<= 45°` final**) AND `standard_15` (**`>= 75%` dist reduction**).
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
import matplotlib.patches as patches
from PIL import Image, ImageDraw
import pymunk
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
V16_DIR = os.path.join(DRIVE_ROOT, "results_v16")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v17")
os.makedirs(OUT_DIR, exist_ok=True)
print("Output dir:", OUT_DIR, "| v16 cache available:", os.path.exists(os.path.join(V16_DIR, "v16_vit24_cf_seed0.pt")))
"""),
        code_cell("""# Cell 2: Exact v14/v16 PushT Dataset (1,200 Train / 120 Test) + 24x24 & 12x12 DINOv2 Grids + Frozen Oracles
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
DINO_MODEL_ID = "facebook/dinov2-base"
TRAIN_EPS = 1200
TEST_EPS = 120
TOTAL_EPS = TRAIN_EPS + TEST_EPS
EP_LEN = 25
IMG_HI = 336
PCA_DIM = 64
FOV_SZ = 10             # 10x10 native 24x24 fovea crop = 100 tokens (+ 144 peripheral = 244 tokens vs 576!)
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

print(f"Simulated {TOTAL_EPS} exact v14/v16 PushT episodes in {time.time() - t0:.1f}s")

dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

def render_ep_336(e):
    return np.stack([render_pusht_336(states[e, t], drifts[e, t], noises[e, t]) for t in range(EP_LEN + 1)], axis=0)

# Reuse exact v16 PCA-64 basis if available on Drive so v16 Seeds 1 & 2 checkpoints align identically!
v16_ck0 = os.path.join(V16_DIR, "v16_vit24_cf_seed0.pt")
if os.path.exists(v16_ck0):
    print("Loading exact v16 train-only PCA-64 basis (pm24, pp24) from Drive for 100% alignment...")
    ck_ref = torch.load(v16_ck0, map_location=device, weights_only=False)
    pm24 = ck_ref["pm24"].to(device=device, dtype=torch.float32)
    pp24 = ck_ref["pp24"].to(device=device, dtype=torch.float32)
    HAS_V16_CACHE = True
else:
    print("Pass 1: Fitting fresh train-only PCA-64 basis for 24x24 DINOv2...")
    samp24 = []
    with torch.no_grad():
        for e in range(0, TRAIN_EPS, 20):
            x336 = torch.from_numpy(render_ep_336(e)).to(device=device, dtype=amp_dtype)
            o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:].reshape(-1, 768).float()
            samp24.append(o24[torch.randperm(o24.shape[0], device=device)[:800]])
        X24 = torch.cat(samp24, dim=0); pm24 = X24.mean(dim=0, keepdim=True)
        _, _, V24 = torch.pca_lowrank(X24 - pm24, q=PCA_DIM, center=False); pp24 = V24[:, :PCA_DIM].contiguous()
    HAS_V16_CACHE = False

sf24_all = torch.empty((TOTAL_EPS, EP_LEN + 1, PCA_DIM, 24, 24), device=device, dtype=torch.float16)
sf12_all = torch.empty((TOTAL_EPS, EP_LEN + 1, PCA_DIM, 12, 12), device=device, dtype=torch.float16)
print(f"Extracting 24x24 (fovea source) & 12x12 (peripheral stream) grids for {TOTAL_EPS} eps...")
t_ex = time.time()
with torch.no_grad():
    for e in range(0, TOTAL_EPS, 4):
        bs = min(4, TOTAL_EPS - e)
        batch_np = np.concatenate([render_ep_336(e + k) for k in range(bs)], axis=0)
        x336 = torch.from_numpy(batch_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        g24 = ((o24.float() - pm24) @ pp24).reshape(bs * (EP_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        g12 = F.avg_pool2d(g24, kernel_size=2, stride=2)
        sf24_all[e:e+bs] = g24.reshape(bs, EP_LEN + 1, PCA_DIM, 24, 24).half()
        sf12_all[e:e+bs] = g12.reshape(bs, EP_LEN + 1, PCA_DIM, 12, 12).half()
        if (e + bs) % 200 == 0 or (e + bs) == TOTAL_EPS:
            print(f"  Extracted {e + bs}/{TOTAL_EPS} eps ({time.time() - t_ex:.1f}s)")

ac_tr_gpu = torch.from_numpy(actions[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_gpu = torch.from_numpy(states[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
st_te_np = states[TRAIN_EPS:]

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

oracle_probes = {}
for gsz, sf_src in [(12, sf12_all), (24, sf24_all)]:
    set_seed(0)
    probe = FrozenOracleReadout(in_ch=PCA_DIM, grid_sz=gsz, num_kp=32).to(device)
    opt_o = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    Xtr = sf_src[:TRAIN_EPS].reshape(-1, PCA_DIM, gsz, gsz)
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
        Yp = torch.cat([probe(sf_src[TRAIN_EPS+i:TRAIN_EPS+i+20].reshape(-1, PCA_DIM, gsz, gsz).float()) for i in range(0, TEST_EPS, 20)], dim=0).cpu().numpy()
    Yte = st_te_np.reshape(-1, 6)
    print(f"Frozen Oracle [{gsz:2d}x{gsz:2d}] -> Agent: {r2_np(Yte[:,0:2], Yp[:,0:2]):.4f} | BPos: {r2_np(Yte[:,2:4], Yp[:,2:4]):.4f} | BOri: {r2_np(Yte[:,4:6], Yp[:,4:6]):.4f} ({ang_mae_deg(Yte[:,4:6], Yp[:,4:6]):.2f} deg)")
    oracle_probes[gsz] = probe

th_te = np.arctan2(st_te_np[:, :, 5], st_te_np[:, :, 4])
dth_10 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 10] - th_te[:, 0]), np.cos(th_te[:, 10] - th_te[:, 0]))))
rot_ep_mask = dth_10 > 15.0
print(f"Held-out test eps rotating >15 deg in 10 steps: {rot_ep_mask.sum()}/{TEST_EPS}")
"""),
        code_cell("""# Cell 3: Models (Periph-12x12, Two-Stream Foveated 244-Token ViT, Full-24x24) + 3-Seed Training & Open-Loop Audit!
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
    # Standard uniform-grid Spatial ViT (used for periph_12x12_only [144 tok] and full_24x24_cf_train [576 tok])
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

# Vectorized GPU crop & paste helpers for batched (r0, c0) fovea windows!
OFF_FOV = torch.arange(FOV_SZ, device=device)

def crop_fovea_batch(f24, r0, c0):
    # f24: (B, C, 24, 24), r0/c0: (B,) long in [0..14] -> returns (B, C, 10, 10)
    B = f24.shape[0]
    b_i = torch.arange(B, device=f24.device).view(B, 1, 1)
    rr = r0.view(B, 1, 1) + OFF_FOV.view(1, FOV_SZ, 1)
    cc = c0.view(B, 1, 1) + OFF_FOV.view(1, 1, FOV_SZ)
    return f24[b_i, :, rr, cc].permute(0, 3, 1, 2).contiguous()

def composite_fovea_onto_24(f_periph, f_fovea, r0, c0):
    # Upsample coarse 12x12 peripheral grid to 24x24, then paste razor-sharp 10x10 fovea at (r0, c0)!
    canvas = F.interpolate(f_periph, size=(24, 24), mode="bilinear", align_corners=False)
    B = canvas.shape[0]
    b_i = torch.arange(B, device=canvas.device).view(B, 1, 1)
    rr = r0.view(B, 1, 1) + OFF_FOV.view(1, FOV_SZ, 1)
    cc = c0.view(B, 1, 1) + OFF_FOV.view(1, 1, FOV_SZ)
    canvas[b_i, :, rr, cc] = f_fovea.permute(0, 2, 3, 1)
    return canvas

class FoveatedSpatialViTWM(nn.Module):
    # Two-Stream Jumping-Spider ViT: 12x12 peripheral (144 tok) + steerable 10x10 native-24x24 fovea (100 tok) = 244 tokens!
    def __init__(self, in_ch: int = 64, fov_sz: int = 10, dim: int = 256, depth: int = 6, num_heads: int = 8, act_dim: int = 2):
        super().__init__()
        self.fov_sz = fov_sz
        self.in_periph = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
        self.in_fovea = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
        self.pos_periph = nn.Parameter(torch.randn(1, 144, dim) * 0.02)
        self.pos_global24 = nn.Parameter(torch.randn(1, dim, 24, 24) * 0.02)
        self.stream_emb = nn.Parameter(torch.randn(2, 1, 1, dim) * 0.02)
        self.act_emb = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, act_dim))
        self.blocks = nn.ModuleList([AdaLNTransformerBlock(dim, num_heads, act_dim) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.out_periph = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
        self.out_fovea = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_periph.weight); nn.init.zeros_(self.out_periph.bias)
        nn.init.zeros_(self.out_fovea.weight); nn.init.zeros_(self.out_fovea.bias)

        c12 = torch.linspace(-1.0, 1.0, 12)
        yy12, xx12 = torch.meshgrid(c12, c12, indexing="ij")
        self.register_buffer("grid12", torch.stack([xx12, yy12], dim=0).unsqueeze(0))
        c24 = torch.linspace(-1.0, 1.0, 24)
        yy24, xx24 = torch.meshgrid(c24, c24, indexing="ij")
        self.register_buffer("grid24", torch.stack([xx24, yy24], dim=0).unsqueeze(0))

    def forward(self, f_periph, f_fovea, a_t, r0, c0):
        B = f_periph.shape[0]; Fsz = self.fov_sz
        xy12 = self.grid12.expand(B, -1, -1, -1)
        a12 = a_t.unsqueeze(-1).unsqueeze(-1).expand(B, -1, 12, 12)
        hp = self.in_periph(torch.cat([f_periph, xy12, a12], dim=1))
        tok_p = hp.flatten(2).transpose(1, 2) + self.pos_periph + self.stream_emb[0].squeeze(0)

        # Slice exact global 24x24 arena coordinates & positional embeddings for each item's fovea box (r0, c0)!
        xy24_crop = crop_fovea_batch(self.grid24.expand(B, -1, -1, -1), r0, c0)
        pos24_crop = crop_fovea_batch(self.pos_global24.expand(B, -1, -1, -1), r0, c0)
        a_f = a_t.unsqueeze(-1).unsqueeze(-1).expand(B, -1, Fsz, Fsz)
        hf = self.in_fovea(torch.cat([f_fovea, xy24_crop, a_f], dim=1)) + pos24_crop
        tok_f = hf.flatten(2).transpose(1, 2) + self.stream_emb[1].squeeze(0)

        # Unified Cross-Stream Transformer over 144 + 100 = 244 tokens (5.5x fewer attention ops than 576!)
        tok = torch.cat([tok_p, tok_f], dim=1)
        a_c = a_t + self.act_emb(a_t)
        for blk in self.blocks:
            tok = blk(tok, a_c)
        tok = self.out_norm(tok)
        dp = tok[:, :144].transpose(1, 2).reshape(B, -1, 12, 12)
        df = tok[:, 144:].transpose(1, 2).reshape(B, -1, Fsz, Fsz)
        return f_periph + self.out_periph(dp), f_fovea + self.out_fovea(df)

PROBE_ACTS_4 = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=device, dtype=torch.float32)
PROBE_ACTS_8 = torch.tensor([
    [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
    [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
], device=device, dtype=torch.float32)

@torch.no_grad()
def compute_cf_mask_std(model, f_grid, fast_4=False):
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
def compute_cf_mask_foveated_periph(model, f12, f24, fast_4=False):
    # Zero-label eye-tracking: probe the peripheral stream (using center placeholder fovea) to get M_periph(F),
    # then aim the high-res 10x10 fovea directly at M_periph's sharpened center-of-mass!
    B, C, _, _ = f12.shape
    pa = PROBE_ACTS_4 if fast_4 else PROBE_ACTS_8
    K = pa.shape[0]
    r_mid = torch.full((B * K,), 7, device=f12.device, dtype=torch.long)
    c_mid = torch.full((B * K,), 7, device=f12.device, dtype=torch.long)
    f12_rep = f12.unsqueeze(1).expand(B, K, C, 12, 12).reshape(B * K, C, 12, 12)
    f_fov_mid = f24[:, :, 7:17, 7:17].unsqueeze(1).expand(B, K, C, FOV_SZ, FOV_SZ).reshape(B * K, C, FOV_SZ, FOV_SZ)
    a_rep = pa.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        p_out, _ = model(f12_rep, f_fov_mid, a_rep, r_mid, c_mid)
    sens = p_out.float().reshape(B, K, C, 12, 12).var(dim=1).mean(dim=1, keepdim=True)
    m12 = sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)
    return m12

RR12 = torch.arange(12, device=device, dtype=torch.float32).view(1, 1, 12, 1)
CC12 = torch.arange(12, device=device, dtype=torch.float32).view(1, 1, 1, 12)

@torch.no_grad()
def aim_fovea_from_mask12(m12):
    # Pure zero-label eye-tracking centroid: sharpened M_periph^2 -> 24x24 top-left (r0, c0) in [0..14]!
    w = (m12 ** 2)
    w_sum = w.sum(dim=(2, 3), keepdim=True) + 1e-8
    cy12 = (w * RR12).sum(dim=(2, 3)) / w_sum.squeeze(-1).squeeze(-1)  # (B, 1)
    cx12 = (w * CC12).sum(dim=(2, 3)) / w_sum.squeeze(-1).squeeze(-1)  # (B, 1)
    r0 = torch.round(2.0 * cy12.squeeze(1) + 0.5 - FOV_SZ / 2.0).long().clamp(0, 24 - FOV_SZ)
    c0 = torch.round(2.0 * cx12.squeeze(1) + 0.5 - FOV_SZ / 2.0).long().clamp(0, 24 - FOV_SZ)
    return r0, c0

@torch.no_grad()
def refresh_masks_std(model, sf_tr_fp16, chunk=64):
    model.eval()
    N, Tp1, C, G, _ = sf_tr_fp16.shape
    flat = sf_tr_fp16.reshape(-1, C, G, G)
    out = torch.empty((flat.shape[0], 1, G, G), device=device, dtype=torch.float16)
    for i in range(0, flat.shape[0], chunk):
        out[i:i+chunk] = compute_cf_mask_std(model, flat[i:i+chunk].float(), fast_4=True).half()
    model.train()
    return out.reshape(N, Tp1, 1, G, G)

@torch.no_grad()
def refresh_masks_and_boxes_foveated(model, sf12_tr, sf24_tr, chunk=96):
    model.eval()
    N, Tp1, C, _, _ = sf12_tr.shape
    f12_flat = sf12_tr.reshape(-1, C, 12, 12)
    f24_flat = sf24_tr.reshape(-1, C, 24, 24)
    out_m12 = torch.empty((f12_flat.shape[0], 1, 12, 12), device=device, dtype=torch.float16)
    out_r0 = torch.empty((f12_flat.shape[0],), device=device, dtype=torch.long)
    out_c0 = torch.empty((f12_flat.shape[0],), device=device, dtype=torch.long)
    for i in range(0, f12_flat.shape[0], chunk):
        m = compute_cf_mask_foveated_periph(model, f12_flat[i:i+chunk].float(), f24_flat[i:i+chunk].float(), fast_4=True)
        r0, c0 = aim_fovea_from_mask12(m)
        out_m12[i:i+chunk] = m.half()
        out_r0[i:i+chunk] = r0; out_c0[i:i+chunk] = c0
    model.train()
    return out_m12.reshape(N, Tp1, 1, 12, 12), out_r0.reshape(N, Tp1), out_c0.reshape(N, Tp1)

@torch.no_grad()
def eval_open_loop(arm_name, model, wrong_box=False, horizon=10):
    model.eval()
    sf24_te = sf24_all[TRAIN_EPS:]; sf12_te = sf12_all[TRAIN_EPS:]
    if arm_name == "periph_12x12_only":
        probe = oracle_probes[12]
        y0_pred = probe(sf12_te[:, 0].float()).cpu().numpy()
        f_roll = sf12_te[:, 0].float()
    elif arm_name == "full_24x24_cf_train":
        probe = oracle_probes[24]
        y0_pred = probe(sf24_te[:, 0].float()).cpu().numpy()
        f_roll = sf24_te[:, 0].float()
    else:
        probe = oracle_probes[24]
        y0_pred = probe(sf24_te[:, 0].float()).cpu().numpy()
        m12_0 = compute_cf_mask_foveated_periph(model, sf12_te[:, 0].float(), sf24_te[:, 0].float(), fast_4=False)
        r0, c0 = aim_fovea_from_mask12(m12_0)
        if wrong_box:
            # Anti-Cheating Control: deliberately aim fovea at the OPPOSITE corner away from M_periph!
            r0 = (14 - r0).clamp(0, 14); c0 = (14 - c0).clamp(0, 14)
        f_p = sf12_te[:, 0].float()
        f_f = crop_fovea_batch(sf24_te[:, 0].float(), r0, c0)
        # Measure diagnostic fovea hit rate on ground-truth T-block center at t=0!
        tb_px = world_to_px336(st_te_np[:, 0, 2:4])
        tb_r = tb_px[:, 1] / (IMG_HI / 24.0); tb_c = tb_px[:, 0] / (IMG_HI / 24.0)
        r0_np = r0.cpu().numpy(); c0_np = c0.cpu().numpy()
        hit_rate = float(np.mean((tb_r >= r0_np) & (tb_r <= r0_np + FOV_SZ) & (tb_c >= c0_np) & (tb_c <= c0_np + FOV_SZ)) * 100.0)

    th0_gt = np.arctan2(st_te_np[:, 0, 5], st_te_np[:, 0, 4])
    th0_pr = np.arctan2(y0_pred[:, 5], y0_pred[:, 4])
    per_h = []
    for h in range(1, horizon + 1):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            if arm_name in ("periph_12x12_only", "full_24x24_cf_train"):
                f_roll = model(f_roll, ac_te_gpu[:, h - 1]).float()
                yp = probe(f_roll).cpu().numpy()
            else:
                f_p, f_f = model(f_p, f_f, ac_te_gpu[:, h - 1], r0, c0)
                f_p, f_f = f_p.float(), f_f.float()
                canvas24 = composite_fovea_onto_24(f_p, f_f, r0, c0)
                yp = probe(canvas24).cpu().numpy()
        gt = st_te_np[:, h]
        th_gt = np.arctan2(gt[:, 5], gt[:, 4]); th_pr = np.arctan2(yp[:, 5], yp[:, 4])
        dth_gt = np.arctan2(np.sin(th_gt - th0_gt), np.cos(th_gt - th0_gt))
        dth_pr = np.arctan2(np.sin(th_pr - th0_pr), np.cos(th_pr - th0_pr))
        corr = float(np.corrcoef(dth_gt, dth_pr)[0, 1]) if np.std(dth_pr) > 1e-6 else 0.0
        per_h.append({
            "h": h,
            "bpos_r2": round(r2_np(gt[:, 2:4], yp[:, 2:4]), 4),
            "bori_r2": round(r2_np(gt[:, 4:6], yp[:, 4:6]), 4),
            "rot_eps_mae_deg": round(ang_mae_deg(gt[rot_ep_mask, 4:6], yp[rot_ep_mask, 4:6]), 2),
            "copy_rot_eps_mae_deg": round(ang_mae_deg(gt[rot_ep_mask, 4:6], y0_pred[rot_ep_mask, 4:6]), 2),
            "delta_theta_corr": round(corr, 4),
        })
    return per_h, (round(hit_rate, 1) if arm_name == "foveated_two_stream" else 100.0)

EPOCHS = 38
ROLL_H = 3
WARMUP_EP = 8
REFRESH_EVERY = 8
BATCH_EPS = 12
SAMPLES_PER_EP = 4
sf12_tr = sf12_all[:TRAIN_EPS]
sf24_tr = sf24_all[:TRAIN_EPS]

trained_models = {}
curve_rows, summary_rows = [], []
full24_ref_sec = None

for seed in [0, 1, 2]:
    # --- ARM 1: periph_12x12_only (144 tokens, cached CF-Train) ---
    t_run = time.time(); set_seed(seed)
    m12 = SpatialViTWM(in_ch=PCA_DIM, grid_sz=12, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    opt = torch.optim.AdamW(m12.parameters(), lr=1.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    cm12 = None
    for ep in range(EPOCHS):
        if ep >= WARMUP_EP and ((ep - WARMUP_EP) % REFRESH_EVERY == 0):
            cm12 = refresh_masks_std(m12, sf12_tr, chunk=128)
        m12.train(); perm = torch.randperm(TRAIN_EPS, device=device)
        for i in range(0, TRAIN_EPS, BATCH_EPS):
            idx = perm[i:i+BATCH_EPS]; seq = sf12_tr[idx]; act = ac_tr_gpu[idx]; B = seq.shape[0]
            ts = torch.randint(0, EP_LEN - ROLL_H + 1, (B, SAMPLES_PER_EP), device=device)
            bi = torch.arange(B, device=device).unsqueeze(1).expand(B, SAMPLES_PER_EP)
            f_c = seq[bi, ts].reshape(-1, PCA_DIM, 12, 12).float()
            w_m = None
            if cm12 is not None:
                ms = cm12[idx]; m_u = torch.maximum(ms[bi, ts], ms[bi, ts + ROLL_H]).reshape(-1, 1, 12, 12).float()
                w_m = 1.0 + 8.0 * m_u; w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
            loss = 0.0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(ROLL_H):
                    f_c = m12(f_c, act[bi, ts + h].reshape(-1, 2))
                    e2 = (f_c - seq[bi, ts + h + 1].reshape(-1, PCA_DIM, 12, 12).float()) ** 2
                    if w_m is not None: e2 = e2 * w_m
                    loss = loss + e2.mean() / ROLL_H
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m12.parameters(), 1.0); opt.step()
        sched.step()
    t12 = round(time.time() - t_run, 1)
    ph12, _ = eval_open_loop("periph_12x12_only", m12)
    for r in ph12: curve_rows.append({"arm": "periph_12x12_only", "seed": seed, **r})
    s12 = {"arm": "periph_12x12_only", "tokens": 144, "seed": seed, "train_sec": t12, "fovea_hit_pct": 100.0,
           "bpos_h5": ph12[4]["bpos_r2"], "bpos_h10": ph12[9]["bpos_r2"], "bori_h5": ph12[4]["bori_r2"], "bori_h10": ph12[9]["bori_r2"],
           "rot_mae_h5": ph12[4]["rot_eps_mae_deg"], "rot_mae_h10": ph12[9]["rot_eps_mae_deg"], "dth_corr_h5": ph12[4]["delta_theta_corr"], "dth_corr_h10": ph12[9]["delta_theta_corr"]}
    print(s12); summary_rows.append(s12); trained_models[("periph_12x12_only", seed)] = m12

    # --- ARM 2: foveated_two_stream (144 periph + 100 fovea = 244 tokens, M_periph eye-tracking!) ---
    t_run = time.time(); set_seed(seed)
    mfov = FoveatedSpatialViTWM(in_ch=PCA_DIM, fov_sz=FOV_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    opt = torch.optim.AdamW(mfov.parameters(), lr=1.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    cm_p, cr0, cc0 = None, None, None
    for ep in range(EPOCHS):
        if ep >= WARMUP_EP and ((ep - WARMUP_EP) % REFRESH_EVERY == 0):
            cm_p, cr0, cc0 = refresh_masks_and_boxes_foveated(mfov, sf12_tr, sf24_tr, chunk=96)
        mfov.train(); perm = torch.randperm(TRAIN_EPS, device=device)
        for i in range(0, TRAIN_EPS, BATCH_EPS):
            idx = perm[i:i+BATCH_EPS]; seq12 = sf12_tr[idx]; seq24 = sf24_tr[idx]; act = ac_tr_gpu[idx]; B = seq12.shape[0]
            ts = torch.randint(0, EP_LEN - ROLL_H + 1, (B, SAMPLES_PER_EP), device=device)
            bi = torch.arange(B, device=device).unsqueeze(1).expand(B, SAMPLES_PER_EP)
            fp_c = seq12[bi, ts].reshape(-1, PCA_DIM, 12, 12).float()
            f24_0 = seq24[bi, ts].reshape(-1, PCA_DIM, 24, 24).float()
            N_flat = fp_c.shape[0]
            if cm_p is not None:
                # 85% M_periph-steered eye-tracking fovea + 15% random box so fovea stays calibrated across the whole arena!
                r0_b = cr0[idx][bi, ts].reshape(-1).clone()
                c0_b = cc0[idx][bi, ts].reshape(-1).clone()
                rand_mask = torch.rand(N_flat, device=device) < 0.15
                if rand_mask.any():
                    r0_b[rand_mask] = torch.randint(0, 24 - FOV_SZ + 1, (int(rand_mask.sum()),), device=device)
                    c0_b[rand_mask] = torch.randint(0, 24 - FOV_SZ + 1, (int(rand_mask.sum()),), device=device)
                ms = cm_p[idx]; m12_u = torch.maximum(ms[bi, ts], ms[bi, ts + ROLL_H]).reshape(-1, 1, 12, 12).float()
                wp = 1.0 + 6.0 * m12_u; wp = wp / (wp.mean(dim=(2, 3), keepdim=True) + 1e-6)
                m24_u = F.interpolate(m12_u, size=(24, 24), mode="bilinear", align_corners=False)
                wf = 1.0 + 8.0 * crop_fovea_batch(m24_u, r0_b, c0_b); wf = wf / (wf.mean(dim=(2, 3), keepdim=True) + 1e-6)
            else:
                r0_b = torch.randint(0, 24 - FOV_SZ + 1, (N_flat,), device=device)
                c0_b = torch.randint(0, 24 - FOV_SZ + 1, (N_flat,), device=device)
                wp, wf = None, None
            ff_c = crop_fovea_batch(f24_0, r0_b, c0_b)
            loss = 0.0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(ROLL_H):
                    fp_c, ff_c = mfov(fp_c, ff_c, act[bi, ts + h].reshape(-1, 2), r0_b, c0_b)
                    tgt_p = seq12[bi, ts + h + 1].reshape(-1, PCA_DIM, 12, 12).float()
                    tgt_f = crop_fovea_batch(seq24[bi, ts + h + 1].reshape(-1, PCA_DIM, 24, 24).float(), r0_b, c0_b)
                    ep2 = (fp_c - tgt_p) ** 2; ef2 = (ff_c - tgt_f) ** 2
                    if wp is not None: ep2 = ep2 * wp; ef2 = ef2 * wf
                    loss = loss + (0.5 * ep2.mean() + 1.5 * ef2.mean()) / ROLL_H
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(mfov.parameters(), 1.0); opt.step()
        sched.step()
    tfov = round(time.time() - t_run, 1)
    torch.save({"model_state": mfov.state_dict(), "pm24": pm24.cpu(), "pp24": pp24.cpu(), "train_sec": tfov}, os.path.join(OUT_DIR, f"v17_foveated_seed{seed}.pt"))
    ph_fov, hit_pct = eval_open_loop("foveated_two_stream", mfov, wrong_box=False)
    ph_bad, bad_hit = eval_open_loop("foveated_two_stream", mfov, wrong_box=True)
    for r in ph_fov: curve_rows.append({"arm": "foveated_two_stream", "seed": seed, **r})
    for r in ph_bad: curve_rows.append({"arm": "foveated_wrong_box_ctrl", "seed": seed, **r})
    sfov = {"arm": "foveated_two_stream", "tokens": 244, "seed": seed, "train_sec": tfov, "fovea_hit_pct": hit_pct,
            "bpos_h5": ph_fov[4]["bpos_r2"], "bpos_h10": ph_fov[9]["bpos_r2"], "bori_h5": ph_fov[4]["bori_r2"], "bori_h10": ph_fov[9]["bori_r2"],
            "rot_mae_h5": ph_fov[4]["rot_eps_mae_deg"], "rot_mae_h10": ph_fov[9]["rot_eps_mae_deg"], "dth_corr_h5": ph_fov[4]["delta_theta_corr"], "dth_corr_h10": ph_fov[9]["delta_theta_corr"]}
    sbad = {"arm": "foveated_wrong_box_ctrl", "tokens": 244, "seed": seed, "train_sec": tfov, "fovea_hit_pct": bad_hit,
            "bpos_h5": ph_bad[4]["bpos_r2"], "bpos_h10": ph_bad[9]["bpos_r2"], "bori_h5": ph_bad[4]["bori_r2"], "bori_h10": ph_bad[9]["bori_r2"],
            "rot_mae_h5": ph_bad[4]["rot_eps_mae_deg"], "rot_mae_h10": ph_bad[9]["rot_eps_mae_deg"], "dth_corr_h5": ph_bad[4]["delta_theta_corr"], "dth_corr_h10": ph_bad[9]["delta_theta_corr"]}
    print(sfov); print(sbad)
    summary_rows.extend([sfov, sbad]); trained_models[("foveated_two_stream", seed)] = mfov

    # --- ARM 3: full_24x24_cf_train (576 tokens — Seed 0 trained freshly for exact same-GPU speed ratio; Seeds 1-2 load v16 cache if aligned!) ---
    m24 = SpatialViTWM(in_ch=PCA_DIM, grid_sz=24, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    v16_ck_s = os.path.join(V16_DIR, f"v16_vit24_cf_seed{seed}.pt")
    if seed > 0 and HAS_V16_CACHE and os.path.exists(v16_ck_s):
        ck = torch.load(v16_ck_s, map_location=device, weights_only=False)
        m24.load_state_dict(ck["model_state"])
        t24 = full24_ref_sec  # exact same-GPU benchmark from Seed 0!
        print(f"Loaded aligned v16 full_24x24_cf_train seed {seed} (using same-GPU Seed 0 train_sec={t24}s)")
    else:
        t_run = time.time(); set_seed(seed)
        opt = torch.optim.AdamW(m24.parameters(), lr=1.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        cm24 = None
        for ep in range(EPOCHS):
            if ep >= WARMUP_EP and ((ep - WARMUP_EP) % REFRESH_EVERY == 0):
                cm24 = refresh_masks_std(m24, sf24_tr, chunk=64)
            m24.train(); perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, BATCH_EPS):
                idx = perm[i:i+BATCH_EPS]; seq = sf24_tr[idx]; act = ac_tr_gpu[idx]; B = seq.shape[0]
                ts = torch.randint(0, EP_LEN - ROLL_H + 1, (B, SAMPLES_PER_EP), device=device)
                bi = torch.arange(B, device=device).unsqueeze(1).expand(B, SAMPLES_PER_EP)
                f_c = seq[bi, ts].reshape(-1, PCA_DIM, 24, 24).float()
                w_m = None
                if cm24 is not None:
                    ms = cm24[idx]; m_u = torch.maximum(ms[bi, ts], ms[bi, ts + ROLL_H]).reshape(-1, 1, 24, 24).float()
                    w_m = 1.0 + 12.0 * m_u; w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
                loss = 0.0
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    for h in range(ROLL_H):
                        f_c = m24(f_c, act[bi, ts + h].reshape(-1, 2))
                        e2 = (f_c - seq[bi, ts + h + 1].reshape(-1, PCA_DIM, 24, 24).float()) ** 2
                        if w_m is not None: e2 = e2 * w_m
                        loss = loss + e2.mean() / ROLL_H
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m24.parameters(), 1.0); opt.step()
            sched.step()
        t24 = round(time.time() - t_run, 1)
        if seed == 0:
            full24_ref_sec = t24
    ph24, _ = eval_open_loop("full_24x24_cf_train", m24)
    for r in ph24: curve_rows.append({"arm": "full_24x24_cf_train", "seed": seed, **r})
    s24 = {"arm": "full_24x24_cf_train", "tokens": 576, "seed": seed, "train_sec": t24, "fovea_hit_pct": 100.0,
           "bpos_h5": ph24[4]["bpos_r2"], "bpos_h10": ph24[9]["bpos_r2"], "bori_h5": ph24[4]["bori_r2"], "bori_h10": ph24[9]["bori_r2"],
           "rot_mae_h5": ph24[4]["rot_eps_mae_deg"], "rot_mae_h10": ph24[9]["rot_eps_mae_deg"], "dth_corr_h5": ph24[4]["delta_theta_corr"], "dth_corr_h10": ph24[9]["delta_theta_corr"]}
    print(s24); summary_rows.append(s24); trained_models[("full_24x24_cf_train", seed)] = m24

df_curves = pd.DataFrame(curve_rows)
df_sum = pd.DataFrame(summary_rows)
df_curves.to_csv(os.path.join(OUT_DIR, "colab_v17_horizon_curves.csv"), index=False)
df_sum.to_csv(os.path.join(OUT_DIR, "colab_v17_openloop_summary.csv"), index=False)
print("\\n=== v17 Open-Loop Two-Stream Foveated JEPA Means (3 Seeds) ===")
print(df_sum.groupby("arm").mean(numeric_only=True).round(4).to_string())

# Visual Proof: Fovea Eye-Tracking Overlays on 4 Held-Out Test Episodes (Green Box = M_periph-Steered 10x10 Fovea!)
mfov0 = trained_models[("foveated_two_stream", 0)].eval()
fig, axes = plt.subplots(2, 4, figsize=(16, 8.2))
fig.suptitle("JEPA v17 Zero-Supervision Eye-Tracking: M_periph(F) Automatically Aims the 10x10 High-Res Fovea!", fontsize=13, fontweight="bold")
vis_eps = [0, 7, 19, 31]
for col_i, ep_rel in enumerate(vis_eps):
    e_abs = TRAIN_EPS + ep_rel
    t_vis = 6
    rgb = render_pusht_336(states[e_abs, t_vis], drifts[e_abs, t_vis], noises[e_abs, t_vis]).transpose(1, 2, 0)
    m12 = compute_cf_mask_foveated_periph(mfov0, sf12_all[e_abs:e_abs+1, t_vis].float(), sf24_all[e_abs:e_abs+1, t_vis].float(), fast_4=False)
    r0, c0 = aim_fovea_from_mask12(m12)
    r0_i, c0_i = int(r0.item()), int(c0.item())
    m_up = F.interpolate(m12, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    px_per_cell = IMG_HI / 24.0
    axes[0, col_i].imshow(rgb)
    rect = patches.Rectangle((c0_i * px_per_cell, r0_i * px_per_cell), FOV_SZ * px_per_cell, FOV_SZ * px_per_cell,
                             linewidth=2.8, edgecolor="#22c55e", facecolor="none")
    axes[0, col_i].add_patch(rect)
    axes[0, col_i].set_title(f"Held-Out Ep {ep_rel} (Green = Fovea)", fontsize=9.5); axes[0, col_i].axis("off")
    axes[1, col_i].imshow(rgb * 0.25); axes[1, col_i].imshow(m_up, cmap="inferno", alpha=0.78)
    rect2 = patches.Rectangle((c0_i * px_per_cell, r0_i * px_per_cell), FOV_SZ * px_per_cell, FOV_SZ * px_per_cell,
                              linewidth=2.2, edgecolor="#22c55e", facecolor="none", linestyle="--")
    axes[1, col_i].add_patch(rect2)
    axes[1, col_i].set_title(f"M_periph (12x12) -> box ({r0_i},{c0_i})", fontsize=9.5); axes[1, col_i].axis("off")
plt.tight_layout()
fov_img = os.path.join(OUT_DIR, "colab_v17_fovea_tracking.png")
plt.savefig(fov_img, dpi=150)
plt.show()
print("Saved fovea eye-tracking overlay:", fov_img)
"""),
        code_cell("""# Cell 4: Apples-to-Apples Closed-Loop H=12 Terminal MPPI Showdown (Speed & Accuracy Across All 3 Arms, 3 Seeds!)
@torch.no_grad()
def encode_live_24_12(frames_336_np):
    x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
    out = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
    f24 = ((out.float() - pm24) @ pp24).reshape(out.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2).contiguous()
    f12 = F.avg_pool2d(f24, kernel_size=2, stride=2)
    return f24, f12

def build_orbital_arcs(horizon=12, device=device):
    arcs = []
    t_lin = torch.linspace(0.0, 1.0, horizon, device=device)
    for k in range(8):
        ang0 = 2.0 * math.pi * k / 8.0
        for turn in [0.0, 1.35, -1.35, 2.2]:
            ang = ang0 + turn * t_lin
            arc = torch.stack([0.85 * torch.cos(ang), 0.85 * torch.sin(ang)], dim=-1)
            arcs.append(arc)
    return torch.stack(arcs, dim=0).clamp(-1.0, 1.0)

ORBITAL_ARCS_12 = build_orbital_arcs(12, device)
TERM_WEIGHTS_12 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]

def sample_correlated_noise(n, horizon, beta=0.65, device=device):
    eps = torch.randn(n, horizon, 2, device=device)
    out = torch.empty_like(eps); scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
    out[:, 0] = eps[:, 0]
    for h in range(1, horizon):
        out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
    return out

@torch.no_grad()
def plan_mppi_h12_unified(arm_name, model, f24_c, f12_c, f24_g, f12_g, mg_24, mg_12, state_dict):
    horizon, n_samples, iters = 12, 128, 3
    if state_dict.get("prev_mu") is not None:
        mu = torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
    else:
        mu = torch.zeros(horizon, 2, device=device)
    std = torch.full((horizon, 2), 0.65, device=device)

    if arm_name == "periph_12x12_only":
        mc = compute_cf_mask_std(model, f12_c, fast_4=False)
        w_m = ((0.45 * mc + mg_12).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
        f0 = f12_c.expand(n_samples, -1, -1, -1); fg = f12_g.expand(n_samples, -1, -1, -1)
    elif arm_name == "full_24x24_cf_train":
        mc = compute_cf_mask_std(model, f24_c, fast_4=False)
        w_m = ((0.45 * mc + mg_24).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
        f0 = f24_c.expand(n_samples, -1, -1, -1); fg = f24_g.expand(n_samples, -1, -1, -1)
    else:
        # Foveated Two-Stream Eye-Tracking: aim 10x10 high-res fovea at current M_periph(F_curr) centroid!
        mc12 = compute_cf_mask_foveated_periph(model, f12_c, f24_c, fast_4=False)
        r0_1, c0_1 = aim_fovea_from_mask12(mc12)
        r0_b = r0_1.expand(n_samples); c0_b = c0_1.expand(n_samples)
        fp0 = f12_c.expand(n_samples, -1, -1, -1)
        ff0 = crop_fovea_batch(f24_c, r0_1, c0_1).expand(n_samples, -1, -1, -1)
        mc24 = F.interpolate(mc12, size=(24, 24), mode="bilinear", align_corners=False)
        w_m = ((0.45 * mc24 + mg_24).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
        fg = f24_g.expand(n_samples, -1, -1, -1)

    best_seq = mu.clone(); best_val = float("inf")
    for it in range(iters):
        if it == 0:
            a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(96, horizon, 0.65, device)).clamp(-1.0, 1.0)
            a_mu[0] = mu
            acts = torch.cat([ORBITAL_ARCS_12, a_mu], dim=0)
        else:
            acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(n_samples, horizon, 0.65, device)).clamp(-1.0, 1.0)
            acts[0] = best_seq

        cost = torch.zeros(n_samples, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            if arm_name in ("periph_12x12_only", "full_24x24_cf_train"):
                f = f0
                for h in range(horizon):
                    f = model(f, acts[:, h])
                    w_h = TERM_WEIGHTS_12[h]
                    if w_h > 0.0:
                        cost = cost + w_h * ((f.float() - fg).abs() * w_m).mean(dim=(1, 2, 3))
            else:
                fp, ff = fp0, ff0
                for h in range(horizon):
                    fp, ff = model(fp, ff, acts[:, h], r0_b, c0_b)
                    w_h = TERM_WEIGHTS_12[h]
                    if w_h > 0.0:
                        # Composite sharp 10x10 fovea onto global 24x24 peripheral canvas for unified scoring!
                        c24 = composite_fovea_onto_24(fp.float(), ff.float(), r0_b, c0_b)
                        cost = cost + w_h * ((c24 - fg).abs() * w_m).mean(dim=(1, 2, 3))

        mi = int(torch.argmin(cost).item())
        if float(cost[mi].item()) < best_val:
            best_val = float(cost[mi].item()); best_seq = acts[mi].clone()
        c_norm = (cost - cost.min()) / (cost.std() + 1e-6)
        weights = F.softmax(-c_norm / 0.35, dim=0)
        mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        var = (weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0)
        std = torch.sqrt(var + 1e-4).clamp(min=0.06, max=0.75)

    state_dict["prev_mu"] = mu.detach().clone()
    return mu[0].cpu().numpy()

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

ARMS = ["periph_12x12_only", "foveated_two_stream", "full_24x24_cf_train"]

def eval_mppi_suite(suite_name, task_list):
    g_frames = np.stack([render_pusht_336(t[1], np.sin(t[3]), t[4]) for t in task_list], axis=0)
    g24, g12 = encode_live_24_12(g_frames)
    rows = []
    for seed in [0, 1, 2]:
        for arm in ARMS:
            model = trained_models[(arm, seed)].eval()
            if arm == "periph_12x12_only":
                mg12 = compute_cf_mask_std(model, g12, fast_4=False)
                mg24 = F.interpolate(mg12, size=(24, 24), mode="bilinear", align_corners=False)
            elif arm == "full_24x24_cf_train":
                mg24 = compute_cf_mask_std(model, g24, fast_4=False)
                mg12 = F.avg_pool2d(mg24, 2, 2)
            else:
                mg12 = compute_cf_mask_foveated_periph(model, g12, g24, fast_4=False)
                mg24 = F.interpolate(mg12, size=(24, 24), mode="bilinear", align_corners=False)

            torch.cuda.synchronize(); t_c = time.time()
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
                pstate = {}
                for t in range(PLAN_STEPS):
                    fr_t = render_pusht_336(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])
                    f24_c, f12_c = encode_live_24_12(fr_t[None])
                    act = plan_mppi_h12_unified(arm, model, f24_c, f12_c, g24[idx:idx+1], g12[idx:idx+1], mg24[idx:idx+1], mg12[idx:idx+1], pstate)
                    st = world.step(act)
                    bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                    ohist.append(oerr(st))
                final_bd.append(bhist[-1]); min_bd.append(min(bhist))
                final_oe.append(ohist[-1]); min_oe.append(min(ohist))
            torch.cuda.synchronize(); eval_sec = round(time.time() - t_c, 1)
            mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
            ioe, foe = float(np.mean(init_oe)), float(np.mean(final_oe))
            r = {
                "suite": suite_name, "arm": arm, "seed": seed, "mppi_eval_sec": eval_sec,
                "init_block_dist": round(mi, 4), "final_block_dist": round(mf, 4), "min_block_dist": round(float(np.mean(min_bd)), 4),
                "block_dist_reduction_pct": round(100.0 * (1.0 - mf / mi), 2),
                "init_ori_err_deg": round(ioe, 2), "final_ori_err_deg": round(foe, 2), "min_ori_err_deg": round(float(np.mean(min_oe)), 2),
                "ori_err_reduction_pct": round(100.0 * (1.0 - foe / max(ioe, 1e-6)), 2),
            }
            print(r); rows.append(r)
    return rows

mppi_rows = eval_mppi_suite("standard_15", std_tasks) + eval_mppi_suite("rotation_stress_10", rot_tasks)
df_mppi = pd.DataFrame(mppi_rows)
df_mppi.to_csv(os.path.join(OUT_DIR, "colab_v17_mppi.csv"), index=False)
print("\\n=== v17 Closed-Loop H=12 MPPI Means (3 Seeds) ===")
print(df_mppi.groupby(["suite", "arm"]).mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot v17 Two-Stream Foveated JEPA Dashboard + Candid Pre-Registered Gate Verdicts!
arm_order = ["periph_12x12_only", "foveated_two_stream", "full_24x24_cf_train"]
ol_order = ["periph_12x12_only", "foveated_wrong_box_ctrl", "foveated_two_stream", "full_24x24_cf_train"]
colors3 = ["#64748b", "#2a9d8f", "#e76f51"]
colors4 = ["#64748b", "#9ca3af", "#2a9d8f", "#e76f51"]

ol_m = df_sum.groupby("arm").mean(numeric_only=True).reindex(ol_order)
std_m = df_mppi[df_mppi["suite"] == "standard_15"].groupby("arm").mean(numeric_only=True).reindex(arm_order)
rot_m = df_mppi[df_mppi["suite"] == "rotation_stress_10"].groupby("arm").mean(numeric_only=True).reindex(arm_order)
c_agg = df_curves.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()

fig, axes = plt.subplots(2, 3, figsize=(19.5, 9.8))
fig.suptitle("JEPA v17 (A100): Two-Stream Foveated JEPA (244 Tokens) vs Periph-12x12 (144) vs Full-24x24 (576)", fontsize=14, fontweight="bold")

# Panel 1: Open-loop rotation MAE curve
ax = axes[0, 0]
for arm, col in zip(ol_order, colors4):
    sub = c_agg[c_agg["arm"] == arm]
    ax.plot(sub["h"], sub["rot_eps_mae_deg"], marker="o", linewidth=2.3, color=col, label=arm)
sub0 = c_agg[c_agg["arm"] == "full_24x24_cf_train"]
ax.plot(sub0["h"], sub0["copy_rot_eps_mae_deg"], linestyle="--", linewidth=2.0, color="#111827", label="static_copy_baseline")
ax.set_title("Open-Loop Rotated-Eps (>15°) MAE deg (↓)"); ax.set_xlabel("Horizon h"); ax.grid(True, linestyle="--", alpha=0.35); ax.legend(fontsize=7.5)

# Panel 2: Wall-Clock Speed (Train + H=12 MPPI)
ax = axes[0, 1]
x = np.arange(3); w = 0.36
tr_s = [float(ol_m.loc[a, "train_sec"]) for a in arm_order]
mp_s = [float(std_m.loc[a, "mppi_eval_sec"] + rot_m.loc[a, "mppi_eval_sec"]) for a in arm_order]
ax.bar(x - w/2, tr_s, width=w, color="#264653", edgecolor="#111827", label="Train sec/seed (↓)")
ax.bar(x + w/2, mp_s, width=w, color="#e9c46a", edgecolor="#111827", label="H=12 MPPI 25-ep sec (↓)")
for i in range(3):
    ax.text(i - w/2, tr_s[i] + 8, f"{tr_s[i]:.0f}s", ha="center", fontsize=8.5, fontweight="bold")
    ax.text(i + w/2, mp_s[i] + 8, f"{mp_s[i]:.0f}s", ha="center", fontsize=8.5, fontweight="bold")
ax.set_xticks(x); ax.set_xticklabels(arm_order, rotation=15, fontsize=8.5)
ax.set_title("Wall-Clock Compute Speed: 244 vs 576 Tokens (↓)"); ax.legend(fontsize=8); ax.grid(axis="y", linestyle="--", alpha=0.35)

# Panel 3: Delta-Theta Corr h=5 (with Wrong-Box Anti-Cheat!)
ol_m["dth_corr_h5"].plot(kind="bar", ax=axes[0, 2], color=colors4, edgecolor="#111827")
axes[0, 2].axhline(0.90, color="#dc2626", linestyle="--", linewidth=1.4, label="gate=0.90")
axes[0, 2].set_title("Step-5 Torque Δθ Corr (+ Wrong-Box Control!)"); axes[0, 2].tick_params(axis="x", rotation=18, labelsize=8); axes[0, 2].legend(fontsize=8); axes[0, 2].grid(axis="y", linestyle="--", alpha=0.35)

# Panel 4: Rot-Stress Ori Reduction %
rot_m["ori_err_reduction_pct"].plot(kind="bar", ax=axes[1, 0], color=colors3, edgecolor="#111827")
axes[1, 0].axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.4, label="gate>=40%")
axes[1, 0].set_title("H=12 MPPI Rot-Stress: Ori Red % (↑)"); axes[1, 0].tick_params(axis="x", rotation=15, labelsize=8.5); axes[1, 0].legend(fontsize=8); axes[1, 0].grid(axis="y", linestyle="--", alpha=0.35)

# Panel 5: Rot-Stress Final Ori deg
rot_m["final_ori_err_deg"].plot(kind="bar", ax=axes[1, 1], color=colors3, edgecolor="#111827")
axes[1, 1].axhline(45.0, color="#dc2626", linestyle="--", linewidth=1.4, label="gate<=45°")
axes[1, 1].set_title("H=12 MPPI Rot-Stress: Final Ori deg (↓)"); axes[1, 1].tick_params(axis="x", rotation=15, labelsize=8.5); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)

# Panel 6: Std-15 Dist Reduction %
std_m["block_dist_reduction_pct"].plot(kind="bar", ax=axes[1, 2], color=colors3, edgecolor="#111827")
axes[1, 2].axhline(75.0, color="#dc2626", linestyle="--", linewidth=1.4, label="gate>=75%")
axes[1, 2].set_title("H=12 MPPI Std-15: Dist Red % (↑)"); axes[1, 2].tick_params(axis="x", rotation=15, labelsize=8.5); axes[1, 2].legend(fontsize=8); axes[1, 2].grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v17_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved v17 dashboard:", dash_path)

tr_speedup = ol_m.loc["full_24x24_cf_train", "train_sec"] / ol_m.loc["foveated_two_stream", "train_sec"]
mp_speedup = (std_m.loc["full_24x24_cf_train", "mppi_eval_sec"] + rot_m.loc["full_24x24_cf_train", "mppi_eval_sec"]) / (std_m.loc["foveated_two_stream", "mppi_eval_sec"] + rot_m.loc["foveated_two_stream", "mppi_eval_sec"])
print(f"FOVEATED SPEEDUPS vs FULL 24x24 -> Train: {tr_speedup:.2f}x | H=12 MPPI: {mp_speedup:.2f}x (Gate >= 1.75x)")
print(f"FOVEATED PHYSICS -> Rot MAE h=5: {ol_m.loc['foveated_two_stream', 'rot_mae_h5']:.2f} deg (Wrong-Box: {ol_m.loc['foveated_wrong_box_ctrl', 'rot_mae_h5']:.2f} deg, Periph: {ol_m.loc['periph_12x12_only', 'rot_mae_h5']:.2f} deg, Full24: {ol_m.loc['full_24x24_cf_train', 'rot_mae_h5']:.2f} deg)")
print(f"FOVEATED MPPI -> RotRed: {rot_m.loc['foveated_two_stream', 'ori_err_reduction_pct']:.2f}% | RotFinal: {rot_m.loc['foveated_two_stream', 'final_ori_err_deg']:.2f} deg | StdRed: {std_m.loc['foveated_two_stream', 'block_dist_reduction_pct']:.2f}%")
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v17 Two-Stream Foveated JEPA artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v17_colab_a100_foveated_jepa.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
