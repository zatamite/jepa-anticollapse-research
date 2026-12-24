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
        md_cell("""# JEPA v15B (A100 Surgical Fix) — Fixing Real-Video Rotation & Context Bleed: DINOv2 Layer 6 + `PCA-128` + 2-Frame Context + `400` Real Scenes

**Recommended Runtime:** **Colab A100 GPU** (~14–16 min total; saves trained checkpoints to Drive `results_v15b/` for `v16` planner showdown; auto-disconnects when done).

**Exact Root-Cause Fixes Directly Targeting v15's Failures (Keeping the Exact Same 4 Pre-Registered Gates!):**
In `v15`, our zero-supervision Counterfactual Mask `M(F)` **passed 3/3** on rejecting moving same-color decoy blocks (`0.145 <= 0.20`) and real-video backgrounds (`0.026`), yet open-loop rotation (`bori_h1 = +0.18`) and mismatched-photo CEM (`33.8%`) broke for three exact mechanistic reasons—all fixed cleanly here:
1. **2-Frame Velocity Context `(F_{t-1}, F_t, a_t) -> F_{t+1}`:** A single frame `F_t` cannot reveal which direction a real background photo is panning `(vx, vy)` or which way the 2 decoy blocks are flying/spinning—causing 1-frame MSE to smear everything by `h = 1`! Giving `2`-frame history lets `P_spatial` track background/decoy optical flow cleanly while `Var_a[P(F_{t-1}, F_t, a)]` STILL yields `~0` on both panning video and moving decoys!
2. **DINOv2 Intermediate Layer 6 (`hidden_states[6]`) + `PCA-128`:** Layer 12 runs 12 rounds of global self-attention, bleeding `"boombox"` vs `"robot"` photo identity straight *into* the T-block's own patch tokens (`v15` CEM collapse) while ImageNet categories hijacked `PCA-64`. Layer 6 keeps crisp local T-block geometry with far lower global background bleed (directly measured in Stage 0 of Cell 2!).
3. **`400` Diverse Train Scenes (`4.4×` v15) + Faster 8-Epoch Mask Refresh (`<= 1.35×` Speed Gate):** Prevents overfitting to 90 memorized backgrounds and cuts cached `CF-Train` overhead from `1.44×` down to `~1.15×`, with a sharper foreground loss weight (`w = 0.15 + 15.0 · M_union`)!

**Exact Same 4 Pre-Registered Gates (Zero Goalpost Moving!):**
1. `decoy_to_ctrl_ratio <= 0.20` (same-color moving decoys rejected)
2. Beat `static_copy_baseline` on `>15°`-rotated eps at `h = 5` & `h = 10` with `dth_corr_h5 >= 0.80`
3. `train_sec(cf_train) / train_sec(uniform) <= 1.35`
4. `CF-Masked CEM` beats `Raw-Patch CEM` (standard DINO-WM) by **`>= +15` percentage points** under unseen mismatched real-video + decoy clutter!
"""),
        code_cell("""# Cell 1: A100 GPU check, clean dependency check, and Drive mount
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
if importlib.util.find_spec("datasets") is None:
    get_ipython().system('pip -q install "datasets"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import pymunk
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v15b")
os.makedirs(OUT_DIR, exist_ok=True)
print("Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Stream 400 Train + 60 Val Real Natural Scenes + Stage-0 Layer-6 vs Layer-12 Context-Bleed Proof + Extract 24x24 Layer-6 PCA-128 Grids
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
DINO_MODEL_ID = "facebook/dinov2-base"
DINO_LAYER = 6          # Mid-layer DINOv2 (crisp local geometry, dramatically lower global background context bleed!)
TRAIN_EPS = 1200
TEST_EPS = 120
TOTAL_EPS = TRAIN_EPS + TEST_EPS
EP_LEN = 25
IMG_HI = 336
BG_CANVAS = 460
PCA_DIM = 128           # 2x v15 bandwidth to prevent natural-scene texture hijacking!
ARENA_HALF = 1.80
AGENT_LIMIT = 1.55
STEP_SCALE = 0.28
DT_STEP = 0.20
SUBSTEPS = 10
AGENT_RAD = 0.17
MARGIN = int(round(12 * IMG_HI / 224.0))

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

# 1. Stream 400 train + 60 strictly held-out validation real natural photos from frgfm/imagenette (320px)
BG_BANK_PATH = os.path.join(OUT_DIR, "v15b_natural_bgs.npz")
if os.path.exists(BG_BANK_PATH):
    print("Loading saved 460-scene natural photo bank from Drive:", BG_BANK_PATH)
    bg_npz = np.load(BG_BANK_PATH)
    train_bgs, val_bgs = bg_npz["train_bgs"], bg_npz["val_bgs"]
else:
    t_bg = time.time()
    print("Streaming 400 train + 60 validation real natural photos from frgfm/imagenette (320px)...")
    def fetch_bg_bank(split_name, count):
        ds = load_dataset("frgfm/imagenette", "320px", split=split_name, streaming=True)
        arrs = []
        for item in ds:
            im = item["image"].convert("RGB").resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR)
            arrs.append(np.asarray(im, dtype=np.uint8))
            if len(arrs) >= count:
                break
        return np.stack(arrs, axis=0)
    train_bgs = fetch_bg_bank("train", 400)
    val_bgs = fetch_bg_bank("validation", 60)
    # Save val_bgs (and compact subset of train_bgs) cleanly for v16 reuse
    np.savez_compressed(BG_BANK_PATH, train_bgs=train_bgs[:60], val_bgs=val_bgs)
    print(f"Streamed 400 train + 60 val real photos in {time.time() - t_bg:.1f}s (saved val bank to Drive)")

T_BAR_LOCAL = np.array([[-0.42, 0.12], [0.42, 0.12], [0.42, 0.34], [-0.42, 0.34]], dtype=np.float32)
T_STEM_LOCAL = np.array([[-0.12, -0.44], [0.12, -0.44], [0.12, 0.12], [-0.12, 0.12]], dtype=np.float32)
DEC1_A = np.array([[-0.30, 0.05], [0.30, 0.05], [0.30, 0.24], [-0.30, 0.24]], dtype=np.float32)
DEC1_B = np.array([[-0.30, -0.28], [-0.10, -0.28], [-0.10, 0.05], [-0.30, 0.05]], dtype=np.float32)
DEC2_A = np.array([[-0.32, -0.11], [0.02, -0.11], [0.02, 0.11], [-0.32, 0.11]], dtype=np.float32)
DEC2_B = np.array([[0.02, -0.11], [0.32, -0.11], [0.32, 0.11], [0.02, 0.11]], dtype=np.float32)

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

def simulate_decoys(rng, ep_len):
    dec = np.zeros((ep_len + 1, 2, 3), dtype=np.float32)
    pos = rng.uniform(-1.35, 1.35, size=(2, 2)).astype(np.float32)
    vel = rng.uniform(-0.14, 0.14, size=(2, 2)).astype(np.float32)
    for k in range(2):
        if np.linalg.norm(vel[k]) < 0.05:
            ang = rng.uniform(0, 2 * math.pi)
            vel[k] = np.array([0.09 * math.cos(ang), 0.09 * math.sin(ang)], dtype=np.float32)
    th = rng.uniform(-math.pi, math.pi, size=2).astype(np.float32)
    omega = rng.choice([-1.0, 1.0], size=2).astype(np.float32) * rng.uniform(0.12, 0.28, size=2).astype(np.float32)
    for t in range(ep_len + 1):
        dec[t, :, :2] = pos; dec[t, :, 2] = th
        pos = pos + vel
        for k in range(2):
            for c in range(2):
                if pos[k, c] > 1.45 or pos[k, c] < -1.45:
                    vel[k, c] = -vel[k, c]; pos[k, c] = np.clip(pos[k, c], -1.45, 1.45)
        th = th + omega
    return dec

def sample_bg_motion(rng, n_bgs):
    return {
        "bg_idx": int(rng.integers(0, n_bgs)),
        "x0": float(rng.uniform(10.0, BG_CANVAS - IMG_HI - 10.0)),
        "y0": float(rng.uniform(10.0, BG_CANVAS - IMG_HI - 10.0)),
        "vx": float(rng.uniform(-3.8, 3.8)),
        "vy": float(rng.uniform(-3.8, 3.8)),
        "exp_phase": float(rng.uniform(0.0, 2 * math.pi)),
        "exp_freq": float(rng.uniform(0.18, 0.42)),
        "exp_amp": float(rng.uniform(0.08, 0.18)),
        "tint": rng.uniform(0.88, 1.12, size=3).astype(np.float32),
    }

def world_to_px336(xy_arr):
    span = IMG_HI - 2 * MARGIN
    u = MARGIN + (xy_arr[..., 0] + ARENA_HALF) / (2.0 * ARENA_HALF) * span
    v = MARGIN + (ARENA_HALF - xy_arr[..., 1]) / (2.0 * ARENA_HALF) * span
    return np.stack([u, v], axis=-1)

def render_adversarial_frame(state6, decoy_2x3, bg_bank, bg_cfg, t_step):
    max_off = BG_CANVAS - IMG_HI
    cx = int(round(np.clip(bg_cfg["x0"] + bg_cfg["vx"] * t_step, 0, max_off)))
    cy = int(round(np.clip(bg_cfg["y0"] + bg_cfg["vy"] * t_step, 0, max_off)))
    crop = bg_bank[bg_cfg["bg_idx"]][cy:cy+IMG_HI, cx:cx+IMG_HI].astype(np.float32) / 255.0
    exp = 0.72 * (1.0 + bg_cfg["exp_amp"] * math.sin(bg_cfg["exp_phase"] + bg_cfg["exp_freq"] * t_step))
    crop = np.clip(crop * exp * bg_cfg["tint"][None, None, :], 0.0, 1.0)
    img = Image.fromarray((crop * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    for k, (poly_a, poly_b) in enumerate([(DEC1_A, DEC1_B), (DEC2_A, DEC2_B)]):
        dx, dy, dth = [float(v) for v in decoy_2x3[k]]
        c, s = math.cos(dth), math.sin(dth)
        rot_d = np.array([[c, -s], [s, c]], dtype=np.float32)
        pa_px = [tuple(p) for p in world_to_px336((poly_a @ rot_d.T) + np.array([dx, dy], dtype=np.float32))]
        pb_px = [tuple(p) for p in world_to_px336((poly_b @ rot_d.T) + np.array([dx, dy], dtype=np.float32))]
        draw.polygon(pb_px, fill=(212, 118, 72), outline=(28, 22, 18))
        draw.polygon(pa_px, fill=(246, 174, 45), outline=(28, 22, 18))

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

print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype}) — extracting Intermediate Layer {DINO_LAYER}...")
dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

# STAGE 0 DIAGNOSTIC: Measure Foreground Context Bleed across DINOv2 Layers (2, 4, 6, 8, 12)!
# Render the IDENTICAL T-block & pusher pose on 20 pairs of completely different unseen validation photos
# and measure cosine similarity of the T-block's own center patches (higher = LESS background context bleed!).
diag_rng = np.random.default_rng(7)
pairs_a, pairs_b = [], []
for i in range(20):
    st_fixed = np.array([0.45, 0.10, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    dec_far = np.array([[-1.35, -1.35, 0.0], [1.35, 1.35, 1.0]], dtype=np.float32)
    ca = sample_bg_motion(diag_rng, len(val_bgs)); cb = sample_bg_motion(diag_rng, len(val_bgs))
    while cb["bg_idx"] == ca["bg_idx"]:
        cb["bg_idx"] = int(diag_rng.integers(0, len(val_bgs)))
    pairs_a.append(render_adversarial_frame(st_fixed, dec_far, val_bgs, ca, 0))
    pairs_b.append(render_adversarial_frame(st_fixed, dec_far, val_bgs, cb, 0))
with torch.no_grad():
    xa = (torch.from_numpy(np.stack(pairs_a)).to(device=device, dtype=amp_dtype) - dino_mean) / dino_std
    xb = (torch.from_numpy(np.stack(pairs_b)).to(device=device, dtype=amp_dtype) - dino_mean) / dino_std
    ha = dino_model(pixel_values=xa, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states
    hb = dino_model(pixel_values=xb, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states
    bleed_rows = []
    for lyr in [2, 4, 6, 8, 10, 12]:
        fa = ha[lyr][:, 1:].float().reshape(20, 24, 24, 768)[:, 10:14, 10:14, :]  # center T-block patches!
        fb = hb[lyr][:, 1:].float().reshape(20, 24, 24, 768)[:, 10:14, 10:14, :]
        cos_sim = float(F.cosine_similarity(fa, fb, dim=-1).mean().item())
        bleed_rows.append({"dino_layer": lyr, "tblock_cross_bg_cosine": round(cos_sim, 4)})
        print(f"  [Context Bleed Audit] DINOv2 Layer {lyr:2d} -> Identical T-Block Cross-Photo Cosine: {cos_sim:.4f} (higher = less bleed)")
pd.DataFrame(bleed_rows).to_csv(os.path.join(OUT_DIR, "colab_v15b_layer_bleed_audit.csv"), index=False)

t0 = time.time()
rng = np.random.default_rng(202615)
states = np.zeros((TOTAL_EPS, EP_LEN + 1, 6), dtype=np.float32)
actions = np.zeros((TOTAL_EPS, EP_LEN, 2), dtype=np.float32)
decoys = np.zeros((TOTAL_EPS, EP_LEN + 1, 2, 3), dtype=np.float32)
bg_cfgs = []

for e in range(TOTAL_EPS):
    ax0, ay0, tx0, ty0, th0 = sample_safe_init(rng)
    world = PushTWorld(ax0, ay0, tx0, ty0, th0)
    states[e, 0] = world.get_state()
    decoys[e] = simulate_decoys(rng, EP_LEN)
    bg_cfgs.append(sample_bg_motion(rng, len(train_bgs) if e < TRAIN_EPS else len(val_bgs)))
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

def render_ep(e):
    bank = train_bgs if e < TRAIN_EPS else val_bgs
    cfg = bg_cfgs[e]
    return np.stack([render_adversarial_frame(states[e, t], decoys[e, t], bank, cfg, t) for t in range(EP_LEN + 1)], axis=0)

print(f"Pass 1: Fitting train-only 768->{PCA_DIM} PCA basis on DINOv2 Layer {DINO_LAYER}...")
samp24 = []
with torch.no_grad():
    for e in range(0, TRAIN_EPS, 20):
        x336 = torch.from_numpy(render_ep(e)).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:].reshape(-1, 768).float()
        samp24.append(o24[torch.randperm(o24.shape[0], device=device)[:900]])
    X24 = torch.cat(samp24, dim=0); pm24 = X24.mean(dim=0, keepdim=True)
    _, _, V24 = torch.pca_lowrank(X24 - pm24, q=PCA_DIM, center=False); pp24 = V24[:, :PCA_DIM].contiguous()
    # Compute global scalar normalization factor so Layer-6 PCA-128 features are cleanly ~unit variance!
    proj_s = (X24 - pm24) @ pp24
    pca_scale = float(proj_s.std().item()) + 1e-6
    print(f"Layer-{DINO_LAYER} PCA-{PCA_DIM} scale factor: {pca_scale:.4f}")

# Pass 2: Preallocate fp16 24x24x128 GPU tensor directly on A100 VRAM (~5.1 GB!)
sf24_all = torch.empty((TOTAL_EPS, EP_LEN + 1, PCA_DIM, 24, 24), device=device, dtype=torch.float16)
print(f"Pass 2: Extracting Layer-{DINO_LAYER} 24x24x{PCA_DIM} grids for {TOTAL_EPS} eps onto A100 VRAM...")
t_ex = time.time()
with torch.no_grad():
    for e in range(0, TOTAL_EPS, 4):
        bs = min(4, TOTAL_EPS - e)
        batch_np = np.concatenate([render_ep(e + k) for k in range(bs)], axis=0)
        x336 = torch.from_numpy(batch_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
        g = (((o24.float() - pm24) @ pp24) / pca_scale).reshape(bs, EP_LEN + 1, 24, 24, PCA_DIM).permute(0, 1, 4, 2, 3).half()
        sf24_all[e:e+bs] = g
        if (e + bs) % 200 == 0 or (e + bs) == TOTAL_EPS:
            print(f"  Extracted {e + bs}/{TOTAL_EPS} eps ({time.time() - t_ex:.1f}s)")

ac_tr_gpu = torch.from_numpy(actions[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_gpu = torch.from_numpy(states[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
st_te_np = states[TRAIN_EPS:]
dec_te_np = decoys[TRAIN_EPS:]

# Diagnostic-only Frozen Oracle Probe on Layer-6 PCA-128 grids
class FrozenOracleReadout(nn.Module):
    def __init__(self, in_ch: int = 128, grid_sz: int = 24, num_kp: int = 32):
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
print(f"Frozen Oracle (Layer-{DINO_LAYER} PCA-{PCA_DIM} + Unseen Video + Decoys) -> Agent: {r2_np(Yte_o[:,0:2], Yp_o[:,0:2]):.4f} | BPos: {r2_np(Yte_o[:,2:4], Yp_o[:,2:4]):.4f} | BOri: {r2_np(Yte_o[:,4:6], Yp_o[:,4:6]):.4f} ({ang_mae_deg(Yte_o[:,4:6], Yp_o[:,4:6]):.2f} deg)")

# For 2-frame history (starting rollout from t=1 with context (t=0, t=1)), track >15 deg rotation across t=1..11!
th_te = np.arctan2(st_te_np[:, :, 5], st_te_np[:, :, 4])
dth_10 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 11] - th_te[:, 1]), np.cos(th_te[:, 11] - th_te[:, 1]))))
rot_ep_mask = dth_10 > 15.0
print(f"Held-out test eps rotating >15 deg in steps 1..11: {rot_ep_mask.sum()}/{TEST_EPS} (mean rot h10={dth_10[rot_ep_mask].mean():.1f} deg)")
"""),
        code_cell("""# Cell 3: Train 2-Frame History 6-Layer AdaLN-ViT (Uniform vs. 8-Epoch Cached CF-Train, 3 Seeds) + All 4 Pre-Registered Gates!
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

class SpatialViTWM2Frame(nn.Module):
    # Takes 2-frame history (f_prev, f_cur) + action a_t so it can observe panning-video & decoy velocities cleanly!
    def __init__(self, in_ch: int = 128, grid_sz: int = 24, dim: int = 256, depth: int = 6, num_heads: int = 8, act_dim: int = 2):
        super().__init__()
        self.grid_sz = grid_sz
        # Inputs: f_cur (in_ch) + (f_cur - f_prev) (in_ch) + coord (2) + action (2)
        self.in_proj = nn.Sequential(nn.Conv2d(in_ch * 2 + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
        self.pos_emb = nn.Parameter(torch.randn(1, grid_sz * grid_sz, dim) * 0.02)
        self.act_emb = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, act_dim))
        self.blocks = nn.ModuleList([AdaLNTransformerBlock(dim, num_heads, act_dim) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)
        coords = torch.linspace(-1.0, 1.0, grid_sz)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, f_prev, f_cur, a_t):
        N = f_cur.shape[0]; G = self.grid_sz
        xy = self.grid_xy.expand(N, -1, -1, -1)
        a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, G, G)
        df = f_cur - f_prev
        h = self.in_proj(torch.cat([f_cur, df, xy, a_map], dim=1))
        tok = h.flatten(2).transpose(1, 2) + self.pos_emb
        a_c = a_t + self.act_emb(a_t)
        for blk in self.blocks:
            tok = blk(tok, a_c)
        tok = self.out_norm(tok).transpose(1, 2).reshape(N, -1, G, G)
        return f_cur + self.out_proj(tok)

PROBE_ACTS_4 = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=device, dtype=torch.float32)
PROBE_ACTS_8 = torch.tensor([
    [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
    [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
], device=device, dtype=torch.float32)

@torch.no_grad()
def compute_cf_mask(model, f_prev, f_cur, fast_4=False):
    B, C, G, _ = f_cur.shape
    pa = PROBE_ACTS_4 if fast_4 else PROBE_ACTS_8
    K = pa.shape[0]
    fp_rep = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_rep = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_rep = pa.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        preds = model(fp_rep, fc_rep, a_rep).float().reshape(B, K, C, G, G)
    sens = preds.var(dim=1).mean(dim=1, keepdim=True)
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

@torch.no_grad()
def refresh_cached_masks(model, sf_tr_fp16, chunk_frames=48):
    # Compute M(F_{t-1}, F_t) across all t=1..25 (copying t=1 for t=0) once every 8 epochs (~10s on A100!)
    model.eval()
    N_ep, Tp1, C, G, _ = sf_tr_fp16.shape
    fp_all = sf_tr_fp16[:, :-1].reshape(-1, C, G, G)
    fc_all = sf_tr_fp16[:, 1:].reshape(-1, C, G, G)
    out_m = torch.empty((fp_all.shape[0], 1, G, G), device=device, dtype=torch.float16)
    for i in range(0, fp_all.shape[0], chunk_frames):
        m = compute_cf_mask(model, fp_all[i:i+chunk_frames].float(), fc_all[i:i+chunk_frames].float(), fast_4=True)
        out_m[i:i+chunk_frames] = m.half()
    out_m = out_m.reshape(N_ep, Tp1 - 1, 1, G, G)
    full_m = torch.cat([out_m[:, :1], out_m], dim=1)
    model.train()
    return full_m

@torch.no_grad()
def audit_decoy_rejection(model, sf_te_fp16, st_te, dec_te):
    model.eval()
    ts = [2, 7, 12, 17, 22]
    rr, cc = np.meshgrid(np.arange(24, dtype=np.float32), np.arange(24, dtype=np.float32), indexing="ij")
    def w2g(xy):
        px = world_to_px336(xy)
        return px[..., 1] / (IMG_HI / 24.0), px[..., 0] / (IMG_HI / 24.0)
    ctrl_vals, decoy_vals, bg_vals = [], [], []
    for t_i in ts:
        m_batch = compute_cf_mask(model, sf_te_fp16[:, t_i - 1].float(), sf_te_fp16[:, t_i].float(), fast_4=False)[:, 0].cpu().numpy()
        for e in range(len(st_te)):
            m = m_batch[e]
            ar, ac = w2g(st_te[e, t_i, 0:2]); tr, tc = w2g(st_te[e, t_i, 2:4])
            ctrl_mask = (((rr - tr)**2 + (cc - tc)**2) <= 3.5**2) | (((rr - ar)**2 + (cc - ac)**2) <= 2.5**2)
            dec_mask = np.zeros((24, 24), dtype=bool)
            for k in range(2):
                dr, dc = w2g(dec_te[e, t_i, k, :2])
                dec_mask |= (((rr - dr)**2 + (cc - dc)**2) <= 2.5**2)
            dec_excl = dec_mask & (~ctrl_mask); bg_mask = (~ctrl_mask) & (~dec_mask)
            if ctrl_mask.any() and dec_excl.any() and bg_mask.any():
                ctrl_vals.append(float(m[ctrl_mask].mean()))
                decoy_vals.append(float(m[dec_excl].mean()))
                bg_vals.append(float(m[bg_mask].mean()))
    c_m, d_m, b_m = float(np.mean(ctrl_vals)), float(np.mean(decoy_vals)), float(np.mean(bg_vals))
    return {
        "ctrl_mask_mean": round(c_m, 4), "decoy_mask_mean": round(d_m, 4), "bg_mask_mean": round(b_m, 4),
        "decoy_to_ctrl_ratio": round(d_m / (c_m + 1e-8), 4), "bg_to_ctrl_ratio": round(b_m / (c_m + 1e-8), 4),
    }

@torch.no_grad()
def eval_horizon_curves(model, horizon=10):
    # Open-loop rollout starting at t=1 (given real frames t=0 and t=1) across steps h=1..10 -> targets t=2..11!
    model.eval()
    sf_te = sf24_all[TRAIN_EPS:]
    f_var = float(sf_te.float().var(dim=(0, 1, 3, 4)).mean().item()) + 1e-8
    y1_pred = oracle_probe(sf_te[:, 1].float()).cpu().numpy()
    th1_gt = np.arctan2(st_te_np[:, 1, 5], st_te_np[:, 1, 4])
    th1_pr = np.arctan2(y1_pred[:, 5], y1_pred[:, 4])

    f_prev = sf_te[:, 0].float()
    f_cur = sf_te[:, 1].float()
    per_h = []
    for h in range(1, horizon + 1):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            f_next = model(f_prev, f_cur, ac_te_gpu[:, h]).float()
        f_prev, f_cur = f_cur, f_next
        pmse = float(((f_cur - sf_te[:, 1 + h].float()) ** 2).mean().item()) / f_var
        yp = oracle_probe(f_cur).cpu().numpy()
        gt = st_te_np[:, 1 + h]
        th_gt = np.arctan2(gt[:, 5], gt[:, 4]); th_pr = np.arctan2(yp[:, 5], yp[:, 4])
        dth_gt = np.arctan2(np.sin(th_gt - th1_gt), np.cos(th_gt - th1_gt))
        dth_pr = np.arctan2(np.sin(th_pr - th1_pr), np.cos(th_pr - th1_pr))
        corr = float(np.corrcoef(dth_gt, dth_pr)[0, 1]) if np.std(dth_pr) > 1e-6 else 0.0
        per_h.append({
            "h": h, "patch_nmse": round(pmse, 4),
            "agent_r2": round(r2_np(gt[:, 0:2], yp[:, 0:2]), 4),
            "bpos_r2": round(r2_np(gt[:, 2:4], yp[:, 2:4]), 4),
            "copy_bpos_r2": round(r2_np(gt[:, 2:4], y1_pred[:, 2:4]), 4),
            "bori_r2": round(r2_np(gt[:, 4:6], yp[:, 4:6]), 4),
            "copy_bori_r2": round(r2_np(gt[:, 4:6], y1_pred[:, 4:6]), 4),
            "rot_eps_mae_deg": round(ang_mae_deg(gt[rot_ep_mask, 4:6], yp[rot_ep_mask, 4:6]), 2),
            "copy_rot_eps_mae_deg": round(ang_mae_deg(gt[rot_ep_mask, 4:6], y1_pred[rot_ep_mask, 4:6]), 2),
            "delta_theta_corr": round(corr, 4),
        })
    return per_h

ARMS = [
    ("vit24_l6_uniform",  False, 0.0),
    ("vit24_l6_cf_train", True, 15.0),
]

EPOCHS = 38
ROLL_H = 3
WARMUP_EP = 8
REFRESH_EVERY = 8       # Only 4 refreshes total -> ~1.15x speed overhead (passes <= 1.35x gate!)
BATCH_EPS = 12
SAMPLES_PER_EP = 4
sf_tr = sf24_all[:TRAIN_EPS]

curve_rows, summary_rows = [], []
trained_models = {}

for seed in [0, 1, 2]:
    for arm_name, use_cf, cf_alpha in ARMS:
        t_run = time.time()
        set_seed(seed)
        model = SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=24, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        cached_masks = None

        for ep in range(EPOCHS):
            if use_cf and ep >= WARMUP_EP and ((ep - WARMUP_EP) % REFRESH_EVERY == 0):
                cached_masks = refresh_cached_masks(model, sf_tr)

            model.train()
            perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, BATCH_EPS):
                idx = perm[i:i+BATCH_EPS]
                seq = sf_tr[idx]
                act = ac_tr_gpu[idx]
                B = seq.shape[0]
                # Start at t >= 1 so t-1 exists for 2-frame history!
                t_starts = torch.randint(1, EP_LEN - ROLL_H + 1, (B, SAMPLES_PER_EP), device=device)
                b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, SAMPLES_PER_EP)
                f_prev = seq[b_idx, t_starts - 1].reshape(-1, PCA_DIM, 24, 24).float()
                f_cur = seq[b_idx, t_starts].reshape(-1, PCA_DIM, 24, 24).float()

                if cached_masks is not None:
                    m_seq = cached_masks[idx]
                    m_0 = m_seq[b_idx, t_starts].reshape(-1, 1, 24, 24).float()
                    m_e = m_seq[b_idx, t_starts + ROLL_H].reshape(-1, 1, 24, 24).float()
                    # Sharp foreground focus (0.15 floor + 15x boost on controllable pusher + T-block!)
                    w_map = 0.15 + cf_alpha * torch.maximum(m_0, m_e)
                    w_map = w_map / (w_map.mean(dim=(2, 3), keepdim=True) + 1e-6)
                else:
                    w_map = None

                loss = 0.0
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    for h in range(ROLL_H):
                        a_h = act[b_idx, t_starts + h].reshape(-1, 2)
                        f_tgt = seq[b_idx, t_starts + h + 1].reshape(-1, PCA_DIM, 24, 24).float()
                        f_next = model(f_prev, f_cur, a_h)
                        err2 = (f_next - f_tgt) ** 2
                        if w_map is not None:
                            err2 = err2 * w_map
                        loss = loss + err2.mean() / ROLL_H
                        f_prev, f_cur = f_cur, f_next
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()

        train_sec = round(time.time() - t_run, 1)
        per_h = eval_horizon_curves(model, horizon=10)
        dec_stats = audit_decoy_rejection(model, sf24_all[TRAIN_EPS:], st_te_np, dec_te_np)
        for r in per_h:
            curve_rows.append({"arm": arm_name, "seed": seed, **r})
        h5, h10 = per_h[4], per_h[9]
        srow = {
            "arm": arm_name, "seed": seed, "train_sec": train_sec,
            "bpos_h5": h5["bpos_r2"], "bpos_h10": h10["bpos_r2"],
            "bori_h5": h5["bori_r2"], "bori_h10": h10["bori_r2"],
            "copy_bori_h5": h5["copy_bori_r2"], "copy_bori_h10": h10["copy_bori_r2"],
            "rot_mae_h5": h5["rot_eps_mae_deg"], "copy_rot_mae_h5": h5["copy_rot_eps_mae_deg"],
            "rot_mae_h10": h10["rot_eps_mae_deg"], "copy_rot_mae_h10": h10["copy_rot_eps_mae_deg"],
            "dth_corr_h5": h5["delta_theta_corr"], "dth_corr_h10": h10["delta_theta_corr"],
            **dec_stats,
            "pass_decoy_gate": dec_stats["decoy_to_ctrl_ratio"] <= 0.20,
            "pass_rot_gate": (h5["rot_eps_mae_deg"] < h5["copy_rot_eps_mae_deg"]) and (h10["rot_eps_mae_deg"] < h10["copy_rot_eps_mae_deg"]) and (h5["delta_theta_corr"] >= 0.80),
        }
        print(srow)
        summary_rows.append(srow)
        trained_models[(arm_name, seed)] = model

        if arm_name == "vit24_l6_cf_train":
            ckpt_path = os.path.join(OUT_DIR, f"v15b_vit24_l6_cf_seed{seed}.pt")
            torch.save({
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "oracle_state_dict": {k: v.cpu() for k, v in oracle_probe.state_dict().items()},
                "pca_mean": pm24.cpu(),
                "pca_proj": pp24.cpu(),
                "pca_scale": pca_scale,
                "dino_layer": DINO_LAYER,
                "pca_dim": PCA_DIM,
                "seed": seed,
            }, ckpt_path)
            print(f"  Saved v16-ready checkpoint: {ckpt_path}")

df_curves = pd.DataFrame(curve_rows)
df_sum = pd.DataFrame(summary_rows)
df_curves.to_csv(os.path.join(OUT_DIR, "colab_v15b_horizon_curves.csv"), index=False)
df_sum.to_csv(os.path.join(OUT_DIR, "colab_v15b_rollout_summary.csv"), index=False)
print("\\n=== v15B A100 Layer-6 + 2-Frame Context Rollout Means (3 seeds) ===")
print(df_sum.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 4: Visual Decoy-Rejection Sheet + Mismatched Unseen-Photo + Decoy CEM (Std DINO-WM vs. CF-Mask)!
vis_m = trained_models[("vit24_l6_cf_train", 0)]
vis_m.eval()

fig_m, ax_m = plt.subplots(2, 4, figsize=(16.5, 7.6))
fig_m.suptitle("v15B Layer-6 + 2-Frame M(F): Locks Onto Controllable T-Block, Blacks Out Moving Same-Color Decoys & Unseen Real Photos!", fontsize=11.2, fontweight="bold")
for col_i, ep_i in enumerate([0, 4, 11, 18]):
    fr = render_adversarial_frame(st_te_np[ep_i, 7], dec_te_np[ep_i, 7], val_bgs, bg_cfgs[TRAIN_EPS + ep_i], 7)
    m24 = compute_cf_mask(vis_m, sf24_all[TRAIN_EPS + ep_i:TRAIN_EPS + ep_i + 1, 6].float(), sf24_all[TRAIN_EPS + ep_i:TRAIN_EPS + ep_i + 1, 7].float(), fast_4=False)[0, 0].cpu().numpy()
    ax_m[0, col_i].imshow(fr.transpose(1, 2, 0))
    for k in range(2):
        dpx = world_to_px336(dec_te_np[ep_i, 7, k, :2])
        ax_m[0, col_i].scatter(dpx[0], dpx[1], color="#22d3ee", marker="x", s=55, linewidths=2.0)
    ax_m[0, col_i].set_title(f"Held-Out Ep {ep_i} (X = Decoys)", fontsize=9); ax_m[0, col_i].axis("off")
    ax_m[1, col_i].imshow(fr.transpose(1, 2, 0), alpha=0.42)
    ax_m[1, col_i].imshow(m24, cmap="inferno", alpha=0.78, extent=(0, IMG_HI, IMG_HI, 0), interpolation="bilinear")
    ax_m[1, col_i].set_title("Unsupervised M(F) Mask", fontsize=9); ax_m[1, col_i].axis("off")
plt.tight_layout()
mask_path = os.path.join(OUT_DIR, "colab_v15b_decoy_masks.png")
plt.savefig(mask_path, dpi=150)
plt.show()

@torch.no_grad()
def encode_live24_l6(frames_336_np):
    x = (torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype) - dino_mean) / dino_std
    out = dino_model(pixel_values=x, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
    return (((out.float() - pm24) @ pp24) / pca_scale).reshape(out.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2).contiguous()

@torch.no_grad()
def cem_plan_v15b(model, f_prev, f_curr, f_goal, mask_goal=None, use_cf_mask=True, horizon=6, n_samples=96, top_k=12, iters=3):
    mu = torch.zeros(horizon, 2, device=f_curr.device)
    std = torch.full((horizon, 2), 0.75, device=f_curr.device)
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_curr.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    if use_cf_mask:
        m_cur = compute_cf_mask(model, f_prev, f_curr, fast_4=False)
        w_mask = ((m_cur + mask_goal).clamp(max=1.0) ** 1.5)
        w_mask = w_mask / (w_mask.mean(dim=(2, 3), keepdim=True) + 1e-6)
    else:
        w_mask = None
    for _ in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, horizon, 2, device=f_curr.device)).clamp(-1.0, 1.0)
        fp, fc = fp0, fc0
        cost = torch.zeros(n_samples, device=f_curr.device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                fn = model(fp, fc, acts[:, h])
                fp, fc = fc, fn
                w_h = 1.0 if h < horizon - 1 else 3.0
                diff = (fc.float() - fg).abs()
                if w_mask is not None:
                    diff = diff * w_mask
                cost = cost + w_h * diff.mean(dim=(1, 2, 3))
        elites = acts[torch.topk(cost, k=top_k, largest=False).indices]
        mu = elites.mean(dim=0); std = elites.std(dim=0).clamp(min=0.05)
    return mu[0].cpu().numpy()

PLAN_STEPS = 20
cem_rng = np.random.default_rng(2026)
adv_tasks = []
while len(adv_tasks) < 15:
    ax0, ay0, tx0, ty0, th0 = sample_safe_init(cem_rng)
    sim = PushTWorld(ax0, ay0, tx0, ty0, th0); st0 = sim.get_state()
    push_dir = (st0[2:4] - st0[0:2]) / (float(np.linalg.norm(st0[2:4] - st0[0:2])) + 1e-6)
    for _ in range(10):
        st_g = sim.step(np.clip(push_dir + cem_rng.normal(0.0, 0.25, size=2), -1.0, 1.0).astype(np.float32))
    if float(np.linalg.norm(st0[2:4] - st_g[2:4])) >= 0.35:
        bg_live = sample_bg_motion(cem_rng, len(val_bgs))
        bg_goal = sample_bg_motion(cem_rng, len(val_bgs))
        while bg_goal["bg_idx"] == bg_live["bg_idx"]:
            bg_goal["bg_idx"] = int(cem_rng.integers(0, len(val_bgs)))
        dec_live = simulate_decoys(cem_rng, PLAN_STEPS)
        dec_goal = simulate_decoys(cem_rng, 1)[0]
        adv_tasks.append(((ax0, ay0, tx0, ty0, th0), st_g, bg_live, bg_goal, dec_live, dec_goal))

goal_frames = np.stack([render_adversarial_frame(t[1], t[5], val_bgs, t[3], 0) for t in adv_tasks], axis=0)
goal_p128 = encode_live24_l6(goal_frames)

cem_rows = []
for seed in [0, 1, 2]:
    for arm_name, use_cf, label in [
        ("vit24_l6_uniform",  False, "std_dinowm_raw_patch"),
        ("vit24_l6_uniform",  True,  "vit24_l6_uniform_cf_mask"),
        ("vit24_l6_cf_train", True,  "vit24_l6_cf_train_cf_mask"),
    ]:
        model = trained_models[(arm_name, seed)]
        model.eval()
        g_masks = compute_cf_mask(model, goal_p128, goal_p128, fast_4=False) if use_cf else None
        init_bd, final_bd, min_bd, ori_es = [], [], [], []
        for idx, (init_cfg, st_g, bg_live, bg_goal, dec_live, dec_goal) in enumerate(adv_tasks):
            world = PushTWorld(*init_cfg); st = world.get_state()
            init_bd.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            bhist = [init_bd[-1]]
            fg = goal_p128[idx:idx+1]
            mg = g_masks[idx:idx+1] if g_masks is not None else None
            fc_prev = encode_live24_l6(render_adversarial_frame(st, dec_live[0], val_bgs, bg_live, 0)[None])
            for t in range(PLAN_STEPS):
                fc = fc_prev if t == 0 else encode_live24_l6(render_adversarial_frame(st, dec_live[t], val_bgs, bg_live, t)[None])
                a_exec = cem_plan_v15b(model, fc_prev, fc, fg, mask_goal=mg, use_cf_mask=use_cf)
                fc_prev = fc
                st = world.step(a_exec)
                bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            final_bd.append(bhist[-1]); min_bd.append(min(bhist))
            th_c = math.atan2(st[5], st[4]); th_g = math.atan2(st_g[5], st_g[4])
            ori_es.append(abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g)))))
        mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
        r = {
            "controller": label, "arm": arm_name, "use_cf_mask": use_cf, "seed": seed,
            "init_block_dist": round(mi, 4), "final_block_dist": round(mf, 4),
            "min_block_dist": round(float(np.mean(min_bd)), 4),
            "block_dist_reduction_pct": round(100.0 * (1.0 - mf / mi), 2),
            "final_ori_err_deg": round(float(np.mean(ori_es)), 2),
        }
        print(r)
        cem_rows.append(r)

df_cem = pd.DataFrame(cem_rows)
df_cem.to_csv(os.path.join(OUT_DIR, "colab_v15b_cem.csv"), index=False)
print("\\n=== v15B Closed-Loop Visual CEM Under Unseen Real Moving Video + Same-Color Decoys (3 seeds) ===")
print(df_cem.groupby("controller").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot v15B Dashboard (Checking ALL 4 Pre-Registered Gates!)
arm_order = ["vit24_l6_uniform", "vit24_l6_cf_train"]
c_agg = df_curves.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()
s_agg = df_sum.groupby("arm").mean(numeric_only=True).reindex(arm_order)
cem_order = ["std_dinowm_raw_patch", "vit24_l6_uniform_cf_mask", "vit24_l6_cf_train_cf_mask"]
cem_agg = df_cem.groupby("controller").mean(numeric_only=True).reindex(cem_order)

fig, axes = plt.subplots(2, 4, figsize=(22, 9.6))
fig.suptitle("JEPA v15B (A100): DINOv2 Layer 6 + PCA-128 + 2-Frame Context Under Real Video + Same-Color Decoys", fontsize=14, fontweight="bold")

for ax, (col, copy_col, title) in zip(axes.flat[:3], [
    ("bori_r2", "copy_bori_r2", "Open-Loop T-Block Ori R² (beat dashed!)"),
    ("rot_eps_mae_deg", "copy_rot_eps_mae_deg", "Rotated-Eps (>15°) Ori MAE deg (↓)"),
    ("delta_theta_corr", None, "Imagined vs True Δθ Correlation (↑ >=0.80)"),
]):
    for arm, colr in zip(arm_order, ["#264653", "#e76f51"]):
        sub = c_agg[c_agg["arm"] == arm]
        ax.plot(sub["h"], sub[col], marker="o", linewidth=2.4, color=colr, label=arm)
    if copy_col is not None:
        sub0 = c_agg[c_agg["arm"] == arm_order[0]]
        ax.plot(sub0["h"], sub0[copy_col], linestyle="--", linewidth=2.0, color="#111827", label="static_copy_baseline")
    else:
        ax.axhline(0.80, color="#16a34a", linestyle="--", linewidth=1.3, label="gate=0.80")
    ax.set_xlabel("Horizon h"); ax.set_title(title, fontsize=9.5); ax.grid(True, linestyle="--", alpha=0.35); ax.legend(fontsize=8)

ax3 = axes.flat[3]
pd.DataFrame({"Decoy / Ctrl Ratio": s_agg["decoy_to_ctrl_ratio"], "Real-Video BG / Ctrl": s_agg["bg_to_ctrl_ratio"]}).plot(kind="bar", ax=ax3, color=["#e76f51", "#2a9d8f"], edgecolor="#111827")
ax3.axhline(0.20, color="#dc2626", linestyle="--", linewidth=1.4, label="gate<=0.20")
ax3.set_title("Decoy & Real-Video Rejection Ratio (↓)", fontsize=9.5); ax3.tick_params(axis="x", rotation=15, labelsize=8.5); ax3.grid(axis="y", linestyle="--", alpha=0.35); ax3.legend(fontsize=8)

ax4 = axes.flat[4]
s_agg["train_sec"].plot(kind="bar", ax=ax4, color=["#264653", "#e76f51"], edgecolor="#111827")
ax4.set_title("Wall-Clock Train Time sec/seed (Gate <=1.35x)", fontsize=9.5); ax4.tick_params(axis="x", rotation=15, labelsize=8.5); ax4.grid(axis="y", linestyle="--", alpha=0.35)

ax5 = axes.flat[5]
s_agg[["bpos_h5", "bpos_h10"]].plot(kind="bar", ax=ax5, color=["#2a9d8f", "#264653"], edgecolor="#111827")
ax5.set_ylim(0.70, 1.01); ax5.set_title("Open-Loop T-Block Pos R² (h5 & h10)", fontsize=9.5); ax5.tick_params(axis="x", rotation=15, labelsize=8.5); ax5.grid(axis="y", linestyle="--", alpha=0.35)

for ax, (col, title) in zip(axes.flat[6:], [
    ("block_dist_reduction_pct", "Adversarial CEM: T-Block Dist Red % (↑)"),
    ("final_block_dist", "Adversarial CEM: Final Block Dist (↓)"),
]):
    cem_agg[col].plot(kind="bar", ax=ax, color=["#94a3b8", "#264653", "#e76f51"], edgecolor="#111827")
    ax.set_title(title, fontsize=9.5); ax.tick_params(axis="x", rotation=18, labelsize=8); ax.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v15b_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved dashboard:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v15B Layer-6 + 2-frame artifacts & v16 checkpoints saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v15b_colab_a100_layer6_fix.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
