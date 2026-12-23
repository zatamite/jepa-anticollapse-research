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
        md_cell("""# JEPA v9B — Contact-Rich PushT + Visual Clutter Distractors (Frozen Meta I-JEPA `16×16` Spatial Grid)

**Why v9B Matters (Beyond Point-Mass Physics):**
In v7–v9A, `sigreg_1step` + frozen Meta I-JEPA (`16×16` patches) + `SpatialPatchAdapter` crushed `sub_jepa_1step` on point-mass physics and closed-loop visual CEM (`75.7%` vs `36.5%` distance reduction). Now we stress-test the exact same locked recipe on **real non-smooth contact mechanics**:

1. **Rigid-Body PushT (`pymunk` 2D physics):** A blue circular pusher (`ax, ay`) controlled by 2D velocity actions `a_t = (dx, dy)` makes physical contact with a rigid **T-shaped block** (`tx, ty, cos θ, sin θ`), generating sliding friction, off-center torque/rotation, wall collisions, and partial pusher-block occlusion.
2. **Adversarial Visual Distractors (Matched to v7–v9A):** Every `224×224` RGB frame overlays a **4D drifting sinusoidal background** (`d_t`) + **4 flickering corner RGB static tiles** (`n_t ~ N(0, 1)^8`).
3. **Zero-Retuning Transfer Test:** Exact v8/v9A `SpatialPatchAdapter` (CoordConv + Spatial-Softmax → 16D bottleneck), `λ = 0.10`, `L_idm = 0.50`, `L_eng = 0.05`, comparing **`sub_jepa_1step`** vs **`sigreg_1step`** across 3 seeds (`0, 1, 2`) on:
   - Frozen latent probes: `agent_pos_r2`, **`block_pos_r2`**, **`block_ori_r2` (`cos θ, sin θ`)**, `full_state_r2` (6D), `idm_probe_r2`, `distractor_leak_r2`, `drift_leak_r2`.
   - Open-loop 10-step rollout: scale-invariant `rollout_nmse_h10` + imagined physical **`rollout_block_pos_r2`** (Avg10 & Step10) and **`rollout_full_state_r2`** (Avg10 & Step10).
   - **Closed-loop visual CEM pushing** (15 tasks × 20 real steps × 3 seeds) with **intentionally mismatched goal background & corner static**: does the world model actually push the T-block closer to the goal pose from pixels alone?
"""),
        code_cell("""# Cell 1: GPU check, clean dependency install (pymunk only if missing), and Drive mount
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
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v9b")
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_PATH = os.path.join(OUT_DIR, "cached_pusht_ijepa_spatial.pt")
print("pymunk:", pymunk.version, "| Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Rigid-Body PushT (pymunk) + Visual Clutter Renderer + Frozen Meta I-JEPA 16x16 Caching
MODEL_ID = "facebook/ijepa_vith14_1k"
TRAIN_EPS = 150
TEST_EPS = 50
EP_LEN = 25
IMG_SIZE = 224
PCA_DIM = 64
ARENA_HALF = 1.80
AGENT_LIMIT = 1.55
STEP_SCALE = 0.28       # max pusher displacement per step in arena units (action in [-1, 1])
DT_STEP = 0.20
SUBSTEPS = 10
AGENT_RAD = 0.17
FORCE_RECOMPUTE = False

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

# Precompute 224x224 background coordinate grids & corner distractor tiles
grid_1d = np.linspace(-2.0, 2.0, IMG_SIZE, dtype=np.float32)
YY, XX = np.meshgrid(grid_1d, grid_1d, indexing="ij")
PATCH_P = 40
PATCH_COORDS = [(0, 0), (0, IMG_SIZE - PATCH_P), (IMG_SIZE - PATCH_P, 0), (IMG_SIZE - PATCH_P, IMG_SIZE - PATCH_P)]
DRIFT_FREQ = np.array([0.07, 0.11, 0.15, 0.19], dtype=np.float32)

# Local polygon vertices of the T-block (centered roughly at its center of mass)
# Crossbar (top) + stem (bottom) with unmistakable visual asymmetry for orientation tracking
T_BAR_LOCAL = np.array([[-0.42, 0.12], [0.42, 0.12], [0.42, 0.34], [-0.42, 0.34]], dtype=np.float32)
T_STEM_LOCAL = np.array([[-0.12, -0.44], [0.12, -0.44], [0.12, 0.12], [-0.12, 0.12]], dtype=np.float32)


class PushTWorld:
    def __init__(self, ax, ay, tx, ty, theta):
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 0.02

        # Arena walls so the T-block stays inside the camera view
        w = ARENA_HALF
        for p1, p2 in [((-w, -w), (w, -w)), ((w, -w), (w, w)), ((w, w), (-w, w)), ((-w, w), (-w, -w))]:
            seg = pymunk.Segment(self.space.static_body, p1, p2, 0.05)
            seg.elasticity = 0.2
            seg.friction = 0.5
            self.space.add(seg)

        # Dynamic T-block (2 convex polygons on 1 rigid body)
        mass = 1.0
        moment = pymunk.moment_for_box(mass, (0.84, 0.78))
        self.t_body = pymunk.Body(mass, moment)
        self.t_body.position = (float(tx), float(ty))
        self.t_body.angle = float(theta)
        bar_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_BAR_LOCAL])
        stem_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_STEM_LOCAL])
        for sh in (bar_shape, stem_shape):
            sh.friction = 0.65
            sh.elasticity = 0.10
        self.space.add(self.t_body, bar_shape, stem_shape)

        # Kinematic circular pusher (standard PushT velocity-driven pusher)
        self.agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.agent_body.position = (float(ax), float(ay))
        self.agent_shape = pymunk.Circle(self.agent_body, AGENT_RAD)
        self.agent_shape.friction = 0.65
        self.agent_shape.elasticity = 0.05
        self.space.add(self.agent_body, self.agent_shape)

    def get_state(self):
        ax, ay = self.agent_body.position
        tx, ty = self.t_body.position
        th = self.t_body.angle
        return np.array([ax, ay, tx, ty, math.cos(th), math.sin(th)], dtype=np.float32)

    def step(self, action):
        # action in [-1, 1]^2 -> clamped target position -> smooth kinematic velocity over SUBSTEPS
        ax, ay = self.agent_body.position
        tgt_x = float(np.clip(ax + float(action[0]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
        tgt_y = float(np.clip(ay + float(action[1]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
        self.agent_body.velocity = ((tgt_x - ax) / DT_STEP, (tgt_y - ay) / DT_STEP)
        dt_sub = DT_STEP / SUBSTEPS
        for _ in range(SUBSTEPS):
            self.space.step(dt_sub)
        self.agent_body.velocity = (0.0, 0.0)
        # Keep T-block strictly damped at rest between quasistatic steps
        self.t_body.velocity = (self.t_body.velocity.x * 0.15, self.t_body.velocity.y * 0.15)
        self.t_body.angular_velocity *= 0.15
        return self.get_state()


def world_to_px(xy_arr):
    # Maps [-ARENA_HALF, ARENA_HALF] -> [12, IMG_SIZE - 12] (flipping Y for image coords)
    span = IMG_SIZE - 24
    u = 12.0 + (xy_arr[..., 0] + ARENA_HALF) / (2.0 * ARENA_HALF) * span
    v = 12.0 + (ARENA_HALF - xy_arr[..., 1]) / (2.0 * ARENA_HALF) * span
    return np.stack([u, v], axis=-1)


def render_pusht_frame(state6, d4, n8):
    # 1. Drifting 4D sinusoidal background
    bg_r = 0.20 + 0.13 * np.sin(1.2 * XX + 2.0 * d4[0]) * (0.5 + 0.5 * d4[1])
    bg_g = 0.22 + 0.13 * np.cos(1.2 * YY + 2.0 * d4[2])
    bg_b = 0.24 + 0.13 * np.sin(0.9 * (XX + YY) + 2.0 * d4[3])
    frame = np.stack([bg_r, bg_g, bg_b], axis=-1)

    # 2. 4 flickering high-variance RGB corner clutter tiles
    n_clip = np.clip(0.5 + 0.35 * n8, 0.0, 1.0)
    for idx, (r0, c0) in enumerate(PATCH_COORDS):
        frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 0] = n_clip[2 * idx]
        frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 1] = n_clip[2 * idx + 1]
        frame[r0:r0+PATCH_P, c0:c0+PATCH_P, 2] = 0.5 * (n_clip[2 * idx] + n_clip[2 * idx + 1])

    img = Image.fromarray((np.clip(frame, 0.0, 1.0) * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # 3. Draw rigid T-block (distinct orange crossbar + warm terracotta stem + crisp dark outline)
    ax, ay, tx, ty, cth, sth = [float(v) for v in state6]
    rot = np.array([[cth, -sth], [sth, cth]], dtype=np.float32)
    bar_w = (T_BAR_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32)
    stem_w = (T_STEM_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32)
    bar_px = [tuple(p) for p in world_to_px(bar_w)]
    stem_px = [tuple(p) for p in world_to_px(stem_w)]
    draw.polygon(stem_px, fill=(212, 118, 72), outline=(28, 22, 18))
    draw.polygon(bar_px, fill=(246, 174, 45), outline=(28, 22, 18))

    # 4. Draw bright cyan-blue circular pusher agent with white specular core
    a_px = world_to_px(np.array([ax, ay], dtype=np.float32))
    r_px = AGENT_RAD / (2.0 * ARENA_HALF) * (IMG_SIZE - 24)
    draw.ellipse([a_px[0]-r_px, a_px[1]-r_px, a_px[0]+r_px, a_px[1]+r_px], fill=(42, 165, 245), outline=(245, 250, 255), width=2)
    draw.ellipse([a_px[0]-r_px*0.35, a_px[1]-r_px*0.35, a_px[0]+r_px*0.35, a_px[1]+r_px*0.35], fill=(220, 248, 255))

    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def sample_safe_init(rng):
    # Place T-block in central region and pusher nearby (non-overlapping) to guarantee rich contact episodes
    tx = float(rng.uniform(-0.85, 0.85))
    ty = float(rng.uniform(-0.85, 0.85))
    th = float(rng.uniform(-math.pi, math.pi))
    ang = float(rng.uniform(0, 2 * math.pi))
    dist = float(rng.uniform(0.55, 0.90))
    ax = float(np.clip(tx + dist * math.cos(ang), -AGENT_LIMIT, AGENT_LIMIT))
    ay = float(np.clip(ty + dist * math.sin(ang), -AGENT_LIMIT, AGENT_LIMIT))
    return ax, ay, tx, ty, th


print(f"Loading frozen {MODEL_ID} ({amp_dtype})...")
processor = AutoImageProcessor.from_pretrained(MODEL_ID)
backbone = AutoModel.from_pretrained(MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in backbone.parameters():
    p_.requires_grad = False
img_mean = torch.tensor(processor.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
img_std = torch.tensor(processor.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)


@torch.no_grad()
def encode_frames_to_pca64(frames_np, pca_mean_t, pca_proj_t):
    x = torch.from_numpy(frames_np).to(device=device, dtype=amp_dtype)
    x = (x - img_mean) / img_std
    out = backbone(pixel_values=x).last_hidden_state
    if out.shape[1] == 257:
        out = out[:, 1:]
    N_, P_, D_b = out.shape
    G = int(math.isqrt(P_))
    return ((out.float() - pca_mean_t) @ pca_proj_t).reshape(N_, G, G, PCA_DIM).permute(0, 3, 1, 2).contiguous()


if os.path.exists(CACHE_PATH) and not FORCE_RECOMPUTE:
    print("Loading cached PushT spatial I-JEPA features from Drive:", CACHE_PATH)
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
else:
    t0 = time.time()
    rng = np.random.default_rng(77)
    total = TRAIN_EPS + TEST_EPS
    states = np.zeros((total, EP_LEN + 1, 6), dtype=np.float32)
    actions = np.zeros((total, EP_LEN, 2), dtype=np.float32)
    drifts = np.zeros((total, EP_LEN + 1, 4), dtype=np.float32)
    noises = np.zeros((total, EP_LEN + 1, 8), dtype=np.float32)

    contact_eps = 0
    total_block_disp = []
    total_block_dtheta = []
    for e in range(total):
        ax0, ay0, tx0, ty0, th0 = sample_safe_init(rng)
        world = PushTWorld(ax0, ay0, tx0, ty0, th0)
        states[e, 0] = world.get_state()
        phase = rng.uniform(0, 2 * math.pi, size=4).astype(np.float32)
        noises[e] = rng.normal(0, 1.0, size=(EP_LEN + 1, 8)).astype(np.float32)
        for t in range(EP_LEN + 1):
            drifts[e, t] = np.sin(phase + DRIFT_FREQ * t)

        # Contact-rich exploratory mixture policy: alternates noisy pushes through the T-block & random moves
        push_burst = 0
        burst_dir = np.zeros(2, dtype=np.float32)
        for t in range(EP_LEN):
            st = states[e, t]
            if push_burst <= 0:
                if rng.random() < 0.72:
                    vec = st[2:4] - st[0:2]
                    norm = float(np.linalg.norm(vec)) + 1e-6
                    burst_dir = (vec / norm) + rng.normal(0.0, 0.35, size=2).astype(np.float32)
                    burst_dir = burst_dir / (float(np.linalg.norm(burst_dir)) + 1e-6)
                    push_burst = int(rng.integers(3, 7))
                else:
                    burst_dir = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                    push_burst = int(rng.integers(1, 3))
            act = np.clip(burst_dir * rng.uniform(0.55, 1.0) + rng.normal(0.0, 0.20, size=2), -1.0, 1.0).astype(np.float32)
            push_burst -= 1
            actions[e, t] = act
            states[e, t + 1] = world.step(act)

        disp = float(np.linalg.norm(states[e, -1, 2:4] - states[e, 0, 2:4]))
        ang0 = math.atan2(states[e, 0, 5], states[e, 0, 4])
        ang1 = math.atan2(states[e, -1, 5], states[e, -1, 4])
        dth = abs(math.atan2(math.sin(ang1 - ang0), math.cos(ang1 - ang0)))
        total_block_disp.append(disp)
        total_block_dtheta.append(math.degrees(dth))
        if disp > 0.08 or math.degrees(dth) > 8.0:
            contact_eps += 1

    print(f"Simulated {total} PushT episodes | Contact-active episodes: {contact_eps}/{total} ({100*contact_eps/total:.1f}%) | Mean block disp: {np.mean(total_block_disp):.3f} | Mean rot: {np.mean(total_block_dtheta):.1f} deg")

    def render_ep(e):
        return np.stack([render_pusht_frame(states[e, t], drifts[e, t], noises[e, t]) for t in range(EP_LEN + 1)], axis=0)

    # Save a 6-frame visual sanity strip of Episode 0 right to Drive!
    ep0_frames = render_ep(0)
    fig_s, ax_s = plt.subplots(1, 6, figsize=(16, 2.8))
    fig_s.suptitle("PushT + Drifting Background + Corner Clutter (Sample Episode 0 Frames)", fontsize=11, fontweight="bold")
    for k, t_idx in enumerate([0, 5, 10, 15, 20, 25]):
        ax_s[k].imshow(ep0_frames[t_idx].transpose(1, 2, 0))
        ax_s[k].set_title(f"t={t_idx}", fontsize=9)
        ax_s[k].axis("off")
    plt.tight_layout()
    sample_path = os.path.join(OUT_DIR, "colab_v9b_sample_frames.png")
    plt.savefig(sample_path, dpi=140)
    plt.show()

    print("Pass 1: Fitting train-only 1280->64 PCA basis on PushT frames...")
    sample_tokens = []
    with torch.no_grad():
        for e in range(0, TRAIN_EPS, 3):
            x = torch.from_numpy(render_ep(e)).to(device=device, dtype=amp_dtype)
            x = (x - img_mean) / img_std
            out = backbone(pixel_values=x).last_hidden_state
            if out.shape[1] == 257:
                out = out[:, 1:]
            flat = out.reshape(-1, out.shape[-1]).float()
            idx = torch.randperm(flat.shape[0], device=device)[:900]
            sample_tokens.append(flat[idx])
        X_fit = torch.cat(sample_tokens, dim=0)
        pca_mean_t = X_fit.mean(dim=0, keepdim=True)
        _, _, V = torch.pca_lowrank(X_fit - pca_mean_t, q=PCA_DIM, center=False)
        pca_proj_t = V[:, :PCA_DIM].contiguous()

    print(f"Pass 2: Extracting spatial 16x16x64 grids for all {total} PushT episodes...")
    spatial_list = []
    for e in range(total):
        p64 = encode_frames_to_pca64(render_ep(e), pca_mean_t, pca_proj_t)
        spatial_list.append(p64.half().cpu().numpy())
        if (e + 1) % 50 == 0:
            print(f"  Extracted {e + 1}/{total} episodes ({time.time() - t0:.1f}s)")

    cache = {
        "spatial_feats": np.stack(spatial_list),
        "actions": actions, "states": states, "drifts": drifts, "noises": noises,
        "pca_mean": pca_mean_t.cpu(), "pca_proj": pca_proj_t.cpu(),
    }
    torch.save(cache, CACHE_PATH)
    print(f"Cached PushT spatial grids + PCA basis to {CACHE_PATH} in {time.time() - t0:.1f}s")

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
print("Preloaded PushT grids onto GPU VRAM:", tuple(sf_tr_gpu.shape), tuple(sf_te_gpu.shape))
"""),
        code_cell("""# Cell 3: Train locked v8/v9A SpatialPatchAdapter (sub_jepa_1step vs sigreg_1step, 3 seeds) + PushT Probes & Open-Loop Rollout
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

def compute_rankme(z_np, eps=1e-7):
    zc = z_np - z_np.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))

def ridge_r2(X_tr, y_tr, X_te, y_te):
    reg = Ridge(alpha=1.0).fit(X_tr, y_tr)
    return float(reg.score(X_te, y_te))

@torch.no_grad()
def eval_pusht_model(adapter, predictor, horizon=10):
    adapter.eval(); predictor.eval()
    B_tr, Tp1, C_, H_, W_ = sf_tr_gpu.shape
    B_te = sf_te_gpu.shape[0]
    z_tr = adapter(sf_tr_gpu.reshape(-1, C_, H_, W_)).reshape(B_tr, Tp1, -1).cpu().numpy()
    z_te_t = adapter(sf_te_gpu.reshape(-1, C_, H_, W_)).reshape(B_te, Tp1, -1)
    z_te = z_te_t.cpu().numpy()

    Ztr = z_tr.reshape(-1, z_tr.shape[-1])
    Zte = z_te.reshape(-1, z_te.shape[-1])
    Str = st_tr_np.reshape(-1, 6)
    Ste = st_te_np.reshape(-1, 6)
    Dte = dr_te_np.reshape(-1, 4)
    Nte = no_te_np.reshape(-1, 8)

    # Fit state probes strictly on frozen TRAIN latents -> evaluate on HELD-OUT TEST episodes!
    reg_full = Ridge(alpha=1.0).fit(Ztr, Str)
    reg_agent = Ridge(alpha=1.0).fit(Ztr, Str[:, 0:2])
    reg_bpos = Ridge(alpha=1.0).fit(Ztr, Str[:, 2:4])
    reg_bori = Ridge(alpha=1.0).fit(Ztr, Str[:, 4:6])

    full_r2 = float(reg_full.score(Zte, Ste))
    agent_r2 = float(reg_agent.score(Zte, Ste[:, 0:2]))
    bpos_r2 = float(reg_bpos.score(Zte, Ste[:, 2:4]))
    bori_r2 = float(reg_bori.score(Zte, Ste[:, 4:6]))

    # IDM probe on frozen train pairs -> test pairs
    PZtr = np.concatenate([z_tr[:, :-1], z_tr[:, 1:]], axis=-1).reshape(-1, 2 * z_tr.shape[-1])
    PZte = np.concatenate([z_te[:, :-1], z_te[:, 1:]], axis=-1).reshape(-1, 2 * z_te.shape[-1])
    Atr = cache["actions"][:TRAIN_EPS].reshape(-1, 2)
    Ate = ac_te_np.reshape(-1, 2)
    idm_r2 = ridge_r2(PZtr, Atr, PZte, Ate)

    # Drift & distractor leaks (70/30 split of held-out test set, exact v8 protocol)
    sp = int(0.7 * len(Zte))
    drift_r2 = ridge_r2(Zte[:sp], Dte[:sp], Zte[sp:], Dte[sp:])
    noise_r2 = ridge_r2(Zte[:sp], Nte[:sp], Zte[sp:], Nte[sp:])

    # Scale-invariant 10-step rollout NMSE + Open-Loop Imagined Physical State R²!
    z_var = float(np.var(Zte, axis=0).mean()) + 1e-8
    z_roll = z_te_t[:, 0]
    step_mses, full_step_r2s, bpos_step_r2s, bori_step_r2s = [], [], [], []
    for h in range(horizon):
        z_roll = predictor(z_roll, ac_te_gpu[:, h])
        step_mses.append(float(((z_roll - z_te_t[:, h + 1]) ** 2).mean().item()))
        zr_np = z_roll.cpu().numpy()
        gt_h = st_te_np[:, h + 1]
        full_step_r2s.append(float(reg_full.score(zr_np, gt_h)))
        bpos_step_r2s.append(float(reg_bpos.score(zr_np, gt_h[:, 2:4])))
        bori_step_r2s.append(float(reg_bori.score(zr_np, gt_h[:, 4:6])))

    return {
        "rankme": round(compute_rankme(Zte), 3),
        "agent_pos_r2": round(agent_r2, 4),
        "block_pos_r2": round(bpos_r2, 4),
        "block_ori_r2": round(bori_r2, 4),
        "full_state_r2": round(full_r2, 4),
        "idm_probe_r2": round(idm_r2, 4),
        "drift_leak_r2": round(drift_r2, 4),
        "distractor_leak_r2": round(noise_r2, 4),
        "rollout_nmse_h10": round(float(np.mean(step_mses)) / z_var, 4),
        "rollout_bpos_r2_avg10": round(float(np.mean(bpos_step_r2s)), 4),
        "rollout_bpos_r2_step10": round(float(bpos_step_r2s[-1]), 4),
        "rollout_full_r2_avg10": round(float(np.mean(full_step_r2s)), 4),
        "rollout_full_r2_step10": round(float(full_step_r2s[-1]), 4),
    }

# Raw Frozen Spatial-Grid Oracle (4x4 pooled PCA-64 grid -> 1024D linear probe baseline)
raw_tr_4x4 = F.adaptive_avg_pool2d(sf_tr_gpu.reshape(-1, PCA_DIM, 16, 16), (4, 4)).reshape(TRAIN_EPS * (EP_LEN + 1), -1).cpu().numpy()
raw_te_4x4 = F.adaptive_avg_pool2d(sf_te_gpu.reshape(-1, PCA_DIM, 16, 16), (4, 4)).reshape(TEST_EPS * (EP_LEN + 1), -1).cpu().numpy()
oracle_bpos = ridge_r2(raw_tr_4x4, st_tr_np.reshape(-1, 6)[:, 2:4], raw_te_4x4, st_te_np.reshape(-1, 6)[:, 2:4])
oracle_bori = ridge_r2(raw_tr_4x4, st_tr_np.reshape(-1, 6)[:, 4:6], raw_te_4x4, st_te_np.reshape(-1, 6)[:, 4:6])
oracle_agent = ridge_r2(raw_tr_4x4, st_tr_np.reshape(-1, 6)[:, 0:2], raw_te_4x4, st_te_np.reshape(-1, 6)[:, 0:2])
print(f"Frozen I-JEPA 4x4 Grid Linear Oracle -> Agent R²: {oracle_agent:.4f} | Block Pos R²: {oracle_bpos:.4f} | Block Ori R²: {oracle_bori:.4f}")

EPOCHS = 100
BATCH = 16
probe_rows = []
trained_models = {}

for seed in [0, 1, 2]:
    for method in ["sub_jepa_1step", "sigreg_1step"]:
        t_run = time.time()
        set_seed(seed)
        D = 16
        adapter = SpatialPatchAdapter(in_ch=PCA_DIM, latent_dim=D, num_kp=24).to(device)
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
                grid = sf_tr_gpu[idx]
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

        train_sec = round(time.time() - t_run, 1)
        m = eval_pusht_model(adapter, predictor, horizon=10)
        m.update({"method": method, "seed": seed, "train_sec": train_sec})
        print(m)
        probe_rows.append(m)
        trained_models[(method, seed)] = (adapter, predictor)

df_probes = pd.DataFrame(probe_rows)
df_probes.to_csv(os.path.join(OUT_DIR, "colab_v9b_pusht_probes.csv"), index=False)
print("\\n=== PushT Frozen Probes & Open-Loop Rollout Means (3 seeds) ===")
print(df_probes.groupby("method").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 4: Closed-Loop Visual CEM Pushing Evaluation on PushT (Mismatched Goal Clutter!)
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

# Generate 15 physically reachable pushing goals by rolling a clean ground-truth push burst!
# That guarantees every goal T-block pose is 100% physically attainable in <= 20 steps.
CEM_TASKS = 15
PLAN_STEPS = 20
cem_rng = np.random.default_rng(2026)
pusht_tasks = []
while len(pusht_tasks) < CEM_TASKS:
    ax0, ay0, tx0, ty0, th0 = sample_safe_init(cem_rng)
    sim = PushTWorld(ax0, ay0, tx0, ty0, th0)
    st0 = sim.get_state()
    # Roll 10 directed push steps to produce a guaranteed reachable goal state
    push_vec = st0[2:4] - st0[0:2]
    push_dir = push_vec / (float(np.linalg.norm(push_vec)) + 1e-6)
    for _ in range(10):
        a = np.clip(push_dir + cem_rng.normal(0.0, 0.25, size=2), -1.0, 1.0).astype(np.float32)
        st_g = sim.step(a)
    init_bdist = float(np.linalg.norm(st0[2:4] - st_g[2:4]))
    if init_bdist >= 0.35:
        phase_live = cem_rng.uniform(0, 2 * math.pi, size=4).astype(np.float32)
        phase_goal = cem_rng.uniform(0, 2 * math.pi, size=4).astype(np.float32)  # Intentionally mismatched!
        n_goal = cem_rng.normal(0, 1.0, size=8).astype(np.float32)
        n_live_seq = cem_rng.normal(0, 1.0, size=(PLAN_STEPS + 1, 8)).astype(np.float32)
        pusht_tasks.append(((ax0, ay0, tx0, ty0, th0), st_g, phase_live, phase_goal, n_goal, n_live_seq))

goal_frames = np.stack([render_pusht_frame(t[1], np.sin(t[3]), t[4]) for t in pusht_tasks], axis=0)
goal_p64_gpu = encode_frames_to_pca64(goal_frames, pca_mean_gpu, pca_proj_gpu)

def eval_pusht_cem(name, seed, adapter=None, predictor=None):
    rng = np.random.default_rng(500 + seed)
    init_bdists, final_bdists, min_bdists, final_adists, ori_errs = [], [], [], [], []
    for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(pusht_tasks):
        world = PushTWorld(*init_cfg)
        st = world.get_state()
        init_bdists.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
        bdist_hist = [init_bdists[-1]]
        if adapter is not None:
            with torch.no_grad():
                z_goal = adapter(goal_p64_gpu[idx:idx+1])

        for t in range(PLAN_STEPS):
            if name == "random_policy":
                a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                d_t = np.sin(phase_live + DRIFT_FREQ * t)
                fr = render_pusht_frame(st, d_t, n_live_seq[t])[None]
                p64 = encode_frames_to_pca64(fr, pca_mean_gpu, pca_proj_gpu)
                with torch.no_grad():
                    z_t = adapter(p64)
                a = cem_plan_pusht(predictor, z_t, z_goal)
            st = world.step(a)
            bdist_hist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))

        final_bdists.append(bdist_hist[-1])
        min_bdists.append(min(bdist_hist))
        final_adists.append(float(np.linalg.norm(st[0:2] - st_g[0:2])))
        th_cur = math.atan2(st[5], st[4])
        th_g = math.atan2(st_g[5], st_g[4])
        ori_errs.append(abs(math.degrees(math.atan2(math.sin(th_cur - th_g), math.cos(th_cur - th_g)))))

    mean_init = float(np.mean(init_bdists))
    mean_final = float(np.mean(final_bdists))
    return {
        "controller": name, "seed": seed,
        "init_block_dist": round(mean_init, 4),
        "final_block_dist": round(mean_final, 4),
        "min_block_dist": round(float(np.mean(min_bdists)), 4),
        "block_dist_reduction_pct": round(100.0 * (1.0 - mean_final / mean_init), 2),
        "final_agent_dist": round(float(np.mean(final_adists)), 4),
        "final_ori_err_deg": round(float(np.mean(ori_errs)), 2),
    }

cem_rows = []
for seed in [0, 1, 2]:
    r_rand = eval_pusht_cem("random_policy", seed)
    print(r_rand)
    cem_rows.append(r_rand)
    for method in ["sub_jepa_1step", "sigreg_1step"]:
        ad, pr = trained_models[(method, seed)]
        r_m = eval_pusht_cem(f"{method}_cem", seed, adapter=ad, predictor=pr)
        print(r_m)
        cem_rows.append(r_m)

df_cem = pd.DataFrame(cem_rows)
df_cem.to_csv(os.path.join(OUT_DIR, "colab_v9b_pusht_cem.csv"), index=False)
print("\\n=== PushT Closed-Loop Visual CEM Pushing Means (3 seeds, 15 Tasks x 20 Steps) ===")
print(df_cem.groupby("controller").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot PushT Diagnostic Dashboard (Probes + Open-Loop Rollouts + Closed-Loop Visual CEM)
agg_p = df_probes.groupby("method").mean(numeric_only=True).reindex(["sub_jepa_1step", "sigreg_1step"])
agg_c = df_cem.groupby("controller").mean(numeric_only=True).reindex(["random_policy", "sub_jepa_1step_cem", "sigreg_1step_cem"])

fig, axes = plt.subplots(2, 4, figsize=(21, 9.2))
fig.suptitle("JEPA v9B: Contact-Rich PushT + Visual Clutter (Frozen Meta I-JEPA 16x16 Spatial Grid)", fontsize=14, fontweight="bold")

probe_specs = [
    ("agent_pos_r2", "Agent Pos R² (higher better)", oracle_agent),
    ("block_pos_r2", "T-Block Pos R² (higher better)", oracle_bpos),
    ("block_ori_r2", "T-Block Ori cos/sin R² (higher better)", oracle_bori),
    ("idm_probe_r2", "Action IDM R² (higher better)", None),
    ("drift_leak_r2", "Background Drift Leak R² (lower better)", 0.35),
    ("rollout_nmse_h10", "Rollout NMSE H10 (lower better)", 0.25),
    ("rollout_bpos_r2_step10", "Open-Loop Step-10 T-Block Pos R²", None),
]
for ax, (col, title, ref) in zip(axes.flat[:7], probe_specs):
    agg_p[col].plot(kind="bar", ax=ax, color=["#264653", "#e76f51"], edgecolor="#111827")
    if ref is not None:
        ax.axhline(ref, color="#2a9d8f", linestyle="--", linewidth=1.4, label=f"ref={ref:.2f}")
        ax.legend(fontsize=8)
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", rotation=18, labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

# Panel 8: Closed-loop visual CEM T-block distance reduction %
ax8 = axes.flat[7]
agg_c["block_dist_reduction_pct"].plot(kind="bar", ax=ax8, color=["#9ca3af", "#264653", "#e76f51"], edgecolor="#111827")
ax8.axhline(0.0, color="#111827", linewidth=1.0)
ax8.set_title("Closed-Loop CEM: T-Block Dist Reduction %", fontsize=9.5)
ax8.tick_params(axis="x", rotation=18, labelsize=8.5)
ax8.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v9b_pusht_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved dashboard:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v9B PushT artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v9b_colab_pusht_clutter.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
