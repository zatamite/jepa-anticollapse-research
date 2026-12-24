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
        md_cell("""# JEPA v18B (Colab L4 Zero-Retraining Ablation) — Visual Latent-Braking MPPI on 3D MuJoCo `reacher-hard`

**Recommended Runtime:** **Colab L4 GPU** (**~28–29 min total**, zero retraining — reuses frozen `v18` checkpoints on Drive!) or **Colab A100 GPU** (**~11–12 min**).  
Saves all results to a **separate** Drive folder (`results_v18b/`) so `results_v18/` remains frozen and unaltered. Auto-disconnects when done.

**Measured-Rate Timing Breakdown (from `v18` L4 run: `256.2s` / 20 goals = `12.81s` per goal):**
- Setup + load frozen DINOv2-base Layer 6 + load `v18` checkpoints (`results_v18/`): **~1 min**
- `v18_orig_20` × `cf_train_w1_latent_brake` (`3` seeds × `20` goals = `60` goals): **~12.8 min** (L4)
- `heldout_fresh_12` × `{undamped, latent_brake}` (`3` seeds × `2` × `12` goals = `72` goals): **~15.4 min** (L4)
- Plots + auto-disconnect: **< 0.5 min**

**Hypothesis (Zero-Proprioception Latent Braking):**
In `v18`, `cf_train_w1_cf_mask_mppi` achieved **`77.78%` peak (`5.46 cm`)** tip-distance reduction but ringed/overshot back out to **`64.18%` final (`8.80 cm`)** (`3.34 cm` overshoot gap), missing Gate 3B (`>= 65.0%`) by `0.82 pts`. Because `TERM_WEIGHTS_10` only matched the goal pose with **zero velocity damping** and **zero torque penalty**, MPPI rewarded whipping *through* the target.  
`v18B` tests **one single pre-registered, zero-proprioception fix** (no sweeping, no simulator joint velocities):
- `VEL_WEIGHTS_10 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.40, 0.80, 1.60]` adding `VEL_WEIGHTS_10[h] * ||w_m · (f_h - f_{h-1})||_1` (purely visual CF-masked latent-velocity braking!)
- Terminal torque penalty: `0.05 * mean(a_{7:10}²)`

**Anti-Overfitting Design:**
Evaluated on **both** the exact frozen `v18_orig_20` suite (`rng=7777`, checksum `init_tip_dist_cm = 24.57 cm`) **and** a brand-new strictly held-out `heldout_fresh_12` suite (`rng=20261899`, mismatched unseen real photos).

**Pre-Registered Gates (Zero Goalpost Moving):**
- **Gate B1 (Overshoot Reduction):** `overshoot_gap_cm = final_tip_dist_cm - min_tip_dist_cm` shrinks by **`>= 30%`** vs. undamped baseline on `v18_orig_20` (ref `3.34 cm`) **AND** improves vs. undamped on `heldout_fresh_12`.
- **Gate B2 (Held-Out Settling Improvement):** `cf_train_w1_latent_brake` beats undamped `cf_train_w1` on `heldout_fresh_12` final `tip_dist_reduction_pct` (and hits **`>= 65.0%`** on `v18_orig_20`).
"""),
        code_cell("""# Cell 1: Set headless MuJoCo EGL BEFORE any dm_control import + install deps + mount Drive
import os
os.environ["MUJOCO_GL"] = "egl"
import gc, math, time, random, importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> L4 or A100 GPU.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

if importlib.util.find_spec("dm_control") is None:
    get_ipython().system('pip -q install "mujoco>=3.1.0" "dm-env" "dm-tree" "absl-py" "lxml" "pyopengl" "glfw" "pyparsing"')
    get_ipython().system('pip -q install --no-deps "dm_control>=1.0.20"')
if importlib.util.find_spec("transformers") is None:
    get_ipython().system('pip -q install "transformers>=4.46.0,<5.0.0"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from dm_control import suite

# Quick EGL sanity render
_test_env = suite.load("reacher", "hard", task_kwargs={"random": 0})
_test_env.reset()
_test_rgb = _test_env.physics.render(height=64, width=64, camera_id=0)
print("MuJoCo EGL render OK:", _test_rgb.shape, _test_rgb.dtype)
del _test_env, _test_rgb

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
V18_DIR = os.path.join(DRIVE_ROOT, "results_v18")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v18b")
os.makedirs(OUT_DIR, exist_ok=True)

required = [
    os.path.join(V18_DIR, "v18_natural_bgs.npz"),
    os.path.join(V18_DIR, "v18_mujoco_cf_seed0.pt"),
    os.path.join(V18_DIR, "v18_mujoco_cf_seed1.pt"),
    os.path.join(V18_DIR, "v18_mujoco_cf_seed2.pt"),
]
for p in required:
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing required v18 artifact on Drive: {p}")
    print("  OK:", os.path.basename(p), f"({os.path.getsize(p)/1e6:.2f} MB)")
print("V18_DIR (frozen read-only):", V18_DIR)
print("OUT_DIR (new v18B outputs):", OUT_DIR)
"""),
        code_cell("""# Cell 2: Exact v18 MuJoCo reacher-hard + DINOv2 Layer 6 (12x12x96) + SpatialViTWM2Frame + Both Goal Suites
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
DINO_MODEL_ID = "facebook/dinov2-base"
DINO_LAYER = 6
ACTION_REPEAT = 2
IMG_HI = 336
BG_CANVAS = 460
PCA_DIM = 96
GRID_SZ = 12
PLAN_STEPS = 20

# Load strictly held-out unseen validation real photos from frozen v18 bank
z_bg = np.load(os.path.join(V18_DIR, "v18_natural_bgs.npz"))
val_bgs = z_bg["val_bgs"]
print("Loaded val_bgs:", val_bgs.shape, val_bgs.dtype)

# Setup exact v18 headless 3D MuJoCo reacher-hard (target dot alpha -> 0.0 for zero goal leakage!)
env = suite.load("reacher", "hard", task_kwargs={"random": 2026})
phys = env.physics
n_geoms = phys.model.ngeom
geom_names = [phys.model.id2name(i, "geom") or f"geom_{i}" for i in range(n_geoms)]
for gid, gname in enumerate(geom_names):
    if "target" in gname:
        phys.model.geom_rgba[gid, 3] = 0.0
        print(f"  Hid target geom '{gname}' (id={gid}) alpha -> 0.0 (zero goal leakage)")

FG_GEOM_IDS = np.array([
    gid for gid, gname in enumerate(geom_names)
    if all(k not in gname.lower() for k in ("ground", "wall", "floor", "target"))
], dtype=np.int32)

def get_arm_state():
    q0 = float(phys.data.qpos[0]); q1 = float(phys.data.qpos[1])
    tip = phys.named.data.geom_xpos["finger", :2]
    return np.array([math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1), float(tip[0]), float(tip[1])], dtype=np.float32)

def reset_arm_qpos(q0, q1):
    with phys.reset_context():
        phys.data.qpos[0] = float(q0)
        phys.data.qpos[1] = float(q1)
        phys.data.qvel[:] = 0.0
    phys.forward()
    return get_arm_state()

def step_arm(act2):
    for _ in range(ACTION_REPEAT):
        env.step(np.clip(act2, -1.0, 1.0))
    return get_arm_state()

def sample_bg_motion(rng, n_bgs):
    return {
        "bg_idx": int(rng.integers(0, n_bgs)),
        "x0": float(rng.uniform(10.0, BG_CANVAS - IMG_HI - 10.0)),
        "y0": float(rng.uniform(10.0, BG_CANVAS - IMG_HI - 10.0)),
        "vx": float(rng.uniform(-4.0, 4.0)),
        "vy": float(rng.uniform(-4.0, 4.0)),
        "exp_phase": float(rng.uniform(0.0, 2 * math.pi)),
        "exp_freq": float(rng.uniform(0.18, 0.42)),
        "exp_amp": float(rng.uniform(0.08, 0.18)),
        "tint": rng.uniform(0.88, 1.12, size=3).astype(np.float32),
    }

def render_mujoco_distractor(bg_bank, bg_cfg, t_step):
    rgb = phys.render(height=IMG_HI, width=IMG_HI, camera_id=0).astype(np.float32) / 255.0
    seg = phys.render(height=IMG_HI, width=IMG_HI, camera_id=0, segmentation=True)
    fg_mask = np.isin(seg[..., 0], FG_GEOM_IDS)

    max_off = BG_CANVAS - IMG_HI
    cx = int(round(np.clip(bg_cfg["x0"] + bg_cfg["vx"] * t_step, 0, max_off)))
    cy = int(round(np.clip(bg_cfg["y0"] + bg_cfg["vy"] * t_step, 0, max_off)))
    crop = bg_bank[bg_cfg["bg_idx"]][cy:cy+IMG_HI, cx:cx+IMG_HI].astype(np.float32) / 255.0
    exp = 0.78 * (1.0 + bg_cfg["exp_amp"] * math.sin(bg_cfg["exp_phase"] + bg_cfg["exp_freq"] * t_step))
    crop = np.clip(crop * exp * bg_cfg["tint"][None, None, :], 0.0, 1.0)

    comp = np.where(fg_mask[..., None], rgb, crop)
    return comp.transpose(2, 0, 1).astype(np.float32), fg_mask

# Exact v18 model architecture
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
    def __init__(self, in_ch: int = 96, grid_sz: int = 12, dim: int = 256, depth: int = 6, num_heads: int = 8, act_dim: int = 2):
        super().__init__()
        self.grid_sz = grid_sz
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
        h = self.in_proj(torch.cat([f_cur, f_cur - f_prev, xy, a_map], dim=1))
        tok = h.flatten(2).transpose(1, 2) + self.pos_emb
        a_c = a_t + self.act_emb(a_t)
        for blk in self.blocks:
            tok = blk(tok, a_c)
        return f_cur + self.out_proj(self.out_norm(tok).transpose(1, 2).reshape(N, -1, G, G))

PROBE_ACTS_8 = torch.tensor([
    [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
    [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
], device=device, dtype=torch.float32)

@torch.no_grad()
def compute_cf_mask(model, f_prev, f_cur):
    B, C, G, _ = f_cur.shape
    pa = PROBE_ACTS_8
    K = pa.shape[0]
    fp_rep = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_rep = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_rep = pa.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        preds = model(fp_rep, fc_rep, a_rep).float().reshape(B, K, C, G, G)
    sens = preds.var(dim=1).mean(dim=1, keepdim=True)
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

# Load frozen DINOv2-base (Layer 6)
print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

# Load frozen v18 CF-Train checkpoints (seeds 0, 1, 2) & verify shared PCA basis
trained_models = {}
pm_ref = pp_ref = scale_ref = None
for seed in [0, 1, 2]:
    ckpt_path = os.path.join(V18_DIR, f"v18_mujoco_cf_seed{seed}.pt")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pm_s = ck["pm"].to(device=device, dtype=torch.float32)
    pp_s = ck["pp"].to(device=device, dtype=torch.float32)
    sc_s = float(ck["pca_scale"])
    if pm_ref is None:
        pm_ref, pp_ref, scale_ref = pm_s, pp_s, sc_s
    else:
        assert torch.allclose(pm_s, pm_ref, atol=1e-5), f"Seed {seed} pm mismatch!"
        assert torch.allclose(pp_s, pp_ref, atol=1e-5), f"Seed {seed} pp mismatch!"
        assert abs(sc_s - scale_ref) < 1e-5, f"Seed {seed} pca_scale mismatch!"
    m = SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    m.load_state_dict(ck["model_state"])
    m.eval()
    trained_models[seed] = m
    print(f"  Loaded v18_mujoco_cf_seed{seed}.pt (train_sec={ck.get('train_sec')}, pca_scale={sc_s:.4f})")

pm, pp, pca_scale = pm_ref, pp_ref, scale_ref

@torch.no_grad()
def encode_live_12(frame_336_np):
    x336 = torch.from_numpy(frame_336_np).to(device=device, dtype=amp_dtype)
    o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
    g24 = (((o24.float() - pm) @ pp) / pca_scale).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
    return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

def build_goal_suite(rng_seed, n_goals):
    g_rng = np.random.default_rng(rng_seed)
    suite_tasks = []
    init_dists = []
    while len(suite_tasks) < n_goals:
        q0_i = float(g_rng.uniform(-math.pi, math.pi)); q1_i = float(g_rng.uniform(-2.2, 2.2))
        st0 = reset_arm_qpos(q0_i, q1_i)
        q_init = phys.data.qpos[:2].copy()
        tau_dir = g_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for _ in range(12):
            st_g = step_arm(np.clip(tau_dir + g_rng.normal(0.0, 0.20, size=2), -1.0, 1.0))
        q_goal = phys.data.qpos[:2].copy()
        d0 = float(np.linalg.norm(st0[4:6] - st_g[4:6]))
        if d0 >= 0.14:
            cfg_live = sample_bg_motion(g_rng, len(val_bgs))
            cfg_goal = sample_bg_motion(g_rng, len(val_bgs))
            while cfg_goal["bg_idx"] == cfg_live["bg_idx"]:
                cfg_goal["bg_idx"] = int(g_rng.integers(0, len(val_bgs)))
            suite_tasks.append((q_init, q_goal, st_g, cfg_live, cfg_goal))
            init_dists.append(d0)
    g_frames = []
    for _, q_goal, _, _, cfg_goal in suite_tasks:
        reset_arm_qpos(q_goal[0], q_goal[1])
        im_g, _ = render_mujoco_distractor(val_bgs, cfg_goal, 0)
        g_frames.append(im_g)
    g_frames = np.stack(g_frames, axis=0)
    g_f12 = encode_live_12(g_frames)
    mean_d0_cm = float(np.mean(init_dists) * 100.0)
    return suite_tasks, g_frames, g_f12, mean_d0_cm

tasks_orig20, gframes_orig20, gf12_orig20, d0_orig20 = build_goal_suite(7777, 20)
tasks_fresh12, gframes_fresh12, gf12_fresh12, d0_fresh12 = build_goal_suite(20261899, 12)
print(f"CHECKSUM v18_orig_20 (rng=7777): init_tip_dist_cm = {d0_orig20:.2f} cm (v18 reference: 24.57 cm)")
print(f"CHECKSUM heldout_fresh_12 (rng=20261899): init_tip_dist_cm = {d0_fresh12:.2f} cm")
assert abs(d0_orig20 - 24.57) < 0.15, f"Goal suite checksum mismatch! Got {d0_orig20:.2f} cm vs 24.57 cm"
"""),
        code_cell("""# Cell 3: Zero-Proprioception Visual Latent-Braking MPPI Ablation (3 Seeds, Both Suites)
TERM_WEIGHTS_10 = [0.0, 0.0, 0.0, 0.0, 0.20, 0.40, 0.70, 1.10, 1.70, 3.50]
VEL_WEIGHTS_10  = [0.0, 0.0, 0.0, 0.0, 0.00, 0.00, 0.00, 0.40, 0.80, 1.60]
TORQUE_PENALTY  = 0.05

# Frozen v18 reference numbers (never modified)
V18_REF_RAW_RED = 32.92
V18_REF_UNDAMPED = {
    "init_tip_dist_cm": 24.57,
    "final_tip_dist_cm": 8.80,
    "min_tip_dist_cm": 5.46,
    "overshoot_gap_cm": 3.34,
    "tip_dist_reduction_pct": 64.18,
    "min_tip_dist_reduction_pct": 77.78,
    "final_joint_err_deg": 27.03,
}

def sample_corr_noise(n, horizon, beta=0.65):
    eps = torch.randn(n, horizon, 2, device=device)
    out = torch.empty_like(eps); scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
    out[:, 0] = eps[:, 0]
    for h in range(1, horizon):
        out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
    return out

@torch.no_grad()
def plan_mppi_mujoco(model, f_prev, f_cur, f_goal, m_goal, use_brake, state_dict):
    horizon, n_samples, iters = 10, 128, 3
    mu = torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone() if state_dict.get("prev_mu") is not None else torch.zeros(horizon, 2, device=device)
    std = torch.full((horizon, 2), 0.70, device=device)
    m_cur = compute_cf_mask(model, f_prev, f_cur)
    w_m = ((0.45 * m_cur + m_goal).clamp(max=1.0) ** 1.5)
    w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    best_seq = mu.clone(); best_val = float("inf")
    for it in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, 0.65)).clamp(-1.0, 1.0)
        if it > 0: acts[0] = best_seq
        fp, fc = fp0, fc0; cost = torch.zeros(n_samples, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                fn = model(fp, fc, acts[:, h])
                fp, fc = fc, fn
                w_h = TERM_WEIGHTS_10[h]
                if w_h > 0.0:
                    diff = (fc.float() - fg).abs() * w_m
                    cost = cost + w_h * diff.mean(dim=(1, 2, 3))
                if use_brake and VEL_WEIGHTS_10[h] > 0.0:
                    # Purely visual, zero-proprioception CF-masked latent-velocity braking
                    vel_diff = (fc.float() - fp.float()).abs() * w_m
                    cost = cost + VEL_WEIGHTS_10[h] * vel_diff.mean(dim=(1, 2, 3))
        if use_brake:
            cost = cost + TORQUE_PENALTY * acts[:, 7:].pow(2).mean(dim=(1, 2))
        mi = int(torch.argmin(cost).item())
        if float(cost[mi].item()) < best_val:
            best_val = float(cost[mi].item()); best_seq = acts[mi].clone()
        cn = (cost - cost.min()) / (cost.std() + 1e-6)
        weights = F.softmax(-cn / 0.35, dim=0)
        mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        std = torch.sqrt((weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0) + 1e-4).clamp(min=0.06, max=0.75)
    state_dict["prev_mu"] = mu.detach().clone()
    return mu[0].cpu().numpy()

EVAL_RUNS = [
    ("v18_orig_20",      "cf_train_w1_latent_brake", True,  tasks_orig20,  gframes_orig20,  gf12_orig20),
    ("heldout_fresh_12", "cf_train_w1_undamped",     False, tasks_fresh12, gframes_fresh12, gf12_fresh12),
    ("heldout_fresh_12", "cf_train_w1_latent_brake", True,  tasks_fresh12, gframes_fresh12, gf12_fresh12),
]

mppi_rows = []
curve_rows = []
traj_caps = {}

for suite_name, ctrl_name, use_brake, suite_tasks, suite_gframes, suite_gf12 in EVAL_RUNS:
    for seed in [0, 1, 2]:
        model = trained_models[seed]
        g_masks = compute_cf_mask(model, suite_gf12, suite_gf12)
        torch.cuda.synchronize(); t_c = time.time()
        init_td, final_td, min_td, final_je = [], [], [], []
        all_hists = []
        for idx, (q_init, q_goal, st_g, cfg_live, cfg_goal) in enumerate(suite_tasks):
            st = reset_arm_qpos(q_init[0], q_init[1])
            d0 = float(np.linalg.norm(st[4:6] - st_g[4:6]))
            init_td.append(d0)
            hist_td = [d0]
            fr0, _ = render_mujoco_distractor(val_bgs, cfg_live, 0)
            f_prev = encode_live_12(fr0[None]); f_cur = f_prev.clone()
            pstate = {}
            fg = suite_gf12[idx:idx+1]; mg = g_masks[idx:idx+1]
            cap = (seed == 0 and idx in (0, 1))
            cap_frames = []
            for t in range(PLAN_STEPS):
                if cap and t in (0, 5, 10, 15):
                    cur_im, _ = render_mujoco_distractor(val_bgs, cfg_live, t)
                    cap_frames.append((t, cur_im.transpose(1, 2, 0), float(np.linalg.norm(st[4:6] - st_g[4:6])) * 100.0))
                act = plan_mppi_mujoco(model, f_prev, f_cur, fg, mg, use_brake, pstate)
                st = step_arm(act)
                hist_td.append(float(np.linalg.norm(st[4:6] - st_g[4:6])))
                fr_n, _ = render_mujoco_distractor(val_bgs, cfg_live, t + 1)
                f_prev, f_cur = f_cur, encode_live_12(fr_n[None])
            if cap:
                end_im, _ = render_mujoco_distractor(val_bgs, cfg_live, PLAN_STEPS)
                cap_frames.append((PLAN_STEPS, end_im.transpose(1, 2, 0), hist_td[-1] * 100.0))
                traj_caps[(suite_name, ctrl_name, idx)] = (cap_frames, suite_gframes[idx].transpose(1, 2, 0))
            final_td.append(hist_td[-1]); min_td.append(min(hist_td))
            all_hists.append(hist_td)
            e0 = abs(math.degrees(math.atan2(math.sin(phys.data.qpos[0] - q_goal[0]), math.cos(phys.data.qpos[0] - q_goal[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys.data.qpos[1] - q_goal[1]), math.cos(phys.data.qpos[1] - q_goal[1]))))
            final_je.append(0.5 * (e0 + e1))
        torch.cuda.synchronize(); eval_sec = round(time.time() - t_c, 1)
        mi_cm = float(np.mean(init_td) * 100.0)
        mf_cm = float(np.mean(final_td) * 100.0)
        mm_cm = float(np.mean(min_td) * 100.0)
        gap_cm = mf_cm - mm_cm
        row = {
            "suite": suite_name, "controller": ctrl_name, "use_brake": use_brake, "seed": seed,
            "n_goals": len(suite_tasks), "mppi_eval_sec": eval_sec,
            "init_tip_dist_cm": round(mi_cm, 2),
            "final_tip_dist_cm": round(mf_cm, 2),
            "min_tip_dist_cm": round(mm_cm, 2),
            "overshoot_gap_cm": round(gap_cm, 2),
            "tip_dist_reduction_pct": round(100.0 * (1.0 - mf_cm / max(mi_cm, 1e-6)), 2),
            "min_tip_dist_reduction_pct": round(100.0 * (1.0 - mm_cm / max(mi_cm, 1e-6)), 2),
            "final_joint_err_deg": round(float(np.mean(final_je)), 2),
        }
        print(row)
        mppi_rows.append(row)

        hist_arr = np.asarray(all_hists, dtype=np.float32) * 100.0
        for t_i in range(PLAN_STEPS + 1):
            curve_rows.append({
                "suite": suite_name, "controller": ctrl_name, "seed": seed, "t": t_i,
                "mean_tip_dist_cm": round(float(hist_arr[:, t_i].mean()), 3),
                "median_tip_dist_cm": round(float(np.median(hist_arr[:, t_i])), 3),
            })

df_mppi = pd.DataFrame(mppi_rows)
df_curves = pd.DataFrame(curve_rows)
df_mppi.to_csv(os.path.join(OUT_DIR, "colab_v18b_mppi.csv"), index=False)
df_curves.to_csv(os.path.join(OUT_DIR, "colab_v18b_settling_curves.csv"), index=False)

print("\\n=== v18B Zero-Proprioception Latent-Braking Means (3 Seeds) ===")
print(df_mppi.groupby(["suite", "controller"]).mean(numeric_only=True).round(3).to_string())

# Save Side-by-Side Trajectory Strips (Seed 0: heldout_fresh_12 undamped vs brake + v18_orig_20 brake)
strip_specs = [
    ("heldout_fresh_12", "cf_train_w1_undamped",     0),
    ("heldout_fresh_12", "cf_train_w1_latent_brake", 0),
    ("heldout_fresh_12", "cf_train_w1_undamped",     1),
    ("heldout_fresh_12", "cf_train_w1_latent_brake", 1),
    ("v18_orig_20",      "cf_train_w1_latent_brake", 0),
    ("v18_orig_20",      "cf_train_w1_latent_brake", 1),
]
fig, axes = plt.subplots(len(strip_specs), 6, figsize=(18, 18))
fig.suptitle("JEPA v18B Visual Latent-Braking MPPI on 3D MuJoCo (Unseen Real Photos, Zero Proprioception)", fontsize=13.5, fontweight="bold")
for ri, (sn, cn, gid) in enumerate(strip_specs):
    caps, grgb = traj_caps[(sn, cn, gid)]
    tag = "FRESH" if "fresh" in sn else "ORIG20"
    short_c = "BRAKE" if "brake" in cn else "UNDAMP"
    for ci, (t_s, rgb, err_cm) in enumerate(caps):
        axes[ri, ci].imshow(rgb)
        axes[ri, ci].set_title(f"t={t_s} ({err_cm:.1f} cm)" if ci > 0 else f"{tag} G{gid} {short_c}\\nt=0 ({err_cm:.1f} cm)", fontsize=8)
        axes[ri, ci].axis("off")
    axes[ri, 5].imshow(grgb)
    axes[ri, 5].set_title("GOAL ARM\\n(diff photo!)", fontsize=8, fontweight="bold")
    axes[ri, 5].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "colab_v18b_trajectory_strips.png"), dpi=140)
plt.show()
"""),
        code_cell("""# Cell 4: 4-Panel Settling Dashboard & Candid Pre-Registered Gate B1/B2 Audit
means = df_mppi.groupby(["suite", "controller"]).mean(numeric_only=True)
c_mean = df_curves.groupby(["suite", "controller", "t"])["mean_tip_dist_cm"].agg(["mean", "sem"]).reset_index()

orig_b = means.loc[("v18_orig_20", "cf_train_w1_latent_brake")]
fr_u = means.loc[("heldout_fresh_12", "cf_train_w1_undamped")]
fr_b = means.loc[("heldout_fresh_12", "cf_train_w1_latent_brake")]

fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
fig.suptitle("JEPA v18B: Zero-Proprioception Latent-Braking MPPI Settling & Anti-Overfitting Audit", fontsize=14, fontweight="bold")

# Panel 1: heldout_fresh_12 settling curves
for cn, label, col in [
    ("cf_train_w1_undamped",     "Undamped (v18 baseline)", "#64748b"),
    ("cf_train_w1_latent_brake", "Latent Brake (v18B)",     "#e76f51"),
]:
    sub = c_mean[(c_mean["suite"] == "heldout_fresh_12") & (c_mean["controller"] == cn)]
    axes[0, 0].plot(sub["t"], sub["mean"], marker="o", linewidth=2.2, color=col, label=label)
    axes[0, 0].fill_between(sub["t"], sub["mean"] - sub["sem"], sub["mean"] + sub["sem"], color=col, alpha=0.18)
axes[0, 0].set_title("Held-Out Fresh-12 Settling Curve (Mean ± SE, cm ↓)")
axes[0, 0].set_xlabel("Control Step t"); axes[0, 0].set_ylabel("Tip Distance Error (cm)")
axes[0, 0].legend(fontsize=9); axes[0, 0].grid(True, linestyle="--", alpha=0.35)

# Panel 2: v18_orig_20 settling curve vs frozen v18 reference
sub_o = c_mean[(c_mean["suite"] == "v18_orig_20") & (c_mean["controller"] == "cf_train_w1_latent_brake")]
axes[0, 1].plot(sub_o["t"], sub_o["mean"], marker="o", linewidth=2.2, color="#2a9d8f", label="Latent Brake (v18B)")
axes[0, 1].fill_between(sub_o["t"], sub_o["mean"] - sub_o["sem"], sub_o["mean"] + sub_o["sem"], color="#2a9d8f", alpha=0.18)
axes[0, 1].axhline(V18_REF_UNDAMPED["final_tip_dist_cm"], color="#dc2626", linestyle="--", linewidth=1.4, label="v18 undamped final (8.80 cm)")
axes[0, 1].axhline(V18_REF_UNDAMPED["min_tip_dist_cm"], color="#475569", linestyle=":", linewidth=1.4, label="v18 undamped peak min (5.46 cm)")
axes[0, 1].set_title("v18 Orig-20 Settling Curve vs. Frozen v18 Ref (cm ↓)")
axes[0, 1].set_xlabel("Control Step t"); axes[0, 1].set_ylabel("Tip Distance Error (cm)")
axes[0, 1].legend(fontsize=8.5); axes[0, 1].grid(True, linestyle="--", alpha=0.35)

# Panel 3: Final vs Peak Tip Distance Reduction %
labels = ["ORIG20\\nUndamp (v18)", "ORIG20\\nBrake (v18B)", "FRESH12\\nUndamp", "FRESH12\\nBrake (v18B)"]
x = np.arange(len(labels)); w = 0.36
final_vals = [V18_REF_UNDAMPED["tip_dist_reduction_pct"], float(orig_b["tip_dist_reduction_pct"]), float(fr_u["tip_dist_reduction_pct"]), float(fr_b["tip_dist_reduction_pct"])]
peak_vals  = [V18_REF_UNDAMPED["min_tip_dist_reduction_pct"], float(orig_b["min_tip_dist_reduction_pct"]), float(fr_u["min_tip_dist_reduction_pct"]), float(fr_b["min_tip_dist_reduction_pct"])]
axes[1, 0].bar(x - w/2, final_vals, w, label="Final Reduction %", color="#e76f51", edgecolor="#111827")
axes[1, 0].bar(x + w/2, peak_vals,  w, label="Peak (min) Reduction %", color="#264653", edgecolor="#111827", alpha=0.85)
axes[1, 0].axhline(65.0, color="#dc2626", linestyle="--", linewidth=1.4, label="v18 Gate 3B (65%)")
axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(labels, fontsize=8.5)
axes[1, 0].set_title("Final vs. Peak Tip Distance Reduction % (↑)")
axes[1, 0].legend(fontsize=8.5); axes[1, 0].grid(axis="y", linestyle="--", alpha=0.35)

# Panel 4: Overshoot Gap (cm) & Final Joint Error (deg)
gap_vals = [V18_REF_UNDAMPED["overshoot_gap_cm"], float(orig_b["overshoot_gap_cm"]), float(fr_u["overshoot_gap_cm"]), float(fr_b["overshoot_gap_cm"])]
je_vals  = [V18_REF_UNDAMPED["final_joint_err_deg"], float(orig_b["final_joint_err_deg"]), float(fr_u["final_joint_err_deg"]), float(fr_b["final_joint_err_deg"])]
ax_r = axes[1, 1].twinx()
b1 = axes[1, 1].bar(x - w/2, gap_vals, w, label="Overshoot Gap (final - min, cm ↓)", color="#f4a261", edgecolor="#111827")
b2 = ax_r.bar(x + w/2, je_vals, w, label="Final Joint Error (deg ↓)", color="#457b9d", edgecolor="#111827", alpha=0.85)
axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(labels, fontsize=8.5)
axes[1, 1].set_ylabel("Overshoot Gap (cm)", color="#9a3412")
ax_r.set_ylabel("Final Joint Error (deg)", color="#1d3557")
axes[1, 1].set_title("Overshoot Gap (cm ↓) & Joint Error (deg ↓)")
axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)
handles = [b1, b2]; axes[1, 1].legend(handles, [h.get_label() for h in handles], fontsize=8, loc="upper right")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "colab_v18b_dashboard.png"), dpi=150)
plt.show()

# Candid Gate B1 & B2 Verdict Printout
orig_gap_drop_pct = 100.0 * (V18_REF_UNDAMPED["overshoot_gap_cm"] - float(orig_b["overshoot_gap_cm"])) / V18_REF_UNDAMPED["overshoot_gap_cm"]
fresh_gap_delta = float(fr_b["overshoot_gap_cm"]) - float(fr_u["overshoot_gap_cm"])
fresh_red_delta = float(fr_b["tip_dist_reduction_pct"]) - float(fr_u["tip_dist_reduction_pct"])
gate_b1 = (orig_gap_drop_pct >= 30.0) and (fresh_gap_delta < 0.0)
gate_b2 = (fresh_red_delta > 0.0) and (float(orig_b["tip_dist_reduction_pct"]) >= 65.0)

print("\\n=== CANDID PRE-REGISTERED GATE VERDICTS (v18B) ===")
print(f"ORIG20 overshoot gap: {V18_REF_UNDAMPED['overshoot_gap_cm']:.2f} cm (v18) -> {float(orig_b['overshoot_gap_cm']):.2f} cm (drop={orig_gap_drop_pct:+.1f}%, bar >= +30%)")
print(f"FRESH12 overshoot gap: {float(fr_u['overshoot_gap_cm']):.2f} cm (undamp) -> {float(fr_b['overshoot_gap_cm']):.2f} cm (delta={fresh_gap_delta:+.2f} cm, bar < 0)")
print(f"GATE B1 (Overshoot Reduction): {'PASS' if gate_b1 else 'FAIL'}")
print(f"ORIG20 final tip red: {V18_REF_UNDAMPED['tip_dist_reduction_pct']:.2f}% (v18) -> {float(orig_b['tip_dist_reduction_pct']):.2f}% (bar >= 65.0%, vs raw +32.92% -> {float(orig_b['tip_dist_reduction_pct'])-V18_REF_RAW_RED:+.2f} pts)")
print(f"FRESH12 final tip red: {float(fr_u['tip_dist_reduction_pct']):.2f}% (undamp) -> {float(fr_b['tip_dist_reduction_pct']):.2f}% (delta={fresh_red_delta:+.2f} pts, bar > 0)")
print(f"GATE B2 (Held-Out Settling):   {'PASS' if gate_b2 else 'FAIL'}")
"""),
        code_cell("""# Cell 5: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v18B latent-braking artifacts saved to Drive (results_v18b/). Disconnecting runtime...")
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
    out = "notebooks/v18b_colab_l4_mujoco_braking.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
