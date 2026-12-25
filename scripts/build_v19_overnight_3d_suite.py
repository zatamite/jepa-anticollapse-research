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
        md_cell("""# JEPA v19 (Overnight Checkpoint-Resumable Multi-Domain 3D Suite) — Contact Torque (`finger-turn_hard`), Gravity Swing-Up (`cartpole-swingup`), & 50-Goal High-Power Lock (`reacher-hard` + 3D Looping)

**Recommended Runtime:** **Colab A100 GPU (~3.2–3.6 hrs total)** or **Colab H100 GPU (~1.8–2.1 hrs total)**.  
**100% Disconnect-Resumable:** Every trained checkpoint (`.pt`), every CSV row (`(controller, seed)`), and every stage PNG flushes straight to Drive `results_v19/` immediately. If Colab ever drops mid-run, just reconnect and click **Run all** — finished stages and seeds skip automatically! Auto-disconnects (`runtime.unassign()`) when complete.

**Measured-Rate Timing Breakdown (from `v18`/`v18B` A100 benchmarks: `12×12` `144` tok `H=10` MPPI = `5.33s`/goal, train ≈ `100s` `6L` / `145s` `CF` / `210s` `Looped 2L×4` per seed):**
- Cell 1 (Env, EGL triple-domain smoke test, photo bank): **~2–3 min**
- Stage 1 — `finger-turn_hard` (`1,200` train / `120` test, `3` arms × `3` seeds + `30`-goal `H=12` MPPI × `4` ctrls × `3` seeds): **~65–75 min** (A100) / **~38–42 min** (H100)
- Stage 2 — `cartpole-swingup` (`1,200` train / `120` test, `3` arms × `3` seeds + `20`-goal `H=12` MPPI × `3` ctrls × `3` seeds): **~60–70 min** (A100) / **~35–40 min** (H100)
- Stage 3 — `reacher-hard` 50-Goal High-Power Lock (`v18` frozen `6L` + fresh `loop2Lx4_cf_w1` × `3` seeds + `50` goals × `4` ctrls × `3` seeds): **~65–70 min** (A100) / **~36–40 min** (H100)
- Cell 6–7 (9-panel dashboard, Gate audit, auto-disconnect): **< 1 min**

**Core Scientific Questions Answered Tonight (All Over Unseen Panning Real Photos, Zero Goal-Marker Leakage):**
1. **Stage 1 (`finger-turn_hard`, 3D Contact Torque):** Does zero-supervision `M(F) = Var_a[P(F_{t-1}, F_t, a)]` discover *both* the actuated 3D robot finger **and** the separate **unactuated 3D spinner** through contact alone? Does `CF-Train` beat `uniform` and raw DINO-WM?
2. **Stage 2 (`cartpole-swingup`, Gravity & Momentum):** Can a purely visual 2-frame JEPA (`act_dim=1`) swing up and balance an underactuated pendulum from bottom-start `θ ≈ π` over unseen panning real photos with zero state or reward supervision?
3. **Stage 3 (`reacher-hard`, 50-Goal Lock + 3D Looping):** On a low-variance **50-goal** held-out suite, does `v18` decisively clear the `65%` bar, and does our `2.58×`-smaller `looped_2L_x4` (`K=3` & `K=4`) match or beat `untied_6L` in **3D** for the first time?

**Pre-Registered Falsification Gates (Zero Goalpost Moving):**
- **F1 (Finger Real-Photo Rejection):** `bg_to_ctrl_ratio <= 0.15` (plus report `spinner_to_bg_ratio` diagnostic!).
- **F2 (Finger Contact Torque Open-Loop):** `spinner_mae_h5` beats `static_copy_baseline` on rotated eps (`|Δθ_s| > 15°`) AND `spinner_dth_corr_h5 >= 0.65`.
- **F3 (Finger Closed-Loop Control):** `CF-Masked MPPI` beats `std_dinowm_raw` by `>= +15 pts` on spinner angle error reduction.
- **C1 (Cartpole Real-Photo Rejection):** `bg_to_ctrl_ratio <= 0.15`.
- **C2 (Cartpole Dynamics Open-Loop):** `pole_r2_h5 >= 0.85` AND clearly beats `static_copy_baseline`.
- **C3 (Cartpole Visual Swing-Up):** `CF-Masked MPPI` achieves `final10_upright_pct >= 65%` AND beats `std_dinowm_raw` by `>= +20 pts` (also reports `swingup_success_pct` at `max cos θ >= 0.85`).
- **R1 (Reacher-50 High-Power Lock):** `cf_6L_mppi` achieves **`tip_dist_reduction_pct >= 65.0%`** across `50` goals × `3` seeds AND beats `std_dinowm_raw` by `>= +25 pts`.
- **R2 (3D Weight-Tied Looping Parity):** `cf_loop2Lx4_mppi` or `cf_loop2Lx3_mppi` (`2.58×` smaller!) comes within `<= 3.0 pts` of (or beats) `cf_6L_mppi` on 50 goals × 3 seeds.
"""),
        code_cell("""# Cell 1: Headless MuJoCo EGL + Deps + Drive Mount + Photo Bank + 5-Second Triple-Domain Smoke Test
import os
os.environ["MUJOCO_GL"] = "egl"
import gc, csv, math, time, random, importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> A100 or H100 GPU.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

if importlib.util.find_spec("dm_control") is None:
    get_ipython().system('pip -q install "mujoco>=3.1.0" "dm-env" "dm-tree" "absl-py" "lxml" "pyopengl" "glfw" "pyparsing"')
    get_ipython().system('pip -q install --no-deps "dm_control>=1.0.20"')
if importlib.util.find_spec("transformers") is None:
    get_ipython().system('pip -q install "transformers>=4.46.0,<5.0.0"')
if importlib.util.find_spec("datasets") is None:
    get_ipython().system('pip -q install "datasets"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel
from dm_control import suite

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
V18_DIR = os.path.join(DRIVE_ROOT, "results_v18")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v19")
for sub in ["", "finger", "cartpole", "reacher50"]:
    os.makedirs(os.path.join(OUT_DIR, sub), exist_ok=True)
print("OUT_DIR:", OUT_DIR)

# Photo bank: reuse EXACT v18 unseen val_bgs (50 photos) + cache 300 train real photos once!
IMG_HI = 336
BG_CANVAS = 460
BG_V19_PATH = os.path.join(OUT_DIR, "v19_natural_bgs_300.npz")
BG_V18_PATH = os.path.join(V18_DIR, "v18_natural_bgs.npz")

if os.path.exists(BG_V19_PATH):
    print("Loading cached v19 300-train + 50-val real-photo bank:", BG_V19_PATH)
    z_bg = np.load(BG_V19_PATH)
    train_bgs, val_bgs = z_bg["train_bgs"], z_bg["val_bgs"]
else:
    t_bg = time.time()
    print("Streaming 300 train real natural photos from frgfm/imagenette (320px)...")
    ds_tr = load_dataset("frgfm/imagenette", "320px", split="train", streaming=True)
    arrs = []
    for item in ds_tr:
        im = item["image"].convert("RGB").resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR)
        arrs.append(np.asarray(im, dtype=np.uint8))
        if len(arrs) >= 300:
            break
    train_bgs = np.stack(arrs, axis=0)
    if os.path.exists(BG_V18_PATH):
        val_bgs = np.load(BG_V18_PATH)["val_bgs"]
        print("Reused exact 50 unseen val_bgs from frozen v18_natural_bgs.npz!")
    else:
        ds_va = load_dataset("frgfm/imagenette", "320px", split="validation", streaming=True)
        varrs = []
        for item in ds_va:
            im = item["image"].convert("RGB").resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR)
            varrs.append(np.asarray(im, dtype=np.uint8))
            if len(varrs) >= 50:
                break
        val_bgs = np.stack(varrs, axis=0)
    np.savez_compressed(BG_V19_PATH, train_bgs=train_bgs, val_bgs=val_bgs)
    print(f"Cached photo bank ({train_bgs.shape}, {val_bgs.shape}) in {time.time() - t_bg:.1f}s")

# Dynamic camera & geom inspection helper
def inspect_dm_domain(domain_name, task_name, prefer_cams=("fixed", "top", "cam0")):
    e = suite.load(domain_name, task_name, task_kwargs={"random": 2026})
    p = e.physics
    cam_names = [p.model.id2name(i, "camera") or f"cam_{i}" for i in range(p.model.ncam)]
    cam_id = 0
    for pref in prefer_cams:
        if pref in cam_names:
            cam_id = cam_names.index(pref)
            break
    # Hide any target geoms so zero goal-marker leakage
    geom_info = []
    fg_ids = []
    for gid in range(p.model.ngeom):
        gname = p.model.id2name(gid, "geom") or f"geom_{gid}"
        bid = int(p.model.geom_bodyid[gid])
        bname = p.model.id2name(bid, "body") or f"body_{bid}"
        if "target" in gname.lower() or "target" in bname.lower():
            p.model.geom_rgba[gid, 3] = 0.0
        elif bid > 0 and all(k not in gname.lower() for k in ("ground", "wall", "floor", "rail")):
            fg_ids.append(gid)
        geom_info.append((gid, gname, bid, bname))
    fg_ids = np.array(fg_ids, dtype=np.int32)
    e.reset()
    seg = p.render(height=128, width=128, camera_id=cam_id, segmentation=True)
    fg_mask = np.isin(seg[..., 0], fg_ids)
    assert fg_mask.any() and (~fg_mask).any(), f"Bad fg_mask on {domain_name}/{task_name}! frac={fg_mask.mean():.4f}"
    print(f"[SMOKE OK] {domain_name}/{task_name}: act_shape={e.action_spec().shape} | qpos={p.data.qpos.shape} | cam={cam_id} ({cam_names[cam_id] if cam_names else 'default'}) | fg_frac={fg_mask.mean():.3f} | fg_geoms={len(fg_ids)}")
    return e, cam_id, fg_ids, geom_info

print("\\n--- 5-Second Triple-Domain EGL Smoke Test ---")
for dn, tn in [("finger", "turn_hard"), ("cartpole", "swingup"), ("reacher", "hard")]:
    _e, _cid, _fgs, _gi = inspect_dm_domain(dn, tn)
    if dn == "finger":
        print("  finger geoms:", [(g, gn, bn) for g, gn, b, bn in _gi])
    del _e
"""),
        code_cell("""# Cell 2: Shared Frozen DINOv2-Base Layer-6 Extractor + SpatialViTWM2Frame + LoopedSpatialViTWM2Frame + Resumable Helpers
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
DINO_MODEL_ID = "facebook/dinov2-base"
DINO_LAYER = 6
PCA_DIM = 96
GRID_SZ = 12

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def count_params_m(model: nn.Module) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 3)

# Resumable CSV helpers (write & flush immediately per completed row!)
def load_done_keys(csv_path, key_cols):
    if not os.path.exists(csv_path):
        return set()
    try:
        df = pd.read_csv(csv_path)
        if len(df) == 0:
            return set()
        return set(tuple(str(r[k]) for k in key_cols) for _, r in df.iterrows())
    except Exception:
        return set()

def append_csv_row(csv_path, row_dict):
    exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row_dict)
        f.flush()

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

def render_composited(phys, cam_id, fg_geom_ids, bg_bank, bg_cfg, t_step, extra_geom_ids=None):
    rgb = phys.render(height=IMG_HI, width=IMG_HI, camera_id=cam_id).astype(np.float32) / 255.0
    seg = phys.render(height=IMG_HI, width=IMG_HI, camera_id=cam_id, segmentation=True)
    fg_mask = np.isin(seg[..., 0], fg_geom_ids)

    max_off = BG_CANVAS - IMG_HI
    cx = int(round(np.clip(bg_cfg["x0"] + bg_cfg["vx"] * t_step, 0, max_off)))
    cy = int(round(np.clip(bg_cfg["y0"] + bg_cfg["vy"] * t_step, 0, max_off)))
    crop = bg_bank[bg_cfg["bg_idx"]][cy:cy+IMG_HI, cx:cx+IMG_HI].astype(np.float32) / 255.0
    exp = 0.78 * (1.0 + bg_cfg["exp_amp"] * math.sin(bg_cfg["exp_phase"] + bg_cfg["exp_freq"] * t_step))
    crop = np.clip(crop * exp * bg_cfg["tint"][None, None, :], 0.0, 1.0)

    comp = np.where(fg_mask[..., None], rgb, crop).transpose(2, 0, 1).astype(np.float32)
    if extra_geom_ids is not None:
        return comp, fg_mask, np.isin(seg[..., 0], extra_geom_ids)
    return comp, fg_mask

# Frozen DINOv2-base (Layer 6 -> 2x2 pool -> 12x12x96)
print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

@torch.no_grad()
def encode_12(frames_336_np, pm, pp, pca_scale):
    x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
    o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
    g24 = (((o24.float() - pm) @ pp) / pca_scale).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
    return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

# Exact v18 AdaLN Block & 2-Frame SpatialViTWM2Frame (compatible with v18 checkpoints!)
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
        self.act_dim = act_dim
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

# 2-Frame Weight-Tied Looped Core (v17B/D champion architecture, ~2.5x fewer params than 6L!)
class LoopedSpatialViTWM2Frame(nn.Module):
    def __init__(self, in_ch: int = 96, grid_sz: int = 12, dim: int = 256, core_depth: int = 2, max_loops: int = 4, num_heads: int = 8, act_dim: int = 2):
        super().__init__()
        self.grid_sz = grid_sz
        self.act_dim = act_dim
        self.max_loops = max_loops
        self.in_proj = nn.Sequential(nn.Conv2d(in_ch * 2 + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
        self.pos_emb = nn.Parameter(torch.randn(1, grid_sz * grid_sz, dim) * 0.02)
        self.loop_tok_emb = nn.Embedding(max_loops, dim)
        self.loop_act_emb = nn.Embedding(max_loops, act_dim)
        self.reinj_gate = nn.Parameter(torch.full((max_loops, dim), -1.1))
        nn.init.normal_(self.loop_tok_emb.weight, std=0.02)
        nn.init.zeros_(self.loop_act_emb.weight)
        self.act_emb = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, act_dim))
        self.core_blocks = nn.ModuleList([AdaLNTransformerBlock(dim, num_heads, act_dim) for _ in range(core_depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_proj.weight); nn.init.zeros_(self.out_proj.bias)
        coords = torch.linspace(-1.0, 1.0, grid_sz)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def _encode_init(self, f_prev, f_cur, a_t):
        N = f_cur.shape[0]; G = self.grid_sz
        xy = self.grid_xy.expand(N, -1, -1, -1)
        a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, G, G)
        h0 = self.in_proj(torch.cat([f_cur, f_cur - f_prev, xy, a_map], dim=1)).flatten(2).transpose(1, 2) + self.pos_emb
        return h0, a_t + self.act_emb(a_t)

    def _decode_delta(self, f_cur, tok):
        N = f_cur.shape[0]; G = self.grid_sz
        return f_cur + self.out_proj(self.out_norm(tok).transpose(1, 2).reshape(N, -1, G, G))

    def _run_loop(self, tok, h0, a_c, k):
        if k == 0:
            tok = h0 + self.loop_tok_emb.weight[0].view(1, 1, -1)
        else:
            gate_k = torch.sigmoid(self.reinj_gate[k]).view(1, 1, -1)
            tok = tok + gate_k * h0 + self.loop_tok_emb.weight[k].view(1, 1, -1)
        ak = a_c + self.loop_act_emb.weight[k].view(1, -1)
        for blk in self.core_blocks:
            tok = blk(tok, ak)
        return tok

    def forward_all_loops(self, f_prev, f_cur, a_t):
        h0, a_c = self._encode_init(f_prev, f_cur, a_t)
        tok = torch.zeros_like(h0)
        outs = []
        for k in range(self.max_loops):
            tok = self._run_loop(tok, h0, a_c, k)
            outs.append(self._decode_delta(f_cur, tok))
        return outs

    def forward(self, f_prev, f_cur, a_t, n_loops=None):
        K = self.max_loops if n_loops is None else n_loops
        h0, a_c = self._encode_init(f_prev, f_cur, a_t)
        tok = torch.zeros_like(h0)
        for k in range(K):
            tok = self._run_loop(tok, h0, a_c, k)
        return self._decode_delta(f_cur, tok)

class FrozenOracleReadout(nn.Module):
    def __init__(self, in_ch: int = 96, grid_sz: int = 12, out_dim: int = 6, num_kp: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.head = nn.Sequential(nn.Linear(2 * num_kp, 128), nn.SiLU(), nn.Linear(128, out_dim))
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

def get_probe_acts(act_dim: int, fast_4: bool = False):
    if act_dim == 1:
        vals = [-1.0, -0.4, 0.4, 1.0] if fast_4 else [-1.0, -0.7, -0.4, -0.15, 0.15, 0.4, 0.7, 1.0]
        return torch.tensor([[v] for v in vals], device=device, dtype=torch.float32)
    if fast_4:
        return torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=device, dtype=torch.float32)
    return torch.tensor([
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
    ], device=device, dtype=torch.float32)

@torch.no_grad()
def compute_cf_mask(model, f_prev, f_cur, fast_4=False, n_loops=None):
    B, C, G, _ = f_cur.shape
    pa = get_probe_acts(model.act_dim, fast_4=fast_4)
    K = pa.shape[0]
    fp_rep = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_rep = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_rep = pa.unsqueeze(0).expand(B, K, model.act_dim).reshape(B * K, model.act_dim)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        if n_loops is not None and isinstance(model, LoopedSpatialViTWM2Frame):
            preds = model(fp_rep, fc_rep, a_rep, n_loops=n_loops).float().reshape(B, K, C, G, G)
        else:
            preds = model(fp_rep, fc_rep, a_rep).float().reshape(B, K, C, G, G)
    sens = preds.var(dim=1).mean(dim=1, keepdim=True)
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

@torch.no_grad()
def refresh_cached_masks(model, sf_tr_fp16, chunk=96):
    model.eval()
    N_ep, Tp1, C, G, _ = sf_tr_fp16.shape
    fp_all = sf_tr_fp16[:, :-1].reshape(-1, C, G, G)
    fc_all = sf_tr_fp16[:, 1:].reshape(-1, C, G, G)
    out = torch.empty((fp_all.shape[0], 1, G, G), device=device, dtype=torch.float16)
    for i in range(0, fp_all.shape[0], chunk):
        out[i:i+chunk] = compute_cf_mask(model, fp_all[i:i+chunk].float(), fc_all[i:i+chunk].float(), fast_4=True).half()
    out = out.reshape(N_ep, Tp1 - 1, 1, G, G)
    model.train()
    return torch.cat([out[:, :1], out], dim=1)

LOOP_W = [0.15, 0.25, 0.40, 1.00]

def train_or_load_wm(ckpt_path, is_looped, act_dim, seed, sf_tr, ac_tr_gpu, ep_len, pm, pp, pca_scale,
                     use_cf=True, cf_alpha=8.0, epochs=35, roll_h=3, warmup_ep=7, refresh_every=7, batch_eps=16, samples_per_ep=4):
    model = (LoopedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, core_depth=2, max_loops=4, num_heads=8, act_dim=act_dim)
             if is_looped else
             SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=act_dim)).to(device)
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        model.eval()
        print(f"  [RESUME] Loaded {os.path.basename(ckpt_path)} (train_sec={ck.get('train_sec')}, params={count_params_m(model):.3f}M)")
        return model, float(ck.get("train_sec", 0.0))

    torch.cuda.synchronize(); t_run = time.time(); set_seed(seed)
    n_tr = sf_tr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cached_masks = None
    for ep in range(epochs):
        if use_cf and ep >= warmup_ep and ((ep - warmup_ep) % refresh_every == 0):
            cached_masks = refresh_cached_masks(model, sf_tr)
        model.train(); perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_eps):
            idx = perm[i:i+batch_eps]; seq = sf_tr[idx]; act = ac_tr_gpu[idx]; B = seq.shape[0]
            ts = torch.randint(1, ep_len - roll_h + 1, (B, samples_per_ep), device=device)
            bi = torch.arange(B, device=device).unsqueeze(1).expand(B, samples_per_ep)
            f_prev = seq[bi, ts - 1].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ).float()
            f_cur = seq[bi, ts].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ).float()
            w_m = None
            if cached_masks is not None:
                ms = cached_masks[idx]
                m_u = torch.maximum(ms[bi, ts], ms[bi, ts + roll_h]).reshape(-1, 1, GRID_SZ, GRID_SZ).float()
                w_m = 1.0 + cf_alpha * m_u
                w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
            loss = 0.0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(roll_h):
                    a_h = act[bi, ts + h].reshape(-1, act_dim)
                    tgt = seq[bi, ts + h + 1].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ).float()
                    if is_looped:
                        outs = model.forward_all_loops(f_prev, f_cur, a_h)
                        for lw, lo in zip(LOOP_W, outs):
                            e2 = (lo - tgt) ** 2
                            if w_m is not None: e2 = e2 * w_m
                            loss = loss + (lw / sum(LOOP_W)) * e2.mean() / roll_h
                        f_next = outs[-1]
                    else:
                        f_next = model(f_prev, f_cur, a_h)
                        e2 = (f_next - tgt) ** 2
                        if w_m is not None: e2 = e2 * w_m
                        loss = loss + e2.mean() / roll_h
                    f_prev, f_cur = f_cur, f_next
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        sched.step()
        if (ep + 1) in (10, 20, 30, epochs):
            print(f"    [{os.path.basename(ckpt_path)}] ep {ep+1}/{epochs} ({time.time()-t_run:.1f}s)")
    torch.cuda.synchronize(); tr_sec = round(time.time() - t_run, 1)
    torch.save({
        "model_state": model.state_dict(), "pm": pm.cpu(), "pp": pp.cpu(), "pca_scale": float(pca_scale),
        "train_sec": tr_sec, "params_M": count_params_m(model),
    }, ckpt_path)
    model.eval()
    return model, tr_sec

def fit_oracle(sf_tr_fp16, st_tr_gpu, out_dim, epochs=25):
    set_seed(0)
    probe = FrozenOracleReadout(in_ch=PCA_DIM, grid_sz=GRID_SZ, out_dim=out_dim, num_kp=32).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    X = sf_tr_fp16.reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ)
    Y = st_tr_gpu.reshape(-1, out_dim)
    for _ in range(epochs):
        probe.train(); perm = torch.randperm(X.shape[0], device=device)
        for i in range(0, X.shape[0], 256):
            idx = perm[i:i+256]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = F.mse_loss(probe(X[idx].float()), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    probe.eval()
    for p_ in probe.parameters(): p_.requires_grad = False
    return probe

def r2_np(yt, yp):
    ss_res = np.sum((yt - yp) ** 2, axis=0)
    ss_tot = np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    return float(np.mean(1.0 - ss_res / ss_tot))

def ang_mae_cs(yt2, yp2):
    at = np.arctan2(yt2[:, 1], yt2[:, 0]); ap = np.arctan2(yp2[:, 1], yp2[:, 0])
    return float(np.degrees(np.abs(np.arctan2(np.sin(at - ap), np.cos(at - ap)))).mean())

def sample_corr_noise(n, horizon, act_dim, beta=0.65):
    eps = torch.randn(n, horizon, act_dim, device=device)
    out = torch.empty_like(eps); scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
    out[:, 0] = eps[:, 0]
    for h in range(1, horizon):
        out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
    return out

@torch.no_grad()
def plan_mppi_generic(model, f_prev, f_cur, f_goal, m_goal, use_cf_mask, state_dict,
                      horizon=12, n_samples=128, iters=3, term_weights=None, n_loops=None, beta=0.65, init_std=0.70):
    act_dim = model.act_dim
    if term_weights is None:
        term_weights = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]
    mu = (torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
          if state_dict.get("prev_mu") is not None else torch.zeros(horizon, act_dim, device=device))
    std = torch.full((horizon, act_dim), init_std, device=device)
    if use_cf_mask:
        m_cur = compute_cf_mask(model, f_prev, f_cur, fast_4=False, n_loops=n_loops)
        w_m = ((0.45 * m_cur + m_goal).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
    else:
        w_m = None
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    best_seq = mu.clone(); best_val = float("inf")
    for it in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta)).clamp(-1.0, 1.0)
        if it > 0: acts[0] = best_seq
        fp, fc = fp0, fc0; cost = torch.zeros(n_samples, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                if n_loops is not None and isinstance(model, LoopedSpatialViTWM2Frame):
                    fn = model(fp, fc, acts[:, h], n_loops=n_loops)
                else:
                    fn = model(fp, fc, acts[:, h])
                fp, fc = fc, fn
                wh = term_weights[h]
                if wh > 0.0:
                    diff = (fc.float() - fg).abs()
                    if w_m is not None: diff = diff * w_m
                    cost = cost + wh * diff.mean(dim=(1, 2, 3))
        mi = int(torch.argmin(cost).item())
        if float(cost[mi].item()) < best_val:
            best_val = float(cost[mi].item()); best_seq = acts[mi].clone()
        cn = (cost - cost.min()) / (cost.std() + 1e-6)
        weights = F.softmax(-cn / 0.35, dim=0)
        mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        std = torch.sqrt((weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0) + 1e-4).clamp(min=0.06, max=0.80)
    state_dict["prev_mu"] = mu.detach().clone()
    return mu[0].cpu().numpy()

def fit_pca_basis(render_ep_fn, n_train, step=24, pts_per_ep=900):
    samp = []
    with torch.no_grad():
        for e in range(0, n_train, step):
            imgs_e = render_ep_fn(e)
            x336 = torch.from_numpy(imgs_e).to(device=device, dtype=amp_dtype)
            o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:].reshape(-1, 768).float()
            samp.append(o24[torch.randperm(o24.shape[0], device=device)[:pts_per_ep]])
        X_s = torch.cat(samp, dim=0); pm = X_s.mean(dim=0, keepdim=True)
        _, _, V = torch.pca_lowrank(X_s - pm, q=PCA_DIM, center=False); pp = V[:, :PCA_DIM].contiguous()
        pca_scale = float(((X_s - pm) @ pp).std().item()) + 1e-6
    return pm, pp, pca_scale
"""),
        code_cell("""# Cell 3: STAGE 1 — 3D Contact-Rich `finger-turn_hard` (Actuated Finger + Unactuated Spinner!) Over Unseen Panning Real Photos
print("\\n================ STAGE 1: FINGER-TURN_HARD (3D CONTACT TORQUE) ================")
F_DIR = os.path.join(OUT_DIR, "finger")
env_f, cam_f, fg_f, gi_f = inspect_dm_domain("finger", "turn_hard")
phys_f = env_f.physics
spinner_f = np.array([g for g, gn, b, bn in gi_f if "spinner" in bn.lower() or "spinner" in gn.lower()], dtype=np.int32)
finger_only_f = np.array([g for g in fg_f if g not in spinner_f], dtype=np.int32)
print(f"Finger geom IDs: {finger_only_f.tolist()} | UNACTUATED Spinner geom IDs: {spinner_f.tolist()}")
assert len(spinner_f) > 0 and len(finger_only_f) > 0, "Could not split finger vs spinner geoms!"

F_TR, F_TE, F_LEN, F_REP = 1200, 120, 30, 2
F_TOT = F_TR + F_TE

def f_state():
    q = phys_f.data.qpos[:3]
    return np.array([math.cos(q[0]), math.sin(q[0]), math.cos(q[1]), math.sin(q[1]), math.cos(q[2]), math.sin(q[2])], dtype=np.float32)

def f_reset(q0, q1, q2, qv2=0.0):
    with phys_f.reset_context():
        phys_f.data.qpos[:3] = [float(q0), float(q1), float(q2)]
        phys_f.data.qvel[:3] = [0.0, 0.0, float(qv2)]
    phys_f.forward()
    return f_state()

def f_step(act2):
    for _ in range(F_REP):
        env_f.step(np.clip(act2, -1.0, 1.0))
    return f_state()

# Simulate 1,200 train + 120 test trajectories with rich finger-spinner contact torque!
rng_f = np.random.default_rng(20261901)
f_qpos = np.zeros((F_TOT, F_LEN + 1, 3), dtype=np.float32)
f_states = np.zeros((F_TOT, F_LEN + 1, 6), dtype=np.float32)
f_acts = np.zeros((F_TOT, F_LEN, 2), dtype=np.float32)
f_bgs = []
for e in range(F_TOT):
    q0 = float(rng_f.uniform(-math.pi, math.pi))
    q1 = float(rng_f.uniform(-1.5, 1.5))
    q2 = float(rng_f.uniform(-math.pi, math.pi))
    f_states[e, 0] = f_reset(q0, q1, q2)
    f_qpos[e, 0] = phys_f.data.qpos[:3].copy()
    f_bgs.append(sample_bg_motion(rng_f, len(train_bgs) if e < F_TR else len(val_bgs)))
    burst = 0; ba = np.zeros(2, dtype=np.float32)
    for t in range(F_LEN):
        if burst <= 0:
            ba = rng_f.uniform(-1.0, 1.0, size=2).astype(np.float32)
            burst = int(rng_f.integers(3, 8))
        act = np.clip(ba + rng_f.normal(0.0, 0.18, size=2), -1.0, 1.0).astype(np.float32)
        burst -= 1
        f_acts[e, t] = act
        f_states[e, t + 1] = f_step(act)
        f_qpos[e, t + 1] = phys_f.data.qpos[:3].copy()

sp_th = np.arctan2(f_states[F_TR:, :, 5], f_states[F_TR:, :, 4])
sp_dth10 = np.degrees(np.abs(np.arctan2(np.sin(sp_th[:, 10] - sp_th[:, 0]), np.cos(sp_th[:, 10] - sp_th[:, 0]))))
f_rot_mask = sp_dth10 > 15.0
print(f"Finger test eps rotating spinner >15 deg in 10 steps: {f_rot_mask.sum()}/{F_TE} (mean |dth_10|={sp_dth10.mean():.1f} deg)")

def render_f_ep(e, with_masks=False):
    bank = train_bgs if e < F_TR else val_bgs
    cfg = f_bgs[e]
    imgs, m_fin, m_spin = [], [], []
    for t in range(F_LEN + 1):
        f_reset(f_qpos[e, t, 0], f_qpos[e, t, 1], f_qpos[e, t, 2])
        if with_masks:
            im, fgm, spm = render_composited(phys_f, cam_f, fg_f, bank, cfg, t, extra_geom_ids=spinner_f)
            imgs.append(im); m_fin.append(fgm & (~spm)); m_spin.append(spm)
        else:
            im, _ = render_composited(phys_f, cam_f, fg_f, bank, cfg, t)
            imgs.append(im)
    if with_masks:
        return np.stack(imgs), np.stack(m_fin), np.stack(m_spin)
    return np.stack(imgs)

# Shared PCA-96 basis saved in F_DIR for exact resume
F_PCA_PATH = os.path.join(F_DIR, "finger_pca96.pt")
if os.path.exists(F_PCA_PATH):
    pck = torch.load(F_PCA_PATH, map_location=device, weights_only=False)
    pm_f, pp_f, sc_f = pck["pm"], pck["pp"], float(pck["pca_scale"])
    print("Loaded cached finger PCA-96 basis.")
else:
    pm_f, pp_f, sc_f = fit_pca_basis(lambda e: render_f_ep(e, False), F_TR, step=25)
    torch.save({"pm": pm_f.cpu(), "pp": pp_f.cpu(), "pca_scale": sc_f}, F_PCA_PATH)

sf_f = torch.empty((F_TOT, F_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), device=device, dtype=torch.float16)
f_m_fin12 = np.zeros((F_TE, F_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
f_m_sp12 = np.zeros((F_TE, F_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
t_ex = time.time()
with torch.no_grad():
    for e in range(0, F_TOT, 4):
        bs = min(4, F_TOT - e); ims = []
        for k in range(bs):
            ek = e + k
            if ek >= F_TR:
                imk, mf, ms = render_f_ep(ek, True)
                ims.append(imk)
                f_m_fin12[ek - F_TR] = F.avg_pool2d(torch.from_numpy(mf.astype(np.float32)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze(1).numpy()
                f_m_sp12[ek - F_TR] = F.avg_pool2d(torch.from_numpy(ms.astype(np.float32)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze(1).numpy()
            else:
                ims.append(render_f_ep(ek, False))
        x336 = torch.from_numpy(np.concatenate(ims, axis=0)).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
        g24 = (((o24.float() - pm_f) @ pp_f) / sc_f).reshape(bs * (F_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        sf_f[e:e+bs] = F.avg_pool2d(g24, 2, 2).reshape(bs, F_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half()
        if (e + bs) % 300 == 0 or (e + bs) == F_TOT:
            print(f"  Finger extracted {e+bs}/{F_TOT} ({time.time()-t_ex:.1f}s)")

f_ac_tr = torch.from_numpy(f_acts[:F_TR]).to(device=device, dtype=torch.float32)
f_ac_te = torch.from_numpy(f_acts[F_TR:]).to(device=device, dtype=torch.float32)
f_st_tr = torch.from_numpy(f_states[:F_TR]).to(device=device, dtype=torch.float32)
f_st_te = f_states[F_TR:]

oracle_f = fit_oracle(sf_f[:F_TR], f_st_tr, out_dim=6, epochs=25)
with torch.no_grad():
    yp_fo = torch.cat([oracle_f(sf_f[F_TR+i:F_TR+i+20].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ).float()) for i in range(0, F_TE, 20)], dim=0).float().cpu().numpy()
yt_fo = f_st_te.reshape(-1, 6)
print(f"Frozen Oracle [finger-turn_hard] -> Finger R2: {r2_np(yt_fo[:,:4], yp_fo[:,:4]):.4f} | Spinner R2: {r2_np(yt_fo[:,4:6], yp_fo[:,4:6]):.4f} ({ang_mae_cs(yt_fo[:,4:6], yp_fo[:,4:6]):.2f} deg)")

F_ARMS = [
    ("finger_6L_uniform",     False, False, 0.0),
    ("finger_6L_cf_w1",       False, True,  8.0),
    ("finger_loop2Lx4_cf_w1", True,  True,  8.0),
]
f_ol_csv = os.path.join(F_DIR, "colab_v19_finger_openloop.csv")
f_hc_csv = os.path.join(F_DIR, "colab_v19_finger_horizon.csv")
done_fol = load_done_keys(f_ol_csv, ["arm", "seed"])
f_models = {}

for seed in [0, 1, 2]:
    for arm, is_lp, use_cf, cfa in F_ARMS:
        cp = os.path.join(F_DIR, f"{arm}_seed{seed}.pt")
        m, tsec = train_or_load_wm(cp, is_lp, 2, seed, sf_f[:F_TR], f_ac_tr, F_LEN, pm_f, pp_f, sc_f, use_cf=use_cf, cf_alpha=cfa)
        f_models[(arm, seed)] = m
        if (arm, str(seed)) in done_fol:
            continue
        # 3-way mask audit (finger vs UNACTUATED spinner vs real photo bg!)
        fv, sv, bv = [], [], []
        for t_i in [3, 8, 14, 20, 26]:
            mb = compute_cf_mask(m, sf_f[F_TR:, t_i-1].float(), sf_f[F_TR:, t_i].float())[:, 0].cpu().numpy()
            for e in range(F_TE):
                fm = f_m_fin12[e, t_i] > 0.20; sm = f_m_sp12[e, t_i] > 0.20; bm = (f_m_fin12[e, t_i] + f_m_sp12[e, t_i]) < 0.05
                if fm.any() and sm.any() and bm.any():
                    fv.append(float(mb[e][fm].mean())); sv.append(float(mb[e][sm].mean())); bv.append(float(mb[e][bm].mean()))
        fmean, smean, bmean = float(np.mean(fv)), float(np.mean(sv)), float(np.mean(bv))
        ctrl_mean = 0.5 * (fmean + smean)
        # Open-loop horizon curves
        with torch.no_grad():
            fp, fc = sf_f[F_TR:, 0].float(), sf_f[F_TR:, 1].float()
            y1 = oracle_f(fc).float().cpu().numpy()
            th1_gt = np.arctan2(f_st_te[:, 1, 5], f_st_te[:, 1, 4])
            th1_pr = np.arctan2(y1[:, 5], y1[:, 4])
            per_h = []
            for h in range(1, 11):
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    fn = m(fp, fc, f_ac_te[:, h]).float()
                fp, fc = fc, fn
                yp = oracle_f(fc).float().cpu().numpy()
                gt = f_st_te[:, 1 + h]
                th_gt = np.arctan2(gt[:, 5], gt[:, 4]); th_pr = np.arctan2(yp[:, 5], yp[:, 4])
                dg = np.arctan2(np.sin(th_gt - th1_gt), np.cos(th_gt - th1_gt))
                dp = np.arctan2(np.sin(th_pr - th1_pr), np.cos(th_pr - th1_pr))
                corr = float(np.corrcoef(dg, dp)[0, 1]) if np.std(dp) > 1e-6 else 0.0
                rm = f_rot_mask
                sp_mae = ang_mae_cs(gt[rm, 4:6], yp[rm, 4:6]) if rm.any() else ang_mae_cs(gt[:, 4:6], yp[:, 4:6])
                cp_mae = ang_mae_cs(gt[rm, 4:6], y1[rm, 4:6]) if rm.any() else ang_mae_cs(gt[:, 4:6], y1[:, 4:6])
                hr = {"arm": arm, "seed": seed, "h": h, "finger_r2": round(r2_np(gt[:,:4], yp[:,:4]), 4),
                      "spinner_r2": round(r2_np(gt[:,4:6], yp[:,4:6]), 4), "copy_spinner_r2": round(r2_np(gt[:,4:6], y1[:,4:6]), 4),
                      "spinner_mae_rot": round(sp_mae, 2), "copy_spinner_mae_rot": round(cp_mae, 2), "spinner_dth_corr": round(corr, 4)}
                append_csv_row(f_hc_csv, hr); per_h.append(hr)
        h5, h10 = per_h[4], per_h[9]
        orow = {
            "arm": arm, "params_M": count_params_m(m), "seed": seed, "train_sec": tsec,
            "spinner_r2_h5": h5["spinner_r2"], "spinner_r2_h10": h10["spinner_r2"],
            "spinner_mae_rot_h5": h5["spinner_mae_rot"], "copy_mae_rot_h5": h5["copy_spinner_mae_rot"],
            "spinner_dth_corr_h5": h5["spinner_dth_corr"], "finger_r2_h5": h5["finger_r2"],
            "finger_mask": round(fmean, 4), "spinner_mask": round(smean, 4), "bg_mask": round(bmean, 4),
            "bg_to_ctrl_ratio": round(bmean / (ctrl_mean + 1e-8), 4),
            "spinner_to_bg_ratio": round(smean / (bmean + 1e-8), 2),
        }
        print(orow); append_csv_row(f_ol_csv, orow)

# Visual mask proof: Does M(F) discover the UNACTUATED spinner through contact?!
m_fv = f_models[("finger_6L_cf_w1", 0)].eval()
fig, axes = plt.subplots(2, 4, figsize=(16, 8.2))
fig.suptitle("JEPA v19 Stage 1: Zero-Supervision M(F) on 3D Contact-Rich finger-turn_hard (Unseen Real Photos)", fontsize=13, fontweight="bold")
for ci, er in enumerate([0, 14, 33, 58]):
    ea = F_TR + er; tv = 10
    f_reset(f_qpos[ea, tv, 0], f_qpos[ea, tv, 1], f_qpos[ea, tv, 2])
    rgb, _ = render_composited(phys_f, cam_f, fg_f, val_bgs, f_bgs[ea], tv)
    mk = compute_cf_mask(m_fv, sf_f[ea:ea+1, tv-1].float(), sf_f[ea:ea+1, tv].float())
    mu = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    axes[0, ci].imshow(rgb.transpose(1, 2, 0)); axes[0, ci].set_title(f"Finger Ep {er}"); axes[0, ci].axis("off")
    axes[1, ci].imshow(rgb.transpose(1, 2, 0) * 0.25); axes[1, ci].imshow(mu, cmap="inferno", alpha=0.80); axes[1, ci].set_title("Unsupervised M(F)"); axes[1, ci].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(F_DIR, "colab_v19_finger_masks.png"), dpi=140); plt.close(fig)

# Closed-loop H=12 MPPI: 30 spinner-rotation goals (|dth_s| >= 35 deg, mismatched unseen real photos!)
F_PLAN_STEPS = 25
fg_rng = np.random.default_rng(20261911)
f_tasks = []
while len(f_tasks) < 30:
    q0 = float(fg_rng.uniform(-math.pi, math.pi)); q1 = float(fg_rng.uniform(-1.5, 1.5)); q2 = float(fg_rng.uniform(-math.pi, math.pi))
    s0 = f_reset(q0, q1, q2); qi = phys_f.data.qpos[:3].copy()
    dir_a = fg_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
    for _ in range(14):
        sg = f_step(np.clip(dir_a + fg_rng.normal(0.0, 0.20, size=2), -1.0, 1.0))
    qg = phys_f.data.qpos[:3].copy()
    dth_s = abs(math.degrees(math.atan2(math.sin(qg[2] - qi[2]), math.cos(qg[2] - qi[2]))))
    if dth_s >= 35.0:
        c_live = sample_bg_motion(fg_rng, len(val_bgs))
        c_goal = sample_bg_motion(fg_rng, len(val_bgs))
        while c_goal["bg_idx"] == c_live["bg_idx"]:
            c_goal["bg_idx"] = int(fg_rng.integers(0, len(val_bgs)))
        f_tasks.append((qi, qg, c_live, c_goal))

f_gframes = []
for _, qg, _, cg in f_tasks:
    f_reset(qg[0], qg[1], qg[2]); ig, _ = render_composited(phys_f, cam_f, fg_f, val_bgs, cg, 0); f_gframes.append(ig)
f_gframes = np.stack(f_gframes)
f_gf12 = encode_12(f_gframes, pm_f, pp_f, sc_f)

F_CTRLS = [
    ("std_dinowm_raw",    "finger_6L_uniform",     False, None),
    ("uniform_cf_mppi",   "finger_6L_uniform",     True,  None),
    ("cf_6L_mppi",        "finger_6L_cf_w1",       True,  None),
    ("cf_loop2Lx4_mppi",  "finger_loop2Lx4_cf_w1", True,  4),
]
f_mp_csv = os.path.join(F_DIR, "colab_v19_finger_mppi.csv")
done_fmp = load_done_keys(f_mp_csv, ["controller", "seed"])
f_caps = {}

for seed in [0, 1, 2]:
    for cname, akey, use_m, nl in F_CTRLS:
        if (cname, str(seed)) in done_fmp:
            print(f"  [RESUME] Skip finger MPPI {cname} seed {seed}"); continue
        mdl = f_models[(akey, seed)].eval()
        gm = compute_cf_mask(mdl, f_gf12, f_gf12, n_loops=nl) if use_m else None
        torch.cuda.synchronize(); tc = time.time()
        ie, fe, me = [], [], []
        for idx, (qi, qg, cl, cg) in enumerate(f_tasks):
            f_reset(qi[0], qi[1], qi[2])
            def serr(): return abs(math.degrees(math.atan2(math.sin(phys_f.data.qpos[2] - qg[2]), math.cos(phys_f.data.qpos[2] - qg[2]))))
            e0 = serr(); ie.append(e0); eh = [e0]
            fr0, _ = render_composited(phys_f, cam_f, fg_f, val_bgs, cl, 0)
            fp = encode_12(fr0[None], pm_f, pp_f, sc_f); fc = fp.clone(); pst = {}
            cap = (seed == 0 and idx in (0, 1) and cname in ("std_dinowm_raw", "cf_6L_mppi"))
            cfr = []
            for t in range(F_PLAN_STEPS):
                if cap and t in (0, 6, 12, 18):
                    im_c, _ = render_composited(phys_f, cam_f, fg_f, val_bgs, cl, t)
                    cfr.append((t, im_c.transpose(1, 2, 0), eh[-1]))
                act = plan_mppi_generic(mdl, fp, fc, f_gf12[idx:idx+1], gm[idx:idx+1] if gm is not None else None, use_m, pst, horizon=12, n_loops=nl)
                f_step(act); eh.append(serr())
                frn, _ = render_composited(phys_f, cam_f, fg_f, val_bgs, cl, t + 1)
                fp, fc = fc, encode_12(frn[None], pm_f, pp_f, sc_f)
            if cap:
                im_e, _ = render_composited(phys_f, cam_f, fg_f, val_bgs, cl, F_PLAN_STEPS)
                cfr.append((F_PLAN_STEPS, im_e.transpose(1, 2, 0), eh[-1]))
                f_caps[(idx, cname)] = (cfr, f_gframes[idx].transpose(1, 2, 0))
            fe.append(eh[-1]); me.append(min(eh))
        torch.cuda.synchronize(); esec = round(time.time() - tc, 1)
        mi, mf = float(np.mean(ie)), float(np.mean(fe))
        row = {"controller": cname, "arm": akey, "seed": seed, "mppi_eval_sec": esec,
               "init_spinner_err_deg": round(mi, 2), "final_spinner_err_deg": round(mf, 2),
               "min_spinner_err_deg": round(float(np.mean(me)), 2),
               "spinner_err_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2)}
        print(row); append_csv_row(f_mp_csv, row)

if f_caps:
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    fig.suptitle("JEPA v19 Stage 1: 3D finger-turn_hard Visual Contact Control (Raw DINO-WM vs CF-Masked MPPI)", fontsize=13, fontweight="bold")
    ri = 0
    for tid in [0, 1]:
        for cn in ["std_dinowm_raw", "cf_6L_mppi"]:
            cfr, gr = f_caps[(tid, cn)]
            for ci, (ts_, rg, ed) in enumerate(cfr):
                axes[ri, ci].imshow(rg); axes[ri, ci].set_title(f"{cn[:10]} t={ts_}\\n({ed:.1f}°)" if ci == 0 else f"t={ts_} ({ed:.1f}°)", fontsize=8); axes[ri, ci].axis("off")
            axes[ri, 5].imshow(gr); axes[ri, 5].set_title("GOAL\\n(diff photo)", fontsize=8, fontweight="bold"); axes[ri, 5].axis("off")
            ri += 1
    plt.tight_layout(); plt.savefig(os.path.join(F_DIR, "colab_v19_finger_strips.png"), dpi=130); plt.close(fig)

del f_models, sf_f, oracle_f, f_gf12, env_f; gc.collect(); torch.cuda.empty_cache()
print("STAGE 1 (finger-turn_hard) COMPLETE!")
"""),
        code_cell("""# Cell 4: STAGE 2 — Underactuated Gravity/Momentum `cartpole-swingup` Over Unseen Panning Real Photos
print("\\n================ STAGE 2: CARTPOLE-SWINGUP (GRAVITY & MOMENTUM) ================")
C_DIR = os.path.join(OUT_DIR, "cartpole")
env_c, cam_c, fg_c, gi_c = inspect_dm_domain("cartpole", "swingup", prefer_cams=("fixed", "cam0"))
phys_c = env_c.physics

C_TR, C_TE, C_LEN, C_REP = 1200, 120, 28, 4
C_TOT = C_TR + C_TE

def c_state():
    x = float(phys_c.data.qpos[0]); th = float(phys_c.data.qpos[1])
    return np.array([x / 2.0, math.cos(th), math.sin(th)], dtype=np.float32)

def c_reset(x, th, vx=0.0, vth=0.0):
    with phys_c.reset_context():
        phys_c.data.qpos[:2] = [float(x), float(th)]
        phys_c.data.qvel[:2] = [float(vx), float(vth)]
    phys_c.forward()
    return c_state()

def c_step(act1):
    for _ in range(C_REP):
        env_c.step(np.clip(act1, -1.0, 1.0))
    return c_state()

rng_c = np.random.default_rng(20261902)
c_qpos = np.zeros((C_TOT, C_LEN + 1, 2), dtype=np.float32)
c_states = np.zeros((C_TOT, C_LEN + 1, 3), dtype=np.float32)
c_acts = np.zeros((C_TOT, C_LEN, 1), dtype=np.float32)
c_bgs = []
for e in range(C_TOT):
    x0 = float(rng_c.uniform(-0.8, 0.8))
    th0 = float(rng_c.uniform(-math.pi, math.pi))
    vx0 = float(rng_c.uniform(-1.0, 1.0))
    vth0 = float(rng_c.uniform(-3.0, 3.0))
    c_states[e, 0] = c_reset(x0, th0, vx0, vth0)
    c_qpos[e, 0] = phys_c.data.qpos[:2].copy()
    c_bgs.append(sample_bg_motion(rng_c, len(train_bgs) if e < C_TR else len(val_bgs)))
    burst = 0; ba = 0.0
    for t in range(C_LEN):
        if burst <= 0:
            ba = float(rng_c.choice([-1.0, 1.0]) * rng_c.uniform(0.5, 1.0))
            burst = int(rng_c.integers(3, 8))
        act = np.array([np.clip(ba + rng_c.normal(0.0, 0.15), -1.0, 1.0)], dtype=np.float32)
        burst -= 1
        c_acts[e, t] = act
        c_states[e, t + 1] = c_step(act)
        c_qpos[e, t + 1] = phys_c.data.qpos[:2].copy()

def render_c_ep(e, with_masks=False):
    bank = train_bgs if e < C_TR else val_bgs
    cfg = c_bgs[e]
    imgs, masks = [], []
    for t in range(C_LEN + 1):
        c_reset(c_qpos[e, t, 0], c_qpos[e, t, 1])
        im, fgm = render_composited(phys_c, cam_c, fg_c, bank, cfg, t)
        imgs.append(im)
        if with_masks: masks.append(fgm)
    if with_masks: return np.stack(imgs), np.stack(masks)
    return np.stack(imgs)

C_PCA_PATH = os.path.join(C_DIR, "cartpole_pca96.pt")
if os.path.exists(C_PCA_PATH):
    pck = torch.load(C_PCA_PATH, map_location=device, weights_only=False)
    pm_c, pp_c, sc_c = pck["pm"], pck["pp"], float(pck["pca_scale"])
    print("Loaded cached cartpole PCA-96 basis.")
else:
    pm_c, pp_c, sc_c = fit_pca_basis(lambda e: render_c_ep(e, False), C_TR, step=25)
    torch.save({"pm": pm_c.cpu(), "pp": pp_c.cpu(), "pca_scale": sc_c}, C_PCA_PATH)

sf_c = torch.empty((C_TOT, C_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), device=device, dtype=torch.float16)
c_fg12 = np.zeros((C_TE, C_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
t_ex = time.time()
with torch.no_grad():
    for e in range(0, C_TOT, 4):
        bs = min(4, C_TOT - e); ims = []
        for k in range(bs):
            ek = e + k
            if ek >= C_TR:
                imk, mk = render_c_ep(ek, True); ims.append(imk)
                c_fg12[ek - C_TR] = F.avg_pool2d(torch.from_numpy(mk.astype(np.float32)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze(1).numpy()
            else:
                ims.append(render_c_ep(ek, False))
        x336 = torch.from_numpy(np.concatenate(ims, axis=0)).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
        g24 = (((o24.float() - pm_c) @ pp_c) / sc_c).reshape(bs * (C_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        sf_c[e:e+bs] = F.avg_pool2d(g24, 2, 2).reshape(bs, C_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half()
        if (e + bs) % 300 == 0 or (e + bs) == C_TOT:
            print(f"  Cartpole extracted {e+bs}/{C_TOT} ({time.time()-t_ex:.1f}s)")

c_ac_tr = torch.from_numpy(c_acts[:C_TR]).to(device=device, dtype=torch.float32)
c_ac_te = torch.from_numpy(c_acts[C_TR:]).to(device=device, dtype=torch.float32)
c_st_tr = torch.from_numpy(c_states[:C_TR]).to(device=device, dtype=torch.float32)
c_st_te = c_states[C_TR:]

oracle_c = fit_oracle(sf_c[:C_TR], c_st_tr, out_dim=3, epochs=25)
with torch.no_grad():
    yp_co = torch.cat([oracle_c(sf_c[C_TR+i:C_TR+i+20].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ).float()) for i in range(0, C_TE, 20)], dim=0).float().cpu().numpy()
yt_co = c_st_te.reshape(-1, 3)
print(f"Frozen Oracle [cartpole-swingup] -> Cart R2: {r2_np(yt_co[:,0:1], yp_co[:,0:1]):.4f} | Pole R2: {r2_np(yt_co[:,1:3], yp_co[:,1:3]):.4f} ({ang_mae_cs(yt_co[:,1:3], yp_co[:,1:3]):.2f} deg)")

C_ARMS = [
    ("cartpole_6L_uniform",     False, False, 0.0),
    ("cartpole_6L_cf_w1",       False, True,  8.0),
    ("cartpole_loop2Lx4_cf_w1", True,  True,  8.0),
]
c_ol_csv = os.path.join(C_DIR, "colab_v19_cartpole_openloop.csv")
c_hc_csv = os.path.join(C_DIR, "colab_v19_cartpole_horizon.csv")
done_col = load_done_keys(c_ol_csv, ["arm", "seed"])
c_models = {}

for seed in [0, 1, 2]:
    for arm, is_lp, use_cf, cfa in C_ARMS:
        cp = os.path.join(C_DIR, f"{arm}_seed{seed}.pt")
        m, tsec = train_or_load_wm(cp, is_lp, 1, seed, sf_c[:C_TR], c_ac_tr, C_LEN, pm_c, pp_c, sc_c, use_cf=use_cf, cf_alpha=cfa)
        c_models[(arm, seed)] = m
        if (arm, str(seed)) in done_col:
            continue
        cv, bv = [], []
        for t_i in [3, 8, 13, 18, 23]:
            mb = compute_cf_mask(m, sf_c[C_TR:, t_i-1].float(), sf_c[C_TR:, t_i].float())[:, 0].cpu().numpy()
            for e in range(C_TE):
                fm = c_fg12[e, t_i] > 0.20; bm = c_fg12[e, t_i] < 0.05
                if fm.any() and bm.any():
                    cv.append(float(mb[e][fm].mean())); bv.append(float(mb[e][bm].mean()))
        cm_m, bm_m = float(np.mean(cv)), float(np.mean(bv))
        with torch.no_grad():
            fp, fc = sf_c[C_TR:, 0].float(), sf_c[C_TR:, 1].float()
            y1 = oracle_c(fc).float().cpu().numpy(); per_h = []
            for h in range(1, 11):
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    fn = m(fp, fc, c_ac_te[:, h]).float()
                fp, fc = fc, fn
                yp = oracle_c(fc).float().cpu().numpy(); gt = c_st_te[:, 1 + h]
                hr = {"arm": arm, "seed": seed, "h": h, "cart_r2": round(r2_np(gt[:,0:1], yp[:,0:1]), 4),
                      "pole_r2": round(r2_np(gt[:,1:3], yp[:,1:3]), 4), "copy_pole_r2": round(r2_np(gt[:,1:3], y1[:,1:3]), 4),
                      "pole_mae_deg": round(ang_mae_cs(gt[:,1:3], yp[:,1:3]), 2), "copy_pole_mae_deg": round(ang_mae_cs(gt[:,1:3], y1[:,1:3]), 2)}
                append_csv_row(c_hc_csv, hr); per_h.append(hr)
        h5, h10 = per_h[4], per_h[9]
        orow = {
            "arm": arm, "params_M": count_params_m(m), "seed": seed, "train_sec": tsec,
            "pole_r2_h5": h5["pole_r2"], "copy_pole_r2_h5": h5["copy_pole_r2"],
            "pole_r2_h10": h10["pole_r2"], "pole_mae_h5": h5["pole_mae_deg"],
            "cart_r2_h5": h5["cart_r2"], "ctrl_mask": round(cm_m, 4), "bg_mask": round(bm_m, 4),
            "bg_to_ctrl_ratio": round(bm_m / (cm_m + 1e-8), 4),
        }
        print(orow); append_csv_row(c_ol_csv, orow)

# Mask visualization
m_cv = c_models[("cartpole_6L_cf_w1", 0)].eval()
fig, axes = plt.subplots(2, 4, figsize=(16, 8.2))
fig.suptitle("JEPA v19 Stage 2: Zero-Supervision M(F) on Underactuated cartpole-swingup (Unseen Real Photos)", fontsize=13, fontweight="bold")
for ci, er in enumerate([0, 15, 30, 52]):
    ea = C_TR + er; tv = 9
    c_reset(c_qpos[ea, tv, 0], c_qpos[ea, tv, 1])
    rgb, _ = render_composited(phys_c, cam_c, fg_c, val_bgs, c_bgs[ea], tv)
    mk = compute_cf_mask(m_cv, sf_c[ea:ea+1, tv-1].float(), sf_c[ea:ea+1, tv].float())
    mu = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    axes[0, ci].imshow(rgb.transpose(1, 2, 0)); axes[0, ci].set_title(f"Cartpole Ep {er}"); axes[0, ci].axis("off")
    axes[1, ci].imshow(rgb.transpose(1, 2, 0) * 0.25); axes[1, ci].imshow(mu, cmap="inferno", alpha=0.80); axes[1, ci].set_title("Unsupervised M(F)"); axes[1, ci].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(C_DIR, "colab_v19_cartpole_masks.png"), dpi=140); plt.close(fig)

# Closed-loop H=12 Visual Swing-Up from Hanging Bottom (theta ~ pi +/- 0.35 -> upright goal theta=0 on DIFFERENT real photo!)
C_PLAN_STEPS = 35
C_TW12 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.40, 2.20, 4.00]
cg_rng = np.random.default_rng(20261922)
c_tasks = []
c_gframes = []
for _ in range(20):
    x0 = float(cg_rng.uniform(-0.35, 0.35))
    th0 = math.pi + float(cg_rng.uniform(-0.35, 0.35))
    cl = sample_bg_motion(cg_rng, len(val_bgs))
    cg = sample_bg_motion(cg_rng, len(val_bgs))
    while cg["bg_idx"] == cl["bg_idx"]:
        cg["bg_idx"] = int(cg_rng.integers(0, len(val_bgs)))
    c_tasks.append((x0, th0, cl, cg))
    c_reset(0.0, 0.0); ig, _ = render_composited(phys_c, cam_c, fg_c, val_bgs, cg, 0); c_gframes.append(ig)
c_gframes = np.stack(c_gframes)
c_gf12 = encode_12(c_gframes, pm_c, pp_c, sc_c)

C_CTRLS = [
    ("std_dinowm_raw",   "cartpole_6L_uniform",     False, None),
    ("cf_6L_mppi",       "cartpole_6L_cf_w1",       True,  None),
    ("cf_loop2Lx4_mppi", "cartpole_loop2Lx4_cf_w1", True,  4),
]
c_mp_csv = os.path.join(C_DIR, "colab_v19_cartpole_mppi.csv")
done_cmp = load_done_keys(c_mp_csv, ["controller", "seed"])
c_caps = {}

for seed in [0, 1, 2]:
    for cname, akey, use_m, nl in C_CTRLS:
        if (cname, str(seed)) in done_cmp:
            print(f"  [RESUME] Skip cartpole MPPI {cname} seed {seed}"); continue
        mdl = c_models[(akey, seed)].eval()
        gm = compute_cf_mask(mdl, c_gf12, c_gf12, n_loops=nl) if use_m else None
        torch.cuda.synchronize(); tc = time.time()
        f10_up, peak_cos, succs = [], [], []
        for idx, (x0, th0, cl, cg) in enumerate(c_tasks):
            c_reset(x0, th0)
            fr0, _ = render_composited(phys_c, cam_c, fg_c, val_bgs, cl, 0)
            fp = encode_12(fr0[None], pm_c, pp_c, sc_c); fc = fp.clone(); pst = {}
            cos_hist = [math.cos(phys_c.data.qpos[1])]
            cap = (seed == 0 and idx in (0, 1) and cname in ("std_dinowm_raw", "cf_6L_mppi"))
            cfr = []
            for t in range(C_PLAN_STEPS):
                if cap and t in (0, 7, 14, 21, 28):
                    im_c, _ = render_composited(phys_c, cam_c, fg_c, val_bgs, cl, t)
                    cfr.append((t, im_c.transpose(1, 2, 0), cos_hist[-1]))
                act = plan_mppi_generic(mdl, fp, fc, c_gf12[idx:idx+1], gm[idx:idx+1] if gm is not None else None, use_m, pst,
                                        horizon=12, term_weights=C_TW12, n_loops=nl, beta=0.55, init_std=0.80)
                c_step(act); cos_hist.append(math.cos(phys_c.data.qpos[1]))
                frn, _ = render_composited(phys_c, cam_c, fg_c, val_bgs, cl, t + 1)
                fp, fc = fc, encode_12(frn[None], pm_c, pp_c, sc_c)
            if cap:
                c_caps[(idx, cname)] = (cfr, c_gframes[idx].transpose(1, 2, 0))
            f10_up.append(float(np.mean([(1.0 + c) * 50.0 for c in cos_hist[-10:]])))
            peak_cos.append(float(max(cos_hist)))
            succs.append(100.0 if max(cos_hist) >= 0.85 else 0.0)
        torch.cuda.synchronize(); esec = round(time.time() - tc, 1)
        row = {"controller": cname, "arm": akey, "seed": seed, "mppi_eval_sec": esec,
               "final10_upright_pct": round(float(np.mean(f10_up)), 2),
               "peak_cos_theta": round(float(np.mean(peak_cos)), 4),
               "swingup_success_pct": round(float(np.mean(succs)), 2)}
        print(row); append_csv_row(c_mp_csv, row)

if c_caps:
    fig, axes = plt.subplots(4, 6, figsize=(18, 12))
    fig.suptitle("JEPA v19 Stage 2: Visual Cartpole Swing-Up Under Unseen Real Photos (Raw DINO-WM vs CF-Masked MPPI)", fontsize=13, fontweight="bold")
    ri = 0
    for tid in [0, 1]:
        for cn in ["std_dinowm_raw", "cf_6L_mppi"]:
            cfr, gr = c_caps[(tid, cn)]
            for ci, (ts_, rg, cv_) in enumerate(cfr):
                axes[ri, ci].imshow(rg); axes[ri, ci].set_title(f"{cn[:10]} t={ts_}\\n(cos={cv_:+.2f})" if ci == 0 else f"t={ts_} ({cv_:+.2f})", fontsize=8); axes[ri, ci].axis("off")
            axes[ri, 5].imshow(gr); axes[ri, 5].set_title("UPRIGHT GOAL\\n(diff photo)", fontsize=8, fontweight="bold"); axes[ri, 5].axis("off")
            ri += 1
    plt.tight_layout(); plt.savefig(os.path.join(C_DIR, "colab_v19_cartpole_strips.png"), dpi=130); plt.close(fig)

del c_models, sf_c, oracle_c, c_gf12, env_c; gc.collect(); torch.cuda.empty_cache()
print("STAGE 2 (cartpole-swingup) COMPLETE!")
"""),
        code_cell("""# Cell 5: STAGE 3 — `reacher-hard` 50-Goal High-Power Lock + 3D Weight-Tied Looping (`K=3` & `K=4` vs Frozen `v18` `6L`)
print("\\n================ STAGE 3: REACHER-HARD 50-GOAL LOCK & 3D LOOPING ================")
R_DIR = os.path.join(OUT_DIR, "reacher50")
env_r, cam_r, fg_r, gi_r = inspect_dm_domain("reacher", "hard")
phys_r = env_r.physics
R_TR, R_LEN, R_REP = 1000, 25, 2

def r_state():
    q0 = float(phys_r.data.qpos[0]); q1 = float(phys_r.data.qpos[1])
    tip = phys_r.named.data.geom_xpos["finger", :2]
    return np.array([math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1), float(tip[0]), float(tip[1])], dtype=np.float32)

def r_reset(q0, q1):
    with phys_r.reset_context():
        phys_r.data.qpos[0] = float(q0); phys_r.data.qpos[1] = float(q1); phys_r.data.qvel[:] = 0.0
    phys_r.forward(); return r_state()

def r_step(act2):
    for _ in range(R_REP):
        env_r.step(np.clip(act2, -1.0, 1.0))
    return r_state()

# Load frozen v18 6L checkpoints & EXACT shared v18 PCA-96 basis!
r_models_uni, r_models_cf = {}, {}
pm_r = pp_r = sc_r = None
for seed in [0, 1, 2]:
    ck_u = torch.load(os.path.join(V18_DIR, f"v18_mujoco_uniform_seed{seed}.pt"), map_location="cpu", weights_only=False)
    ck_c = torch.load(os.path.join(V18_DIR, f"v18_mujoco_cf_seed{seed}.pt"), map_location="cpu", weights_only=False)
    if pm_r is None:
        pm_r = ck_c["pm"].to(device=device, dtype=torch.float32)
        pp_r = ck_c["pp"].to(device=device, dtype=torch.float32)
        sc_r = float(ck_c["pca_scale"])
    mu = SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    mu.load_state_dict(ck_u["model_state"]); mu.eval(); r_models_uni[seed] = mu
    mc = SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    mc.load_state_dict(ck_c["model_state"]); mc.eval(); r_models_cf[seed] = mc
print(f"Loaded all 6 frozen v18 6L checkpoints (shared PCA scale={sc_r:.4f})")

# Train (or resume) ONLY the 3 new 3D looped_2L_x4 checkpoints using exact v18 training data!
need_loop_train = any(not os.path.exists(os.path.join(R_DIR, f"reacher_loop2Lx4_cf_w1_seed{s}.pt")) for s in [0, 1, 2])
r_models_lp = {}
if need_loop_train:
    rng_r = np.random.default_rng(202618)
    r_qpos = np.zeros((R_TR, R_LEN + 1, 2), dtype=np.float32)
    r_acts = np.zeros((R_TR, R_LEN, 2), dtype=np.float32)
    r_bgs = []
    for e in range(R_TR):
        r_reset(float(rng_r.uniform(-math.pi, math.pi)), float(rng_r.uniform(-2.35, 2.35)))
        r_qpos[e, 0] = phys_r.data.qpos[:2].copy()
        r_bgs.append(sample_bg_motion(rng_r, len(train_bgs)))
        burst = 0; ba = np.zeros(2, dtype=np.float32)
        for t in range(R_LEN):
            if burst <= 0:
                ba = rng_r.uniform(-1.0, 1.0, size=2).astype(np.float32); burst = int(rng_r.integers(2, 6))
            act = np.clip(ba + rng_r.normal(0.0, 0.18, size=2), -1.0, 1.0).astype(np.float32); burst -= 1
            r_acts[e, t] = act; r_step(act); r_qpos[e, t + 1] = phys_r.data.qpos[:2].copy()
    sf_r = torch.empty((R_TR, R_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), device=device, dtype=torch.float16)
    t_ex = time.time()
    with torch.no_grad():
        for e in range(0, R_TR, 4):
            bs = min(4, R_TR - e); ims = []
            for k in range(bs):
                ek = e + k; ek_ims = []
                for t in range(R_LEN + 1):
                    r_reset(r_qpos[ek, t, 0], r_qpos[ek, t, 1])
                    im_t, _ = render_composited(phys_r, cam_r, fg_r, train_bgs, r_bgs[ek], t); ek_ims.append(im_t)
                ims.append(np.stack(ek_ims))
            x336 = torch.from_numpy(np.concatenate(ims, axis=0)).to(device=device, dtype=amp_dtype)
            o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
            g24 = (((o24.float() - pm_r) @ pp_r) / sc_r).reshape(bs * (R_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
            sf_r[e:e+bs] = F.avg_pool2d(g24, 2, 2).reshape(bs, R_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half()
            if (e + bs) % 250 == 0 or (e + bs) == R_TR:
                print(f"  Reacher extracted {e+bs}/{R_TR} ({time.time()-t_ex:.1f}s)")
    r_ac_tr = torch.from_numpy(r_acts).to(device=device, dtype=torch.float32)
    for seed in [0, 1, 2]:
        cp = os.path.join(R_DIR, f"reacher_loop2Lx4_cf_w1_seed{seed}.pt")
        ml, _ = train_or_load_wm(cp, True, 2, seed, sf_r, r_ac_tr, R_LEN, pm_r, pp_r, sc_r, use_cf=True, cf_alpha=8.0)
        r_models_lp[seed] = ml
    del sf_r, r_ac_tr; gc.collect(); torch.cuda.empty_cache()
else:
    for seed in [0, 1, 2]:
        cp = os.path.join(R_DIR, f"reacher_loop2Lx4_cf_w1_seed{seed}.pt")
        ml, _ = train_or_load_wm(cp, True, 2, seed, None, None, R_LEN, pm_r, pp_r, sc_r)
        r_models_lp[seed] = ml

# 50-Goal High-Power Evaluation Suite (mismatched unseen val photos, exact v18 H=10 terminal MPPI)
R_TW10 = [0.0, 0.0, 0.0, 0.0, 0.20, 0.40, 0.70, 1.10, 1.70, 3.50]
R_PLAN_STEPS = 20
rg_rng = np.random.default_rng(20261950)
r_tasks, r_gframes = [], []
while len(r_tasks) < 50:
    st0 = r_reset(float(rg_rng.uniform(-math.pi, math.pi)), float(rg_rng.uniform(-2.2, 2.2)))
    qi = phys_r.data.qpos[:2].copy(); td = rg_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
    for _ in range(12):
        stg = r_step(np.clip(td + rg_rng.normal(0.0, 0.20, size=2), -1.0, 1.0))
    qg = phys_r.data.qpos[:2].copy()
    if float(np.linalg.norm(st0[4:6] - stg[4:6])) >= 0.14:
        cl = sample_bg_motion(rg_rng, len(val_bgs)); cg = sample_bg_motion(rg_rng, len(val_bgs))
        while cg["bg_idx"] == cl["bg_idx"]:
            cg["bg_idx"] = int(rg_rng.integers(0, len(val_bgs)))
        r_tasks.append((qi, qg, stg, cl, cg))
        r_reset(qg[0], qg[1]); ig, _ = render_composited(phys_r, cam_r, fg_r, val_bgs, cg, 0); r_gframes.append(ig)
r_gframes = np.stack(r_gframes)
r_gf12 = encode_12(r_gframes, pm_r, pp_r, sc_r)

R_CTRLS = [
    ("std_dinowm_raw",   r_models_uni, False, None),
    ("cf_6L_mppi",       r_models_cf,  True,  None),
    ("cf_loop2Lx4_mppi", r_models_lp,  True,  4),
    ("cf_loop2Lx3_mppi", r_models_lp,  True,  3),
]
r_mp_csv = os.path.join(R_DIR, "colab_v19_reacher50_mppi.csv")
done_rmp = load_done_keys(r_mp_csv, ["controller", "seed"])

for seed in [0, 1, 2]:
    for cname, mdict, use_m, nl in R_CTRLS:
        if (cname, str(seed)) in done_rmp:
            print(f"  [RESUME] Skip reacher50 MPPI {cname} seed {seed}"); continue
        mdl = mdict[seed].eval()
        gm = compute_cf_mask(mdl, r_gf12, r_gf12, n_loops=nl) if use_m else None
        torch.cuda.synchronize(); tc = time.time()
        itd, ftd, mtd, fje = [], [], [], []
        for idx, (qi, qg, stg, cl, cg) in enumerate(r_tasks):
            st = r_reset(qi[0], qi[1]); d0 = float(np.linalg.norm(st[4:6] - stg[4:6]))
            itd.append(d0); hd = [d0]
            fr0, _ = render_composited(phys_r, cam_r, fg_r, val_bgs, cl, 0)
            fp = encode_12(fr0[None], pm_r, pp_r, sc_r); fc = fp.clone(); pst = {}
            for t in range(R_PLAN_STEPS):
                act = plan_mppi_generic(mdl, fp, fc, r_gf12[idx:idx+1], gm[idx:idx+1] if gm is not None else None, use_m, pst,
                                        horizon=10, term_weights=R_TW10, n_loops=nl)
                st = r_step(act); hd.append(float(np.linalg.norm(st[4:6] - stg[4:6])))
                frn, _ = render_composited(phys_r, cam_r, fg_r, val_bgs, cl, t + 1)
                fp, fc = fc, encode_12(frn[None], pm_r, pp_r, sc_r)
            ftd.append(hd[-1]); mtd.append(min(hd))
            e0 = abs(math.degrees(math.atan2(math.sin(phys_r.data.qpos[0] - qg[0]), math.cos(phys_r.data.qpos[0] - qg[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys_r.data.qpos[1] - qg[1]), math.cos(phys_r.data.qpos[1] - qg[1]))))
            fje.append(0.5 * (e0 + e1))
        torch.cuda.synchronize(); esec = round(time.time() - tc, 1)
        mi, mf = float(np.mean(itd) * 100.0), float(np.mean(ftd) * 100.0)
        row = {"controller": cname, "params_M": count_params_m(mdl), "n_loops": nl if nl else 1, "seed": seed,
               "n_goals": 50, "mppi_eval_sec": esec, "init_tip_dist_cm": round(mi, 2),
               "final_tip_dist_cm": round(mf, 2), "min_tip_dist_cm": round(float(np.mean(mtd) * 100.0), 2),
               "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
               "final_joint_err_deg": round(float(np.mean(fje)), 2)}
        print(row); append_csv_row(r_mp_csv, row)

print("STAGE 3 (reacher-hard 50-goal lock + 3D looping) COMPLETE!")
"""),
        code_cell("""# Cell 6: Grand 9-Panel v19 Multi-Domain 3D Dashboard + Strict Pre-Registered Gate Verdicts (F1-F3, C1-C3, R1-R2)
df_fol = pd.read_csv(os.path.join(OUT_DIR, "finger", "colab_v19_finger_openloop.csv"))
df_fhc = pd.read_csv(os.path.join(OUT_DIR, "finger", "colab_v19_finger_horizon.csv"))
df_fmp = pd.read_csv(os.path.join(OUT_DIR, "finger", "colab_v19_finger_mppi.csv"))
df_col = pd.read_csv(os.path.join(OUT_DIR, "cartpole", "colab_v19_cartpole_openloop.csv"))
df_chc = pd.read_csv(os.path.join(OUT_DIR, "cartpole", "colab_v19_cartpole_horizon.csv"))
df_cmp = pd.read_csv(os.path.join(OUT_DIR, "cartpole", "colab_v19_cartpole_mppi.csv"))
df_rmp = pd.read_csv(os.path.join(OUT_DIR, "reacher50", "colab_v19_reacher50_mppi.csv"))

fig, axes = plt.subplots(3, 3, figsize=(19.5, 14.5))
fig.suptitle("JEPA v19 Overnight Multi-Domain 3D MuJoCo Suite (Unseen Panning Real Photos, Zero Goal Leakage, 3 Seeds)", fontsize=14.2, fontweight="bold")

# Row 1: finger-turn_hard
fha = df_fhc.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()
for arm, col in zip(["finger_6L_uniform", "finger_6L_cf_w1", "finger_loop2Lx4_cf_w1"], ["#64748b", "#e76f51", "#2a9d8f"]):
    s = fha[fha["arm"] == arm]; axes[0, 0].plot(s["h"], s["spinner_mae_rot"], marker="o", linewidth=2.1, color=col, label=arm)
s0 = fha[fha["arm"] == "finger_6L_uniform"]
axes[0, 0].plot(s0["h"], s0["copy_spinner_mae_rot"], "--", color="#111827", label="static_copy")
axes[0, 0].set_title("Finger: Spinner Rot MAE deg (↓)"); axes[0, 0].legend(fontsize=7.5); axes[0, 0].grid(True, linestyle="--", alpha=0.35)

df_fol.groupby("arm")[["finger_mask", "spinner_mask", "bg_mask"]].mean().plot(kind="bar", ax=axes[0, 1], color=["#264653", "#e76f51", "#94a3b8"], edgecolor="#111827")
axes[0, 1].set_title("Finger: 3-Way M(F) Mask (Unactuated Spinner!)"); axes[0, 1].tick_params(axis="x", rotation=15, labelsize=8); axes[0, 1].grid(axis="y", linestyle="--", alpha=0.35)

df_fmp.groupby("controller")["spinner_err_reduction_pct"].mean().reindex(["std_dinowm_raw", "uniform_cf_mppi", "cf_6L_mppi", "cf_loop2Lx4_mppi"]).plot(
    kind="bar", ax=axes[0, 2], color=["#94a3b8", "#2a9d8f", "#e76f51", "#264653"], edgecolor="#111827")
axes[0, 2].set_title("Finger H=12 MPPI: Spinner Err Red % (↑)"); axes[0, 2].tick_params(axis="x", rotation=15, labelsize=8); axes[0, 2].grid(axis="y", linestyle="--", alpha=0.35)

# Row 2: cartpole-swingup
cha = df_chc.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()
for arm, col in zip(["cartpole_6L_uniform", "cartpole_6L_cf_w1", "cartpole_loop2Lx4_cf_w1"], ["#64748b", "#e76f51", "#2a9d8f"]):
    s = cha[cha["arm"] == arm]; axes[1, 0].plot(s["h"], s["pole_r2"], marker="o", linewidth=2.1, color=col, label=arm)
sc0 = cha[cha["arm"] == "cartpole_6L_uniform"]
axes[1, 0].plot(sc0["h"], sc0["copy_pole_r2"], "--", color="#111827", label="static_copy")
axes[1, 0].set_title("Cartpole: Open-Loop Pole R² (↑)"); axes[1, 0].legend(fontsize=7.5); axes[1, 0].grid(True, linestyle="--", alpha=0.35)

df_col.groupby("arm")["bg_to_ctrl_ratio"].mean().plot(kind="bar", ax=axes[1, 1], color=["#64748b", "#e76f51", "#2a9d8f"], edgecolor="#111827")
axes[1, 1].axhline(0.15, color="#dc2626", linestyle="--", label="gate<=0.15")
axes[1, 1].set_title("Cartpole: Real-Photo BG/Ctrl Ratio (↓)"); axes[1, 1].tick_params(axis="x", rotation=15, labelsize=8); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)

df_cmp.groupby("controller")[["final10_upright_pct", "swingup_success_pct"]].mean().reindex(["std_dinowm_raw", "cf_6L_mppi", "cf_loop2Lx4_mppi"]).plot(
    kind="bar", ax=axes[1, 2], color=["#2a9d8f", "#e76f51"], edgecolor="#111827")
axes[1, 2].axhline(65.0, color="#dc2626", linestyle="--", label="C3>=65%")
axes[1, 2].set_title("Cartpole H=12 Visual Swing-Up % (↑)"); axes[1, 2].tick_params(axis="x", rotation=15, labelsize=8); axes[1, 2].legend(fontsize=7.5); axes[1, 2].grid(axis="y", linestyle="--", alpha=0.35)

# Row 3: reacher-hard 50-goal lock + 3D looping
rord = ["std_dinowm_raw", "cf_6L_mppi", "cf_loop2Lx4_mppi", "cf_loop2Lx3_mppi"]
rm = df_rmp.groupby("controller").mean(numeric_only=True).reindex(rord)
rs = df_rmp.groupby("controller").std(numeric_only=True).reindex(rord)
axes[2, 0].bar(rord, rm["tip_dist_reduction_pct"], yerr=rs["tip_dist_reduction_pct"], capsize=4, color=["#94a3b8", "#e76f51", "#264653", "#2a9d8f"], edgecolor="#111827")
axes[2, 0].axhline(65.0, color="#dc2626", linestyle="--", label="R1>=65%")
axes[2, 0].set_title("Reacher-50: Tip Dist Red % ± SD (↑)"); axes[2, 0].tick_params(axis="x", rotation=15, labelsize=8); axes[2, 0].legend(fontsize=8); axes[2, 0].grid(axis="y", linestyle="--", alpha=0.35)

axes[2, 1].bar(rord, rm["final_joint_err_deg"], color=["#94a3b8", "#e76f51", "#264653", "#2a9d8f"], edgecolor="#111827")
axes[2, 1].set_title("Reacher-50: Final Joint Err deg (↓)"); axes[2, 1].tick_params(axis="x", rotation=15, labelsize=8); axes[2, 1].grid(axis="y", linestyle="--", alpha=0.35)

axes[2, 2].bar(rord, rm["mppi_eval_sec"], color=["#94a3b8", "#e76f51", "#264653", "#2a9d8f"], edgecolor="#111827")
axes[2, 2].set_title("Reacher-50: MPPI Eval Time sec (50 goals, ↓)"); axes[2, 2].tick_params(axis="x", rotation=15, labelsize=8); axes[2, 2].grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "colab_v19_dashboard.png"), dpi=150); plt.show()

# Print strict gate audit
f_cf = df_fol[df_fol["arm"] == "finger_6L_cf_w1"]
f_raw_red = float(df_fmp[df_fmp["controller"] == "std_dinowm_raw"]["spinner_err_reduction_pct"].mean())
f_cf_red = float(df_fmp[df_fmp["controller"] == "cf_6L_mppi"]["spinner_err_reduction_pct"].mean())
c_cf = df_col[df_col["arm"] == "cartpole_6L_cf_w1"]
c_raw_up = float(df_cmp[df_cmp["controller"] == "std_dinowm_raw"]["final10_upright_pct"].mean())
c_cf_up = float(df_cmp[df_cmp["controller"] == "cf_6L_mppi"]["final10_upright_pct"].mean())
r_raw = float(rm.loc["std_dinowm_raw", "tip_dist_reduction_pct"])
r_6l = float(rm.loc["cf_6L_mppi", "tip_dist_reduction_pct"])
r_l4 = float(rm.loc["cf_loop2Lx4_mppi", "tip_dist_reduction_pct"])
r_l3 = float(rm.loc["cf_loop2Lx3_mppi", "tip_dist_reduction_pct"])

print("\\n================ PRE-REGISTERED v19 GATE AUDIT ================")
print(f"F1 (Finger BG/Ctrl <= 0.15):      {f_cf['bg_to_ctrl_ratio'].mean():.4f} (spinner/bg={f_cf['spinner_to_bg_ratio'].mean():.1f}x) -> {'PASS' if f_cf['bg_to_ctrl_ratio'].mean() <= 0.15 else 'FAIL'}")
print(f"F2 (Finger Rot MAE<copy & r>=.65): {f_cf['spinner_mae_rot_h5'].mean():.2f}° vs copy {f_cf['copy_mae_rot_h5'].mean():.2f}°, corr={f_cf['spinner_dth_corr_h5'].mean():.3f} -> {'PASS' if (f_cf['spinner_mae_rot_h5'].mean() < f_cf['copy_mae_rot_h5'].mean() and f_cf['spinner_dth_corr_h5'].mean() >= 0.65) else 'FAIL'}")
print(f"F3 (Finger MPPI >= raw+15 pts):   {f_cf_red:.2f}% vs raw {f_raw_red:.2f}% ({f_cf_red-f_raw_red:+.2f} pts) -> {'PASS' if f_cf_red >= f_raw_red + 15.0 else 'FAIL'}")
print(f"C1 (Cartpole BG/Ctrl <= 0.15):    {c_cf['bg_to_ctrl_ratio'].mean():.4f} -> {'PASS' if c_cf['bg_to_ctrl_ratio'].mean() <= 0.15 else 'FAIL'}")
print(f"C2 (Cartpole Pole R2 h=5 >= .85): {c_cf['pole_r2_h5'].mean():.4f} (copy {c_cf['copy_pole_r2_h5'].mean():.4f}) -> {'PASS' if c_cf['pole_r2_h5'].mean() >= 0.85 else 'FAIL'}")
print(f"C3 (Cartpole Up >=65% & +20 raw): {c_cf_up:.2f}% vs raw {c_raw_up:.2f}% ({c_cf_up-c_raw_up:+.2f} pts) -> {'PASS' if (c_cf_up >= 65.0 and c_cf_up >= c_raw_up + 20.0) else 'FAIL'}")
print(f"R1 (Reacher50 >=65% & +25 raw):   {r_6l:.2f}% vs raw {r_raw:.2f}% ({r_6l-r_raw:+.2f} pts) -> {'PASS' if (r_6l >= 65.0 and r_6l >= r_raw + 25.0) else 'FAIL'}")
print(f"R2 (3D Loop within 3 pts of 6L):  K=4 {r_l4:.2f}% / K=3 {r_l3:.2f}% vs 6L {r_6l:.2f}% -> {'PASS' if max(r_l4, r_l3) >= r_6l - 3.0 else 'FAIL'}")
"""),
        code_cell("""# Cell 7: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v19 Multi-Domain 3D MuJoCo artifacts saved to Drive (results_v19/). Disconnecting runtime...")
    time.sleep(5)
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
    out = "notebooks/v19_colab_overnight_3d_mujoco_suite.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
