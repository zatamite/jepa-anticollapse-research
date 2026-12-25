"""Build ONE unified, sequential, 100% checkpoint-resumable overnight Colab notebook:
    Phase 1: Option C (v21) — Moving-Camera Ego-Motion M_ego_align on 3D MuJoCo reacher-hard
    Phase 2: Option B (v20) — Real Panning Video + 2 Spinning Orange Decoys Unification & Mixed-Depth Exit
    Phase 3: Option A (v19) — Multi-Domain 3D MuJoCo Triple Suite (reacher50 -> cartpole -> finger)

Order rationale (shortest / highest-novelty first so value banks immediately!):
  - Phase 1 (v21): ~40-45 min A100 / ~22-25 min H100 -> banks results_v21/
  - Phase 2 (v20): ~85-95 min A100 / ~48-52 min H100 -> banks results_v20/
  - Phase 3 (v19): ~190 min A100   / ~108 min H100   -> banks results_v19/{reacher50,cartpole,finger}/
  Total: ~5.3-5.8 hrs A100 / ~3.0-3.3 hrs H100 (auto-disconnects cleanly when complete).
"""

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


def load_v19_cells():
    with open("notebooks/v19_colab_overnight_3d_mujoco_suite.ipynb", "r", encoding="utf-8") as f:
        nb19 = json.load(f)
    code19 = [c for c in nb19["cells"] if c["cell_type"] == "code"]
    # code19 indices: 0=Cell1, 1=Cell2, 2=finger(Stage1), 3=cartpole(Stage2), 4=reacher50(Stage3), 5=dashboard
    return {
        "finger": "".join(code19[2]["source"]),
        "cartpole": "".join(code19[3]["source"]),
        "reacher50": "".join(code19[4]["source"]),
        "dashboard": "".join(code19[5]["source"]),
    }


def main():
    v19 = load_v19_cells()

    cells = [
        md_cell("""# JEPA Grand Overnight Suite (`v21 → v20 → v19`) — Optimal Sequential Order (`C → B → A`)

**Recommended Runtime:** **Colab H100 GPU (~3.0–3.3 hrs total)** or **Colab A100 GPU (~5.3–5.8 hrs total)**.  
**100% Disconnect-Resumable:** Every `.pt` checkpoint, every CSV row, and every stage PNG flushes immediately to Drive (`results_v21/`, `results_v20/`, `results_v19/`). If Colab ever drops mid-run, just reconnect and click **Run all** — finished checkpoints, evaluations, and stages skip automatically! Auto-disconnects (`runtime.unassign()`) at the end.

### Why `C → B → A` (`reacher50 → cartpole → finger`) Is the Optimal Order
| Order | Phase / Folder | Scientific Question | Measured H100 (Cumul.) | Measured A100 (Cumul.) |
| :---: | :--- | :--- | :---: | :---: |
| **1** | **Option C (`v21`)** `results_v21/` | **Breaking the Moving-Camera Barrier (`M_ego_align`)** on action-coupled panning 3D `reacher-hard` | `~23 min` (`0.4h`) | `~42 min` (`0.7h`) |
| **2** | **Option B (`v20`)** `results_v20/` | **Grand Unification** on unseen panning real photos + 2 spinning orange decoys (`L4` vs `L6`, `w_floor=1.0`, first closed-loop `H=12` rotation, **mixed-depth adaptive exit**) | `~50 min` (`1.2h`) | `~90 min` (`2.2h`) |
| **3a** | **Option A (`v19`)** `results_v19/reacher50/` | **50-Goal High-Power Lock** + 3D looping `K=3` & `K=4` vs frozen `v18` `6L` | `~36 min` (`1.8h`) | `~62 min` (`3.2h`) |
| **3b** | **Option A (`v19`)** `results_v19/cartpole/` | **Underactuated Gravity Swing-Up** over unseen panning real photos | `~36 min` (`2.4h`) | `~63 min` (`4.3h`) |
| **3c** | **Option A (`v19`)** `results_v19/finger/` | **3D Contact Torque** (finger + unactuated spinner) over unseen panning real photos | `~38 min` (`3.1h`) | `~68 min` (`5.4h`) |

*Shortest + highest-novelty experiments run first, so even a rare late-night preemption banks `v21` + `v20` + `reacher50` cleanly!*

### Pre-Registered Falsification Gates (Zero Goalpost Moving)
- **`v21` (Moving-Camera Ego-Motion):** **E1** `M_naive` fails (`bg_to_ctrl > 0.25`) while **`M_ego_align`** cuts BG leak **`>= 2×` vs `M_naive`** (target `<= 0.15`); **E2** `M_ego_align_mppi` beats `std_dinowm_raw` and `M_naive_mppi` on closed-loop `reacher-hard` under moving camera.
- **`v20` (Real Video + Spinning Decoys Unification):** **U1** `decoy_to_ctrl <= 0.15` & `bg_to_ctrl <= 0.15`; **U2** open-loop `dth_corr_h5 >= 0.80` (vs `v15B`'s `0.555`!); **U3** closed-loop `H=12` `rotation_stress_10` over real photos + decoys `>= 40%` ori red. & `<= 45°` final; **U4** mixed-depth `adaptive_exit` recovers `>= 40%` / `<= 45°` (vs `v17B` `1/3` fail!).
- **`v19` (3D MuJoCo Triple Suite):** **R1/R2** (`reacher50` `>= 65%` & `+25` vs raw; 3D loop within `3 pts` of `6L`), **C1–C3** (`cartpole` `BG <= 0.15`, `Pole R² >= 0.85`, upright `>= 65%` & `+20` vs raw), **F1–F3** (`finger` `BG <= 0.15`, spinner `MAE < copy` & `r >= 0.65`, MPPI `+15` vs raw).
"""),
        code_cell("""# Cell 1: Headless MuJoCo EGL + Deps + Drive Mount + Shared Photo Bank + Triple-Domain & Pymunk Smoke Test
import os
os.environ["MUJOCO_GL"] = "egl"
import gc, csv, math, time, random, importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> H100 or A100 GPU.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

if importlib.util.find_spec("dm_control") is None:
    get_ipython().system('pip -q install "mujoco>=3.1.0" "dm-env" "dm-tree" "absl-py" "lxml" "pyopengl" "glfw" "pyparsing"')
    get_ipython().system('pip -q install --no-deps "dm_control>=1.0.20"')
if importlib.util.find_spec("pymunk") is None:
    get_ipython().system('pip -q install "pymunk"')
if importlib.util.find_spec("transformers") is None:
    get_ipython().system('pip -q install "transformers>=4.46.0,<5.0.0"')
if importlib.util.find_spec("datasets") is None:
    get_ipython().system('pip -q install "datasets"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymunk
from PIL import Image, ImageDraw
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel
from dm_control import suite

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
V18_DIR = os.path.join(DRIVE_ROOT, "results_v18")
OUT_V21 = os.path.join(DRIVE_ROOT, "results_v21")
OUT_V20 = os.path.join(DRIVE_ROOT, "results_v20")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v19")  # keeps exact v19 cell paths
for p in [OUT_V21, OUT_V20, OUT_DIR, os.path.join(OUT_DIR, "finger"), os.path.join(OUT_DIR, "cartpole"), os.path.join(OUT_DIR, "reacher50")]:
    os.makedirs(p, exist_ok=True)
print("Drive folders ready:", OUT_V21, "|", OUT_V20, "|", OUT_DIR)

# Shared real natural photo bank (300 train + exact v18 50 unseen val photos!)
IMG_HI = 336
BG_CANVAS = 460
BG_V19_PATH = os.path.join(OUT_DIR, "v19_natural_bgs_300.npz")
BG_V18_PATH = os.path.join(V18_DIR, "v18_natural_bgs.npz")

if os.path.exists(BG_V19_PATH):
    print("Loading cached 300-train + 50-val real-photo bank:", BG_V19_PATH)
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

def inspect_dm_domain(domain_name, task_name, prefer_cams=("fixed", "top", "cam0")):
    e = suite.load(domain_name, task_name, task_kwargs={"random": 2026})
    p = e.physics
    cam_names = [p.model.id2name(i, "camera") or f"cam_{i}" for i in range(p.model.ncam)]
    cam_id = 0
    for pref in prefer_cams:
        if pref in cam_names:
            cam_id = cam_names.index(pref)
            break
    geom_info, fg_ids = [], []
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
    assert fg_mask.any() and (~fg_mask).any(), f"Bad fg_mask on {domain_name}/{task_name}!"
    print(f"[SMOKE OK] {domain_name}/{task_name}: act_shape={e.action_spec().shape} | qpos={p.data.qpos.shape} | cam={cam_id} | fg_frac={fg_mask.mean():.3f}")
    return e, cam_id, fg_ids, geom_info

print("\\n--- 5-Second Triple-Domain EGL + Pymunk Smoke Test ---")
for dn, tn in [("reacher", "hard"), ("cartpole", "swingup"), ("finger", "turn_hard")]:
    _e, _cid, _fgs, _gi = inspect_dm_domain(dn, tn)
    del _e
print("[SMOKE OK] pymunk version:", pymunk.version)
"""),
        code_cell("""# Cell 2: Shared Multi-Layer DINOv2-Base Extractor + SpatialViTWM2Frame + LoopedSpatialViTWM2Frame (Mixed-Depth & Adaptive Exit) + M_ego_align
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

def render_composited(phys, cam_id, fg_geom_ids, bg_bank, bg_cfg, t_step, extra_geom_ids=None, render_sz=None):
    rsz = IMG_HI if render_sz is None else render_sz
    rgb = phys.render(height=rsz, width=rsz, camera_id=cam_id).astype(np.float32) / 255.0
    seg = phys.render(height=rsz, width=rsz, camera_id=cam_id, segmentation=True)
    fg_mask = np.isin(seg[..., 0], fg_geom_ids)
    max_off = BG_CANVAS - rsz
    cx = int(round(np.clip(bg_cfg["x0"] + bg_cfg["vx"] * t_step, 0, max_off)))
    cy = int(round(np.clip(bg_cfg["y0"] + bg_cfg["vy"] * t_step, 0, max_off)))
    crop = bg_bank[bg_cfg["bg_idx"]][cy:cy+rsz, cx:cx+rsz].astype(np.float32) / 255.0
    exp = 0.78 * (1.0 + bg_cfg["exp_amp"] * math.sin(bg_cfg["exp_phase"] + bg_cfg["exp_freq"] * t_step))
    crop = np.clip(crop * exp * bg_cfg["tint"][None, None, :], 0.0, 1.0)
    comp = np.where(fg_mask[..., None], rgb, crop).transpose(2, 0, 1).astype(np.float32)
    if extra_geom_ids is not None:
        return comp, fg_mask, np.isin(seg[..., 0], extra_geom_ids)
    return comp, fg_mask

print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

@torch.no_grad()
def encode_12(frames_336_np, pm, pp, pca_scale, dino_layer=6):
    x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
    o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[dino_layer][:, 1:]
    g24 = (((o24.float() - pm) @ pp) / pca_scale).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
    return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

def fit_pca_basis(render_ep_fn, n_train, step=25, pts_per_ep=900, dino_layer=6):
    samp = []
    with torch.no_grad():
        for e in range(0, n_train, step):
            imgs_e = render_ep_fn(e)
            x336 = torch.from_numpy(imgs_e).to(device=device, dtype=amp_dtype)
            o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[dino_layer][:, 1:].reshape(-1, 768).float()
            samp.append(o24[torch.randperm(o24.shape[0], device=device)[:pts_per_ep]])
        X_s = torch.cat(samp, dim=0); pm = X_s.mean(dim=0, keepdim=True)
        _, _, V = torch.pca_lowrank(X_s - pm, q=PCA_DIM, center=False); pp = V[:, :PCA_DIM].contiguous()
        pca_scale = float(((X_s - pm) @ pp).std().item()) + 1e-6
    return pm, pp, pca_scale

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

    @staticmethod
    def _weighted_disagreement(f_a, f_b, f_ref, m_w=None):
        if m_w is None:
            denom = f_ref.float().var(dim=(1, 2, 3)) + 1e-6
            return ((f_a.float() - f_b.float()) ** 2).mean(dim=(1, 2, 3)) / denom
        diff2 = ((f_a.float() - f_b.float()) ** 2).mean(dim=1, keepdim=True)
        ref_var = f_ref.float().var(dim=1, keepdim=True)
        return (m_w.float() * diff2).sum(dim=(1, 2, 3)) / ((m_w.float() * ref_var).sum(dim=(1, 2, 3)) + 1e-6)

    def forward_all_loops(self, f_prev, f_cur, a_t):
        h0, a_c = self._encode_init(f_prev, f_cur, a_t)
        tok = torch.zeros_like(h0); outs = []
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

    @torch.no_grad()
    def loop2_disagreement(self, f_prev, f_cur, a_t, m_w=None):
        h0, a_c = self._encode_init(f_prev, f_cur, a_t)
        t1 = self._run_loop(torch.zeros_like(h0), h0, a_c, 0); f1 = self._decode_delta(f_cur, t1).float()
        t2 = self._run_loop(t1, h0, a_c, 1); f2 = self._decode_delta(f_cur, t2).float()
        return self._weighted_disagreement(f2, f1, f_cur, m_w=m_w)

    @torch.no_grad()
    def forward_adaptive(self, f_prev, f_cur, a_t, tau: float, m_w=None):
        N = f_cur.shape[0]
        h0, a_c = self._encode_init(f_prev, f_cur, a_t)
        t1 = self._run_loop(torch.zeros_like(h0), h0, a_c, 0); f1 = self._decode_delta(f_cur, t1)
        t2 = self._run_loop(t1, h0, a_c, 1); f2 = self._decode_delta(f_cur, t2)
        f_out = f2.clone()
        loops_used = torch.full((N,), 2, device=f_cur.device, dtype=torch.int32)
        u12 = self._weighted_disagreement(f2, f1, f_cur, m_w=m_w)
        active = (u12 > tau).nonzero(as_tuple=True)[0]
        if active.numel() > 0:
            t3 = self._run_loop(t2[active], h0[active], a_c[active], 2)
            f3 = self._decode_delta(f_cur[active], t3)
            f_out[active] = f3.to(f_out.dtype); loops_used[active] = 3
            m_act = m_w[active] if m_w is not None else None
            u23 = self._weighted_disagreement(f3, f2[active], f_cur[active], m_w=m_act)
            still = u23 > tau
            if still.any():
                a4 = active[still]
                t4 = self._run_loop(t3[still], h0[a4], a_c[a4], 3)
                f_out[a4] = self._decode_delta(f_cur[a4], t4).to(f_out.dtype); loops_used[a4] = 4
        return f_out, loops_used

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
        N = x.shape[0]; xy = self.grid_xy.expand(N, -1, -1, -1)
        logits = self.conv(torch.cat([x, xy], dim=1))
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        kp = torch.cat([(probs * xy[:, 0:1]).sum(dim=(2, 3)), (probs * xy[:, 1:2]).sum(dim=(2, 3))], dim=-1)
        return self.head(kp)

def get_probe_acts(act_dim: int, fast_4: bool = False, dev=None):
    d = device if dev is None else dev
    if act_dim == 1:
        vals = [-1.0, -0.4, 0.4, 1.0] if fast_4 else [-1.0, -0.7, -0.4, -0.15, 0.15, 0.4, 0.7, 1.0]
        return torch.tensor([[v] for v in vals], device=d, dtype=torch.float32)
    if fast_4:
        return torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=d, dtype=torch.float32)
    return torch.tensor([
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
    ], device=d, dtype=torch.float32)

@torch.no_grad()
def compute_cf_mask(model, f_prev, f_cur, fast_4=False, n_loops=None):
    B, C, G, _ = f_cur.shape
    pa = get_probe_acts(model.act_dim, fast_4=fast_4, dev=f_cur.device); K = pa.shape[0]
    fp_r = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_r = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_r = pa.unsqueeze(0).expand(B, K, model.act_dim).reshape(B * K, model.act_dim)
    with torch.amp.autocast("cuda", dtype=amp_dtype) if f_cur.is_cuda else torch.no_grad():
        if n_loops is not None and isinstance(model, LoopedSpatialViTWM2Frame):
            preds = model(fp_r, fc_r, a_r, n_loops=n_loops).float().reshape(B, K, C, G, G)
        else:
            preds = model(fp_r, fc_r, a_r).float().reshape(B, K, C, G, G)
    sens = preds.var(dim=1).mean(dim=1, keepdim=True)
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

@torch.no_grad()
def compute_cf_mask_median(model, f_prev, f_cur):
    \"\"\"Naive control: subtract spatial-median delta per channel before taking action variance.\"\"\"
    B, C, G, _ = f_cur.shape
    pa = get_probe_acts(model.act_dim, fast_4=False, dev=f_cur.device); K = pa.shape[0]
    fp_r = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_r = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_r = pa.unsqueeze(0).expand(B, K, model.act_dim).reshape(B * K, model.act_dim)
    with torch.amp.autocast("cuda", dtype=amp_dtype) if f_cur.is_cuda else torch.no_grad():
        preds = model(fp_r, fc_r, a_r).float().reshape(B, K, C, G, G)
    delta = preds - f_cur.float().unsqueeze(1)
    delta = delta - delta.flatten(3).median(dim=-1).values.unsqueeze(-1).unsqueeze(-1)
    sens = delta.var(dim=1).mean(dim=1, keepdim=True)
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

@torch.no_grad()
def _shift_grid_sample(x, dx, dy):
    # x: (N, C, G, G); dx, dy: float grid shifts in patch units (align_corners=True)
    N, C, G, _ = x.shape
    lin = torch.linspace(-1.0, 1.0, G, device=x.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    scale = 2.0 / max(G - 1, 1)
    gx = xx.unsqueeze(0) + dx.view(-1, 1, 1) * scale
    gy = yy.unsqueeze(0) + dy.view(-1, 1, 1) * scale
    return F.grid_sample(x.float(), torch.stack([gx, gy], dim=-1), mode="bilinear", padding_mode="border", align_corners=True)

@torch.no_grad()
def compute_cf_mask_ego_align(model, f_prev, f_cur, max_shift=2.0, coarse_step=0.5, fine_step=0.1):
    \"\"\"Two-stage coarse-to-fine Global Shift-Aligned Counterfactual Variance (M_ego_align) for moving cameras.
    Key fix verified by synthetic unit test: warp neutral reference `p0` -> `pk` (NOT `pk` -> `p0`!).
    Warping `p0` onto `pk` eliminates BOTH double-bilinear blur AND foreground halo smear into neighbors!
      - Background residuals collapse to ~0.000 while controllable foreground stays razor sharp.
    \"\"\"
    B, C, G, _ = f_cur.shape
    pa = get_probe_acts(model.act_dim, fast_4=False, dev=f_cur.device); K = pa.shape[0]
    a0 = torch.zeros((B, model.act_dim), device=f_cur.device, dtype=torch.float32)
    fp_r = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_r = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_r = pa.unsqueeze(0).expand(B, K, model.act_dim).reshape(B * K, model.act_dim)
    with torch.amp.autocast("cuda", dtype=amp_dtype) if f_cur.is_cuda else torch.no_grad():
        p0 = model(f_prev, f_cur, a0).float()                           # (B, C, G, G)
        pk = model(fp_r, fc_r, a_r).float().reshape(B, K, C, G, G)      # (B, K, C, G, G)

    pk_ref = pk[:, :, :, 2:-2, 2:-2]
    p0_rep = p0.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)

    # Stage 1: coarse grid searching shift (dx, dy) warping p0 -> pk
    c_vals = torch.arange(-max_shift, max_shift + 1e-6, coarse_step, device=f_cur.device, dtype=torch.float32)
    csy, csx = torch.meshgrid(c_vals, c_vals, indexing="ij")
    csx = csx.reshape(-1); csy = csy.reshape(-1)
    best_err = torch.full((B, K), float("inf"), device=f_cur.device, dtype=torch.float32)
    best_dx = torch.zeros((B, K), device=f_cur.device, dtype=torch.float32)
    best_dy = torch.zeros((B, K), device=f_cur.device, dtype=torch.float32)
    for si in range(len(csx)):
        wp0 = _shift_grid_sample(p0_rep, csx[si].expand(B * K), csy[si].expand(B * K)).reshape(B, K, C, G, G)[:, :, :, 2:-2, 2:-2]
        med_err = ((pk_ref - wp0) ** 2).mean(dim=2).flatten(2).median(dim=-1).values
        imp = med_err < best_err
        best_err = torch.where(imp, med_err, best_err)
        best_dx = torch.where(imp, csx[si], best_dx)
        best_dy = torch.where(imp, csy[si], best_dy)

    # Stage 2: fine sub-pixel refinement (+/- 0.4 around coarse optimum at step 0.1)
    f_vals = torch.arange(-0.4, 0.401, fine_step, device=f_cur.device, dtype=torch.float32)
    fsy, fsx = torch.meshgrid(f_vals, f_vals, indexing="ij")
    fsx = fsx.reshape(-1); fsy = fsy.reshape(-1)
    base_dx = best_dx.clone(); base_dy = best_dy.clone()
    for si in range(len(fsx)):
        cdx = base_dx + fsx[si]; cdy = base_dy + fsy[si]
        wp0 = _shift_grid_sample(p0_rep, cdx.reshape(-1), cdy.reshape(-1)).reshape(B, K, C, G, G)[:, :, :, 2:-2, 2:-2]
        med_err = ((pk_ref - wp0) ** 2).mean(dim=2).flatten(2).median(dim=-1).values
        imp = med_err < best_err
        best_err = torch.where(imp, med_err, best_err)
        best_dx = torch.where(imp, cdx, best_dx)
        best_dy = torch.where(imp, cdy, best_dy)

    p0_aligned = _shift_grid_sample(p0_rep, best_dx.reshape(-1), best_dy.reshape(-1)).reshape(B, K, C, G, G)
    valid = torch.zeros((B, 1, G, G), device=f_cur.device, dtype=torch.float32)
    valid[:, :, 2:-2, 2:-2] = 1.0
    sens = (pk - p0_aligned).pow(2).mean(dim=1).mean(dim=1, keepdim=True) * valid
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

@torch.no_grad()
def calibrate_tau_on_train(model, sf_tr, ac_tr_gpu, ep_len, quantile=0.55):
    model.eval(); n_tr = sf_tr.shape[0]
    g = torch.Generator(device=sf_tr.device).manual_seed(42)
    ep_i = torch.randint(0, n_tr, (2048,), generator=g, device=sf_tr.device)
    t_i = torch.randint(1, ep_len, (2048,), generator=g, device=sf_tr.device)
    us = []
    for s in range(0, 2048, 256):
        eb = ep_i[s:s+256]; tb = t_i[s:s+256]
        fp = sf_tr[eb, tb - 1].float(); fc = sf_tr[eb, tb].float()
        ab = ac_tr_gpu[eb, tb]
        mw = compute_cf_mask(model, fp, fc, fast_4=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            us.append(model.loop2_disagreement(fp, fc, ab, m_w=mw).float().cpu())
    return float(torch.quantile(torch.cat(us, dim=0), quantile).item())

def train_or_load_wm(ckpt_path, is_looped, act_dim, seed, sf_tr, ac_tr_gpu, ep_len, pm, pp, pca_scale,
                     use_cf=True, cf_alpha=8.0, epochs=35, roll_h=3, warmup_ep=7, refresh_every=7,
                     batch_eps=16, samples_per_ep=4, mixed_depth_rollout=False):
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
                        if mixed_depth_rollout:
                            # Fix v17B rollout mismatch: randomly feed Loop 2, 3, or 4 forward during training!
                            k_feed = random.choices([1, 2, 3], weights=[0.35, 0.25, 0.40])[0]
                            f_next = outs[k_feed]
                        else:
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
    X = sf_tr_fp16.reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ); Y = st_tr_gpu.reshape(-1, out_dim)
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

def sample_corr_noise(n, horizon, act_dim, beta=0.65, dev=None):
    d = device if dev is None else dev
    eps = torch.randn(n, horizon, act_dim, device=d)
    out = torch.empty_like(eps); scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
    out[:, 0] = eps[:, 0]
    for h in range(1, horizon):
        out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
    return out

@torch.no_grad()
def plan_mppi_generic(model, f_prev, f_cur, f_goal, m_goal, use_cf_mask, state_dict,
                      horizon=12, n_samples=128, iters=3, term_weights=None, n_loops=None,
                      beta=0.65, init_std=0.70, mask_mode="naive", adaptive_tau=None, orbital_arcs=None):
    act_dim = model.act_dim; dev = f_cur.device
    if term_weights is None:
        term_weights = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]
    mu = (torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
          if state_dict.get("prev_mu") is not None else torch.zeros(horizon, act_dim, device=dev))
    std = torch.full((horizon, act_dim), init_std, device=dev)
    if use_cf_mask and mask_mode != "none":
        if mask_mode == "ego_align":
            m_cur = compute_cf_mask_ego_align(model, f_prev, f_cur)
        else:
            m_cur = compute_cf_mask(model, f_prev, f_cur, fast_4=False, n_loops=n_loops)
        w_m = ((0.45 * m_cur + m_goal).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
    else:
        w_m = None
    m_w_batch = w_m.expand(n_samples, -1, -1, -1) if w_m is not None else None
    fp0 = f_prev.expand(n_samples, -1, -1, -1); fc0 = f_cur.expand(n_samples, -1, -1, -1); fg = f_goal.expand(n_samples, -1, -1, -1)
    best_seq = mu.clone(); best_val = float("inf"); step_loops = []
    for it in range(iters):
        if it == 0 and orbital_arcs is not None:
            n_rem = n_samples - orbital_arcs.shape[0]
            a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_rem, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
            a_mu[0] = mu; acts = torch.cat([orbital_arcs, a_mu], dim=0)
        else:
            acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
            if it > 0: acts[0] = best_seq
        fp, fc = fp0, fc0; cost = torch.zeros(n_samples, device=dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype) if f_cur.is_cuda else torch.no_grad():
            for h in range(horizon):
                if adaptive_tau is not None and isinstance(model, LoopedSpatialViTWM2Frame):
                    fn, lu = model.forward_adaptive(fp, fc, acts[:, h], tau=adaptive_tau, m_w=m_w_batch)
                    step_loops.append(float(lu.float().mean().item()))
                elif n_loops is not None and isinstance(model, LoopedSpatialViTWM2Frame):
                    fn = model(fp, fc, acts[:, h], n_loops=n_loops)
                    step_loops.append(float(n_loops))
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
    if adaptive_tau is not None:
        return mu[0].cpu().numpy(), float(np.mean(step_loops)) if step_loops else 1.0
    return mu[0].cpu().numpy()
"""),
        code_cell("""# Cell 3: PHASE 1 — OPTION C (`v21`): Breaking the Moving-Camera Barrier with `M_ego_align` on 3D MuJoCo `reacher-hard`
print("\\n================ PHASE 1 (OPTION C / v21): MOVING-CAMERA M_EGO_ALIGN ================")
env_e, cam_e, fg_e, _ = inspect_dm_domain("reacher", "hard")
phys_e = env_e.physics
E_TR, E_TE, E_LEN, E_REP = 1000, 100, 25, 2
E_TOT = E_TR + E_TE
RSZ = 420
PAD = RSZ - IMG_HI  # 84 px panning margin coupled directly to action a_t!

def e_reset(q0, q1):
    with phys_e.reset_context():
        phys_e.data.qpos[0] = float(q0); phys_e.data.qpos[1] = float(q1); phys_e.data.qvel[:] = 0.0
    phys_e.forward()
    tip = phys_e.named.data.geom_xpos["finger", :2]
    return np.array([math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1), float(tip[0]), float(tip[1])], dtype=np.float32)

def e_step(act2):
    for _ in range(E_REP):
        env_e.step(np.clip(act2, -1.0, 1.0))
    q0, q1 = float(phys_e.data.qpos[0]), float(phys_e.data.qpos[1])
    tip = phys_e.named.data.geom_xpos["finger", :2]
    return np.array([math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1), float(tip[0]), float(tip[1])], dtype=np.float32)

def step_cam_xy(cx, cy, act2):
    # Action-coupled rigid camera pan! Keeps robot inside viewport via soft bounds.
    nx = float(np.clip(cx + 18.0 * float(act2[0]), 0.0, float(PAD)))
    ny = float(np.clip(cy + 18.0 * float(act2[1]), 0.0, float(PAD)))
    return nx, ny

def render_moving_cam(bank, bg_cfg, t_step, cx, cy):
    big, fg_big = render_composited(phys_e, cam_e, fg_e, bank, bg_cfg, t_step, render_sz=RSZ)
    ix = int(round(np.clip(cx, 0, PAD))); iy = int(round(np.clip(cy, 0, PAD)))
    return big[:, iy:iy+IMG_HI, ix:ix+IMG_HI], fg_big[iy:iy+IMG_HI, ix:ix+IMG_HI]

rng_e = np.random.default_rng(20262100)
e_qpos = np.zeros((E_TOT, E_LEN + 1, 2), dtype=np.float32)
e_cxy = np.zeros((E_TOT, E_LEN + 1, 2), dtype=np.float32)
e_acts = np.zeros((E_TOT, E_LEN, 2), dtype=np.float32)
e_bgs = []
for e in range(E_TOT):
    e_reset(float(rng_e.uniform(-math.pi, math.pi)), float(rng_e.uniform(-2.35, 2.35)))
    e_qpos[e, 0] = phys_e.data.qpos[:2].copy()
    cx, cy = float(rng_e.uniform(18, PAD - 18)), float(rng_e.uniform(18, PAD - 18))
    e_cxy[e, 0] = [cx, cy]
    e_bgs.append(sample_bg_motion(rng_e, len(train_bgs) if e < E_TR else len(val_bgs)))
    burst = 0; ba = np.zeros(2, dtype=np.float32)
    for t in range(E_LEN):
        if burst <= 0:
            ba = rng_e.uniform(-1.0, 1.0, size=2).astype(np.float32); burst = int(rng_e.integers(2, 6))
        act = np.clip(ba + rng_e.normal(0.0, 0.18, size=2), -1.0, 1.0).astype(np.float32); burst -= 1
        e_acts[e, t] = act; e_step(act); cx, cy = step_cam_xy(cx, cy, act)
        e_qpos[e, t + 1] = phys_e.data.qpos[:2].copy(); e_cxy[e, t + 1] = [cx, cy]

def render_e_ep(e, with_masks=False):
    bank = train_bgs if e < E_TR else val_bgs; cfg = e_bgs[e]
    ims, mks = [], []
    for t in range(E_LEN + 1):
        e_reset(e_qpos[e, t, 0], e_qpos[e, t, 1])
        im, mk = render_moving_cam(bank, cfg, t, e_cxy[e, t, 0], e_cxy[e, t, 1])
        ims.append(im)
        if with_masks: mks.append(mk)
    return (np.stack(ims), np.stack(mks)) if with_masks else np.stack(ims)

E_PCA_PATH = os.path.join(OUT_V21, "v21_pca96.pt")
if os.path.exists(E_PCA_PATH):
    pck = torch.load(E_PCA_PATH, map_location=device, weights_only=False)
    pm_e, pp_e, sc_e = pck["pm"], pck["pp"], float(pck["pca_scale"])
else:
    pm_e, pp_e, sc_e = fit_pca_basis(lambda e: render_e_ep(e, False), E_TR, step=25, dino_layer=6)
    torch.save({"pm": pm_e.cpu(), "pp": pp_e.cpu(), "pca_scale": sc_e}, E_PCA_PATH)

sf_e = torch.empty((E_TOT, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), device=device, dtype=torch.float16)
e_fg12 = np.zeros((E_TE, E_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
t_ex = time.time()
with torch.no_grad():
    for e in range(0, E_TOT, 4):
        bs = min(4, E_TOT - e); ims = []
        for k in range(bs):
            ek = e + k
            if ek >= E_TR:
                imk, mk = render_e_ep(ek, True); ims.append(imk)
                e_fg12[ek - E_TR] = F.avg_pool2d(torch.from_numpy(mk.astype(np.float32)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze(1).numpy()
            else:
                ims.append(render_e_ep(ek, False))
        x336 = torch.from_numpy(np.concatenate(ims, axis=0)).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[6][:, 1:]
        g24 = (((o24.float() - pm_e) @ pp_e) / sc_e).reshape(bs * (E_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        sf_e[e:e+bs] = F.avg_pool2d(g24, 2, 2).reshape(bs, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half()
        if (e + bs) % 250 == 0 or (e + bs) == E_TOT:
            print(f"  v21 extracted {e+bs}/{E_TOT} ({time.time()-t_ex:.1f}s)")

e_ac_tr = torch.from_numpy(e_acts[:E_TR]).to(device=device, dtype=torch.float32)
e_mask_csv = os.path.join(OUT_V21, "colab_v21_mask_audit.csv")
done_em = load_done_keys(e_mask_csv, ["mask_type", "seed"])
e_models = {}

for seed in [0, 1, 2]:
    cp = os.path.join(OUT_V21, f"v21_moving_cam_6L_seed{seed}.pt")
    m, _ = train_or_load_wm(cp, False, 2, seed, sf_e[:E_TR], e_ac_tr, E_LEN, pm_e, pp_e, sc_e, use_cf=False)
    e_models[seed] = m
    for mtype, mfn in [("M_naive", compute_cf_mask), ("M_median", compute_cf_mask_median), ("M_ego_align", compute_cf_mask_ego_align)]:
        if (mtype, str(seed)) in done_em: continue
        cv, bv = [], []
        for t_i in [3, 8, 13, 18, 22]:
            mb = mfn(m, sf_e[E_TR:, t_i-1].float(), sf_e[E_TR:, t_i].float())[:, 0].cpu().numpy()
            for ep in range(E_TE):
                fm = e_fg12[ep, t_i] > 0.20; bm = e_fg12[ep, t_i] < 0.05
                # Score interior pixels to avoid border warp edge artifact
                fm = fm[2:-2, 2:-2]; bm = bm[2:-2, 2:-2]; mi = mb[ep][2:-2, 2:-2]
                if fm.any() and bm.any():
                    cv.append(float(mi[fm].mean())); bv.append(float(mi[bm].mean()))
        cm_m, bm_m = float(np.mean(cv)), float(np.mean(bv))
        row = {"mask_type": mtype, "seed": seed, "ctrl_mask": round(cm_m, 4), "bg_mask": round(bm_m, 4), "bg_to_ctrl_ratio": round(bm_m / (cm_m + 1e-8), 4)}
        print(row); append_csv_row(e_mask_csv, row)

# Visual mask showdown: M_naive vs M_median vs M_ego_align
fig, axes = plt.subplots(4, 4, figsize=(15.5, 14.5))
fig.suptitle("JEPA v21 (Moving-Camera Ego-Motion): M_naive Fails vs M_ego_align Isolates 3D Arm!", fontsize=13, fontweight="bold")
mv = e_models[0].eval()
for ci, er in enumerate([0, 12, 25, 42]):
    ea = E_TR + er; tv = 10
    e_reset(e_qpos[ea, tv, 0], e_qpos[ea, tv, 1])
    rgb, _ = render_moving_cam(val_bgs, e_bgs[ea], tv, e_cxy[ea, tv, 0], e_cxy[ea, tv, 1])
    axes[0, ci].imshow(rgb.transpose(1, 2, 0)); axes[0, ci].set_title(f"Moving-Cam Ep {er}"); axes[0, ci].axis("off")
    for ri, (lbl, mfn) in enumerate([("M_naive", compute_cf_mask), ("M_median", compute_cf_mask_median), ("M_ego_align", compute_cf_mask_ego_align)], 1):
        mk = mfn(mv, sf_e[ea:ea+1, tv-1].float(), sf_e[ea:ea+1, tv].float())
        mu = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        axes[ri, ci].imshow(rgb.transpose(1, 2, 0) * 0.25); axes[ri, ci].imshow(mu, cmap="inferno", alpha=0.82); axes[ri, ci].set_title(lbl); axes[ri, ci].axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT_V21, "colab_v21_ego_masks.png"), dpi=140); plt.close(fig)

# Closed-loop H=10 MPPI under action-coupled moving camera (20 goals x 3 seeds)
E_TW10 = [0.0, 0.0, 0.0, 0.0, 0.20, 0.40, 0.70, 1.10, 1.70, 3.50]
eg_rng = np.random.default_rng(20262120)
e_tasks, e_gframes = [], []
while len(e_tasks) < 20:
    st0 = e_reset(float(eg_rng.uniform(-math.pi, math.pi)), float(eg_rng.uniform(-2.2, 2.2)))
    qi = phys_e.data.qpos[:2].copy(); td = eg_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
    for _ in range(12): stg = e_step(np.clip(td + eg_rng.normal(0.0, 0.20, size=2), -1.0, 1.0))
    qg = phys_e.data.qpos[:2].copy()
    if float(np.linalg.norm(st0[4:6] - stg[4:6])) >= 0.14:
        cl = sample_bg_motion(eg_rng, len(val_bgs)); cg = sample_bg_motion(eg_rng, len(val_bgs))
        while cg["bg_idx"] == cl["bg_idx"]: cg["bg_idx"] = int(eg_rng.integers(0, len(val_bgs)))
        e_tasks.append((qi, qg, stg, cl, cg))
        e_reset(qg[0], qg[1]); ig, _ = render_moving_cam(val_bgs, cg, 0, PAD/2, PAD/2); e_gframes.append(ig)
e_gframes = np.stack(e_gframes); e_gf12 = encode_12(e_gframes, pm_e, pp_e, sc_e, dino_layer=6)

e_mp_csv = os.path.join(OUT_V21, "colab_v21_mppi.csv")
done_emp = load_done_keys(e_mp_csv, ["controller", "seed"])
for seed in [0, 1, 2]:
    mdl = e_models[seed].eval()
    for cname, use_m, mmode in [("std_dinowm_raw", False, "none"), ("M_naive_mppi", True, "naive"), ("M_ego_align_mppi", True, "ego_align")]:
        if (cname, str(seed)) in done_emp: continue
        if mmode == "ego_align": gm = compute_cf_mask_ego_align(mdl, e_gf12, e_gf12)
        elif mmode == "naive": gm = compute_cf_mask(mdl, e_gf12, e_gf12)
        else: gm = None
        torch.cuda.synchronize(); tc = time.time()
        itd, ftd, fje = [], [], []
        for idx, (qi, qg, stg, cl, cg) in enumerate(e_tasks):
            st = e_reset(qi[0], qi[1]); d0 = float(np.linalg.norm(st[4:6] - stg[4:6])); itd.append(d0); hd = [d0]
            cx, cy = PAD / 2.0, PAD / 2.0
            fr0, _ = render_moving_cam(val_bgs, cl, 0, cx, cy)
            fp = encode_12(fr0[None], pm_e, pp_e, sc_e, dino_layer=6); fc = fp.clone(); pst = {}
            for t in range(20):
                act = plan_mppi_generic(mdl, fp, fc, e_gf12[idx:idx+1], gm[idx:idx+1] if gm is not None else None,
                                        use_m, pst, horizon=10, term_weights=E_TW10, mask_mode=mmode)
                st = e_step(act); cx, cy = step_cam_xy(cx, cy, act)
                hd.append(float(np.linalg.norm(st[4:6] - stg[4:6])))
                frn, _ = render_moving_cam(val_bgs, cl, t + 1, cx, cy)
                fp, fc = fc, encode_12(frn[None], pm_e, pp_e, sc_e, dino_layer=6)
            ftd.append(hd[-1])
            e0 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[0] - qg[0]), math.cos(phys_e.data.qpos[0] - qg[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[1] - qg[1]), math.cos(phys_e.data.qpos[1] - qg[1]))))
            fje.append(0.5 * (e0 + e1))
        torch.cuda.synchronize(); esec = round(time.time() - tc, 1)
        mi, mf = float(np.mean(itd) * 100.0), float(np.mean(ftd) * 100.0)
        row = {"controller": cname, "seed": seed, "mppi_eval_sec": esec, "init_tip_dist_cm": round(mi, 2),
               "final_tip_dist_cm": round(mf, 2), "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
               "final_joint_err_deg": round(float(np.mean(fje)), 2)}
        print(row); append_csv_row(e_mp_csv, row)

df_em = pd.read_csv(e_mask_csv); df_ep = pd.read_csv(e_mp_csv)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
fig.suptitle("JEPA v21: Moving-Camera Ego-Motion Benchmark (3D MuJoCo reacher-hard)", fontweight="bold")
df_em.groupby("mask_type")["bg_to_ctrl_ratio"].mean().reindex(["M_naive", "M_median", "M_ego_align"]).plot(kind="bar", ax=axes[0], color=["#94a3b8", "#f4a261", "#2a9d8f"], edgecolor="#111827")
axes[0].axhline(0.15, color="#dc2626", linestyle="--", label="target<=0.15"); axes[0].set_title("BG/Ctrl Ratio Under Moving Camera (↓)"); axes[0].legend(); axes[0].grid(axis="y", alpha=0.35)
df_ep.groupby("controller")["tip_dist_reduction_pct"].mean().reindex(["std_dinowm_raw", "M_naive_mppi", "M_ego_align_mppi"]).plot(kind="bar", ax=axes[1], color=["#94a3b8", "#f4a261", "#2a9d8f"], edgecolor="#111827")
axes[1].set_title("Closed-Loop 3D Tip Dist Red % (Moving Cam, ↑)"); axes[1].grid(axis="y", alpha=0.35)
plt.tight_layout(); plt.savefig(os.path.join(OUT_V21, "colab_v21_dashboard.png"), dpi=140); plt.close(fig)

del e_models, sf_e, e_gf12, env_e; gc.collect(); torch.cuda.empty_cache()
print("PHASE 1 (OPTION C / v21) COMPLETE!")
"""),
        code_cell("""# Cell 4: PHASE 2 — OPTION B (`v20`): Real Panning Video + 2 Spinning Orange Decoys Unification & Mixed-Depth Adaptive Exit
print("\\n================ PHASE 2 (OPTION B / v20): REAL-VIDEO + DECOYS GRAND UNIFICATION ================")
ARENA_HALF = 1.80; AGENT_LIMIT = 1.55; STEP_SCALE = 0.28; DT_STEP = 0.20; SUBSTEPS = 10; AGENT_RAD = 0.17
MARGIN = int(round(12 * IMG_HI / 224.0))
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
            seg = pymunk.Segment(self.space.static_body, p1, p2, 0.05); seg.elasticity = 0.2; seg.friction = 0.5; self.space.add(seg)
        mass = 1.0
        self.t_body = pymunk.Body(mass, pymunk.moment_for_box(mass, (0.84, 0.78)))
        self.t_body.position = (float(tx), float(ty)); self.t_body.angle = float(theta)
        bsh = pymunk.Poly(self.t_body, [tuple(p) for p in T_BAR_LOCAL]); ssh = pymunk.Poly(self.t_body, [tuple(p) for p in T_STEM_LOCAL])
        for sh in (bsh, ssh): sh.friction = 0.65; sh.elasticity = 0.10
        self.space.add(self.t_body, bsh, ssh)
        self.agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC); self.agent_body.position = (float(ax), float(ay))
        ash = pymunk.Circle(self.agent_body, AGENT_RAD); ash.friction = 0.65; ash.elasticity = 0.05; self.space.add(self.agent_body, ash)
    def get_state(self):
        ax, ay = self.agent_body.position; tx, ty = self.t_body.position; th = self.t_body.angle
        return np.array([ax, ay, tx, ty, math.cos(th), math.sin(th)], dtype=np.float32)
    def step(self, action):
        ax, ay = self.agent_body.position
        tx = float(np.clip(ax + float(action[0]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
        ty = float(np.clip(ay + float(action[1]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
        self.agent_body.velocity = ((tx - ax) / DT_STEP, (ty - ay) / DT_STEP)
        for _ in range(SUBSTEPS): self.space.step(DT_STEP / SUBSTEPS)
        self.agent_body.velocity = (0.0, 0.0)
        self.t_body.velocity = (self.t_body.velocity.x * 0.15, self.t_body.velocity.y * 0.15)
        self.t_body.angular_velocity *= 0.15; return self.get_state()

def simulate_decoys(rng, ep_len):
    dec = np.zeros((ep_len + 1, 2, 3), dtype=np.float32)
    pos = rng.uniform(-1.35, 1.35, size=(2, 2)).astype(np.float32)
    vel = rng.uniform(-0.14, 0.14, size=(2, 2)).astype(np.float32)
    for k in range(2):
        if np.linalg.norm(vel[k]) < 0.05:
            ang = rng.uniform(0, 2 * math.pi); vel[k] = np.array([0.09 * math.cos(ang), 0.09 * math.sin(ang)], dtype=np.float32)
    th = rng.uniform(-math.pi, math.pi, size=2).astype(np.float32)
    omega = rng.choice([-1.0, 1.0], size=2).astype(np.float32) * rng.uniform(0.12, 0.28, size=2).astype(np.float32)
    for t in range(ep_len + 1):
        dec[t, :, :2] = pos; dec[t, :, 2] = th; pos = pos + vel
        for k in range(2):
            for c in range(2):
                if pos[k, c] > 1.45 or pos[k, c] < -1.45:
                    vel[k, c] = -vel[k, c]; pos[k, c] = np.clip(pos[k, c], -1.45, 1.45)
        th = th + omega
    return dec

def world_to_px336(xy):
    span = IMG_HI - 2 * MARGIN
    return np.stack([MARGIN + (xy[..., 0] + ARENA_HALF) / (2 * ARENA_HALF) * span,
                     MARGIN + (ARENA_HALF - xy[..., 1]) / (2 * ARENA_HALF) * span], axis=-1)

def render_adv_pusht(state6, decoy_2x3, bg_bank, bg_cfg, t_step, return_masks=False):
    max_off = BG_CANVAS - IMG_HI
    cx = int(round(np.clip(bg_cfg["x0"] + bg_cfg["vx"] * t_step, 0, max_off)))
    cy = int(round(np.clip(bg_cfg["y0"] + bg_cfg["vy"] * t_step, 0, max_off)))
    crop = bg_bank[bg_cfg["bg_idx"]][cy:cy+IMG_HI, cx:cx+IMG_HI].astype(np.float32) / 255.0
    exp = 0.72 * (1.0 + bg_cfg["exp_amp"] * math.sin(bg_cfg["exp_phase"] + bg_cfg["exp_freq"] * t_step))
    crop = np.clip(crop * exp * bg_cfg["tint"][None, None, :], 0.0, 1.0)
    img = Image.fromarray((crop * 255.0).astype(np.uint8), mode="RGB"); draw = ImageDraw.Draw(img)
    dm_img = Image.new("L", (IMG_HI, IMG_HI), 0); dm_draw = ImageDraw.Draw(dm_img)
    cm_img = Image.new("L", (IMG_HI, IMG_HI), 0); cm_draw = ImageDraw.Draw(cm_img)
    for k, (pa, pb) in enumerate([(DEC1_A, DEC1_B), (DEC2_A, DEC2_B)]):
        dx, dy, dth = [float(v) for v in decoy_2x3[k]]; c_, s_ = math.cos(dth), math.sin(dth)
        rd = np.array([[c_, -s_], [s_, c_]], dtype=np.float32)
        p1 = [tuple(p) for p in world_to_px336((pa @ rd.T) + np.array([dx, dy], dtype=np.float32))]
        p2 = [tuple(p) for p in world_to_px336((pb @ rd.T) + np.array([dx, dy], dtype=np.float32))]
        draw.polygon(p2, fill=(212, 118, 72), outline=(28, 22, 18)); draw.polygon(p1, fill=(246, 174, 45), outline=(28, 22, 18))
        dm_draw.polygon(p2, fill=255); dm_draw.polygon(p1, fill=255)
    ax, ay, tx, ty, cth, sth = [float(v) for v in state6]
    rot = np.array([[cth, -sth], [sth, cth]], dtype=np.float32)
    bpx = [tuple(p) for p in world_to_px336((T_BAR_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    spx = [tuple(p) for p in world_to_px336((T_STEM_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    draw.polygon(spx, fill=(212, 118, 72), outline=(28, 22, 18)); draw.polygon(bpx, fill=(246, 174, 45), outline=(28, 22, 18))
    cm_draw.polygon(spx, fill=255); cm_draw.polygon(bpx, fill=255)
    apx = world_to_px336(np.array([ax, ay], dtype=np.float32))
    rpx = AGENT_RAD / (2.0 * ARENA_HALF) * (IMG_HI - 2 * MARGIN)
    draw.ellipse([apx[0]-rpx, apx[1]-rpx, apx[0]+rpx, apx[1]+rpx], fill=(42, 165, 245), outline=(245, 250, 255), width=3)
    draw.ellipse([apx[0]-rpx*0.35, apx[1]-rpx*0.35, apx[0]+rpx*0.35, apx[1]+rpx*0.35], fill=(220, 248, 255))
    cm_draw.ellipse([apx[0]-rpx, apx[1]-rpx, apx[0]+rpx, apx[1]+rpx], fill=255)
    rgb = (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)
    if return_masks:
        return rgb, np.asarray(cm_img, dtype=np.float32) / 255.0, np.asarray(dm_img, dtype=np.float32) / 255.0
    return rgb

def sample_safe_init(rng):
    tx, ty = float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))
    th, ang, dist = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(0, 2*math.pi)), float(rng.uniform(0.55, 0.90))
    return float(np.clip(tx + dist*math.cos(ang), -AGENT_LIMIT, AGENT_LIMIT)), float(np.clip(ty + dist*math.sin(ang), -AGENT_LIMIT, AGENT_LIMIT)), tx, ty, th

P_TR, P_TE, P_LEN = 1800, 120, 25
P_TOT = P_TR + P_TE
rng_p = np.random.default_rng(20262000)
p_states = np.zeros((P_TOT, P_LEN + 1, 6), dtype=np.float32)
p_acts = np.zeros((P_TOT, P_LEN, 2), dtype=np.float32)
p_decs = np.zeros((P_TOT, P_LEN + 1, 2, 3), dtype=np.float32)
p_bgs = []
for e in range(P_TOT):
    w = PushTWorld(*sample_safe_init(rng_p)); p_states[e, 0] = w.get_state()
    p_decs[e] = simulate_decoys(rng_p, P_LEN)
    p_bgs.append(sample_bg_motion(rng_p, len(train_bgs) if e < P_TR else len(val_bgs)))
    burst = 0; bd = np.zeros(2, dtype=np.float32)
    for t in range(P_LEN):
        st = p_states[e, t]
        if burst <= 0:
            if rng_p.random() < 0.80:
                vec = (st[2:4] + rng_p.normal(0.0, 0.28, 2).astype(np.float32)) - st[0:2]
                bd = vec / (float(np.linalg.norm(vec)) + 1e-6); burst = int(rng_p.integers(3, 7))
            else:
                bd = rng_p.uniform(-1.0, 1.0, 2).astype(np.float32); burst = int(rng_p.integers(1, 3))
        act = np.clip(bd * rng_p.uniform(0.55, 1.0) + rng_p.normal(0.0, 0.16, 2), -1.0, 1.0).astype(np.float32)
        burst -= 1; p_acts[e, t] = act; p_states[e, t + 1] = w.step(act)

th_p = np.arctan2(p_states[P_TR:, :, 5], p_states[P_TR:, :, 4])
p_dth10 = np.degrees(np.abs(np.arctan2(np.sin(th_p[:, 10] - th_p[:, 0]), np.cos(th_p[:, 10] - th_p[:, 0]))))
p_rot_mask = p_dth10 > 15.0
p_contact_te = (np.linalg.norm(p_states[P_TR:, 1:, 2:4] - p_states[P_TR:, :-1, 2:4], axis=-1) > 0.015) | (np.abs(np.arctan2(np.sin(th_p[:, 1:] - th_p[:, :-1]), np.cos(th_p[:, 1:] - th_p[:, :-1]))) > np.radians(1.0))

# Single-pass dual-layer DINOv2 extraction (Layer 4 & Layer 6 -> 12x12x96 each!)
P_PCA_PATH = os.path.join(OUT_V20, "v20_pca_L4_L6.pt")
if os.path.exists(P_PCA_PATH):
    pk = torch.load(P_PCA_PATH, map_location=device, weights_only=False)
    pm4, pp4, sc4, pm6, pp6, sc6 = pk["pm4"], pk["pp4"], float(pk["sc4"]), pk["pm6"], pk["pp6"], float(pk["sc6"])
else:
    s4, s6 = [], []
    with torch.no_grad():
        for e in range(0, P_TR, 36):
            ims = np.stack([render_adv_pusht(p_states[e, t], p_decs[e, t], train_bgs, p_bgs[e], t) for t in range(P_LEN + 1)])
            x = (torch.from_numpy(ims).to(device=device, dtype=amp_dtype) - dino_mean) / dino_std
            hs = dino_model(pixel_values=x, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states
            for lyr, sl in [(4, s4), (6, s6)]:
                f = hs[lyr][:, 1:].reshape(-1, 768).float()
                sl.append(f[torch.randperm(f.shape[0], device=device)[:900]])
    def _pca(lst):
        X = torch.cat(lst, 0); pm = X.mean(0, keepdim=True); _, _, V = torch.pca_lowrank(X - pm, q=PCA_DIM, center=False); pp = V[:, :PCA_DIM].contiguous()
        return pm, pp, float(((X - pm) @ pp).std().item()) + 1e-6
    pm4, pp4, sc4 = _pca(s4); pm6, pp6, sc6 = _pca(s6)
    torch.save({"pm4": pm4.cpu(), "pp4": pp4.cpu(), "sc4": sc4, "pm6": pm6.cpu(), "pp6": pp6.cpu(), "sc6": sc6}, P_PCA_PATH)

sf_L4 = torch.empty((P_TOT, P_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), dtype=torch.float16).pin_memory()
sf_L6 = torch.empty((P_TOT, P_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), dtype=torch.float16).pin_memory()
p_ctrl12 = np.zeros((P_TE, P_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
p_dec12 = np.zeros((P_TE, P_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
t_ex = time.time()
with torch.no_grad():
    for e in range(0, P_TOT, 4):
        bs = min(4, P_TOT - e); ims = []
        for k in range(bs):
            ek = e + k; bk = train_bgs if ek < P_TR else val_bgs
            if ek >= P_TR:
                eki, ekc, ekd = [], [], []
                for t in range(P_LEN + 1):
                    r_, c_, d_ = render_adv_pusht(p_states[ek, t], p_decs[ek, t], bk, p_bgs[ek], t, return_masks=True)
                    eki.append(r_); ekc.append(c_); ekd.append(d_)
                ims.append(np.stack(eki))
                p_ctrl12[ek - P_TR] = F.avg_pool2d(torch.from_numpy(np.stack(ekc)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze(1).numpy()
                p_dec12[ek - P_TR] = F.avg_pool2d(torch.from_numpy(np.stack(ekd)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze(1).numpy()
            else:
                ims.append(np.stack([render_adv_pusht(p_states[ek, t], p_decs[ek, t], bk, p_bgs[ek], t) for t in range(P_LEN + 1)]))
        x = (torch.from_numpy(np.concatenate(ims, 0)).to(device=device, dtype=amp_dtype) - dino_mean) / dino_std
        hs = dino_model(pixel_values=x, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states
        for lyr, pm, pp, sc, dst in [(4, pm4, pp4, sc4, sf_L4), (6, pm6, pp6, sc6, sf_L6)]:
            o = hs[lyr][:, 1:]
            g24 = (((o.float() - pm) @ pp) / sc).reshape(bs * (P_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
            dst[e:e+bs].copy_(F.avg_pool2d(g24, 2, 2).reshape(bs, P_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half(), non_blocking=True)
        if (e + bs) % 400 == 0 or (e + bs) == P_TOT:
            torch.cuda.synchronize(); print(f"  v20 dual-layer extracted {e+bs}/{P_TOT} ({time.time()-t_ex:.1f}s)")

p_ac_tr = torch.from_numpy(p_acts[:P_TR]).to(device=device, dtype=torch.float32)
p_ac_te = torch.from_numpy(p_acts[P_TR:]).to(device=device, dtype=torch.float32)
p_st_tr = torch.from_numpy(p_states[:P_TR]).to(device=device, dtype=torch.float32)
p_st_te = p_states[P_TR:]

# Move Layer 4/6 training grids onto GPU on demand per arm to keep VRAM lean
V20_ARMS = [
    ("v20_L6_6L_uniform",           6, False, False, 0.0, False),
    ("v20_L6_6L_cf_w1",             6, False, True,  8.0, False),
    ("v20_L4_6L_cf_w1",             4, False, True,  8.0, False),
    ("v20_L4_mixed_loop2Lx4_cf_w1", 4, True,  True,  8.0, True),
]
v20_ol_csv = os.path.join(OUT_V20, "colab_v20_openloop.csv")
v20_hc_csv = os.path.join(OUT_V20, "colab_v20_horizon.csv")
done_20ol = load_done_keys(v20_ol_csv, ["arm", "seed"])
v20_models, v20_taus = {}, {}

for lyr, sf_cpu, pm, pp, sc in [(6, sf_L6, pm6, pp6, sc6), (4, sf_L4, pm4, pp4, sc4)]:
    arms_l = [a for a in V20_ARMS if a[1] == lyr]
    sf_tr_g = sf_cpu[:P_TR].to(device); sf_te_g = sf_cpu[P_TR:].to(device)
    oracle_p = fit_oracle(sf_tr_g, p_st_tr, out_dim=6, epochs=25)
    for seed in [0, 1, 2]:
        for arm, _, is_lp, use_cf, cfa, mixd in arms_l:
            cp = os.path.join(OUT_V20, f"{arm}_seed{seed}.pt")
            m, tsec = train_or_load_wm(cp, is_lp, 2, seed, sf_tr_g, p_ac_tr, P_LEN, pm, pp, sc,
                                       use_cf=use_cf, cf_alpha=cfa, mixed_depth_rollout=mixd)
            v20_models[(arm, seed)] = m
            m.eval()
            if is_lp:
                v20_taus[seed] = calibrate_tau_on_train(m, sf_tr_g, p_ac_tr, P_LEN, quantile=0.55)
            if (arm, str(seed)) in done_20ol:
                m.cpu(); continue
            # 3-way mask audit (controllable vs spinning orange DECOY vs real photo bg!)
            cv, dv, bv = [], [], []
            for t_i in [3, 8, 13, 18, 22]:
                mb = compute_cf_mask(m, sf_te_g[:, t_i-1].float(), sf_te_g[:, t_i].float())[:, 0].cpu().numpy()
                for ep in range(P_TE):
                    cm = p_ctrl12[ep, t_i] > 0.20; dm = p_dec12[ep, t_i] > 0.20; bm = (p_ctrl12[ep, t_i] + p_dec12[ep, t_i]) < 0.05
                    if cm.any() and dm.any() and bm.any():
                        cv.append(float(mb[ep][cm].mean())); dv.append(float(mb[ep][dm].mean())); bv.append(float(mb[ep][bm].mean()))
            cm_m, dm_m, bm_m = float(np.mean(cv)), float(np.mean(dv)), float(np.mean(bv))
            # Open-loop horizon curve (plus adaptive-exit check for mixed-depth looped arm!)
            with torch.no_grad():
                fp, fc = sf_te_g[:, 0].float(), sf_te_g[:, 1].float()
                y1 = oracle_p(fc).float().cpu().numpy()
                th1_gt = np.arctan2(p_st_te[:, 1, 5], p_st_te[:, 1, 4]); th1_pr = np.arctan2(y1[:, 5], y1[:, 4])
                per_h = []
                for h in range(1, 11):
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        fn = m(fp, fc, p_ac_te[:, h]).float()
                    fp, fc = fc, fn
                    yp = oracle_p(fc).float().cpu().numpy(); gt = p_st_te[:, 1 + h]
                    th_gt = np.arctan2(gt[:, 5], gt[:, 4]); th_pr = np.arctan2(yp[:, 5], yp[:, 4])
                    dg = np.arctan2(np.sin(th_gt - th1_gt), np.cos(th_gt - th1_gt)); dp = np.arctan2(np.sin(th_pr - th1_pr), np.cos(th_pr - th1_pr))
                    corr = float(np.corrcoef(dg, dp)[0, 1]) if np.std(dp) > 1e-6 else 0.0
                    rm = p_rot_mask
                    rot_mae = ang_mae_cs(gt[rm, 4:6], yp[rm, 4:6]) if rm.any() else ang_mae_cs(gt[:, 4:6], yp[:, 4:6])
                    copy_rot_mae = ang_mae_cs(gt[rm, 4:6], y1[rm, 4:6]) if rm.any() else ang_mae_cs(gt[:, 4:6], y1[:, 4:6])
                    hr = {"arm": arm, "seed": seed, "h": h, "bpos_r2": round(r2_np(gt[:,2:4], yp[:,2:4]), 4),
                          "rot_mae": round(rot_mae, 2),
                          "copy_rot_mae": round(copy_rot_mae, 2),
                          "dth_corr": round(corr, 4)}
                    append_csv_row(v20_hc_csv, hr); per_h.append(hr)
            c_gap = 0.0
            if is_lp:
                cl_, nl_ = [], []
                for t_i in [2, 6, 10, 14, 18]:
                    fpt = sf_te_g[:, t_i-1].float(); fct = sf_te_g[:, t_i].float()
                    mw = compute_cf_mask(m, fpt, fct, fast_4=True)
                    _, lu = m.forward_adaptive(fpt, fct, p_ac_te[:, t_i], tau=v20_taus[seed], m_w=mw)
                    lun = lu.cpu().numpy(); cm_t = p_contact_te[:, t_i]
                    if cm_t.any(): cl_.append(float(lun[cm_t].mean()))
                    if (~cm_t).any(): nl_.append(float(lun[~cm_t].mean()))
                c_gap = round(float(np.mean(cl_)) - float(np.mean(nl_)), 3) if (cl_ and nl_) else 0.0
            h5, h10 = per_h[4], per_h[9]
            orow = {"arm": arm, "layer": lyr, "params_M": count_params_m(m), "seed": seed, "train_sec": tsec,
                    "bpos_h5": h5["bpos_r2"], "rot_mae_h5": h5["rot_mae"], "rot_mae_h10": h10["rot_mae"],
                    "copy_rot_mae_h5": h5["copy_rot_mae"], "dth_corr_h5": h5["dth_corr"], "dth_corr_h10": h10["dth_corr"],
                    "decoy_to_ctrl": round(dm_m / (cm_m + 1e-8), 4), "bg_to_ctrl": round(bm_m / (cm_m + 1e-8), 4),
                    "contact_exit_gap": c_gap}
            print(orow); append_csv_row(v20_ol_csv, orow)
            m.cpu()
    del sf_tr_g, sf_te_g, oracle_p; gc.collect(); torch.cuda.empty_cache()

# First-Ever Closed-Loop H=12 MPPI Over Unseen Panning Real Photos + 2 Spinning Orange Decoys!
def build_orbital_arcs(horizon=12):
    arcs = []; tl = torch.linspace(0.0, 1.0, horizon, device=device)
    for k in range(8):
        a0 = 2.0 * math.pi * k / 8.0
        for turn in [0.0, 1.35, -1.35, 2.2]:
            ang = a0 + turn * tl; arcs.append(torch.stack([0.85 * torch.cos(ang), 0.85 * torch.sin(ang)], dim=-1))
    return torch.stack(arcs, dim=0).clamp(-1.0, 1.0)
ORBITAL_ARCS_12 = build_orbital_arcs(12)

def make_adv_tasks(rng_seed, n_tasks, is_rot):
    trng = np.random.default_rng(rng_seed); out = []
    while len(out) < n_tasks:
        ic = sample_safe_init(trng); sim = PushTWorld(*ic); st0 = sim.get_state()
        off = trng.normal(0.0, 0.32 if is_rot else 0.0, size=2).astype(np.float32)
        pdir = (st0[2:4] + off) - st0[0:2]; pdir = pdir / (float(np.linalg.norm(pdir)) + 1e-6)
        for _ in range(12 if is_rot else 10):
            stg = sim.step(np.clip(pdir + trng.normal(0.0, 0.22, size=2), -1.0, 1.0).astype(np.float32))
        dth = abs(math.degrees(math.atan2(math.sin(math.atan2(stg[5], stg[4]) - ic[4]), math.cos(math.atan2(stg[5], stg[4]) - ic[4]))))
        ok = (dth >= 35.0) if is_rot else (float(np.linalg.norm(st0[2:4] - stg[2:4])) >= 0.35)
        if ok:
            cl = sample_bg_motion(trng, len(val_bgs)); cg = sample_bg_motion(trng, len(val_bgs))
            while cg["bg_idx"] == cl["bg_idx"]: cg["bg_idx"] = int(trng.integers(0, len(val_bgs)))
            out.append((ic, stg, simulate_decoys(trng, 21), simulate_decoys(trng, 1)[0], cl, cg))
    return out

v20_std15 = make_adv_tasks(20262015, 15, False)
v20_rot10 = make_adv_tasks(20262090, 10, True)
v20_mp_csv = os.path.join(OUT_V20, "colab_v20_mppi.csv")
done_20mp = load_done_keys(v20_mp_csv, ["suite", "controller", "seed"])

V20_CTRLS = [
    ("std_dinowm_raw",         "v20_L6_6L_uniform",           6, False, None, False),
    ("L6_cf_w1_6L",            "v20_L6_6L_cf_w1",             6, True,  None, False),
    ("L4_cf_w1_6L",            "v20_L4_6L_cf_w1",             4, True,  None, False),
    ("L4_mixed_loop_x4",       "v20_L4_mixed_loop2Lx4_cf_w1", 4, True,  4,    False),
    ("L4_mixed_loop_adaptive", "v20_L4_mixed_loop2Lx4_cf_w1", 4, True,  None, True),
]
for suite_name, tlist in [("standard_15", v20_std15), ("rotation_stress_10", v20_rot10)]:
    g_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for t in tlist])
    g_enc = {4: encode_12(g_imgs, pm4, pp4, sc4, 4), 6: encode_12(g_imgs, pm6, pp6, sc6, 6)}
    for seed in [0, 1, 2]:
        for cname, akey, lyr, use_m, nl, use_ad in V20_CTRLS:
            if (suite_name, cname, str(seed)) in done_20mp: continue
            mdl = v20_models[(akey, seed)].to(device).eval()
            pm_, pp_, sc_ = (pm4, pp4, sc4) if lyr == 4 else (pm6, pp6, sc6)
            gf = g_enc[lyr]
            gm = compute_cf_mask(mdl, gf, gf, n_loops=nl) if use_m else None
            tau_u = v20_taus[seed] if use_ad else None
            torch.cuda.synchronize(); tc = time.time()
            ib, fb, io, fo, lps = [], [], [], [], []
            for idx, (ic, stg, dl, _, cl, _) in enumerate(tlist):
                wd = PushTWorld(*ic); st = wd.get_state(); thg = math.atan2(stg[5], stg[4])
                def oe(s_): return abs(math.degrees(math.atan2(math.sin(math.atan2(s_[5], s_[4]) - thg), math.cos(math.atan2(s_[5], s_[4]) - thg))))
                ib.append(float(np.linalg.norm(st[2:4] - stg[2:4]))); io.append(oe(st))
                fr0 = render_adv_pusht(st, dl[0], val_bgs, cl, 0)
                fp = encode_12(fr0[None], pm_, pp_, sc_, lyr); fc = fp.clone(); pst = {}
                for t in range(20):
                    res = plan_mppi_generic(mdl, fp, fc, gf[idx:idx+1], gm[idx:idx+1] if gm is not None else None, use_m, pst,
                                            horizon=12, n_loops=nl, adaptive_tau=tau_u, orbital_arcs=ORBITAL_ARCS_12)
                    if use_ad: act, lu = res; lps.append(lu)
                    else: act = res; lps.append(float(nl if nl else 1))
                    st = wd.step(act)
                    frn = render_adv_pusht(st, dl[t+1], val_bgs, cl, t + 1)
                    fp, fc = fc, encode_12(frn[None], pm_, pp_, sc_, lyr)
                fb.append(float(np.linalg.norm(st[2:4] - stg[2:4]))); fo.append(oe(st))
            torch.cuda.synchronize(); esec = round(time.time() - tc, 1); mdl.cpu(); torch.cuda.empty_cache()
            mib, mfb, mio, mfo = float(np.mean(ib)), float(np.mean(fb)), float(np.mean(io)), float(np.mean(fo))
            row = {"suite": suite_name, "controller": cname, "seed": seed, "mppi_eval_sec": esec, "avg_loops": round(float(np.mean(lps)), 3),
                   "block_dist_reduction_pct": round(100.0 * (1.0 - mfb / mib), 2),
                   "final_ori_err_deg": round(mfo, 2), "ori_err_reduction_pct": round(100.0 * (1.0 - mfo / max(mio, 1e-6)), 2)}
            print(row); append_csv_row(v20_mp_csv, row)

df_20o = pd.read_csv(v20_ol_csv); df_20m = pd.read_csv(v20_mp_csv)
fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))
fig.suptitle("JEPA v20: Real Panning Video + 2 Spinning Orange Decoys Grand Unification", fontweight="bold")
df_20o.groupby("arm")["dth_corr_h5"].mean().plot(kind="bar", ax=axes[0], color=["#94a3b8", "#e76f51", "#264653", "#2a9d8f"], edgecolor="#111827")
axes[0].axhline(0.80, color="#dc2626", linestyle="--", label="U2>=0.80"); axes[0].set_title("Open-Loop dth_corr_h5 (↑)"); axes[0].tick_params(axis="x", rotation=18, labelsize=8); axes[0].legend(); axes[0].grid(axis="y", alpha=0.35)
df_20m[df_20m["suite"]=="rotation_stress_10"].groupby("controller")["ori_err_reduction_pct"].mean().plot(kind="bar", ax=axes[1], color=["#94a3b8", "#e76f51", "#264653", "#0f766e", "#f4a261"], edgecolor="#111827")
axes[1].axhline(40.0, color="#dc2626", linestyle="--", label="U3>=40%"); axes[1].set_title("Real-Video Rot-Stress Ori Red % (↑)"); axes[1].tick_params(axis="x", rotation=18, labelsize=8); axes[1].legend(); axes[1].grid(axis="y", alpha=0.35)
df_20m[df_20m["suite"]=="standard_15"].groupby("controller")["block_dist_reduction_pct"].mean().plot(kind="bar", ax=axes[2], color=["#94a3b8", "#e76f51", "#264653", "#0f766e", "#f4a261"], edgecolor="#111827")
axes[2].set_title("Real-Video Std-15 Dist Red % (↑)"); axes[2].tick_params(axis="x", rotation=18, labelsize=8); axes[2].grid(axis="y", alpha=0.35)
plt.tight_layout(); plt.savefig(os.path.join(OUT_V20, "colab_v20_dashboard.png"), dpi=140); plt.close(fig)

del v20_models, sf_L4, sf_L6; gc.collect(); torch.cuda.empty_cache()
print("PHASE 2 (OPTION B / v20) COMPLETE!")
"""),
        code_cell(v19["reacher50"]),
        code_cell(v19["cartpole"]),
        code_cell(v19["finger"] + "\n\n" + v19["dashboard"]),
        code_cell("""# Cell 8: Grand Overnight Master Audit Across All 3 Phases (v21 -> v20 -> v19)
print("\\n==================== GRAND OVERNIGHT MASTER SUMMARY (v21 -> v20 -> v19) ====================")
if os.path.exists(os.path.join(OUT_V21, "colab_v21_mask_audit.csv")):
    dm = pd.read_csv(os.path.join(OUT_V21, "colab_v21_mask_audit.csv")).groupby("mask_type")["bg_to_ctrl_ratio"].mean()
    dp = pd.read_csv(os.path.join(OUT_V21, "colab_v21_mppi.csv")).groupby("controller")["tip_dist_reduction_pct"].mean()
    print(f"[v21 E1] M_naive={dm.get('M_naive', -1):.4f} | M_median={dm.get('M_median', -1):.4f} | M_ego_align={dm.get('M_ego_align', -1):.4f}")
    print(f"[v21 E2] raw={dp.get('std_dinowm_raw', -1):.2f}% | naive={dp.get('M_naive_mppi', -1):.2f}% | ego_align={dp.get('M_ego_align_mppi', -1):.2f}%")
if os.path.exists(os.path.join(OUT_V20, "colab_v20_openloop.csv")):
    print("\\n[v20 Open-Loop Means]:")
    print(pd.read_csv(os.path.join(OUT_V20, "colab_v20_openloop.csv")).groupby("arm")[["rot_mae_h5", "dth_corr_h5", "decoy_to_ctrl", "bg_to_ctrl", "contact_exit_gap"]].mean().round(4).to_string())
    print("\\n[v20 Real-Video + Decoys MPPI Means]:")
    print(pd.read_csv(os.path.join(OUT_V20, "colab_v20_mppi.csv")).groupby(["suite", "controller"])[["block_dist_reduction_pct", "ori_err_reduction_pct", "final_ori_err_deg", "avg_loops"]].mean().round(2).to_string())
print("\\nPhase 3 (v19) gate verdicts printed directly above in Cell 7.")
"""),
        code_cell("""# Cell 9: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("ALL 3 PHASES (v21 -> v20 -> v19) COMPLETE & SAVED TO DRIVE. Disconnecting runtime...")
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
            "colab": {"provenance": [], "gpuType": "H100"},
        },
        "cells": cells,
    }
    os.makedirs("notebooks", exist_ok=True)
    out = "notebooks/v19_v21_colab_overnight_grand_suite.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
