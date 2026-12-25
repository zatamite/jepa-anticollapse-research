"""Local RTX 5070 Ti v21B: Ego-Factorized World Model (Warp + Sparse Delta_theta) + M_center_crop_only Confound Control.

Tests the exact under-the-hood architectural fix for v21's Gate E1 miss (bg_to_ctrl = 0.609 vs 0.706 naive):
  F_{t+1} = Warp(F_t, u_phi(a_t)) + Delta_theta(F_{t-1}, F_t, a_t)
with L1 sparsity on Delta_theta (lambda_l1 = 0.02) and counterfactual variance computed ONLY on Delta_theta:
  M_ego_res = Var_a[Delta_theta]   (full 12x12 grid, ZERO center-crop hack, ZERO post-hoc grid search!)

Reuses EXACT v21 reacher-hard moving-camera physics (rng=20262100, RSZ=420, IMG_HI=336, PAD=84, 18 px/action),
EXACT v21 20-goal MPPI tasks (rng=20262120), frozen v21 Layer-6 PCA-96 basis (v21_pca96.pt),
and frozen v21 seed-0 checkpoint (v21_moving_cam_6L_seed0.pt) for direct apples-to-apples comparison.

Outputs in results_v21b/:
  - local_v21b_ego_flow_audit.csv
  - local_v21b_mask_audit.csv
  - local_v21b_mppi.csv
  - local_v21b_ego_masks.png
  - local_v21b_dashboard.png
"""

import csv
import gc
import math
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from dm_control import suite
from transformers import AutoImageProcessor, AutoModel

OUT_DIR = "results_v21b"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_HI = 336
BG_CANVAS = 460
RSZ = 420
PAD = RSZ - IMG_HI  # 84 px action-coupled panning margin
PCA_DIM = 96
GRID_SZ = 12
DINO_MODEL_ID = "facebook/dinov2-base"

E_TR, E_TE, E_LEN, E_REP = 1000, 100, 25, 2
E_TOT = E_TR + E_TE
SEED = 0
LAMBDA_L1 = 0.02
GT_SHIFT_PATCH = 18.0 / (IMG_HI / GRID_SZ)  # 0.642857 patch units per unit action

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params_m(model: nn.Module) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 3)


def append_csv_row(csv_path, row_dict):
    exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    with open(csv_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row_dict)
        f.flush()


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


def inspect_dm_domain(domain_name, task_name, prefer_cams=("fixed", "top", "cam0")):
    e = suite.load(domain_name, task_name, task_kwargs={"random": 2026})
    p = e.physics
    cam_names = [p.model.id2name(i, "camera") or f"cam_{i}" for i in range(p.model.ncam)]
    cam_id = 0
    for pref in prefer_cams:
        if pref in cam_names:
            cam_id = cam_names.index(pref)
            break
    fg_ids = []
    for gid in range(p.model.ngeom):
        gname = p.model.id2name(gid, "geom") or f"geom_{gid}"
        bid = int(p.model.geom_bodyid[gid])
        bname = p.model.id2name(bid, "body") or f"body_{bid}"
        if "target" in gname.lower() or "target" in bname.lower():
            p.model.geom_rgba[gid, 3] = 0.0
        elif bid > 0 and all(k not in gname.lower() for k in ("ground", "wall", "floor", "rail")):
            fg_ids.append(gid)
    fg_ids = np.array(fg_ids, dtype=np.int32)
    e.reset()
    seg = p.render(height=128, width=128, camera_id=cam_id, segmentation=True)
    fg_mask = np.isin(seg[..., 0], fg_ids)
    assert fg_mask.any() and (~fg_mask).any(), f"Bad fg_mask on {domain_name}/{task_name}!"
    print(f"[SMOKE OK] {domain_name}/{task_name}: cam={cam_id} ({cam_names[cam_id] if cam_names else 'default'}) | fg_frac={fg_mask.mean():.3f} | fg_ids={fg_ids.tolist()}")
    return e, cam_id, fg_ids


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


def render_composited(phys, cam_id, fg_geom_ids, bg_bank, bg_cfg, t_step, render_sz=None):
    rsz = IMG_HI if render_sz is None else render_sz
    rgb = phys.render(height=rsz, width=rsz, camera_id=cam_id).astype(np.float32) / 255.0
    seg = phys.render(height=rsz, width=rsz, camera_id=cam_id, segmentation=True)
    fg_mask = np.isin(seg[..., 0], fg_geom_ids)
    max_off = BG_CANVAS - rsz
    cx = int(round(np.clip(bg_cfg["x0"] + bg_cfg["vx"] * t_step, 0, max_off)))
    cy = int(round(np.clip(bg_cfg["y0"] + bg_cfg["vy"] * t_step, 0, max_off)))
    crop = bg_bank[bg_cfg["bg_idx"]][cy:cy + rsz, cx:cx + rsz].astype(np.float32) / 255.0
    exp = 0.78 * (1.0 + bg_cfg["exp_amp"] * math.sin(bg_cfg["exp_phase"] + bg_cfg["exp_freq"] * t_step))
    crop = np.clip(crop * exp * bg_cfg["tint"][None, None, :], 0.0, 1.0)
    comp = np.where(fg_mask[..., None], rgb, crop).transpose(2, 0, 1).astype(np.float32)
    return comp, fg_mask


def step_cam_xy(cx, cy, act2):
    nx = float(np.clip(cx + 18.0 * float(act2[0]), 0.0, float(PAD)))
    ny = float(np.clip(cy + 18.0 * float(act2[1]), 0.0, float(PAD)))
    return nx, ny


class AdaLNTransformerBlock(nn.Module):
    def __init__(self, dim: int = 256, num_heads: int = 8, act_dim: int = 2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 3), nn.GELU(), nn.Linear(dim * 3, dim))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(act_dim, dim * 6))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, a):
        s1, b1, g1, s2, b2, g2 = self.ada(a).unsqueeze(1).chunk(6, dim=-1)
        h1 = self.norm1(x) * (1.0 + s1) + b1
        attn_out, _ = self.attn(h1, h1, h1, need_weights=False)
        x = x + (0.1 + g1) * attn_out
        h2 = self.norm2(x) * (1.0 + s2) + b2
        return x + (0.1 + g2) * self.mlp(h2)


class SpatialViTWM2Frame(nn.Module):
    """Exact frozen v21 baseline architecture for apples-to-apples checkpoint loading."""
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
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        coords = torch.linspace(-1.0, 1.0, grid_sz)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, f_prev, f_cur, a_t):
        N = f_cur.shape[0]
        G = self.grid_sz
        xy = self.grid_xy.expand(N, -1, -1, -1)
        a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, G, G)
        h = self.in_proj(torch.cat([f_cur, f_cur - f_prev, xy, a_map], dim=1))
        tok = h.flatten(2).transpose(1, 2) + self.pos_emb
        a_c = a_t + self.act_emb(a_t)
        for blk in self.blocks:
            tok = blk(tok, a_c)
        return f_cur + self.out_proj(self.out_norm(tok).transpose(1, 2).reshape(N, -1, G, G))


class EgoFactorizedSpatialViTWM2Frame(nn.Module):
    """Under-the-hood Ego-Factorized World Model:
        f_next = Warp(f_cur, u_phi(a_t)) + Delta_theta(f_prev, f_cur, f_warp, a_t)
    u_phi(a_t) learns a pure 2-DOF rigid global shift in patch units (ZERO hardcoded camera calibration!).
    Delta_theta explains ONLY non-rigid local articulated deviations from global ego-motion.
    """
    def __init__(self, in_ch: int = 96, grid_sz: int = 12, dim: int = 256, depth: int = 6, num_heads: int = 8, act_dim: int = 2):
        super().__init__()
        self.grid_sz = grid_sz
        self.act_dim = act_dim
        self.ego_mlp = nn.Sequential(nn.Linear(act_dim, 64), nn.SiLU(), nn.Linear(64, 2))
        nn.init.zeros_(self.ego_mlp[2].weight)
        nn.init.zeros_(self.ego_mlp[2].bias)
        self.in_proj = nn.Sequential(nn.Conv2d(in_ch * 2 + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
        self.pos_emb = nn.Parameter(torch.randn(1, grid_sz * grid_sz, dim) * 0.02)
        self.act_emb = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, act_dim))
        self.blocks = nn.ModuleList([AdaLNTransformerBlock(dim, num_heads, act_dim) for _ in range(depth)])
        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        coords = torch.linspace(-1.0, 1.0, grid_sz)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def predict_shift(self, a_t):
        return 2.5 * torch.tanh(self.ego_mlp(a_t.float()))

    def warp_feat(self, f_cur, u_xy):
        # Perform sub-patch bilinear grid_sample in float32 for clean ego_mlp gradients
        N, _, G, _ = f_cur.shape
        scale = 2.0 / max(G - 1, 1)
        gx = self.grid_xy[:, 0].float() + u_xy[:, 0].view(N, 1, 1) * scale
        gy = self.grid_xy[:, 1].float() + u_xy[:, 1].view(N, 1, 1) * scale
        grid = torch.stack([gx, gy], dim=-1)
        return F.grid_sample(f_cur.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)

    def forward_with_parts(self, f_prev, f_cur, a_t):
        N = f_cur.shape[0]
        G = self.grid_sz
        u_xy = self.predict_shift(a_t)
        f_warp = self.warp_feat(f_cur, u_xy)
        xy = self.grid_xy.expand(N, -1, -1, -1)
        a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, G, G)
        h = self.in_proj(torch.cat([f_warp, f_cur.float() - f_prev.float(), xy, a_map], dim=1))
        tok = h.flatten(2).transpose(1, 2) + self.pos_emb
        a_c = a_t + self.act_emb(a_t)
        for blk in self.blocks:
            tok = blk(tok, a_c)
        delta = self.out_proj(self.out_norm(tok).transpose(1, 2).reshape(N, -1, G, G))
        return f_warp + delta.float(), f_warp, delta.float(), u_xy

    def forward(self, f_prev, f_cur, a_t):
        f_next, _, _, _ = self.forward_with_parts(f_prev, f_cur, a_t)
        return f_next


def get_probe_acts(act_dim: int, fast_4: bool = False, dev=None):
    d = device if dev is None else dev
    if fast_4:
        return torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=d, dtype=torch.float32)
    return torch.tensor([
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
    ], device=d, dtype=torch.float32)


@torch.no_grad()
def compute_cf_mask(model, f_prev, f_cur, fast_4=False):
    B, C, G, _ = f_cur.shape
    pa = get_probe_acts(model.act_dim, fast_4=fast_4, dev=f_cur.device)
    K = pa.shape[0]
    fp_r = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_r = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_r = pa.unsqueeze(0).expand(B, K, model.act_dim).reshape(B * K, model.act_dim)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        preds = model(fp_r, fc_r, a_r).float().reshape(B, K, C, G, G)
    sens = preds.var(dim=1).mean(dim=1, keepdim=True)
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)


@torch.no_grad()
def compute_center_crop_mask(f_cur):
    B, _, G, _ = f_cur.shape
    m = torch.zeros((B, 1, G, G), device=f_cur.device, dtype=torch.float32)
    m[:, :, 2:-2, 2:-2] = 1.0
    return m


@torch.no_grad()
def _shift_grid_sample(x, dx, dy):
    N, C, G, _ = x.shape
    lin = torch.linspace(-1.0, 1.0, G, device=x.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    scale = 2.0 / max(G - 1, 1)
    gx = xx.unsqueeze(0) + dx.view(-1, 1, 1) * scale
    gy = yy.unsqueeze(0) + dy.view(-1, 1, 1) * scale
    return F.grid_sample(x.float(), torch.stack([gx, gy], dim=-1), mode="bilinear", padding_mode="border", align_corners=True)


@torch.no_grad()
def compute_cf_mask_ego_align(model, f_prev, f_cur, max_shift=2.0, coarse_step=0.5, fine_step=0.1):
    B, C, G, _ = f_cur.shape
    pa = get_probe_acts(model.act_dim, fast_4=False, dev=f_cur.device)
    K = pa.shape[0]
    a0 = torch.zeros((B, model.act_dim), device=f_cur.device, dtype=torch.float32)
    fp_r = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_r = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_r = pa.unsqueeze(0).expand(B, K, model.act_dim).reshape(B * K, model.act_dim)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        p0 = model(f_prev, f_cur, a0).float()
        pk = model(fp_r, fc_r, a_r).float().reshape(B, K, C, G, G)
    pk_ref = pk[:, :, :, 2:-2, 2:-2]
    p0_rep = p0.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)

    c_vals = torch.arange(-max_shift, max_shift + 1e-6, coarse_step, device=f_cur.device, dtype=torch.float32)
    csy, csx = torch.meshgrid(c_vals, c_vals, indexing="ij")
    csx, csy = csx.reshape(-1), csy.reshape(-1)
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

    f_vals = torch.arange(-0.4, 0.401, fine_step, device=f_cur.device, dtype=torch.float32)
    fsy, fsx = torch.meshgrid(f_vals, f_vals, indexing="ij")
    fsx, fsy = fsx.reshape(-1), fsy.reshape(-1)
    base_dx, base_dy = best_dx.clone(), best_dy.clone()
    for si in range(len(fsx)):
        cdx, cdy = base_dx + fsx[si], base_dy + fsy[si]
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
def compute_ego_res_mask(model: EgoFactorizedSpatialViTWM2Frame, f_prev, f_cur, fast_4=False):
    """ZERO-OVERHEAD counterfactual variance on local residual Delta_theta ONLY (full 12x12 grid, NO center-crop hack!)."""
    B, C, G, _ = f_cur.shape
    pa = get_probe_acts(model.act_dim, fast_4=fast_4, dev=f_cur.device)
    K = pa.shape[0]
    fp_r = f_prev.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    fc_r = f_cur.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
    a_r = pa.unsqueeze(0).expand(B, K, model.act_dim).reshape(B * K, model.act_dim)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        _, _, deltas, _ = model.forward_with_parts(fp_r, fc_r, a_r)
    deltas = deltas.float().reshape(B, K, C, G, G)
    sens = deltas.var(dim=1).mean(dim=1, keepdim=True)
    return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)


@torch.no_grad()
def refresh_cached_ego_masks(model, sf_tr_fp16, chunk=96):
    model.eval()
    N_ep, Tp1, C, G, _ = sf_tr_fp16.shape
    fp_all = sf_tr_fp16[:, :-1].reshape(-1, C, G, G)
    fc_all = sf_tr_fp16[:, 1:].reshape(-1, C, G, G)
    out = torch.empty((fp_all.shape[0], 1, G, G), device=device, dtype=torch.float16)
    for i in range(0, fp_all.shape[0], chunk):
        out[i:i + chunk] = compute_ego_res_mask(model, fp_all[i:i + chunk].float(), fc_all[i:i + chunk].float(), fast_4=True).half()
    out = out.reshape(N_ep, Tp1 - 1, 1, G, G)
    model.train()
    return torch.cat([out[:, :1], out], dim=1)


def train_or_load_ego_wm(ckpt_path, seed, sf_tr, ac_tr_gpu, ep_len, pm, pp, pca_scale,
                         lambda_l1=LAMBDA_L1, use_cf=False, cf_alpha=8.0, epochs=35,
                         roll_h=3, warmup_ep=7, refresh_every=7, batch_eps=16, samples_per_ep=4):
    model = EgoFactorizedSpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model_state"])
        model.eval()
        print(f"  [RESUME] Loaded {os.path.basename(ckpt_path)} (train_sec={ck.get('train_sec')}, params={count_params_m(model):.3f}M)")
        return model, float(ck.get("train_sec", 0.0))

    torch.cuda.synchronize()
    t_run = time.time()
    set_seed(seed)
    n_tr = sf_tr.shape[0]
    opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cached_masks = None
    for ep in range(epochs):
        if use_cf and ep >= warmup_ep and ((ep - warmup_ep) % refresh_every == 0):
            cached_masks = refresh_cached_ego_masks(model, sf_tr)
        model.train()
        perm = torch.randperm(n_tr, device=device)
        ep_mse = 0.0
        ep_l1 = 0.0
        n_steps = 0
        for i in range(0, n_tr, batch_eps):
            idx = perm[i:i + batch_eps]
            seq = sf_tr[idx]
            act = ac_tr_gpu[idx]
            B = seq.shape[0]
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
            step_mse = 0.0
            step_l1 = 0.0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(roll_h):
                    a_h = act[bi, ts + h].reshape(-1, 2)
                    tgt = seq[bi, ts + h + 1].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ).float()
                    f_next, _, delta, _ = model.forward_with_parts(f_prev, f_cur, a_h)
                    e2 = (f_next - tgt) ** 2
                    if w_m is not None:
                        e2 = e2 * w_m
                    mse_h = e2.mean()
                    l1_h = delta.abs().mean()
                    loss = loss + (mse_h + lambda_l1 * l1_h) / roll_h
                    step_mse += float(mse_h.detach().item()) / roll_h
                    step_l1 += float(l1_h.detach().item()) / roll_h
                    f_prev, f_cur = f_cur, f_next
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep+1} in {ckpt_path}: {loss}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_mse += step_mse
            ep_l1 += step_l1
            n_steps += 1
        sched.step()
        if (ep + 1) in (1, 10, 20, 30, epochs):
            with torch.no_grad():
                u_px = model.predict_shift(torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device)).cpu().numpy()
            print(f"    [{os.path.basename(ckpt_path)}] ep {ep+1:2d}/{epochs} | mse={ep_mse/n_steps:.4f} l1={ep_l1/n_steps:.4f} | u(+x)={u_px[0].round(3)} u(+y)={u_px[1].round(3)} ({time.time()-t_run:.1f}s)")
    torch.cuda.synchronize()
    tr_sec = round(time.time() - t_run, 1)
    torch.save({
        "model_state": model.state_dict(),
        "pm": pm.cpu(),
        "pp": pp.cpu(),
        "pca_scale": float(pca_scale),
        "train_sec": tr_sec,
        "params_M": count_params_m(model),
        "lambda_l1": lambda_l1,
        "use_cf": use_cf,
    }, ckpt_path)
    model.eval()
    return model, tr_sec


def sample_corr_noise(n, horizon, act_dim, beta=0.65, dev=None):
    d = device if dev is None else dev
    eps = torch.randn(n, horizon, act_dim, device=d)
    out = torch.empty_like(eps)
    scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
    out[:, 0] = eps[:, 0]
    for h in range(1, horizon):
        out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
    return out


@torch.no_grad()
def plan_mppi_v21b(model, f_prev, f_cur, f_goal, m_goal, mask_mode, state_dict,
                   horizon=10, n_samples=128, iters=3, term_weights=None, beta=0.65, init_std=0.70):
    act_dim = model.act_dim
    dev = f_cur.device
    mu = (torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
          if state_dict.get("prev_mu") is not None else torch.zeros(horizon, act_dim, device=dev))
    std = torch.full((horizon, act_dim), init_std, device=dev)
    if mask_mode == "center_crop":
        w_m = compute_center_crop_mask(f_cur)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
    elif mask_mode == "ego_res":
        m_cur = compute_ego_res_mask(model, f_prev, f_cur, fast_4=False)
        w_m = ((0.45 * m_cur + m_goal).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
    else:
        w_m = None
    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    best_seq = mu.clone()
    best_val = float("inf")
    for it in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
        if it > 0:
            acts[0] = best_seq
        fp, fc = fp0, fc0
        cost = torch.zeros(n_samples, device=dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                fn = model(fp, fc, acts[:, h])
                fp, fc = fc, fn
                wh = term_weights[h]
                if wh > 0.0:
                    diff = (fc.float() - fg).abs()
                    if w_m is not None:
                        diff = diff * w_m
                    cost = cost + wh * diff.mean(dim=(1, 2, 3))
        mi = int(torch.argmin(cost).item())
        if float(cost[mi].item()) < best_val:
            best_val = float(cost[mi].item())
            best_seq = acts[mi].clone()
        cn = (cost - cost.min()) / (cost.std() + 1e-6)
        weights = F.softmax(-cn / 0.35, dim=0)
        mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
        std = torch.sqrt((weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0) + 1e-4).clamp(min=0.06, max=0.80)
    state_dict["prev_mu"] = mu.detach().clone()
    return mu[0].cpu().numpy()


def score_mask_dict(label, mfn, model, sf_te_g, fg12):
    cv_i, bv_i, cv_f, bv_f = [], [], [], []
    with torch.no_grad():
        for t_i in [3, 8, 13, 18, 22]:
            mb = mfn(model, sf_te_g[:, t_i - 1].float(), sf_te_g[:, t_i].float())[:, 0].cpu().numpy()
            for ep in range(E_TE):
                fm_f = fg12[ep, t_i] > 0.20
                bm_f = fg12[ep, t_i] < 0.05
                if fm_f.any() and bm_f.any():
                    cv_f.append(float(mb[ep][fm_f].mean()))
                    bv_f.append(float(mb[ep][bm_f].mean()))
                fm_i = fm_f[2:-2, 2:-2]
                bm_i = bm_f[2:-2, 2:-2]
                mi = mb[ep][2:-2, 2:-2]
                if fm_i.any() and bm_i.any():
                    cv_i.append(float(mi[fm_i].mean()))
                    bv_i.append(float(mi[bm_i].mean()))
    ci, bi = float(np.mean(cv_i)), float(np.mean(bv_i))
    cf, bf = float(np.mean(cv_f)), float(np.mean(bv_f))
    return {
        "arm_mask": label,
        "ctrl_int8": round(ci, 4),
        "bg_int8": round(bi, 4),
        "bg_to_ctrl_int8": round(bi / (ci + 1e-8), 4),
        "ctrl_full12": round(cf, 4),
        "bg_full12": round(bf, 4),
        "bg_to_ctrl_full12": round(bf / (cf + 1e-8), 4),
    }


def main():
    t0_all = time.time()
    print(f"=== v21B LOCAL EGO-FACTORIZED BENCHMARK (RTX 5070 Ti, {amp_dtype}) ===")
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

    # Load shared photo bank + frozen v21 Layer-6 PCA basis + frozen v21 seed-0 checkpoint
    bg_path = os.path.join(OUT_DIR, "v19_natural_bgs_300.npz")
    z_bg = np.load(bg_path)
    train_bgs, val_bgs = z_bg["train_bgs"], z_bg["val_bgs"]
    print(f"Loaded photo bank: train={train_bgs.shape}, val={val_bgs.shape}")

    pck6 = torch.load(os.path.join(OUT_DIR, "v21_pca96.pt"), map_location=device, weights_only=False)
    pm6, pp6, sc6 = pck6["pm"].float().to(device), pck6["pp"].float().to(device), float(pck6["pca_scale"])
    print(f"Loaded frozen v21 Layer-6 PCA-96 basis (scale={sc6:.4f})")

    env_e, cam_e, fg_e = inspect_dm_domain("reacher", "hard")
    phys_e = env_e.physics

    def e_reset(q0, q1):
        with phys_e.reset_context():
            phys_e.data.qpos[0] = float(q0)
            phys_e.data.qpos[1] = float(q1)
            phys_e.data.qvel[:] = 0.0
        phys_e.forward()
        tip = phys_e.named.data.geom_xpos["finger", :2]
        return np.array([math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1), float(tip[0]), float(tip[1])], dtype=np.float32)

    def e_step(act2):
        for _ in range(E_REP):
            env_e.step(np.clip(act2, -1.0, 1.0))
        q0, q1 = float(phys_e.data.qpos[0]), float(phys_e.data.qpos[1])
        tip = phys_e.named.data.geom_xpos["finger", :2]
        return np.array([math.cos(q0), math.sin(q0), math.cos(q1), math.sin(q1), float(tip[0]), float(tip[1])], dtype=np.float32)

    def render_moving_cam(bank, bg_cfg, t_step, cx, cy):
        big, fg_big = render_composited(phys_e, cam_e, fg_e, bank, bg_cfg, t_step, render_sz=RSZ)
        ix = int(round(np.clip(cx, 0, PAD)))
        iy = int(round(np.clip(cy, 0, PAD)))
        return big[:, iy:iy + IMG_HI, ix:ix + IMG_HI], fg_big[iy:iy + IMG_HI, ix:ix + IMG_HI]

    # Exact v21 trajectory generation (rng=20262100)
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
        burst = 0
        ba = np.zeros(2, dtype=np.float32)
        for t in range(E_LEN):
            if burst <= 0:
                ba = rng_e.uniform(-1.0, 1.0, size=2).astype(np.float32)
                burst = int(rng_e.integers(2, 6))
            act = np.clip(ba + rng_e.normal(0.0, 0.18, size=2), -1.0, 1.0).astype(np.float32)
            burst -= 1
            e_acts[e, t] = act
            e_step(act)
            cx, cy = step_cam_xy(cx, cy, act)
            e_qpos[e, t + 1] = phys_e.data.qpos[:2].copy()
            e_cxy[e, t + 1] = [cx, cy]

    def render_e_ep(e, with_masks=False):
        bank = train_bgs if e < E_TR else val_bgs
        cfg = e_bgs[e]
        ims, mks = [], []
        for t in range(E_LEN + 1):
            e_reset(e_qpos[e, t, 0], e_qpos[e, t, 1])
            im, mk = render_moving_cam(bank, cfg, t, e_cxy[e, t, 0], e_cxy[e, t, 1])
            ims.append(im)
            if with_masks:
                mks.append(mk)
        return (np.stack(ims), np.stack(mks)) if with_masks else np.stack(ims)

    # Load frozen DINOv2-base
    print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_12(frames_336_np, pm, pp, pca_scale, dino_layer):
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[dino_layer][:, 1:]
        g24 = (((o24.float() - pm) @ pp) / pca_scale).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

    # Fit/load Layer-4 PCA-96 basis
    pca4_path = os.path.join(OUT_DIR, "v21b_pca96_L4.pt")
    if os.path.exists(pca4_path):
        pck4 = torch.load(pca4_path, map_location=device, weights_only=False)
        pm4, pp4, sc4 = pck4["pm"].float().to(device), pck4["pp"].float().to(device), float(pck4["pca_scale"])
        print(f"Loaded cached Layer-4 PCA-96 basis (scale={sc4:.4f})")
    else:
        samp = []
        with torch.no_grad():
            for e in range(0, E_TR, 25):
                x336 = torch.from_numpy(render_e_ep(e, False)).to(device=device, dtype=amp_dtype)
                o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[4][:, 1:].reshape(-1, 768).float()
                samp.append(o24[torch.randperm(o24.shape[0], device=device)[:900]])
            X_s = torch.cat(samp, dim=0)
            pm4 = X_s.mean(dim=0, keepdim=True)
            _, _, V = torch.pca_lowrank(X_s - pm4, q=PCA_DIM, center=False)
            pp4 = V[:, :PCA_DIM].contiguous()
            sc4 = float(((X_s - pm4) @ pp4).std().item()) + 1e-6
        torch.save({"pm": pm4.cpu(), "pp": pp4.cpu(), "pca_scale": sc4}, pca4_path)
        print(f"Fit & cached Layer-4 PCA-96 basis (scale={sc4:.4f})")

    # Single-pass dual-layer extraction into pinned CPU fp16 (~750 MB each -> zero VRAM pressure!)
    sf_L6 = torch.empty((E_TOT, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), dtype=torch.float16).pin_memory()
    sf_L4 = torch.empty((E_TOT, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), dtype=torch.float16).pin_memory()
    e_fg12 = np.zeros((E_TE, E_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
    t_ex = time.time()
    print(f"Single-pass dual-layer extraction (L4 + L6) for {E_TOT} moving-cam episodes...")
    with torch.no_grad():
        for e in range(0, E_TOT, 4):
            bs = min(4, E_TOT - e)
            ims = []
            for k in range(bs):
                ek = e + k
                if ek >= E_TR:
                    imk, mk = render_e_ep(ek, True)
                    ims.append(imk)
                    e_fg12[ek - E_TR] = F.avg_pool2d(torch.from_numpy(mk.astype(np.float32)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze(1).numpy()
                else:
                    ims.append(render_e_ep(ek, False))
            x336 = torch.from_numpy(np.concatenate(ims, axis=0)).to(device=device, dtype=amp_dtype)
            hs = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states
            for lyr, pm, pp, sc, dst in [(6, pm6, pp6, sc6, sf_L6), (4, pm4, pp4, sc4, sf_L4)]:
                o24 = hs[lyr][:, 1:]
                g24 = (((o24.float() - pm) @ pp) / sc).reshape(bs * (E_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
                dst[e:e + bs].copy_(F.avg_pool2d(g24, 2, 2).reshape(bs, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half(), non_blocking=True)
            if (e + bs) % 200 == 0 or (e + bs) == E_TOT:
                torch.cuda.synchronize()
                print(f"  extracted {e+bs}/{E_TOT} ({time.time()-t_ex:.1f}s)")
    print(f"Dual-layer extraction complete in {time.time()-t_ex:.1f}s")

    e_ac_tr = torch.from_numpy(e_acts[:E_TR]).to(device=device, dtype=torch.float32)

    # Load frozen v21 seed-0 baseline
    v21_base = SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
    ck_v21 = torch.load(os.path.join(OUT_DIR, "v21_moving_cam_6L_seed0.pt"), map_location="cpu", weights_only=False)
    v21_base.load_state_dict(ck_v21["model_state"])
    v21_base.eval()
    print(f"Loaded frozen v21_moving_cam_6L_seed0.pt ({count_params_m(v21_base):.3f}M)")

    flow_csv = os.path.join(OUT_DIR, "local_v21b_ego_flow_audit.csv")
    mask_csv = os.path.join(OUT_DIR, "local_v21b_mask_audit.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v21b_mppi.csv")
    done_flow = load_done_keys(flow_csv, ["arm"])
    done_mask = load_done_keys(mask_csv, ["arm_mask"])
    done_mppi = load_done_keys(mppi_csv, ["controller"])

    # Exact v21 20-goal moving-camera MPPI task suite (rng=20262120)
    E_TW10 = [0.0, 0.0, 0.0, 0.0, 0.20, 0.40, 0.70, 1.10, 1.70, 3.50]
    eg_rng = np.random.default_rng(20262120)
    e_tasks, e_gframes = [], []
    while len(e_tasks) < 20:
        st0 = e_reset(float(eg_rng.uniform(-math.pi, math.pi)), float(eg_rng.uniform(-2.2, 2.2)))
        qi = phys_e.data.qpos[:2].copy()
        td = eg_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for _ in range(12):
            stg = e_step(np.clip(td + eg_rng.normal(0.0, 0.20, size=2), -1.0, 1.0))
        qg = phys_e.data.qpos[:2].copy()
        if float(np.linalg.norm(st0[4:6] - stg[4:6])) >= 0.14:
            cl = sample_bg_motion(eg_rng, len(val_bgs))
            cg = sample_bg_motion(eg_rng, len(val_bgs))
            while cg["bg_idx"] == cl["bg_idx"]:
                cg["bg_idx"] = int(eg_rng.integers(0, len(val_bgs)))
            e_tasks.append((qi, qg, stg, cl, cg))
            e_reset(qg[0], qg[1])
            ig, _ = render_moving_cam(val_bgs, cg, 0, PAD / 2, PAD / 2)
            e_gframes.append(ig)
    e_gframes = np.stack(e_gframes)
    e_gf12_L6 = encode_12(e_gframes, pm6, pp6, sc6, 6)
    e_gf12_L4 = encode_12(e_gframes, pm4, pp4, sc4, 4)

    def run_mppi_eval(cname, mdl, lyr, mask_mode):
        if (cname,) in done_mppi:
            print(f"  [RESUME] Skip MPPI {cname}")
            return
        pm_, pp_, sc_ = (pm6, pp6, sc6) if lyr == 6 else (pm4, pp4, sc4)
        gf = e_gf12_L6 if lyr == 6 else e_gf12_L4
        if mask_mode == "ego_res":
            gm = compute_ego_res_mask(mdl, gf, gf, fast_4=False)
        else:
            gm = None
        torch.cuda.synchronize()
        tc = time.time()
        itd, ftd, fje = [], [], []
        for idx, (qi, qg, stg, cl, cg) in enumerate(e_tasks):
            st = e_reset(qi[0], qi[1])
            d0 = float(np.linalg.norm(st[4:6] - stg[4:6]))
            itd.append(d0)
            hd = [d0]
            cx, cy = PAD / 2.0, PAD / 2.0
            fr0, _ = render_moving_cam(val_bgs, cl, 0, cx, cy)
            fp = encode_12(fr0[None], pm_, pp_, sc_, lyr)
            fc = fp.clone()
            pst = {}
            for t in range(20):
                act = plan_mppi_v21b(mdl, fp, fc, gf[idx:idx + 1], gm[idx:idx + 1] if gm is not None else None,
                                     mask_mode, pst, horizon=10, term_weights=E_TW10)
                st = e_step(act)
                cx, cy = step_cam_xy(cx, cy, act)
                hd.append(float(np.linalg.norm(st[4:6] - stg[4:6])))
                frn, _ = render_moving_cam(val_bgs, cl, t + 1, cx, cy)
                fp, fc = fc, encode_12(frn[None], pm_, pp_, sc_, lyr)
            ftd.append(hd[-1])
            e0 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[0] - qg[0]), math.cos(phys_e.data.qpos[0] - qg[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[1] - qg[1]), math.cos(phys_e.data.qpos[1] - qg[1]))))
            fje.append(0.5 * (e0 + e1))
        torch.cuda.synchronize()
        esec = round(time.time() - tc, 1)
        mi, mf = float(np.mean(itd) * 100.0), float(np.mean(ftd) * 100.0)
        row = {
            "controller": cname,
            "layer": lyr,
            "params_M": count_params_m(mdl),
            "mppi_eval_sec": esec,
            "init_tip_dist_cm": round(mi, 2),
            "final_tip_dist_cm": round(mf, 2),
            "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
            "final_joint_err_deg": round(float(np.mean(fje)), 2),
        }
        print("  [MPPI]", row)
        append_csv_row(mppi_csv, row)

    # ---- Layer 6: Frozen v21 baseline audits + ego_L6_l1 ----
    print("\n--- LAYER 6: Frozen v21 Audits + ego_L6_l1 ---")
    sf_tr_g = sf_L6[:E_TR].to(device)
    sf_te_g = sf_L6[E_TR:].to(device)
    for lbl, fn in [
        ("v21_M_naive", compute_cf_mask),
        ("v21_M_ego_align", compute_cf_mask_ego_align),
        ("v21_M_center_crop", lambda _m, _fp, fc: compute_center_crop_mask(fc)),
    ]:
        if (lbl,) not in done_mask:
            r = score_mask_dict(lbl, fn, v21_base, sf_te_g, e_fg12)
            print("  [MASK]", r)
            append_csv_row(mask_csv, r)

    # Save visual mask maps for episodes [0, 12, 25, 42] at t=10
    vis_eps = [0, 12, 25, 42]
    vis_rgbs = {}
    vis_masks = {}
    with torch.no_grad():
        for er in vis_eps:
            ea = E_TR + er
            tv = 10
            e_reset(e_qpos[ea, tv, 0], e_qpos[ea, tv, 1])
            rgb, _ = render_moving_cam(val_bgs, e_bgs[ea], tv, e_cxy[ea, tv, 0], e_cxy[ea, tv, 1])
            vis_rgbs[er] = rgb.transpose(1, 2, 0)
            mk = compute_cf_mask_ego_align(v21_base, sf_te_g[er:er + 1, tv - 1].float(), sf_te_g[er:er + 1, tv].float())
            vis_masks[("v21 M_ego_align", er)] = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()

    run_mppi_eval("v21_center_crop_only", v21_base, 6, "center_crop")
    v21_base.cpu()
    del v21_base

    # Train ego_L6_l1
    ego_L6, _ = train_or_load_ego_wm(os.path.join(OUT_DIR, "v21b_ego_L6_l1_seed0.pt"), SEED,
                                     sf_tr_g, e_ac_tr, E_LEN, pm6, pp6, sc6, lambda_l1=LAMBDA_L1, use_cf=False)
    if ("ego_L6_l1",) not in done_flow:
        with torch.no_grad():
            pa4 = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=device)
            u4 = ego_L6.predict_shift(pa4).cpu().numpy()
        frow = {
            "arm": "ego_L6_l1", "gt_shift_patch": round(GT_SHIFT_PATCH, 4),
            "ux_pos": round(float(u4[0, 0]), 4), "uy_pos": round(float(u4[0, 1]), 4),
            "ux_neg": round(float(u4[1, 0]), 4), "uy_neg": round(float(u4[1, 1]), 4),
            "vx_pos": round(float(u4[2, 0]), 4), "vy_pos": round(float(u4[2, 1]), 4),
            "vx_neg": round(float(u4[3, 0]), 4), "vy_neg": round(float(u4[3, 1]), 4),
            "mean_axis_mag": round(float(np.mean([abs(u4[0, 0]), abs(u4[1, 0]), abs(u4[2, 1]), abs(u4[3, 1])])), 4),
        }
        print("  [EGO-FLOW]", frow)
        append_csv_row(flow_csv, frow)
    if ("ego_L6_l1_M_ego_res",) not in done_mask:
        r = score_mask_dict("ego_L6_l1_M_ego_res", compute_ego_res_mask, ego_L6, sf_te_g, e_fg12)
        print("  [MASK]", r)
        append_csv_row(mask_csv, r)
    with torch.no_grad():
        for er in vis_eps:
            mk = compute_ego_res_mask(ego_L6, sf_te_g[er:er + 1, 9].float(), sf_te_g[er:er + 1, 10].float())
            vis_masks[("ego_L6 M_ego_res", er)] = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    run_mppi_eval("ego_L6_l1_mppi", ego_L6, 6, "ego_res")
    del ego_L6, sf_tr_g, sf_te_g
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Layer 4: ego_L4_l1 & ego_L4_l1_cf ----
    print("\n--- LAYER 4: ego_L4_l1 + ego_L4_l1_cf ---")
    sf_tr_g = sf_L4[:E_TR].to(device)
    sf_te_g = sf_L4[E_TR:].to(device)
    for arm, use_cf, m_lbl, v_lbl, mp_lbl in [
        ("ego_L4_l1", False, "ego_L4_l1_M_ego_res", "ego_L4 M_ego_res", "ego_L4_l1_mppi"),
        ("ego_L4_l1_cf", True, "ego_L4_l1_cf_M_ego_res", "ego_L4_cf M_ego_res", "ego_L4_l1_cf_mppi"),
    ]:
        mdl, _ = train_or_load_ego_wm(os.path.join(OUT_DIR, f"v21b_{arm}_seed0.pt"), SEED,
                                      sf_tr_g, e_ac_tr, E_LEN, pm4, pp4, sc4, lambda_l1=LAMBDA_L1, use_cf=use_cf)
        if (arm,) not in done_flow:
            with torch.no_grad():
                pa4 = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=device)
                u4 = mdl.predict_shift(pa4).cpu().numpy()
            frow = {
                "arm": arm, "gt_shift_patch": round(GT_SHIFT_PATCH, 4),
                "ux_pos": round(float(u4[0, 0]), 4), "uy_pos": round(float(u4[0, 1]), 4),
                "ux_neg": round(float(u4[1, 0]), 4), "uy_neg": round(float(u4[1, 1]), 4),
                "vx_pos": round(float(u4[2, 0]), 4), "vy_pos": round(float(u4[2, 1]), 4),
                "vx_neg": round(float(u4[3, 0]), 4), "vy_neg": round(float(u4[3, 1]), 4),
                "mean_axis_mag": round(float(np.mean([abs(u4[0, 0]), abs(u4[1, 0]), abs(u4[2, 1]), abs(u4[3, 1])])), 4),
            }
            print("  [EGO-FLOW]", frow)
            append_csv_row(flow_csv, frow)
        if (m_lbl,) not in done_mask:
            r = score_mask_dict(m_lbl, compute_ego_res_mask, mdl, sf_te_g, e_fg12)
            print("  [MASK]", r)
            append_csv_row(mask_csv, r)
        with torch.no_grad():
            for er in vis_eps:
                mk = compute_ego_res_mask(mdl, sf_te_g[er:er + 1, 9].float(), sf_te_g[er:er + 1, 10].float())
                vis_masks[(v_lbl, er)] = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        run_mppi_eval(mp_lbl, mdl, 4, "ego_res")
        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    del sf_tr_g, sf_te_g, sf_L4, sf_L6, env_e
    gc.collect()
    torch.cuda.empty_cache()

    # ---- High-Res Mask Comparison Figure ----
    row_labels = ["v21 M_ego_align", "ego_L6 M_ego_res", "ego_L4 M_ego_res", "ego_L4_cf M_ego_res"]
    fig, axes = plt.subplots(5, 4, figsize=(15.5, 18.0))
    fig.suptitle("JEPA v21B (Ego-Factorized Warp + Sparse Delta_theta): Full 12x12 Masks vs v21 Post-Hoc Align", fontsize=13, fontweight="bold")
    for ci, er in enumerate(vis_eps):
        axes[0, ci].imshow(vis_rgbs[er])
        axes[0, ci].set_title(f"Moving-Cam Ep {er}")
        axes[0, ci].axis("off")
        for ri, rlbl in enumerate(row_labels, 1):
            axes[ri, ci].imshow(vis_rgbs[er] * 0.25)
            axes[ri, ci].imshow(vis_masks[(rlbl, er)], cmap="inferno", alpha=0.82, vmin=0.0, vmax=1.0)
            axes[ri, ci].set_title(rlbl)
            axes[ri, ci].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(os.path.join(OUT_DIR, "local_v21b_ego_masks.png"), dpi=140)
    plt.close(fig)

    # ---- Clean 3-Panel Dashboard (zero legend overlap!) ----
    df_fl = pd.read_csv(flow_csv)
    df_mk = pd.read_csv(mask_csv)
    df_mp = pd.read_csv(mppi_csv)

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.8))
    fig.suptitle("JEPA v21B: Ego-Factorized World Model & Center-Crop Confound Audit (Moving-Cam reacher-hard, Seed 0)", fontsize=13, fontweight="bold")

    # Panel 1: Learned Ego-Flow magnitude vs GT 0.643 patches
    axes[0].bar(df_fl["arm"], df_fl["mean_axis_mag"], color=["#264653", "#2a9d8f", "#0f766e"], edgecolor="#111827")
    axes[0].axhline(GT_SHIFT_PATCH, color="#dc2626", linestyle="--", linewidth=2, label=f"GT shift={GT_SHIFT_PATCH:.3f}")
    axes[0].set_ylim(0, max(0.85, float(df_fl["mean_axis_mag"].max()) * 1.25))
    axes[0].set_title("Learned Ego-Flow Axis Mag (patches)")
    axes[0].tick_params(axis="x", rotation=15, labelsize=9)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), frameon=True, fontsize=8.5)
    axes[0].grid(axis="y", alpha=0.35)

    # Panel 2: BG/Ctrl Ratio (int8 vs full12)
    x = np.arange(len(df_mk))
    w = 0.36
    axes[1].bar(x - w / 2, df_mk["bg_to_ctrl_int8"], width=w, color="#f4a261", edgecolor="#111827", label="int8 [2:-2]")
    axes[1].bar(x + w / 2, df_mk["bg_to_ctrl_full12"], width=w, color="#2a9d8f", edgecolor="#111827", label="full12 (all)")
    axes[1].axhline(0.15, color="#dc2626", linestyle="--", linewidth=1.8, label="target<=0.15")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_mk["arm_mask"], rotation=22, ha="right", fontsize=8)
    axes[1].set_ylim(0, max(1.05, float(df_mk[["bg_to_ctrl_int8", "bg_to_ctrl_full12"]].max().max()) * 1.25))
    axes[1].set_title("BG/Ctrl Ratio: int8 vs full12 (↓)")
    axes[1].legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=True, fontsize=7.5)
    axes[1].grid(axis="y", alpha=0.35)

    # Panel 3: Moving-Cam MPPI vs frozen v21 seed-0 baselines
    ref_rows = pd.DataFrame([
        {"controller": "v21_raw_s0*", "tip_dist_reduction_pct": 19.12},
        {"controller": "v21_naive_s0*", "tip_dist_reduction_pct": 24.08},
        {"controller": "v21_ego_align_s0*", "tip_dist_reduction_pct": 29.13},
    ])
    mp_plot = pd.concat([ref_rows, df_mp[["controller", "tip_dist_reduction_pct"]]], ignore_index=True)
    cols = ["#94a3b8", "#f4a261", "#e76f51", "#64748b", "#264653", "#2a9d8f", "#0f766e"][:len(mp_plot)]
    axes[2].bar(mp_plot["controller"], mp_plot["tip_dist_reduction_pct"], color=cols, edgecolor="#111827")
    axes[2].set_ylim(0, max(45.0, float(mp_plot["tip_dist_reduction_pct"].max()) * 1.25))
    axes[2].set_title("Moving-Cam MPPI Tip Dist Red % (↑)\n(*=frozen v21 seed-0 ref)")
    axes[2].tick_params(axis="x", rotation=22, labelsize=8)
    for xi, val in enumerate(mp_plot["tip_dist_reduction_pct"]):
        axes[2].text(xi, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    axes[2].grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "local_v21b_dashboard.png"), dpi=140)
    plt.close(fig)

    print(f"\n=== v21B COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===")
    print("\n[EGO-FLOW AUDIT]\n", df_fl.to_string(index=False))
    print("\n[MASK AUDIT]\n", df_mk.to_string(index=False))
    print("\n[MPPI AUDIT]\n", df_mp.to_string(index=False))


if __name__ == "__main__":
    main()
