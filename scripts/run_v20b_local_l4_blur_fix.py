"""JEPA v20B (Local RTX 5070 Ti — Zero-Retraining Real-DINOv2 Test of Priority #12's
`L4_blur_early_sharp_late` Fix on Frozen Colab v20 Layer-4 Checkpoints).

Evaluates 4 runs over the EXACT v20 real panning photos + 2 spinning orange decoys
`rotation_stress_10` benchmark (rng=20262090):
  1. L4_raw_L1_parity         (seed 0 — verifies local parity vs Colab v20 L4 seed 0)
  2. L4_blur_early_sharp_late (seeds 0, 1, 2 — exact 3-seed paired test vs Colab v20 L4/L6 & Gate U3)

Outputs in results_v20b/:
  - local_v20b_episodes.csv
  - local_v20b_mppi.csv
  - local_v20b_dashboard.png
"""

import csv
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymunk
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel

OUT_DIR = "results_v20b"
CKPT_DIR = os.path.join("results_v20", "checkpoints")
V20_MPPI_CSV = os.path.join("results_v20", "colab_v20_mppi.csv")
os.makedirs(OUT_DIR, exist_ok=True)

DINO_MODEL_ID = "facebook/dinov2-base"
DINO_LAYER = 4
IMG_HI = 336
BG_CANVAS = 460
PCA_DIM = 96
GRID_SZ = 12
ARENA_HALF = 1.80
AGENT_LIMIT = 1.55
STEP_SCALE = 0.28
DT_STEP = 0.20
SUBSTEPS = 10
AGENT_RAD = 0.17
MARGIN = int(round(12 * IMG_HI / 224.0))
T_BAR_LOCAL = np.array([[-0.42, 0.12], [0.42, 0.12], [0.42, 0.34], [-0.42, 0.34]], dtype=np.float32)
T_STEM_LOCAL = np.array([[-0.12, -0.44], [0.12, -0.44], [0.12, 0.12], [-0.12, 0.12]], dtype=np.float32)
DEC1_A = np.array([[-0.30, 0.05], [0.30, 0.05], [0.30, 0.24], [-0.30, 0.24]], dtype=np.float32)
DEC1_B = np.array([[-0.30, -0.28], [-0.10, -0.28], [-0.10, 0.05], [-0.30, 0.05]], dtype=np.float32)
DEC2_A = np.array([[-0.32, -0.11], [0.02, -0.11], [0.02, 0.11], [-0.32, 0.11]], dtype=np.float32)
DEC2_B = np.array([[0.02, -0.11], [0.32, -0.11], [0.32, 0.11], [0.02, 0.11]], dtype=np.float32)

TERM_WEIGHTS_12 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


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


class PushTWorld:
    def __init__(self, ax, ay, tx, ty, theta):
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = 0.02
        w = ARENA_HALF
        for p1, p2 in [((-w, -w), (w, -w)), ((w, -w), (w, w)), ((w, w), (-w, w)), ((-w, w), (-w, -w))]:
            seg = pymunk.Segment(self.space.static_body, p1, p2, 0.05)
            seg.elasticity = 0.2
            seg.friction = 0.5
            self.space.add(seg)
        mass = 1.0
        self.t_body = pymunk.Body(mass, pymunk.moment_for_box(mass, (0.84, 0.78)))
        self.t_body.position = (float(tx), float(ty))
        self.t_body.angle = float(theta)
        bsh = pymunk.Poly(self.t_body, [tuple(p) for p in T_BAR_LOCAL])
        ssh = pymunk.Poly(self.t_body, [tuple(p) for p in T_STEM_LOCAL])
        for sh in (bsh, ssh):
            sh.friction = 0.65
            sh.elasticity = 0.10
        self.space.add(self.t_body, bsh, ssh)
        self.agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.agent_body.position = (float(ax), float(ay))
        ash = pymunk.Circle(self.agent_body, AGENT_RAD)
        ash.friction = 0.65
        ash.elasticity = 0.05
        self.space.add(self.agent_body, ash)

    def get_state(self):
        ax, ay = self.agent_body.position
        tx, ty = self.t_body.position
        th = self.t_body.angle
        return np.array([ax, ay, tx, ty, math.cos(th), math.sin(th)], dtype=np.float32)

    def step(self, action):
        ax, ay = self.agent_body.position
        tx = float(np.clip(ax + float(action[0]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
        ty = float(np.clip(ay + float(action[1]) * STEP_SCALE, -AGENT_LIMIT, AGENT_LIMIT))
        self.agent_body.velocity = ((tx - ax) / DT_STEP, (ty - ay) / DT_STEP)
        for _ in range(SUBSTEPS):
            self.space.step(DT_STEP / SUBSTEPS)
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
        dec[t, :, :2] = pos
        dec[t, :, 2] = th
        pos = pos + vel
        for k in range(2):
            for c in range(2):
                if pos[k, c] > 1.45 or pos[k, c] < -1.45:
                    vel[k, c] = -vel[k, c]
                    pos[k, c] = np.clip(pos[k, c], -1.45, 1.45)
        th = th + omega
    return dec


def world_to_px336(xy):
    span = IMG_HI - 2 * MARGIN
    return np.stack([
        MARGIN + (xy[..., 0] + ARENA_HALF) / (2 * ARENA_HALF) * span,
        MARGIN + (ARENA_HALF - xy[..., 1]) / (2 * ARENA_HALF) * span,
    ], axis=-1)


def render_adv_pusht(state6, decoy_2x3, bg_bank, bg_cfg, t_step):
    max_off = BG_CANVAS - IMG_HI
    cx = int(round(np.clip(bg_cfg["x0"] + bg_cfg["vx"] * t_step, 0, max_off)))
    cy = int(round(np.clip(bg_cfg["y0"] + bg_cfg["vy"] * t_step, 0, max_off)))
    crop = bg_bank[bg_cfg["bg_idx"]][cy:cy + IMG_HI, cx:cx + IMG_HI].astype(np.float32) / 255.0
    exp = 0.72 * (1.0 + bg_cfg["exp_amp"] * math.sin(bg_cfg["exp_phase"] + bg_cfg["exp_freq"] * t_step))
    crop = np.clip(crop * exp * bg_cfg["tint"][None, None, :], 0.0, 1.0)
    img = Image.fromarray((crop * 255.0).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)
    for k, (pa, pb) in enumerate([(DEC1_A, DEC1_B), (DEC2_A, DEC2_B)]):
        dx, dy, dth = [float(v) for v in decoy_2x3[k]]
        c_, s_ = math.cos(dth), math.sin(dth)
        rd = np.array([[c_, -s_], [s_, c_]], dtype=np.float32)
        p1 = [tuple(p) for p in world_to_px336((pa @ rd.T) + np.array([dx, dy], dtype=np.float32))]
        p2 = [tuple(p) for p in world_to_px336((pb @ rd.T) + np.array([dx, dy], dtype=np.float32))]
        draw.polygon(p2, fill=(212, 118, 72), outline=(28, 22, 18))
        draw.polygon(p1, fill=(246, 174, 45), outline=(28, 22, 18))
    ax, ay, tx, ty, cth, sth = [float(v) for v in state6]
    rot = np.array([[cth, -sth], [sth, cth]], dtype=np.float32)
    bpx = [tuple(p) for p in world_to_px336((T_BAR_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    spx = [tuple(p) for p in world_to_px336((T_STEM_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    draw.polygon(spx, fill=(212, 118, 72), outline=(28, 22, 18))
    draw.polygon(bpx, fill=(246, 174, 45), outline=(28, 22, 18))
    apx = world_to_px336(np.array([ax, ay], dtype=np.float32))
    rpx = AGENT_RAD / (2.0 * ARENA_HALF) * (IMG_HI - 2 * MARGIN)
    draw.ellipse([apx[0] - rpx, apx[1] - rpx, apx[0] + rpx, apx[1] + rpx], fill=(42, 165, 245), outline=(245, 250, 255), width=3)
    draw.ellipse([apx[0] - rpx * 0.35, apx[1] - rpx * 0.35, apx[0] + rpx * 0.35, apx[1] + rpx * 0.35], fill=(220, 248, 255))
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)


def sample_safe_init(rng):
    tx, ty = float(rng.uniform(-0.85, 0.85)), float(rng.uniform(-0.85, 0.85))
    th, ang, dist = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0.55, 0.90))
    return (
        float(np.clip(tx + dist * math.cos(ang), -AGENT_LIMIT, AGENT_LIMIT)),
        float(np.clip(ty + dist * math.sin(ang), -AGENT_LIMIT, AGENT_LIMIT)),
        tx, ty, th,
    )


def make_adv_tasks(rng_seed, n_tasks, is_rot, val_bgs):
    trng = np.random.default_rng(rng_seed)
    out = []
    while len(out) < n_tasks:
        ic = sample_safe_init(trng)
        sim = PushTWorld(*ic)
        st0 = sim.get_state()
        off = trng.normal(0.0, 0.32 if is_rot else 0.0, size=2).astype(np.float32)
        pdir = (st0[2:4] + off) - st0[0:2]
        pdir = pdir / (float(np.linalg.norm(pdir)) + 1e-6)
        for _ in range(12 if is_rot else 10):
            stg = sim.step(np.clip(pdir + trng.normal(0.0, 0.22, size=2), -1.0, 1.0).astype(np.float32))
        dth = abs(math.degrees(math.atan2(math.sin(math.atan2(stg[5], stg[4]) - ic[4]), math.cos(math.atan2(stg[5], stg[4]) - ic[4]))))
        ok = (dth >= 35.0) if is_rot else (float(np.linalg.norm(st0[2:4] - stg[2:4])) >= 0.35)
        if ok:
            cl = sample_bg_motion(trng, len(val_bgs))
            cg = sample_bg_motion(trng, len(val_bgs))
            while cg["bg_idx"] == cl["bg_idx"]:
                cg["bg_idx"] = int(trng.integers(0, len(val_bgs)))
            out.append((ic, stg, simulate_decoys(trng, 21), simulate_decoys(trng, 1)[0], cl, cg))
    return out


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


def sample_corr_noise(n, horizon, act_dim, beta=0.65, dev=None):
    d = device if dev is None else dev
    eps = torch.randn(n, horizon, act_dim, device=d)
    out = torch.empty_like(eps)
    scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
    out[:, 0] = eps[:, 0]
    for h in range(1, horizon):
        out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
    return out


def build_orbital_arcs(horizon=12):
    arcs = []
    tl = torch.linspace(0.0, 1.0, horizon, device=device)
    for k in range(8):
        a0 = 2.0 * math.pi * k / 8.0
        for turn in [0.0, 1.35, -1.35, 2.2]:
            ang = a0 + turn * tl
            arcs.append(torch.stack([0.85 * torch.cos(ang), 0.85 * torch.sin(ang)], dim=-1))
    return torch.stack(arcs, dim=0).clamp(-1.0, 1.0)


def _gauss_kernel_2d(sigma=0.85, ksize=3, channels=96, dev="cuda", dtype=torch.float32):
    ax = torch.arange(ksize, device=dev, dtype=dtype) - ksize // 2
    g1 = torch.exp(-0.5 * (ax / sigma) ** 2)
    g1 = g1 / g1.sum()
    return torch.outer(g1, g1).view(1, 1, ksize, ksize).repeat(channels, 1, 1, 1)


def _gblur(x, k2):
    return F.conv2d(F.pad(x.float(), (1, 1, 1, 1), mode="replicate"), k2, groups=x.shape[1])


@torch.no_grad()
def plan_mppi_v20b(model, f_prev, f_cur, f_goal, m_goal, state_dict, orbital_arcs, k2,
                   t_step, cost_mode="blur_early_sharp_late", t_switch=8,
                   horizon=12, n_samples=128, iters=3, beta=0.65, init_std=0.70):
    act_dim = model.act_dim
    dev = f_cur.device
    mu = (
        torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
        if state_dict.get("prev_mu") is not None
        else torch.zeros(horizon, act_dim, device=dev)
    )
    std = torch.full((horizon, act_dim), init_std, device=dev)

    m_cur = compute_cf_mask(model, f_prev, f_cur, fast_4=False)
    w_m = ((0.45 * m_cur + m_goal).clamp(max=1.0) ** 1.5)
    w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)

    fp0 = f_prev.expand(n_samples, -1, -1, -1)
    fc0 = f_cur.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    fg_blur = _gblur(fg, k2) if cost_mode == "blur_early_sharp_late" else None

    best_seq = mu.clone()
    best_val = float("inf")
    for it in range(iters):
        if it == 0 and orbital_arcs is not None:
            n_rem = n_samples - orbital_arcs.shape[0]
            a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_rem, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
            a_mu[0] = mu
            acts = torch.cat([orbital_arcs, a_mu], dim=0)
        else:
            acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_corr_noise(n_samples, horizon, act_dim, beta, dev=dev)).clamp(-1.0, 1.0)
            if it > 0:
                acts[0] = best_seq
        fp, fc = fp0, fc0
        cost = torch.zeros(n_samples, device=dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                fn = model(fp, fc, acts[:, h])
                fp, fc = fc, fn
                wh = TERM_WEIGHTS_12[h]
                if wh > 0.0:
                    if cost_mode == "raw":
                        ch = ((fc.float() - fg).abs() * w_m).mean(dim=(1, 2, 3))
                    else:
                        if t_step < t_switch:
                            ch = ((_gblur(fc, k2) - fg_blur).abs() * w_m).mean(dim=(1, 2, 3))
                        elif it == 0:
                            l_b = ((_gblur(fc, k2) - fg_blur).abs() * w_m).mean(dim=(1, 2, 3))
                            l_s = ((fc.float() - fg).abs() * w_m).mean(dim=(1, 2, 3))
                            ch = 0.7 * l_b + 0.3 * l_s
                        else:
                            ch = ((fc.float() - fg).abs() * w_m).mean(dim=(1, 2, 3))
                    cost = cost + wh * ch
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


def render_dashboard(df_b, df_v20_rot, out_path):
    rows = []
    for ctrl in ["std_dinowm_raw", "L6_cf_w1_6L", "L4_cf_w1_6L", "L4_mixed_loop_adaptive"]:
        g = df_v20_rot[df_v20_rot["controller"] == ctrl]
        rows.append({
            "label": ctrl.replace("_cf_w1_6L", "_6L").replace("L4_mixed_loop_adaptive", "L4_adapt"),
            "ori_red": float(g["ori_err_reduction_pct"].mean()),
            "dist_red": float(g["block_dist_reduction_pct"].mean()),
            "ori_std": float(g["ori_err_reduction_pct"].std(ddof=1)),
            "dist_std": float(g["block_dist_reduction_pct"].std(ddof=1)),
        })
    gb = df_b[df_b["run_name"] == "L4_blur_early_sharp_late"]
    rows.append({
        "label": "L4_blur→sharp\n(v20B, 3 seeds)",
        "ori_red": float(gb["ori_err_reduction_pct"].mean()),
        "dist_red": float(gb["block_dist_reduction_pct"].mean()),
        "ori_std": float(gb["ori_err_reduction_pct"].std(ddof=1)),
        "dist_std": float(gb["block_dist_reduction_pct"].std(ddof=1)),
    })
    df_p = pd.DataFrame(rows)
    cols = ["#94a3b8", "#0f766e", "#60a5fa", "#f4a261", "#ec4899"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.4))
    fig.suptitle(
        "JEPA v20B: Real-DINOv2 Test of Priority #12 Smoothed-L4 Fix (rot_10, Real Panning Photos + 2 Decoys)",
        fontsize=12.5, fontweight="bold",
    )

    ax0 = axes[0]
    bars0 = ax0.bar(df_p["label"], df_p["ori_red"], yerr=df_p["ori_std"], capsize=4, color=cols, edgecolor="#111827")
    ax0.axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.6, label="Gate U3 (40%)")
    ymax0 = max(58.0, float((df_p["ori_red"] + df_p["ori_std"]).max()) * 1.30)
    ymin0 = min(0.0, float((df_p["ori_red"] - df_p["ori_std"]).min()) - 8.0)
    ax0.set_ylim(ymin0, ymax0)
    ax0.set_title("Rotation Error Reduction % (↑, 3-seed mean ± std)")
    ax0.tick_params(axis="x", rotation=12, labelsize=8.5)
    for b, std_v in zip(bars0, df_p["ori_std"]):
        h = b.get_height()
        ax0.text(b.get_x() + b.get_width() / 2, max(h, 0) + std_v + 1.5, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax0.legend(loc="upper left", frameon=True, fontsize=8.2)
    ax0.grid(axis="y", alpha=0.35)

    ax1 = axes[1]
    bars1 = ax1.bar(df_p["label"], df_p["dist_red"], yerr=df_p["dist_std"], capsize=4, color=cols, edgecolor="#111827")
    ymax1 = max(72.0, float((df_p["dist_red"] + df_p["dist_std"]).max()) * 1.25)
    ax1.set_ylim(0, ymax1)
    ax1.set_title("Block Distance Reduction % (↑, 3-seed mean ± std)")
    ax1.tick_params(axis="x", rotation=12, labelsize=8.5)
    for b, std_v in zip(bars1, df_p["dist_std"]):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + std_v + 1.5, f"{h:.1f}%",
                 ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main():
    t0_all = time.time()
    print(f"=== v20B REAL-DINOV2 SMOOTHED-L4 TEST (ZERO RETRAINING, {amp_dtype}) ===", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB", flush=True)

    # Load frozen val_bgs and assert exact (50, 460, 460, 3) shape
    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    val_bgs = z_bg["val_bgs"]
    print(f"Loaded val_bgs shape={val_bgs.shape} dtype={val_bgs.dtype}", flush=True)
    assert val_bgs.shape == (50, 460, 460, 3), f"Unexpected val_bgs shape: {val_bgs.shape}"

    # Load PCA-96 basis for Layer 4
    pk = torch.load(os.path.join(CKPT_DIR, "v20_pca_L4_L6.pt"), map_location=device, weights_only=False)
    pm4 = pk["pm4"].float().to(device)
    pp4 = pk["pp4"].float().to(device)
    sc4 = float(pk["sc4"])
    print(f"Loaded v20_pca_L4_L6.pt (Layer 4 PCA scale={sc4:.4f})", flush=True)

    # Load frozen DINOv2-base
    print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...", flush=True)
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    @torch.no_grad()
    def encode_12(frames_336_np):
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        o24 = dino_model(
            pixel_values=(x336 - dino_mean) / dino_std,
            interpolate_pos_encoding=True,
            output_hidden_states=True,
        ).hidden_states[DINO_LAYER][:, 1:]
        g24 = (((o24.float() - pm4) @ pp4) / sc4).reshape(o24.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(g24, kernel_size=2, stride=2).contiguous()

    # Build exact v20 rotation_stress_10 suite (rng=20262090)
    v20_rot10 = make_adv_tasks(20262090, 10, True, val_bgs)
    ib_chk, io_chk = [], []
    for ic, stg, _, _, _, _ in v20_rot10:
        sim = PushTWorld(*ic)
        st0 = sim.get_state()
        thg = math.atan2(stg[5], stg[4])
        ib_chk.append(float(np.linalg.norm(st0[2:4] - stg[2:4])))
        io_chk.append(abs(math.degrees(math.atan2(math.sin(ic[4] - thg), math.cos(ic[4] - thg)))))
    print(
        f"CHECKSUM v20_rot10 (rng=20262090): mean_init_block_dist={float(np.mean(ib_chk)):.4f} | "
        f"mean_init_ori_err_deg={float(np.mean(io_chk)):.2f}°",
        flush=True,
    )

    g_imgs = np.stack([render_adv_pusht(t[1], t[3], val_bgs, t[5], 0) for t in v20_rot10])
    gf = encode_12(g_imgs)
    orbital_arcs = build_orbital_arcs(12)
    k2 = _gauss_kernel_2d(sigma=0.85, ksize=3, channels=PCA_DIM, dev=device, dtype=torch.float32)

    mppi_csv = os.path.join(OUT_DIR, "local_v20b_mppi.csv")
    ep_csv = os.path.join(OUT_DIR, "local_v20b_episodes.csv")
    done_runs = load_done_keys(mppi_csv, ["run_name", "seed"])

    RUNS = [
        ("L4_raw_L1_parity", "raw", 0),
        ("L4_blur_early_sharp_late", "blur_early_sharp_late", 0),
        ("L4_blur_early_sharp_late", "blur_early_sharp_late", 1),
        ("L4_blur_early_sharp_late", "blur_early_sharp_late", 2),
    ]

    models_cache = {}
    for run_name, cost_mode, seed in RUNS:
        if (run_name, str(seed)) in done_runs:
            print(f"  [RESUME] Skip {run_name} seed={seed}", flush=True)
            continue
        if seed not in models_cache:
            cp = os.path.join(CKPT_DIR, f"v20_L4_6L_cf_w1_seed{seed}.pt")
            mdl = SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
            ck = torch.load(cp, map_location="cpu", weights_only=False)
            mdl.load_state_dict(ck["model_state"])
            mdl.eval()
            models_cache[seed] = mdl
            print(f"Loaded {os.path.basename(cp)} ({count_params_m(mdl):.3f}M)", flush=True)
        mdl = models_cache[seed]

        print(f"\n--- Running {run_name} (cost_mode={cost_mode}, seed={seed}) ---", flush=True)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        gm = compute_cf_mask(mdl, gf, gf)
        torch.cuda.synchronize()
        tc = time.time()
        ib, fb, io, fo = [], [], [], []
        for idx, (ic, stg, dl, _, cl, _) in enumerate(v20_rot10):
            wd = PushTWorld(*ic)
            st = wd.get_state()
            thg = math.atan2(stg[5], stg[4])

            def oe(s_):
                return abs(math.degrees(math.atan2(math.sin(math.atan2(s_[5], s_[4]) - thg), math.cos(math.atan2(s_[5], s_[4]) - thg))))

            bd0, oe0 = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
            ib.append(bd0)
            io.append(oe0)
            fr0 = render_adv_pusht(st, dl[0], val_bgs, cl, 0)
            fp = encode_12(fr0[None])
            fc = fp.clone()
            pst = {}
            for t in range(20):
                act = plan_mppi_v20b(mdl, fp, fc, gf[idx:idx + 1], gm[idx:idx + 1], pst, orbital_arcs, k2,
                                     t_step=t, cost_mode=cost_mode, t_switch=8)
                st = wd.step(act)
                frn = render_adv_pusht(st, dl[t + 1], val_bgs, cl, t + 1)
                fp, fc = fc, encode_12(frn[None])
            bdf, oef = float(np.linalg.norm(st[2:4] - stg[2:4])), oe(st)
            fb.append(bdf)
            fo.append(oef)
            append_csv_row(ep_csv, {
                "run_name": run_name, "cost_mode": cost_mode, "seed": seed, "ep": idx,
                "init_block_dist": round(bd0, 4), "final_block_dist": round(bdf, 4),
                "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(oef, 2),
                "ori_err_reduction_pct": round(100.0 * (1.0 - oef / max(oe0, 1e-6)), 2),
            })
        torch.cuda.synchronize()
        esec = round(time.time() - tc, 1)
        mib, mfb, mio, mfo = float(np.mean(ib)), float(np.mean(fb)), float(np.mean(io)), float(np.mean(fo))
        srow = {
            "run_name": run_name, "cost_mode": cost_mode, "seed": seed, "mppi_eval_sec": esec,
            "block_dist_reduction_pct": round(100.0 * (1.0 - mfb / mib), 2),
            "final_ori_err_deg": round(mfo, 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - mfo / max(mio, 1e-6)), 2),
        }
        print("  [SUMMARY]", srow, flush=True)
        append_csv_row(mppi_csv, srow)

    df_b = pd.read_csv(mppi_csv)
    df_v20 = pd.read_csv(V20_MPPI_CSV)
    df_v20_rot = df_v20[df_v20["suite"] == "rotation_stress_10"].copy()

    print("\n=== PAIRED 3-SEED COMPARISON vs COLAB v20 (rotation_stress_10) ===", flush=True)
    gb = df_b[df_b["run_name"] == "L4_blur_early_sharp_late"].set_index("seed").sort_index()
    print(f"  L4_blur_early_sharp_late (3 seeds): dist={gb['block_dist_reduction_pct'].mean():.2f}±{gb['block_dist_reduction_pct'].std(ddof=1):.2f}% | "
          f"ori={gb['final_ori_err_deg'].mean():.2f}±{gb['final_ori_err_deg'].std(ddof=1):.2f}° | "
          f"ori_red={gb['ori_err_reduction_pct'].mean():.2f}±{gb['ori_err_reduction_pct'].std(ddof=1):.2f}%", flush=True)
    for ref in ["L4_cf_w1_6L", "L6_cf_w1_6L", "L4_mixed_loop_adaptive", "std_dinowm_raw"]:
        gr = df_v20_rot[df_v20_rot["controller"] == ref].set_index("seed").sort_index()
        d_dist = gb["block_dist_reduction_pct"] - gr["block_dist_reduction_pct"]
        d_ori = gb["final_ori_err_deg"] - gr["final_ori_err_deg"]
        d_red = gb["ori_err_reduction_pct"] - gr["ori_err_reduction_pct"]
        print(f"  vs {ref:22s}: dist={d_dist.mean():+.2f} pts ({(d_dist>0).sum()}/3) | "
              f"ori={d_ori.mean():+.2f}° ({(d_ori<0).sum()}/3) | ori_red={d_red.mean():+.2f} pts", flush=True)

    render_dashboard(df_b, df_v20_rot, os.path.join(OUT_DIR, "local_v20b_dashboard.png"))
    print(f"\n=== v20B COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===", flush=True)
    print(df_b.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
