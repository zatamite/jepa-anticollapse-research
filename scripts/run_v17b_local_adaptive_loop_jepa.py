"""
JEPA v17B (Local RTX 5070 Ti — Ready to Launch After v17 Finishes):
Confidence-Gated Adaptive-Loop JEPA on 12x12 Pooled High-Res (336px) DINOv2 Grids (144 Tokens).

Controlled 4-Arm Showdown (Exact v14/v16 PushT+Clutter Dataset, Seed 202614, 3 Seeds: 0, 1, 2):
  1. untied_2L_baseline      — 2 untied AdaLN-ViT layers (fast, low-param floor)
  2. untied_6L_baseline      — 6 untied AdaLN-ViT layers (v17 4.14x-faster champion)
  3. looped_2L_x4_always     — Weight-tied 2-layer core x 4 loops (8 effective layers, ~2.8x fewer params!)
                               with input re-injection (tok + h0_tok), learned loop_emb, and deep supervision
  4. looped_2L_adaptive_exit — Same trained looped weights with TRUE active-subset early exit:
                               Loop 1 & 2 always run; Loops 3 & 4 run ONLY on high-disagreement
                               active indices (u > tau), with tau calibrated strictly on the train split!
"""

import math
import os
import random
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


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params_m(model: nn.Module) -> float:
    return round(sum(p.numel() for p in model.parameters()) / 1e6, 3)


def main():
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | "
        f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB | "
        f"amp={amp_dtype}",
        flush=True,
    )

    V16_CKPT_DIR = os.path.join("results_v16", "checkpoints")
    OUT_DIR = "results_v17b"
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    os.makedirs(CKPT_DIR, exist_ok=True)

    DINO_MODEL_ID = "facebook/dinov2-base"
    TRAIN_EPS = 1200
    TEST_EPS = 120
    TOTAL_EPS = TRAIN_EPS + TEST_EPS
    EP_LEN = 25
    IMG_HI = 336
    PCA_DIM = 64
    GRID_SZ = 12
    ARENA_HALF = 1.80
    AGENT_LIMIT = 1.55
    STEP_SCALE = 0.28
    DT_STEP = 0.20
    SUBSTEPS = 10
    AGENT_RAD = 0.17

    grid_1d = np.linspace(-2.0, 2.0, IMG_HI, dtype=np.float32)
    YY, XX = np.meshgrid(grid_1d, grid_1d, indexing="ij")
    PATCH_P = int(round(40 * IMG_HI / 224.0))
    MARGIN = int(round(12 * IMG_HI / 224.0))
    PATCH_COORDS = [
        (0, 0),
        (0, IMG_HI - PATCH_P),
        (IMG_HI - PATCH_P, 0),
        (IMG_HI - PATCH_P, IMG_HI - PATCH_P),
    ]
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
                seg.elasticity = 0.2
                seg.friction = 0.5
                self.space.add(seg)
            mass = 1.0
            self.t_body = pymunk.Body(mass, pymunk.moment_for_box(mass, (0.84, 0.78)))
            self.t_body.position = (float(tx), float(ty))
            self.t_body.angle = float(theta)
            bar_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_BAR_LOCAL])
            stem_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_STEM_LOCAL])
            for sh in (bar_shape, stem_shape):
                sh.friction = 0.65
                sh.elasticity = 0.10
            self.space.add(self.t_body, bar_shape, stem_shape)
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
        tx = float(rng.uniform(-0.85, 0.85))
        ty = float(rng.uniform(-0.85, 0.85))
        th = float(rng.uniform(-math.pi, math.pi))
        ang = float(rng.uniform(0, 2 * math.pi))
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

    print(f"Simulated {TOTAL_EPS} exact v14/v16 PushT episodes in {time.time() - t0:.1f}s", flush=True)

    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    def render_ep_336(e):
        return np.stack([render_pusht_336(states[e, t], drifts[e, t], noises[e, t]) for t in range(EP_LEN + 1)], axis=0)

    v16_ck0 = os.path.join(V16_CKPT_DIR, "v16_vit24_cf_seed0.pt")
    assert os.path.exists(v16_ck0), f"Missing {v16_ck0}"
    ck_ref = torch.load(v16_ck0, map_location=device, weights_only=False)
    pm24 = ck_ref["pm24"].to(device=device, dtype=torch.float32)
    pp24 = ck_ref["pp24"].to(device=device, dtype=torch.float32)

    # Only 12x12 pooled grids needed (~0.63 GB in pinned CPU RAM!)
    sf12_all = torch.empty((TOTAL_EPS, EP_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), dtype=torch.float16).pin_memory()
    print(f"Extracting 12x12 pooled high-res DINOv2 grids for {TOTAL_EPS} eps (~0.63 GB)...", flush=True)
    t_ex = time.time()
    with torch.no_grad():
        for e in range(0, TOTAL_EPS, 4):
            bs = min(4, TOTAL_EPS - e)
            batch_np = np.concatenate([render_ep_336(e + k) for k in range(bs)], axis=0)
            x336 = torch.from_numpy(batch_np).to(device=device, dtype=amp_dtype)
            o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
            g24 = ((o24.float() - pm24) @ pp24).reshape(bs * (EP_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
            g12 = F.avg_pool2d(g24, kernel_size=2, stride=2)
            sf12_all[e:e+bs].copy_(g12.reshape(bs, EP_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half(), non_blocking=True)
            if (e + bs) % 200 == 0 or (e + bs) == TOTAL_EPS:
                torch.cuda.synchronize()
                print(f"  Extracted {e + bs}/{TOTAL_EPS} eps ({time.time() - t_ex:.1f}s)", flush=True)

    ac_tr_gpu = torch.from_numpy(actions[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
    ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
    st_tr_cpu = torch.from_numpy(states[:TRAIN_EPS])
    st_te_np = states[TRAIN_EPS:]

    # Diagnostic contact indicator on test set: True when T-block actually moves/rotates in next step!
    dpos_te = np.linalg.norm(st_te_np[:, 1:, 2:4] - st_te_np[:, :-1, 2:4], axis=-1)
    th_te = np.arctan2(st_te_np[:, :, 5], st_te_np[:, :, 4])
    dth_step_te = np.abs(np.arctan2(np.sin(th_te[:, 1:] - th_te[:, :-1]), np.cos(th_te[:, 1:] - th_te[:, :-1])))
    contact_step_te = (dpos_te > 0.015) | (dth_step_te > np.radians(1.0))
    dth_10 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 10] - th_te[:, 0]), np.cos(th_te[:, 10] - th_te[:, 0]))))
    rot_ep_mask = dth_10 > 15.0
    print(f"Test contact steps: {contact_step_te.mean()*100:.1f}% | >15 deg rot eps: {rot_ep_mask.sum()}/{TEST_EPS}", flush=True)

    class FrozenOracleReadout(nn.Module):
        def __init__(self, in_ch: int = 64, grid_sz: int = 12, num_kp: int = 32):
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
    oracle_probe = FrozenOracleReadout(in_ch=PCA_DIM, grid_sz=GRID_SZ, num_kp=32).to(device)
    opt_o = torch.optim.AdamW(oracle_probe.parameters(), lr=2e-3, weight_decay=1e-4)
    Xtr = sf12_all[:TRAIN_EPS].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ)
    Ytr = st_tr_cpu.reshape(-1, 6)
    for _ in range(25):
        oracle_probe.train()
        perm = torch.randperm(Xtr.shape[0])
        for i in range(0, Xtr.shape[0], 256):
            idx = perm[i:i+256]
            xb = Xtr[idx].to(device=device, dtype=torch.float32, non_blocking=True)
            yb = Ytr[idx].to(device=device, dtype=torch.float32, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = F.mse_loss(oracle_probe(xb), yb)
            opt_o.zero_grad()
            loss.backward()
            opt_o.step()
    oracle_probe.eval()
    for p_ in oracle_probe.parameters():
        p_.requires_grad = False
    with torch.no_grad():
        Yp = torch.cat([
            oracle_probe(sf12_all[TRAIN_EPS+i:TRAIN_EPS+i+20].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ).to(device=device, dtype=torch.float32))
            for i in range(0, TEST_EPS, 20)
        ], dim=0).float().cpu().numpy()
    Yte = st_te_np.reshape(-1, 6)
    print(
        f"Frozen Oracle [12x12] -> Agent: {r2_np(Yte[:,0:2], Yp[:,0:2]):.4f} | "
        f"BPos: {r2_np(Yte[:,2:4], Yp[:,2:4]):.4f} | "
        f"BOri: {r2_np(Yte[:,4:6], Yp[:,4:6]):.4f} ({ang_mae_deg(Yte[:,4:6], Yp[:,4:6]):.2f} deg)",
        flush=True,
    )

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

    class SpatialViTWM(nn.Module):
        def __init__(self, in_ch: int = 64, grid_sz: int = 12, dim: int = 256, depth: int = 6, num_heads: int = 8, act_dim: int = 2):
            super().__init__()
            self.grid_sz = grid_sz
            self.in_proj = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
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

    class LoopedSpatialViTWM(nn.Module):
        """
        Weight-tied 2-layer AdaLN-ViT core looped 1..4 times (2 to 8 effective layers!)
        with:
          - Input re-injection at every loop (tok = tok + h0_tok)
          - Learned per-loop token & action conditioning embeddings
          - Deep supervision across all 4 loops during training
          - TRUE active-subset early exit at inference when loop disagreement u <= tau!
        """
        def __init__(self, in_ch: int = 64, grid_sz: int = 12, dim: int = 256, core_depth: int = 2, max_loops: int = 4, num_heads: int = 8, act_dim: int = 2):
            super().__init__()
            self.grid_sz = grid_sz
            self.max_loops = max_loops
            self.in_proj = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
            self.pos_emb = nn.Parameter(torch.randn(1, grid_sz * grid_sz, dim) * 0.02)
            self.loop_tok_emb = nn.Embedding(max_loops, dim)
            self.loop_act_emb = nn.Embedding(max_loops, act_dim)
            # Sigmoid-gated h0 reinjection (initialized ~0.25 so Loops 2-4 keep anchor without accumulating 4x h0!)
            self.reinj_gate = nn.Parameter(torch.full((max_loops, dim), -1.1))
            nn.init.normal_(self.loop_tok_emb.weight, std=0.02)
            nn.init.zeros_(self.loop_act_emb.weight)
            self.act_emb = nn.Sequential(nn.Linear(act_dim, dim), nn.SiLU(), nn.Linear(dim, act_dim))
            self.core_blocks = nn.ModuleList([AdaLNTransformerBlock(dim, num_heads, act_dim) for _ in range(core_depth)])
            self.out_norm = nn.LayerNorm(dim)
            self.out_proj = nn.Conv2d(dim, in_ch, kernel_size=3, padding=1)
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
            coords = torch.linspace(-1.0, 1.0, grid_sz)
            yy, xx = torch.meshgrid(coords, coords, indexing="ij")
            self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

        def _encode_init(self, f_t, a_t):
            N = f_t.shape[0]
            G = self.grid_sz
            xy = self.grid_xy.expand(N, -1, -1, -1)
            a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, G, G)
            h0 = self.in_proj(torch.cat([f_t, xy, a_map], dim=1)).flatten(2).transpose(1, 2) + self.pos_emb
            a_c = a_t + self.act_emb(a_t)
            return h0, a_c

        def _decode_delta(self, f_t, tok):
            N = f_t.shape[0]
            G = self.grid_sz
            return f_t + self.out_proj(self.out_norm(tok).transpose(1, 2).reshape(N, -1, G, G))

        def _run_loop(self, tok, h0, a_c, k):
            # Sigmoid-gated h0 reinjection + learned loop embedding prevents 4x h0 accumulation & drift!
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
            num = (m_w.float() * diff2).sum(dim=(1, 2, 3))
            den = (m_w.float() * ref_var).sum(dim=(1, 2, 3)) + 1e-6
            return num / den

        def forward_all_loops(self, f_t, a_t):
            h0, a_c = self._encode_init(f_t, a_t)
            tok = torch.zeros_like(h0)
            outs = []
            for k in range(self.max_loops):
                tok = self._run_loop(tok, h0, a_c, k)
                outs.append(self._decode_delta(f_t, tok))
            return outs

        def forward(self, f_t, a_t, n_loops=None):
            K = self.max_loops if n_loops is None else n_loops
            h0, a_c = self._encode_init(f_t, a_t)
            tok = torch.zeros_like(h0)
            for k in range(K):
                tok = self._run_loop(tok, h0, a_c, k)
            return self._decode_delta(f_t, tok)

        @torch.no_grad()
        def loop2_disagreement(self, f_t, a_t, m_w=None):
            h0, a_c = self._encode_init(f_t, a_t)
            tok = self._run_loop(torch.zeros_like(h0), h0, a_c, 0)
            f1 = self._decode_delta(f_t, tok).float()
            tok = self._run_loop(tok, h0, a_c, 1)
            f2 = self._decode_delta(f_t, tok).float()
            u_raw = self._weighted_disagreement(f2, f1, f_t, m_w=None)
            u_cf = self._weighted_disagreement(f2, f1, f_t, m_w=m_w)
            return u_cf, u_raw

        @torch.no_grad()
        def forward_adaptive(self, f_t, a_t, tau: float, m_w=None, return_raw_u: bool = False):
            """
            True active-subset early exit with CF-mask-weighted disagreement:
              - Loops 1 & 2 always run.
              - Compute M(F)-weighted disagreement u_12^cf (ignores background waves/clutter,
                amplifies small-area T-block contact tokens!).
              - Compact ONLY active indices (u > tau) to run Loop 3.
              - Recompute u_23^cf on active indices; compact again for Loop 4.
            """
            N = f_t.shape[0]
            h0, a_c = self._encode_init(f_t, a_t)
            tok1 = self._run_loop(torch.zeros_like(h0), h0, a_c, 0)
            f1 = self._decode_delta(f_t, tok1)
            tok2 = self._run_loop(tok1, h0, a_c, 1)
            f2 = self._decode_delta(f_t, tok2)

            f_out = f2.clone()
            loops_used = torch.full((N,), 2, device=f_t.device, dtype=torch.int32)
            u12_cf = self._weighted_disagreement(f2, f1, f_t, m_w=m_w)
            u12_raw = self._weighted_disagreement(f2, f1, f_t, m_w=None) if return_raw_u else None

            active = (u12_cf > tau).nonzero(as_tuple=True)[0]
            if active.numel() > 0:
                tok3 = self._run_loop(tok2[active], h0[active], a_c[active], 2)
                f3 = self._decode_delta(f_t[active], tok3)
                f_out[active] = f3
                loops_used[active] = 3

                m_act = m_w[active] if m_w is not None else None
                u23_cf = self._weighted_disagreement(f3, f2[active], f_t[active], m_w=m_act)
                still_mask = u23_cf > tau
                if still_mask.any():
                    active4 = active[still_mask]
                    tok4 = self._run_loop(tok3[still_mask], h0[active4], a_c[active4], 3)
                    f4 = self._decode_delta(f_t[active4], tok4)
                    f_out[active4] = f4
                    loops_used[active4] = 4

            if return_raw_u:
                return f_out, loops_used, u12_raw
            return f_out, loops_used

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
    def refresh_cached_masks(model, sf_tr_cpu, chunk=64):
        model.eval()
        N, Tp1, C, G, _ = sf_tr_cpu.shape
        flat = sf_tr_cpu.reshape(-1, C, G, G)
        out = torch.empty((flat.shape[0], 1, G, G), dtype=torch.float16).pin_memory()
        for i in range(0, flat.shape[0], chunk):
            xb = flat[i:i+chunk].to(device=device, dtype=torch.float32, non_blocking=True)
            out[i:i+chunk].copy_(compute_cf_mask(model, xb, fast_4=True).half(), non_blocking=True)
        torch.cuda.synchronize()
        model.train()
        return out.reshape(N, Tp1, 1, G, G)

    @torch.no_grad()
    def calibrate_tau_on_train(model, sf_tr_cpu, ac_tr_gpu, quantile=0.55):
        """Strict zero-test-peeking calibration for BOTH CF-weighted tau_cf and unweighted tau_raw."""
        model.eval()
        g = torch.Generator().manual_seed(42)
        ep_i = torch.randint(0, TRAIN_EPS, (2048,), generator=g)
        t_i = torch.randint(0, EP_LEN, (2048,), generator=g)
        u_cf_list, u_raw_list = [], []
        for s in range(0, 2048, 256):
            eb = ep_i[s:s+256]
            tb = t_i[s:s+256]
            fb = sf_tr_cpu[eb, tb].to(device=device, dtype=torch.float32)
            ab = ac_tr_gpu[eb.to(device), tb.to(device)]
            m_w = compute_cf_mask(model, fb, fast_4=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                u_cf, u_raw = model.loop2_disagreement(fb, ab, m_w=m_w)
            u_cf_list.append(u_cf.float().cpu())
            u_raw_list.append(u_raw.float().cpu())
        tau_cf = float(torch.quantile(torch.cat(u_cf_list, dim=0), quantile).item())
        tau_raw = float(torch.quantile(torch.cat(u_raw_list, dim=0), quantile).item())
        return tau_cf, tau_raw

    @torch.no_grad()
    def eval_open_loop(arm_name, model, tau=None, tau_raw=None, horizon=10):
        model.eval()
        sf_te_0 = sf12_all[TRAIN_EPS:, 0].to(device=device, dtype=torch.float32)
        y0_pred = oracle_probe(sf_te_0).float().cpu().numpy()
        th0_gt = np.arctan2(st_te_np[:, 0, 5], st_te_np[:, 0, 4])
        th0_pr = np.arctan2(y0_pred[:, 5], y0_pred[:, 4])

        f_roll = sf_te_0
        per_h = []
        total_loops = []
        contact_loops, noncontact_loops = [], []
        raw_cont_rates = []
        for h in range(1, horizon + 1):
            if arm_name == "looped_2L_adaptive_exit":
                m_cur = compute_cf_mask(model, f_roll, fast_4=True)
            else:
                m_cur = None
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                if arm_name == "looped_2L_adaptive_exit":
                    f_roll, l_used, u_raw = model.forward_adaptive(
                        f_roll, ac_te_gpu[:, h - 1], tau, m_w=m_cur, return_raw_u=True
                    )
                    f_roll = f_roll.float()
                    lu_np = l_used.cpu().numpy()
                    if tau_raw is not None:
                        raw_cont_rates.append(float((u_raw.float() > tau_raw).float().mean().item() * 100.0))
                elif arm_name == "looped_2L_x4_always":
                    f_roll = model(f_roll, ac_te_gpu[:, h - 1], n_loops=4).float()
                    lu_np = np.full((TEST_EPS,), 4, dtype=np.int32)
                else:
                    f_roll = model(f_roll, ac_te_gpu[:, h - 1]).float()
                    lu_np = np.full((TEST_EPS,), 1, dtype=np.int32)
            total_loops.append(float(lu_np.mean()))
            cmask = contact_step_te[:, h - 1]
            if cmask.any():
                contact_loops.append(float(lu_np[cmask].mean()))
            if (~cmask).any():
                noncontact_loops.append(float(lu_np[~cmask].mean()))

            yp = oracle_probe(f_roll).float().cpu().numpy()
            gt = st_te_np[:, h]
            th_gt = np.arctan2(gt[:, 5], gt[:, 4])
            th_pr = np.arctan2(yp[:, 5], yp[:, 4])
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
                "avg_loops": round(float(lu_np.mean()), 3),
            })
        c_avg = float(np.mean(contact_loops)) if contact_loops else 0.0
        nc_avg = float(np.mean(noncontact_loops)) if noncontact_loops else 0.0
        stats = {
            "avg_loops_used": round(float(np.mean(total_loops)), 3),
            "contact_avg_loops": round(c_avg, 3),
            "noncontact_avg_loops": round(nc_avg, 3),
            "cf_contact_exit_gap": round(c_avg - nc_avg, 3),
            "raw_would_continue_pct": round(float(np.mean(raw_cont_rates)), 2) if raw_cont_rates else 0.0,
        }
        return per_h, stats

    EPOCHS = 38
    ROLL_H = 3
    WARMUP_EP = 8
    REFRESH_EVERY = 8
    BATCH_EPS = 12
    SAMPLES_PER_EP = 4
    LOOP_W = [0.15, 0.25, 0.40, 1.00]
    LOOP_W_SUM = sum(LOOP_W)
    sf12_tr = sf12_all[:TRAIN_EPS]

    trained_models = {}
    taus_by_seed = {}
    curve_rows, summary_rows = [], []

    for seed in [0, 1, 2]:
        # ARM 1 & ARM 2: untied_2L_baseline and untied_6L_baseline
        for arm_name, depth in [("untied_2L_baseline", 2), ("untied_6L_baseline", 6)]:
            print(f"\n--- Seed {seed} | {arm_name} ---", flush=True)
            torch.cuda.synchronize()
            t_run = time.time()
            set_seed(seed)
            model = SpatialViTWM(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=depth, num_heads=8, act_dim=2).to(device)
            p_m = count_params_m(model)
            opt = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
            cm = None
            for ep in range(EPOCHS):
                if ep >= WARMUP_EP and ((ep - WARMUP_EP) % REFRESH_EVERY == 0):
                    cm = refresh_cached_masks(model, sf12_tr, chunk=64)
                model.train()
                perm = torch.randperm(TRAIN_EPS)
                for i in range(0, TRAIN_EPS, BATCH_EPS):
                    idx = perm[i:i+BATCH_EPS]
                    seq = sf12_tr[idx].to(device=device, dtype=torch.float32, non_blocking=True)
                    act = ac_tr_gpu[idx.to(device)]
                    B = seq.shape[0]
                    ts = torch.randint(0, EP_LEN - ROLL_H + 1, (B, SAMPLES_PER_EP), device=device)
                    bi = torch.arange(B, device=device).unsqueeze(1).expand(B, SAMPLES_PER_EP)
                    f_c = seq[bi, ts].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ)
                    w_m = None
                    if cm is not None:
                        ms = cm[idx].to(device=device, dtype=torch.float32, non_blocking=True)
                        m_u = torch.maximum(ms[bi, ts], ms[bi, ts + ROLL_H]).reshape(-1, 1, GRID_SZ, GRID_SZ)
                        w_m = 1.0 + 8.0 * m_u
                        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
                    loss = 0.0
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        for h in range(ROLL_H):
                            f_c = model(f_c, act[bi, ts + h].reshape(-1, 2))
                            e2 = (f_c - seq[bi, ts + h + 1].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ)) ** 2
                            if w_m is not None:
                                e2 = e2 * w_m
                            loss = loss + e2.mean() / ROLL_H
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                sched.step()
            torch.cuda.synchronize()
            tr_sec = round(time.time() - t_run, 1)
            torch.save(
                {"model_state": model.state_dict(), "pm24": pm24.cpu(), "pp24": pp24.cpu(), "train_sec": tr_sec, "params_M": p_m},
                os.path.join(CKPT_DIR, f"v17b_{arm_name}_seed{seed}.pt"),
            )
            ph, lstats = eval_open_loop(arm_name, model)
            for r in ph:
                curve_rows.append({"arm": arm_name, "seed": seed, **r})
            srow = {
                "arm": arm_name, "params_M": p_m, "seed": seed, "train_sec": tr_sec, "tau": 0.0,
                **lstats,
                "bpos_h5": ph[4]["bpos_r2"], "bpos_h10": ph[9]["bpos_r2"],
                "bori_h5": ph[4]["bori_r2"], "bori_h10": ph[9]["bori_r2"],
                "rot_mae_h5": ph[4]["rot_eps_mae_deg"], "rot_mae_h10": ph[9]["rot_eps_mae_deg"],
                "dth_corr_h5": ph[4]["delta_theta_corr"], "dth_corr_h10": ph[9]["delta_theta_corr"],
            }
            print(srow, flush=True)
            summary_rows.append(srow)
            trained_models[(arm_name, seed)] = model.cpu()
            del cm
            torch.cuda.empty_cache()

        # ARM 3 & ARM 4: LoopedSpatialViTWM (2L core x 1..4 loops, deep supervision + input re-injection!)
        print(f"\n--- Seed {seed} | LoopedSpatialViTWM (2L x 4, deep supervision) ---", flush=True)
        torch.cuda.synchronize()
        t_run = time.time()
        set_seed(seed)
        lmodel = LoopedSpatialViTWM(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, core_depth=2, max_loops=4, num_heads=8, act_dim=2).to(device)
        p_ml = count_params_m(lmodel)
        opt = torch.optim.AdamW(lmodel.parameters(), lr=1.0e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        cm = None
        for ep in range(EPOCHS):
            if ep >= WARMUP_EP and ((ep - WARMUP_EP) % REFRESH_EVERY == 0):
                cm = refresh_cached_masks(lmodel, sf12_tr, chunk=64)
            lmodel.train()
            perm = torch.randperm(TRAIN_EPS)
            for i in range(0, TRAIN_EPS, BATCH_EPS):
                idx = perm[i:i+BATCH_EPS]
                seq = sf12_tr[idx].to(device=device, dtype=torch.float32, non_blocking=True)
                act = ac_tr_gpu[idx.to(device)]
                B = seq.shape[0]
                ts = torch.randint(0, EP_LEN - ROLL_H + 1, (B, SAMPLES_PER_EP), device=device)
                bi = torch.arange(B, device=device).unsqueeze(1).expand(B, SAMPLES_PER_EP)
                f_c = seq[bi, ts].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ)
                w_m = None
                if cm is not None:
                    ms = cm[idx].to(device=device, dtype=torch.float32, non_blocking=True)
                    m_u = torch.maximum(ms[bi, ts], ms[bi, ts + ROLL_H]).reshape(-1, 1, GRID_SZ, GRID_SZ)
                    w_m = 1.0 + 8.0 * m_u
                    w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
                loss = 0.0
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    for h in range(ROLL_H):
                        tgt = seq[bi, ts + h + 1].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ)
                        outs = lmodel.forward_all_loops(f_c, act[bi, ts + h].reshape(-1, 2))
                        step_loss = 0.0
                        for lw, fo in zip(LOOP_W, outs):
                            e2 = (fo - tgt) ** 2
                            if w_m is not None:
                                e2 = e2 * w_m
                            step_loss = step_loss + (lw / LOOP_W_SUM) * e2.mean()
                        loss = loss + step_loss / ROLL_H
                        f_c = outs[-1]
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(lmodel.parameters(), 1.0)
                opt.step()
            sched.step()
            if (ep + 1) in (10, 20, 30, 38):
                print(f"  [Seed {seed} looped_2L_x4] epoch {ep + 1}/{EPOCHS} ({time.time() - t_run:.1f}s)", flush=True)
        torch.cuda.synchronize()
        tr_sec_l = round(time.time() - t_run, 1)
        tau_cf, tau_raw = calibrate_tau_on_train(lmodel, sf12_tr, ac_tr_gpu, quantile=0.55)
        taus_by_seed[seed] = tau_cf
        print(
            f"  Calibrated train-only adaptive exit thresholds (55th pct): "
            f"tau_cf={tau_cf:.6f} | tau_raw={tau_raw:.6f}",
            flush=True,
        )
        torch.save(
            {
                "model_state": lmodel.state_dict(), "pm24": pm24.cpu(), "pp24": pp24.cpu(),
                "train_sec": tr_sec_l, "params_M": p_ml, "tau_cf": tau_cf, "tau_raw": tau_raw,
            },
            os.path.join(CKPT_DIR, f"v17b_looped_2L_x4_seed{seed}.pt"),
        )
        for arm_name, t_use, tr_use in [
            ("looped_2L_x4_always", None, None),
            ("looped_2L_adaptive_exit", tau_cf, tau_raw),
        ]:
            ph, lstats = eval_open_loop(arm_name, lmodel, tau=t_use, tau_raw=tr_use)
            for r in ph:
                curve_rows.append({"arm": arm_name, "seed": seed, **r})
            srow = {
                "arm": arm_name, "params_M": p_ml, "seed": seed, "train_sec": tr_sec_l,
                "tau": round(t_use, 6) if t_use is not None else 0.0,
                **lstats,
                "bpos_h5": ph[4]["bpos_r2"], "bpos_h10": ph[9]["bpos_r2"],
                "bori_h5": ph[4]["bori_r2"], "bori_h10": ph[9]["bori_r2"],
                "rot_mae_h5": ph[4]["rot_eps_mae_deg"], "rot_mae_h10": ph[9]["rot_eps_mae_deg"],
                "dth_corr_h5": ph[4]["delta_theta_corr"], "dth_corr_h10": ph[9]["delta_theta_corr"],
            }
            print(srow, flush=True)
            summary_rows.append(srow)
        trained_models[("looped_2L", seed)] = lmodel.cpu()
        del cm
        torch.cuda.empty_cache()

    df_curves = pd.DataFrame(curve_rows)
    df_sum = pd.DataFrame(summary_rows)
    df_curves.to_csv(os.path.join(OUT_DIR, "colab_v17b_horizon_curves.csv"), index=False)
    df_sum.to_csv(os.path.join(OUT_DIR, "colab_v17b_openloop_summary.csv"), index=False)
    print("\n=== v17B Open-Loop Adaptive Looping Means (3 Seeds) ===", flush=True)
    print(df_sum.groupby("arm").mean(numeric_only=True).round(4).to_string(), flush=True)

    # Closed-Loop H=12 Terminal MPPI Showdown across all 4 arms x 3 seeds!
    @torch.no_grad()
    def encode_live_12(frames_336_np):
        x336 = torch.from_numpy(frames_336_np).to(device=device, dtype=amp_dtype)
        out = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        f24 = ((out.float() - pm24) @ pp24).reshape(out.shape[0], 24, 24, PCA_DIM).permute(0, 3, 1, 2)
        return F.avg_pool2d(f24, kernel_size=2, stride=2).contiguous()

    def build_orbital_arcs(horizon=12):
        arcs = []
        t_lin = torch.linspace(0.0, 1.0, horizon, device=device)
        for k in range(8):
            ang0 = 2.0 * math.pi * k / 8.0
            for turn in [0.0, 1.35, -1.35, 2.2]:
                ang = ang0 + turn * t_lin
                arcs.append(torch.stack([0.85 * torch.cos(ang), 0.85 * torch.sin(ang)], dim=-1))
        return torch.stack(arcs, dim=0).clamp(-1.0, 1.0)

    ORBITAL_ARCS_12 = build_orbital_arcs(12)
    TERM_WEIGHTS_12 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.15, 0.30, 0.55, 0.90, 1.50, 3.50]

    def sample_correlated_noise(n, horizon, beta=0.65):
        eps = torch.randn(n, horizon, 2, device=device)
        out = torch.empty_like(eps)
        scale = math.sqrt(max(1.0 - beta * beta, 1e-6))
        out[:, 0] = eps[:, 0]
        for h in range(1, horizon):
            out[:, h] = beta * out[:, h - 1] + scale * eps[:, h]
        return out

    @torch.no_grad()
    def plan_mppi_h12(arm_name, model, f12_c, f12_g, mg_12, state_dict, tau=None):
        horizon, n_samples, iters = 12, 128, 3
        mu = (
            torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
            if state_dict.get("prev_mu") is not None
            else torch.zeros(horizon, 2, device=device)
        )
        std = torch.full((horizon, 2), 0.65, device=device)
        mc = compute_cf_mask(model, f12_c, fast_4=False)
        w_m = ((0.45 * mc + mg_12).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
        m_w_batch = w_m.expand(n_samples, -1, -1, -1)
        f0 = f12_c.expand(n_samples, -1, -1, -1)
        fg = f12_g.expand(n_samples, -1, -1, -1)

        best_seq = mu.clone()
        best_val = float("inf")
        step_loops = []
        for it in range(iters):
            if it == 0:
                a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(96, horizon, 0.65)).clamp(-1.0, 1.0)
                a_mu[0] = mu
                acts = torch.cat([ORBITAL_ARCS_12, a_mu], dim=0)
            else:
                acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(n_samples, horizon, 0.65)).clamp(-1.0, 1.0)
                acts[0] = best_seq
            cost = torch.zeros(n_samples, device=device)
            f = f0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(horizon):
                    if arm_name == "looped_2L_adaptive_exit":
                        f, lu = model.forward_adaptive(f, acts[:, h], tau, m_w=m_w_batch)
                        step_loops.append(float(lu.float().mean().item()))
                    elif arm_name == "looped_2L_x4_always":
                        f = model(f, acts[:, h], n_loops=4)
                        step_loops.append(4.0)
                    else:
                        f = model(f, acts[:, h])
                        step_loops.append(1.0)
                    w_h = TERM_WEIGHTS_12[h]
                    if w_h > 0.0:
                        cost = cost + w_h * ((f.float() - fg).abs() * w_m).mean(dim=(1, 2, 3))
            mi = int(torch.argmin(cost).item())
            if float(cost[mi].item()) < best_val:
                best_val = float(cost[mi].item())
                best_seq = acts[mi].clone()
            c_norm = (cost - cost.min()) / (cost.std() + 1e-6)
            weights = F.softmax(-c_norm / 0.35, dim=0)
            mu = (weights.view(-1, 1, 1) * acts).sum(dim=0)
            var = (weights.view(-1, 1, 1) * ((acts - mu.unsqueeze(0)) ** 2)).sum(dim=0)
            std = torch.sqrt(var + 1e-4).clamp(min=0.06, max=0.75)
        state_dict["prev_mu"] = mu.detach().clone()
        return mu[0].cpu().numpy(), float(np.mean(step_loops))

    PLAN_STEPS = 20
    cem_rng = np.random.default_rng(2026)
    std_tasks = []
    while len(std_tasks) < 15:
        ax0, ay0, tx0, ty0, th0 = sample_safe_init(cem_rng)
        sim = PushTWorld(ax0, ay0, tx0, ty0, th0)
        st0 = sim.get_state()
        push_dir = (st0[2:4] - st0[0:2]) / (float(np.linalg.norm(st0[2:4] - st0[0:2])) + 1e-6)
        for _ in range(10):
            st_g = sim.step(np.clip(push_dir + cem_rng.normal(0.0, 0.25, size=2), -1.0, 1.0).astype(np.float32))
        if float(np.linalg.norm(st0[2:4] - st_g[2:4])) >= 0.35:
            std_tasks.append((
                (ax0, ay0, tx0, ty0, th0), st_g,
                cem_rng.uniform(0, 2*math.pi, 4).astype(np.float32),
                cem_rng.uniform(0, 2*math.pi, 4).astype(np.float32),
                cem_rng.normal(0, 1.0, 8).astype(np.float32),
                cem_rng.normal(0, 1.0, (PLAN_STEPS + 1, 8)).astype(np.float32),
            ))

    rot_rng = np.random.default_rng(9090)
    rot_tasks = []
    while len(rot_tasks) < 10:
        ax0, ay0, tx0, ty0, th0 = sample_safe_init(rot_rng)
        sim = PushTWorld(ax0, ay0, tx0, ty0, th0)
        st0 = sim.get_state()
        off = rot_rng.normal(0.0, 0.32, size=2).astype(np.float32)
        push_dir = (st0[2:4] + off) - st0[0:2]
        push_dir = push_dir / (float(np.linalg.norm(push_dir)) + 1e-6)
        for _ in range(12):
            st_g = sim.step(np.clip(push_dir + rot_rng.normal(0.0, 0.22, size=2), -1.0, 1.0).astype(np.float32))
        dth_g = abs(math.degrees(math.atan2(math.sin(math.atan2(st_g[5], st_g[4]) - th0), math.cos(math.atan2(st_g[5], st_g[4]) - th0))))
        if dth_g >= 35.0:
            rot_tasks.append((
                (ax0, ay0, tx0, ty0, th0), st_g,
                rot_rng.uniform(0, 2*math.pi, 4).astype(np.float32),
                rot_rng.uniform(0, 2*math.pi, 4).astype(np.float32),
                rot_rng.normal(0, 1.0, 8).astype(np.float32),
                rot_rng.normal(0, 1.0, (PLAN_STEPS + 1, 8)).astype(np.float32),
            ))

    ARMS = ["untied_2L_baseline", "untied_6L_baseline", "looped_2L_x4_always", "looped_2L_adaptive_exit"]

    def eval_mppi_suite(suite_name, task_list):
        print(f"\n=== Closed-Loop H=12 MPPI: {suite_name} ===", flush=True)
        g_frames = np.stack([render_pusht_336(t[1], np.sin(t[3]), t[4]) for t in task_list], axis=0)
        g12 = encode_live_12(g_frames)
        rows = []
        for seed in [0, 1, 2]:
            for arm in ARMS:
                key = "looped_2L" if arm.startswith("looped_") else arm
                model = trained_models[(key, seed)].to(device).eval()
                tau = taus_by_seed[seed] if arm == "looped_2L_adaptive_exit" else None
                mg12 = compute_cf_mask(model, g12, fast_4=False)
                torch.cuda.synchronize()
                t_c = time.time()
                init_bd, final_bd, min_bd, init_oe, final_oe, min_oe, all_l = [], [], [], [], [], [], []
                for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(task_list):
                    world = PushTWorld(*init_cfg)
                    st = world.get_state()
                    th_g = math.atan2(st_g[5], st_g[4])
                    def oerr(s_):
                        th_c = math.atan2(s_[5], s_[4])
                        return abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g))))
                    init_bd.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                    init_oe.append(oerr(st))
                    bhist = [init_bd[-1]]
                    ohist = [init_oe[-1]]
                    pstate = {}
                    for t in range(PLAN_STEPS):
                        fr_t = render_pusht_336(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])
                        f12_c = encode_live_12(fr_t[None])
                        act, avg_l = plan_mppi_h12(arm, model, f12_c, g12[idx:idx+1], mg12[idx:idx+1], pstate, tau=tau)
                        all_l.append(avg_l)
                        st = world.step(act)
                        bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                        ohist.append(oerr(st))
                    final_bd.append(bhist[-1])
                    min_bd.append(min(bhist))
                    final_oe.append(ohist[-1])
                    min_oe.append(min(ohist))
                torch.cuda.synchronize()
                eval_sec = round(time.time() - t_c, 1)
                model.cpu()
                torch.cuda.empty_cache()
                mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
                ioe, foe = float(np.mean(init_oe)), float(np.mean(final_oe))
                r = {
                    "suite": suite_name, "arm": arm, "seed": seed,
                    "mppi_eval_sec": eval_sec, "avg_loops_used": round(float(np.mean(all_l)), 3),
                    "init_block_dist": round(mi, 4), "final_block_dist": round(mf, 4), "min_block_dist": round(float(np.mean(min_bd)), 4),
                    "block_dist_reduction_pct": round(100.0 * (1.0 - mf / mi), 2),
                    "init_ori_err_deg": round(ioe, 2), "final_ori_err_deg": round(foe, 2), "min_ori_err_deg": round(float(np.mean(min_oe)), 2),
                    "ori_err_reduction_pct": round(100.0 * (1.0 - foe / max(ioe, 1e-6)), 2),
                }
                print(r, flush=True)
                rows.append(r)
        return rows

    mppi_rows = eval_mppi_suite("standard_15", std_tasks) + eval_mppi_suite("rotation_stress_10", rot_tasks)
    df_mppi = pd.DataFrame(mppi_rows)
    df_mppi.to_csv(os.path.join(OUT_DIR, "colab_v17b_mppi.csv"), index=False)
    print("\n=== v17B Closed-Loop H=12 MPPI Means (3 Seeds) ===", flush=True)
    print(df_mppi.groupby(["suite", "arm"]).mean(numeric_only=True).round(4).to_string(), flush=True)

    # 6-Panel Diagnostic Dashboard
    colors = ["#94a3b8", "#264653", "#e76f51", "#2a9d8f"]
    ol_m = df_sum.groupby("arm").mean(numeric_only=True).reindex(ARMS)
    std_m = df_mppi[df_mppi["suite"] == "standard_15"].groupby("arm").mean(numeric_only=True).reindex(ARMS)
    rot_m = df_mppi[df_mppi["suite"] == "rotation_stress_10"].groupby("arm").mean(numeric_only=True).reindex(ARMS)
    c_agg = df_curves.groupby(["arm", "h"]).mean(numeric_only=True).reset_index()

    fig, axes = plt.subplots(2, 3, figsize=(19.5, 9.8))
    fig.suptitle("JEPA v17B (RTX 5070 Ti): Confidence-Gated Adaptive-Loop JEPA on 12x12 Pooled High-Res DINOv2", fontsize=14, fontweight="bold")

    # Panel 1: Params (M) vs Rot MAE h=5
    ax = axes[0, 0]
    for arm, col in zip(ARMS, colors):
        px = float(ol_m.loc[arm, "params_M"])
        py = float(ol_m.loc[arm, "rot_mae_h5"])
        ax.scatter(px, py, s=180, color=col, edgecolor="#111827", linewidth=1.2, zorder=4)
        ax.annotate(f"{arm}\n({px:.2f}M, {py:.2f}°)", (px, py), xytext=(8, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Model Parameters (Millions, ↓ smaller)"); ax.set_ylabel("Rotated-Eps (>15°) MAE h=5 deg (↓)")
    ax.set_title("Parameter Efficiency: Untied vs Looped"); ax.grid(True, linestyle="--", alpha=0.35)

    # Panel 2: Open-loop rotation MAE curve
    ax = axes[0, 1]
    for arm, col in zip(ARMS, colors):
        sub = c_agg[c_agg["arm"] == arm]
        ax.plot(sub["h"], sub["rot_eps_mae_deg"], marker="o", linewidth=2.2, color=col, label=arm)
    sub0 = c_agg[c_agg["arm"] == "untied_6L_baseline"]
    ax.plot(sub0["h"], sub0["copy_rot_eps_mae_deg"], linestyle="--", linewidth=2.0, color="#111827", label="static_copy_baseline")
    ax.set_title("Open-Loop Rotated-Eps (>15°) MAE deg (↓)"); ax.set_xlabel("Horizon h"); ax.grid(True, linestyle="--", alpha=0.35); ax.legend(fontsize=7.5)

    # Panel 3: Avg Loops Used on Contact vs Non-Contact Frames!
    ax = axes[0, 2]
    vals_c = [float(ol_m.loc["looped_2L_adaptive_exit", "noncontact_avg_loops"]),
              float(ol_m.loc["looped_2L_adaptive_exit", "contact_avg_loops"]),
              float(ol_m.loc["looped_2L_x4_always", "avg_loops_used"])]
    bars = ax.bar(["Non-Contact\n(Adaptive)", "Active Contact\n(Adaptive)", "Fixed 4-Loop\n(Always)"], vals_c, color=["#2a9d8f", "#f4a261", "#e76f51"], edgecolor="#111827")
    for b, v in zip(bars, vals_c):
        ax.text(b.get_x() + b.get_width()/2, v + 0.08, f"{v:.2f}", ha="center", fontweight="bold", fontsize=9)
    ax.set_ylim(0, 4.6); ax.set_ylabel("Avg Loops Executed"); ax.set_title("Confidence-Gated Loops: Contact vs Free Space"); ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 4: H=12 MPPI Wall-Clock Speed (25 eps total)
    ax = axes[1, 0]
    mp_s = [float(std_m.loc[a, "mppi_eval_sec"] + rot_m.loc[a, "mppi_eval_sec"]) for a in ARMS]
    bars = ax.bar(ARMS, mp_s, color=colors, edgecolor="#111827")
    for b, v in zip(bars, mp_s):
        ax.text(b.get_x() + b.get_width()/2, v + 6, f"{v:.0f}s", ha="center", fontweight="bold", fontsize=8.5)
    ax.set_title("H=12 MPPI Wall-Clock Time (25 eps, ↓ faster)"); ax.tick_params(axis="x", rotation=18, labelsize=8); ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 5: Rot-Stress Ori Reduction %
    rot_m["ori_err_reduction_pct"].plot(kind="bar", ax=axes[1, 1], color=colors, edgecolor="#111827")
    axes[1, 1].axhline(40.0, color="#dc2626", linestyle="--", linewidth=1.4, label="gate>=40%")
    axes[1, 1].set_title("H=12 MPPI Rot-Stress: Ori Red % (↑)"); axes[1, 1].tick_params(axis="x", rotation=18, labelsize=8); axes[1, 1].legend(fontsize=8); axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)

    # Panel 6: Std-15 Dist Reduction %
    std_m["block_dist_reduction_pct"].plot(kind="bar", ax=axes[1, 2], color=colors, edgecolor="#111827")
    axes[1, 2].axhline(75.0, color="#dc2626", linestyle="--", linewidth=1.4, label="gate>=75%")
    axes[1, 2].set_title("H=12 MPPI Std-15: Dist Red % (↑)"); axes[1, 2].tick_params(axis="x", rotation=18, labelsize=8); axes[1, 2].legend(fontsize=8); axes[1, 2].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "colab_v17b_dashboard.png"), dpi=150)
    plt.close(fig)
    print("\nALL v17B ADAPTIVE-LOOP JEPA ARTIFACTS SAVED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
