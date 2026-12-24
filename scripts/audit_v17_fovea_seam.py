"""
Fast ~3-min Diagnostic Audit:
Evaluates the saved v17_foveated_seed{0,1,2}.pt checkpoints by decoding their 12x12 peripheral
stream `f_p` DIRECTLY through `oracle_probe_12` (zero bilinear-vs-native composite paste seam!)
for both `M_periph`-steered and `wrong_box` fovea placements.
"""

import math
import os
import random
import time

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


def main():
    device = torch.device("cuda")
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    TRAIN_EPS = 1200
    TEST_EPS = 120
    TOTAL_EPS = TRAIN_EPS + TEST_EPS
    EP_LEN = 25
    IMG_HI = 336
    PCA_DIM = 64
    FOV_SZ = 10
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

    ck0 = torch.load("results_v17/checkpoints/v17_foveated_seed0.pt", map_location=device, weights_only=False)
    pm24 = ck0["pm24"].to(device=device, dtype=torch.float32)
    pp24 = ck0["pp24"].to(device=device, dtype=torch.float32)

    dino_proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dino_model = AutoModel.from_pretrained("facebook/dinov2-base", dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    sf12_all = torch.empty((TOTAL_EPS, EP_LEN + 1, PCA_DIM, 12, 12), dtype=torch.float16).pin_memory()
    sf24_te_0 = torch.empty((TEST_EPS, PCA_DIM, 24, 24), dtype=torch.float16).pin_memory()

    t_ex = time.time()
    print("Extracting sf12_all (1320 eps) + sf24_te_0 (120 test t=0 frames)...", flush=True)
    with torch.no_grad():
        for e in range(0, TOTAL_EPS, 4):
            bs = min(4, TOTAL_EPS - e)
            batch_np = np.concatenate([
                np.stack([render_pusht_336(states[e + k, t], drifts[e + k, t], noises[e + k, t]) for t in range(EP_LEN + 1)], axis=0)
                for k in range(bs)
            ], axis=0)
            x336 = torch.from_numpy(batch_np).to(device=device, dtype=amp_dtype)
            o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
            g24 = ((o24.float() - pm24) @ pp24).reshape(bs, EP_LEN + 1, 24, 24, PCA_DIM).permute(0, 1, 4, 2, 3)
            g12 = F.avg_pool2d(g24.reshape(bs * (EP_LEN + 1), PCA_DIM, 24, 24), kernel_size=2, stride=2)
            sf12_all[e:e+bs].copy_(g12.reshape(bs, EP_LEN + 1, PCA_DIM, 12, 12).half(), non_blocking=True)
            if e + bs > TRAIN_EPS:
                for k in range(bs):
                    ek = e + k
                    if ek >= TRAIN_EPS:
                        sf24_te_0[ek - TRAIN_EPS].copy_(g24[k, 0].half(), non_blocking=True)
        torch.cuda.synchronize()
    print(f"Extraction done in {time.time() - t_ex:.1f}s", flush=True)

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
    oracle_12 = FrozenOracleReadout(in_ch=PCA_DIM, grid_sz=12, num_kp=32).to(device)
    opt_o = torch.optim.AdamW(oracle_12.parameters(), lr=2e-3, weight_decay=1e-4)
    Xtr = sf12_all[:TRAIN_EPS].reshape(-1, PCA_DIM, 12, 12)
    Ytr = torch.from_numpy(states[:TRAIN_EPS]).reshape(-1, 6)
    for _ in range(25):
        oracle_12.train()
        perm = torch.randperm(Xtr.shape[0])
        for i in range(0, Xtr.shape[0], 256):
            idx = perm[i:i+256]
            xb = Xtr[idx].to(device=device, dtype=torch.float32, non_blocking=True)
            yb = Ytr[idx].to(device=device, dtype=torch.float32, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                loss = F.mse_loss(oracle_12(xb), yb)
            opt_o.zero_grad()
            loss.backward()
            opt_o.step()
    oracle_12.eval()
    for p_ in oracle_12.parameters():
        p_.requires_grad = False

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

    OFF_FOV = torch.arange(FOV_SZ, device=device)

    def crop_fovea_batch(f24, r0, c0):
        B = f24.shape[0]
        b_i = torch.arange(B, device=f24.device).view(B, 1, 1)
        rr = r0.view(B, 1, 1) + OFF_FOV.view(1, FOV_SZ, 1)
        cc = c0.view(B, 1, 1) + OFF_FOV.view(1, 1, FOV_SZ)
        return f24[b_i, :, rr, cc].permute(0, 3, 1, 2).contiguous()

    class FoveatedSpatialViTWM(nn.Module):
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
            c12 = torch.linspace(-1.0, 1.0, 12)
            yy12, xx12 = torch.meshgrid(c12, c12, indexing="ij")
            self.register_buffer("grid12", torch.stack([xx12, yy12], dim=0).unsqueeze(0))
            c24 = torch.linspace(-1.0, 1.0, 24)
            yy24, xx24 = torch.meshgrid(c24, c24, indexing="ij")
            self.register_buffer("grid24", torch.stack([xx24, yy24], dim=0).unsqueeze(0))

        def forward(self, f_periph, f_fovea, a_t, r0, c0):
            B = f_periph.shape[0]
            Fsz = self.fov_sz
            xy12 = self.grid12.expand(B, -1, -1, -1)
            a12 = a_t.unsqueeze(-1).unsqueeze(-1).expand(B, -1, 12, 12)
            hp = self.in_periph(torch.cat([f_periph, xy12, a12], dim=1))
            tok_p = hp.flatten(2).transpose(1, 2) + self.pos_periph + self.stream_emb[0].squeeze(0)
            xy24_crop = crop_fovea_batch(self.grid24.expand(B, -1, -1, -1), r0, c0)
            pos24_crop = crop_fovea_batch(self.pos_global24.expand(B, -1, -1, -1), r0, c0)
            a_f = a_t.unsqueeze(-1).unsqueeze(-1).expand(B, -1, Fsz, Fsz)
            hf = self.in_fovea(torch.cat([f_fovea, xy24_crop, a_f], dim=1)) + pos24_crop
            tok_f = hf.flatten(2).transpose(1, 2) + self.stream_emb[1].squeeze(0)
            tok = torch.cat([tok_p, tok_f], dim=1)
            a_c = a_t + self.act_emb(a_t)
            for blk in self.blocks:
                tok = blk(tok, a_c)
            tok = self.out_norm(tok)
            dp = tok[:, :144].transpose(1, 2).reshape(B, -1, 12, 12)
            df = tok[:, 144:].transpose(1, 2).reshape(B, -1, Fsz, Fsz)
            return f_periph + self.out_periph(dp), f_fovea + self.out_fovea(df)

    PROBE_ACTS_8 = torch.tensor([
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
    ], device=device, dtype=torch.float32)
    RR12 = torch.arange(12, device=device, dtype=torch.float32).view(1, 1, 12, 1)
    CC12 = torch.arange(12, device=device, dtype=torch.float32).view(1, 1, 1, 12)

    @torch.no_grad()
    def get_fovea_box(model, f12, f24):
        B, C, _, _ = f12.shape
        K = 8
        r_mid = torch.full((B * K,), 7, device=device, dtype=torch.long)
        c_mid = torch.full((B * K,), 7, device=device, dtype=torch.long)
        f12_r = f12.unsqueeze(1).expand(B, K, C, 12, 12).reshape(B * K, C, 12, 12)
        ff_m = f24[:, :, 7:17, 7:17].unsqueeze(1).expand(B, K, C, FOV_SZ, FOV_SZ).reshape(B * K, C, FOV_SZ, FOV_SZ)
        a_r = PROBE_ACTS_8.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            p_out, _ = model(f12_r, ff_m, a_r, r_mid, c_mid)
        sens = p_out.float().reshape(B, K, C, 12, 12).var(dim=1).mean(dim=1, keepdim=True)
        m12 = sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)
        w = m12 ** 2
        ws = w.sum(dim=(2, 3), keepdim=True) + 1e-8
        cy = (w * RR12).sum(dim=(2, 3)) / ws.squeeze(-1).squeeze(-1)
        cx = (w * CC12).sum(dim=(2, 3)) / ws.squeeze(-1).squeeze(-1)
        r0 = torch.round(2.0 * cy.squeeze(1) + 0.5 - FOV_SZ / 2.0).long().clamp(0, 14)
        c0 = torch.round(2.0 * cx.squeeze(1) + 0.5 - FOV_SZ / 2.0).long().clamp(0, 14)
        return r0, c0

    ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
    st_te_np = states[TRAIN_EPS:]
    th_te = np.arctan2(st_te_np[:, :, 5], st_te_np[:, :, 4])
    dth_10 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 10] - th_te[:, 0]), np.cos(th_te[:, 10] - th_te[:, 0]))))
    rot_ep_mask = dth_10 > 15.0

    sf12_te_0 = sf12_all[TRAIN_EPS:, 0].to(device=device, dtype=torch.float32)
    sf24_te_0_gpu = sf24_te_0.to(device=device, dtype=torch.float32)
    y0_pred = oracle_12(sf12_te_0).float().cpu().numpy()
    th0_gt = np.arctan2(st_te_np[:, 0, 5], st_te_np[:, 0, 4])
    th0_pr = np.arctan2(y0_pred[:, 5], y0_pred[:, 4])

    rows = []
    for seed in [0, 1, 2]:
        model = FoveatedSpatialViTWM().to(device)
        ck = torch.load(f"results_v17/checkpoints/v17_foveated_seed{seed}.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        model.eval()
        for mode in ["periph_steered", "periph_wrong_box"]:
            r0, c0 = get_fovea_box(model, sf12_te_0, sf24_te_0_gpu)
            if mode == "periph_wrong_box":
                r0 = (14 - r0).clamp(0, 14)
                c0 = (14 - c0).clamp(0, 14)
            f_p = sf12_te_0.clone()
            f_f = crop_fovea_batch(sf24_te_0_gpu, r0, c0)
            metrics_h = {}
            with torch.no_grad():
                for h in range(1, 11):
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        f_p, f_f = model(f_p, f_f, ac_te_gpu[:, h - 1], r0, c0)
                        f_p, f_f = f_p.float(), f_f.float()
                    if h in (5, 10):
                        yp = oracle_12(f_p).float().cpu().numpy()
                        gt = st_te_np[:, h]
                        th_gt = np.arctan2(gt[:, 5], gt[:, 4])
                        th_pr = np.arctan2(yp[:, 5], yp[:, 4])
                        dth_gt = np.arctan2(np.sin(th_gt - th0_gt), np.cos(th_gt - th0_gt))
                        dth_pr = np.arctan2(np.sin(th_pr - th0_pr), np.cos(th_pr - th0_pr))
                        corr = float(np.corrcoef(dth_gt, dth_pr)[0, 1]) if np.std(dth_pr) > 1e-6 else 0.0
                        metrics_h[f"bpos_h{h}"] = round(r2_np(gt[:, 2:4], yp[:, 2:4]), 4)
                        metrics_h[f"bori_h{h}"] = round(r2_np(gt[:, 4:6], yp[:, 4:6]), 4)
                        metrics_h[f"rot_mae_h{h}"] = round(ang_mae_deg(gt[rot_ep_mask, 4:6], yp[rot_ep_mask, 4:6]), 2)
                        metrics_h[f"dth_corr_h{h}"] = round(corr, 4)
            row = {"seed": seed, "mode": mode, **metrics_h}
            print(row, flush=True)
            rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = "results_v17/colab_v17_seam_audit.csv"
    df.to_csv(out_csv, index=False)
    print("\n=== v17 Fovea Seam Audit (Pure 12x12 Peripheral Stream, NO Paste Seam) — 3-Seed Means ===", flush=True)
    print(df.groupby("mode").mean(numeric_only=True).round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
