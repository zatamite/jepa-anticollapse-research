"""
JEPA v17C (Local RTX 5070 Ti — Zero-Retraining Production Ensemble Check):
3-Seed Weight-Tied Looped Ensemble (3 x 1.67M = 5.01M total params ~ one 6L model)
on the exact v17B `rotation_stress_10` H=12 Terminal MPPI benchmark.

Reuses saved `results_v17b/checkpoints/v17b_looped_2L_x4_seed{0,1,2}.pt`.
Tests whether averaging 3 tiny looped seeds cancels single-seed variance
(Seeds 0/1/2: 81.9% / 51.1% / 53.1%) and beats single untied_6L (58.89% / 33.18°).
"""

import math
import os
import time

import numpy as np
import pandas as pd
import pymunk
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, AutoModel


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

    OUT_DIR = "results_v17b"
    CKPT_DIR = os.path.join(OUT_DIR, "checkpoints")
    DINO_MODEL_ID = "facebook/dinov2-base"
    IMG_HI = 336
    PCA_DIM = 64
    GRID_SZ = 12
    ARENA_HALF = 1.80
    AGENT_LIMIT = 1.55
    STEP_SCALE = 0.28
    DT_STEP = 0.20
    SUBSTEPS = 10
    AGENT_RAD = 0.17
    PLAN_STEPS = 20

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

    class LoopedSpatialViTWM(nn.Module):
        def __init__(self, in_ch: int = 64, grid_sz: int = 12, dim: int = 256, core_depth: int = 2, max_loops: int = 4, num_heads: int = 8, act_dim: int = 2):
            super().__init__()
            self.grid_sz = grid_sz
            self.max_loops = max_loops
            self.in_proj = nn.Sequential(nn.Conv2d(in_ch + 2 + act_dim, dim, kernel_size=3, padding=1), nn.GroupNorm(8, dim), nn.SiLU())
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
            if k == 0:
                tok = h0 + self.loop_tok_emb.weight[0].view(1, 1, -1)
            else:
                gate_k = torch.sigmoid(self.reinj_gate[k]).view(1, 1, -1)
                tok = tok + gate_k * h0 + self.loop_tok_emb.weight[k].view(1, 1, -1)
            ak = a_c + self.loop_act_emb.weight[k].view(1, -1)
            for blk in self.core_blocks:
                tok = blk(tok, ak)
            return tok

        def forward(self, f_t, a_t, n_loops=None):
            K = self.max_loops if n_loops is None else n_loops
            h0, a_c = self._encode_init(f_t, a_t)
            tok = torch.zeros_like(h0)
            for k in range(K):
                tok = self._run_loop(tok, h0, a_c, k)
            return self._decode_delta(f_t, tok)

    # Load frozen DINOv2-base
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
    for p_ in dino_model.parameters():
        p_.requires_grad = False
    dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    # Load all 3 saved looped_2L_x4 checkpoints & verify shared PCA-64 basis
    models = []
    pm24_ref = pp24_ref = None
    total_params_m = 0.0
    for seed in [0, 1, 2]:
        ckpt_path = os.path.join(CKPT_DIR, f"v17b_looped_2L_x4_seed{seed}.pt")
        assert os.path.exists(ckpt_path), f"Missing {ckpt_path}"
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        pm_s = ck["pm24"].to(device=device, dtype=torch.float32)
        pp_s = ck["pp24"].to(device=device, dtype=torch.float32)
        if pm24_ref is None:
            pm24_ref, pp24_ref = pm_s, pp_s
        else:
            assert torch.allclose(pm_s, pm24_ref, atol=1e-5), f"Seed {seed} pm24 mismatch!"
            assert torch.allclose(pp_s, pp24_ref, atol=1e-5), f"Seed {seed} pp24 mismatch!"
        m = LoopedSpatialViTWM(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, core_depth=2, max_loops=4, num_heads=8, act_dim=2).to(device)
        m.load_state_dict(ck["model_state"])
        m.eval()
        pm = count_params_m(m)
        total_params_m += pm
        models.append(m)
        print(f"Loaded {os.path.basename(ckpt_path)} ({pm:.3f}M params)", flush=True)
    pm24, pp24 = pm24_ref, pp24_ref
    print(f"Ensemble total params: {total_params_m:.3f}M (vs untied_6L: 4.316M)", flush=True)

    PROBE_ACTS_8 = torch.tensor([
        [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
        [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
    ], device=device, dtype=torch.float32)

    @torch.no_grad()
    def compute_cf_mask(model, f_grid):
        B, C, G, _ = f_grid.shape
        pa = PROBE_ACTS_8
        K = pa.shape[0]
        f_rep = f_grid.unsqueeze(1).expand(B, K, C, G, G).reshape(B * K, C, G, G)
        a_rep = pa.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            preds = model(f_rep, a_rep, n_loops=4).float().reshape(B, K, C, G, G)
        sens = preds.var(dim=1).mean(dim=1, keepdim=True)
        return sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)

    @torch.no_grad()
    def compute_cf_mask_ens(f_grid):
        return sum(compute_cf_mask(m, f_grid) for m in models) / len(models)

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
    def plan_mppi_ens_h12(f12_c, f12_g, mg_12, state_dict):
        horizon, n_samples, iters = 12, 128, 3
        mu = (
            torch.cat([state_dict["prev_mu"][1:], state_dict["prev_mu"][-1:]], dim=0).clone()
            if state_dict.get("prev_mu") is not None
            else torch.zeros(horizon, 2, device=device)
        )
        std = torch.full((horizon, 2), 0.65, device=device)
        mc = compute_cf_mask_ens(f12_c)
        w_m = ((0.45 * mc + mg_12).clamp(max=1.0) ** 1.5)
        w_m = w_m / (w_m.mean(dim=(2, 3), keepdim=True) + 1e-6)
        f0 = f12_c.expand(n_samples, -1, -1, -1)
        fg = f12_g.expand(n_samples, -1, -1, -1)

        best_seq = mu.clone()
        best_val = float("inf")
        step_disagreements = []
        for it in range(iters):
            if it == 0:
                a_mu = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(96, horizon, 0.65)).clamp(-1.0, 1.0)
                a_mu[0] = mu
                acts = torch.cat([ORBITAL_ARCS_12, a_mu], dim=0)
            else:
                acts = (mu.unsqueeze(0) + std.unsqueeze(0) * sample_correlated_noise(n_samples, horizon, 0.65)).clamp(-1.0, 1.0)
                acts[0] = best_seq

            fs = [f0, f0, f0]
            costs = [torch.zeros(n_samples, device=device) for _ in models]
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(horizon):
                    ah = acts[:, h]
                    for mi_idx, m in enumerate(models):
                        fs[mi_idx] = m(fs[mi_idx], ah, n_loops=4)
                    w_h = TERM_WEIGHTS_12[h]
                    if w_h > 0.0:
                        for mi_idx in range(len(models)):
                            costs[mi_idx] = costs[mi_idx] + w_h * ((fs[mi_idx].float() - fg).abs() * w_m).mean(dim=(1, 2, 3))
            cost_stack = torch.stack(costs, dim=0)
            cost = cost_stack.mean(dim=0)
            step_disagreements.append(float(cost_stack.std(dim=0).mean().item()))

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
        return mu[0].cpu().numpy(), float(np.mean(step_disagreements))

    # Build exact v17B rotation_stress_10 suite (rng=9090)
    rot_rng = np.random.default_rng(9090)
    rot_tasks = []
    init_bd_chk, init_oe_chk = [], []
    while len(rot_tasks) < 10:
        ax0, ay0, tx0, ty0, th0 = sample_safe_init(rot_rng)
        sim = PushTWorld(ax0, ay0, tx0, ty0, th0)
        st0 = sim.get_state()
        off = rot_rng.normal(0.0, 0.32, size=2).astype(np.float32)
        push_dir = (st0[2:4] + off) - st0[0:2]
        push_dir = push_dir / (float(np.linalg.norm(push_dir)) + 1e-6)
        for _ in range(12):
            st_g = sim.step(np.clip(push_dir + rot_rng.normal(0.0, 0.22, size=2), -1.0, 1.0).astype(np.float32))
        th_g = math.atan2(st_g[5], st_g[4])
        dth_g = abs(math.degrees(math.atan2(math.sin(th_g - th0), math.cos(th_g - th0))))
        if dth_g >= 35.0:
            rot_tasks.append((
                (ax0, ay0, tx0, ty0, th0), st_g,
                rot_rng.uniform(0, 2*math.pi, 4).astype(np.float32),
                rot_rng.uniform(0, 2*math.pi, 4).astype(np.float32),
                rot_rng.normal(0, 1.0, 8).astype(np.float32),
                rot_rng.normal(0, 1.0, (PLAN_STEPS + 1, 8)).astype(np.float32),
            ))
            init_bd_chk.append(float(np.linalg.norm(st0[2:4] - st_g[2:4])))
            init_oe_chk.append(dth_g)

    chk_bd = float(np.mean(init_bd_chk))
    chk_oe = float(np.mean(init_oe_chk))
    print(f"CHECKSUM rotation_stress_10: init_block_dist={chk_bd:.4f} (ref 0.9180) | init_ori_err_deg={chk_oe:.2f} (ref 80.73)", flush=True)
    assert abs(chk_bd - 0.9180) < 0.002 and abs(chk_oe - 80.73) < 0.15, "Task suite checksum mismatch!"

    print("\n=== Running 3-Seed Looped Ensemble (5.01M params) on rotation_stress_10 ===", flush=True)
    g_frames = np.stack([render_pusht_336(t[1], np.sin(t[3]), t[4]) for t in rot_tasks], axis=0)
    g12 = encode_live_12(g_frames)
    mg12 = compute_cf_mask_ens(g12)

    torch.cuda.synchronize()
    t_c = time.time()
    ep_rows = []
    init_bd, final_bd, min_bd, init_oe, final_oe, min_oe, disags = [], [], [], [], [], [], []
    for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(rot_tasks):
        world = PushTWorld(*init_cfg)
        st = world.get_state()
        th_g = math.atan2(st_g[5], st_g[4])
        def oerr(s_):
            th_c = math.atan2(s_[5], s_[4])
            return abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g))))
        bd0 = float(np.linalg.norm(st[2:4] - st_g[2:4]))
        oe0 = oerr(st)
        bhist = [bd0]
        ohist = [oe0]
        ep_disags = []
        pstate = {}
        for t in range(PLAN_STEPS):
            fr_t = render_pusht_336(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])
            f12_c = encode_live_12(fr_t[None])
            act, d_std = plan_mppi_ens_h12(f12_c, g12[idx:idx+1], mg12[idx:idx+1], pstate)
            ep_disags.append(d_std)
            st = world.step(act)
            bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            ohist.append(oerr(st))
        init_bd.append(bd0); final_bd.append(bhist[-1]); min_bd.append(min(bhist))
        init_oe.append(oe0); final_oe.append(ohist[-1]); min_oe.append(min(ohist))
        mean_d = float(np.mean(ep_disags))
        disags.append(mean_d)
        erow = {
            "ep": idx,
            "init_block_dist": round(bd0, 4), "final_block_dist": round(bhist[-1], 4), "min_block_dist": round(min(bhist), 4),
            "init_ori_err_deg": round(oe0, 2), "final_ori_err_deg": round(ohist[-1], 2), "min_ori_err_deg": round(min(ohist), 2),
            "ori_err_reduction_pct": round(100.0 * (1.0 - ohist[-1] / max(oe0, 1e-6)), 2),
            "mean_ens_cost_std": round(mean_d, 4),
        }
        print(f"  Ep {idx}: ori {oe0:.1f}° -> {ohist[-1]:.1f}° (min {min(ohist):.1f}°) | dist {bd0:.3f} -> {bhist[-1]:.3f} | ens_std={mean_d:.4f}", flush=True)
        ep_rows.append(erow)

    torch.cuda.synchronize()
    eval_sec = round(time.time() - t_c, 1)
    mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
    ioe, foe = float(np.mean(init_oe)), float(np.mean(final_oe))
    summary = {
        "suite": "rotation_stress_10",
        "arm": "looped_2L_x4_ensemble3",
        "params_M": round(total_params_m, 3),
        "mppi_eval_sec": eval_sec,
        "init_block_dist": round(mi, 4),
        "final_block_dist": round(mf, 4),
        "min_block_dist": round(float(np.mean(min_bd)), 4),
        "block_dist_reduction_pct": round(100.0 * (1.0 - mf / mi), 2),
        "init_ori_err_deg": round(ioe, 2),
        "final_ori_err_deg": round(foe, 2),
        "min_ori_err_deg": round(float(np.mean(min_oe)), 2),
        "ori_err_reduction_pct": round(100.0 * (1.0 - foe / max(ioe, 1e-6)), 2),
        "mean_ens_cost_std": round(float(np.mean(disags)), 4),
        "pass_rot_gate": (100.0 * (1.0 - foe / max(ioe, 1e-6)) >= 40.0) and (foe <= 45.0),
    }

    pd.DataFrame(ep_rows).to_csv(os.path.join(OUT_DIR, "colab_v17c_ensemble_episodes.csv"), index=False)
    pd.DataFrame([summary]).to_csv(os.path.join(OUT_DIR, "colab_v17c_ensemble_mppi.csv"), index=False)

    print("\n=== v17C vs v17B Comparison on rotation_stress_10 ===", flush=True)
    print(f"  untied_6L_baseline     (4.316M, 124.3s): 58.89% ori red | 33.18° final | 2/3 PASS (79.2 / 40.8 / 56.7)")
    print(f"  looped_2L_x4_always    (1.670M, 166.4s): 62.06% ori red | 30.63° final | 3/3 PASS (81.9 / 51.1 / 53.1)")
    print(f"  looped_2L_x4_ensemble3 ({summary['params_M']:.3f}M, {eval_sec:5.1f}s): {summary['ori_err_reduction_pct']:.2f}% ori red | {summary['final_ori_err_deg']:.2f}° final | min {summary['min_ori_err_deg']:.2f}° | dist_red {summary['block_dist_reduction_pct']:.2f}% | gate={'PASS' if summary['pass_rot_gate'] else 'FAIL'}", flush=True)
    print("ALL v17C ENSEMBLE ARTIFACTS SAVED!", flush=True)


if __name__ == "__main__":
    main()
