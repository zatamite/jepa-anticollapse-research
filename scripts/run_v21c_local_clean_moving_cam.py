"""Local RTX 5070 Ti v21C: Clean Non-Clipping Moving-Camera Test (RSZ=560, PAD=224, gain=12px).

Directly fixes the 51.52% wall-clipping confound diagnosed by Mac Priority #5:
  - Old v21/v21B: RSZ=420, PAD=84, gain=18px -> 51.52% clipped steps, 22.68% wall stalls, OLS slope 0.417 vs 0.643 GT (R^2=0.669)
  - New v21C:     RSZ=560, PAD=224, gain=12px -> ~4% clipped steps, ~1.4% stalls, OLS slope ~0.418 vs 0.429 GT (R^2=0.978)

Also upgrades residual sparsity to lambda_l1=0.05 (per Mac Priority #2) and scores masks on THREE definitions:
  - int8   ([2:-2, 2:-2] interior)
  - full12 (all 12x12 patches, zero center-crop hack)
  - far12  (background >=1 patch away from arm via 3x3 max-pool dilation, isolating aliasing from 1-patch arm halo)

Outputs in results_v21c/:
  - local_v21c_ego_flow_audit.csv
  - local_v21c_mask_audit.csv
  - local_v21c_mppi.csv
  - local_v21c_ego_masks.png
  - local_v21c_dashboard.png
"""

import csv
import gc
import math
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from dm_control.rl import control
from dm_control.suite import reacher
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_v21b_local_ego_factorized import (
    AdaLNTransformerBlock,
    SpatialViTWM2Frame,
    EgoFactorizedSpatialViTWM2Frame,
    compute_cf_mask,
    compute_cf_mask_ego_align,
    compute_center_crop_mask,
    compute_ego_res_mask,
    refresh_cached_ego_masks,
    train_or_load_ego_wm,
    sample_corr_noise,
    inspect_dm_domain,
    set_seed,
    count_params_m,
    append_csv_row,
    load_done_keys,
)

OUT_DIR = "results_v21c"
os.makedirs(OUT_DIR, exist_ok=True)

IMG_HI = 336
BG_CANVAS = 680          # 120 px independent background pan margin on top of RSZ=560
RSZ = 560
PAD = RSZ - IMG_HI       # 224 px camera pan margin
CAM_GAIN = 12.0          # px per unit action
GT_SHIFT_PATCH = CAM_GAIN / (IMG_HI / 12.0)  # 0.428571 patches per unit action

PCA_DIM = 96
GRID_SZ = 12
DINO_LAYER = 4
DINO_MODEL_ID = "facebook/dinov2-base"

E_TR, E_TE, E_LEN, E_REP = 1000, 100, 25, 2
E_TOT = E_TR + E_TE
SEED = 0
LAMBDA_L1 = 0.05

device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def load_reacher_highres(off_sz=640, render_sz=RSZ, prefer_cams=("fixed", "top", "cam0")):
    xml_str, assets = reacher.get_model_and_assets()
    xml_s = xml_str.decode("utf-8") if isinstance(xml_str, bytes) else xml_str
    tag = f'<global offwidth="{off_sz}" offheight="{off_sz}"/>'
    if "<visual>" in xml_s:
        xml_s = xml_s.replace("<visual>", f"<visual>{tag}", 1)
    else:
        xml_s = xml_s.replace("</mujoco>", f"<visual>{tag}</visual></mujoco>")
    phys = reacher.Physics.from_xml_string(xml_s, assets)
    task = reacher.Reacher(target_size=reacher._SMALL_TARGET, random=2026)
    env = control.Environment(phys, task, time_limit=reacher._DEFAULT_TIME_LIMIT)
    cam_names = [phys.model.id2name(i, "camera") or f"cam_{i}" for i in range(phys.model.ncam)]
    cam_id = 0
    for pref in prefer_cams:
        if pref in cam_names:
            cam_id = cam_names.index(pref)
            break
    fg_ids = []
    for gid in range(phys.model.ngeom):
        gname = phys.model.id2name(gid, "geom") or f"geom_{gid}"
        bid = int(phys.model.geom_bodyid[gid])
        bname = phys.model.id2name(bid, "body") or f"body_{bid}"
        if "target" in gname.lower() or "target" in bname.lower():
            phys.model.geom_rgba[gid, 3] = 0.0
        elif bid > 0 and all(k not in gname.lower() for k in ("ground", "wall", "floor", "rail")):
            fg_ids.append(gid)
    fg_ids = np.array(fg_ids, dtype=np.int32)
    env.reset()
    rgb = phys.render(height=render_sz, width=render_sz, camera_id=cam_id)
    seg = phys.render(height=render_sz, width=render_sz, camera_id=cam_id, segmentation=True)
    fg_mask = np.isin(seg[..., 0], fg_ids)
    assert fg_mask.any() and (~fg_mask).any(), f"Bad fg_mask at {render_sz}x{render_sz}!"
    print(f"[SMOKE OK] reacher/hard {render_sz}x{render_sz} (off={off_sz}): cam={cam_id} ({cam_names[cam_id] if cam_names else 'default'}) | rgb={rgb.shape} seg={seg.shape} | fg_frac={fg_mask.mean():.4f} | fg_ids={fg_ids.tolist()}")
    return env, cam_id, fg_ids


def sample_bg_motion_v21c(rng, n_bgs):
    return {
        "bg_idx": int(rng.integers(0, n_bgs)),
        "x0": float(rng.uniform(10.0, BG_CANVAS - RSZ - 10.0)),
        "y0": float(rng.uniform(10.0, BG_CANVAS - RSZ - 10.0)),
        "vx": float(rng.uniform(-4.0, 4.0)),
        "vy": float(rng.uniform(-4.0, 4.0)),
        "exp_phase": float(rng.uniform(0.0, 2 * math.pi)),
        "exp_freq": float(rng.uniform(0.18, 0.42)),
        "exp_amp": float(rng.uniform(0.08, 0.18)),
        "tint": rng.uniform(0.88, 1.12, size=3).astype(np.float32),
    }


def render_composited_v21c(phys, cam_id, fg_geom_ids, bg_bank, bg_cfg, t_step):
    rgb = phys.render(height=RSZ, width=RSZ, camera_id=cam_id).astype(np.float32) / 255.0
    seg = phys.render(height=RSZ, width=RSZ, camera_id=cam_id, segmentation=True)
    fg_mask = np.isin(seg[..., 0], fg_geom_ids)
    max_off = BG_CANVAS - RSZ
    cx = int(round(np.clip(bg_cfg["x0"] + bg_cfg["vx"] * t_step, 0, max_off)))
    cy = int(round(np.clip(bg_cfg["y0"] + bg_cfg["vy"] * t_step, 0, max_off)))
    crop = bg_bank[bg_cfg["bg_idx"]][cy:cy + RSZ, cx:cx + RSZ].astype(np.float32) / 255.0
    exp = 0.78 * (1.0 + bg_cfg["exp_amp"] * math.sin(bg_cfg["exp_phase"] + bg_cfg["exp_freq"] * t_step))
    crop = np.clip(crop * exp * bg_cfg["tint"][None, None, :], 0.0, 1.0)
    comp = np.where(fg_mask[..., None], rgb, crop).transpose(2, 0, 1).astype(np.float32)
    return comp, fg_mask


def step_cam_xy_v21c(cx, cy, act2):
    nx = float(np.clip(cx + CAM_GAIN * float(act2[0]), 0.0, float(PAD)))
    ny = float(np.clip(cy + CAM_GAIN * float(act2[1]), 0.0, float(PAD)))
    return nx, ny


def train_or_load_baseline_wm(ckpt_path, seed, sf_tr, ac_tr_gpu, ep_len, pm, pp, pca_scale,
                              epochs=35, roll_h=3, batch_eps=16, samples_per_ep=4):
    model = SpatialViTWM2Frame(in_ch=PCA_DIM, grid_sz=GRID_SZ, dim=256, depth=6, num_heads=8, act_dim=2).to(device)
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
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        ep_mse = 0.0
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
            loss = 0.0
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                for h in range(roll_h):
                    a_h = act[bi, ts + h].reshape(-1, 2)
                    tgt = seq[bi, ts + h + 1].reshape(-1, PCA_DIM, GRID_SZ, GRID_SZ).float()
                    f_next = model(f_prev, f_cur, a_h)
                    loss = loss + ((f_next - tgt) ** 2).mean() / roll_h
                    f_prev, f_cur = f_cur, f_next
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep+1} in {ckpt_path}: {loss}")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_mse += float(loss.detach().item())
            n_steps += 1
        sched.step()
        if (ep + 1) in (1, 10, 20, 30, epochs):
            print(f"    [{os.path.basename(ckpt_path)}] ep {ep+1:2d}/{epochs} | mse={ep_mse/n_steps:.4f} ({time.time()-t_run:.1f}s)")
    torch.cuda.synchronize()
    tr_sec = round(time.time() - t_run, 1)
    torch.save({
        "model_state": model.state_dict(), "pm": pm.cpu(), "pp": pp.cpu(),
        "pca_scale": float(pca_scale), "train_sec": tr_sec, "params_M": count_params_m(model),
    }, ckpt_path)
    model.eval()
    return model, tr_sec


def score_mask_3way(label, mfn, model, sf_te_g, fg12):
    cv_i, bv_i, cv_f, bv_f, cv_far, bv_far = [], [], [], [], [], []
    # Precompute dilated foreground mask (3x3 max-pool) for far12 metric
    fg_t = torch.from_numpy((fg12 > 0.20).astype(np.float32)).reshape(-1, 1, GRID_SZ, GRID_SZ)
    fg_dil = F.max_pool2d(fg_t, kernel_size=3, stride=1, padding=1).reshape(E_TE, E_LEN + 1, GRID_SZ, GRID_SZ).numpy() > 0.5
    with torch.no_grad():
        for t_i in [3, 8, 13, 18, 22]:
            mb = mfn(model, sf_te_g[:, t_i - 1].float(), sf_te_g[:, t_i].float())[:, 0].cpu().numpy()
            for ep in range(E_TE):
                fm_f = fg12[ep, t_i] > 0.20
                bm_f = fg12[ep, t_i] < 0.05
                bm_far = (~fg_dil[ep, t_i]) & bm_f
                if fm_f.any() and bm_f.any():
                    cv_f.append(float(mb[ep][fm_f].mean()))
                    bv_f.append(float(mb[ep][bm_f].mean()))
                if fm_f.any() and bm_far.any():
                    cv_far.append(float(mb[ep][fm_f].mean()))
                    bv_far.append(float(mb[ep][bm_far].mean()))
                fm_i = fm_f[2:-2, 2:-2]
                bm_i = bm_f[2:-2, 2:-2]
                mi = mb[ep][2:-2, 2:-2]
                if fm_i.any() and bm_i.any():
                    cv_i.append(float(mi[fm_i].mean()))
                    bv_i.append(float(mi[bm_i].mean()))
    ci, bi = float(np.mean(cv_i)), float(np.mean(bv_i))
    cf, bf = float(np.mean(cv_f)), float(np.mean(bv_f))
    cfar, bfar = float(np.mean(cv_far)), float(np.mean(bv_far))
    return {
        "arm_mask": label,
        "ctrl_int8": round(ci, 4), "bg_int8": round(bi, 4), "bg_to_ctrl_int8": round(bi / (ci + 1e-8), 4),
        "ctrl_full12": round(cf, 4), "bg_full12": round(bf, 4), "bg_to_ctrl_full12": round(bf / (cf + 1e-8), 4),
        "ctrl_far12": round(cfar, 4), "bg_far12": round(bfar, 4), "bg_to_ctrl_far12": round(bfar / (cfar + 1e-8), 4),
    }


@torch.no_grad()
def plan_mppi_v21c(model, f_prev, f_cur, f_goal, m_goal, mask_mode, state_dict,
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


def main():
    t0_all = time.time()
    print(f"=== v21C CLEAN NON-CLIPPING MOVING-CAM BENCHMARK (RSZ={RSZ}, PAD={PAD}, gain={CAM_GAIN}px, L1={LAMBDA_L1}) ===")
    print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

    z_bg = np.load(os.path.join("results_v21b", "v19_natural_bgs_300.npz"))
    print(f"Resizing photo bank from {z_bg['train_bgs'].shape[1]} -> BG_CANVAS={BG_CANVAS}...")
    train_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["train_bgs"]], axis=0)
    val_bgs = np.stack([np.asarray(Image.fromarray(im).resize((BG_CANVAS, BG_CANVAS), Image.BILINEAR), dtype=np.uint8) for im in z_bg["val_bgs"]], axis=0)
    print(f"Photo bank ready: train={train_bgs.shape}, val={val_bgs.shape}")

    env_e, cam_e, fg_e = load_reacher_highres(off_sz=640, render_sz=RSZ)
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
        big, fg_big = render_composited_v21c(phys_e, cam_e, fg_e, bank, bg_cfg, t_step)
        ix = int(round(np.clip(cx, 0, PAD)))
        iy = int(round(np.clip(cy, 0, PAD)))
        return big[:, iy:iy + IMG_HI, ix:ix + IMG_HI], fg_big[iy:iy + IMG_HI, ix:ix + IMG_HI]

    # Non-clipping trajectory generation (rng=20262130, cx0/cy0 ~ U[72, 152])
    rng_e = np.random.default_rng(20262130)
    e_qpos = np.zeros((E_TOT, E_LEN + 1, 2), dtype=np.float32)
    e_cxy = np.zeros((E_TOT, E_LEN + 1, 2), dtype=np.float32)
    e_acts = np.zeros((E_TOT, E_LEN, 2), dtype=np.float32)
    e_bgs = []
    clip_x = clip_y = clip_any = 0
    for e in range(E_TOT):
        e_reset(float(rng_e.uniform(-math.pi, math.pi)), float(rng_e.uniform(-2.35, 2.35)))
        e_qpos[e, 0] = phys_e.data.qpos[:2].copy()
        cx, cy = float(rng_e.uniform(72.0, 152.0)), float(rng_e.uniform(72.0, 152.0))
        e_cxy[e, 0] = [cx, cy]
        e_bgs.append(sample_bg_motion_v21c(rng_e, len(train_bgs) if e < E_TR else len(val_bgs)))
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
            raw_x = cx + CAM_GAIN * float(act[0])
            raw_y = cy + CAM_GAIN * float(act[1])
            cx, cy = step_cam_xy_v21c(cx, cy, act)
            if e < E_TR:
                cx_c = (cx != raw_x)
                cy_c = (cy != raw_y)
                clip_x += int(cx_c)
                clip_y += int(cy_c)
                clip_any += int(cx_c or cy_c)
            e_qpos[e, t + 1] = phys_e.data.qpos[:2].copy()
            e_cxy[e, t + 1] = [cx, cy]

    n_tr_steps = E_TR * E_LEN
    dx_p = (e_cxy[:E_TR, 1:, 0] - e_cxy[:E_TR, :-1, 0]).reshape(-1) / (IMG_HI / GRID_SZ)
    dy_p = (e_cxy[:E_TR, 1:, 1] - e_cxy[:E_TR, :-1, 1]).reshape(-1) / (IMG_HI / GRID_SZ)
    ax_tr = e_acts[:E_TR, :, 0].reshape(-1)
    ay_tr = e_acts[:E_TR, :, 1].reshape(-1)
    ols_x = float(np.dot(ax_tr, dx_p) / (np.dot(ax_tr, ax_tr) + 1e-12))
    ols_y = float(np.dot(ay_tr, dy_p) / (np.dot(ay_tr, ay_tr) + 1e-12))
    ols_mean = 0.5 * (ols_x + ols_y)
    print(f"[CAM GEOM CHECK] clip_x={100*clip_x/n_tr_steps:.2f}% | clip_y={100*clip_y/n_tr_steps:.2f}% | clip_any={100*clip_any/n_tr_steps:.2f}% | GT_slope={GT_SHIFT_PATCH:.4f} | OLS_slope={ols_mean:.4f} ({100*ols_mean/GT_SHIFT_PATCH:.1f}% recov)")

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

    print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
    dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
    dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, dtype=amp_dtype).to(device).eval()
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

    pca_path = os.path.join(OUT_DIR, "v21c_pca96_L4.pt")
    if os.path.exists(pca_path):
        pck = torch.load(pca_path, map_location=device, weights_only=False)
        pm6, pp6, sc6 = pck["pm"].float().to(device), pck["pp"].float().to(device), float(pck["pca_scale"])
        print(f"Loaded cached v21C Layer-4 PCA-96 basis (scale={sc6:.4f})")
    else:
        samp = []
        with torch.no_grad():
            for e in range(0, E_TR, 25):
                x336 = torch.from_numpy(render_e_ep(e, False)).to(device=device, dtype=amp_dtype)
                o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:].reshape(-1, 768).float()
                samp.append(o24[torch.randperm(o24.shape[0], device=device)[:900]])
            X_s = torch.cat(samp, dim=0)
            pm6 = X_s.mean(dim=0, keepdim=True)
            _, _, V = torch.pca_lowrank(X_s - pm6, q=PCA_DIM, center=False)
            pp6 = V[:, :PCA_DIM].contiguous()
            sc6 = float(((X_s - pm6) @ pp6).std().item()) + 1e-6
        torch.save({"pm": pm6.cpu(), "pp": pp6.cpu(), "pca_scale": sc6}, pca_path)
        print(f"Fit & cached v21C Layer-4 PCA-96 basis (scale={sc6:.4f})")

    sf_L6 = torch.empty((E_TOT, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ), device=device, dtype=torch.float16)
    e_fg12 = np.zeros((E_TE, E_LEN + 1, GRID_SZ, GRID_SZ), dtype=np.float32)
    vis_frames = 0
    t_ex = time.time()
    print(f"Extracting Layer-4 12x12x96 fp16 features for {E_TOT} non-clipping moving-cam episodes...")
    with torch.no_grad():
        for e in range(0, E_TOT, 4):
            bs = min(4, E_TOT - e)
            ims = []
            for k in range(bs):
                ek = e + k
                if ek >= E_TR:
                    imk, mk = render_e_ep(ek, True)
                    ims.append(imk)
                    vis_frames += int((mk.reshape(E_LEN + 1, -1).sum(axis=1) > 0).sum())
                    e_fg12[ek - E_TR] = F.avg_pool2d(torch.from_numpy(mk.astype(np.float32)).unsqueeze(1), IMG_HI // GRID_SZ, IMG_HI // GRID_SZ).squeeze(1).numpy()
                else:
                    ims.append(render_e_ep(ek, False))
            x336 = torch.from_numpy(np.concatenate(ims, axis=0)).to(device=device, dtype=amp_dtype)
            o24 = dino_model(pixel_values=(x336 - dino_mean) / dino_std, interpolate_pos_encoding=True, output_hidden_states=True).hidden_states[DINO_LAYER][:, 1:]
            g24 = (((o24.float() - pm6) @ pp6) / sc6).reshape(bs * (E_LEN + 1), 24, 24, PCA_DIM).permute(0, 3, 1, 2)
            sf_L6[e:e + bs] = F.avg_pool2d(g24, 2, 2).reshape(bs, E_LEN + 1, PCA_DIM, GRID_SZ, GRID_SZ).half()
            if (e + bs) % 200 == 0 or (e + bs) == E_TOT:
                print(f"  extracted {e+bs}/{E_TOT} ({time.time()-t_ex:.1f}s)")
    tot_te_fr = E_TE * (E_LEN + 1)
    fg_mean_frac = float(e_fg12.mean())
    print(f"[VISIBILITY CHECK] test frames w/ visible arm: {vis_frames}/{tot_te_fr} ({100*vis_frames/tot_te_fr:.2f}%) | mean fg_frac={fg_mean_frac:.4f}")
    assert vis_frames / tot_te_fr >= 0.95, f"Arm visibility too low: {vis_frames}/{tot_te_fr}"

    e_ac_tr = torch.from_numpy(e_acts[:E_TR]).to(device=device, dtype=torch.float32)
    sf_tr_g, sf_te_g = sf_L6[:E_TR], sf_L6[E_TR:]

    flow_csv = os.path.join(OUT_DIR, "local_v21c_ego_flow_audit.csv")
    mask_csv = os.path.join(OUT_DIR, "local_v21c_mask_audit.csv")
    mppi_csv = os.path.join(OUT_DIR, "local_v21c_mppi.csv")
    done_flow = load_done_keys(flow_csv, ["arm"])
    done_mask = load_done_keys(mask_csv, ["arm_mask"])
    done_mppi = load_done_keys(mppi_csv, ["controller"])

    # Exact 20-goal moving-camera MPPI task suite (eg_rng=20262135, cx=cy=PAD/2=112)
    E_TW10 = [0.0, 0.0, 0.0, 0.0, 0.20, 0.40, 0.70, 1.10, 1.70, 3.50]
    eg_rng = np.random.default_rng(20262135)
    e_tasks, e_gframes = [], []
    while len(e_tasks) < 20:
        st0 = e_reset(float(eg_rng.uniform(-math.pi, math.pi)), float(eg_rng.uniform(-2.2, 2.2)))
        qi = phys_e.data.qpos[:2].copy()
        td = eg_rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
        for _ in range(12):
            stg = e_step(np.clip(td + eg_rng.normal(0.0, 0.20, size=2), -1.0, 1.0))
        qg = phys_e.data.qpos[:2].copy()
        if float(np.linalg.norm(st0[4:6] - stg[4:6])) >= 0.14:
            cl = sample_bg_motion_v21c(eg_rng, len(val_bgs))
            cg = sample_bg_motion_v21c(eg_rng, len(val_bgs))
            while cg["bg_idx"] == cl["bg_idx"]:
                cg["bg_idx"] = int(eg_rng.integers(0, len(val_bgs)))
            e_tasks.append((qi, qg, stg, cl, cg))
            e_reset(qg[0], qg[1])
            ig, _ = render_moving_cam(val_bgs, cg, 0, PAD / 2.0, PAD / 2.0)
            e_gframes.append(ig)
    e_gframes = np.stack(e_gframes)
    e_gf12 = encode_12(e_gframes, pm6, pp6, sc6)

    def run_mppi_eval(cname, mdl, mask_mode):
        if (cname,) in done_mppi:
            print(f"  [RESUME] Skip MPPI {cname}")
            return
        gm = compute_ego_res_mask(mdl, e_gf12, e_gf12, fast_4=False) if mask_mode == "ego_res" else None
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
            fp = encode_12(fr0[None], pm6, pp6, sc6)
            fc = fp.clone()
            pst = {}
            for t in range(20):
                act = plan_mppi_v21c(mdl, fp, fc, e_gf12[idx:idx + 1], gm[idx:idx + 1] if gm is not None else None,
                                     mask_mode, pst, horizon=10, term_weights=E_TW10)
                st = e_step(act)
                cx, cy = step_cam_xy_v21c(cx, cy, act)
                hd.append(float(np.linalg.norm(st[4:6] - stg[4:6])))
                frn, _ = render_moving_cam(val_bgs, cl, t + 1, cx, cy)
                fp, fc = fc, encode_12(frn[None], pm6, pp6, sc6)
            ftd.append(hd[-1])
            e0 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[0] - qg[0]), math.cos(phys_e.data.qpos[0] - qg[0]))))
            e1 = abs(math.degrees(math.atan2(math.sin(phys_e.data.qpos[1] - qg[1]), math.cos(phys_e.data.qpos[1] - qg[1]))))
            fje.append(0.5 * (e0 + e1))
        torch.cuda.synchronize()
        esec = round(time.time() - tc, 1)
        mi, mf = float(np.mean(itd) * 100.0), float(np.mean(ftd) * 100.0)
        row = {
            "controller": cname, "params_M": count_params_m(mdl), "mppi_eval_sec": esec,
            "init_tip_dist_cm": round(mi, 2), "final_tip_dist_cm": round(mf, 2),
            "tip_dist_reduction_pct": round(100.0 * (1.0 - mf / max(mi, 1e-6)), 2),
            "final_joint_err_deg": round(float(np.mean(fje)), 2),
        }
        print("  [MPPI]", row)
        append_csv_row(mppi_csv, row)

    vis_eps = [0, 12, 25, 42]
    vis_rgbs, vis_masks = {}, {}
    for er in vis_eps:
        ea = E_TR + er
        e_reset(e_qpos[ea, 10, 0], e_qpos[ea, 10, 1])
        rgb, _ = render_moving_cam(val_bgs, e_bgs[ea], 10, e_cxy[ea, 10, 0], e_cxy[ea, 10, 1])
        vis_rgbs[er] = rgb.transpose(1, 2, 0)

    # ---- Arm 1: Non-clipping baseline SpatialViTWM2Frame ----
    print("\n--- ARM 1: v21c_baseline_6L_uniform ---")
    base_m, _ = train_or_load_baseline_wm(os.path.join(OUT_DIR, "v21c_baseline_6L_uniform_seed0.pt"), SEED,
                                          sf_tr_g, e_ac_tr, E_LEN, pm6, pp6, sc6)
    for lbl, fn in [
        ("v21c_M_naive", compute_cf_mask),
        ("v21c_M_ego_align", compute_cf_mask_ego_align),
        ("v21c_M_center_crop", lambda _m, _fp, fc: compute_center_crop_mask(fc)),
    ]:
        if (lbl,) not in done_mask:
            r = score_mask_3way(lbl, fn, base_m, sf_te_g, e_fg12)
            print("  [MASK]", r)
            append_csv_row(mask_csv, r)
    with torch.no_grad():
        for er in vis_eps:
            m1 = compute_cf_mask(base_m, sf_te_g[er:er + 1, 9].float(), sf_te_g[er:er + 1, 10].float())
            m2 = compute_cf_mask_ego_align(base_m, sf_te_g[er:er + 1, 9].float(), sf_te_g[er:er + 1, 10].float())
            vis_masks[("v21c M_naive", er)] = F.interpolate(m1, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            vis_masks[("v21c M_ego_align", er)] = F.interpolate(m2, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
    run_mppi_eval("v21c_raw_mppi", base_m, "none")
    run_mppi_eval("v21c_center_crop_only", base_m, "center_crop")
    del base_m
    gc.collect()
    torch.cuda.empty_cache()

    # ---- Arm 2 & Arm 3: Ego-Factorized (lambda_l1=0.05) without & with CF-Train ----
    for arm, use_cf, m_lbl, v_lbl, mp_lbl in [
        ("v21c_ego_L4_l1_005", False, "v21c_ego_L4_l1_005_M_ego_res", "ego_L4 l1=.05", "v21c_ego_L4_l1_005_mppi"),
        ("v21c_ego_L4_l1_005_cf", True, "v21c_ego_L4_l1_005_cf_M_ego_res", "ego_L4 l1=.05+CF", "v21c_ego_L4_l1_005_cf_mppi"),
    ]:
        print(f"\n--- ARM: {arm} ---")
        mdl, _ = train_or_load_ego_wm(os.path.join(OUT_DIR, f"{arm}_seed0.pt"), SEED,
                                      sf_tr_g, e_ac_tr, E_LEN, pm6, pp6, sc6,
                                      lambda_l1=LAMBDA_L1, use_cf=use_cf, cf_alpha=8.0)
        if (arm,) not in done_flow:
            with torch.no_grad():
                pa4 = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], device=device)
                u4 = mdl.predict_shift(pa4).cpu().numpy()
            frow = {
                "arm": arm, "gt_shift_patch": round(GT_SHIFT_PATCH, 4), "ols_slope": round(ols_mean, 4),
                "clip_any_pct": round(100.0 * clip_any / n_tr_steps, 2),
                "ux_pos": round(float(u4[0, 0]), 4), "uy_pos": round(float(u4[0, 1]), 4),
                "ux_neg": round(float(u4[1, 0]), 4), "uy_neg": round(float(u4[1, 1]), 4),
                "vx_pos": round(float(u4[2, 0]), 4), "vy_pos": round(float(u4[2, 1]), 4),
                "vx_neg": round(float(u4[3, 0]), 4), "vy_neg": round(float(u4[3, 1]), 4),
                "mean_axis_mag": round(float(np.mean([abs(u4[0, 0]), abs(u4[1, 0]), abs(u4[2, 1]), abs(u4[3, 1])])), 4),
            }
            print("  [EGO-FLOW]", frow)
            append_csv_row(flow_csv, frow)
        if (m_lbl,) not in done_mask:
            r = score_mask_3way(m_lbl, compute_ego_res_mask, mdl, sf_te_g, e_fg12)
            print("  [MASK]", r)
            append_csv_row(mask_csv, r)
        with torch.no_grad():
            for er in vis_eps:
                mk = compute_ego_res_mask(mdl, sf_te_g[er:er + 1, 9].float(), sf_te_g[er:er + 1, 10].float())
                vis_masks[(v_lbl, er)] = F.interpolate(mk, size=(IMG_HI, IMG_HI), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        run_mppi_eval(mp_lbl, mdl, "ego_res")
        del mdl
        gc.collect()
        torch.cuda.empty_cache()

    del sf_L6, env_e
    gc.collect()
    torch.cuda.empty_cache()

    # ---- High-Res Mask Grid ----
    row_labels = ["v21c M_naive", "v21c M_ego_align", "ego_L4 l1=.05", "ego_L4 l1=.05+CF"]
    fig, axes = plt.subplots(5, 4, figsize=(15.5, 18.0))
    fig.suptitle(f"JEPA v21C (Layer 4, Non-Clipping RSZ={RSZ}, PAD={PAD}, gain={int(CAM_GAIN)}px, L1={LAMBDA_L1}): Full 12x12 Ego-Factorized Masks", fontsize=12.5, fontweight="bold")
    for ci, er in enumerate(vis_eps):
        axes[0, ci].imshow(vis_rgbs[er])
        axes[0, ci].set_title(f"Clean Moving-Cam Ep {er}")
        axes[0, ci].axis("off")
        for ri, rlbl in enumerate(row_labels, 1):
            axes[ri, ci].imshow(vis_rgbs[er] * 0.25)
            axes[ri, ci].imshow(vis_masks[(rlbl, er)], cmap="inferno", alpha=0.82, vmin=0.0, vmax=1.0)
            axes[ri, ci].set_title(rlbl)
            axes[ri, ci].axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(os.path.join(OUT_DIR, "local_v21c_ego_masks.png"), dpi=140)
    plt.close(fig)

    # ---- Clean 3-Panel Dashboard (zero legend overlap) ----
    df_fl = pd.read_csv(flow_csv)
    df_mk = pd.read_csv(mask_csv)
    df_mp = pd.read_csv(mppi_csv)

    fig, axes = plt.subplots(1, 3, figsize=(19.0, 5.9))
    fig.suptitle(f"JEPA v21C (Layer 4): Non-Clipping Moving-Camera Ego-Factorized Benchmark (clip={100*clip_any/n_tr_steps:.1f}%, Seed 0)", fontsize=13, fontweight="bold")

    axes[0].bar(df_fl["arm"], df_fl["mean_axis_mag"], color=["#2a9d8f", "#0f766e"], edgecolor="#111827")
    axes[0].axhline(GT_SHIFT_PATCH, color="#dc2626", linestyle="--", linewidth=2, label=f"GT={GT_SHIFT_PATCH:.3f}")
    axes[0].axhline(ols_mean, color="#2563eb", linestyle=":", linewidth=2, label=f"OLS={ols_mean:.3f}")
    axes[0].set_ylim(0, max(0.60, float(df_fl["mean_axis_mag"].max()) * 1.35))
    axes[0].set_title("Learned Ego-Flow vs GT & Empirical OLS")
    axes[0].tick_params(axis="x", rotation=12, labelsize=8.5)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True, fontsize=8)
    axes[0].grid(axis="y", alpha=0.35)

    x = np.arange(len(df_mk))
    w = 0.26
    axes[1].bar(x - w, df_mk["bg_to_ctrl_int8"], width=w, color="#f4a261", edgecolor="#111827", label="int8")
    axes[1].bar(x, df_mk["bg_to_ctrl_full12"], width=w, color="#2a9d8f", edgecolor="#111827", label="full12")
    axes[1].bar(x + w, df_mk["bg_to_ctrl_far12"], width=w, color="#264653", edgecolor="#111827", label="far12")
    axes[1].axhline(0.15, color="#dc2626", linestyle="--", linewidth=1.8, label="<=0.15")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_mk["arm_mask"], rotation=20, ha="right", fontsize=7.8)
    axes[1].set_ylim(0, max(1.05, float(df_mk[["bg_to_ctrl_int8", "bg_to_ctrl_full12", "bg_to_ctrl_far12"]].max().max()) * 1.30))
    axes[1].set_title("BG/Ctrl Ratio: int8 vs full12 vs far12 (↓)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=True, fontsize=7.5)
    axes[1].grid(axis="y", alpha=0.35)

    cols = ["#94a3b8", "#64748b", "#2a9d8f", "#0f766e"][:len(df_mp)]
    axes[2].bar(df_mp["controller"], df_mp["tip_dist_reduction_pct"], color=cols, edgecolor="#111827")
    axes[2].set_ylim(0, max(45.0, float(df_mp["tip_dist_reduction_pct"].max()) * 1.30))
    axes[2].set_title("Clean Moving-Cam H=10 MPPI Tip Dist Red % (↑)")
    axes[2].tick_params(axis="x", rotation=18, labelsize=8)
    for xi, val in enumerate(df_mp["tip_dist_reduction_pct"]):
        axes[2].text(xi, val + 0.8, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    axes[2].grid(axis="y", alpha=0.35)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(os.path.join(OUT_DIR, "local_v21c_dashboard.png"), dpi=140)
    plt.close(fig)

    print(f"\n=== v21C COMPLETE in {(time.time() - t0_all) / 60.0:.1f} min ===")
    print("\n[EGO-FLOW AUDIT]\n", df_fl.to_string(index=False))
    print("\n[MASK AUDIT]\n", df_mk.to_string(index=False))
    print("\n[MPPI AUDIT]\n", df_mp.to_string(index=False))


if __name__ == "__main__":
    main()
