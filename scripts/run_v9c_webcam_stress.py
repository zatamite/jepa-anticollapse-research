"""
JEPA v9C — Local RTX 5070 Ti Passive Webcam Flicker, Motion & Occlusion Stress Test.

IMPORTANT SCIENTIFIC FRAMING:
This script is strictly a NON-CAUSAL REAL-SENSOR STRESS TEST. A webcam provides pixels,
NOT ground-truth physical actions a_t. Accordingly, this test does NOT compute fake IDM
or circular optical-tracker pseudo-actions. Instead, it measures whether frozen Meta I-JEPA
(facebook/ijepa_vith14_1k, 16x16 spatial patches) + our SpatialPatchAdapter + SIGReg stay
well-conditioned under real camera auto-exposure flicker, foreground motion, and lens occlusion.

Privacy: Raw webcam frames are kept strictly local in `results_v9c/raw_clips/` (gitignored,
never uploaded to GitHub or Google Drive). Only numeric CSVs and metric plots are saved for sharing.
"""

import argparse
import math
import os
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel


MODEL_ID = "facebook/ijepa_vith14_1k"
IMG_SIZE = 224
PCA_DIM = 64


def center_crop_224(bgr_frame: np.ndarray) -> np.ndarray:
    h, w, _ = bgr_frame.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    crop = bgr_frame[y0 : y0 + side, x0 : x0 + side]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0).transpose(2, 0, 1)


def draw_banner(bgr: np.ndarray, title: str, sub: str, color=(42, 165, 245)) -> np.ndarray:
    vis = bgr.copy()
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 74), (20, 20, 24), -1)
    cv2.putText(vis, title, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2, cv2.LINE_AA)
    cv2.putText(vis, sub, (14, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 235, 240), 1, cv2.LINE_AA)
    return vis


def capture_clip(cap: cv2.VideoCapture, label: str, instruction: str, n_frames: int, fps: float, interactive: bool) -> np.ndarray:
    print(f"\n=== Condition: {label} ===")
    print(f"Instruction: {instruction}", flush=True)
    win = "JEPA v9C Passive Webcam Stress (Non-Causal)"
    if interactive:
        input("Press ENTER when ready to record (~" + f"{n_frames / fps:.0f}s)...")
    else:
        t_cd = time.perf_counter()
        while time.perf_counter() - t_cd < 3.5:
            ok, bgr = cap.read()
            rem = max(0.0, 3.5 - (time.perf_counter() - t_cd))
            if ok:
                vis = draw_banner(bgr, f"GET READY: {label} ({rem:.1f}s)", instruction, color=(45, 190, 250))
                cv2.imshow(win, vis)
                cv2.waitKey(15)

    # Flush camera buffer
    for _ in range(3):
        cap.read()

    frames = []
    interval = 1.0 / fps
    t_start = time.perf_counter()
    for i in range(n_frames):
        target_t = t_start + i * interval
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Webcam read failed during {label} at frame {i}")
        frames.append(center_crop_224(bgr))
        rem_rec = max(0.0, (n_frames - i) / fps)
        vis = draw_banner(bgr, f"RECORDING: {label} ({rem_rec:.1f}s left)", instruction, color=(60, 220, 95))
        cv2.imshow(win, vis)
        cv2.waitKey(1)
        sleep_s = target_t - time.perf_counter()
        if sleep_s > 0:
            time.sleep(sleep_s)
    elapsed = time.perf_counter() - t_start
    arr = np.stack(frames, axis=0)
    # Basic pixel brightness & motion stats
    mean_luma = float(arr.mean())
    std_luma = float(arr.mean(axis=(1, 2, 3)).std())
    px_delta = float(np.abs(arr[1:] - arr[:-1]).mean())
    print(f"  Captured {n_frames} frames in {elapsed:.2f}s | mean_luma={mean_luma:.3f} | luma_std={std_luma:.4f} | mean_px_delta={px_delta:.4f}", flush=True)
    return arr


class PureSoftmaxAdapter(nn.Module):
    def __init__(self, in_ch: int = 64, latent_dim: int = 16, num_kp: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.head = nn.Sequential(nn.Linear(2 * num_kp, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, latent_dim))
        coords = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, x):
        N = x.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        logits = self.conv(torch.cat([x, xy], dim=1))
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        kp = torch.cat([(probs * xy[:, 0:1]).sum(dim=(2, 3)), (probs * xy[:, 1:2]).sum(dim=(2, 3))], dim=-1)
        return self.head(kp)


class AutonomousPredictor(nn.Module):
    def __init__(self, latent_dim: int = 16, hidden_dim: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim),
        )

    def forward(self, z):
        return z + self.net(z)


def lejepa_sigreg_loss(z, num_slices=256, t_max=3.0, num_knots=17):
    B, D = z.shape
    dirs = torch.randn(D, num_slices, device=z.device, dtype=z.dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
    proj = z @ dirs
    t = torch.linspace(-t_max, t_max, num_knots, device=z.device, dtype=z.dtype)
    dt = (2.0 * t_max) / max(num_knots - 1, 1)
    w = torch.exp(-0.5 * t**2) * dt
    w[0] *= 0.5
    w[-1] *= 0.5
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
    ecf_r, ecf_i = torch.cos(ang).mean(dim=0), torch.sin(ang).mean(dim=0)
    tgt_r = torch.exp(-0.5 * t**2).view(1, -1)
    return (((ecf_r - tgt_r) ** 2 + ecf_i**2) * w.view(1, -1)).sum(dim=-1).mean()


def compute_rankme(z_np: np.ndarray, eps: float = 1e-7) -> float:
    zc = z_np - z_np.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))


def normalized_step_delta(z_np: np.ndarray, ref_std: float) -> float:
    return float(np.linalg.norm(z_np[1:] - z_np[:-1], axis=-1).mean() / (ref_std + 1e-8))


def mean_consecutive_cos(z_np: np.ndarray) -> float:
    zn = z_np / (np.linalg.norm(z_np, axis=-1, keepdims=True) + 1e-8)
    return float((zn[1:] * zn[:-1]).sum(axis=-1).mean())


def recovery_cosine(z_pre: np.ndarray, z_post: np.ndarray) -> float:
    a = z_pre.mean(axis=0)
    b = z_post.mean(axis=0)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--frames", type=int, default=80, help="Frames per condition (default 80 @ 10 fps = 8s)")
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--auto", action="store_true", help="Record with 3-2-1 countdown instead of waiting for Enter")
    parser.add_argument("--out-dir", type=str, default="results_v9c")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw_clips"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) | dtype={amp_dtype}")

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {args.camera}")

    try:
        clips = {
            "static_ambient": capture_clip(
                cap, "static_ambient",
                "Leave the scene still (tests real sensor noise & auto-exposure flicker).",
                args.frames, args.fps, not args.auto,
            ),
            "foreground_motion": capture_clip(
                cap, "foreground_motion",
                "Move your hand or a distinct object smoothly across the frame.",
                args.frames, args.fps, not args.auto,
            ),
            "occlusion_lighting": capture_clip(
                cap, "occlusion_lighting",
                "Cover the camera lens briefly mid-clip (or shift lighting), then uncover back to the normal scene.",
                args.frames, args.fps, not args.auto,
            ),
        }
    finally:
        cap.release()
        cv2.destroyAllWindows()

    np.savez_compressed(raw_dir / "local_only_webcam_clips.npz", **clips)
    print(f"Saved local-only raw clips (gitignored) to {raw_dir / 'local_only_webcam_clips.npz'}")

    print(f"\nLoading frozen {MODEL_ID} onto {device}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    backbone = AutoModel.from_pretrained(MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
    for p in backbone.parameters():
        p.requires_grad = False
    img_mean = torch.tensor(processor.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    img_std = torch.tensor(processor.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

    @torch.no_grad()
    def extract_tokens(frames_np: np.ndarray):
        outs = []
        t0 = time.perf_counter()
        for i in range(0, len(frames_np), 16):
            x = torch.from_numpy(frames_np[i : i + 16]).to(device=device, dtype=amp_dtype)
            x = (x - img_mean) / img_std
            h = backbone(pixel_values=x).last_hidden_state
            if h.shape[1] == 257:
                h = h[:, 1:]
            outs.append(h.float())
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return torch.cat(outs, dim=0), len(frames_np) / max(dt, 1e-6)

    raw_tokens = {}
    fps_list = []
    for name, arr in clips.items():
        toks, inf_fps = extract_tokens(arr)
        raw_tokens[name] = toks
        fps_list.append(inf_fps)
        print(f"  Extracted {name}: {tuple(toks.shape)} @ {inf_fps:.1f} FPS")

    # Fit PCA-64 across pooled tokens from all clips (unsupervised feature compression)
    all_tok = torch.cat([t.reshape(-1, t.shape[-1]) for t in raw_tokens.values()], dim=0)
    idx = torch.randperm(all_tok.shape[0], device=device)[:24000]
    X_fit = all_tok[idx]
    pca_mean = X_fit.mean(dim=0, keepdim=True)
    _, _, V = torch.pca_lowrank(X_fit - pca_mean, q=PCA_DIM, center=False)
    pca_proj = V[:, :PCA_DIM].contiguous()

    mean_pooled = {k: v.mean(dim=1).cpu().numpy() for k, v in raw_tokens.items()}
    spatial_grids = {}
    for k, v in raw_tokens.items():
        N_, P_, _ = v.shape
        G = int(math.isqrt(P_))
        spatial_grids[k] = ((v - pca_mean) @ pca_proj).reshape(N_, G, G, PCA_DIM).permute(0, 3, 1, 2).contiguous()

    # Train passive (action-free) Spatial-Softmax + SIGReg adapter on first 75% of each clip, eval on all/held-out
    torch.manual_seed(0)
    adapter = PureSoftmaxAdapter(in_ch=PCA_DIM, latent_dim=16, num_kp=32).to(device)
    pred = AutonomousPredictor(latent_dim=16, hidden_dim=96).to(device)
    params = list(adapter.parameters()) + list(pred.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

    train_seqs = [spatial_grids[k][: int(0.75 * args.frames)] for k in ("static_ambient", "foreground_motion", "occlusion_lighting")]
    for ep in range(120):
        adapter.train(); pred.train()
        loss_total = 0.0
        z_all_batch = []
        for seq in train_seqs:
            z = adapter(seq)
            z_all_batch.append(z)
            loss_total = loss_total + F.mse_loss(pred(z[:-1]), z[1:].detach())
        z_cat = torch.cat(z_all_batch, dim=0)
        rms = torch.sqrt((z_cat**2).mean(dim=-1) + 1e-6).mean()
        loss = (loss_total / len(train_seqs)) + 0.10 * lejepa_sigreg_loss(z_cat, num_slices=256) + 0.05 * F.relu(rms - 2.0).pow(2)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

    adapter.eval(); pred.eval()
    with torch.no_grad():
        adapted = {k: adapter(spatial_grids[k]).cpu().numpy() for k in spatial_grids}
        # 5-step passive prediction NMSE on held-out final 25% of foreground_motion
        seq_val = spatial_grids["foreground_motion"][int(0.75 * args.frames) :]
        z_val = adapter(seq_val)
        z_var = float(z_val.var(dim=0).mean().item()) + 1e-8
        errs = []
        for t0_idx in range(len(z_val) - 5):
            zr = z_val[t0_idx : t0_idx + 1]
            for h in range(5):
                zr = pred(zr)
                errs.append(float(((zr - z_val[t0_idx + h + 1 : t0_idx + h + 2]) ** 2).mean().item()))
        passive_nmse_h5 = float(np.mean(errs)) / z_var

    # Summarize both representations: Raw Mean-Pooled I-JEPA (1280D) vs Pure-Softmax + SIGReg (16D)
    rows = []
    for rep_name, rep_dict in [
        ("frozen_ijepa_meanpool_1280d", mean_pooled),
        ("pure_softmax_sigreg_16d", adapted),
    ]:
        z_all = np.concatenate(list(rep_dict.values()), axis=0)
        global_std = float(np.linalg.norm(z_all - z_all.mean(axis=0, keepdims=True), axis=-1).mean())
        st_delta = normalized_step_delta(rep_dict["static_ambient"], global_std)
        mo_delta = normalized_step_delta(rep_dict["foreground_motion"], global_std)
        oc_delta = normalized_step_delta(rep_dict["occlusion_lighting"], global_std)
        rec_cos = recovery_cosine(rep_dict["occlusion_lighting"][:10], rep_dict["occlusion_lighting"][-10:])
        rows.append({
            "representation": rep_name,
            "mode": "NON_CAUSAL_PASSIVE_SENSOR_STRESS",
            "rankme_all": round(compute_rankme(z_all), 3),
            "rankme_static": round(compute_rankme(rep_dict["static_ambient"]), 3),
            "rankme_motion": round(compute_rankme(rep_dict["foreground_motion"]), 3),
            "rankme_occlusion": round(compute_rankme(rep_dict["occlusion_lighting"]), 3),
            "static_step_delta": round(st_delta, 4),
            "motion_step_delta": round(mo_delta, 4),
            "occlusion_step_delta": round(oc_delta, 4),
            "motion_to_static_snr": round(mo_delta / max(st_delta, 1e-6), 3),
            "static_consec_cos": round(mean_consecutive_cos(rep_dict["static_ambient"]), 4),
            "occlusion_recovery_cos": round(rec_cos, 4),
            "passive_pred_nmse_h5": round(passive_nmse_h5, 4) if rep_name == "pure_softmax_sigreg_16d" else np.nan,
            "ijepa_rtx5070ti_fps": round(float(np.mean(fps_list)), 1),
        })

    df = pd.DataFrame(rows)
    csv_path = out_dir / "webcam_smoke_summary.csv"
    df.to_csv(csv_path, index=False)
    print("\n=== v9C Local RTX 5070 Ti Passive Webcam Stress Summary (NON-CAUSAL) ===")
    print(df.to_string(index=False))

    # Plot anonymized metric dashboard (NO raw webcam images)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    fig.suptitle("JEPA v9C: Local RTX 5070 Ti Passive Webcam Flicker & Occlusion Stress (Non-Causal)", fontsize=12.5, fontweight="bold")
    idx_x = np.arange(len(df))
    labels = ["I-JEPA MeanPool\n(1280D)", "Pure-Softmax+SIGReg\n(16D)"]
    cols_c = ["#264653", "#2a9d8f"]

    for ax, (col, title) in zip(axes, [
        ("rankme_all", "Overall RankMe (healthy, non-collapsed)"),
        ("motion_to_static_snr", "Motion / Static-Flicker SNR (higher better)"),
        ("static_consec_cos", "Static Frame-to-Frame Cosine (higher = calmer)"),
        ("occlusion_recovery_cos", "Pre- vs Post-Occlusion Recovery Cosine"),
    ]):
        ax.bar(idx_x, df[col].values, color=cols_c, edgecolor="#111827")
        ax.set_xticks(idx_x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    dash_path = out_dir / "webcam_smoke_dashboard.png"
    plt.savefig(dash_path, dpi=150)
    print(f"Saved: {csv_path} and {dash_path}")


if __name__ == "__main__":
    main()
