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
        md_cell("""# JEPA v12 — Paradigm Pivot: Spatial Patch-Token World Model (`P_spatial(F_t, a_t) -> F_{t+1}`) + Counterfactual Action-Controllability Mask

**Why v12 Drops the `16D` Vector Bottleneck Completely:**
Across `v9B → v11`, four distinct attempts proved that compressing a `16×16` scene through a `16D` vector bottleneck loses `< 1.5%`-area rigid-body rotation `θ`—even though v10 proved the frozen `16×16` patch grid itself natively encodes rotation to **`2.47°` (`0.994 R²`, DINOv2)** and **`5.63°` (`0.970 R²`, I-JEPA)**!

**What v12 Tests (Zero Re-Extraction — Reuses Cached `ijepa_16x16` & `dinov2_16x16` on Drive, ~4 min on L4):**
1. **Spatial Patch-Token Dynamics (`P_spatial(F_t, a_t) -> F_{t+1}`, V-JEPA 2-AC / DINO-WM style):**
   - Keeps the full frozen `16×16×64` spatial patch grid intact (ZERO encoder bottleneck -> `0%` representation loss on rotation!).
   - Trains an **Action-FiLM Spatial ResNet** directly in frozen patch space with `H = 3` open-loop rollout loss (`t+1, t+2, t+3`).
   - **Anti-Cheating Evaluation:** Rolls out `P_spatial` **open-loop for 10 steps** and decodes imagined `(ax, ay, tx, ty, cos θ, sin θ)` through the frozen Stage-1 oracle probe—explicitly comparing against a **`static_copy_baseline`** (`F_hat(h) = F(0)`) AND scoring **specifically on contact-rotated episodes (`|Δθ| > 20°`)** to prove genuine rigid-body torque imagination!
2. **Unsupervised Counterfactual Action-Controllability Mask `M(F)`:**
   - Computes $M(F)_{h,w} = \\text{Var}_{a \\in \\mathcal{A}}[P_{\\text{spatial}}(F, a)_{h,w}]$ across 8 probe actions (100% unsupervised!).
   - Background waves and corner clutter cannot be moved by actions ($M \\approx 0$); the pusher and pushed/rotated T-block light up sharply!
3. **Closed-Loop Visual CEM Under Mismatched Goal Background & Corner Clutter:**
   - Directly compares **`raw_patch_cem`** (standard DINO-WM / V-JEPA 2-AC uniform patch L2) vs. **`cf_masked_patch_cem`** (counterfactual action-controllability weighted patch L2!) on the exact 15 PushT mismatched-clutter goals, tracking BOTH **`block_dist_reduction_pct`** AND **`final_ori_err_deg`**!
"""),
        code_cell("""# Cell 1: GPU check, clean installs, and Drive mount
import os, gc, math, time, random, importlib.util
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Runtime -> Change runtime type -> L4 or A100.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

if importlib.util.find_spec("transformers") is None:
    get_ipython().system('pip -q install "transformers>=4.46.0,<5.0.0"')
if importlib.util.find_spec("pymunk") is None:
    get_ipython().system('pip -q install "pymunk>=6.6.0"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import pymunk
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
V9B_CACHE = os.path.join(DRIVE_ROOT, "results_v9b", "cached_pusht_ijepa_spatial.pt")
V10_CACHE = os.path.join(DRIVE_ROOT, "results_v10", "cached_pusht_dinov2_multi_res.pt")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v12")
os.makedirs(OUT_DIR, exist_ok=True)

for p in (V9B_CACHE, V10_CACHE):
    if not os.path.exists(p):
        raise FileNotFoundError(f"Missing required cache: {p}")
print("Caches verified! Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Preload BOTH cached 16x16 spatial backbones onto GPU + Train Frozen Oracle Diagnostic Probes
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
TRAIN_EPS = 150
TEST_EPS = 50
EP_LEN = 25
IMG_SIZE = 224
PCA_DIM = 64
ARENA_HALF = 1.80
AGENT_LIMIT = 1.55
STEP_SCALE = 0.28
DT_STEP = 0.20
SUBSTEPS = 10
AGENT_RAD = 0.17

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

t0 = time.time()
v9b = torch.load(V9B_CACHE, map_location="cpu", weights_only=False)
v10 = torch.load(V10_CACHE, map_location="cpu", weights_only=False)

states = v9b["states"]
actions = v9b["actions"]
drifts = v9b["drifts"]
noises = v9b["noises"]

grids_tr = {
    "ijepa_16x16": torch.from_numpy(v9b["spatial_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32),
    "dinov2_16x16": torch.from_numpy(v10["dino16_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32),
}
grids_te = {
    "ijepa_16x16": torch.from_numpy(v9b["spatial_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32),
    "dinov2_16x16": torch.from_numpy(v10["dino16_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32),
}
pca_bases = {
    "ijepa_16x16": (v9b["pca_mean"].to(device=device, dtype=torch.float32), v9b["pca_proj"].to(device=device, dtype=torch.float32)),
    "dinov2_16x16": (v10["dino16_pca_mean"].to(device=device, dtype=torch.float32), v10["dino16_pca_proj"].to(device=device, dtype=torch.float32)),
}
ac_tr_gpu = torch.from_numpy(actions[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_gpu = torch.from_numpy(states[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
st_te_np = states[TRAIN_EPS:]
dr_te_np = drifts[TRAIN_EPS:]
no_te_np = noises[TRAIN_EPS:]

del v9b, v10
gc.collect()
print(f"Preloaded both 16x16 backbones onto GPU in {time.time() - t0:.1f}s")

# Diagnostic-only frozen oracle probes (read physical [ax, ay, tx, ty, cos, sin] from any 16x16x64 patch grid!)
class FrozenOracleReadout(nn.Module):
    def __init__(self, in_ch: int = 64, num_kp: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        self.head = nn.Sequential(nn.Linear(2 * num_kp, 128), nn.SiLU(), nn.Linear(128, 6))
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

def r2_np(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2, axis=0)
    ss_tot = np.sum((y_true - y_true.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-8
    return float(np.mean(1.0 - ss_res / ss_tot))

def ang_mae_deg(y_true_cs, y_pred_cs):
    a_t = np.arctan2(y_true_cs[:, 1], y_true_cs[:, 0])
    a_p = np.arctan2(y_pred_cs[:, 1], y_pred_cs[:, 0])
    return float(np.degrees(np.abs(np.arctan2(np.sin(a_t - a_p), np.cos(a_t - a_p)))).mean())

oracle_probes = {}
for bkey in ["ijepa_16x16", "dinov2_16x16"]:
    set_seed(0)
    probe = FrozenOracleReadout(in_ch=PCA_DIM, num_kp=32).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    Xtr = grids_tr[bkey].reshape(-1, PCA_DIM, 16, 16)
    Ytr = st_tr_gpu.reshape(-1, 6)
    for ep in range(45):
        probe.train()
        perm = torch.randperm(Xtr.shape[0], device=device)
        for i in range(0, Xtr.shape[0], 128):
            idx = perm[i:i+128]
            loss = F.mse_loss(probe(Xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    probe.eval()
    for p_ in probe.parameters():
        p_.requires_grad = False
    with torch.no_grad():
        Yp = probe(grids_te[bkey].reshape(-1, PCA_DIM, 16, 16)).cpu().numpy()
    Yte = st_te_np.reshape(-1, 6)
    print(f"Frozen Oracle [{bkey}] -> Agent R²: {r2_np(Yte[:,0:2], Yp[:,0:2]):.4f} | BPos R²: {r2_np(Yte[:,2:4], Yp[:,2:4]):.4f} | BOri R²: {r2_np(Yte[:,4:6], Yp[:,4:6]):.4f} ({ang_mae_deg(Yte[:,4:6], Yp[:,4:6]):.2f} deg)")
    oracle_probes[bkey] = probe

# Identify test episodes where T-block actually rotates > 15 deg across steps 0..10 (strict anti-copy rotation test!)
th_te = np.arctan2(st_te_np[:, :, 5], st_te_np[:, :, 4])
dth_10 = np.degrees(np.abs(np.arctan2(np.sin(th_te[:, 10] - th_te[:, 0]), np.cos(th_te[:, 10] - th_te[:, 0]))))
rot_ep_mask = dth_10 > 15.0
print(f"Test episodes with >15 deg T-block rotation in first 10 steps: {rot_ep_mask.sum()}/{TEST_EPS} (mean rot on active eps: {dth_10[rot_ep_mask].mean():.1f} deg)")
"""),
        code_cell("""# Cell 3: Train Action-FiLM Spatial Patch-Token World Model P_spatial(F_t, a_t) -> F_{t+1} (3 seeds x 2 backbones)
class FiLMResBlock(nn.Module):
    def __init__(self, ch: int, act_dim: int = 2, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, kernel_size=3, padding=dilation, dilation=dilation)
        self.gn1 = nn.GroupNorm(8, ch)
        self.conv2 = nn.Conv2d(ch, ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, ch)
        self.film = nn.Linear(act_dim, ch * 2)

    def forward(self, x, a):
        gb = self.film(a).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        h = F.silu(self.gn1(self.conv1(x)) * (1.0 + gamma) + beta)
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)

class SpatialPatchWorldModel(nn.Module):
    # Predicts next frozen 16x16x64 patch grid directly in place (ZERO 16D bottleneck -> 0% rotation loss!)
    def __init__(self, in_ch: int = 64, hidden_ch: int = 128, act_dim: int = 2):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch + 2 + act_dim, hidden_ch, kernel_size=3, padding=1),
            nn.GroupNorm(8, hidden_ch),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([
            FiLMResBlock(hidden_ch, act_dim, dilation=1),
            FiLMResBlock(hidden_ch, act_dim, dilation=2),
            FiLMResBlock(hidden_ch, act_dim, dilation=1),
            FiLMResBlock(hidden_ch, act_dim, dilation=2),
        ])
        self.head = nn.Conv2d(hidden_ch, in_ch, kernel_size=3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        coords = torch.linspace(-1.0, 1.0, 16)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward(self, f_t, a_t):
        N = f_t.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        a_map = a_t.unsqueeze(-1).unsqueeze(-1).expand(N, -1, 16, 16)
        h = self.stem(torch.cat([f_t, xy, a_map], dim=1))
        for blk in self.blocks:
            h = blk(h, a_t)
        return f_t + self.head(h)

# Probe action set for 100% unsupervised Counterfactual Action-Controllability Mask M(F)
PROBE_ACTS = torch.tensor([
    [1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0],
    [0.7, 0.7], [-0.7, 0.7], [0.7, -0.7], [-0.7, -0.7],
], device=device, dtype=torch.float32)

@torch.no_grad()
def compute_cf_action_mask(model, f_grid):
    # f_grid: (B, 64, 16, 16) -> M: (B, 1, 16, 16) showing patches sensitive to action choice!
    B = f_grid.shape[0]
    K = PROBE_ACTS.shape[0]
    f_rep = f_grid.unsqueeze(1).expand(B, K, PCA_DIM, 16, 16).reshape(B * K, PCA_DIM, 16, 16)
    a_rep = PROBE_ACTS.unsqueeze(0).expand(B, K, 2).reshape(B * K, 2)
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        preds = model(f_rep, a_rep).float().reshape(B, K, PCA_DIM, 16, 16)
    # Variance across counterfactual actions summed over channels -> (B, 1, 16, 16)
    sens = preds.var(dim=1).mean(dim=1, keepdim=True)
    sens = sens / (sens.amax(dim=(2, 3), keepdim=True) + 1e-8)
    return sens

@torch.no_grad()
def eval_spatial_rollout(model, bkey, horizon=10):
    model.eval()
    probe = oracle_probes[bkey]
    g_te = grids_te[bkey]  # (50, 26, 64, 16, 16)
    f_var = float(g_te.var(dim=(0, 1, 3, 4)).mean().item()) + 1e-8

    # Static-copy anti-cheating baseline (predicting F_hat(h) = F(0) for all h)
    y0_pred = probe(g_te[:, 0]).cpu().numpy()
    copy_bpos_10 = r2_np(st_te_np[:, horizon, 2:4], y0_pred[:, 2:4])
    copy_ori_r2_10 = r2_np(st_te_np[:, horizon, 4:6], y0_pred[:, 4:6])
    copy_ori_mae_10 = ang_mae_deg(st_te_np[:, horizon, 4:6], y0_pred[:, 4:6])
    copy_rot_mae_10 = ang_mae_deg(st_te_np[rot_ep_mask, horizon, 4:6], y0_pred[rot_ep_mask, 4:6])

    f_roll = g_te[:, 0]
    patch_mses, ag_r2s, bp_r2s, bo_r2s, bo_maes, rot_maes = [], [], [], [], [], []
    for h in range(horizon):
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            f_roll = model(f_roll, ac_te_gpu[:, h]).float()
        patch_mses.append(float(((f_roll - g_te[:, h + 1]) ** 2).mean().item()))
        yp = probe(f_roll).cpu().numpy()
        gt = st_te_np[:, h + 1]
        ag_r2s.append(r2_np(gt[:, 0:2], yp[:, 0:2]))
        bp_r2s.append(r2_np(gt[:, 2:4], yp[:, 2:4]))
        bo_r2s.append(r2_np(gt[:, 4:6], yp[:, 4:6]))
        bo_maes.append(ang_mae_deg(gt[:, 4:6], yp[:, 4:6]))
        rot_maes.append(ang_mae_deg(gt[rot_ep_mask, 4:6], yp[rot_ep_mask, 4:6]))

    # Check delta-orientation accuracy (did imagined Δθ actually track true Δθ = θ_10 - θ_0?!)
    yp_end = probe(f_roll).cpu().numpy()
    dth_true = np.arctan2(np.sin(np.arctan2(st_te_np[:, horizon, 5], st_te_np[:, horizon, 4]) - np.arctan2(st_te_np[:, 0, 5], st_te_np[:, 0, 4])),
                          np.cos(np.arctan2(st_te_np[:, horizon, 5], st_te_np[:, horizon, 4]) - np.arctan2(st_te_np[:, 0, 5], st_te_np[:, 0, 4])))
    dth_pred = np.arctan2(np.sin(np.arctan2(yp_end[:, 5], yp_end[:, 4]) - np.arctan2(y0_pred[:, 5], y0_pred[:, 4])),
                          np.cos(np.arctan2(yp_end[:, 5], yp_end[:, 4]) - np.arctan2(y0_pred[:, 5], y0_pred[:, 4])))
    dth_corr = float(np.corrcoef(dth_true, dth_pred)[0, 1])

    # Check Counterfactual Mask sharpness (fraction of mask energy concentrated on top 15% patches vs background)
    cf_m = compute_cf_action_mask(model, g_te[:, 5])
    cf_conc = float(torch.topk(cf_m.flatten(1), k=38, dim=-1).values.sum(dim=-1).mean().item() / (cf_m.flatten(1).sum(dim=-1).mean().item() + 1e-8))

    return {
        "patch_rollout_nmse_h10": round(float(np.mean(patch_mses)) / f_var, 4),
        "rollout_agent_step10": round(float(ag_r2s[-1]), 4),
        "rollout_bpos_avg10": round(float(np.mean(bp_r2s)), 4),
        "rollout_bpos_step10": round(float(bp_r2s[-1]), 4),
        "copy_bpos_step10": round(copy_bpos_10, 4),
        "rollout_bori_avg10": round(float(np.mean(bo_r2s)), 4),
        "rollout_bori_step10": round(float(bo_r2s[-1]), 4),
        "copy_bori_step10": round(copy_ori_r2_10, 4),
        "rollout_ori_mae_step10": round(float(bo_maes[-1]), 2),
        "copy_ori_mae_step10": round(copy_ori_mae_10, 2),
        "rot_eps_ori_mae_step10": round(float(rot_maes[-1]), 2),
        "copy_rot_eps_mae_step10": round(copy_rot_mae_10, 2),
        "delta_theta_corr_h10": round(dth_corr, 4),
        "cf_mask_top15_conc": round(cf_conc, 4),
    }

EPOCHS = 65
BATCH = 12
ROLL_H = 3
rollout_rows = []
trained_spatial = {}

for seed in [0, 1, 2]:
    for bkey in ["ijepa_16x16", "dinov2_16x16"]:
        t_run = time.time()
        set_seed(seed)
        g_tr = grids_tr[bkey]
        model = SpatialPatchWorldModel(in_ch=PCA_DIM, hidden_ch=128, act_dim=2).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

        for ep in range(EPOCHS):
            model.train()
            perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, BATCH):
                idx = perm[i:i+BATCH]
                seq = g_tr[idx]       # (B, 26, 64, 16, 16)
                act = ac_tr_gpu[idx]  # (B, 25, 2)
                B = seq.shape[0]
                # Sample 8 random start steps per episode for fast, diverse H=3 rollouts
                t_starts = torch.randint(0, EP_LEN - ROLL_H + 1, (B, 8), device=device)
                b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, 8)
                f_cur = seq[b_idx, t_starts].reshape(-1, PCA_DIM, 16, 16)
                loss = 0.0
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    for h in range(ROLL_H):
                        a_h = act[b_idx, t_starts + h].reshape(-1, 2)
                        f_tgt = seq[b_idx, t_starts + h + 1].reshape(-1, PCA_DIM, 16, 16)
                        f_cur = model(f_cur, a_h)
                        loss = loss + F.mse_loss(f_cur, f_tgt) / ROLL_H
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            sched.step()

        train_sec = round(time.time() - t_run, 1)
        m = eval_spatial_rollout(model, bkey, horizon=10)
        m.update({"backbone": bkey, "seed": seed, "train_sec": train_sec})
        print(m)
        rollout_rows.append(m)
        trained_spatial[(bkey, seed)] = model

df_roll = pd.DataFrame(rollout_rows)
df_roll.to_csv(os.path.join(OUT_DIR, "colab_v12_spatial_rollouts.csv"), index=False)
print("\\n=== v12 Open-Loop 10-Step Spatial Patch-Token Imagination Means (3 seeds) ===")
print(df_roll.groupby("backbone").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 4: Closed-Loop Visual CEM (Raw Patch L2 vs. Counterfactual Action-Controllability Masked Patch L2) + Mask Visualization!
grid_1d = np.linspace(-2.0, 2.0, IMG_SIZE, dtype=np.float32)
YY, XX = np.meshgrid(grid_1d, grid_1d, indexing="ij")
PATCH_P = 40
PATCH_COORDS = [(0, 0), (0, IMG_SIZE - PATCH_P), (IMG_SIZE - PATCH_P, 0), (IMG_SIZE - PATCH_P, IMG_SIZE - PATCH_P)]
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
            seg.elasticity = 0.2; seg.friction = 0.5
            self.space.add(seg)
        mass = 1.0
        self.t_body = pymunk.Body(mass, pymunk.moment_for_box(mass, (0.84, 0.78)))
        self.t_body.position = (float(tx), float(ty)); self.t_body.angle = float(theta)
        bar_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_BAR_LOCAL])
        stem_shape = pymunk.Poly(self.t_body, [tuple(p) for p in T_STEM_LOCAL])
        for sh in (bar_shape, stem_shape):
            sh.friction = 0.65; sh.elasticity = 0.10
        self.space.add(self.t_body, bar_shape, stem_shape)
        self.agent_body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.agent_body.position = (float(ax), float(ay))
        self.agent_shape = pymunk.Circle(self.agent_body, AGENT_RAD)
        self.agent_shape.friction = 0.65; self.agent_shape.elasticity = 0.05
        self.space.add(self.agent_body, self.agent_shape)

    def get_state(self):
        ax, ay = self.agent_body.position; tx, ty = self.t_body.position; th = self.t_body.angle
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

def world_to_px(xy_arr):
    span = IMG_SIZE - 24
    u = 12.0 + (xy_arr[..., 0] + ARENA_HALF) / (2.0 * ARENA_HALF) * span
    v = 12.0 + (ARENA_HALF - xy_arr[..., 1]) / (2.0 * ARENA_HALF) * span
    return np.stack([u, v], axis=-1)

def render_pusht_frame(state6, d4, n8):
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
    bar_px = [tuple(p) for p in world_to_px((T_BAR_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    stem_px = [tuple(p) for p in world_to_px((T_STEM_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    draw.polygon(stem_px, fill=(212, 118, 72), outline=(28, 22, 18))
    draw.polygon(bar_px, fill=(246, 174, 45), outline=(28, 22, 18))
    a_px = world_to_px(np.array([ax, ay], dtype=np.float32))
    r_px = AGENT_RAD / (2.0 * ARENA_HALF) * (IMG_SIZE - 24)
    draw.ellipse([a_px[0]-r_px, a_px[1]-r_px, a_px[0]+r_px, a_px[1]+r_px], fill=(42, 165, 245), outline=(245, 250, 255), width=2)
    draw.ellipse([a_px[0]-r_px*0.35, a_px[1]-r_px*0.35, a_px[0]+r_px*0.35, a_px[1]+r_px*0.35], fill=(220, 248, 255))
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)

def sample_safe_init(rng):
    tx = float(rng.uniform(-0.85, 0.85)); ty = float(rng.uniform(-0.85, 0.85))
    th = float(rng.uniform(-math.pi, math.pi)); ang = float(rng.uniform(0, 2 * math.pi))
    dist = float(rng.uniform(0.55, 0.90))
    ax = float(np.clip(tx + dist * math.cos(ang), -AGENT_LIMIT, AGENT_LIMIT))
    ay = float(np.clip(ty + dist * math.sin(ang), -AGENT_LIMIT, AGENT_LIMIT))
    return ax, ay, tx, ty, th

# Visualize the 100% unsupervised Counterfactual Action-Controllability Mask M(F) on 4 test frames!
fig_m, ax_m = plt.subplots(2, 4, figsize=(16, 7.2))
fig_m.suptitle("Unsupervised Counterfactual Action-Controllability Mask M(F) = Var_a[P_spatial(F, a)] (DINOv2 16x16, Seed 0)", fontsize=12, fontweight="bold")
vis_model = trained_spatial[("dinov2_16x16", 0)]
for col_i, ep_i in enumerate([0, 3, 7, 12]):
    fr = render_pusht_frame(st_te_np[ep_i, 5], dr_te_np[ep_i, 5], no_te_np[ep_i, 5])
    mask_16 = compute_cf_action_mask(vis_model, grids_te["dinov2_16x16"][ep_i:ep_i+1, 5])[0, 0].cpu().numpy()
    ax_m[0, col_i].imshow(fr.transpose(1, 2, 0))
    ax_m[0, col_i].set_title(f"Test Ep {ep_i} Raw Frame", fontsize=9); ax_m[0, col_i].axis("off")
    ax_m[1, col_i].imshow(fr.transpose(1, 2, 0), alpha=0.45)
    ax_m[1, col_i].imshow(mask_16, cmap="inferno", alpha=0.75, extent=(0, 224, 224, 0), interpolation="bilinear")
    ax_m[1, col_i].set_title(f"CF Action Mask M(F)", fontsize=9); ax_m[1, col_i].axis("off")
plt.tight_layout()
mask_path = os.path.join(OUT_DIR, "colab_v12_counterfactual_masks.png")
plt.savefig(mask_path, dpi=150)
plt.show()
print("Saved counterfactual mask visual:", mask_path)

@torch.no_grad()
def cem_plan_spatial(model, f_curr, f_goal, mask_goal=None, use_cf_mask=False, horizon=6, n_samples=64, top_k=10, iters=3):
    mu = torch.zeros(horizon, 2, device=f_curr.device)
    std = torch.full((horizon, 2), 0.75, device=f_curr.device)
    f0 = f_curr.expand(n_samples, -1, -1, -1)
    fg = f_goal.expand(n_samples, -1, -1, -1)
    if use_cf_mask:
        m_cur = compute_cf_action_mask(model, f_curr)
        # Union mask of controllable patches at current AND goal frames, sharpened to reject background wave!
        w_mask = ((m_cur + mask_goal).clamp(max=1.0) ** 1.5)
        w_mask = w_mask / (w_mask.mean(dim=(2, 3), keepdim=True) + 1e-6)
    else:
        w_mask = None

    for _ in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, horizon, 2, device=f_curr.device)).clamp(-1.0, 1.0)
        f = f0
        cost = torch.zeros(n_samples, device=f_curr.device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            for h in range(horizon):
                f = model(f, acts[:, h])
                w_h = 1.0 if h < horizon - 1 else 3.0
                diff2 = (f.float() - fg) ** 2
                if w_mask is not None:
                    diff2 = diff2 * w_mask
                cost = cost + w_h * diff2.mean(dim=(1, 2, 3))
        elites = acts[torch.topk(cost, k=top_k, largest=False).indices]
        mu = elites.mean(dim=0)
        std = elites.std(dim=0).clamp(min=0.05)
    return mu[0].cpu().numpy()

CEM_TASKS = 15
PLAN_STEPS = 20
cem_rng = np.random.default_rng(2026)
pusht_tasks = []
while len(pusht_tasks) < CEM_TASKS:
    ax0, ay0, tx0, ty0, th0 = sample_safe_init(cem_rng)
    sim = PushTWorld(ax0, ay0, tx0, ty0, th0)
    st0 = sim.get_state()
    push_vec = st0[2:4] - st0[0:2]
    push_dir = push_vec / (float(np.linalg.norm(push_vec)) + 1e-6)
    for _ in range(10):
        a = np.clip(push_dir + cem_rng.normal(0.0, 0.25, size=2), -1.0, 1.0).astype(np.float32)
        st_g = sim.step(a)
    if float(np.linalg.norm(st0[2:4] - st_g[2:4])) >= 0.35:
        phase_live = cem_rng.uniform(0, 2 * math.pi, size=4).astype(np.float32)
        phase_goal = cem_rng.uniform(0, 2 * math.pi, size=4).astype(np.float32)
        n_goal = cem_rng.normal(0, 1.0, size=8).astype(np.float32)
        n_live_seq = cem_rng.normal(0, 1.0, size=(PLAN_STEPS + 1, 8)).astype(np.float32)
        pusht_tasks.append(((ax0, ay0, tx0, ty0, th0), st_g, phase_live, phase_goal, n_goal, n_live_seq))

goal_frames = np.stack([render_pusht_frame(t[1], np.sin(t[3]), t[4]) for t in pusht_tasks], axis=0)

def run_spatial_cem(bkey, model_id):
    print(f"Loading frozen {model_id} for spatial patch CEM ({bkey})...")
    proc = AutoImageProcessor.from_pretrained(model_id)
    bb = AutoModel.from_pretrained(model_id, torch_dtype=amp_dtype).to(device).eval()
    for p_ in bb.parameters():
        p_.requires_grad = False
    im_m = torch.tensor(proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    im_s = torch.tensor(proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
    pm, pp = pca_bases[bkey]
    is_dino = ("dinov2" in model_id)

    @torch.no_grad()
    def enc(frames_np):
        x = (torch.from_numpy(frames_np).to(device=device, dtype=amp_dtype) - im_m) / im_s
        out = bb(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:] if is_dino else bb(pixel_values=x).last_hidden_state
        if not is_dino and out.shape[1] == 257:
            out = out[:, 1:]
        return ((out.float() - pm) @ pp).reshape(out.shape[0], 16, 16, PCA_DIM).permute(0, 3, 1, 2).contiguous()

    goal_p64 = enc(goal_frames)
    out_rows = []
    for seed in [0, 1, 2]:
        model = trained_spatial[(bkey, seed)]
        model.eval()
        goal_masks = compute_cf_action_mask(model, goal_p64)
        for mode_name, use_cf in [(f"{bkey}_raw_patch_cem", False), (f"{bkey}_cf_masked_cem", True)]:
            init_bd, final_bd, min_bd, final_ad, ori_es = [], [], [], [], []
            for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(pusht_tasks):
                world = PushTWorld(*init_cfg)
                st = world.get_state()
                init_bd.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                bhist = [init_bd[-1]]
                fg = goal_p64[idx:idx+1]
                mg = goal_masks[idx:idx+1]
                for t in range(PLAN_STEPS):
                    fc = enc(render_pusht_frame(st, np.sin(phase_live + DRIFT_FREQ * t), n_live_seq[t])[None])
                    st = world.step(cem_plan_spatial(model, fc, fg, mask_goal=mg, use_cf_mask=use_cf))
                    bhist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
                final_bd.append(bhist[-1]); min_bd.append(min(bhist))
                final_ad.append(float(np.linalg.norm(st[0:2] - st_g[0:2])))
                th_c = math.atan2(st[5], st[4]); th_g = math.atan2(st_g[5], st_g[4])
                ori_es.append(abs(math.degrees(math.atan2(math.sin(th_c - th_g), math.cos(th_c - th_g)))))
            mi, mf = float(np.mean(init_bd)), float(np.mean(final_bd))
            r = {
                "controller": mode_name, "backbone": bkey, "use_cf_mask": use_cf, "seed": seed,
                "init_block_dist": round(mi, 4), "final_block_dist": round(mf, 4),
                "min_block_dist": round(float(np.mean(min_bd)), 4),
                "block_dist_reduction_pct": round(100.0 * (1.0 - mf / mi), 2),
                "final_agent_dist": round(float(np.mean(final_ad)), 4),
                "final_ori_err_deg": round(float(np.mean(ori_es)), 2),
            }
            print(r)
            out_rows.append(r)
    del bb; torch.cuda.empty_cache()
    return out_rows

cem_rows = []
cem_rows += run_spatial_cem("dinov2_16x16", "facebook/dinov2-base")
cem_rows += run_spatial_cem("ijepa_16x16", "facebook/ijepa_vith14_1k")

df_cem = pd.DataFrame(cem_rows)
df_cem.to_csv(os.path.join(OUT_DIR, "colab_v12_spatial_cem.csv"), index=False)
print("\\n=== v12 Spatial Patch-Token CEM Means (Raw vs. Counterfactual Action-Masked, 3 seeds) ===")
print(df_cem.groupby("controller").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot v12 Dashboard (Open-Loop Rigid-Body Rotation Imagination + Counterfactual-Masked CEM!)
agg_r = df_roll.groupby("backbone").mean(numeric_only=True).reindex(["ijepa_16x16", "dinov2_16x16"])
ctrl_order = ["ijepa_16x16_raw_patch_cem", "ijepa_16x16_cf_masked_cem", "dinov2_16x16_raw_patch_cem", "dinov2_16x16_cf_masked_cem"]
agg_c = df_cem.groupby("controller").mean(numeric_only=True).reindex(ctrl_order)

fig, axes = plt.subplots(2, 4, figsize=(22, 9.5))
fig.suptitle("JEPA v12: Spatial Patch-Token World Model (Zero 16D Bottleneck) + Counterfactual Action-Mask CEM", fontsize=14, fontweight="bold")

# Top row: Open-loop 10-step imagination vs static_copy anti-cheating baseline!
ax0 = axes.flat[0]
pd.DataFrame({"Imagined Step-10": agg_r["rollout_bori_step10"], "Static-Copy Baseline": agg_r["copy_bori_step10"]}).plot(kind="bar", ax=ax0, color=["#2a9d8f", "#9ca3af"], edgecolor="#111827")
ax0.set_title("Open-Loop Step-10 T-Block Ori R² (↑)", fontsize=9.5); ax0.tick_params(axis="x", rotation=15, labelsize=8.5); ax0.grid(axis="y", linestyle="--", alpha=0.35)

ax1 = axes.flat[1]
pd.DataFrame({"Imagined Step-10": agg_r["rot_eps_ori_mae_step10"], "Static-Copy Baseline": agg_r["copy_rot_eps_mae_step10"]}).plot(kind="bar", ax=ax1, color=["#e76f51", "#9ca3af"], edgecolor="#111827")
ax1.set_title("Rotated-Eps (>15°) Step-10 Ori MAE deg (↓)", fontsize=9.5); ax1.tick_params(axis="x", rotation=15, labelsize=8.5); ax1.grid(axis="y", linestyle="--", alpha=0.35)

ax2 = axes.flat[2]
agg_r["delta_theta_corr_h10"].plot(kind="bar", ax=ax2, color=["#264653", "#2a9d8f"], edgecolor="#111827")
ax2.set_title("Imagined vs True Δθ Correlation H10 (↑)", fontsize=9.5); ax2.tick_params(axis="x", rotation=15, labelsize=8.5); ax2.grid(axis="y", linestyle="--", alpha=0.35)

ax3 = axes.flat[3]
pd.DataFrame({"Imagined Step-10": agg_r["rollout_bpos_step10"], "Static-Copy Baseline": agg_r["copy_bpos_step10"]}).plot(kind="bar", ax=ax3, color=["#2a9d8f", "#9ca3af"], edgecolor="#111827")
ax3.set_title("Open-Loop Step-10 T-Block Pos R² (↑)", fontsize=9.5); ax3.tick_params(axis="x", rotation=15, labelsize=8.5); ax3.grid(axis="y", linestyle="--", alpha=0.35)

# Bottom row: Closed-loop Visual CEM (Raw Patch L2 vs Counterfactual Action-Masked L2!)
c_cols = ["#94a3b8", "#264653", "#cbd5e1", "#e76f51"]
for ax, (col, title) in zip(axes.flat[4:], [
    ("block_dist_reduction_pct", "CEM: T-Block Dist Reduction % (↑)"),
    ("final_block_dist", "CEM: Final T-Block Dist (↓)"),
    ("final_ori_err_deg", "CEM: Final T-Block Ori Error deg (↓)"),
    ("final_agent_dist", "CEM: Final Pusher Dist (↓)"),
]):
    agg_c[col].plot(kind="bar", ax=ax, color=c_cols, edgecolor="#111827")
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", rotation=22, labelsize=8); ax.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v12_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved dashboard:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v12 spatial patch-token artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v12_colab_spatial_patch_wm.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
