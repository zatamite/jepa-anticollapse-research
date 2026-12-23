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
        md_cell("""# JEPA v10 — Cracking the PushT Rigid-Body Rotation Wall (`I-JEPA 16×16` vs. `DINOv2 16×16` vs. `DINOv2 24×24`)

**The Open Scientific Mystery from v9B / v9B-2:**
Our locked `PureSoftmaxAdapter + SIGReg` crushed background drift (`0.465 → 0.076`), corner clutter (`0%`), T-block translation (`98%`), and closed-loop pushing (`68.4%`)—**yet got `R² ≈ 0.00` on T-block orientation `(cos θ, sin θ)`!**

Why did rotation vanish? There are **three distinct, falsifiable hypotheses**, and v10 isolates all three cleanly in ~4 minutes on Colab L4:

1. **Stage 1 — True Full-Resolution Backbone Audit (No `4×4` Spatial Smearing!):**
   - In v9B-2, our raw orientation ceiling check accidentally blurred `16×16` down to `4×4` (56-pixel mega-blocks!).
   - Here we test **three frozen backbones** with a **true full-grid spatial probe** (`Conv1x1 + Spatial-Softmax + Linear` trained directly on `(ax, ay, tx, ty, cos θ, sin θ)` as a supervised upper bound):
     1. **`ijepa_16x16`** (`facebook/ijepa_vith14_1k` @ `224×224`, `16×16` patches)
     2. **`dinov2_16x16`** (`facebook/dinov2-base` @ `224×224`, `16×16` patches — tests *DINOv2 geometry vs. I-JEPA semantics* at equal resolution!)
     3. **`dinov2_24x24`** (`facebook/dinov2-base` @ `336×336`, `24×24 = 576` patches — tests *higher spatial resolution*!)
2. **Stage 2 — Unsupervised World-Model Arms (ZERO Orientation Labels During Training!):**
   - Even if a frozen backbone *sees* rotation, does our unsupervised `sigreg_1step` objective actually **preserve** it inside the 16D latent without leaking background drift?
   - We compare 4 controlled arms across 3 seeds (`0, 1, 2`, `D = 16`, `λ_sigreg = 0.10`, `L_idm = 0.50`, `L_eng = 0.05`, 100 epochs):
     1. **`ijepa16_pure_softmax`** — v9B-2 winner baseline
     2. **`dinov2_24_pure_softmax`** — exact same `PureSoftmaxAdapter`, swapping ONLY to `DINOv2 24×24`
     3. **`dinov2_24_diverse_kp`** — `PureSoftmaxAdapter` + **Spatial Keypoint Orthogonality (`L_kp_div`)** so keypoints cannot stack on the T-block center-of-mass (forces separate keypoints onto crossbar vs. stem, ZERO RGB pooling!)
     4. **`dinov2_24_kp_local_feat`** — `PureSoftmaxAdapter` + **attention-pooled local keypoint features** (`sum(p_k * feat)`) + `L_kp_div` (tests whether part-appearance vectors at keypoints unlock orientation, while watching `drift_leak_r2` like a hawk!)
3. **Stage 3 — Closed-Loop Visual CEM Pushing & Orientation Check:**
   - Evaluates the top arms on the exact 15 PushT mismatched-clutter goals, measuring BOTH `block_dist_reduction_pct` AND `final_ori_err_deg`!
"""),
        code_cell("""# Cell 1: GPU check, clean installs, and Drive mount
import os, math, time, random, importlib.util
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
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from transformers import AutoImageProcessor, AutoModel

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
V9B_CACHE = os.path.join(DRIVE_ROOT, "results_v9b", "cached_pusht_ijepa_spatial.pt")
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v10")
os.makedirs(OUT_DIR, exist_ok=True)
DINO_CACHE = os.path.join(OUT_DIR, "cached_pusht_dinov2_multi_res.pt")

if not os.path.exists(V9B_CACHE):
    raise FileNotFoundError(f"Expected v9B PushT cache at {V9B_CACHE}")
print("Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Load exact v9B PushT episodes (states, actions, drifts, noises) + Extract & Cache DINOv2 16x16 & 24x24 grids
device = torch.device("cuda")
amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
TRAIN_EPS = 150
TEST_EPS = 50
TOTAL_EPS = TRAIN_EPS + TEST_EPS
EP_LEN = 25
PCA_DIM = 64
ARENA_HALF = 1.80
AGENT_LIMIT = 1.55
STEP_SCALE = 0.28
DT_STEP = 0.20
SUBSTEPS = 10
AGENT_RAD = 0.17
DINO_MODEL_ID = "facebook/dinov2-base"
FORCE_RECOMPUTE = False

v9b = torch.load(V9B_CACHE, map_location="cpu", weights_only=False)
states = v9b["states"]
actions = v9b["actions"]
drifts = v9b["drifts"]
noises = v9b["noises"]
ijepa_sf = v9b["spatial_feats"]  # (200, 26, 64, 16, 16) float16

# Verify orientation coverage in the PushT dataset
th_all = np.arctan2(states[..., 5], states[..., 4])
dth_ep = np.abs(np.arctan2(np.sin(th_all[:, -1] - th_all[:, 0]), np.cos(th_all[:, -1] - th_all[:, 0])))
print(f"Loaded exact v9B PushT episodes: {states.shape} | cos/sin std: ({states[...,4].std():.3f}, {states[...,5].std():.3f}) | mean ep rot: {np.degrees(dth_ep).mean():.1f} deg | >20deg eps: {(np.degrees(dth_ep)>20).sum()}/{TOTAL_EPS}")

T_BAR_LOCAL = np.array([[-0.42, 0.12], [0.42, 0.12], [0.42, 0.34], [-0.42, 0.34]], dtype=np.float32)
T_STEM_LOCAL = np.array([[-0.12, -0.44], [0.12, -0.44], [0.12, 0.12], [-0.12, 0.12]], dtype=np.float32)
DRIFT_FREQ = np.array([0.07, 0.11, 0.15, 0.19], dtype=np.float32)

def make_renderer_cache(img_size: int):
    g1 = np.linspace(-2.0, 2.0, img_size, dtype=np.float32)
    yy, xx = np.meshgrid(g1, g1, indexing="ij")
    patch_p = int(round(40 * img_size / 224.0))
    coords = [(0, 0), (0, img_size - patch_p), (img_size - patch_p, 0), (img_size - patch_p, img_size - patch_p)]
    margin = int(round(12 * img_size / 224.0))
    return xx, yy, patch_p, coords, margin

REND_224 = make_renderer_cache(224)
REND_336 = make_renderer_cache(336)

def render_pusht_res(state6, d4, n8, img_size: int):
    XX, YY, PATCH_P, PATCH_COORDS, MARGIN = REND_224 if img_size == 224 else REND_336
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
    span = img_size - 2 * MARGIN
    def w2p(arr):
        u = MARGIN + (arr[..., 0] + ARENA_HALF) / (2.0 * ARENA_HALF) * span
        v = MARGIN + (ARENA_HALF - arr[..., 1]) / (2.0 * ARENA_HALF) * span
        return np.stack([u, v], axis=-1)

    ax, ay, tx, ty, cth, sth = [float(v) for v in state6]
    rot = np.array([[cth, -sth], [sth, cth]], dtype=np.float32)
    bar_px = [tuple(p) for p in w2p((T_BAR_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    stem_px = [tuple(p) for p in w2p((T_STEM_LOCAL @ rot.T) + np.array([tx, ty], dtype=np.float32))]
    draw.polygon(stem_px, fill=(212, 118, 72), outline=(28, 22, 18))
    draw.polygon(bar_px, fill=(246, 174, 45), outline=(28, 22, 18))
    a_px = w2p(np.array([ax, ay], dtype=np.float32))
    r_px = AGENT_RAD / (2.0 * ARENA_HALF) * span
    draw.ellipse([a_px[0]-r_px, a_px[1]-r_px, a_px[0]+r_px, a_px[1]+r_px], fill=(42, 165, 245), outline=(245, 250, 255), width=2)
    draw.ellipse([a_px[0]-r_px*0.35, a_px[1]-r_px*0.35, a_px[0]+r_px*0.35, a_px[1]+r_px*0.35], fill=(220, 248, 255))
    return (np.asarray(img, dtype=np.float32) / 255.0).transpose(2, 0, 1)

print(f"Loading frozen {DINO_MODEL_ID} ({amp_dtype})...")
dino_proc = AutoImageProcessor.from_pretrained(DINO_MODEL_ID)
dino_model = AutoModel.from_pretrained(DINO_MODEL_ID, torch_dtype=amp_dtype).to(device).eval()
for p_ in dino_model.parameters():
    p_.requires_grad = False
dino_mean = torch.tensor(dino_proc.image_mean, device=device, dtype=amp_dtype).view(1, 3, 1, 1)
dino_std = torch.tensor(dino_proc.image_std, device=device, dtype=amp_dtype).view(1, 3, 1, 1)

@torch.no_grad()
def encode_dino_pca64(frames_np, pca_mean_t, pca_proj_t):
    x = torch.from_numpy(frames_np).to(device=device, dtype=amp_dtype)
    x = (x - dino_mean) / dino_std
    out = dino_model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
    N_, P_, _ = out.shape
    G = int(math.isqrt(P_))
    return ((out.float() - pca_mean_t) @ pca_proj_t).reshape(N_, G, G, PCA_DIM).permute(0, 3, 1, 2).contiguous()

if os.path.exists(DINO_CACHE) and not FORCE_RECOMPUTE:
    print("Loading cached DINOv2 16x16 & 24x24 grids from Drive:", DINO_CACHE)
    dcache = torch.load(DINO_CACHE, map_location="cpu", weights_only=False)
else:
    dcache = {}
    for res, tag in [(224, "dino16"), (336, "dino24")]:
        t0 = time.time()
        print(f"Extracting {tag} ({res}x{res}) for all {TOTAL_EPS} PushT episodes...")
        def render_ep(e):
            return np.stack([render_pusht_res(states[e, t], drifts[e, t], noises[e, t], res) for t in range(EP_LEN + 1)], axis=0)

        # Pass 1: Train-only PCA-64 basis
        samp = []
        with torch.no_grad():
            for e in range(0, TRAIN_EPS, 3):
                x = torch.from_numpy(render_ep(e)).to(device=device, dtype=amp_dtype)
                x = (x - dino_mean) / dino_std
                out = dino_model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
                flat = out.reshape(-1, out.shape[-1]).float()
                idx = torch.randperm(flat.shape[0], device=device)[:900]
                samp.append(flat[idx])
            X_fit = torch.cat(samp, dim=0)
            pm = X_fit.mean(dim=0, keepdim=True)
            _, _, V = torch.pca_lowrank(X_fit - pm, q=PCA_DIM, center=False)
            pp = V[:, :PCA_DIM].contiguous()

        # Pass 2: Extract spatial grids
        grids = []
        for e in range(TOTAL_EPS):
            g64 = encode_dino_pca64(render_ep(e), pm, pp)
            grids.append(g64.half().cpu().numpy())
            if (e + 1) % 50 == 0:
                print(f"  [{tag}] {e + 1}/{TOTAL_EPS} ({time.time() - t0:.1f}s)")

        dcache[f"{tag}_feats"] = np.stack(grids)
        dcache[f"{tag}_pca_mean"] = pm.cpu()
        dcache[f"{tag}_pca_proj"] = pp.cpu()
        print(f"Finished {tag}: {dcache[f'{tag}_feats'].shape} in {time.time() - t0:.1f}s")

    torch.save(dcache, DINO_CACHE)
    print("Saved DINOv2 multi-res cache to:", DINO_CACHE)

# Preload all 3 spatial grids onto GPU VRAM!
grids_tr = {
    "ijepa_16x16": torch.from_numpy(ijepa_sf[:TRAIN_EPS]).to(device=device, dtype=torch.float32),
    "dinov2_16x16": torch.from_numpy(dcache["dino16_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32),
    "dinov2_24x24": torch.from_numpy(dcache["dino24_feats"][:TRAIN_EPS]).to(device=device, dtype=torch.float32),
}
grids_te = {
    "ijepa_16x16": torch.from_numpy(ijepa_sf[TRAIN_EPS:]).to(device=device, dtype=torch.float32),
    "dinov2_16x16": torch.from_numpy(dcache["dino16_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32),
    "dinov2_24x24": torch.from_numpy(dcache["dino24_feats"][TRAIN_EPS:]).to(device=device, dtype=torch.float32),
}
ac_tr_gpu = torch.from_numpy(actions[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
ac_te_gpu = torch.from_numpy(actions[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_gpu = torch.from_numpy(states[:TRAIN_EPS]).to(device=device, dtype=torch.float32)
st_te_gpu = torch.from_numpy(states[TRAIN_EPS:]).to(device=device, dtype=torch.float32)
st_tr_np, st_te_np = states[:TRAIN_EPS], states[TRAIN_EPS:]
dr_te_np, no_te_np, ac_te_np = drifts[TRAIN_EPS:], noises[TRAIN_EPS:], actions[TRAIN_EPS:]
print("All 3 spatial backbones preloaded on GPU!")
"""),
        code_cell("""# Cell 3: STAGE 1 — Supervised Full-Grid Spatial Probe Ceiling (Who Can Actually See T-Block Rotation?)
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

class SupervisedSpatialOracle(nn.Module):
    # Full-resolution Spatial-Softmax (no 4x4 blurring!) trained directly on 6D state to measure TRUE backbone ceiling
    def __init__(self, in_ch: int = 64, grid_sz: int = 16, num_kp: int = 32):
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

oracle_rows = []
for bname in ["ijepa_16x16", "dinov2_16x16", "dinov2_24x24"]:
    set_seed(0)
    g_tr = grids_tr[bname]
    g_te = grids_te[bname]
    gsz = g_tr.shape[-1]
    Xtr = g_tr.reshape(-1, PCA_DIM, gsz, gsz)
    Ytr = st_tr_gpu.reshape(-1, 6)
    Xte = g_te.reshape(-1, PCA_DIM, gsz, gsz)
    Yte = st_te_np.reshape(-1, 6)

    probe = SupervisedSpatialOracle(in_ch=PCA_DIM, grid_sz=gsz, num_kp=32).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=2e-3, weight_decay=1e-4)
    for ep in range(45):
        probe.train()
        perm = torch.randperm(Xtr.shape[0], device=device)
        for i in range(0, Xtr.shape[0], 128):
            idx = perm[i:i+128]
            loss = F.mse_loss(probe(Xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()

    probe.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, Xte.shape[0], 256):
            preds.append(probe(Xte[i:i+256]).cpu().numpy())
        Yp = np.concatenate(preds, axis=0)
    ang_true = np.arctan2(Yte[:, 5], Yte[:, 4])
    ang_pred = np.arctan2(Yp[:, 5], Yp[:, 4])
    ang_err = np.degrees(np.abs(np.arctan2(np.sin(ang_true - ang_pred), np.cos(ang_true - ang_pred))))
    row = {
        "backbone": bname,
        "oracle_agent_r2": round(r2_np(Yte[:, 0:2], Yp[:, 0:2]), 4),
        "oracle_bpos_r2": round(r2_np(Yte[:, 2:4], Yp[:, 2:4]), 4),
        "oracle_bori_r2": round(r2_np(Yte[:, 4:6], Yp[:, 4:6]), 4),
        "oracle_ori_mae_deg": round(float(ang_err.mean()), 2),
    }
    print("STAGE 1 ORACLE:", row)
    oracle_rows.append(row)

df_oracle = pd.DataFrame(oracle_rows)
df_oracle.to_csv(os.path.join(OUT_DIR, "colab_v10_backbone_oracles.csv"), index=False)
print("\\n=== STAGE 1: Full-Resolution Supervised Spatial Oracle Ceiling ===")
print(df_oracle.to_string(index=False))
"""),
        code_cell("""# Cell 4: STAGE 2 — Unsupervised World-Model Arms (Zero Orientation Labels! 3 Seeds)
class SpatialWorldAdapter(nn.Module):
    def __init__(self, in_ch: int = 64, grid_sz: int = 24, latent_dim: int = 16, num_kp: int = 32, use_local_feat: bool = False, feat_ch: int = 4, temp: float = 1.0):
        super().__init__()
        self.use_local_feat = use_local_feat
        self.temp = temp
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + 2, 64, kernel_size=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.Conv2d(64, num_kp, kernel_size=1),
        )
        in_head = 2 * num_kp
        if use_local_feat:
            self.feat_proj = nn.Sequential(nn.Conv2d(in_ch, feat_ch, kernel_size=1), nn.GroupNorm(2, feat_ch), nn.SiLU())
            in_head += num_kp * feat_ch
        self.head = nn.Sequential(nn.Linear(in_head, 128), nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, latent_dim))
        coords = torch.linspace(-1.0, 1.0, grid_sz)
        yy, xx = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("grid_xy", torch.stack([xx, yy], dim=0).unsqueeze(0))

    def forward_with_probs(self, x):
        N = x.shape[0]
        xy = self.grid_xy.expand(N, -1, -1, -1)
        logits = self.conv(torch.cat([x, xy], dim=1)) / self.temp
        probs = F.softmax(logits.flatten(2), dim=-1).view_as(logits)
        kp = torch.cat([(probs * xy[:, 0:1]).sum(dim=(2, 3)), (probs * xy[:, 1:2]).sum(dim=(2, 3))], dim=-1)
        if self.use_local_feat:
            fmap = self.feat_proj(x)  # (N, C_f, H, W)
            # Attention-pooled local appearance vector at each keypoint (ZERO global average pool!)
            p_flat = probs.flatten(2)                  # (N, K, HW)
            f_flat = fmap.flatten(2).transpose(1, 2)   # (N, HW, C_f)
            loc_f = torch.bmm(p_flat, f_flat).flatten(1)
            z = self.head(torch.cat([kp, loc_f], dim=-1))
        else:
            z = self.head(kp)
        return z, probs

    def forward(self, x):
        return self.forward_with_probs(x)[0]

class ActionPredictor(nn.Module):
    def __init__(self, latent_dim: int = 16, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, latent_dim),
        )
    def forward(self, z, a): return z + self.net(torch.cat([z, a], dim=-1))

class IDMHead(nn.Module):
    def __init__(self, latent_dim: int = 16, action_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, action_dim))
    def forward(self, zt, zn): return self.net(torch.cat([zt, zn], dim=-1))

def lejepa_sigreg_loss(z, num_slices=256, t_max=3.0, num_knots=17):
    B, D = z.shape
    dirs = torch.randn(D, num_slices, device=z.device, dtype=z.dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-8)
    proj = z @ dirs
    t = torch.linspace(-t_max, t_max, num_knots, device=z.device, dtype=z.dtype)
    dt = (2.0 * t_max) / max(num_knots - 1, 1)
    w = torch.exp(-0.5 * t**2) * dt
    w[0] *= 0.5; w[-1] *= 0.5
    ang = proj.unsqueeze(-1) * t.view(1, 1, -1)
    ecf_r, ecf_i = torch.cos(ang).mean(dim=0), torch.sin(ang).mean(dim=0)
    tgt_r = torch.exp(-0.5 * t**2).view(1, -1)
    return (((ecf_r - tgt_r)**2 + ecf_i**2) * w.view(1, -1)).sum(dim=-1).mean()

def keypoint_diversity_loss(probs):
    # Penalizes spatial overlap between distinct keypoint attention maps so they spread onto crossbar + stem + pusher!
    p = probs.flatten(2)  # (N, K, HW)
    p = p / (p.norm(dim=-1, keepdim=True) + 1e-6)
    gram = torch.bmm(p, p.transpose(1, 2))  # (N, K, K)
    K = gram.shape[1]
    off_mask = 1.0 - torch.eye(K, device=probs.device, dtype=probs.dtype).unsqueeze(0)
    return ((gram * off_mask) ** 2).sum(dim=(1, 2)).mean() / max(K * (K - 1), 1)

def energy_anchor_loss(z, target_norm=2.0):
    rms = torch.sqrt((z**2).mean(dim=-1) + 1e-6).mean()
    return F.relu(rms - target_norm).pow(2)

def compute_rankme(z_np, eps=1e-7):
    zc = z_np - z_np.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))

def ridge_r2(X_tr, y_tr, X_te, y_te):
    return float(Ridge(alpha=1.0).fit(X_tr, y_tr).score(X_te, y_te))

Str = st_tr_np.reshape(-1, 6)
Ste = st_te_np.reshape(-1, 6)
Dte = dr_te_np.reshape(-1, 4)
Nte = no_te_np.reshape(-1, 8)

@torch.no_grad()
def encode_adapter_batched(adapter, g_tensor, chunk=512):
    B_, T_, C_, H_, W_ = g_tensor.shape
    flat = g_tensor.reshape(-1, C_, H_, W_)
    outs = [adapter(flat[i:i+chunk]) for i in range(0, flat.shape[0], chunk)]
    return torch.cat(outs, dim=0).reshape(B_, T_, -1)

@torch.no_grad()
def eval_world_arm(adapter, predictor, g_tr, g_te, horizon=10):
    adapter.eval(); predictor.eval()
    z_tr = encode_adapter_batched(adapter, g_tr).cpu().numpy()
    z_te_t = encode_adapter_batched(adapter, g_te)
    z_te = z_te_t.cpu().numpy()

    Ztr = z_tr.reshape(-1, z_tr.shape[-1])
    Zte = z_te.reshape(-1, z_te.shape[-1])
    reg_agent = Ridge(alpha=1.0).fit(Ztr, Str[:, 0:2])
    reg_bpos = Ridge(alpha=1.0).fit(Ztr, Str[:, 2:4])
    reg_bori = Ridge(alpha=1.0).fit(Ztr, Str[:, 4:6])
    mlp_bori = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=120, early_stopping=True, random_state=0).fit(Ztr, Str[:, 4:6])

    ori_pred = mlp_bori.predict(Zte)
    a_t = np.arctan2(Ste[:, 5], Ste[:, 4])
    a_p = np.arctan2(ori_pred[:, 1], ori_pred[:, 0])
    ori_mae = float(np.degrees(np.abs(np.arctan2(np.sin(a_t - a_p), np.cos(a_t - a_p)))).mean())

    PZtr = np.concatenate([z_tr[:, :-1], z_tr[:, 1:]], axis=-1).reshape(-1, 2 * z_tr.shape[-1])
    PZte = np.concatenate([z_te[:, :-1], z_te[:, 1:]], axis=-1).reshape(-1, 2 * z_te.shape[-1])
    idm_r2 = ridge_r2(PZtr, actions[:TRAIN_EPS].reshape(-1, 2), PZte, ac_te_np.reshape(-1, 2))

    sp = int(0.7 * len(Zte))
    drift_r2 = ridge_r2(Zte[:sp], Dte[:sp], Zte[sp:], Dte[sp:])
    noise_r2 = ridge_r2(Zte[:sp], Nte[:sp], Zte[sp:], Nte[sp:])

    z_var = float(np.var(Zte, axis=0).mean()) + 1e-8
    z_roll = z_te_t[:, 0]
    step_mses, bpos_r2s, bori_r2s = [], [], []
    for h in range(horizon):
        z_roll = predictor(z_roll, ac_te_gpu[:, h])
        step_mses.append(float(((z_roll - z_te_t[:, h + 1]) ** 2).mean().item()))
        zr_np = z_roll.cpu().numpy()
        bpos_r2s.append(float(reg_bpos.score(zr_np, st_te_np[:, h + 1, 2:4])))
        bori_r2s.append(float(mlp_bori.score(zr_np, st_te_np[:, h + 1, 4:6])))

    return {
        "rankme": round(compute_rankme(Zte), 3),
        "agent_pos_r2": round(float(reg_agent.score(Zte, Ste[:, 0:2])), 4),
        "block_pos_r2": round(float(reg_bpos.score(Zte, Ste[:, 2:4])), 4),
        "block_ori_lin_r2": round(float(reg_bori.score(Zte, Ste[:, 4:6])), 4),
        "block_ori_mlp_r2": round(float(mlp_bori.score(Zte, Ste[:, 4:6])), 4),
        "block_ori_mae_deg": round(ori_mae, 2),
        "idm_probe_r2": round(idm_r2, 4),
        "drift_leak_r2": round(drift_r2, 4),
        "distractor_leak_r2": round(noise_r2, 4),
        "rollout_nmse_h10": round(float(np.mean(step_mses)) / z_var, 4),
        "rollout_bpos_r2_step10": round(float(bpos_r2s[-1]), 4),
        "rollout_bori_mlp_step10": round(float(bori_r2s[-1]), 4),
    }

ARMS = [
    ("ijepa16_pure_softmax",    "ijepa_16x16",  False, 0.0,  1.0),
    ("dinov2_24_pure_softmax",  "dinov2_24x24", False, 0.0,  1.0),
    ("dinov2_24_diverse_kp",    "dinov2_24x24", False, 0.25, 0.5),
    ("dinov2_24_kp_local_feat", "dinov2_24x24", True,  0.25, 0.5),
]

EPOCHS = 100
BATCH = 16
probe_rows = []
trained_models = {}

for seed in [0, 1, 2]:
    for arm_name, bkey, use_lf, lam_div, temp in ARMS:
        t_run = time.time()
        set_seed(seed)
        g_tr, g_te = grids_tr[bkey], grids_te[bkey]
        gsz = g_tr.shape[-1]
        adapter = SpatialWorldAdapter(in_ch=PCA_DIM, grid_sz=gsz, latent_dim=16, num_kp=32, use_local_feat=use_lf, temp=temp).to(device)
        predictor = ActionPredictor(16, 2, 128).to(device)
        idm_head = IDMHead(16, 2, 64).to(device)
        params = list(adapter.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        for ep in range(EPOCHS):
            adapter.train(); predictor.train(); idm_head.train()
            perm = torch.randperm(TRAIN_EPS, device=device)
            for i in range(0, TRAIN_EPS, BATCH):
                idx = perm[i:i+BATCH]
                grid = g_tr[idx]
                act = ac_tr_gpu[idx]
                B, Tp1, C_, H_, W_ = grid.shape
                z_flat, probs_flat = adapter.forward_with_probs(grid.reshape(-1, C_, H_, W_))
                z_all = z_flat.reshape(B, Tp1, 16)
                z_t = z_all[:, :-1].reshape(-1, 16)
                z_next = z_all[:, 1:].reshape(-1, 16)
                a_t = act.reshape(-1, 2)

                loss = (
                    F.mse_loss(predictor(z_t, a_t), z_next.detach())
                    + 0.10 * lejepa_sigreg_loss(z_t, num_slices=256)
                    + 0.50 * F.mse_loss(idm_head(z_t, z_next), a_t)
                    + 0.05 * energy_anchor_loss(z_t)
                )
                if lam_div > 0.0:
                    loss = loss + lam_div * keypoint_diversity_loss(probs_flat)
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

        train_sec = round(time.time() - t_run, 1)
        m = eval_world_arm(adapter, predictor, g_tr, g_te, horizon=10)
        m.update({"arm": arm_name, "backbone": bkey, "seed": seed, "train_sec": train_sec})
        print(m)
        probe_rows.append(m)
        trained_models[(arm_name, seed)] = (adapter, predictor, bkey)

df_probes = pd.DataFrame(probe_rows)
df_probes.to_csv(os.path.join(OUT_DIR, "colab_v10_rotation_probes.csv"), index=False)
print("\\n=== STAGE 2: v10 Rotation & Drift World-Model Means (3 seeds) ===")
print(df_probes.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: STAGE 3 — Closed-Loop Visual CEM on DINOv2 24x24 Arms (Exact Same 15 Mismatched-Clutter PushT Goals!)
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

def sample_safe_init(rng):
    tx = float(rng.uniform(-0.85, 0.85)); ty = float(rng.uniform(-0.85, 0.85))
    th = float(rng.uniform(-math.pi, math.pi)); ang = float(rng.uniform(0, 2 * math.pi))
    dist = float(rng.uniform(0.55, 0.90))
    ax = float(np.clip(tx + dist * math.cos(ang), -AGENT_LIMIT, AGENT_LIMIT))
    ay = float(np.clip(ty + dist * math.sin(ang), -AGENT_LIMIT, AGENT_LIMIT))
    return ax, ay, tx, ty, th

@torch.no_grad()
def cem_plan_pusht(predictor, z_curr, z_goal, horizon=8, n_samples=256, top_k=32, iters=3):
    mu = torch.zeros(horizon, 2, device=z_curr.device)
    std = torch.full((horizon, 2), 0.75, device=z_curr.device)
    z0 = z_curr.expand(n_samples, -1)
    zg = z_goal.expand(n_samples, -1)
    for _ in range(iters):
        acts = (mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_samples, horizon, 2, device=z_curr.device)).clamp(-1.0, 1.0)
        z = z0
        cost = torch.zeros(n_samples, device=z_curr.device)
        for h in range(horizon):
            z = predictor(z, acts[:, h])
            w_h = 1.0 if h < horizon - 1 else 3.0
            cost = cost + w_h * ((z - zg) ** 2).mean(dim=-1)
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

dino24_pm = dcache["dino24_pca_mean"].to(device=device, dtype=torch.float32)
dino24_pp = dcache["dino24_pca_proj"].to(device=device, dtype=torch.float32)
goal_frames_336 = np.stack([render_pusht_res(t[1], np.sin(t[3]), t[4], 336) for t in pusht_tasks], axis=0)
goal_p64_336 = encode_dino_pca64(goal_frames_336, dino24_pm, dino24_pp)

cem_rows = []
for seed in [0, 1, 2]:
    for arm_name in ["dinov2_24_pure_softmax", "dinov2_24_diverse_kp", "dinov2_24_kp_local_feat"]:
        ad, pr, _ = trained_models[(arm_name, seed)]
        ad.eval(); pr.eval()
        init_bdists, final_bdists, min_bdists, final_adists, ori_errs = [], [], [], [], []
        for idx, (init_cfg, st_g, phase_live, phase_goal, n_goal, n_live_seq) in enumerate(pusht_tasks):
            world = PushTWorld(*init_cfg)
            st = world.get_state()
            init_bdists.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            bdist_hist = [init_bdists[-1]]
            with torch.no_grad():
                z_goal = ad(goal_p64_336[idx:idx+1])
            for t in range(PLAN_STEPS):
                d_t = np.sin(phase_live + DRIFT_FREQ * t)
                p64 = encode_dino_pca64(render_pusht_res(st, d_t, n_live_seq[t], 336)[None], dino24_pm, dino24_pp)
                with torch.no_grad():
                    z_t = ad(p64)
                st = world.step(cem_plan_pusht(pr, z_t, z_goal))
                bdist_hist.append(float(np.linalg.norm(st[2:4] - st_g[2:4])))
            final_bdists.append(bdist_hist[-1])
            min_bdists.append(min(bdist_hist))
            final_adists.append(float(np.linalg.norm(st[0:2] - st_g[0:2])))
            th_cur = math.atan2(st[5], st[4]); th_g = math.atan2(st_g[5], st_g[4])
            ori_errs.append(abs(math.degrees(math.atan2(math.sin(th_cur - th_g), math.cos(th_cur - th_g)))))
        mean_init, mean_final = float(np.mean(init_bdists)), float(np.mean(final_bdists))
        res = {
            "arm": arm_name, "seed": seed,
            "init_block_dist": round(mean_init, 4),
            "final_block_dist": round(mean_final, 4),
            "min_block_dist": round(float(np.mean(min_bdists)), 4),
            "block_dist_reduction_pct": round(100.0 * (1.0 - mean_final / mean_init), 2),
            "final_agent_dist": round(float(np.mean(final_adists)), 4),
            "final_ori_err_deg": round(float(np.mean(ori_errs)), 2),
        }
        print(res)
        cem_rows.append(res)

df_cem = pd.DataFrame(cem_rows)
df_cem.to_csv(os.path.join(OUT_DIR, "colab_v10_rotation_cem.csv"), index=False)
print("\\n=== STAGE 3: DINOv2 24x24 Closed-Loop Visual CEM Means (3 seeds) ===")
print(df_cem.groupby("arm").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 6: Plot v10 Rotation Diagnosis Dashboard (Stage 1 Oracles + Stage 2 World Models + Stage 3 CEM)
arm_order = ["ijepa16_pure_softmax", "dinov2_24_pure_softmax", "dinov2_24_diverse_kp", "dinov2_24_kp_local_feat"]
agg_p = df_probes.groupby("arm").mean(numeric_only=True).reindex(arm_order)
agg_c = df_cem.groupby("arm").mean(numeric_only=True).reindex(arm_order[1:])

fig, axes = plt.subplots(2, 4, figsize=(22, 9.5))
fig.suptitle("JEPA v10: Cracking PushT Rigid-Body Rotation (I-JEPA 16x16 vs DINOv2 16x16/24x24 + Diverse Keypoints)", fontsize=14, fontweight="bold")

# Panel 1: Stage 1 Supervised Backbone Oracle Ori R²
ax0 = axes.flat[0]
df_oracle.set_index("backbone")["oracle_bori_r2"].plot(kind="bar", ax=ax0, color=["#264653", "#2a9d8f", "#e76f51"], edgecolor="#111827")
ax0.set_title("STAGE 1: Backbone Ceiling Ori R² (↑)", fontsize=9.5)
ax0.tick_params(axis="x", rotation=18, labelsize=8.5); ax0.grid(axis="y", linestyle="--", alpha=0.35)

# Panel 2: Stage 1 Oracle Ori MAE (deg)
ax1 = axes.flat[1]
df_oracle.set_index("backbone")["oracle_ori_mae_deg"].plot(kind="bar", ax=ax1, color=["#264653", "#2a9d8f", "#e76f51"], edgecolor="#111827")
ax1.set_title("STAGE 1: Backbone Ceiling Ori MAE deg (↓)", fontsize=9.5)
ax1.tick_params(axis="x", rotation=18, labelsize=8.5); ax1.grid(axis="y", linestyle="--", alpha=0.35)

# Panels 3-6: Stage 2 World-Model Probes
wm_colors = ["#6b7280", "#264653", "#2a9d8f", "#e76f51"]
for ax, (col, title, ref) in zip(axes.flat[2:6], [
    ("block_ori_mlp_r2", "STAGE 2: Unsupervised Ori MLP R² (↑)", 0.50),
    ("block_ori_mae_deg", "STAGE 2: Unsupervised Ori MAE deg (↓)", 30.0),
    ("drift_leak_r2", "Background Drift Leak R² (↓)", 0.15),
    ("rollout_nmse_h10", "Rollout NMSE H10 (↓)", 0.15),
]):
    agg_p[col].plot(kind="bar", ax=ax, color=wm_colors, edgecolor="#111827")
    ax.axhline(ref, color="#dc2626", linestyle="--", linewidth=1.2, label=f"ref={ref}")
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", rotation=22, labelsize=8); ax.grid(axis="y", linestyle="--", alpha=0.35)

# Panels 7-8: Stage 3 Closed-Loop Visual CEM
for ax, (col, title) in zip(axes.flat[6:], [
    ("block_dist_reduction_pct", "STAGE 3 CEM: T-Block Dist Reduction % (↑)"),
    ("final_ori_err_deg", "STAGE 3 CEM: Final Ori Error deg (↓)"),
]):
    agg_c[col].plot(kind="bar", ax=ax, color=wm_colors[1:], edgecolor="#111827")
    ax.set_title(title, fontsize=9.5)
    ax.tick_params(axis="x", rotation=20, labelsize=8); ax.grid(axis="y", linestyle="--", alpha=0.35)

plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_v10_rotation_dashboard.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved dashboard:", dash_path)
"""),
        code_cell("""# Cell 7: Credit-safe auto-disconnect
AUTO_DISCONNECT = True

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v10 rotation diagnosis artifacts saved to Drive. Disconnecting runtime...")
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
    out = "notebooks/v10_colab_pusht_rotation.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
