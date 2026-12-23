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
        md_cell("""# JEPA Anti-Collapse v6 — Colab L4/A100 Frozen Reference I-JEPA Probe

**Purpose:** Cache frozen patch representations from a real pretrained Meta I-JEPA backbone (`facebook/ijepa_vith14_1k`, ViT-H/14) on a 224×224 RGB action-conditioned physics + drift + flickering clutter video fixture to Google Drive (`JEPA_AntiCollapse_Research_2026/results_v6/`), then run a strictly controlled 3-seed comparison of:
1. **`v5_ctrl`** — Locked 16D `sub_jepa_gauss(m=4) + L_idm + energy_anchor` baseline
2. **`lejepa_sigreg`** — True Epps-Pulley Sketched Isotropic Gaussian Regularization (LeJEPA SIGReg, 256 random 1D slices) + `L_idm`
3. **`v6_detached_unroll`** — `v5_ctrl` + predictor-only `H=4` multi-step unroll (**strictly detached** `z_seq[:, t].detach()`, zero live encoder backprop through unrolls)

**Guardrails:**
- Strict **20%-step stop-loss** (aborts arm on `NaN/Inf`, `>10×` loss divergence, or `RankMe < 2.0`).
- Frozen I-JEPA features cached once to Google Drive (`cached_ijepa_vith14_features.pt`).
- Optional **auto-disconnect** (`AUTO_DISCONNECT = True`) at the end so L4/A100 credits are never burned while idle.
"""),
        code_cell("""# Cell 1: GPU check, Drive mount, and paths
import os, sys, math, time, json, random
import torch

print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise RuntimeError("No GPU detected! Switch Colab Runtime -> Change runtime type -> L4 or A100.")
print("GPU:", torch.cuda.get_device_name(0), "| VRAM (GB):", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))

from google.colab import drive
drive.mount("/content/drive")

DRIVE_ROOT = "/content/drive/MyDrive/JEPA_AntiCollapse_Research_2026"
OUT_DIR = os.path.join(DRIVE_ROOT, "results_v6")
os.makedirs(OUT_DIR, exist_ok=True)
CACHE_PATH = os.path.join(OUT_DIR, "cached_ijepa_vith14_features.pt")
print("Output dir:", OUT_DIR)
"""),
        code_cell("""# Cell 2: Verify dependencies without downgrading/upgrading Colab's preinstalled pandas/numpy
import importlib.util
if importlib.util.find_spec("transformers") is None:
    get_ipython().system('pip -q install "transformers>=4.46.0,<5.0.0"')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.linear_model import Ridge
from transformers import AutoImageProcessor, AutoModel

print("Dependencies ready.")
"""),
        code_cell("""# Cell 3: Render 224x224 RGB hostile physics+drift+clutter video episodes & cache frozen I-JEPA ViT-H/14 features
MODEL_ID = "facebook/ijepa_vith14_1k"
TRAIN_EPS = 120
TEST_EPS = 40
EP_LEN = 20
IMG_SIZE = 224
FORCE_RECOMPUTE = False

def generate_rgb_episodes(total_eps=160, ep_len=20, img_size=224, dt=0.25, action_scale=1.2, damping=0.12, seed=42):
    rng = np.random.default_rng(seed)
    grid = np.linspace(-2.5, 2.5, img_size, dtype=np.float32)
    yy, xx = np.meshgrid(grid, grid, indexing="ij")
    p = img_size // 4
    patch_coords = [(0, 0), (0, img_size - p), (img_size - p, 0), (img_size - p, img_size - p)]
    freq = np.array([0.08, 0.12, 0.16, 0.20], dtype=np.float32)

    states = np.zeros((total_eps, ep_len + 1, 4), dtype=np.float32)
    actions = np.zeros((total_eps, ep_len, 2), dtype=np.float32)
    drifts = np.zeros((total_eps, ep_len + 1, 4), dtype=np.float32)
    noises = np.zeros((total_eps, ep_len + 1, 8), dtype=np.float32)

    for e in range(total_eps):
        s = np.zeros((ep_len + 1, 4), dtype=np.float32)
        a = (rng.uniform(-1.0, 1.0, size=(ep_len, 2)) * action_scale).astype(np.float32)
        s[0, :2] = rng.uniform(-1.2, 1.2, size=2)
        s[0, 2:] = rng.uniform(-0.5, 0.5, size=2)
        phase = rng.uniform(0, 2 * np.pi, size=4).astype(np.float32)
        n = rng.normal(0, 1.0, size=(ep_len + 1, 8)).astype(np.float32)
        for t in range(ep_len):
            x, y, vx, vy = s[t]
            fx, fy = a[t]
            s[t + 1, 2] = vx + dt * (fx - damping * vx - 0.3 * x)
            s[t + 1, 3] = vy + dt * (fy - damping * vy - 0.3 * y)
            s[t + 1, 0] = np.clip(x + dt * s[t + 1, 2], -2.2, 2.2)
            s[t + 1, 1] = np.clip(y + dt * s[t + 1, 3], -2.2, 2.2)
        for t in range(ep_len + 1):
            drifts[e, t] = np.sin(phase + freq * t)
        states[e], actions[e], noises[e] = s, a, n

    def render_episode(e):
        ep = np.zeros((ep_len + 1, 3, img_size, img_size), dtype=np.float32)
        for t in range(ep_len + 1):
            d = drifts[e, t]
            n_clip = np.clip(0.5 + 0.35 * noises[e, t], 0.0, 1.0)
            bg_r = 0.25 + 0.15 * np.sin(1.2 * xx + 2.0 * d[0]) * (0.5 + 0.5 * d[1])
            bg_g = 0.25 + 0.15 * np.cos(1.2 * yy + 2.0 * d[2])
            bg_b = 0.25 + 0.15 * np.sin(0.9 * (xx + yy) + 2.0 * d[3])
            frame = np.stack([bg_r, bg_g, bg_b], axis=0)
            for idx, (r0, c0) in enumerate(patch_coords):
                frame[0, r0:r0+p, c0:c0+p] = n_clip[2*idx]
                frame[1, r0:r0+p, c0:c0+p] = n_clip[2*idx+1]
                frame[2, r0:r0+p, c0:c0+p] = 0.5 * (n_clip[2*idx] + n_clip[2*idx+1])
            x, y, vx, vy = states[e, t]
            blob = np.exp(-((xx - x)**2 + (yy - y)**2) / (2.0 * 0.22**2))
            tail = 0.55 * np.exp(-((xx - (x - 0.18*vx))**2 + (yy - (y - 0.18*vy))**2) / (2.0 * 0.18**2))
            frame[0] = np.clip(frame[0] + 0.85 * blob + 0.45 * tail, 0.0, 1.0)
            frame[1] = np.clip(frame[1] + 0.90 * blob + 0.15 * tail, 0.0, 1.0)
            frame[2] = np.clip(frame[2] + 0.20 * blob + 0.80 * tail, 0.0, 1.0)
            ep[t] = frame
        return ep

    return states, actions, drifts, noises, render_episode

if os.path.exists(CACHE_PATH) and not FORCE_RECOMPUTE:
    print("Loading cached frozen I-JEPA embeddings from Drive:", CACHE_PATH)
    cache = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
else:
    t0 = time.time()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    print(f"Loading frozen reference backbone {MODEL_ID} ({dtype})...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    backbone = AutoModel.from_pretrained(MODEL_ID, torch_dtype=dtype).to(device).eval()
    for p_ in backbone.parameters():
        p_.requires_grad = False

    mean = torch.tensor(processor.image_mean, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device=device, dtype=dtype).view(1, 3, 1, 1)

    states, actions, drifts, noises, render_episode = generate_rgb_episodes(
        total_eps=TRAIN_EPS + TEST_EPS, ep_len=EP_LEN, img_size=IMG_SIZE, seed=42
    )
    feats = []
    with torch.no_grad():
        for e in range(TRAIN_EPS + TEST_EPS):
            ep_np = render_episode(e)  # (T+1, 3, 224, 224) in [0, 1]
            x = torch.from_numpy(ep_np).to(device=device, dtype=dtype)
            x = (x - mean) / std
            out = backbone(pixel_values=x).last_hidden_state  # [T+1, N_patches, D_backbone]
            pooled = out.mean(dim=1).float().cpu().numpy()    # [T+1, D_backbone]
            feats.append(pooled)
            if (e + 1) % 40 == 0:
                print(f"  Extracted {e + 1}/{TRAIN_EPS + TEST_EPS} episodes ({time.time() - t0:.1f}s)")

    feats = np.stack(feats)  # (E, T+1, D_backbone)
    cache = {
        "model_id": MODEL_ID,
        "feats": feats,
        "actions": actions,
        "states": states,
        "drifts": drifts,
        "noises": noises,
    }
    torch.save(cache, CACHE_PATH)
    del backbone
    torch.cuda.empty_cache()
    print(f"Cached frozen I-JEPA features {feats.shape} to {CACHE_PATH} in {time.time() - t0:.1f}s")
"""),
        code_cell("""# Cell 4: Controlled 3-seed comparison (v5_ctrl vs lejepa_sigreg vs v6_detached_unroll) + 20% stop-loss
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def compute_rankme(z: np.ndarray, eps: float = 1e-7) -> float:
    zc = z - z.mean(axis=0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    p = s / (s.sum() + eps)
    return float(np.exp(-np.sum(p * np.log(p + eps))))

def ridge_r2(X_tr, y_tr, X_te, y_te) -> float:
    return float(Ridge(alpha=10.0).fit(X_tr, y_tr).score(X_te, y_te))

class CachedFeatureDataset(Dataset):
    def __init__(self, feats, actions, states, drifts, noises):
        self.feats, self.actions, self.states, self.drifts, self.noises = feats, actions, states, drifts, noises
    def __len__(self): return len(self.feats)
    def __getitem__(self, i):
        return {
            "obs": torch.from_numpy(self.feats[i]),
            "actions": torch.from_numpy(self.actions[i]),
            "states": torch.from_numpy(self.states[i]),
            "drifts": torch.from_numpy(self.drifts[i]),
            "noises": torch.from_numpy(self.noises[i]),
        }

class LatentAdapter(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256, latent_dim: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
    def forward(self, x): return self.net(x)

class ActionPredictor(nn.Module):
    def __init__(self, latent_dim: int = 16, action_dim: int = 2, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
    def forward(self, z, a): return z + self.net(torch.cat([z, a], dim=-1))

class IDMHead(nn.Module):
    def __init__(self, latent_dim: int = 16, action_dim: int = 2, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(latent_dim * 2, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, action_dim))
    def forward(self, zt, zn): return self.net(torch.cat([zt, zn], dim=-1))

def sub_jepa_gauss_loss(z, proj_mats):
    total = 0.0
    for k in range(proj_mats.shape[0]):
        u = z @ proj_mats[k]
        u = u - u.mean(dim=0, keepdim=True)
        cov = (u.T @ u) / max(u.shape[0] - 1, 1)
        total = total + F.mse_loss(cov, torch.eye(cov.shape[0], device=z.device, dtype=z.dtype))
    return total / proj_mats.shape[0]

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

def energy_anchor_loss(z, target_norm=2.0):
    rms = torch.sqrt((z**2).mean(dim=-1) + 1e-6).mean()
    return F.relu(rms - target_norm).pow(2)

def detached_unrolled_rollout_loss(predictor, z_seq, actions, horizon=4):
    T = z_seq.shape[1] - 1
    H = min(horizon, T)
    losses = []
    for t in range(0, T - H + 1, H):
        z_curr = z_seq[:, t].detach()  # STRICTLY detached encoder seed!
        for h in range(H):
            z_curr = predictor(z_curr, actions[:, t + h])
            losses.append(F.mse_loss(z_curr, z_seq[:, t + h + 1].detach()))
    return torch.stack(losses).mean()

feats = cache["feats"]
actions, states, drifts, noises = cache["actions"], cache["states"], cache["drifts"], cache["noises"]
in_dim = feats.shape[-1]
device = torch.device("cuda")

# Raw frozen I-JEPA Ridge oracle
F_tr, F_te = feats[:TRAIN_EPS].reshape(-1, in_dim), feats[TRAIN_EPS:].reshape(-1, in_dim)
S_tr, S_te = states[:TRAIN_EPS].reshape(-1, 4), states[TRAIN_EPS:].reshape(-1, 4)
D_tr, D_te = drifts[:TRAIN_EPS].reshape(-1, 4), drifts[TRAIN_EPS:].reshape(-1, 4)
N_tr, N_te = noises[:TRAIN_EPS].reshape(-1, 8), noises[TRAIN_EPS:].reshape(-1, 8)
PF_tr = np.concatenate([feats[:TRAIN_EPS, :-1], feats[:TRAIN_EPS, 1:]], axis=-1).reshape(-1, 2*in_dim)
PF_te = np.concatenate([feats[TRAIN_EPS:, :-1], feats[TRAIN_EPS:, 1:]], axis=-1).reshape(-1, 2*in_dim)
A_tr, A_te = actions[:TRAIN_EPS].reshape(-1, 2), actions[TRAIN_EPS:].reshape(-1, 2)

oracle = {
    "oracle_state_r2": round(ridge_r2(F_tr, S_tr, F_te, S_te), 4),
    "oracle_idm_r2": round(ridge_r2(PF_tr, A_tr, PF_te, A_te), 4),
    "oracle_drift_r2": round(ridge_r2(F_tr, D_tr, F_te, D_te), 4),
    "oracle_noise_r2": round(ridge_r2(F_tr, N_tr, F_te, N_te), 4),
}
print("Frozen I-JEPA ViT-H/14 Raw Oracle:", oracle)

train_ds = CachedFeatureDataset(feats[:TRAIN_EPS], actions[:TRAIN_EPS], states[:TRAIN_EPS], drifts[:TRAIN_EPS], noises[:TRAIN_EPS])
test_ds = CachedFeatureDataset(feats[TRAIN_EPS:], actions[TRAIN_EPS:], states[TRAIN_EPS:], drifts[TRAIN_EPS:], noises[TRAIN_EPS:])

rows = []
EPOCHS = 50
STOPLOSS_EP = max(1, int(0.20 * EPOCHS))

for seed in [0, 1, 2]:
    for method in ["v5_ctrl", "lejepa_sigreg", "v6_detached_unroll"]:
        set_seed(seed)
        tr_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
        te_loader = DataLoader(test_ds, batch_size=32, shuffle=False)
        D = 16
        adapter = LatentAdapter(in_dim, 256, D).to(device)
        predictor = ActionPredictor(D, 2, 128).to(device)
        idm_head = IDMHead(D, 2, 64).to(device)
        proj_mats = torch.stack([torch.linalg.qr(torch.randn(D, 4, device=device))[0][:, :4] for _ in range(8)], dim=0)
        params = list(adapter.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
        opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

        init_loss, stop_reason = None, ""
        for ep in range(EPOCHS):
            adapter.train(); predictor.train(); idm_head.train()
            last_z, last_loss = None, 0.0
            for batch in tr_loader:
                obs = batch["obs"].to(device)
                act = batch["actions"].to(device)
                B, Tp1, _ = obs.shape
                z_all = adapter(obs.reshape(-1, in_dim)).reshape(B, Tp1, D)
                z_t = z_all[:, :-1].reshape(-1, D)
                z_next = z_all[:, 1:].reshape(-1, D)
                a_t = act.reshape(-1, 2)

                pred_1 = F.mse_loss(predictor(z_t, a_t), z_next.detach())
                l_idm = 0.50 * F.mse_loss(idm_head(z_t, z_next), a_t)
                l_eng = 0.05 * energy_anchor_loss(z_t)

                if method == "v5_ctrl":
                    loss = pred_1 + 0.10 * sub_jepa_gauss_loss(z_t, proj_mats) + l_idm + l_eng
                elif method == "lejepa_sigreg":
                    loss = pred_1 + 0.50 * lejepa_sigreg_loss(z_t, num_slices=256) + l_idm + l_eng
                elif method == "v6_detached_unroll":
                    l_roll = 0.75 * detached_unrolled_rollout_loss(predictor, z_all, act, horizon=4)
                    loss = pred_1 + l_roll + 0.10 * sub_jepa_gauss_loss(z_t, proj_mats) + l_idm + l_eng

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
                last_loss = float(loss.item()); last_z = z_t
                if init_loss is None: init_loss = last_loss

            if ep + 1 == STOPLOSS_EP:
                rm = compute_rankme(last_z.detach().cpu().numpy())
                if (not math.isfinite(last_loss)) or last_loss > 10.0 * max(init_loss, 1.0) or rm < 2.0:
                    stop_reason = f"stoploss_ep{ep+1}(loss={last_loss:.3f},rm={rm:.2f})"
                    break

        # Evaluate frozen adapter probes
        adapter.eval(); predictor.eval()
        all_z, all_s, all_d, all_n, all_pz, all_a, rmses = [], [], [], [], [], [], []
        with torch.no_grad():
            for batch in te_loader:
                obs = batch["obs"].to(device); act = batch["actions"].to(device)
                B, Tp1, _ = obs.shape
                z = adapter(obs.reshape(-1, in_dim)).reshape(B, Tp1, D)
                all_z.append(z.cpu().numpy().reshape(-1, D))
                all_s.append(batch["states"].numpy().reshape(-1, 4))
                all_d.append(batch["drifts"].numpy().reshape(-1, 4))
                all_n.append(batch["noises"].numpy().reshape(-1, 8))
                all_pz.append(torch.cat([z[:, :-1], z[:, 1:]], dim=-1).cpu().numpy().reshape(-1, 2*D))
                all_a.append(act.cpu().numpy().reshape(-1, 2))
                zr = z[:, 0]; errs = []
                for h in range(min(10, act.shape[1])):
                    zr = predictor(zr, act[:, h])
                    errs.append(((zr - z[:, h+1])**2).mean().item())
                rmses.append(float(np.mean(errs)))

        Z = np.concatenate(all_z); S = np.concatenate(all_s); D_ = np.concatenate(all_d)
        N_ = np.concatenate(all_n); PZ = np.concatenate(all_pz); A_ = np.concatenate(all_a)
        sp, psp = int(0.7 * len(Z)), int(0.7 * len(PZ))
        m = {
            "method": method, "seed": seed,
            "backbone_rankme": round(compute_rankme(Z), 3),
            "state_probe_r2": round(float(Ridge(alpha=1.0).fit(Z[:sp], S[:sp]).score(Z[sp:], S[sp:])), 4),
            "idm_probe_r2": round(float(Ridge(alpha=1.0).fit(PZ[:psp], A_[:psp]).score(PZ[psp:], A_[psp:])), 4),
            "drift_leak_r2": round(float(Ridge(alpha=1.0).fit(Z[:sp], D_[:sp]).score(Z[sp:], D_[sp:])), 4),
            "distractor_leak_r2": round(float(Ridge(alpha=1.0).fit(Z[:sp], N_[:sp]).score(Z[sp:], N_[sp:])), 4),
            "rollout_mse_h10": round(float(np.mean(rmses)), 5),
            "stoploss": stop_reason,
            **oracle,
        }
        m["passed_all_gates"] = (
            stop_reason == ""
            and 4.0 <= m["backbone_rankme"] <= 18.0
            and m["state_probe_r2"] >= 0.90 * oracle["oracle_state_r2"]
            and m["idm_probe_r2"] >= max(oracle["oracle_idm_r2"], 0.25)
            and m["distractor_leak_r2"] <= 0.15
            and m["rollout_mse_h10"] <= 0.15
        )
        print(m)
        rows.append(m)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT_DIR, "colab_ijepa_summary_v6.csv"), index=False)
pd.DataFrame([oracle]).to_csv(os.path.join(OUT_DIR, "colab_ijepa_oracles_v6.csv"), index=False)
print("\\n=== Mean across 3 seeds (Colab Frozen I-JEPA ViT-H/14) ===")
print(df.groupby("method").mean(numeric_only=True).round(4).to_string())
"""),
        code_cell("""# Cell 5: Plot Colab I-JEPA dashboard to Drive
agg = df.groupby("method").mean(numeric_only=True).reindex(["v5_ctrl", "lejepa_sigreg", "v6_detached_unroll"])
metrics = [
    ("backbone_rankme", "RankMe (4..18)", None),
    ("state_probe_r2", f"State R² (I-JEPA oracle={oracle['oracle_state_r2']:.2f})", oracle["oracle_state_r2"]),
    ("idm_probe_r2", f"IDM R² (I-JEPA oracle={oracle['oracle_idm_r2']:.2f})", oracle["oracle_idm_r2"]),
    ("distractor_leak_r2", "Noise Leak R² (<=0.15)", 0.15),
    ("rollout_mse_h10", "Rollout MSE H10 (<=0.15)", 0.15),
]
fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
fig.suptitle("JEPA v6 Colab Reference Probe (Frozen Meta I-JEPA ViT-H/14 + 224x224 RGB Clutter World)", fontsize=13, fontweight="bold")
for ax, (col, title, ref) in zip(axes, metrics):
    agg[col].plot(kind="bar", ax=ax, color=["#264653", "#e76f51", "#2a9d8f"], edgecolor="#111827")
    if ref is not None:
        ax.axhline(ref, color="#d62828", linestyle="--", linewidth=1.4)
    ax.set_title(title, fontsize=9)
    ax.tick_params(axis="x", rotation=20, labelsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
plt.tight_layout()
dash_path = os.path.join(OUT_DIR, "colab_ijepa_dashboard_v6.png")
plt.savefig(dash_path, dpi=150)
plt.show()
print("Saved:", dash_path)
"""),
        code_cell("""# Cell 6: Credit-safe auto-disconnect (keeps L4/A100 credits from draining while idle)
AUTO_DISCONNECT = True  # Set False if you want to inspect variables interactively

if AUTO_DISCONNECT:
    from google.colab import runtime
    print("All v6 Colab artifacts saved to Drive. Disconnecting runtime to preserve compute credits...")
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
    out = "notebooks/v6_colab_jepa_reference_probe.ipynb"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Wrote {out} ({os.path.getsize(out):,} bytes, {len(cells)} cells)")


if __name__ == "__main__":
    main()
