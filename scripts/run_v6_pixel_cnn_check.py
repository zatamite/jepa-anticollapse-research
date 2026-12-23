import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from pixel_patch_world_v6 import make_pixel_patch_splits
from models_v5 import ActionPredictor, IDMHead
from losses_v6 import sub_jepa_gauss_loss, lejepa_sigreg_loss, energy_anchor_loss, detached_unrolled_rollout_loss
from run_ablation_v6 import set_seed, make_orthonormal_projections, compute_pixel_oracle, evaluate_pixel_model


class SpatialCNNEncoder(nn.Module):
    """Spatial-preserving strided ConvNet (32x32 -> 4x4 feature map flattened, NOT global mean-pooled)."""
    def __init__(self, latent_dim: int = 16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # 16x16
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 8x8
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=4, stride=2, padding=1),  # 4x4
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, latent_dim),
        )

    def forward(self, x):
        return self.head(self.conv(x))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in [0, 1, 2]:
        tr_px, te_px = make_pixel_patch_splits(seed=seed)
        oracle = compute_pixel_oracle(tr_px, te_px)
        for method in ["v5_ctrl", "lejepa_sigreg", "v6_detached_unroll"]:
            set_seed(seed)
            tr_loader = DataLoader(tr_px, batch_size=16, shuffle=True)
            te_loader = DataLoader(te_px, batch_size=16, shuffle=False)
            D = 16
            encoder = SpatialCNNEncoder(D).to(device)
            predictor = ActionPredictor(D, 2, 128).to(device)
            idm_head = IDMHead(D, 2, 64).to(device)
            proj_mats = make_orthonormal_projections(8, D, 4, device)
            params = list(encoder.parameters()) + list(predictor.parameters()) + list(idm_head.parameters())
            opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

            for _ in range(30):
                encoder.train(); predictor.train(); idm_head.train()
                for batch in tr_loader:
                    frames = batch["frames"].to(device)
                    actions = batch["actions"].to(device)
                    B, Tp1, C, H, W = frames.shape
                    z_all = encoder(frames.reshape(-1, C, H, W)).reshape(B, Tp1, D)
                    z_t = z_all[:, :-1].reshape(-1, D)
                    z_next = z_all[:, 1:].reshape(-1, D)
                    a_t = actions.reshape(-1, 2)

                    pred_1 = F.mse_loss(predictor(z_t, a_t), z_next.detach())
                    l_idm = 0.50 * F.mse_loss(idm_head(z_t, z_next), a_t)
                    l_eng = 0.05 * energy_anchor_loss(z_t)

                    if method == "v5_ctrl":
                        loss = pred_1 + 0.10 * sub_jepa_gauss_loss(z_t, proj_mats) + l_idm + l_eng
                    elif method == "lejepa_sigreg":
                        loss = pred_1 + 0.50 * lejepa_sigreg_loss(z_t, num_slices=256) + l_idm + l_eng
                    elif method == "v6_detached_unroll":
                        l_roll = 0.75 * detached_unrolled_rollout_loss(predictor, z_all, actions, horizon=4)
                        loss = pred_1 + l_roll + 0.10 * sub_jepa_gauss_loss(z_t, proj_mats) + l_idm + l_eng

                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()

            m = evaluate_pixel_model(encoder, predictor, te_loader, device, horizon=10)
            m.update({
                "suite": "pixel_spatial_cnn",
                "method": method,
                "seed": seed,
                "oracle_state_r2": oracle["oracle_state_r2"],
                "oracle_idm_r2": oracle["oracle_idm_r2"],
                "stoploss_triggered": "",
                "passed_all_gates": (
                    4.0 <= m["backbone_rankme"] <= 18.0
                    and m["state_probe_r2"] >= 0.85
                    and m["idm_probe_r2"] >= 0.65
                    and m["distractor_leak_r2"] <= 0.10
                    and m["rollout_mse_h10"] <= 0.15
                ),
            })
            print(m)
            rows.append(m)

    df_cnn = pd.DataFrame(rows)
    df_cnn.to_csv("results_v6/pixel_cnn_summary_v6.csv", index=False)
    print("\n=== Mean across seeds (pixel_spatial_cnn) ===")
    print(df_cnn.groupby("method").mean(numeric_only=True).round(4).to_string())


if __name__ == "__main__":
    main()
