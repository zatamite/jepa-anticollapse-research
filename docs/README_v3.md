# JEPA Anti-Collapse Research Bundle — v3 (Factored Subspace: z = [z_ctrl, z_bg])

This **v3** bundle tests **explicit subspace factorization** to solve the stubborn ~0.90 `drift_leak_r2` problem found in v2:
- **v1** falsified `action_jacobian_hinge` and full-ambient `sacreg_backbone_loss`.
- **v2** established `sub_jepa_idm` as the strongest unfactored objective (2/3 seeds PASS, beating raw-obs IDM oracle by +57.5% and state oracle at 97.6%), but **every** method still absorbed the 4D sinusoidal background drift (`drift_leak_r2 ≈ 0.89–0.92`).
- **v3** splits the latent representation into $z = [z_{\text{ctrl}}, z_{\text{bg}}]$ (e.g., 16D controllable + 16D background context):
  - `z_ctrl`: receives **action-conditioned rollout prediction** + **explicit `L_idm`** + **`sub_jepa_gauss`** (two-sided covariance anchor).
  - `z_bg`: receives **action-free (unconditioned) prediction** + **`sub_jepa_gauss`**.
  - **Cross-subspace orthogonality (`L_ortho`)**: penalizes squared cross-covariance between centered `z_ctrl` and `z_bg` so predictable drift moves into `z_bg` instead of contaminating `z_ctrl`.

## Controls Included
1. `sub_jepa_idm_unfactored` — v2 leader baseline (32D unified latent, same total capacity).
2. `factored_no_ortho` — $z=[z_{\text{ctrl}}, z_{\text{bg}}]$ split with separate heads, **no** cross-covariance penalty (tests if architectural split alone separates drift).
3. `factored_ortho` — full v3 method with `L_ortho` separating `z_ctrl` and `z_bg`.

## Quickstart
```bash
python -m pip install -r requirements.txt
python scripts/run_ablation_v3.py --config configs/v3_ablation.json
python scripts/plot_results_v3.py --input results_v3/summary_v3.csv --oracles results_v3/oracles_v3.csv
```
