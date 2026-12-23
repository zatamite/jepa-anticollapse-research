# JEPA Anti-Collapse Research Bundle — v4 (Multi-Hypothesis Fodder Matrix)

This **v4** bundle tests **four nutrient-dense hypotheses simultaneously** on the exact same shared-`(W1, W2)` hostile 2D physics splits as v2/v3, plus a **cross-regime transfer probe** (higher `dt` / impulse-dominated physics) so we don't invent single-gauge tricks:

1. **`sub_jepa_idm` (v2/v3 control):** Unfactored 32D `sub_jepa_gauss + L_idm`.
2. **`idm_grad_isolated` (Hypothesis A — Gradient Isolation):** Same encoder/predictor/IDM head, but `L_idm`'s encoder gradient is **detached/scaled (`idm_enc_scale = 0.15`)** so `IDMHead` still learns from `z` without letting it invert `tanh` to pull in 8D distractor noise.
3. **`counterfactual_delta` (Hypothesis B — Intervention Factorization):** Predicts the **action-conditioned delta** $\Delta z(a) = P(z_t, a_t) - P(z_t, 0)$ alongside a baseline drift predictor $B(z_t)$—no symmetric orthogonality penalty, no 1-step autonomous trap.
4. **`bottleneck_sub_jepa_idm` (Hypothesis C — Capacity-Starved Bottleneck):** Tighter 16D latent (`latent_dim = 16`, `proj_m = 4`) + `L_idm` + mild L2 energy anchor to test whether low-rank compression is the real noise killer.

## Cross-Regime Sanity Check
Run `--regime impulse` (`dt = 0.45`, stronger action impulses) to see if the winner holds when actions are less buried in 1-step inertia.

## Quickstart
```bash
python -m pip install -r requirements.txt
python scripts/run_ablation_v4.py --config configs/v4_matrix.json
python scripts/run_ablation_v4.py --config configs/v4_matrix.json --regime impulse --out-dir results_v4_impulse
python scripts/plot_results_v4.py --input results_v4/summary_v4.csv --oracles results_v4/oracles_v4.csv
```
