# JEPA Anti-Collapse Research Bundle (Antigravity Ready)

This is a **falsification-first** research bundle built to test anti-collapse hypotheses for Joint-Embedding Predictive Architectures (JEPAs) on a local GPU (e.g., RTX 5070 Ti 12GB VRAM) with zero hype and explicit failure criteria.

## Grounding & 2026 Literature Anchors
- **λ-JEPA / SACReg** (`arXiv:2609.35288`, Sept 2026): Shows that projector-only anti-collapse does not guarantee a high-rank backbone; applies Spectral Anti-Collapse Regularization (SACReg) directly to backbone representations.
  - Repo reference: `https://github.com/berkerdemirel/lambda-jepa`
- **Sub-JEPA / LeWorldModel** (`arXiv:2605.09241v1`, May 2026): Extends LeWM by replacing global ambient Gaussian regularization with subspace Gaussian regularization over frozen row-orthonormal random projections.
- **Physically Grounded JEPA / GAWM** (`arXiv:2609.03565v2`, Sept 2026): Combines inverse dynamics (`L_idm`) with state alignment (`L_sa`) to prevent transition-subspace collapse.
  - Repo reference: `https://github.com/zsibot/gawm`
- **Hamiltonian JEPA** (`arXiv:2609.33497`, Sept 2026): Action-conditioned world models with structured predictors and inherited control state.

## Critical Self-Audit (Where CJ-RPT Could Fail)
Before running a single epoch, treat the proposed **CJ-RPT** hypothesis skeptically:
1. **Entropy vs. Isotropy:** Pushing singular values flatter (`spectral_floor_loss`) prevents rank collapse, but on a truly low-dimensional dynamical system (e.g., 2D pendulum), forcing high rank across 64 latent dims can **inject noise dimensions** that hurt planning.
2. **Action-Jacobian Gaming:** A hinge loss on `||P(z, a+da) - P(z, a)|| / ||da||` can be *cheated* by a predictor adding a high-frequency linear term in `a` that cancels out on real transitions or blows up multi-step rollouts.
3. **Volume Preservation vs. Dissipative Physics:** Real physical systems (friction, damping) *contract* phase-space volume. Hard `det(J_P) ≈ 1` is only valid for conservative/Hamiltonian systems; it should be a *soft lower bound / spectral clamp*, not an equality.

## Bundle Contents
- `docs/HANDOFF.md` — Exact instructions and falsification gates for your Antigravity agent.
- `docs/THEORY_AUDIT.md` — Mathematical critique of CJ-RPT vs. λ-JEPA / LeWM / GAWM.
- `scripts/synthetic_world.py` — Controlled 2D damped/driven physics environment with *distractor noise* and *background drift* designed specifically to trigger collapse and shortcut cheating.
- `scripts/metrics.py` — Rigorous diagnostics: `RankMe` (effective rank), `Action-Sensitivity Ratio`, `IDM R² Probe`, `1-step & H-step Rollout Error`, and `Dead-Dim Count`.
- `scripts/models.py` — Clean encoder/predictor/head architectures (PyTorch).
- `scripts/losses.py` — Apples-to-apples implementations: `baseline_ema`, `vicreg`, `sacreg_backbone`, `sub_jepa_gauss`, and `cjrpt` (with toggleable terms).
- `scripts/run_ablation.py` — End-to-end ablation runner that trains every method across multiple seeds, saves JSON/CSV metrics, and prints a pass/fail verdict against falsification gates.
- `scripts/plot_results.py` — Generates diagnostic plots (effective rank vs. step, rollout drift, action probe R²) from `results/summary.csv`.
- `configs/default_ablation.json` — Default hyperparameters sized to run fast (<3 min total on RTX 5070 Ti).

## Quickstart
```bash
python -m pip install -r requirements.txt
python scripts/run_ablation.py --config configs/default_ablation.json
python scripts/plot_results.py --input results/summary.csv
```
