# v22A — Pre-Encoder P=28px Sub-Patch Phase-Locking Before DINOv2 L4

**Verdict:** PRUNED / FALSIFIED (Eliminated Aliasing, NOT Bleed Floor)

Pre-encoder `P=28` shifting cut static-frame DINOv2 shift MSE by **`99.1%`** at `(12,-8)px` and **`47.6%`** at `(20,-16)px`, yet failed to break the bleed floor (`0.378 -> 0.399`) or improve MPPI (`20.31%` oracle / `15.21%` self vs `21.62%` `v21E`). Proved the wall was ViT global self-attention, NOT sub-patch aliasing.

| controller | lock_mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg |
| --- | --- | --- | --- | --- | --- | --- |
| v22a_phaselock_oracle_mppi | oracle | 233.8 | 24.99 | 19.92 | 20.31 | 77.06 |
| v22a_phaselock_self_mppi | self | 232.6 | 24.99 | 21.19 | 15.21 | 77.38 |
