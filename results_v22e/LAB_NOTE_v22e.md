# v22E — Exact 1.00x Odometry Fix & Causal Masked Phase-Corr Shootout

**Verdict:** FLAGSHIP MOVING-CAM WIN (63.83% Self, 0.084p Drift, p = 0.0010)

Caught & removed the stale `1.20x` DINOv2 multiplier (`ResNet-50` learned exact `1.00x`: `0.425/0.412` vs `0.4286` GT!). Odometry drift dropped **6.0x** (`0.503p -> 0.084p = 2.35 px`), lifting zero-oracle moving-cam `fwd_overlap_self_100` to **`63.83% / 31.01° / 9.04 cm`** (vs `v21E`: **`+43.15 pts p=0.0010`, `-45.01° p=0.0002`**; vs oracle: `p=0.1846` indistinguishable!). Under independent BG pan, `masked_phase_corr` drifted **`2.233p`** (`26.6x` worse than `1.00x u_phi(a)`).

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22e_fwd_overlap_H12_self_100 | fwd_overlap_self100 | 271.1 | 24.99 | 9.04 | 63.83 | 31.01 | 0.758 | 2.547 | 0.084 |
| v22e_rev_zero_oob_H12_self_100 | rev_zero_oob_self100 | 272.0 | 24.99 | 10.14 | 59.45 | 35.79 | 0.712 | 2.474 | 0.092 |
| v22e_rev_zero_oob_H12_oracle | rev_zero_oob_oracle | 273.4 | 24.99 | 11.77 | 52.92 | 40.52 | 0.702 | 2.432 | 0.0 |
| v22e_fwd_overlap_H12_vcorr | fwd_overlap_vcorr | 276.3 | 24.99 | 11.44 | 54.22 | 42.1 | 0.79 | 2.613 | 2.233 |
