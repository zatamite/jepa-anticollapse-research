# v20G — Real-Video Mac #21 Fix (obs_cent40 OR mask_IoU<0.50, b00 @ H=12)

**Verdict:** PRUNED VS H=12 (Rescued +8.15 pts vs v20F)

Removing `nRisk05` and adding `mask_IoU < 0.50` rescued `rot_30_all` from `26.29% -> 34.44%` (`rot_10` passed Gate U3 at `43.01%`, `standard_15` `75.07% / 8.32°` med), yet still trailed fixed **`L6_ens3_b00_H12` (`48.79% / 53.38%`)**. Locks `L6_ens3_b00_H12` as the real-video default.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | ori_err_reduction_pct | solved_le20_pct | gate_u3_pass | mean_H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v20c | L6_single_rot3 | 10 | 38.54 | 74.86 | 91.25 | 24.25 | 40.0 | False | 12.0 |
| rot_10_v20c | L6_ens3_b00_H12 | 10 | 56.75 | 55.28 | 51.3 | 44.06 | 40.0 | True | 12.0 |
| rot_10_v20c | L6_ens3_obs_cent40 | 10 | 49.37 | 64.18 | 49.52 | 35.06 | 40.0 | False | 9.3 |
| rot_10_v20c | L6_ens3_obs_cent40_OR_iou50_b00 | 10 | 59.94 | 56.32 | 37.15 | 43.01 | 40.0 | True | 11.08 |
| rot_20_fresh | L6_single_rot3 | 20 | 45.24 | 37.46 | 20.25 | 51.93 | 50.0 | True | 12.0 |
| rot_20_fresh | L6_ens3_b00_H12 | 20 | 51.52 | 37.57 | 13.39 | 51.79 | 60.0 | True | 12.0 |
| rot_20_fresh | L6_ens3_obs_cent40 | 20 | 32.74 | 61.77 | 37.16 | 20.73 | 35.0 | False | 9.06 |
| rot_20_fresh | L6_ens3_obs_cent40_OR_iou50_b00 | 20 | 42.24 | 55.33 | 28.8 | 29.0 | 35.0 | False | 10.65 |
| rot_30_all | L6_single_rot3 | 30 | 42.85 | 49.92 | 26.85 | 41.19 | 46.7 | True | 12.0 |
| rot_30_all | L6_ens3_b00_H12 | 30 | 53.38 | 43.47 | 18.76 | 48.79 | 53.3 | True | 12.0 |
| rot_30_all | L6_ens3_obs_cent40 | 30 | 38.66 | 62.57 | 39.49 | 26.29 | 36.7 | False | 9.14 |
| rot_30_all | L6_ens3_obs_cent40_OR_iou50_b00 | 30 | 48.55 | 55.66 | 29.41 | 34.44 | 36.7 | False | 10.79 |
