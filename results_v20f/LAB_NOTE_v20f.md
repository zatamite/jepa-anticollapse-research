# v20F — Real-Video Transfer of v17H obs_cent40 Adaptive Horizon

**Verdict:** PRUNED FOR ROTATION (New std_15 Record 79.59%)

Set a new real-video **`standard_15` record (`79.59%` dist, `24.55°` mean / `8.81°` med ori)**, yet regressed `rot_30_all` from `48.79% -> 26.29%` (`+19.10°`, `p = 0.0508`; dist `-22.10 pts`, `p = 0.0020`). Root cause: centroid-only `d_cent<=4.0p` drops `H` prematurely on rotated-in-place blocks AND `nRisk05` hurt real-video `L6`.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | ori_err_reduction_pct | solved_le20_pct | gate_u3_pass | mean_H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v20c | L6_single_rot3 | 10 | 38.54 | 74.86 | 91.25 | 24.25 | 40.0 | False | 12.0 |
| rot_10_v20c | L6_ens3_b00_H12 | 10 | 56.75 | 55.28 | 51.3 | 44.06 | 40.0 | True | 12.0 |
| rot_10_v20c | L6_ens3_obs_cent40 | 10 | 49.37 | 64.18 | 49.52 | 35.06 | 40.0 | False | 9.3 |
| rot_20_fresh | L6_single_rot3 | 20 | 45.24 | 37.46 | 20.25 | 51.93 | 50.0 | True | 12.0 |
| rot_20_fresh | L6_ens3_b00_H12 | 20 | 51.52 | 37.57 | 13.39 | 51.79 | 60.0 | True | 12.0 |
| rot_20_fresh | L6_ens3_obs_cent40 | 20 | 32.74 | 61.77 | 37.16 | 20.73 | 35.0 | False | 9.06 |
| rot_30_all | L6_single_rot3 | 30 | 42.85 | 49.92 | 26.85 | 41.19 | 46.7 | True | 12.0 |
| rot_30_all | L6_ens3_b00_H12 | 30 | 53.38 | 43.47 | 18.76 | 48.79 | 53.3 | True | 12.0 |
| rot_30_all | L6_ens3_obs_cent40 | 30 | 38.66 | 62.57 | 39.49 | 26.29 | 36.7 | False | 9.14 |
| standard_15 | L6_ens3_b00_H12 | 15 | 75.36 | 32.84 | 12.46 | 40.59 | 60.0 | False | 12.0 |
| standard_15 | L6_ens3_obs_cent40 | 15 | 79.59 | 24.55 | 8.81 | 55.58 | 66.7 | False | 8.83 |
