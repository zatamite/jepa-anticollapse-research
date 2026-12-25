# v17G — Zero-GT Observable Adaptive Horizon (obs_cent32) & nRisk05 on rot_30

**Verdict:** KEEP (Improved Dist & p=0.0134 vs H=12)

Tested Mac Priority #14's zero-GT-physics `obs_cent_H12b00_to_H8b05` (`thresh=3.2p`, `mean_H=9.35`) and Priority #10's `ens3_sb43_nRisk05_H12`. `obs_cent32` locked a win over `b00_H12` (`-4.82°`, `p = 0.0134`, `22-7`), won #1 block distance (`88.15%`), and fixed `H=12` raw risk collapse (`77.32% / 18.92°`), though `Ep 6` remained `115-120°`.

| slice | config | n_eps | mean_H | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | p90_ori_deg | ori_err_reduction_pct | solved_le15_pct | catastrophic_ge60_cnt | ep6_ori_deg | mean_ens_cost_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v17e | ens3_sb43_b00_H12 | 10 | 12.0 | 84.42 | 22.98 | 7.57 | 48.38 | 71.53 | 60.0 | 1 | 117.21 | 0.3361 |
| rot_10_v17e | ens3_sb43_b05_H8 | 10 | 8.0 | 88.57 | 22.24 | 4.63 | 30.99 | 72.45 | 80.0 | 1 | 169.27 | 0.2549 |
| rot_10_v17e | ens3_sb43_b00_H8 | 10 | 8.0 | 83.38 | 34.31 | 10.7 | 112.59 | 57.5 | 60.0 | 2 | 167.02 | 0.2669 |
| rot_10_v17e | obs_cent_H12b00_to_H8b05 | 10 | 9.26 | 85.33 | 25.14 | 13.59 | 54.45 | 68.85 | 50.0 | 1 | 119.89 | 0.2825 |
| rot_10_v17e | ens3_sb43_nRisk05_H12 | 10 | 12.0 | 84.31 | 23.33 | 8.68 | 48.71 | 71.1 | 70.0 | 1 | 114.99 | 0.3286 |
| rot_20_fresh | ens3_sb43_b00_H12 | 20 | 12.0 | 88.4 | 22.06 | 10.41 | 59.92 | 73.99 | 75.0 | 2 | nan | 0.2966 |
| rot_20_fresh | ens3_sb43_b05_H8 | 20 | 8.0 | 77.46 | 10.61 | 8.67 | 17.89 | 87.49 | 75.0 | 0 | nan | 0.2286 |
| rot_20_fresh | ens3_sb43_b00_H8 | 20 | 8.0 | 76.76 | 19.82 | 9.12 | 46.51 | 76.63 | 70.0 | 2 | nan | 0.2305 |
| rot_20_fresh | obs_cent_H12b00_to_H8b05 | 20 | 9.4 | 89.39 | 13.75 | 5.71 | 25.17 | 83.79 | 75.0 | 1 | nan | 0.2573 |
| rot_20_fresh | ens3_sb43_nRisk05_H12 | 20 | 12.0 | 87.99 | 16.72 | 9.74 | 35.11 | 80.28 | 75.0 | 1 | nan | 0.2998 |
