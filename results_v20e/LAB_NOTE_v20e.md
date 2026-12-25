# v20E — Equal-Weight Cross-Depth L6+L4 Consensus (rot_30 + std_15)

**Verdict:** PRUNED / FALSIFIED (p = 0.0074 Regression)

Mixing 50% L4 + 50% L6 poisoned real-video rotation: `rot_30_all` collapsed **`48.79% -> 13.88%`** (`+29.63°`, **`p = 0.0074`**, `8/30` wins; dist `-18.26 pts`, `p = 0.0056`). Mac #18 proved no cross-depth fusion rule beats pure `L6_ens3` under heavy-tailed L4 background spikes.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | ori_err_reduction_pct | solved_le20_pct | gate_u3_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v20c | L6_single_rot3 | 10 | 38.54 | 74.86 | 91.25 | 24.25 | 40.0 | False |
| rot_10_v20c | L6_ens3_b00_H12 | 10 | 56.75 | 55.28 | 51.3 | 44.06 | 40.0 | True |
| rot_10_v20c | cross_L6_L4 | 10 | 55.0 | 76.88 | 74.95 | 22.2 | 30.0 | False |
| rot_20_fresh | L6_single_rot3 | 20 | 45.24 | 37.46 | 20.25 | 51.93 | 50.0 | True |
| rot_20_fresh | L6_ens3_b00_H12 | 20 | 51.52 | 37.57 | 13.39 | 51.79 | 60.0 | True |
| rot_20_fresh | cross_L6_L4 | 20 | 34.37 | 71.21 | 49.26 | 8.61 | 35.0 | False |
| rot_30_all | L6_single_rot3 | 30 | 42.85 | 49.92 | 26.85 | 41.19 | 46.7 | True |
| rot_30_all | L6_ens3_b00_H12 | 30 | 53.38 | 43.47 | 18.76 | 48.79 | 53.3 | True |
| rot_30_all | cross_L6_L4 | 30 | 41.72 | 73.1 | 59.28 | 13.88 | 33.3 | False |
| standard_15 | L6_ens3_b00_H12 | 15 | 75.36 | 32.84 | 12.46 | 40.59 | 60.0 | False |
| standard_15 | cross_L6_L4 | 15 | 79.04 | 33.65 | 14.87 | 39.12 | 66.7 | False |
