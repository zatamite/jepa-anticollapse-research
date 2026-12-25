# v22D — Zero-Retraining Mac #19 Peak-Overlap Unlock on Frozen v22B ResNet-50 S3

**Verdict:** BREAKTHROUGH (74.55% Oracle, 52.19% Self p = 0.0002 Joint)

Replaced dense `c_oob=2.0` with `peak_thr=0.25` + mild hinge `0.50*relu(0.30-vis_ratio)` at `H=12` (still carrying stale `1.20x` odom scale):
- `rev_zero_oob_self`: **`52.19% / 36.17°`** (`+33.76 pts`, `-39.85°`, `p = 0.0002` vs `v21E`).
- `fwd_overlap_oracle`: **`74.55% / 24.09° / 6.36 cm`** (`+38.56 pts`, `p < 0.0001` vs `v22B unaligned`).

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22d_fwd_overlap_H12_self | fwd_overlap_self | 270.4 | 24.99 | 13.61 | 45.55 | 44.18 | 0.805 | 2.267 | 0.503 |
| v22d_rev_zero_oob_H12_self | rev_zero_oob_self | 271.6 | 24.99 | 11.95 | 52.19 | 36.17 | 0.761 | 2.147 | 0.385 |
| v22d_fwd_overlap_H12_oracle | fwd_overlap_oracle | 273.2 | 24.99 | 6.36 | 74.55 | 24.09 | 0.74 | 2.453 | 0.517 |
