# v21E — Dense OOB Penalty on Real DINOv2 0.38-Bleed Masks (25.00 cm Suite)

**Verdict:** PRUNED / FALSIFIED (Arm Freeze: 2.97p -> 0.45p)

Mac #9's `ego_comp_centroid_plus_l1` (`c_oob=2.0`) froze the arm+camera on real DINOv2 `0.38`-bleed masks: `unaligned` **`21.62% / 76.02°` (`2.97p`)** vs `self_120` **`8.35% / 59.04°` (`0.45p`)** vs `oracle` **`5.64% / 61.15°` (`0.45p`)**.

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v21e_unaligned_baseline | unaligned | 245.9 | 24.99 | 19.59 | 21.62 | 76.02 | 0.732 | 2.969 | 0.486 |
| v21e_ego_comp_cent_self_120 | ego_comp_self_120 | 252.2 | 24.99 | 22.91 | 8.35 | 59.04 | 0.968 | 0.447 | 0.083 |
| v21e_ego_comp_cent_oracle | ego_comp_oracle | 253.8 | 24.99 | 23.59 | 5.64 | 61.15 | 0.968 | 0.446 | 0.0 |
