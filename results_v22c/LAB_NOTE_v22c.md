# v22C — ConvNeXt-Tiny Stage 2 on Moving-Camera reacher-hard

**Verdict:** PRUNED / FALSIFIED (Goldilocks Law Locked, p < 0.0001)

Despite winning Stage-1 static edge/shift probes, shallow `ConvNeXt-Tiny S2` latched onto background edges under motion (`bg_to_ctrl_far12 = 0.8881`), collapsing to `11.77%` unaligned and `-1.23%` ego_comp (**`-38.76 pts`, `p < 0.0001` vs ResNet-50 S3**). Locked the **Goldilocks Law**: `ConvNeXt S2` (too shallow) vs **`ResNet-50 S3` (semantic + local)** vs `DINOv2 L4` (too global).

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22c_convnext_unaligned_mppi | unaligned | 230.1 | 24.99 | 22.05 | 11.77 | 80.71 | 0.702 | 2.596 | 0.462 |
| v22c_convnext_ego_comp_self_120 | ego_comp_self_120 | 237.7 | 24.99 | 25.3 | -1.23 | 64.54 | 0.963 | 0.419 | 0.057 |
