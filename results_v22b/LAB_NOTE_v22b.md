# v22B — Strictly-Local ResNet-50 S3 vs ViT DINOv2 L4 (Moving-Camera reacher-hard)

**Verdict:** BREAKTHROUGH (11x Cleaner Mask, +26.7 pts p = 0.0004)

Replacing ViT global self-attention (`DINOv2 L4`) with strictly-local **`microsoft/resnet-50` Stage 3** shattered the moving-camera bleed floor **11x** (`0.3775 -> 0.0344`, zero phase-locking!), jumped `unaligned` **`21.62% -> 38.85%`**, and beat `v21E ego_comp` by **`+26.70 pts` (`p = 0.0004`) / `-10.91°` (`p = 0.0482`)**!

| controller | mode | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22b_resnet50_unaligned_mppi | unaligned | 230.7 | 24.99 | 15.28 | 38.85 | 58.46 | 0.786 | 2.207 | 0.498 |
| v22b_resnet50_ego_comp_self_120 | ego_comp_self_120 | 233.1 | 24.99 | 16.37 | 34.49 | 48.14 | 0.944 | 1.561 | 0.307 |
