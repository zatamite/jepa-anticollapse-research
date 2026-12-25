# v22F — 3-Seed ResNet-50 S3 Validation & Diverged-Seed Diagnosis

**Verdict:** SINGLE-SEED RECORD 70.74% (Seed 2 Diverged -> Gating Rule)

- `seed 0` (`mse=0.1604`, `far12=0.0342`): **`63.83% / 31.01° / 9.04 cm`**
- `seed 1` (`mse=0.1609`, `far12=0.0349`): **`70.74% / 28.38° / 7.31 cm`** (NEW MOVING-CAM RECORD!)
- `seed 2` (`mse=0.2238`, `far12=0.4694`): `19.48% / 81.85°` (diverged ep 20->30, poisoned `ens3` to `49.61%`).
Established pure unsupervised seed gate **`bg_to_ctrl_far12 <= 0.15`**.

| controller | kind | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22f_resnet50_s1_fwd_100 | single | 273.3 | 24.99 | 7.31 | 70.74 | 28.38 | 0.764 | 2.529 | 0.103 |
| v22f_resnet50_s2_fwd_100 | single | 273.1 | 24.99 | 20.13 | 19.48 | 81.85 | 0.643 | 3.232 | 0.409 |
| v22f_resnet50_ens3_fwd_100 | ens3 | 301.4 | 24.99 | 12.6 | 49.61 | 48.55 | 0.699 | 2.608 | 0.112 |
