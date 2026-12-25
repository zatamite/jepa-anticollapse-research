# v22G — Auto-Gated Healthy-Seed Ensemble ens2(s0+s1)

**Verdict:** KEEP (Rescued +15.98 pts p=0.0032 Over Polluted ens3)

Live unsupervised gate `bg_to_ctrl_far12 <= 0.15` accepted `[0, 1]` and rejected `seed 2` before MPPI. Same-budget `ens2` (`64x2=128`) hit **`63.13% / 9.21 cm / 38.28° / 0.096p`**, rescuing **`+15.98 pts (p=0.0032)` / `-10.27° (p=0.0096)`** over polluted `ens3` (`49.61%`) and beating `v21E` by **`+41.02 pts (p<0.0001)`**.

| controller | gated_seeds | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg | surviving_mgoal_mass | mean_cam_disp_patch | mean_odom_err_patch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v22g_resnet50_gated_ens2_fwd_100 | [0, 1] | 283.6 | 24.99 | 9.21 | 63.13 | 38.28 | 0.737 | 2.479 | 0.096 |
