# v19 — Overnight 3-Domain 3D MuJoCo Suite (Unseen Real Panning Photos, 3 Seeds)

**Verdict:** MIXED / DEFINING SCOPE LAW (Reacher-50 PASS; Cartpole & Finger Limits)

Tested the exact `v18` zero-supervision recipe across three distinct 3D `dm_control` domains on unseen panning photos (3 seeds each, Colab L4):
- **`reacher-hard` (50 unseen goals):** **PASS** (`cf_6L` **`77.96% / 4.87 cm / 17.50°`**, `cf_loop2Lx3` **`2.04M` `76.97% / 2.52 cm min`**, `cf_loop2Lx4` `76.17%` vs raw `35.75% / 14.19 cm` -> **`+42.21 pts`**).
- **`cartpole-swingup`:** **SCOPE LIMIT (`0.0%` swing-up).** Strong open-loop (`pole_r2_h5 = 0.904-0.908`, `bg_to_ctrl = 0.062-0.067`) yet short-horizon pixel MPPI parks at bottom (`raw=8.91%`, `cf_6L=2.63%`, `loop2Lx4=2.47%` upright). Mac #20 proved multi-step `M_H(F)` + `T_look >= 1.20-2.00 s` cures it.
- **`finger-turn_hard`:** **SCOPE LIMIT (Passive-object blind spot).** 1-step `M_1(F)` isolates the finger (`0.46`) while erasing the rare-contact passive spinner (`0.006-0.008 < BG!`). `std_dinowm_raw` (**`48.89 ± 9.88%`**) beat `cf_6L` (`38.45 ± 14.06%`), `uniform_cf` (`34.97 ± 3.79%`, `-13.92 pts`), and `cf_loop2Lx4` (`28.04 ± 3.03%`).

### reacher-hard (50 goals)
| controller | params_M | n_loops | seed | n_goals | mppi_eval_sec | init_tip_dist_cm | final_tip_dist_cm | min_tip_dist_cm | tip_dist_reduction_pct | final_joint_err_deg |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| std_dinowm_raw | 4.684 | 1 | 0 | 50 | 621.6 | 22.08 | 15.89 | 8.6 | 28.07 | 59.46 |
| cf_6L_mppi | 4.684 | 1 | 0 | 50 | 627.8 | 22.08 | 5.94 | 3.78 | 73.1 | 20.84 |
| cf_loop2Lx4_mppi | 2.038 | 4 | 0 | 50 | 837.2 | 22.08 | 6.06 | 3.94 | 72.55 | 22.39 |
| cf_loop2Lx3_mppi | 2.038 | 3 | 0 | 50 | 650.1 | 22.08 | 5.02 | 2.88 | 77.27 | 21.44 |
| std_dinowm_raw | 4.684 | 1 | 1 | 50 | 621.3 | 22.08 | 14.0 | 6.54 | 36.6 | 48.86 |
| cf_6L_mppi | 4.684 | 1 | 1 | 50 | 627.8 | 22.08 | 4.2 | 2.17 | 80.99 | 14.76 |
| cf_loop2Lx4_mppi | 2.038 | 4 | 1 | 50 | 838.1 | 22.08 | 5.23 | 2.85 | 76.32 | 19.24 |
| cf_loop2Lx3_mppi | 2.038 | 3 | 1 | 50 | 650.9 | 22.08 | 5.64 | 2.78 | 74.46 | 21.61 |
| std_dinowm_raw | 4.684 | 1 | 2 | 50 | 620.8 | 22.08 | 12.68 | 5.52 | 42.58 | 43.22 |
| cf_6L_mppi | 4.684 | 1 | 2 | 50 | 627.8 | 22.08 | 4.47 | 2.08 | 79.78 | 16.9 |
| cf_loop2Lx4_mppi | 2.038 | 4 | 2 | 50 | 837.2 | 22.08 | 4.5 | 2.34 | 79.64 | 19.17 |
| cf_loop2Lx3_mppi | 2.038 | 3 | 2 | 50 | 649.8 | 22.08 | 4.6 | 1.9 | 79.17 | 17.86 |

### cartpole-swingup
| controller | arm | seed | mppi_eval_sec | final10_upright_pct | peak_cos_theta | swingup_success_pct |
| --- | --- | --- | --- | --- | --- | --- |
| std_dinowm_raw | cartpole_6L_uniform | 0 | 519.7 | 10.45 | -0.6111 | 0.0 |
| cf_6L_mppi | cartpole_6L_cf_w1 | 0 | 521.5 | 2.22 | -0.898 | 0.0 |
| cf_loop2Lx4_mppi | cartpole_loop2Lx4_cf_w1 | 0 | 699.6 | 3.71 | -0.8831 | 0.0 |
| std_dinowm_raw | cartpole_6L_uniform | 1 | 517.4 | 9.15 | -0.6442 | 0.0 |
| cf_6L_mppi | cartpole_6L_cf_w1 | 1 | 522.3 | 2.02 | -0.9211 | 0.0 |
| cf_loop2Lx4_mppi | cartpole_loop2Lx4_cf_w1 | 1 | 699.5 | 2.83 | -0.8858 | 0.0 |
| std_dinowm_raw | cartpole_6L_uniform | 2 | 517.7 | 7.14 | -0.7774 | 0.0 |
| cf_6L_mppi | cartpole_6L_cf_w1 | 2 | 521.0 | 3.66 | -0.869 | 0.0 |
| cf_loop2Lx4_mppi | cartpole_loop2Lx4_cf_w1 | 2 | 699.8 | 0.86 | -0.9418 | 0.0 |

### finger-turn_hard
| controller | arm | seed | mppi_eval_sec | init_spinner_err_deg | final_spinner_err_deg | min_spinner_err_deg | spinner_err_reduction_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std_dinowm_raw | finger_6L_uniform | 0 | 559.7 | 62.26 | 24.85 | 17.11 | 60.09 |
| uniform_cf_mppi | finger_6L_uniform | 0 | 562.9 | 62.26 | 39.16 | 34.45 | 37.1 |
| cf_6L_mppi | finger_6L_cf_w1 | 0 | 562.9 | 62.26 | 41.93 | 35.16 | 32.65 |
| cf_loop2Lx4_mppi | finger_loop2Lx4_cf_w1 | 0 | 749.8 | 62.26 | 46.18 | 39.01 | 25.83 |
| std_dinowm_raw | finger_6L_uniform | 1 | 557.4 | 62.26 | 34.13 | 23.3 | 45.19 |
| uniform_cf_mppi | finger_6L_uniform | 1 | 562.7 | 62.26 | 43.21 | 35.84 | 30.59 |
| cf_6L_mppi | finger_6L_cf_w1 | 1 | 563.3 | 62.26 | 44.69 | 37.32 | 28.22 |
| cf_loop2Lx4_mppi | finger_loop2Lx4_cf_w1 | 1 | 750.3 | 62.26 | 45.58 | 41.64 | 26.8 |
| std_dinowm_raw | finger_6L_uniform | 2 | 557.2 | 62.26 | 36.49 | 25.04 | 41.39 |
| uniform_cf_mppi | finger_6L_uniform | 2 | 563.0 | 62.26 | 39.08 | 35.0 | 37.22 |
| cf_6L_mppi | finger_6L_cf_w1 | 2 | 563.8 | 62.26 | 28.34 | 25.57 | 54.48 |
| cf_loop2Lx4_mppi | finger_loop2Lx4_cf_w1 | 2 | 750.7 | 62.26 | 42.65 | 35.87 | 31.49 |
