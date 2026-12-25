# v20 — Push-T Real Panning Photos + 2 Spinning Orange Decoys (Colab L4, 3 Seeds)

**Verdict:** PARTIAL (U1 PASS, std_15 +22.6 pts; Single-Seed U3 FAIL)

Tested frozen `DINOv2` `L4` vs `L6` (`w_floor=1.0`, `6L` & looped) on real panning photos + 2 spinning same-color orange decoys.
- Gate U1 `12/12 PASS` (`decoy [0.125, 0.145]`, `bg [0.030, 0.033]`).
- `standard_15`: `L4_6L` **`79.59%`** vs `L6_6L` `66.52%` vs raw `57.04%`.
- `rotation_stress_10`: single models failed `<40%` (`L6_6L` `33.44%`, `L4_6L` `14.64%`).

| suite | controller | seed | mppi_eval_sec | avg_loops | block_dist_reduction_pct | final_ori_err_deg | ori_err_reduction_pct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| standard_15 | std_dinowm_raw | 0 | 219.6 | 1.0 | 52.16 | 58.82 | -6.42 |
| standard_15 | L6_cf_w1_6L | 0 | 221.8 | 1.0 | 63.48 | 54.32 | 1.71 |
| standard_15 | L4_cf_w1_6L | 0 | 221.9 | 1.0 | 84.94 | 30.96 | 43.98 |
| standard_15 | L4_mixed_loop_x4 | 0 | 298.6 | 4.0 | 79.43 | 44.67 | 19.18 |
| standard_15 | L4_mixed_loop_adaptive | 0 | 191.1 | 2.296 | 70.42 | 46.63 | 15.64 |
| standard_15 | std_dinowm_raw | 1 | 219.9 | 1.0 | 52.82 | 39.96 | 27.7 |
| standard_15 | L6_cf_w1_6L | 1 | 221.8 | 1.0 | 73.91 | 46.68 | 15.54 |
| standard_15 | L4_cf_w1_6L | 1 | 221.9 | 1.0 | 76.34 | 36.4 | 34.14 |
| standard_15 | L4_mixed_loop_x4 | 1 | 298.3 | 4.0 | 71.69 | 38.16 | 30.96 |
| standard_15 | L4_mixed_loop_adaptive | 1 | 188.8 | 2.259 | 72.56 | 49.97 | 9.6 |
| standard_15 | std_dinowm_raw | 2 | 219.9 | 1.0 | 66.14 | 35.26 | 36.2 |
| standard_15 | L6_cf_w1_6L | 2 | 221.8 | 1.0 | 62.16 | 57.76 | -4.49 |
