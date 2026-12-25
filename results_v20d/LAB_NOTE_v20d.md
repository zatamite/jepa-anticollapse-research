# v20D — Real-Video L6 Ensemble Validation (rot_30 Paired + standard_15)

**Verdict:** KEEP (Production Default for Real Video)

Validated `L6_ens3_b00_H12` across paired `rot_30` (`rot_10` + `20` fresh `rng=20262091`) + `standard_15`:
- **`rot_30_all`: `48.79% / 43.47°` (`18.76°` med, `53.3% <=20°`, `53.38%` dist — Gate U3 PASS)** vs `L6_single_rot3` `41.19% / 49.92°`.
- **`standard_15`: `75.36%` dist (`32.84°` mean / `12.46°` med)**, up `+8.84 pts` over single `L6`.

| slice | config | n_eps | block_dist_reduction_pct | mean_ori_deg | median_ori_deg | ori_err_reduction_pct | solved_le20_pct | gate_u3_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_10_v20c | L6_single_rot3 | 10 | 38.54 | 74.86 | 91.25 | 24.25 | 40.0 | False |
| rot_10_v20c | L6_ens3_b00_H12 | 10 | 56.75 | 55.28 | 51.3 | 44.06 | 40.0 | True |
| rot_20_fresh | L6_single_rot3 | 20 | 45.24 | 37.46 | 20.25 | 51.93 | 50.0 | True |
| rot_20_fresh | L6_ens3_b00_H12 | 20 | 51.52 | 37.57 | 13.39 | 51.79 | 60.0 | True |
| rot_30_all | L6_single_rot3 | 30 | 42.85 | 49.92 | 26.85 | 41.19 | 46.7 | True |
| rot_30_all | L6_ens3_b00_H12 | 30 | 53.38 | 43.47 | 18.76 | 48.79 | 53.3 | True |
| standard_15 | L6_ens3_b00_H12 | 15 | 75.36 | 32.84 | 12.46 | 40.59 | 60.0 | False |
