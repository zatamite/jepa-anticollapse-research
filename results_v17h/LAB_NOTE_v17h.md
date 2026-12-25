# v17H — Tuned Adaptive Horizon (obs_cent40 + nRisk05 Far -> b05_H8 Near)

**Verdict:** ALL-TIME SYNTHETIC PUSH-T RECORD (p = 0.0336)

Combined `thresh=4.0p` with normalized risk at `H=12` far -> `b05_H8` near/mid (`mean_H=9.10`, zero GT physics).
- **`rot_10 = 84.32% / 12.66°` (`0/10` blow-ups; `Ep 6` crushed `169.3° -> 16.20°`!)**
- **`rot_30 = 84.37% / 13.04°` (`p90=18.75°`, `87.61%` dist)** — paired vs `b00_H12`: **`-9.33° [-20.65°, -0.52°]`, `p = 0.0336`**, `20-10`.

| slice | config_a | config_b | n_eps | mean_delta_ori_deg | ci95_ori_lo | ci95_ori_hi | mean_delta_ori_red_pct | ci95_red_lo | ci95_red_hi | a_wins | b_wins | boot_p_two_sided |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| rot_30_all | obs_cent40_H12nRisk05_to_H8b05 | ens3_sb43_b05_H8 | 30 | -1.45 | -15.09 | 9.31 | 0.32 | -9.78 | 11.62 | 14 | 16 | 0.8888 |
| rot_30_all | obs_cent40_H12nRisk05_to_H8b05 | ens3_sb43_b00_H12 | 30 | -9.33 | -20.65 | -0.52 | 10.76 | 0.92 | 24.09 | 20 | 10 | 0.0336 |
| rot_30_all | obs_cent40_H12nRisk05_to_H8b05 | obs_cent_H12b00_to_H8b05 | 30 | -4.51 | -14.33 | 3.16 | 4.7 | -2.84 | 14.42 | 14 | 16 | 0.3164 |
