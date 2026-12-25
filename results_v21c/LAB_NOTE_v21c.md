# v21C — Clean Non-Clipping Moving-Camera Reacher (RSZ=560, PAD=224, gain=12px)

**Verdict:** DIAGNOSTIC PASS (Broke Confound; Exposed 0.3775 Floor)

Eliminated wall-clipping confound (`ego_L4_cf`: `27.31% / 68.29°` vs `raw` `17.20%`, `crop` `12.14%`), yet exposed a stubborn `bg_to_ctrl_far12 = 0.3775` moving-camera mask bleed floor under frozen DINOv2 L4.
