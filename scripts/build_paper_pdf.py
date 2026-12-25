"""Render publication-grade v4.0.0 PDF paper (v1-v22G, 48 versions) via headless Chrome."""

import base64
import subprocess
from pathlib import Path


def img_to_data_uri(path: str) -> str:
    data = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def main():
    fig1_uri = img_to_data_uri("results/master_paper_figure.png")
    fig2_uri = img_to_data_uri("results_v22b/local_v22b_ego_masks.png")
    fig3_uri = img_to_data_uri("results_v22e/local_v22e_dashboard.png")
    fig4_uri = img_to_data_uri("results_v19/colab_v19_dashboard.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Distractor-Immune Visual JEPA World Models (v1–v22G, Release v4.0.0)</title>
<style>
  @page {{
    size: letter;
    margin: 0.36in 0.50in 0.36in 0.50in;
  }}
  body {{
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    color: #111827;
    font-size: 8.5pt;
    line-height: 1.32;
    margin: 0;
  }}
  header {{
    text-align: center;
    border-bottom: 1.8px solid #0f172a;
    padding-bottom: 7px;
    margin-bottom: 9px;
  }}
  h1 {{
    font-size: 14.8pt;
    line-height: 1.20;
    margin: 0 0 5px 0;
    color: #0f172a;
  }}
  .meta {{
    font-size: 8.3pt;
    color: #374151;
    line-height: 1.36;
  }}
  .meta code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 7.7pt;
    color: #1d4ed8;
  }}
  .abstract {{
    background: #f8fafc;
    border-left: 3.5px solid #0f766e;
    padding: 6px 10px;
    margin: 6px 0 7px 0;
    font-size: 8.05pt;
    line-height: 1.27;
    break-inside: avoid;
  }}
  .abstract strong.title {{
    display: block;
    font-size: 8.6pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #0f766e;
    margin-bottom: 3px;
  }}
  .two-col {{
    display: flex;
    gap: 10px;
    margin: 7px 0 9px 0;
    break-inside: avoid;
  }}
  .box-good {{
    flex: 1;
    background: #ecfdf5;
    border: 1px solid #6ee7b7;
    border-left: 3.5px solid #059669;
    padding: 5.5px 8.5px;
    border-radius: 3px;
    font-size: 7.35pt;
  }}
  .box-bad {{
    flex: 1;
    background: #fef2f2;
    border: 1px solid #fca5a5;
    border-left: 3.5px solid #dc2626;
    padding: 5.5px 8.5px;
    border-radius: 3px;
    font-size: 7.35pt;
  }}
  .box-good h4 {{
    margin: 0 0 3px 0;
    color: #065f46;
    font-size: 8.0pt;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .box-bad h4 {{
    margin: 0 0 3px 0;
    color: #991b1b;
    font-size: 8.0pt;
    text-transform: uppercase;
    letter-spacing: 0.03em;
  }}
  .box-good ul, .box-bad ul {{
    margin: 0;
    padding-left: 13px;
  }}
  .box-good li, .box-bad li {{
    margin-bottom: 1.8px;
    line-height: 1.24;
  }}
  h2 {{
    font-size: 10.6pt;
    color: #0f172a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 2px;
    margin: 10px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 5px 0;
    text-align: justify;
  }}
  figure {{
    margin: 6px 0;
    text-align: center;
    break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 3px;
  }}
  figure.hero img {{
    max-height: 3.15in;
    width: auto;
  }}
  figure.mid img {{
    max-height: 2.60in;
    width: auto;
  }}
  figure.tall img {{
    max-height: 4.10in;
    width: auto;
  }}
  figcaption {{
    font-size: 7.75pt;
    color: #334155;
    text-align: justify;
    margin-top: 3px;
    line-height: 1.28;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 5px 0 8px 0;
    font-size: 7.5pt;
    break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 3.5px 5px;
  }}
  td {{
    padding: 3px 5px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
  }}
  tr.good {{ background: #ecfdf5; }}
  tr.bad {{ background: #fef2f2; }}
  .num {{ text-align: right; white-space: nowrap; }}
  .page-break {{ page-break-before: always; }}
  .concl {{
    background: #f8fafc;
    border-left: 3.5px solid #1e293b;
    padding: 7px 11px;
    margin-top: 7px;
    break-inside: avoid;
  }}
  .footer-note {{
    margin-top: 8px;
    padding-top: 5px;
    border-top: 1px solid #cbd5e1;
    font-size: 7.4pt;
    color: #475569;
  }}
</style>
</head>
<body>

<header>
  <h1>Distractor-Immune Visual JEPA World Models:<br>From Collapse to Moving-Camera 3D Control (v1–v22G)</h1>
  <div class="meta">
    <strong>Zatam</strong> (<code>zatamite</code>) &middot; Independent Research &middot; Release <strong>v4.0.0</strong> &middot; December 25, 2026<br>
    Zenodo DOI: <code>https://doi.org/10.5281/zenodo.25582815</code> &middot; GitHub: <code>https://github.com/zatamite/jepa-anticollapse-research</code>
  </div>
</header>

<div class="abstract">
  <strong class="title">Abstract (Plain English)</strong>
  Teaching a robot to act from camera video sounds easy until the real world shows up: moving shadows, people walking behind the desk, look-alike decoy objects, and a camera bolted to a moving arm. Most visual &ldquo;world models&rdquo; either blur out fine details, get hypnotized by moving backgrounds, or freeze the moment the camera shifts. Across <strong>48 sequential, falsification-first experiments (v1–v22G)</strong> backed by <strong>22 multi-core CPU theory and hardware audits</strong>, we kept only ideas that beat fair head-to-head baselines and openly pruned dead ends. Our self-discovering motor mask learns <em>which pixels obey the robot's own motors</em> without human labels—reaching <strong>84.4%</strong> on hard synthetic Push-T flips (<em>p</em>=0.034), <strong>48.8%</strong> on real panning photos with two spinning orange decoys, and <strong>78.0%</strong> (<strong>77.0%</strong> with a 2.3&times; smaller 2.04M looped brain) on 50 unseen real-photo 3D <code>reacher-hard</code> goals. On moving cameras—our hardest wall—swapping global ViT attention (<code>DINOv2 L4</code>, 0.378 bleed) for a strictly-local mid-deep CNN (<code>ResNet-50 Stage 3</code>, 0.034 bleed, 11&times; cleaner), pairing peak-overlap goal matching with exact 1.00&times; neural odometry (2.35 px drift), and gating out bad seeds pushed <strong>zero-oracle self-supervised 3D control from 8.3% frozen to 63.8% (s0) and 70.7% (s1, 7.3 cm)</strong>. We also map exact limits: 1-step masks hide rare-contact passive spinners (<code>finger-turn_hard</code>) and short-horizon planners stall on multi-swing <code>cartpole-swingup</code>.
</div>

<figure class="hero">
  <img src="{fig1_uri}" alt="v4.0.0 Color-Coded Visual Scorecard">
  <figcaption><strong>Figure 1: Release v4.0.0 Color-Coded Visual Scorecard (v1–v22G, 48 Versions).</strong> Emerald/green bars denote kept, verified winners; coral/red bars denote pruned dead ends or honest scope limits; slate bars mark baselines; dark teal marks oracle ceilings. Across <em>m</em>=28 exact-<em>p</em> paired tests (Mac #22), 14/28 survive BH-FDR <em>q</em>&lt;0.05 and 7/28 survive Holm–Bonferroni FWER <em>p</em>&lt;0.05.</figcaption>
</figure>

<div class="two-col">
  <div class="box-good">
    <h4>&#10004; What We Kept &amp; Leveraged (And Why)</h4>
    <ul>
      <li><strong>No-Pool 16D Adapters (<code>v9B-2</code>):</strong> Removing one 2&times;2 average-pool cut background drift <strong>6.1&times;</strong> (0.465&rarr;0.076) because pooling smeared moving textures globally.</li>
      <li><strong>Motor Mask M(F) + w<sub>floor</sub>=1.0 (<code>v12–19</code>):</strong> Wiggling motors lights up controllable parts (<strong>+42.2 pts</strong> 3D reacher, <strong>24&times;</strong> decoy rejection) while keeping empty goal spots calibrated.</li>
      <li><strong>Weight-Tied Looping (<code>v17B–D, v19</code>):</strong> Reusing 2 layers 3–4&times; shrinks parameters <strong>2.3–2.6&times;</strong> (2.04M) while nearly matching 6L (<strong>77.0% vs 78.0%</strong> on Reacher-50).</li>
      <li><strong>Adaptive Ensemble (<code>v17H</code>):</strong> Synthetic Push-T record <strong>84.4% / 13.0&deg;</strong> (Ep 6: 169&deg;&rarr;16&deg;, <em>p</em>=0.034). Long H=12 far away handles detours; cautious H=8 up close prevents overshoot.</li>
      <li><strong>ResNet-50 Stage 3 (<code>v22B</code>):</strong> Mid-deep local CNN cut moving-cam bleed <strong>11&times;</strong> (0.378&rarr;0.034, <em>p</em>=0.0004)—semantic enough to ignore edges, local enough for zero ripple bleed.</li>
      <li><strong>Peak-Overlap + 1.00&times; u<sub>&phi;</sub> (<code>v22D–F</code>):</strong> Stopped border-freeze and cut odom drift <strong>6.0&times;</strong> (0.50p&rarr;0.084p), hitting <strong>63.8% (s0) / 70.7% (s1)</strong> with zero oracle.</li>
      <li><strong>Unsupervised Seed Gate (<code>v22G</code>):</strong> Rejecting any seed with bleed &gt;0.15 before MPPI caught diverged <code>seed 2</code> and rescued <strong>+16.0 pts (<em>p</em>=0.0032)</strong>.</li>
    </ul>
  </div>
  <div class="box-bad">
    <h4>&#10008; What We Pruned (Dead Ends &amp; Why)</h4>
    <ul>
      <li><strong>DINOv2 Layer 12 (<code>v15&rarr;15B</code>):</strong> Deep global attention mixes background photo identity into robot tokens.</li>
      <li><strong>Equal L6+L4 Mixing (<code>v20E</code>, &minus;34.9 pts, <em>p</em>=0.0074):</strong> L4's 13–17&times; louder texture spikes veto L6's rotation plans; Mac #18 proved no fusion beats pure L6<sub>ens3</sub>.</li>
      <li><strong>Adaptive H on Real Photos (<code>v20F</code> &minus;22.5, <code>v20G</code> &minus;14.4 pts):</strong> Rotated-in-place blocks look &ldquo;close&rdquo; to centroid distance, dropping H=12&rarr;8 too early.</li>
      <li><strong>P=28 Phase-Locking (<code>v22A</code>, 20.3%):</strong> Cut static shift error 48–99% yet left bleed stuck at 0.399—proving ViT attention, not aliasing, was the wall.</li>
      <li><strong>ConvNeXt-Tiny S2 (<code>v22C</code>, &minus;38.8 pts, <em>p</em>&lt;0.0001):</strong> Too shallow—locked onto cassette text &amp; photo edges (0.888 bleed) once the camera moved.</li>
      <li><strong>Pixel Phase-Corr Under BG Pan (<code>v22E</code>, 2.23p):</strong> Tracks the moving <em>background</em>, not the camera—26.6&times; worse than learned 1.00&times; u<sub>&phi;</sub>(a).</li>
      <li><strong>Dense OOB Penalty (<code>v21E</code>) &amp; Unconditional Braking (<code>v18B</code>):</strong> Froze the arm at 0.45p or stalled early at t=4 (&minus;11.1 pts).</li>
      <li><strong>1-Step M<sub>1</sub>(F) Limits (<code>v19</code>):</strong> Blind to rare-contact passive spinners (<code>finger</code> &minus;13.9 pts vs raw) and multi-swing <code>cartpole</code> (0% swing-up).</li>
    </ul>
  </div>
</div>

<div class="page-break"></div>

<h2>1. Moving-Camera Breakthrough: Goldilocks Backbone Law &amp; Exact 1.00&times; Odometry (v21E–v22G)</h2>
<p>All moving-camera ablations ran on the exact paired 20-goal <code>25.00 cm</code> <code>dm_control</code> <code>reacher-hard</code> suite (<code>RSZ=560</code>, <code>PAD=224</code>, <code>gain=12px</code>, independent panning real photos). Figure 2 shows the pitch-black background isolation achieved simply by replacing ViT global self-attention with strictly-local <code>ResNet-50 Stage 3</code>—no phase-locking or label supervision required. Figure 3 plots the isolated step-by-step lift from removing dense OOB penalties (Mac #19) and fixing a stale 1.20&times; odometry multiplier inherited from DINOv2 (cutting drift 6.0&times; to <strong>0.084 patches = 2.35 px</strong>).</p>

<figure class="mid">
  <img src="{fig2_uri}" alt="v22B ResNet-50 Stage 3 Mask Isolation">
  <figcaption><strong>Figure 2: Strictly-Local CNN Mask Isolation on Moving Cameras (<code>v22B</code>, Zero Phase-Locking).</strong> Residual-factorized <code>M<sub>ego_res</sub></code> on frozen <code>ResNet-50 Stage 3</code> drops <code>bg_to_ctrl_far12</code> <strong>11&times;</strong> (0.3775 &rarr; <strong>0.0344</strong>), painting the moving real-photo background nearly pitch-black while locking tightly onto the articulated arm.</figcaption>
</figure>

<figure class="mid">
  <img src="{fig3_uri}" alt="v22E Exact 1.00x Odometry and vcorr Progression">
  <figcaption><strong>Figure 3: Moving-Camera 3D Progression (<code>v21E&rarr;v22E</code>, Paired 25.00 cm Suite).</strong> Tip distance reduction climbs 21.6% &rarr; 38.9% &rarr; 45.5% &rarr; 52.2% &rarr; <strong>63.8%</strong> (<em>p</em>=0.0010 vs v21E; statistically indistinguishable from oracle at <em>p</em>=0.1846) while joint error drops 76.0&deg; &rarr; <strong>31.0&deg;</strong> (<em>p</em>=0.0002). Right panel shows independent background pan breaking pixel phase-correlation (<code>2.233p</code> vs neural <code>0.084p</code>).</figcaption>
</figure>

<table>
  <thead>
    <tr>
      <th>Controller (25.00 cm Suite)</th><th>Backbone</th><th class="num">Bleed <code>far12</code></th><th class="num">Tip Red %</th><th class="num">Final cm</th><th class="num">Joint Err</th><th class="num">Odom (p)</th><th>Paired Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr class="bad"><td><code>v21E ego_comp</code> (dense oob)</td><td>DINOv2 L4</td><td class="num">0.3775</td><td class="num">8.35%</td><td class="num">22.91</td><td class="num">59.04&deg;</td><td class="num">0.083</td><td>Frozen (disp 0.45p)</td></tr>
    <tr><td><code>v21E unaligned</code> (baseline)</td><td>DINOv2 L4</td><td class="num">0.3775</td><td class="num">21.62%</td><td class="num">19.59</td><td class="num">76.02&deg;</td><td class="num">&mdash;</td><td>Reference baseline</td></tr>
    <tr class="bad"><td><code>v22A P=28 oracle-lock</code></td><td>DINOv2 L4</td><td class="num">0.3987</td><td class="num">20.31%</td><td class="num">19.92</td><td class="num">77.06&deg;</td><td class="num">&mdash;</td><td>Pruned (&minus;2.55 pts)</td></tr>
    <tr class="bad"><td><code>v22C ConvNeXt S2 ego_comp</code></td><td>ConvNeXt S2</td><td class="num">0.8881</td><td class="num">&minus;1.23%</td><td class="num">25.30</td><td class="num">64.54&deg;</td><td class="num">0.057</td><td>Pruned (&minus;38.8 pts, <em>p</em>&lt;0.0001)</td></tr>
    <tr><td><code>v22B ResNet-50 unaligned</code></td><td>ResNet-50 S3</td><td class="num">0.0344</td><td class="num">38.85%</td><td class="num">15.28</td><td class="num">58.46&deg;</td><td class="num">0.498</td><td>+14.2 pts vs v21E</td></tr>
    <tr><td><code>v22D rev_zero_oob (1.20&times;)</code></td><td>ResNet-50 S3</td><td class="num">0.0344</td><td class="num">52.19%</td><td class="num">11.95</td><td class="num">36.17&deg;</td><td class="num">0.385</td><td>+33.8 pts, <em>p</em>=0.0002 jnt</td></tr>
    <tr class="good"><td><strong><code>v22E fwd_overlap s0 (1.00&times;)</code></strong></td><td><strong>ResNet-50 S3</strong></td><td class="num"><strong>0.0342</strong></td><td class="num"><strong>63.83%</strong></td><td class="num"><strong>9.04</strong></td><td class="num"><strong>31.01&deg;</strong></td><td class="num"><strong>0.084</strong></td><td><strong>+43.2 pts (<em>p</em>=0.0010)</strong></td></tr>
    <tr class="bad"><td><code>v22E fwd_overlap vcorr</code></td><td>ResNet-50 S3</td><td class="num">0.0342</td><td class="num">54.22%</td><td class="num">11.44</td><td class="num">42.10&deg;</td><td class="num">2.233</td><td>BG pan broke vcorr</td></tr>
    <tr class="good"><td><strong><code>v22F ResNet-50 s1 (1.00&times;)</code></strong></td><td><strong>ResNet-50 S3</strong></td><td class="num"><strong>0.0349</strong></td><td class="num"><strong>70.74%</strong></td><td class="num"><strong>7.31</strong></td><td class="num"><strong>28.38&deg;</strong></td><td class="num"><strong>0.103</strong></td><td><strong>Best single run!</strong></td></tr>
    <tr class="bad"><td><code>v22F s2</code> / polluted <code>ens3</code></td><td>ResNet-50 S3</td><td class="num">0.4694</td><td class="num">19.5 / 49.6%</td><td class="num">20.1 / 12.6</td><td class="num">81.9 / 48.6&deg;</td><td class="num">0.409 / 0.112</td><td>Auto-rejected (&gt;0.15)</td></tr>
    <tr class="good"><td><strong><code>v22G gated ens2 (s0+s1)</code></strong></td><td><strong>ResNet-50 S3</strong></td><td class="num"><strong>&le;0.035</strong></td><td class="num"><strong>63.13%</strong></td><td class="num"><strong>9.21</strong></td><td class="num"><strong>38.28&deg;</strong></td><td class="num"><strong>0.096</strong></td><td><strong>+16.0 vs ens3 (<em>p</em>=0.0032)</strong></td></tr>
    <tr><td><code>v22D fwd_overlap oracle</code></td><td>ResNet-50 S3</td><td class="num">0.0344</td><td class="num">74.55%</td><td class="num">6.36</td><td class="num">24.09&deg;</td><td class="num">0.000</td><td>Ceiling (<em>p</em>=0.18 vs s0)</td></tr>
  </tbody>
</table>

<div class="page-break"></div>

<h2>2. Multi-Domain 3D MuJoCo Transfer &amp; Honest Scope Limits (v19, 3 Seeds Each)</h2>
<p>To test generality beyond 2D pushing and <code>reacher-hard</code>, Colab L4 ran our exact <code>v18</code> recipe across three distinct 3D <code>dm_control</code> domains over unseen panning real photos (3 seeds each, zero goal-dot leakage).</p>

<figure class="tall">
  <img src="{fig4_uri}" alt="v19 3-Domain MuJoCo Dashboard">
  <figcaption><strong>Figure 4: Multi-Domain 3D MuJoCo Suite (<code>v19</code>, Colab L4, 3 Seeds).</strong> <em>Bottom row (WIN):</em> On 50 unseen real-photo <code>reacher-hard</code> goals, <code>cf_6L</code> hits <strong>77.96%</strong> (+42.2 pts over raw) and 2.3&times; smaller looped <code>2L&times;3</code> hits <strong>76.97%</strong> (2.52 cm min). <em>Top row (LIMIT):</em> 1-step <code>M<sub>1</sub>(F)</code> leaves the rare-contact spinning cylinder darker than background (0.006–0.008), hurting control vs raw (48.9% &rarr; 35.0–38.5%). <em>Middle row (LIMIT):</em> Despite 0.908 pole R&sup2; and 0.063 BG ratio, short-horizon MPPI hits 0% swing-up on <code>cartpole-swingup</code>.</figcaption>
</figure>

<h2>3. Push-T Real Panning Photos + Decoys (v20–v20G) &amp; Hardware/Rigor Audits (Mac #1–#22)</h2>
<table>
  <thead>
    <tr>
      <th>Suite / Audit</th><th>Key Tested Config</th><th class="num">Primary Metric</th><th class="num">Baseline</th><th>Statistical / Practical Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr class="good"><td><code>v17H</code> Push-T <code>rot_30</code></td><td><code>obs_cent40_nRisk05&rarr;H8b05</code></td><td class="num"><strong>84.37% / 13.04&deg;</strong></td><td class="num">73.20% / 22.37&deg;</td><td><strong>Record</strong> (Ep 6: 16&deg;, <em>p</em>=0.0336)</td></tr>
    <tr class="good"><td><code>v20D</code> Real Video <code>rot_30</code></td><td><code>L6_ens3_b00_H12</code></td><td class="num"><strong>48.79% / 43.47&deg;</strong></td><td class="num">41.19% / 49.92&deg;</td><td><strong>Gate U3 PASS</strong> (std<sub>15</sub> 75.36%)</td></tr>
    <tr class="bad"><td><code>v20E</code> Real Video <code>rot_30</code></td><td><code>cross_L6_L4</code> (50/50)</td><td class="num">13.88% / 73.10&deg;</td><td class="num">48.79% / 43.47&deg;</td><td>Pruned (<em>p</em>=0.0074; L4 spikes veto)</td></tr>
    <tr class="bad"><td><code>v20F</code> Real Video <code>rot_30</code></td><td><code>L6_ens3_obs_cent40</code></td><td class="num">26.29% / 62.57&deg;</td><td class="num">48.79% / 43.47&deg;</td><td>Pruned rot (std<sub>15</sub> record <strong>79.59%</strong>)</td></tr>
    <tr class="bad"><td><code>v20G</code> Real Video <code>rot_30</code></td><td><code>cent40_OR_iou50_b00</code></td><td class="num">34.44% / 55.66&deg;</td><td class="num">48.79% / 43.47&deg;</td><td>Keep fixed <code>L6_ens3_b00_H12</code></td></tr>
    <tr class="good"><td>Mac #17 Hardware Stress</td><td><code>v17H + causal lat_comp</code> (d=3)</td><td class="num"><strong>14.92&deg; (0% &ge;60&deg;)</strong></td><td class="num">24.13&deg; (6% &ge;60&deg;)</td><td><strong>&minus;9.20&deg; recovered</strong> (RoArm-M3-Pro)</td></tr>
    <tr class="good"><td>Mac #20 Cartpole Cure</td><td><code>M<sub>H</sub>(F)</code>, H=25, k=2 (2.0s)</td><td class="num"><strong>96.4% swing-up</strong></td><td class="num">0.0% (M<sub>1</sub>)</td><td>Exact phase transition T*=1.20s</td></tr>
    <tr class="bad"><td>Mac #22 Finger Cure</td><td><code>M<sub>H12</sub></code> / <code>goal_diff</code></td><td class="num">32.3% / 32.5%</td><td class="num">37.0% (raw)</td><td>Open limit (goal_diff 3.2&times; leak)</td></tr>
    <tr class="good"><td>Mac #22 Rigor (m=28)</td><td>BH-FDR / Holm–Bonferroni</td><td class="num"><strong>14/28 / 7/28</strong></td><td class="num">19/28 raw &lt;0.05</td><td>Core sub-family 7/22 Holm FWER</td></tr>
  </tbody>
</table>

<div class="concl">
  <strong>Conclusions (Plain English):</strong> Across 48 experiments, three practical truths stand out. First, <em>&ldquo;wiggle your motors and see what moves&rdquo;</em> cleanly solves distractor-proof vision without human labels on both 2D pushing and 3D arms. Second, <em>picking the right eyes matters more than clever math</em>: swapping global ViT attention for a mid-deep local CNN (<code>ResNet-50 Stage 3</code>), keeping peak-only goal overlap, using exact <code>1.00&times;</code> action-conditioned odometry, and gating out diverged seeds transformed a frozen 8.3% moving-camera failure into <strong>63.8%–70.7% zero-oracle 3D reaching</strong>. Third, killing dead ends fast saved us from shipping brittle hacks—and cleanly scoped where a compact <code>2.04M</code> world model is ready today: <strong>a fixed-camera desktop robot arm (e.g., Waveshare RoArm-M3-Pro) running behind real clutter with causal latency compensation</strong>, while free-roaming household navigation and rare-contact passive objects wait for multi-step/contact-enriched perception.
</div>

<div class="footer-note">
  <strong>Reproducibility (Release v4.0.0):</strong> All Colab notebooks, local RTX 5070 Ti scripts, raw CSVs (<code>results/</code>–<code>results_v22g/</code>), 48-version lab log (<code>results/JEPA_MASTER_LAB_LOG.md</code>), and prior PDFs (<code>v1</code>–<code>v3</code>) are archived under MIT License at <code>https://github.com/zatamite/jepa-anticollapse-research</code> (Zenodo DOI: <code>10.5281/zenodo.25582815</code>).
</div>
</body>
</html>
"""
    Path("paper").mkdir(parents=True, exist_ok=True)
    html_path = Path("paper/paper_build_v4.html").resolve()
    pdf_path = Path("paper/JEPA_Distractor_WorldModels_v4.pdf").resolve()
    html_path.write_text(html, encoding="utf-8")

    chrome = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
    cmd = [
        chrome,
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_path}",
        html_path.as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(f"Chrome PDF export failed ({res.returncode}): {res.stderr}")
    print(f"Rendered v4.0.0 PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
