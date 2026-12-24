"""Render a clean, publication-grade v2.0.0 PDF paper (v1-v16) via headless Chrome."""

import base64
import subprocess
from pathlib import Path


def img_to_data_uri(path: str) -> str:
    data = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def main():
    fig1_uri = img_to_data_uri("results/master_paper_figure.png")
    fig2_uri = img_to_data_uri("results_v15b/colab_v15b_decoy_masks.png")
    fig3_uri = img_to_data_uri("results_v16/colab_v16_reorientation_strips.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>From Collapse to Contact Torque and Closed-Loop Reorientation (v1–v16, Release v2.0.0)</title>
<style>
  @page {{
    size: letter;
    margin: 0.50in 0.66in 0.52in 0.66in;
  }}
  body {{
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    color: #111827;
    font-size: 9.2pt;
    line-height: 1.38;
    margin: 0;
  }}
  header {{
    text-align: center;
    border-bottom: 1.5px solid #1f2937;
    padding-bottom: 10px;
    margin-bottom: 12px;
  }}
  h1 {{
    font-size: 15.2pt;
    line-height: 1.22;
    margin: 0 0 7px 0;
    color: #0f172a;
  }}
  .meta {{
    font-size: 8.9pt;
    color: #374151;
    line-height: 1.4;
  }}
  .meta code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.3pt;
    color: #1d4ed8;
    background: transparent;
    padding: 0;
  }}
  .abstract {{
    background: #f8fafc;
    border-left: 3px solid #264653;
    padding: 9px 13px;
    margin: 10px 0 13px 0;
    font-size: 8.95pt;
  }}
  .abstract strong.title {{
    display: block;
    font-size: 9.3pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #264653;
    margin-bottom: 4px;
  }}
  h2 {{
    font-size: 11.4pt;
    color: #0f172a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 2.5px;
    margin: 13px 0 7px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.9pt;
    color: #1e3a5f;
    margin: 9px 0 4px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 6px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 3px 0 8px 0;
    padding-left: 19px;
  }}
  li {{
    margin-bottom: 3px;
    text-align: justify;
  }}
  .eq {{
    text-align: center;
    font-family: "Cambria Math", "Georgia", serif;
    font-size: 9.9pt;
    background: #f8fafc;
    padding: 6px 10px;
    margin: 7px 0;
    border-radius: 4px;
    break-inside: avoid;
  }}
  figure {{
    margin: 10px 0;
    text-align: center;
    break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 3px;
  }}
  figure.tall img {{
    max-height: 2.65in;
    width: auto;
  }}
  figcaption {{
    font-size: 8.2pt;
    color: #334155;
    text-align: justify;
    margin-top: 4px;
    line-height: 1.33;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 11px 0;
    font-size: 8.0pt;
    break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4.5px 5.5px;
    border-bottom: 1.5px solid #0f172a;
  }}
  th code {{
    background: transparent;
    color: #e2e8f0;
    padding: 0;
  }}
  td {{
    padding: 3.8px 5.5px;
    border-bottom: 1px solid #e2e8f0;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{
    background: #f8fafc;
  }}
  tr.highlight td {{
    background: #ecfdf5;
    font-weight: 600;
  }}
  .num {{
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.1pt;
    background: #f1f5f9;
    padding: 0.5px 2.8px;
    border-radius: 2px;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .footer-note {{
    margin-top: 7px;
    padding-top: 5px;
    border-top: 1px solid #cbd5e1;
    font-size: 7.8pt;
    color: #475569;
  }}
</style>
</head>
<body>

<header>
  <h1>From Collapse to Contact Torque and Closed-Loop Reorientation: A Falsification-First Empirical Study of Action-Conditioned Visual JEPA World Models Under Distractors (v1–v16)</h1>
  <div class="meta">
    <strong>Zatam</strong> (<code>zatamite</code>) &middot; Independent Research &middot; December 23, 2026 &middot; <strong>Release v2.0.0</strong><br>
    DOI: <code>https://doi.org/10.5281/zenodo.25582815</code> &nbsp;|&nbsp; Code &amp; Raw 3-Seed CSVs: <code>https://github.com/zatamite/jepa-anticollapse-research</code>
  </div>
</header>

<div class="abstract">
  <strong class="title">Abstract</strong>
  Joint-Embedding Predictive Architectures (JEPAs) promise fast, pixel-free imagination for visual planning, yet struggle under realistic distractors with four failure modes: (1) representational collapse or noise inflation, (2) background-drift and real-video contamination, (3) erasure of low-area degrees of freedom such as rigid-body rotation, and (4) myopic planner failure on non-convex reorientation. Through <strong>20 sequential, pre-registered falsification experiments (<code>v1–v16</code>, 3 random seeds each)</strong> spanning vector physics, pixel point-mass control, contact-rich rigid-body pushing (<strong>PushT</strong> via <code>pymunk</code> under drifting waves, flickering neon clutter, <strong>unseen panning real <code>frgfm/imagenette</code> photos, and two spinning same-color orange decoy blocks</strong>), and a local RTX 5070 Ti live-webcam stress test, we isolate five core empirical findings:
  <strong>(1)</strong> In compact 16D adapters, deleting a single 2&times;2 global pooling branch (<code>PureSoftmaxAdapter</code> + <code>SIGReg</code> + <code>L<sub>idm</sub></code>) cuts background drift leak <strong>6.1&times;</strong> (<code>0.465 &rarr; 0.076</code> R&sup2;) and boosts point-mass CEM to <strong>75.7%</strong>.
  <strong>(2)</strong> We expose the <em>JEPA Lazy Dynamics Shortcut</em>: frozen <code>I-JEPA</code> (<code>5.63&deg;</code>) and <code>DINOv2</code> (<code>2.22&deg;–2.47&deg;</code>) resolve T-block rotation, yet every unsupervised 16D bottleneck erases it (<code>~80&deg;</code>).
  <strong>(3)</strong> Dropping the 16D bottleneck for a 6-layer <code>AdaLN-ViT</code> over frozen <code>DINOv2</code> patches and probing zero-supervision <em>Counterfactual Action-Controllability</em> <code>M(F) = Var<sub>a</sub>[P<sub>spatial</sub>(F, a)]</code> segments controllable objects automatically; self-bootstrapped <code>CF-Train</code> (<code>w = 1 + 12 &middot; sg(M<sub>union</sub>)</code>) at 24&times;24 shatters open-loop spin error to <strong>5.21&deg;</strong> at <em>h</em>=5 (<strong>96.5%</strong> &Delta;&theta; corr) and <strong>13.41&deg;</strong> at <em>h</em>=10 (<strong>90.1%</strong> R&sup2;), while 8-epoch mask caching cuts overhead to <strong>1.294&times;</strong> (<code>v15B</code>) / <strong>2.84&times;</strong> faster (<code>v16</code>).
  <strong>(4)</strong> Under unseen panning real photos + two spinning same-color orange decoys (<code>v15B</code>), 2-frame velocity context <code>(F<sub>t-1</sub>, F<sub>t</sub>)</code> + intermediate <code>DINOv2</code> Layer 6 + <code>PCA-128</code> achieves <strong>0.0416 decoy-to-controllable ratio (24&times; suppression; 67&times; on real photos)</strong> and beats standard DINO-WM by <strong>+23.60 percentage points</strong> in CEM (<strong>58.05% vs 34.45%</strong>, 3/3 pass), while exposing <em>DINOv2 Layer-12 global context bleed</em> and <em>background-floor starvation</em> (<code>w<sub>floor</sub>=0.15</code>).
  <strong>(5)</strong> Holding the frozen 5.5&deg; world model fixed (<code>v16</code>), replacing greedy <em>H</em>=6 CEM with <strong><em>H</em>=12 Terminal-Weighted Correlated MPPI</strong> (zero cost on steps 1–6 + orbital arcs) passes <strong>3/3 seeds</strong> on <code>rotation_stress_10</code> (<strong>57.10%</strong> orientation reduction, <strong>34.64&deg;</strong> final error, <strong>+36.2 pts / -29.2&deg;</strong> vs greedy CEM), while <code>imagination_policy_mppi</code> sets a new <code>standard_15</code> record (<strong>88.73%</strong> dist red., <strong>30.43&deg;</strong> ori).
</div>

<h2>1. Methodology &amp; Hard Anti-Cheating Rules</h2>
<p>Every experiment across <code>v1–v16</code> enforced five pre-registered rules: (1) <strong>Frozen-encoder probing only</strong> on held-out episodes; (2) <strong>variance-normalized Rollout NMSE</strong> and decoded open-loop physical state R&sup2;; (3) explicit <strong><code>static_copy_baseline</code></strong> anti-cheating floor on PushT rotation (<code>25.9&deg;–27.2&deg;</code> at <em>h</em>=5, <code>46.2&deg;–47.8&deg;</code> at <em>h</em>=10); (4) <strong>intentionally mismatched goal clutter or unseen real photos + spinning decoys</strong> during every closed-loop planning run; and (5) <strong>3-seed reporting</strong> with candid failure logging (zero goalpost moving).</p>

<h2>2. Complete 20-Experiment Falsification Ledger (v1–v16)</h2>
<table>
  <thead>
    <tr>
      <th style="width:7%;">Ver.</th>
      <th style="width:18%;">Domain / Backbone</th>
      <th style="width:26%;">Hypothesis Tested</th>
      <th style="width:37%;">Key 3-Seed Outcome</th>
      <th style="width:12%;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>v1–v3</strong></td><td>32D Vector</td><td><code>cjrpt</code>, <code>rank_floor</code>, factored <code>[z<sub>ctrl</sub>,z<sub>bg</sub>]</code></td><td>Jacobian hinge gaming; <code>sub_jepa_idm</code> <code>0.902</code> drift; <code>factored_ortho</code> 0/3 (1-step trap).</td><td>Falsified</td></tr>
    <tr><td><strong>v4–v6</strong></td><td>Vector &rarr; Pixels</td><td>16D bottlenecks; scratch ViT; mean-pool <code>I-JEPA</code></td><td>Detached unroll fixed vector impulse (-40%); scratch ViT &amp; mean-pool collapsed (-0.27).</td><td>Mixed</td></tr>
    <tr><td><strong>v7–v9A</strong></td><td>Pixels + <code>I-JEPA 16&times;16</code></td><td>Spatial grid + <code>Spatial-Softmax</code> + <code>SIGReg</code> + CEM</td><td><code>sigreg_1step</code> <strong>3/3 pass</strong> (State 0.905, h=10 R&sup2; 0.836); <strong>75.7%</strong> CEM vs 36.5% <code>sub_jepa</code>.</td><td><strong>3/3 PASS</strong></td></tr>
    <tr class="highlight"><td><strong>v9B–9B2</strong></td><td>Contact PushT</td><td>Zero-retuning PushT + delete 2&times;2 <code>pool_conv</code></td><td><strong>Drift Solved:</strong> <code>PureSoftmaxAdapter</code> cut drift <strong>6.1&times; (0.465 &rarr; 0.076)</strong>, 0% clutter, 68.4% CEM.</td><td><strong>Breakthrough</strong></td></tr>
    <tr><td><strong>v9C</strong></td><td>Live Webcam (5070Ti)</td><td>Passive non-causal flicker &amp; occlusion stress</td><td><strong>~125 FPS</strong> ViT-H/14, <strong>2.69&times; Motion/Flicker SNR</strong>; action-free 180 frames collapsed (RankMe 2.91).</td><td>Boundary</td></tr>
    <tr><td><strong>v10–v11</strong></td><td>PushT (<code>I-JEPA</code>/<code>DINOv2</code>)</td><td>Oracle audit + raw / 5&times;5 high-pass decoders</td><td><strong>Lazy Dynamics Shortcut:</strong> frozen <code>DINOv2</code> sees 2.2&deg; rot; 16D erases it; decoders 0/3 (drift 8&times;).</td><td>Key Diag.</td></tr>
    <tr><td><strong>v12–v13</strong></td><td>PushT Spatial WM</td><td>Drop 16D + <strong>CF Mask <code>M(F)</code></strong> + 600ep <code>AdaLN-ViT</code></td><td><code>M(F)</code> <strong>85% focus</strong>; <code>CF-Masked CEM</code> <strong>79.4% &rarr; 82.3%</strong> (+22 pts vs DINO-WM); ori still lagged copy.</td><td><strong>Breakthrough</strong></td></tr>
    <tr class="highlight"><td><strong>v14</strong></td><td>PushT 1,200ep (A100)</td><td>6L <code>AdaLN-ViT</code> + <strong><code>CF-Train</code></strong> + <strong>24&times;24</strong></td><td><strong>9/9 PASS vs Static-Copy:</strong> <strong>5.21&deg;</strong> h=5 (<strong>96.5%</strong> &Delta;&theta; corr), <strong>13.41&deg;</strong> h=10, <strong>83.39%</strong> CEM.</td><td><strong>DECISIVE PASS</strong></td></tr>
    <tr><td><strong>v15</strong></td><td>Real Photos + Decoys</td><td>1-frame <code>DINOv2</code> L12 + 90 real photos + 2 decoys</td><td>Decoy gate passed (0.145), but rot (80.5&deg;) &amp; CEM (+5.9 pts) failed &rarr; diagnosed smear &amp; L12 bleed.</td><td>1/4 (Diag.)</td></tr>
    <tr class="highlight"><td><strong>v15B</strong></td><td>Real Photos + Decoys</td><td><strong>2-frame + L6 + <code>PCA-128</code> + 400 photos + cache</strong></td><td><strong>3/4 PASS:</strong> <strong>0.0416 decoy (24&times;)</strong>, <strong>1.294&times; speed</strong>, <strong>+23.60 pts CEM (58.1% vs 34.5%)</strong>; <code>18.1&deg;</code> h=5 rot.</td><td><strong>3/4 PASS</strong></td></tr>
    <tr class="highlight"><td><strong>v16</strong></td><td>PushT Planner Showdown</td><td>4 planners on frozen 5.5&deg; cached <code>CF-Train</code> WM</td><td><strong>3/3 PASS ALL:</strong> <strong><code>mppi_h12_terminal</code> 57.1% rot red. / 34.6&deg;</strong>; <strong>Policy+MPPI 88.73% Std-15 RECORD!</strong></td><td><strong>3/3 PASS ALL</strong></td></tr>
  </tbody>
</table>

<h2>3. Zero-Supervision Counterfactual Controllability &amp; Real-Video Decoys (<code>v12–v15B</code>)</h2>
<p>Removing the 16D bottleneck—training a 6-layer <code>AdaLN-ViT</code> directly on frozen <code>DINOv2</code> patch grids—preserves native 2.2&deg;–2.5&deg; rotation geometry. To isolate controllable objects without external segmenters (SAM) or labels, we compute the normalized <strong>Counterfactual Action-Controllability Mask</strong> across a fixed probe action set <em>A</em>:</p>
<div class="eq">
  <em>M</em>(<em>F</em>)<sub><em>h,w</em></sub> &nbsp;=&nbsp; Var<sub><em>a</em> &isin; <em>A</em></sub>[ <em>P</em><sub>spatial</sub>(<em>F</em>, <em>a</em>)<sub><em>h,w</em></sub> ] &nbsp;/&nbsp; max<sub><em>h',w'</em></sub> Var<sub><em>a</em> &isin; <em>A</em></sub>[ <em>P</em><sub>spatial</sub>(<em>F</em>, <em>a</em>)<sub><em>h',w'</em></sub> ] &nbsp;&isin;&nbsp; [0, 1]
</div>

<figure>
  <img src="{fig1_uri}" alt="Master Summary Figure v1-v16">
  <figcaption><strong>Figure 1: Six-Panel Empirical Summary Across 20 Experiments (<code>v1–v16</code>, 3-Seed Means).</strong> <strong>(A)</strong> 6.1&times; background drift elimination via global-pool deletion (<code>v9B-2</code>). <strong>(B)</strong> Standard-15 PushT visual planning climbing from <code>8.4%</code> (random) and <code>60.4%</code> (DINO-WM) to <code>88.7%</code> (<code>v16</code> Policy+MPPI). <strong>(C)</strong> Shattering open-loop rotation error down to <code>5.21&deg;</code> at <em>h</em>=5 (<code>v14</code>). <strong>(D)</strong> <code>v15B</code> unseen real panning photos + same-color spinning decoys (<code>+23.6 pts</code> over standard DINO-WM at <code>0.042</code> decoy leak, exposing the <code>w<sub>floor</sub>=0.15</code> starvation trap). <strong>(E)</strong> <code>v16</code> 4-way closed-loop rotation planner showdown (<code>mppi_h12_terminal</code> 3/3 pass: <code>57.1%</code> reduction / <code>34.6&deg;</code>). <strong>(F)</strong> Stage-0 DINOv2 global context bleed audit across Layers 2–12.</figcaption>
</figure>

<p>In <code>v15</code>, replacing synthetic waves with panning natural photos (<code>frgfm/imagenette 320px</code>) and <strong>two independently spinning, same-color orange decoy blocks</strong> broke 1-frame <code>DINOv2</code> Layer-12 dynamics (<code>80.5&deg;</code> MAE, <code>+5.9 pts</code> CEM). <code>v15B</code> solved both failure mechanisms with <strong>2-frame velocity context <code>(F<sub>t-1</sub>, F<sub>t</sub>)</code></strong>, <strong>intermediate <code>DINOv2</code> Layer 6 + <code>PCA-128</code></strong>, 400 train / 60 unseen val scenes, and 8-epoch mask caching:</p>

<figure>
  <img src="{fig2_uri}" alt="v15B Decoy Rejection Masks">
  <figcaption><strong>Figure 2: Zero-Supervision Same-Color Decoy Rejection Under Unseen Natural Photos (<code>v15B</code>).</strong> Top: held-out PushT frames over unseen panning <code>imagenette</code> photos with two spinning same-color orange decoy blocks (marked <code>X</code>). Bottom: <code>M(F)</code> locks tightly onto the controllable pusher and T-block while blacking out both identical-color spinning decoys (<code>0.0416</code> ratio, <strong>24&times; quieter</strong>) and real photos (<code>0.0149</code>, <strong>67&times; quieter</strong>).</figcaption>
</figure>

<table>
  <thead>
    <tr>
      <th>v15B Arm / Controller (Unseen Real Photos + 2 Spinning Orange Decoys, 3 Seeds)</th>
      <th class="num">Speed</th>
      <th class="num">BPos h=5</th>
      <th class="num">Rot MAE h=5</th>
      <th class="num">Rot MAE h=10</th>
      <th class="num">Decoy / Ctrl</th>
      <th class="num">BG / Ctrl</th>
      <th class="num">Adv. CEM %</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>std_dinowm_raw_patch</code> (Standard DINO-WM Baseline)</td><td class="num">1.00&times;</td><td class="num">0.9627</td><td class="num">25.50&deg;</td><td class="num">57.52&deg;</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">34.45%</td></tr>
    <tr class="highlight"><td><strong><code>vit24_l6_uniform + Test-Time M(F)</code> (3/3 PASS Gate 1 &amp; 4!)</strong></td><td class="num"><strong>1.00&times;</strong></td><td class="num">0.9627</td><td class="num">25.50&deg;</td><td class="num">57.52&deg;</td><td class="num"><strong>0.0416</strong></td><td class="num"><strong>0.0149</strong></td><td class="num"><strong>58.05% (+23.6)</strong></td></tr>
    <tr><td><code>vit24_l6_cf_train</code> (<code>w<sub>floor</sub>=0.15</code>, 8-ep cache) + <code>M(F)</code></td><td class="num"><strong>1.294&times;</strong></td><td class="num"><strong>0.9674</strong></td><td class="num"><strong>18.10&deg;</strong></td><td class="num"><strong>41.05&deg;</strong></td><td class="num">0.0759</td><td class="num">0.0205</td><td class="num">39.63% (+5.2)</td></tr>
  </tbody>
</table>

<p><strong>Two Hidden Mechanistic Laws Uncovered in <code>v15B</code>:</strong> First, Stage-0 cross-photo probing (Figure 1F) directly measured <em>DINOv2 Global Context Bleed</em>: identical T-block center patches drop from <code>0.776</code> cosine similarity (Layer 2) and <code>0.758</code> (Layer 4) down to <code>0.598</code> (Layer 10), proving deep ViT layers inject global background identity into foreground tokens. Second, <code>vit24_l6_cf_train</code> beat <code>static_copy_baseline</code> (<code>27.16&deg; / 46.21&deg;</code>) across all 10 horizons (<code>18.1&deg; / 41.1&deg;</code>; candid partial miss on <code>dth_corr_h5 = 0.555 &lt; 0.80</code>), yet lost <code>-18.4 pts</code> to uniform + <code>M(F)</code> in CEM because dropping the off-object loss floor from <code>1.0</code> to <code>0.15</code> starved empty goal-location patches of supervision (<em>Background-Floor Starvation</em>).</p>

<h2>4. Closed-Loop Non-Convex Reorientation Showdown (<code>v16</code>)</h2>
<p>Holding the off-object loss floor at <code>w<sub>floor</sub> = 1.0</code> with 8-epoch cached masks (<code>v16</code>) cut <code>CF-Train</code> wall-clock time by <strong>2.84&times;</strong> (<code>1,300s &rarr; 457.7s</code>/seed) while reproducing <code>v14</code>'s <strong>5.52&deg; Step-5 / 14.99&deg; Step-10</strong> rotation accuracy (<code>0.9466</code> &Delta;&theta; corr, <strong>3/3 Gate 0 PASS</strong>). Freezing the world model and comparing four zero-state-supervision planners across 3 seeds decisively closed Gap 2:</p>

<table>
  <thead>
    <tr>
      <th>v16 Controller (Identical Frozen 5.5&deg; World Model, Pure Visual <code>M(F)</code> Cost, 3 Seeds)</th>
      <th class="num">Rot Red % (&ge;40)</th>
      <th class="num">Rot Final (&le;45&deg;)</th>
      <th class="num">Rot Dist %</th>
      <th class="num">Std-15 Dist % (&ge;75)</th>
      <th class="num">Std-15 Ori</th>
      <th class="num">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>cem_h6_greedy</code> (<code>v14</code> Baseline: <em>H</em>=6, greedy per-step cost)</td><td class="num">20.90%</td><td class="num">63.86&deg;</td><td class="num">67.72%</td><td class="num">83.04%</td><td class="num">53.87&deg;</td><td class="num">0/3 FAIL</td></tr>
    <tr class="highlight"><td><strong><code>mppi_h12_terminal</code> (<em>H</em>=12, 0 cost <em>h</em>=1..6, AR(1) + orbital arcs)</strong></td><td class="num"><strong>57.10%</strong></td><td class="num"><strong>34.64&deg;</strong></td><td class="num"><strong>82.96%</strong></td><td class="num"><strong>83.20%</strong></td><td class="num">38.65&deg;</td><td class="num"><strong>3/3 PASS!</strong></td></tr>
    <tr><td><code>imagination_policy_only</code> (Zero search, <em>H</em>=8 imagined training, 30&times; faster)</td><td class="num">42.16%</td><td class="num">46.69&deg;</td><td class="num">24.96%</td><td class="num">71.23%</td><td class="num">50.19&deg;</td><td class="num">Diag.</td></tr>
    <tr class="highlight"><td><strong><code>imagination_policy_mppi</code> (Imagination Policy Warm-Start + <em>H</em>=12 MPPI)</strong></td><td class="num">44.08%</td><td class="num">45.15&deg;</td><td class="num">77.82%</td><td class="num"><strong>88.73%</strong></td><td class="num"><strong>30.43&deg;</strong></td><td class="num"><strong>Std Record</strong></td></tr>
  </tbody>
</table>

<figure class="tall">
  <img src="{fig3_uri}" alt="v16 Visual Reorientation Frame Strips">
  <figcaption><strong>Figure 3: Visual Proof of Closed-Loop Non-Convex Reorientation (<code>v16</code>, Rotation-Stress Tasks 0 &amp; 1, Seed 0, Mismatched Clutter).</strong> Top row of each task: greedy <em>H</em>=6 CEM stalls at <code>71&deg;</code> on Task 0 and rotates Task 1 the wrong way to <code>91&deg;</code>. Middle &amp; bottom rows: <code>mppi_h12_terminal</code> and <code>imagination_policy_mppi</code> smoothly swing around the T-block and lock onto <strong><code>3&deg;</code></strong> (Task 0) and <strong><code>7&deg;–10&deg;</code></strong> (Task 1) goal alignment using purely visual <code>M(F)</code> patch cost.</figcaption>
</figure>

<h2>5. Deeper JEPA Avenues &amp; Honest Scope Boundaries</h2>
<ul>
  <li><strong>Predictability &ne; Agency &amp; Latent Action Scaling:</strong> Real worlds contain predictable distractors (panning backgrounds, moving bystanders). Self-bootstrapped <code>M(F) = Var<sub>a</sub>[P(F, a)]</code> acts as an intrinsic causal saliency prior; pairing unsupervised Latent Action Models (<code>LAM</code>) with <code>Var<sub>z<sub>a</sub></sub>[P(F, z<sub>a</sub>)]</code> offers a direct path to discovering controllable objects in action-free internet video (solving the action-free collapse seen in <code>v9C</code>).</li>
  <li><strong>Two-Stream Foveated JEPA:</strong> Our <code>v15B</code> background-floor starvation trap proves world models cannot go blind to off-object space (both empty goal zones and incoming uncontrollable hazards matter). Biology suggests a two-stream architecture: a cheap low-resolution peripheral stream paired with a movable high-resolution fovea aimed dynamically by <code>M(F)</code> at the contact zone.</li>
  <li><strong>Honest Limitations:</strong> (1) Real-video rotation correlation (<code>v15B</code> <code>dth_corr_h5 = 0.555</code>) still missed the strict <code>0.80</code> gate; testing Layer 4 (<code>0.758</code> invariance) with <code>w<sub>floor</sub> = 1.0</code> and distributional/flow-matching heads remains open. (2) Freezing <code>DINOv2</code> avoids encoder collapse rather than solving from-scratch visual JEPA pretraining. (3) Stationary-camera <code>M(F)</code> requires ego-motion compensation for moving cameras. (4) Closed-loop validation is currently 2D PushT; 3D robot manipulation benchmarks (DMControl / BridgeData) are the clear next step.</li>
</ul>

<div class="footer-note">
  <strong>Reproducibility (Release <code>v2.0.0</code>):</strong> All self-contained Colab notebooks (<code>notebooks/v6..v16</code>), local RTX 5070 Ti scripts, raw 3-seed CSVs (<code>results/</code>–<code>results_v16/</code>), and consolidated chronological lab notes (<code>results/JEPA_MASTER_LAB_LOG.md</code>) are publicly archived under the MIT License at <code>https://github.com/zatamite/jepa-anticollapse-research</code> (Zenodo DOI: <code>10.5281/zenodo.25582815</code>).
</div>
</body>
</html>
"""
    Path("paper").mkdir(parents=True, exist_ok=True)
    html_path = Path("paper/paper_build_v2.html").resolve()
    pdf_path = Path("paper/JEPA_Distractor_WorldModels_v2.pdf").resolve()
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
    print(f"Rendered v2.0.0 PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
