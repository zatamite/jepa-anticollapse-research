"""Render a clean, academic-styled PDF paper from our verified v1-v14 results via headless Chrome."""

import base64
import os
import subprocess
from pathlib import Path


def img_to_data_uri(path: str) -> str:
    data = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def main():
    fig1_uri = img_to_data_uri("results/master_paper_figure.png")
    fig2_uri = img_to_data_uri("results_v12/colab_v12_counterfactual_masks.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>From Collapse to Contact Torque: Visual JEPA World Models Under Distractors (v1–v14)</title>
<style>
  @page {{
    size: letter;
    margin: 0.72in 0.78in 0.75in 0.78in;
  }}
  body {{
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    color: #111827;
    font-size: 9.8pt;
    line-height: 1.44;
    margin: 0;
  }}
  header {{
    text-align: center;
    border-bottom: 1.5px solid #1f2937;
    padding-bottom: 12px;
    margin-bottom: 14px;
  }}
  h1 {{
    font-size: 16.5pt;
    line-height: 1.22;
    margin: 0 0 8px 0;
    color: #0f172a;
  }}
  .meta {{
    font-size: 9.2pt;
    color: #374151;
    line-height: 1.4;
  }}
  .meta code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.6pt;
    color: #1d4ed8;
  }}
  .abstract {{
    background: #f8fafc;
    border-left: 3px solid #264653;
    padding: 10px 14px;
    margin: 12px 0 16px 0;
    font-size: 9.2pt;
  }}
  .abstract strong.title {{
    display: block;
    font-size: 9.6pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #264653;
    margin-bottom: 4px;
  }}
  h2 {{
    font-size: 12pt;
    color: #0f172a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 3px;
    margin: 16px 0 8px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 10.3pt;
    color: #1e3a5f;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 7px 0;
    text-align: justify;
  }}
  ul, ol {{
    margin: 4px 0 9px 0;
    padding-left: 20px;
  }}
  li {{
    margin-bottom: 3.5px;
    text-align: justify;
  }}
  .eq {{
    text-align: center;
    font-family: "Cambria Math", "Georgia", serif;
    font-size: 10.2pt;
    background: #f8fafc;
    padding: 7px 10px;
    margin: 8px 0;
    border-radius: 4px;
    break-inside: avoid;
  }}
  figure {{
    margin: 12px 0;
    text-align: center;
    break-inside: avoid;
  }}
  figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #e2e8f0;
    border-radius: 3px;
  }}
  figcaption {{
    font-size: 8.5pt;
    color: #334155;
    text-align: justify;
    margin-top: 5px;
    line-height: 1.35;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 9px 0 12px 0;
    font-size: 8.3pt;
    break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 5px 6px;
    border-bottom: 1.5px solid #0f172a;
  }}
  td {{
    padding: 4.2px 6px;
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
  th code {{
    background: transparent;
    color: #e2e8f0;
    padding: 0;
  }}
  code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.4pt;
    background: #f1f5f9;
    padding: 0.5px 3px;
    border-radius: 2px;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .footer-note {{
    margin-top: 14px;
    padding-top: 8px;
    border-top: 1px solid #cbd5e1;
    font-size: 8.2pt;
    color: #475569;
  }}
</style>
</head>
<body>

<header>
  <h1>From Collapse to Contact Torque: A Falsification-First Empirical Study of Action-Conditioned Visual JEPA World Models Under Distractors (v1–v14)</h1>
  <div class="meta">
    <strong>Zatam</strong> (<code>zatamite</code>) &middot; Independent Research &middot; December 23, 2026<br>
    Code, Colab Notebooks &amp; Raw 3-Seed CSVs: <code>https://github.com/zatamite/jepa-anticollapse-research</code>
  </div>
</header>

<div class="abstract">
  <strong class="title">Abstract</strong>
  Joint-Embedding Predictive Architectures (JEPAs) promise fast, pixel-free imagination for visual planning, yet struggle under realistic distractors with three recurring failure modes: (1) representational collapse or noise inflation, (2) background-drift contamination, and (3) erasure of low-area physical degrees of freedom such as rigid-body rotation. Through 17 sequential, pre-registered falsification experiments (<code>v1–v14</code>, 3 random seeds each) spanning synthetic vector physics, pixel-rendered point-mass control, contact-rich rigid-body pushing (<strong>PushT</strong> via <code>pymunk</code> overlaid with 4D drifting sinusoidal backgrounds and 4 flickering neon corner clutter tiles), and a local live-webcam sensor stress test, we isolate three core empirical findings:
  <strong>(1)</strong> In compact 16D learned adapters, deleting a single 2&times;2 global average-pooling branch (<code>PureSoftmaxAdapter</code> + <code>LeJEPA SIGReg</code> + explicit inverse dynamics <code>L_idm</code>) slashes background drift leak by <strong>6.1&times;</strong> (<code>0.465 &rarr; 0.076</code> R&sup2;; down from <code>0.902</code> in vector JEPA), eliminates corner clutter (<code>0%</code>), and boosts closed-loop point-mass visual CEM to <strong>75.7%</strong> distance reduction (3.2&times; higher exact goal hits than covariance regularization).
  <strong>(2)</strong> We expose the <em>JEPA Lazy Dynamics Shortcut</em>: although frozen <code>I-JEPA</code> 16&times;16 (<code>0.970</code> R&sup2;, <code>5.63&deg;</code>) and <code>DINOv2</code> 16&times;16/24&times;24 (<code>0.994</code> R&sup2;, <code>2.22&deg;–2.47&deg;</code>) cleanly resolve T-block orientation <code>(cos &theta;, sin &theta;)</code>, every unsupervised 16D bottleneck erases rotation (R&sup2; &approx; 0.00, ~80&deg; MAE) because &lt;1.5%-area contact torque loses capacity to 75%-area background dynamics.
  <strong>(3)</strong> Dropping the 16D bottleneck for a 6-layer Action-Conditioned Spatial Patch Transformer (<code>AdaLN-ViT</code>) over frozen <code>DINOv2</code> patches and computing zero-supervision <em>Counterfactual Action-Controllability</em> <code>M(F) = Var<sub>a</sub>[P<sub>spatial</sub>(F, a)]</code> automatically segments the controllable pusher and T-block (<strong>85.0%</strong> mask concentration; ~0.0 on neon clutter and drifting waves). Using <code>M(F)</code> in planning (<code>CF-Masked CEM</code>) beats standard DINO-WM by <strong>+23.0 percentage points</strong> under mismatched clutter (<code>60.4% &rarr; 83.4%</code>, <code>0.100</code> min dist). Bootstrapping <code>1 + 12 &middot; sg(M<sub>union</sub>)</code> back into training (<code>CF-Train</code>) at 24&times;24 (<code>336px</code>) resolution shatters the open-loop rigid-body rotation wall on <strong>9/9 runs</strong>, achieving <strong>98.0% Step-5 (5.21&deg; MAE, 96.5% &Delta;&theta; correlation)</strong> and <strong>90.1% Step-10 (13.41&deg; MAE, 89.5% &Delta;&theta; correlation)</strong> versus <code>25.96&deg; / 47.76&deg;</code> for the static-copy anti-cheating baseline.
</div>

<h2>1. Methodology &amp; Hard Anti-Cheating Rules</h2>
<p>Self-supervised world models are easily fooled by latent-scale shrinkage, background-matching shortcuts, and static-copy inertia. Every experiment in <code>v1–v14</code> enforced five pre-registered rules:</p>
<ol>
  <li><strong>Frozen-Encoder Evaluation Only:</strong> State, orientation, IDM, drift, and noise probes are fit strictly on frozen representations and scored on held-out test episodes—never on projector heads.</li>
  <li><strong>Scale-Invariant Rollout Scoring:</strong> Starting in <code>v8</code>, raw latent MSE was replaced by variance-normalized Rollout NMSE and open-loop imagined physical state R&sup2; (decoding true physical pose from 10-step rolled-out latents).</li>
  <li><strong>Static-Copy Anti-Cheating Control:</strong> Copying <code>F(0)</code> on PushT still yields <code>0.766</code> R&sup2; (<code>25.96&deg;</code> MAE) at <em>h</em>=5 and <code>0.402</code> R&sup2; (<code>47.76&deg;</code>) at <em>h</em>=10. Contact torque is credited only when a model beats <code>static_copy_baseline</code> on episodes rotating &gt;15&deg; with strong positive Pearson correlation between imagined &Delta;&theta;&#770; and true &Delta;&theta;.</li>
  <li><strong>Mismatched-Clutter Closed-Loop CEM:</strong> Every goal image <code>I<sub>goal</sub></code> is rendered with an intentionally mismatched background wave phase and different flickering corner static than the live episode.</li>
  <li><strong>Three-Seed Reporting &amp; Candid Failure Logging:</strong> All major ablations run across seeds <code>0, 1, 2</code>, logging negative findings openly rather than pruning failed hypotheses.</li>
</ol>

<div class="page-break"></div>

<figure>
  <img src="{fig1_uri}" alt="Master Summary Figure v1-v14">
  <figcaption><strong>Figure 1: Complete Empirical Summary Across 17 Experiments (<code>v1–v14</code>, 3-Seed Means).</strong> <strong>(A)</strong> Deleting the 2&times;2 global pool branch in 16D adapters slashes background drift leak 6.1&times; (<code>0.465 &rarr; 0.076</code>). <strong>(B)</strong> Closed-loop PushT visual CEM under intentionally mismatched goal clutter climbs from <code>8.4%</code> (random) and <code>60.4%</code> (standard DINO-WM) to <code>83.4%</code> with 24&times;24 <code>AdaLN-ViT</code> + <code>CF-Train</code> + <code>CF-Mask</code>. <strong>(C–D)</strong> Open-loop rigid-body orientation MAE on &gt;15&deg;-rotated test episodes drops to <code>5.21&deg;</code> at <em>h</em>=5 (<code>96.5%</code> &Delta;&theta; correlation) and <code>13.41&deg;</code> at <em>h</em>=10, decisively beating <code>static_copy_baseline</code>.</figcaption>
</figure>

<h2>2. Complete 17-Experiment Falsification Ledger (v1–v14)</h2>
<table>
  <thead>
    <tr>
      <th style="width:7%;">Ver.</th>
      <th style="width:19%;">Domain / Backbone</th>
      <th style="width:27%;">Hypothesis Tested</th>
      <th style="width:35%;">Key 3-Seed Outcome</th>
      <th style="width:12%;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>v1</strong></td><td>32D Vector</td><td><code>cjrpt</code> vs. <code>sacreg</code> vs. <code>sub_jepa</code></td><td><code>cjrpt</code> hinges dead; active Jacobian hinge triggered gaming; caught W1/W2 split bug.</td><td>Falsified</td></tr>
    <tr><td><strong>v2</strong></td><td>Shared Vector</td><td>Oracle-calibrated <code>sub_jepa_idm</code> vs. <code>rank_floor</code></td><td><code>sub_jepa_idm</code> 2/3 pass (IDM +57.5% vs oracle), but <strong>0.902 drift leak</strong>. <code>rank_floor</code> 0/3.</td><td>Partial</td></tr>
    <tr><td><strong>v3</strong></td><td>Shared Vector</td><td>Factored <code>z=[z_ctrl, z_bg]</code> + <code>L_ortho</code></td><td><code>factored_ortho</code> 0/3 (<em>1-step predictability trap</em>: <code>z_bg</code> stole state at 0.85). 16D cut noise 6&times;.</td><td>Falsified</td></tr>
    <tr><td><strong>v4–v5</strong></td><td>Vector (2 Regimes)</td><td>16D bottleneck vs. <code>counterfactual_delta</code> &amp; live unroll</td><td>16D <code>sub_jepa_idm</code> won cross-regime (5/6); live <em>H</em>=4 unroll hurt impulse &rarr; pivot to pixels.</td><td>Mixed</td></tr>
    <tr><td><strong>v6</strong></td><td>Pixels + <code>I-JEPA</code></td><td>Detached unroll; scratch ViT/CNN; mean-pool <code>I-JEPA</code></td><td>Detached unroll fixed vector impulse (-40% MSE). Scratch ViT &amp; mean-pool <code>I-JEPA</code> collapsed (-0.27).</td><td>Falsified</td></tr>
    <tr><td><strong>v7–v8</strong></td><td>Pixels + <code>I-JEPA 16&times;16</code></td><td>Spatial patch grid + <code>Spatial-Softmax</code>; 2&times;2 <code>SIGReg</code></td><td><strong>Breakthrough:</strong> <code>sigreg_1step</code> <strong>3/3 pass</strong>: State 0.905, IDM 0.667, 0% noise, Step-10 R&sup2; <strong>0.836</strong>.</td><td><strong>3/3 PASS</strong></td></tr>
    <tr><td><strong>v9A</strong></td><td>Pixels + <code>I-JEPA 16&times;16</code></td><td>Closed-loop visual CEM (25 mismatched-clutter goals)</td><td><code>sigreg_1step_cem</code> <strong>75.7%</strong> dist red. (42.7% exact hits, 3/3 stable) vs <code>sub_jepa</code> 36.5% (Seed 0 diverged).</td><td><strong>PASS</strong></td></tr>
    <tr><td><strong>v9B</strong></td><td>Contact PushT</td><td>Zero-retuning transfer to <code>pymunk</code> PushT + clutter</td><td><code>sigreg</code> pushed T-block <strong>66.9%</strong> (vs 55.8% <code>sub_jepa</code>, 8.4% random), 0% corner clutter—but 0% ori &amp; 0.438 drift.</td><td>Partial</td></tr>
    <tr class="highlight"><td><strong>v9B-2</strong></td><td>Contact PushT</td><td>Delete 2&times;2 global <code>pool_conv</code> (<code>PureSoftmaxAdapter</code>)</td><td><strong>Drift Solved:</strong> <code>drift_leak</code> dropped <strong>6.1&times; (0.465 &rarr; 0.076)</strong>, NMSE -23–31%, CEM 68.4%. Ori ~0.</td><td><strong>Breakthrough</strong></td></tr>
    <tr><td><strong>v9C</strong></td><td>Live Webcam (5070Ti)</td><td>Pure passive non-causal flicker &amp; occlusion stress</td><td><strong>~125 FPS</strong> local ViT-H/14, <strong>2.69&times; Motion/Flicker SNR</strong>. Action-free 180 frames collapsed to RankMe 2.91.</td><td>Boundary</td></tr>
    <tr><td><strong>v10</strong></td><td>PushT (<code>I-JEPA</code>/<code>DINOv2</code>)</td><td>Full-res oracle audit + diverse keypoints &amp; local feat</td><td><strong>Lazy Dynamics Shortcut:</strong> Frozen <code>I-JEPA</code> (5.6&deg;) &amp; <code>DINOv2</code> (2.2&deg;) see rotation; unsupervised 16D erases it.</td><td>Key Diag.</td></tr>
    <tr><td><strong>v11</strong></td><td>PushT (<code>I-JEPA</code>/<code>DINOv2</code>)</td><td>Frozen next-frame raw &amp; 5&times;5 high-pass decoder</td><td><strong>Falsified (0/3):</strong> Ori ~87&deg;, drift blew up 6.5–8.2&times; (0.49–0.62), CEM degraded (69.5% &rarr; 55.8%).</td><td>Falsified</td></tr>
    <tr class="highlight"><td><strong>v12</strong></td><td>PushT Spatial WM</td><td>Drop 16D bottleneck (<code>P<sub>spatial</sub></code>) + <strong>CF Mask <code>M(F)</code></strong></td><td><code>M(F)</code> <strong>85% foreground focus</strong>; <code>dinov2_cf_masked_cem</code> <strong>79.4% (+19.0 pts vs std DINO-WM)</strong>; ori blurred @ h=10.</td><td><strong>Breakthrough</strong></td></tr>
    <tr><td><strong>v13</strong></td><td>PushT 600ep (<code>DINOv2</code>)</td><td>Data (150&rarr;600) &times; Arch (Conv&rarr;ViT) &times; L1+Cos H5</td><td><code>vit600_mse_cf1</code> <strong>82.25% CEM</strong> (0.116 min dist), 94.4% Step-10 pos, 2&times; <code>bori_h5</code> (0.534), +&Delta;&theta; corr.</td><td>Progress</td></tr>
    <tr class="highlight"><td><strong>v14</strong></td><td>PushT 1,200ep (A100)</td><td>6L <code>AdaLN-ViT</code> + <strong>Self-Bootstrapped <code>CF-Train</code></strong> + <strong>24&times;24</strong></td><td><strong>9/9 PASS vs Static-Copy:</strong> <strong>98.0% Step-5 (5.21&deg;, 96.5% &Delta;&theta; corr)</strong>, <strong>90.1% Step-10 (13.41&deg;)</strong>, <strong>83.39% CEM</strong>!</td><td><strong>DECISIVE PASS</strong></td></tr>
  </tbody>
</table>

<h2>3. Deep Dive: Three Core Scientific Findings</h2>

<h3>3.1 Architectural Drift Immunity in Compact 16D Adapters (<code>v9B-2</code>)</h3>
<p>Across ten experiments (<code>v2–v9B</code>), smooth predictable sinusoidal background waves contaminated compact 16D latents (<code>0.902</code> in vector JEPA; <code>0.465</code> on PushT). Deleting the single 2&times;2 global average-pooling branch (<code>pool_conv</code>) from <code>SpatialPatchAdapter</code>—forcing all information through 32 localized <code>Spatial-Softmax</code> <code>(x<sub>k</sub>, y<sub>k</sub>)</code> keypoints—cut background drift leak <strong>6.1&times;</strong> (<code>0.4646 &rarr; 0.0756</code>, every seed &lt;0.09) with zero physics penalty, 23–31% lower 10-step rollout NMSE, and +2.9 pts higher PushT CEM. On live RTX 5070 Ti webcam footage (<code>v9C</code>), the same no-pool adapter reduced real auto-exposure static jitter by <strong>3.45&times;</strong> and boosted Motion-to-Flicker SNR <strong>2.69&times;</strong> (<code>4.86</code> vs <code>1.81</code>).</p>

<h3>3.2 The JEPA "Lazy Dynamics Shortcut" (<code>v10–v11</code>)</h3>
<p>Full-resolution supervised spatial probing in <code>v10</code> proved that frozen <code>I-JEPA</code> 16&times;16 (<code>0.970</code> R&sup2;, <code>5.63&deg;</code> MAE) and <code>DINOv2</code> 16&times;16/24&times;24 (<code>0.994</code> R&sup2;, <code>2.22&deg;–2.47&deg;</code> MAE) natively encode T-block orientation. Yet every unsupervised 16D model erased orientation (<code>~80&deg;</code> MAE) because (a) under self-referential targets <code>sg(z<sub>t+1</sub>)</code>, erasing discontinuous contact torque lowers prediction loss for free while <code>L<sub>idm</sub></code> only needs pusher motion, and (b) dense patch decoders (<code>v11</code>) fail because 75%-area drifting background overwhelms &lt;1.5%-area T-stem rotation.</p>

<h3>3.3 Zero-Supervision Counterfactual Action-Controllability: <code>CF-Mask</code> &amp; <code>CF-Train</code> (<code>v12–v14</code>)</h3>
<p>Removing the 16D bottleneck—training a 6-layer <code>AdaLN-ViT</code> directly on frozen <code>DINOv2</code> patch grids—preserves native 2.2&deg;–2.5&deg; rotation geometry. To strip out drifting backgrounds and corner clutter without external segmenters (SAM) or labels, we probe the world model's own sensitivity across a fixed set of probe actions <em>A</em>:</p>
<div class="eq">
  <em>M</em>(<em>F</em>)<sub><em>h,w</em></sub> &nbsp;=&nbsp; Var<sub><em>a</em> &isin; <em>A</em></sub>[ <em>P</em><sub>spatial</sub>(<em>F</em>, <em>a</em>)<sub><em>h,w</em></sub> ] &nbsp;/&nbsp; max<sub><em>h',w'</em></sub> Var<sub><em>a</em> &isin; <em>A</em></sub>[ <em>P</em><sub>spatial</sub>(<em>F</em>, <em>a</em>)<sub><em>h',w'</em></sub> ] &nbsp;&isin;&nbsp; [0, 1]
</div>

<figure>
  <img src="{fig2_uri}" alt="Counterfactual Action-Controllability Mask M(F)">
  <figcaption><strong>Figure 2: Emergent Zero-Supervision Counterfactual Segmentation (<code>v12</code>, Seed 0).</strong> Top: raw PushT frames with drifting sinusoidal waves and neon flickering corner static. Bottom: <code>M(F) = Var<sub>a</sub>[P<sub>spatial</sub>(F, a)]</code> concentrates <strong>85.0%</strong> of its sensitivity onto the controllable blue pusher and rigid T-block while suppressing background waves and all four neon clutter tiles to ~0.0 black.</figcaption>
</figure>

<p>At test time, <code>CF-Masked CEM</code> weights patch L1 goal distance by <code>(M(F<sub>curr</sub>) + M(F<sub>goal</sub>))<sup>1.5</sup></code>, improving PushT pushing by <strong>+19.0 to +23.0 percentage points</strong> over uniform DINO-WM (<code>60.4% &rarr; 83.4%</code>). At training time (<strong>Self-Bootstrapped <code>CF-Train</code></strong>, <code>v14</code>), after an 8-epoch warmup, weighting each rollout step by <code>w = 1 + 12 &middot; sg(max(M(F<sub>0</sub>), M(F<sub>H</sub>)))</code> (normalized to unit spatial mean) redirects ~75% of the ViT's gradient capacity onto controllable contact physics:</p>

<table>
  <thead>
    <tr>
      <th>v14 A100 Arm (6L <code>AdaLN-ViT</code>, 1,200 Eps, 3 Seeds)</th>
      <th class="num">BPos h=10</th>
      <th class="num">BOri h=5</th>
      <th class="num">BOri h=10</th>
      <th class="num">Rot MAE h=5</th>
      <th class="num">Rot MAE h=10</th>
      <th class="num">&Delta;&theta; Corr h=5</th>
      <th class="num">Std CEM %</th>
      <th class="num">Min Dist</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><em><code>static_copy_baseline</code> (Anti-Cheat Floor)</em></td><td class="num"><em>0.33</em></td><td class="num"><em>0.766</em></td><td class="num"><em>0.402</em></td><td class="num"><em>25.96&deg;</em></td><td class="num"><em>47.76&deg;</em></td><td class="num"><em>0.000</em></td><td class="num">&mdash;</td><td class="num">&mdash;</td></tr>
    <tr><td><code>vit16_1200_uniform</code> (16&times;16, Uniform MSE)</td><td class="num">0.9688</td><td class="num">0.9258</td><td class="num">0.7790</td><td class="num">10.79&deg;</td><td class="num">20.38&deg;</td><td class="num">0.7196</td><td class="num">82.90%</td><td class="num">0.1454</td></tr>
    <tr><td><code>vit16_1200_cf_train</code> (16&times;16 + <strong>CF-Train</strong>)</td><td class="num">0.9701</td><td class="num">0.9411</td><td class="num">0.8201</td><td class="num">9.09&deg;</td><td class="num">18.14&deg;</td><td class="num">0.8215</td><td class="num">79.54%</td><td class="num">0.1358</td></tr>
    <tr class="highlight"><td><strong><code>vit24_1200_cf_train</code> (24&times;24 + CF-Train)</strong></td><td class="num"><strong>0.9739</strong></td><td class="num"><strong>0.9795</strong></td><td class="num"><strong>0.9006</strong></td><td class="num"><strong>5.21&deg;</strong></td><td class="num"><strong>13.41&deg;</strong></td><td class="num"><strong>0.9651</strong></td><td class="num"><strong>83.39%</strong></td><td class="num"><strong>0.1004</strong></td></tr>
  </tbody>
</table>

<h2>4. Honest Limitations &amp; Scope Boundaries</h2>
<ul>
  <li><strong>Frozen Pretrained Backbone Reliance:</strong> Spatial patch-token modeling avoids visual encoder collapse by freezing pretrained <code>DINOv2</code>; it does not solve end-to-end visual JEPA pretraining from random pixel weights.</li>
  <li><strong>Stationary-Camera Assumption:</strong> Naive <code>Var<sub>a</sub>[P(F, a)]</code> isolates controllable objects under fixed cameras. Moving egocentric cameras (drones, vehicles) shift the entire background on steering actions and require ego-motion compensation before computing <code>M(F)</code>.</li>
  <li><strong>Myopic Planner Horizon on Multi-Phase Reorientation:</strong> Despite <code>5.21&deg;</code> open-loop spin accuracy, greedy 6-step Gaussian CEM achieved only <code>4–19%</code> final angle reduction on dedicated <code>rotation_stress_10</code> goals (passing through <code>13.39&deg;</code> mid-episode on standard goals before over-pushing). Non-greedy "back up and orbit around the T-stem" maneuvers require longer-horizon planners (<em>H</em>=12–15 MPPI) or a distilled policy.</li>
  <li><strong>Action-Free Small-Video Regime (<code>v9C</code>):</strong> Without <code>L<sub>idm</sub></code> and multi-episode diversity, compact 16D <code>SIGReg</code> collapsed to <code>RankMe = 2.91</code> on 180 webcam frames and showed weak post-occlusion recovery (<code>-0.117</code>).</li>
  <li><strong>Next Empirical Frontier:</strong> Validating <code>CF-Train</code> + <code>CF-Masked CEM</code> under real chaotic moving-video distractors and a second domain (e.g., MuJoCo DMControl), plus caching <code>M(F)</code> every 5 epochs to remove the 3.7&times; per-batch recomputation overhead of <code>v14</code>.</li>
</ul>

<div class="footer-note">
  <strong>Reproducibility:</strong> All self-contained Colab notebooks (<code>notebooks/v6..v14</code>), local RTX 5070 Ti scripts (<code>scripts/</code>), raw 3-seed CSVs (<code>results/</code>–<code>results_v14/</code>), and consolidated chronological lab notes (<code>results/JEPA_MASTER_LAB_LOG.md</code>) are publicly archived under the MIT License at <code>https://github.com/zatamite/jepa-anticollapse-research</code> (Release <code>v1.0.0</code>).
</div>
</body>
</html>
"""
    Path("paper").mkdir(parents=True, exist_ok=True)
    html_path = Path("paper/paper_build.html").resolve()
    pdf_path = Path("paper/JEPA_Distractor_WorldModels_v1_v14.pdf").resolve()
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
    print(f"Rendered PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
