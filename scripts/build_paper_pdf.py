"""Render publication-grade v3.0.0 PDF paper (v1-v18b, 24 versions) via headless Chrome."""

import base64
import subprocess
from pathlib import Path


def img_to_data_uri(path: str) -> str:
    data = Path(path).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def main():
    fig1_uri = img_to_data_uri("results/master_paper_figure.png")
    fig2_uri = img_to_data_uri("results_v17/colab_v17_fovea_tracking.png")
    fig3_uri = img_to_data_uri("results_v18/colab_v18_mujoco_masks.png")
    fig4_uri = img_to_data_uri("results_v18b/colab_v18b_dashboard.png")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>From Collapse to 3D Articulated Control (v1–v18b, Release v3.0.0)</title>
<style>
  @page {{
    size: letter;
    margin: 0.35in 0.54in 0.35in 0.54in;
  }}
  body {{
    font-family: "Georgia", "Cambria", "Times New Roman", serif;
    color: #111827;
    font-size: 8.65pt;
    line-height: 1.32;
    margin: 0;
  }}
  header {{
    text-align: center;
    border-bottom: 1.5px solid #1f2937;
    padding-bottom: 8px;
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: 14.6pt;
    line-height: 1.22;
    margin: 0 0 6px 0;
    color: #0f172a;
  }}
  .meta {{
    font-size: 8.6pt;
    color: #374151;
    line-height: 1.38;
  }}
  .meta code {{
    font-family: "Consolas", "Courier New", monospace;
    font-size: 8.0pt;
    color: #1d4ed8;
    background: transparent;
    padding: 0;
  }}
  .abstract {{
    background: #f8fafc;
    border-left: 3px solid #264653;
    padding: 8px 12px;
    margin: 8px 0 10px 0;
    font-size: 8.65pt;
  }}
  .abstract strong.title {{
    display: block;
    font-size: 8.9pt;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #264653;
    margin-bottom: 3px;
  }}
  h2 {{
    font-size: 11.0pt;
    color: #0f172a;
    border-bottom: 1px solid #cbd5e1;
    padding-bottom: 2px;
    margin: 11px 0 6px 0;
    page-break-after: avoid;
  }}
  h3 {{
    font-size: 9.5pt;
    color: #1e3a5f;
    margin: 8px 0 3px 0;
    page-break-after: avoid;
  }}
  p {{
    margin: 0 0 5px 0;
    text-align: justify;
  }}
  ul {{
    margin: 3px 0 7px 0;
    padding-left: 18px;
  }}
  li {{
    margin-bottom: 2.5px;
    text-align: justify;
  }}
  .eq {{
    text-align: center;
    font-family: "Cambria Math", "Georgia", serif;
    font-size: 9.5pt;
    background: #f8fafc;
    padding: 5px 10px;
    margin: 6px 0;
    border-radius: 4px;
    break-inside: avoid;
  }}
  figure {{
    margin: 5px 0;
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
    max-height: 4.10in;
    width: auto;
  }}
  figure.mid img {{
    max-height: 1.90in;
    width: auto;
  }}
  figure.compact img {{
    max-height: 1.78in;
    width: auto;
  }}
  figcaption {{
    font-size: 7.95pt;
    color: #334155;
    text-align: justify;
    margin-top: 3px;
    line-height: 1.30;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 6px 0 9px 0;
    font-size: 7.75pt;
    break-inside: avoid;
  }}
  th {{
    background: #1e293b;
    color: #ffffff;
    font-weight: 600;
    text-align: left;
    padding: 4px 5px;
    border-bottom: 1.5px solid #0f172a;
  }}
  th code {{
    background: transparent;
    color: #e2e8f0;
    padding: 0;
  }}
  td {{
    padding: 3.2px 5px;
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
    font-size: 7.75pt;
    background: #f1f5f9;
    padding: 0.4px 2.4px;
    border-radius: 2px;
  }}
  .page-break {{
    page-break-before: always;
  }}
  .footer-note {{
    margin-top: 8px;
    padding-top: 5px;
    border-top: 1px solid #cbd5e1;
    font-size: 7.6pt;
    color: #475569;
  }}
</style>
</head>
<body>

<header>
  <h1>From Collapse to 3D Articulated Control: Foveated, Weight-Tied Looped, and Distractor-Immune Visual JEPA World Models (v1–v18b)</h1>
  <div class="meta">
    <strong>Zatam</strong> (<code>zatamite</code>) &middot; Independent Research &middot; December 24, 2026 &middot; <strong>Release v3.0.0</strong><br>
    DOI: <code>https://doi.org/10.5281/zenodo.25582815</code> &nbsp;|&nbsp; Code &amp; Raw 3-Seed CSVs: <code>https://github.com/zatamite/jepa-anticollapse-research</code>
  </div>
</header>

<div class="abstract">
  <strong class="title">Abstract</strong>
  Joint-Embedding Predictive Architectures (JEPAs) promise fast, pixel-free imagination for visual planning, yet struggle under realistic distractors with five bottlenecks: (1) representational collapse or noise inflation, (2) background-drift and natural-video contamination, (3) erasure of low-area rotation, (4) quadratic ViT overhead and myopic planning, and (5) transfer beyond 2D PushT to articulated 3D robotics. Through <strong>24 sequential, pre-registered falsification versions (<code>v1–v18b</code>, 3 random seeds each)</strong> spanning vector physics, pixel point-mass control, contact-rich PushT (under drifting waves, neon clutter, <strong>unseen panning real <code>frgfm/imagenette</code> photos, and spinning same-color orange decoys</strong>), a local RTX 5070 Ti webcam stress test, and <strong>articulated 3D MuJoCo <code>dm_control</code> (<code>reacher-hard</code>) over unseen panning real photos</strong>, we establish eight empirical results:
  <strong>(1)</strong> Deleting one 2&times;2 pooling branch in 16D adapters (<code>PureSoftmaxAdapter</code> + <code>SIGReg</code> + <code>L<sub>idm</sub></code>) cuts drift leak <strong>6.1&times;</strong> (<code>0.465 &rarr; 0.076</code> R&sup2;, <code>v9B-2</code>).
  <strong>(2)</strong> Frozen <code>I-JEPA</code> (<code>5.63&deg;</code>) and <code>DINOv2</code> (<code>2.22&deg;–2.47&deg;</code>) encode rotation, yet every 16D bottleneck erases it (<em>Lazy Dynamics Shortcut</em>, <code>v10–v11</code>).
  <strong>(3)</strong> Zero-supervision <em>Counterfactual Action-Controllability</em> <code>M(F) = Var<sub>a</sub>[P<sub>spatial</sub>(F, a)]</code> + <code>CF-Train</code> achieves <strong>5.21&deg;</strong> Step-5 (<code>96.5%</code> &Delta;&theta; corr) spin error (<code>v14</code>) and <strong>24&times;</strong> same-color decoy rejection (<code>0.0416</code>, <strong>+23.60 pts</strong> CEM vs DINO-WM, <code>v15B</code>), exposing <em>DINOv2 Layer-12 context bleed</em> and <em>background-floor starvation</em>.
  <strong>(4)</strong> <em>H</em>=12 terminal MPPI unlocks 3/3-pass reorientation (<strong>57.10% / 34.64&deg;</strong>; Policy+MPPI <strong>88.73%</strong> <code>standard_15</code> record, <code>v16</code>).
  <strong>(5)</strong> <strong>Two-Stream Foveated JEPA</strong> (<code>v17</code>, 244 vs 576 tokens) runs <strong>2.81&times;</strong> faster MPPI and <em>beats</em> full 24&times;24 on all 3 seeds of <code>rotation_stress_10</code> (<strong>76.03% / 19.35&deg;</strong>, new record!), while pooled 12&times;12 runs <strong>4.73&times;</strong> faster; a seam audit falsifies paste-seam artifacts (<code>35.25&deg;</code> pure <code>f<sub>p</sub></code>).
  <strong>(6)</strong> <strong>Weight-tied looping</strong> (<code>v17B–D</code>, <strong>1.67M params = 2.58&times; smaller than 6L</strong>) beats untied 6L at <em>K</em>=4 (<strong>62.06% / 30.63&deg;</strong>, 3/3 pass vs 58.89% 2/3) and matches speed within 8% at <em>K</em>=3 with <strong>3.3&times; tighter seed SD</strong> (<strong>57.18% &plusmn; 5.92%</strong>, 3/3 pass), while bounding naive early exit and 3-seed cost averaging.
  <strong>(7)</strong> On <strong>3D MuJoCo <code>reacher-hard</code></strong> over unseen panning real photos (zero target-dot leakage, <code>v18/v18B</code>), our exact recipe achieves <strong>0.0417 BG/arm ratio (24&times;)</strong>, <strong>0.9306 Tip R&sup2; / 0.9049 Joint R&sup2;</strong>, and <strong>+31.26 pts</strong> vs raw DINO-WM (<strong>64.18%</strong> honest Gate 3B near-miss on <code>v18</code>; <strong>77.97% / 19.01&deg;, 3/3 &gt;73%</strong> on fresh <code>heldout_fresh_12</code>), while falsifying unconditional latent-velocity braking (<code>-11.07 pts</code>).
</div>

<figure class="hero">
  <img src="{fig1_uri}" alt="v3.0.0 Master Summary Figure">
  <figcaption><strong>Figure 1: Six-Panel Empirical Summary Across 24 Versions (<code>v1–v18b</code>, 3-Seed Means).</strong> <strong>(A)</strong> 6.1&times; 16D drift drop (<code>v2 &rarr; v9B-2</code>). <strong>(B)</strong> Open-loop rotated-episode MAE (<code>v13 &rarr; v14 &rarr; v17</code> pooled 12&times;12). <strong>(C)</strong> <code>v15B</code> unseen real panning photos + same-color spinning decoys (<code>+23.6 pts</code> over raw DINO-WM; <code>0.042</code> decoy ratio). <strong>(D)</strong> <code>v17</code> Two-Stream Foveated JEPA (<code>76.0% / 19.4&deg;</code> record at <code>2.81&times;</code> speed; pooled 12&times;12 at <code>4.73&times;</code>). <strong>(E)</strong> <code>v17B/D</code> weight-tied looping (<code>1.67M</code> params, 3/3 pass at <em>K</em>=3 &amp; <em>K</em>=4). <strong>(F)</strong> <code>v18/v18B</code> 3D MuJoCo <code>reacher-hard</code> over unseen real photos (<code>64.2%</code> final / <code>77.8%</code> peak on <code>v18</code>; <code>78.0%</code> fresh-12 undamped; unconditional braking falsified at <code>66.9%</code>).</figcaption>
</figure>

<div class="page-break"></div>

<h2>1. Complete 24-Version Falsification Ledger (v1–v18b)</h2>
<table>
  <thead>
    <tr>
      <th style="width:9%;">Ver.</th>
      <th style="width:18%;">Domain / Backbone</th>
      <th style="width:27%;">Hypothesis Tested</th>
      <th style="width:35%;">Key 3-Seed Outcome</th>
      <th style="width:11%;">Verdict</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><strong>v1–v6</strong></td><td>Vector &rarr; Pixels</td><td><code>cjrpt</code>, <code>rank_floor</code>, factored, mean-pool <code>I-JEPA</code></td><td>Hinge gaming; <code>0.902</code> drift; factored 0/3; mean-pool collapsed (-0.27).</td><td>Falsified</td></tr>
    <tr><td><strong>v7–v9A</strong></td><td>Pixels + <code>I-JEPA 16&times;16</code></td><td>Spatial grid + <code>Spatial-Softmax</code> + <code>SIGReg</code> + CEM</td><td><code>sigreg_1step</code> <strong>3/3 pass</strong> (h=10 R&sup2; 0.836); <strong>75.7%</strong> CEM vs 36.5%.</td><td><strong>3/3 PASS</strong></td></tr>
    <tr class="highlight"><td><strong>v9B–9B2</strong></td><td>Contact PushT</td><td>Zero-retune PushT + delete 2&times;2 <code>pool_conv</code></td><td><code>PureSoftmaxAdapter</code> cut drift <strong>6.1&times; (0.465 &rarr; 0.076)</strong>, 68.4% CEM.</td><td><strong>Breakthrough</strong></td></tr>
    <tr><td><strong>v9C</strong></td><td>Live Webcam (5070Ti)</td><td>Passive non-causal flicker &amp; occlusion stress</td><td><strong>~125 FPS</strong>, <strong>2.69&times; SNR</strong>; action-free 180 frames collapsed (RankMe 2.91).</td><td>Boundary</td></tr>
    <tr><td><strong>v10–v11</strong></td><td>PushT (<code>I-JEPA</code>/<code>DINOv2</code>)</td><td>Oracle audit + raw / 5&times;5 high-pass decoders</td><td><strong>Lazy Dynamics Shortcut:</strong> 16D erases 2.2&deg; rot; decoders 0/3 (drift 8&times;).</td><td>Key Diag.</td></tr>
    <tr><td><strong>v12–v14</strong></td><td>PushT 1,200ep (A100)</td><td>6L <code>AdaLN-ViT</code> + <strong><code>M(F)</code> / <code>CF-Train</code></strong> + 24&times;24</td><td><strong>9/9 PASS:</strong> <strong>5.21&deg;</strong> h=5 (<strong>96.5%</strong> corr), <strong>13.41&deg;</strong> h=10, <strong>83.39%</strong> CEM.</td><td><strong>DECISIVE</strong></td></tr>
    <tr class="highlight"><td><strong>v15–15B</strong></td><td>Real Photos + Decoys</td><td>2-frame + L6 + <code>PCA-128</code> + 400 photos + cache</td><td><strong>3/4 PASS:</strong> <strong>0.0416 decoy (24&times;)</strong>, <strong>1.294&times; speed</strong>, <strong>+23.60 pts CEM</strong>.</td><td><strong>3/4 PASS</strong></td></tr>
    <tr class="highlight"><td><strong>v16</strong></td><td>PushT Planners (A100)</td><td>4 planners on frozen 5.5&deg; cached <code>CF-Train</code> WM</td><td><strong>3/3 PASS ALL:</strong> <code>mppi_h12</code> <strong>57.1% / 34.6&deg;</strong>; Pol+MPPI <strong>88.73%</strong> Std-15.</td><td><strong>3/3 PASS</strong></td></tr>
    <tr class="highlight"><td><strong>v17</strong></td><td>Foveated (5070 Ti)</td><td>12&times;12 periph + <code>M<sub>periph</sub></code>-steered 10&times;10 fovea (244 tok)</td><td><strong>76.03% / 19.35&deg; RECORD (2.81&times; faster!)</strong>; 12&times;12 <strong>4.73&times;</strong>; seam falsified.</td><td><strong>RECORD</strong></td></tr>
    <tr class="highlight"><td><strong>v17B–D</strong></td><td>Looped <code>2L</code> (5070 Ti)</td><td>Weight-tied <code>2L&times;1..4</code> (1.67M) + ensemble + <em>K</em>=3</td><td><strong><em>K</em>=4: 62.1% (3/3)</strong> beats 6L; <strong><em>K</em>=3: 57.2% &plusmn; 5.9% (3/3)</strong>; exit 1/3; ens 3.15&times;.</td><td><strong>2.58&times; Small</strong></td></tr>
    <tr class="highlight"><td><strong>v18</strong></td><td><strong>3D MuJoCo</strong> (L4)</td><td><code>reacher-hard</code> + unseen panning real photos (144 tok)</td><td><strong>G1/G2/G3A 3/3:</strong> <strong>0.0417 BG (24&times;)</strong>, 0.931 Tip R&sup2;, <strong>+31.3 pts</strong>; 64.2% G3B.</td><td><strong>Near-Miss</strong></td></tr>
    <tr class="highlight"><td><strong>v18B</strong></td><td><strong>3D MuJoCo</strong> (A100)</td><td>Zero-prop latent braking + fresh-12 paired suite</td><td>Brake <strong>FAIL (-11.07 pts)</strong>; undamped <code>v18</code> hit <strong>77.97% / 19.01&deg; (3/3)</strong>!</td><td><strong>Falsified+</strong></td></tr>
  </tbody>
</table>

<h2>2. Phase 3A — Two-Stream Foveated JEPA &amp; Seam Audit (<code>v17</code>)</h2>
<p>Standard 24&times;24 (576-token) Spatial ViTs waste quadratic self-attention on background clutter. Pairing a 2&times;2-pooled 336px &rarr; 12&times;12 peripheral grid (144 tokens) with a 10&times;10 native-24&times;24 fovea dynamically aimed by zero-supervision <code>M<sub>periph</sub> = Var<sub>a</sub>[P(F, a)]</code> reduces the sequence to <strong>244 tokens (5.5&times; fewer attention ops)</strong>:</p>
<div class="eq">
  <em>M</em>(<em>F</em>)<sub><em>h,w</em></sub> &nbsp;=&nbsp; Var<sub><em>a</em> &isin; <em>A</em></sub>[ <em>P</em><sub>spatial</sub>(<em>F</em>, <em>a</em>)<sub><em>h,w</em></sub> ] &nbsp;/&nbsp; max<sub><em>h',w'</em></sub> Var<sub><em>a</em> &isin; <em>A</em></sub>[ <em>P</em><sub>spatial</sub>(<em>F</em>, <em>a</em>)<sub><em>h',w'</em></sub> ] &nbsp;&isin;&nbsp; [0, 1]
</div>

<table>
  <thead>
    <tr>
      <th>v17 Arm (3 Seeds, Exact v14/v16 PushT, RTX 5070 Ti)</th>
      <th class="num">Tokens</th>
      <th class="num">Train (Speedup)</th>
      <th class="num">MPPI (Speedup)</th>
      <th class="num">Open-Loop h=5</th>
      <th class="num">Rot-Stress Ori / Final</th>
      <th class="num">Std-15 Dist %</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>periph_12x12_only</code> (pooled 336px eyes)</td><td class="num">144</td><td class="num"><strong>350.3s (4.14&times;)</strong></td><td class="num"><strong>312.1s (4.73&times;)</strong></td><td class="num">8.23&deg; (0.917)</td><td class="num">56.06% / 35.47&deg; (3/3)</td><td class="num">86.13%</td></tr>
    <tr class="highlight"><td><strong><code>foveated_two_stream</code> (<code>M<sub>periph</sub></code>-steered)</strong></td><td class="num"><strong>244</strong></td><td class="num"><strong>504.2s (2.87&times;)</strong></td><td class="num"><strong>525.3s (2.81&times;)</strong></td><td class="num">36.05&deg; &dagger;</td><td class="num"><strong>76.03% / 19.35&deg; (3/3!)</strong></td><td class="num">84.35%</td></tr>
    <tr><td><code>full_24x24_cf_train</code> (v14/v16 gold ref)</td><td class="num">576</td><td class="num">1,449.3s (1.00&times;)</td><td class="num">1,475.1s (1.00&times;)</td><td class="num"><strong>5.48&deg; (0.925)</strong></td><td class="num">66.34% / 27.17&deg; (3/3)</td><td class="num"><strong>87.11%</strong></td></tr>
  </tbody>
</table>

<p>&dagger;<strong>Post-Run Seam Audit Falsified Our Guess:</strong> Decoding <code>foveated_two_stream</code>'s raw 12&times;12 peripheral stream <code>f<sub>p</sub></code> directly on <code>oracle_probe_12</code> (zero paste seam) still scored <strong>35.25&deg;</strong> (<code>dth_corr = 0.216</code>) vs <code>8.23&deg; / 0.917</code> for <code>periph_12x12_only</code>. Thus the <code>0.5&middot;periph + 1.5&middot;fovea</code> loss intentionally traded away global peripheral orientation while concentrating 3&times; gradient on local contact physics&mdash;outperforming <code>full_24x24</code> on <strong>all 3 seeds</strong> of closed-loop <code>rotation_stress_10</code> (<code>76.3 / 73.1 / 78.7%</code> vs <code>71.1 / 69.8 / 58.1%</code>).</p>

<figure class="compact">
  <img src="{fig2_uri}" alt="v17 Zero-Supervision Fovea Tracking">
  <figcaption><strong>Figure 2: Zero-Supervision Dynamic Fovea Tracking (<code>v17</code>).</strong> Green boxes show the 10&times;10 high-resolution fovea aimed strictly by <code>M<sub>periph</sub></code> across held-out episodes, tightly following the pusher and T-block (76.7% hit rate vs 28.0% wrong-box control) while ignoring all four flickering neon corner distractors.</figcaption>
</figure>

<h2>3. Phase 3B — Weight-Tied Looping, Adaptive Early-Exit &amp; Ensembles (<code>v17B–D</code>)</h2>
<p>Testing Dory-style weight-tied looping on pooled 12&times;12 (144 tokens, sigmoid-gated <code>h<sub>0</sub></code> reinjection, deep supervision <code>[0.15, 0.25, 0.40, 1.00]</code>) revealed a clean separation between <strong>parameter compression (clear win)</strong> and <strong>naive early exit / naive ensembling (cleanly bounded)</strong>:</p>

<table>
  <thead>
    <tr>
      <th>v17B/C/D Arm (3 Seeds, Pooled 12&times;12, RTX 5070 Ti)</th>
      <th class="num">Params</th>
      <th class="num">Rot-10 Time</th>
      <th class="num">OL MAE h=5/10</th>
      <th class="num">Std-15 Dist %</th>
      <th class="num">Rot-Stress Ori &plusmn; SD / Final</th>
      <th class="num">Pass</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>untied_2L_baseline</code></td><td class="num">1.668M</td><td class="num">50.9s</td><td class="num">13.02&deg; / 29.44&deg;</td><td class="num">85.22%</td><td class="num">51.70% &plusmn; 9.00% / 38.99&deg;</td><td class="num">2/3</td></tr>
    <tr><td><code>untied_6L_baseline</code></td><td class="num">4.316M</td><td class="num">124.3s</td><td class="num"><strong>8.11&deg; / 19.03&deg;</strong></td><td class="num">85.84%</td><td class="num">58.89% &plusmn; 19.32% / 33.18&deg;</td><td class="num">2/3</td></tr>
    <tr><td><code>looped_2L_adaptive_exit</code> (~2.34 loops, 31.1% faster)</td><td class="num">1.670M</td><td class="num">115.7s</td><td class="num">12.62&deg; / 27.75&deg;</td><td class="num"><strong>86.97%</strong></td><td class="num">49.70% &plusmn; 22.19% / 40.61&deg;</td><td class="num">1/3 &times;</td></tr>
    <tr class="highlight"><td><strong><code>looped_2L_x3_speedmatch</code> (<code>v17D</code>, 6 eff. layers)</strong></td><td class="num"><strong>1.670M</strong></td><td class="num"><strong>134.5s</strong></td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num"><strong>57.18% &plusmn; 5.92% / 34.57&deg;</strong></td><td class="num"><strong>3/3 &#10003;</strong></td></tr>
    <tr class="highlight"><td><strong><code>looped_2L_x4_always</code> (<code>v17B</code>, 8 eff. layers)</strong></td><td class="num"><strong>1.670M</strong></td><td class="num">166.4s</td><td class="num">10.58&deg; / 22.43&deg;</td><td class="num">85.60%</td><td class="num"><strong>62.06% &plusmn; 17.22% / 30.63&deg;</strong></td><td class="num"><strong>3/3 &#10003;</strong></td></tr>
    <tr><td><code>looped_2L_x4_ensemble3</code> (<code>v17C</code>, 3.15&times; slower)</td><td class="num">5.010M</td><td class="num">523.9s</td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">61.48% (14.95&deg; med.) / 31.10&deg;</td><td class="num">PASS</td></tr>
  </tbody>
</table>

<p><strong>Mechanistic takeaway:</strong> At <strong>2.58&times; fewer parameters</strong>, fixed <em>K</em>=4 beats <code>untied_6L</code> on 3-seed hard rotation (<code>62.1%</code> 3/3 vs <code>58.9%</code> 2/3), and fixed <em>K</em>=3 matches <code>6L</code> wall-clock speed within 8% (<code>134.5s</code> vs <code>124.3s</code>) with <strong>3.3&times; tighter seed variance</strong>. Naive confidence-gated early exit failed hard rotation because contact separation was only <code>+0.112</code> loops (<code>2.315</code> vs <code>2.203</code>) and autoregressive rollouts recycled Loop-2 latents while training strictly fed Loop-4. Naive 3-seed cost averaging nailed 8/10 episodes (<code>14.95&deg;</code> median) yet stalled on two bimodal flip outliers (<code>Ep 2: 141.4&deg;</code>, <code>Ep 6: 66.4&deg;</code>), not justifying <code>3.15&times;</code> latency.</p>

<h2>4. Phase 3C — First Multi-Domain 3D Proof: MuJoCo <code>dm_control</code> Over Unseen Real Photos (<code>v18 / v18B</code>)</h2>
<p>Every physics test in <code>v1–v17D</code> used 2D PushT. <code>v18</code> transferred the exact zero-supervision pipeline (2-frame <code>SpatialViTWM2Frame</code>, intermediate <code>DINOv2</code> Layer 6, <code>336px &rarr; 12&times;12</code>, <code>PCA-96</code>, <code>w<sub>floor</sub>=1.0</code>, <em>H</em>=10 terminal MPPI) onto an <strong>articulated 3D MuJoCo robotic arm (<code>dm_control reacher-hard</code>)</strong> composited over unseen panning real natural photos (<code>frgfm/imagenette</code>). Target dot alpha was set to <code>0.0</code> and every goal image rendered on a completely different unseen photo (zero goal-marker leakage).</p>

<figure class="mid">
  <img src="{fig3_uri}" alt="v18 Zero-Supervision 3D MuJoCo Masks">
  <figcaption><strong>Figure 3: Zero-Supervision 3D MuJoCo Arm Isolation Over Unseen Panning Real Photos (<code>v18</code>).</strong> Top: held-out 3D <code>reacher-hard</code> frames composited over unseen boombox/stereo photos (including high-contrast text and orange speaker trim matching the arm in Ep 27). Bottom: <code>M(F)</code> blacks out the panning real photos (<code>0.0417</code> ratio, <strong>24&times; quieter</strong>) and locks tightly onto the controllable distal forearm/tip.</figcaption>
</figure>

<table>
  <thead>
    <tr>
      <th>Experiment / Suite (3 Seeds)</th>
      <th>Controller</th>
      <th class="num">BG / Arm (&le;0.15)</th>
      <th class="num">Tip / Joint R&sup2; h=5</th>
      <th class="num">Final (Min) cm</th>
      <th class="num">Final (Peak) Red %</th>
      <th class="num">Joint Err</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><code>v18</code> (L4, 20 goals)</td><td><code>std_dinowm_raw_patch</code></td><td class="num">0.0392 &#10003;</td><td class="num">0.916 / 0.869</td><td class="num">16.49 (8.63)</td><td class="num">32.92% (64.89%)</td><td class="num">58.06&deg;</td></tr>
    <tr><td><code>v18</code> (L4, 20 goals)</td><td><code>uniform_cf_mask_mppi</code></td><td class="num">0.0392 &#10003;</td><td class="num">0.916 / 0.869</td><td class="num">9.94 (6.39)</td><td class="num">59.54% (+26.6 pts)</td><td class="num">33.59&deg;</td></tr>
    <tr class="highlight"><td><strong><code>v18</code> (L4, 20 goals)</strong></td><td><strong><code>cf_train_w1_cf_mask_mppi</code></strong></td><td class="num"><strong>0.0417 (24&times;) &#10003;</strong></td><td class="num"><strong>0.931 / 0.905 &#10003;</strong></td><td class="num"><strong>8.80 (5.46)</strong></td><td class="num"><strong>64.18%</strong> (77.78%)&ddagger;</td><td class="num"><strong>27.03&deg;</strong></td></tr>
    <tr class="highlight"><td><strong><code>v18B</code> (A100, <code>fresh_12</code>)</strong></td><td><strong><code>cf_train_w1_undamped</code> (frozen <code>v18</code>)</strong></td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num"><strong>5.00 (2.88)</strong></td><td class="num"><strong>77.97%</strong> (87.32%) &#10003;</td><td class="num"><strong>19.01&deg;</strong></td></tr>
    <tr><td><code>v18B</code> (A100, <code>fresh_12</code>)</td><td><code>cf_train_w1_latent_brake</code></td><td class="num">&mdash;</td><td class="num">&mdash;</td><td class="num">7.51 (5.29)</td><td class="num">66.91% (-11.1 pts)</td><td class="num">29.40&deg;</td></tr>
  </tbody>
</table>

<p>&ddagger;<strong>Honest Gate 3B Near-Miss &amp; Latent-Braking Falsification:</strong> In <code>v18</code>, Gates 1, 2, and 3A (<code>+31.26 pts</code> vs raw DINO-WM) passed <strong>3/3</strong>; Gate 3B missed <code>65.0%</code> by <code>0.82 pts</code> (<code>64.18% &plusmn; 16.36%</code> final vs <code>77.78%</code> peak). In <code>v18B</code> (A100, zero retraining), unconditional terminal latent-velocity braking failed both gates cleanly on the strictly paired <code>heldout_fresh_12</code> suite (<code>77.97% &rarr; 66.91%</code>, <code>-11.07 pts</code>, <code>+10.39&deg;</code> joint error via premature stalling starting at <em>t</em>=4; note <code>v18_orig_20</code> logged <code>init=23.48 cm</code> vs <code>v18</code>'s <code>24.57 cm</code> and is flagged unpaired). Crucially, unmodified undamped <code>v18</code> smashed fresh held-out 3D goals at <strong>77.97% &plusmn; 5.03% (3/3 &gt;73%) and 19.01&deg; joint error</strong>.</p>

<figure class="compact">
  <img src="{fig4_uri}" alt="v18B 3D MuJoCo Settling Curves and Braking Falsification">
  <figcaption><strong>Figure 4: 3D MuJoCo Settling Curves &amp; Unconditional Latent-Braking Falsification (<code>v18B</code>, A100, 3 Seeds).</strong> Top-left: On paired <code>heldout_fresh_12</code>, frozen undamped <code>v18</code> plunges cleanly to <code>5.00 cm</code> (<code>77.97%</code>, 3/3 &gt;73%), while unconditional latent-velocity braking stalls prematurely at <code>7.0–7.5 cm</code> (<code>66.91%</code>). Bottom panels compare final vs peak reduction and overshoot gap vs joint error.</figcaption>
</figure>

<h2>5. Honest Limitations &amp; Next Directions</h2>
<ul>
  <li><strong>Real-Video Rotation Still Partial (<code>v15B</code>):</strong> <code>vit24_l6_cf_train</code> beat <code>static_copy</code> 3/3 on MAE across all 10 steps, but <code>dth_corr_h5 = 0.555 &lt; 0.80</code>; combining foveation (<code>v17</code>) + <code>w<sub>floor</sub>=1.0</code> + Layer 4–6 on real-photo PushT remains open.</li>
  <li><strong>Frozen Backbone &amp; Fixed Camera:</strong> Freezing <code>DINOv2</code> avoids encoder collapse rather than solving from-scratch visual pretraining, and stationary-camera <code>M(F)</code> requires ego-motion factorization for moving cameras.</li>
  <li><strong>Next Engineering Iterations:</strong> Goal-distance-gated terminal braking (fixing <code>v18B</code>'s premature stalling), randomized-exit-depth rollout training (fixing <code>v17B</code>'s early-exit mismatch), and larger 50+ goal suites to shrink contact-flip evaluation variance.</li>
</ul>

<div class="footer-note">
  <strong>Reproducibility (Release <code>v3.0.0</code>):</strong> All Colab notebooks (<code>notebooks/v6..v18b</code>), local RTX 5070 Ti scripts, raw 3-seed CSVs (<code>results/</code>–<code>results_v18b/</code>), and the 24-version chronological lab log (<code>results/JEPA_MASTER_LAB_LOG.md</code>) are publicly archived under the MIT License at <code>https://github.com/zatamite/jepa-anticollapse-research</code> (Zenodo DOI: <code>10.5281/zenodo.25582815</code>).
</div>
</body>
</html>
"""
    Path("paper").mkdir(parents=True, exist_ok=True)
    html_path = Path("paper/paper_build_v3.html").resolve()
    pdf_path = Path("paper/JEPA_Distractor_WorldModels_v3.pdf").resolve()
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
    print(f"Rendered v3.0.0 PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
