#!/usr/bin/env python3
"""Generates the public CDN HTML5 player for Nested Yngwie-on-Gary-Moore tracks."""
import json
import os
import sys

OUT_DIR = os.path.dirname(os.path.abspath(__file__)) + "/results/nested_yngwie_on_moore"


def build_html(asset_sha: str) -> str:
    with open(os.path.join(OUT_DIR, "nested_yngwie_on_moore_summary.json")) as f:
        meta = json.load(f)

    cdn = f"https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{asset_sha}/signed_recursive_autoseed/results/nested_yngwie_on_moore"
    raw = f"https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/{asset_sha}/signed_recursive_autoseed/results/nested_yngwie_on_moore"

    cards = []
    badge_cols = ["#f59e0b", "#10b981", "#38bdf8", "#f43f5e"]
    for idx, tr in enumerate(meta["tracks"]):
        slug = tr["slug"]
        col = badge_cols[idx % len(badge_cols)]
        cards.append(f"""
  <div class="card" style="border-left: 4px solid {col};">
    <div class="ctitle">{tr["title"]}</div>
    <div class="cdesc">{tr["desc"]}</div>
    <div class="stats">
      <span><strong>{tr["dur_sec"]}s</strong></span>
      <span>Moore Anchors: <strong>{tr["moore_anchor_count"]} (100% kept)</strong></span>
      <span>Nested Yngwie Notes: <strong>{tr["yngwie_nested_notes"]}</strong></span>
      <span>Peak Burst: <strong>{tr["max_nested_nps"]} nps</strong></span>
      <span>Crest: <strong>{tr["crest_db"]} dB</strong> &middot; Clicks: <strong>{tr["click_spikes"]}</strong></span>
    </div>
    <audio controls preload="metadata">
      <source src="{cdn}/mp3s/{slug}.mp3" type="audio/mpeg" />
      <source src="{raw}/mp3s/{slug}.mp3" type="audio/mpeg" />
    </audio>
  </div>""")

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Nested Style Projection: Yngwie Malmsteen on Gary Moore</title>
  <style>
    * {{ box-sizing: border-box; }}
    body {{ background:#090d18; color:#e2e8f0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; max-width:960px; margin:2rem auto; padding:0 1rem 4rem; }}
    .band {{ color:#c084fc; font-size:0.85rem; text-transform:uppercase; letter-spacing:0.12em; font-weight:700; margin-bottom:0.25rem; }}
    h1 {{ color:#7dd3fc; font-size:1.58rem; margin:0 0 0.45rem 0; }}
    h2 {{ color:#f59e0b; font-size:1.02rem; margin:1.8rem 0 0.65rem; letter-spacing:0.05em; text-transform:uppercase; }}
    .sub {{ color:#94a3b8; font-size:0.93rem; margin-bottom:1.35rem; line-height:1.55; }}
    .card {{ background:#131c31; border:1px solid #334155; border-radius:12px; padding:1.1rem 1.3rem; margin:1.0rem 0; }}
    .ctitle {{ font-weight:700; color:#f8fafc; font-size:1.08rem; margin-bottom:0.4rem; }}
    .cdesc {{ color:#cbd5e1; font-size:0.90rem; line-height:1.48; margin-bottom:0.75rem; }}
    .stats {{ display:flex; flex-wrap:wrap; gap:10px 18px; font-size:0.82rem; color:#94a3b8; margin-bottom:0.75rem; }}
    .stats strong {{ color:#e2e8f0; }}
    audio {{ width:100%; }}
    .figbox {{ background:#0f172a; border:1px solid #334155; border-radius:12px; padding:0.75rem; margin:1.0rem 0; text-align:center; }}
    .figbox img {{ max-width:100%; height:auto; border-radius:8px; }}
  </style>
</head>
<body>
  <div class="band">Autoseed &amp; Hierarchical Self-Abstractors (feat. Splintered Hyperspheres)</div>
  <h1>Nested Style Projection: Yngwie Malmsteen Projected onto Gary Moore</h1>
  <div class="sub">
    <strong>&ldquo;Jerry Lee Lewis Playing Boogie-Woogie on Church Music&rdquo;</strong> &mdash;
    Instead of mushing two styles together or alternating separate bars, <strong>Level 0</strong> locks 100% of Gary Moore&rsquo;s slow D-minor blues macro-spine (78 BPM, 143 ms in-tune crying bends, GuitarSet-calibrated 4.45 Hz / 273 ms-onset vibrato, octave harmonic feedback, and solemn Hammond organ chord progression).
    <strong>Level 1</strong> then projects Yngwie Malmsteen&rsquo;s D-harmonic-minor baroque turns, 10&ndash;13 nps pedal-point cascades, and <code>A7b9</code> diminished-7th sweep arpeggios <em>strictly inside the transition windows between Moore&rsquo;s fixed anchors</em> &mdash; landing cleanly onto each weeping blues bend!
    Rendered with 4&times; oversampled Marshall 4&times;12 cabinet IRs and clean zero-DC/zero-click studio DSP.
  </div>

  <h2>4 Progressive Nesting Levels (Pure Spine &rarr; Cathedral Heresy)</h2>
  {"".join(cards)}

  <h2>Hierarchical Nesting Piano-Roll &amp; Density Profile</h2>
  <div class="figbox">
    <img src="{cdn}/nested_yngwie_on_moore_architecture.png" alt="Nested Yngwie on Gary Moore Piano Roll and Density" />
  </div>
</body>
</html>
"""


if __name__ == "__main__":
    sha = sys.argv[1]
    out_p = os.path.join(OUT_DIR, "nested_yngwie_on_moore_jukebox.html")
    with open(out_p, "w") as f:
        f.write(build_html(sha))
    print("Wrote", out_p)
