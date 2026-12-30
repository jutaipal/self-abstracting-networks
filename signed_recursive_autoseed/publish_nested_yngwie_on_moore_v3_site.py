#!/usr/bin/env python3
"""Generates the public CDN HTML5 player for Nested Yngwie-on-Gary-Moore v3 (Organic Continuous Flow)."""
import json
import os
import sys

OUT_DIR = os.path.dirname(os.path.abspath(__file__)) + "/results/nested_yngwie_on_moore_v3"


def build_html(asset_sha: str) -> str:
    with open(os.path.join(OUT_DIR, "nested_yngwie_on_moore_v3_summary.json")) as f:
        meta = json.load(f)

    cdn = f"https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{asset_sha}/signed_recursive_autoseed/results/nested_yngwie_on_moore_v3"
    raw = f"https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/{asset_sha}/signed_recursive_autoseed/results/nested_yngwie_on_moore_v3"

    cards = []
    badge_cols = ["#10b981", "#38bdf8", "#f43f5e"]
    for idx, tr in enumerate(meta["tracks"]):
        slug = tr["slug"]
        col = badge_cols[idx % len(badge_cols)]
        cards.append(f"""
  <div class="card" style="border-left: 4px solid {col};">
    <div class="ctitle">{tr["title"]}</div>
    <div class="cdesc">{tr["desc"]}</div>
    <div class="stats">
      <span><strong>{tr["dur_sec"]}s</strong></span>
      <span>Unified Guitar Rig: <strong>1</strong></span>
      <span>Cross-Barline Phrases: <strong>{tr["cross_barline_phrases"]}</strong></span>
      <span>Breathing Rests: <strong>{tr["breathing_rests"]}</strong></span>
      <span>Smooth Speed Transitions: <strong>{tr["smooth_tempo_transitions_pct"]}%</strong></span>
      <span>Scale Lock: <strong>{tr["chord_scale_lock_pct"]}%</strong> &middot; Peak: <strong>{tr["peak_instant_nps"]} nps</strong> &middot; Clicks: <strong>{tr["click_spikes"]}</strong></span>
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
  <title>Nested Yngwie-on-Gary-Moore v3: Organic Continuous One-Guitar Flow</title>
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
  <h1>Nested Yngwie-on-Gary-Moore v3: Organic Continuous One-Guitar Flow</h1>
  <div class="sub">
    <strong>Eliminating Bar-by-Bar Segmentation:</strong>
    (1) <strong>ONE continuous guitar voice &amp; ONE unified 4&times;-oversampled Marshall Plexi rig</strong> (no more switching amp rigs or panning left/right at the seam!);
    (2) <strong>Multi-bar cross-barline phrase arcs + real breathing rests</strong> (breaking the rigid beat-0 <code>[BEND | SHRED]</code> metronome &mdash; bends land organically mid-bar or across barlines, and climaxes ring out into real silence!);
    (3) <strong>Smooth rhythmic acceleration &amp; deceleration</strong> (8th/triplet blues phrasing organically blooming into flowing 16th baroque lines &amp; <code>A7b9</code> <code>C#dim7</code> sweeps);
    (4) <strong>100% per-bar chord-scale lock</strong> preserved from v2!
  </div>

  <h2>3 Continuous One-Guitar v3 Tracks</h2>
  {"".join(cards)}

  <h2>Continuous Melodic Ribbon &amp; Smooth Local Density Envelope</h2>
  <div class="figbox">
    <img src="{cdn}/nested_yngwie_on_moore_v3_flow.png" alt="Nested Yngwie on Gary Moore v3 Organic Continuous Flow" />
  </div>
</body>
</html>
"""


if __name__ == "__main__":
    sha = sys.argv[1]
    out_p = os.path.join(OUT_DIR, "nested_yngwie_on_moore_v3_jukebox.html")
    with open(out_p, "w") as f:
        f.write(build_html(sha))
    print("Wrote", out_p)
