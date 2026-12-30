#!/usr/bin/env python3
"""Generates the public CDN HTML5 player for Nested Yngwie-on-Gary-Moore v4 (ASA Thematic & Bursty Fix)."""
import json
import os
import sys

OUT_DIR = os.path.dirname(os.path.abspath(__file__)) + "/results/nested_yngwie_on_moore_v4"


def build_html(asset_sha: str) -> str:
    with open(os.path.join(OUT_DIR, "nested_yngwie_on_moore_v4_summary.json")) as f:
        meta = json.load(f)
    cdn = f"https://cdn.jsdelivr.net/gh/jutaipal/self-abstracting-networks@{asset_sha}/signed_recursive_autoseed/results/nested_yngwie_on_moore_v4"
    raw = f"https://raw.githubusercontent.com/jutaipal/self-abstracting-networks/{asset_sha}/signed_recursive_autoseed/results/nested_yngwie_on_moore_v4"

    cards = []
    cols = ["#10b981", "#f43f5e"]
    for idx, tr in enumerate(meta["tracks"]):
        slug = tr["slug"]
        fm = tr["asa_features"]
        cards.append(f"""
  <div class="card" style="border-left: 4px solid {cols[idx % len(cols)]};">
    <div class="ctitle">{tr["title"]}</div>
    <div class="cdesc">{tr["desc"]}</div>
    <div class="stats">
      <span><strong>{tr["dur_sec"]}s</strong></span>
      <span>Stepwise: <strong>{100*fm["stepwise_rate"]:.1f}%</strong> (was 71.6%!)</span>
      <span>Leaps (3rd/4th): <strong>{100*fm["leap_3to5_rate"]:.1f}%</strong></span>
      <span>Run IOI Smear (CV): <strong>{fm["run_ioi_cv"]:.3f}</strong> (was 0.278!)</span>
      <span>Bursts: <strong>{fm["burst_count"]:.1f}</strong> (was 11.0!)</span>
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
  <title>Nested Yngwie-on-Gary-Moore v4: ASA Thematic &amp; High-Contrast Bursty Flow</title>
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
  <h1>Nested Yngwie-on-Gary-Moore v4: ASA Thematic &amp; High-Contrast Bursty Flow</h1>
  <div class="sub">
    Built directly from our blind ASA audit of v3 against 545 real human guitar solos &mdash; and mastered silky-clean for hi-fi speakers (Ruark Optical):
    (1) Anchored around <strong>ONE hummable recurring 4-note D-minor blues theme</strong> (<code>D&ndash;F&ndash;A&ndash;G&rarr;A cry</code> + repeated-note hooks, recalled an octave higher in Verse 2);
    (2) Replaced 11 even medium hills with <strong>4&ndash;5 asymmetric high-contrast bursts</strong> (tiny 0.5s whip-cracks, leaping pedal firecrackers, 2-bar pure singing blues stretches, and one massive Bar 13&ndash;15 cathedral storm);
    (3) Replaced smooth polynomial rubato smear with <strong>crisp locked rhythmic subdivisions</strong>!
  </div>

  <h2>2 Hi-Fi v4 Tracks (Ruark Optical Ready)</h2>
  {"".join(cards)}

  <h2>Closed-Loop ASA Self-Correction: v3 Synthetic Tells Collapsed Into Human Band</h2>
  <div class="figbox">
    <img src="{cdn}/nested_yngwie_on_moore_v4_asa_fix.png" alt="ASA Closed-Loop Fix v3 to v4" />
  </div>
</body>
</html>
"""


if __name__ == "__main__":
    sha = sys.argv[1]
    out_p = os.path.join(OUT_DIR, "nested_yngwie_on_moore_v4_jukebox.html")
    with open(out_p, "w") as f:
        f.write(build_html(sha))
    print("Wrote", out_p)
