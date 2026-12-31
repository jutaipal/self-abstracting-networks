#!/usr/bin/env python3
"""
Builds `BLIND MUSIC & DNA-AS-MUSIC QUIZ V1` (`Q01`–`Q10`, Zero Spoilers, Sealed Secret Key).

10 matched-loudness (-16.2 dBFS), zero-cutout, 16-second stereo studio tracks shuffled blindly:
  - 2 Unseen Human Promoters (`E2F1`, `SP1`)
  - 2 Unseen Human Distal Enhancers (`YY1`, `MYC-335 [G]` fresh seed)
  - 2 Nested 3D Chromatin Loops (`SP1 Enhancer ⊃ Promoter`, `E2F1 Enhancer ⊃ Promoter`)
  - 2 Pure Musical `A ⊃ B` Hypertone Studio Compositions (`Edgy Lounge`, `Cathedral Organ ⊃ Boogie`)
  - 2 Controls (`Naive A/C/G/T Nucleotide Lookup` on `E2F1`, `Total Sellout Rank-1 Loop`)

Zero spoilers in filenames (`Q01.mp3`..`Q10.mp3`) or HTML; secret key sealed in
`blind_music_quiz_v1_secret.json` for strict post-rating unblinding & ROC-AUC scoring!
"""
from __future__ import annotations

import base64
import importlib.util
import io
import json
import os
import random
import sys
import time
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

REPO_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/san-signed-recursive"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Load our verified DNA-to-Music & Hypertone Studio modules directly
def _load_mod(name: str, path: str):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m

DNA = _load_mod("dna_mod", os.path.join(REPO_ROOT, "signed_recursive_autoseed", "compose_dna_to_music_self_abstraction.py"))
HSS = DNA.HSS
SR = HSS.SR

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "blind_music_dna_quiz_v1")
AUDIO_DIR = os.path.join(OUT_DIR, "audio")
os.makedirs(AUDIO_DIR, exist_ok=True)


def _export_blind_clip(stereo: np.ndarray, blind_id: str, max_s: float = 16.5) -> Dict[str, Any]:
    st = HSS.add_stereo_hall_reverb(stereo, wet=0.20)
    # Trim leading/trailing dead air cleanly so every blind track is continuous wall-to-wall audio
    env_mag = np.max(np.abs(st), axis=1)
    nz = np.where(env_mag > 0.004)[0]
    if len(nz) > SR:
        st = st[max(0, int(nz[0]) - int(0.02 * SR)) : min(len(st), int(nz[-1]) + int(0.18 * SR))]
    n_max = min(len(st), int(round(max_s * SR)))
    st = st[:n_max].copy()
    fade_n = min(len(st), int(0.35 * SR))
    fade = np.linspace(1.0, 0.0, fade_n) ** 1.5
    st[-fade_n:, 0] *= fade
    st[-fade_n:, 1] *= fade

    st[:, 0] = HSS._hpf(st[:, 0], 28.0, order=2)
    st[:, 1] = HSS._hpf(st[:, 1], 28.0, order=2)
    rms = float(np.sqrt(np.mean(st * st) + 1e-12))
    gain = min(3.5, 0.155 / max(rms, 1e-6))
    st = np.tanh(st * gain * 1.05) / 1.05
    pk = float(np.max(np.abs(st)) + 1e-9)
    if pk > 0.89:
        st *= (0.89 / pk)

    body = st[: max(SR, len(st) - int(0.45 * SR))]
    win = int(0.10 * SR)
    cutouts = int(sum(1 for i in range(len(body) // win) if float(np.sqrt(np.mean(body[i * win : (i + 1) * win] ** 2))) < 0.0025))
    mp3_p = os.path.join(AUDIO_DIR, f"{blind_id}.mp3")
    sf.write(mp3_p, st.astype(np.float32), SR, format="MP3", subtype="MPEG_LAYER_III")
    return dict(
        mp3=f"audio/{blind_id}.mp3",
        duration_s=round(len(st) / float(SR), 1),
        cutouts=cutouts,
    )


def _render_hypertone_8bar(studio: Any, params: Dict[str, Any]) -> np.ndarray:
    """Renders 2 consecutive 4-bar phrases (~16s) from HYPERTONE STUDIO spliced at exact bar-4 boundary."""
    bpm = float(params.get("bpm", 112.0))
    n_4bar = int(round(16.0 * 60.0 / bpm * SR))
    p1 = dict(params); p1["phrase_idx"] = 0
    p2 = dict(params); p2["phrase_idx"] = 1
    r1 = studio.render_4bar_phrase(p1)
    r2 = studio.render_4bar_phrase(p2)
    a1, _ = sf.read(io.BytesIO(base64.b64decode(r1["wav_b64"])), dtype="float64")
    a2, _ = sf.read(io.BytesIO(base64.b64decode(r2["wav_b64"])), dtype="float64")
    # Overlap-add a1's natural tail cleanly across the start of a2 at exact bar-4!
    total = max(len(a1), n_4bar + len(a2))
    out = np.zeros((total, 2), dtype=np.float64)
    out[: len(a1)] += a1
    out[n_4bar : n_4bar + len(a2)] += a2
    return out[: min(total, 2 * n_4bar + int(0.35 * SR))]


def build_quiz_html(cards: List[Dict[str, Any]]) -> str:
    rows = ""
    for c in cards:
        bid = c["blind_id"]
        rows += f"""
        <div class="card" data-id="{bid}">
          <div class="c-head">
            <span class="cid">{bid}</span>
            <span class="cmeta">{c['duration_s']}s &middot; Matched -16 dBFS Stereo</span>
          </div>
          <audio controls preload="metadata" src="{c['mp3']}" style="width:100%;margin:8px 0;"></audio>
          <div class="q-row">
            <label>Musicality / Quality: <strong id="mv-{bid}">50%</strong></label>
            <input type="range" min="0" max="100" step="5" value="50" id="ms-{bid}" oninput="document.getElementById('mv-{bid}').textContent=this.value+'%'; updateSummary();" />
          </div>
          <div class="guess-row" id="gr-{bid}">
            <span class="glbl">Best Guess:</span>
            <button type="button" class="gbtn" data-g="PROMOTER">DNA Promoter</button>
            <button type="button" class="gbtn" data-g="ENHANCER">DNA Enhancer</button>
            <button type="button" class="gbtn" data-g="LOOP">DNA Loop (A⊃B)</button>
            <button type="button" class="gbtn" data-g="MUSIC">Pure Music</button>
            <button type="button" class="gbtn" data-g="CONTROL">Control / Sellout</button>
          </div>
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Blind Audio Quiz V1 — Human DNA vs. Chromatin Loops vs. Music vs. Controls (Q01–Q10)</title>
<style>
  :root {{ --bg:#10120f; --panel:#1a1e18; --brass:#e0be78; --ink:#ebe6d8; --dim:#989384; --amber:#f59e0b; --cyan:#38bdf8; --green:#4ade80; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; padding:22px 14px 48px; background:radial-gradient(circle at 50% 0%, #20261d 0%, #0d0f0c 70%); color:var(--ink); font-family:"Courier New", monospace; display:flex; justify-content:center; }}
  .wrap {{ width:100%; max-width:980px; }}
  .hero {{ background:#181c16; border:2px solid #4a5244; border-radius:9px; padding:16px 20px; margin-bottom:16px; }}
  .hero h1 {{ margin:0; color:var(--brass); font-size:19px; }}
  .hero p {{ margin:8px 0 0; font-size:12px; color:#cfc9b8; line-height:1.55; }}
  .grid {{ display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:12px; }}
  @media (max-width:740px) {{ .grid {{ grid-template-columns:minmax(0, 1fr); }} }}
  .card {{ background:var(--panel); border:1px solid #384034; border-radius:8px; padding:12px 14px; }}
  .c-head {{ display:flex; justify-content:space-between; align-items:center; }}
  .cid {{ font-size:15px; font-weight:900; color:var(--brass); }}
  .cmeta {{ font-size:9.5px; color:var(--dim); }}
  .q-row {{ margin:6px 0; font-size:11px; }}
  .q-row input[type=range] {{ width:100%; margin-top:4px; }}
  .guess-row {{ display:flex; flex-wrap:wrap; gap:5px; align-items:center; margin-top:7px; }}
  .glbl {{ font-size:10px; color:var(--dim); margin-right:3px; }}
  .gbtn {{ background:#131612; color:#d2ccb9; border:1px solid #444d3e; border-radius:4px; padding:5px 7px; font-family:inherit; font-size:9.5px; font-weight:800; cursor:pointer; }}
  .gbtn.active {{ background:#9b7a38; border-color:#e7ca88; color:#13110d; }}
  .export-box {{ margin-top:16px; background:#141813; border:2px solid #485042; border-radius:8px; padding:14px; }}
  textarea {{ width:100%; height:78px; background:#0d0f0c; color:var(--green); border:1px solid #3c4438; border-radius:5px; padding:8px; font-family:inherit; font-size:11px; }}
  .copy-btn {{ margin-top:8px; background:#166534; color:#fff; border:1px solid var(--green); border-radius:5px; padding:8px 14px; font-family:inherit; font-size:11px; font-weight:900; cursor:pointer; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <h1>BLIND AUDIO QUIZ V1 &mdash; DNA AS MUSIC vs. PURE MUSIC vs. CONTROLS (Q01&ndash;Q10)</h1>
    <p>
      10 completely blind, loudness-matched stereo tracks (zero spoilers!). Mixed inside:
      <strong>unseen human Promoters</strong>, <strong>unseen human Distal Enhancers</strong>,
      <strong>3D Chromatin Loops (Enhancer &sup; Promoter)</strong>, <strong>Pure HYPERTONE Music</strong>,
      and <strong>Controls (Naive A/C/G/T lookup &amp; Total Sellout)</strong>.<br/>
      Rate musicality (0&ndash;100%) and pick your best guess for each track, then copy the rating string back to unblind &amp; score!
    </p>
  </div>
  <div class="grid">{rows}</div>
  <div class="export-box">
    <div style="font-size:11px;font-weight:900;color:var(--brass);margin-bottom:6px;">YOUR BLIND RATINGS (Paste back to unblind &amp; compute ROC-AUC + confusion matrix):</div>
    <textarea id="outTxt" readonly></textarea>
    <button type="button" class="copy-btn" id="btnCopy">&#128203; COPY RATINGS STRING</button>
    <span id="copyStat" style="font-size:10.5px;color:var(--cyan);margin-left:10px;"></span>
  </div>
</div>
<script>
const guesses = {{}};
document.querySelectorAll(".guess-row").forEach(row => {{
  const bid = row.id.replace("gr-", "");
  row.querySelectorAll(".gbtn").forEach(btn => {{
    btn.addEventListener("click", () => {{
      row.querySelectorAll(".gbtn").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      guesses[bid] = btn.dataset.g;
      updateSummary();
    }});
  }});
}});
function updateSummary() {{
  const parts = [];
  for (let i = 1; i <= 10; i++) {{
    const bid = "Q" + String(i).padStart(2, "0");
    const v = document.getElementById("ms-" + bid).value;
    const g = guesses[bid] || "?";
    parts.push(`${{bid}}=${{v}}%[${{g}}]`);
  }}
  document.getElementById("outTxt").value = "MUSIC_QUIZ_V1_RATINGS: " + parts.join(", ");
}}
document.getElementById("btnCopy").addEventListener("click", () => {{
  const ta = document.getElementById("outTxt");
  ta.select();
  navigator.clipboard.writeText(ta.value).catch(() => document.execCommand("copy"));
  document.getElementById("copyStat").textContent = "Copied!";
}});
updateSummary();
</script>
</body>
</html>
"""
    out_p = os.path.join(OUT_DIR, "blind_music_dna_quiz_v1.html")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(html)
    return out_p


def main():
    t0 = time.time()
    print("=== BUILDING BLIND MUSIC & DNA-AS-MUSIC QUIZ V1 (Q01-Q10) ===", flush=True)
    corpus, prom_by_gene, enh_by_id = DNA.load_real_human_dna_corpus()
    audit = DNA.run_dna_self_abstraction_audit(corpus)
    studio = HSS.HypertoneStudioEngine()
    myc335 = json.load(open(os.path.join(DNA.OUT_DIR, "myc335_grch38_real.json")))

    # Prepare 10 genuinely distinct items (8 unseen genomic / music + 2 controls)
    e2f1_p = DNA.dna_to_bar_controls(DNA.extract_dna_sequence_representation(prom_by_gene["E2F1"]["seq"], n_windows=8), audit, relax=0.18)
    e2f1_e = DNA.dna_to_bar_controls(DNA.extract_dna_sequence_representation(enh_by_id["E2F1_EH38E2107873"]["seq"], n_windows=8), audit, relax=0.18)
    sp1_p = DNA.dna_to_bar_controls(DNA.extract_dna_sequence_representation(prom_by_gene["SP1"]["seq"], n_windows=8), audit, relax=0.18)
    sp1_e = DNA.dna_to_bar_controls(DNA.extract_dna_sequence_representation(enh_by_id["SP1_EH38E1613570"]["seq"], n_windows=8), audit, relax=0.18)
    yy1_e = DNA.dna_to_bar_controls(DNA.extract_dna_sequence_representation(enh_by_id["YY1_EH38E1742206"]["seq"], n_windows=8), audit, relax=0.18)
    m335_g = DNA.dna_to_bar_controls(DNA.extract_dna_sequence_representation(myc335["seq_400bp_G_risk"], n_windows=8), audit, relax=0.18)

    items = [
        ("PROMOTER", "Human E2F1 Core Promoter (unseen)", lambda: DNA.render_dna_track(e2f1_p, mode="promoter", bpm=108.0, seed=9101)[0]),
        ("PROMOTER", "Human SP1 Core Promoter (unseen)", lambda: DNA.render_dna_track(sp1_p, mode="promoter", bpm=110.0, seed=9102)[0]),
        ("ENHANCER", "Human YY1 Distal Enhancer EH38E1742206 (unseen)", lambda: DNA.render_dna_track(yy1_e, mode="enhancer", bpm=96.0, seed=9201)[0]),
        ("ENHANCER", "Human MYC-335 Super-Enhancer rs6983267 [G] (fresh 8-bar window)", lambda: DNA.render_dna_track(m335_g, mode="enhancer", bpm=98.0, seed=9202)[0]),
        ("LOOP", "SP1 Distal Enhancer (+95kb) ⊃ SP1 Promoter Chromatin Loop", lambda: DNA.render_dna_track(sp1_p, mode="chromatin_loop", nest_ctrl=sp1_e, bpm=108.0, seed=9301)[0]),
        ("LOOP", "E2F1 Distal Enhancer (+7.5kb) ⊃ E2F1 Promoter Chromatin Loop", lambda: DNA.render_dna_track(e2f1_p, mode="chromatin_loop", nest_ctrl=e2f1_e, bpm=106.0, seed=9302)[0]),
        ("MUSIC", "HYPERTONE Studio: Edgy Lounge Big Band (Pure Music)", lambda: _render_hypertone_8bar(studio, {"preset": "lounge", "bpm": 112, "relax": 0.15, "hit": 0.35, "edgy": 0.68, "live": 0.65, "nest_depth": 0.55})),
        ("MUSIC", "HYPERTONE Studio: Cathedral Organ ⊃ Boogie Keys (Pure Music)", lambda: _render_hypertone_8bar(studio, {"preset": "organ_boogie", "bpm": 118, "relax": 0.18, "hit": 0.40, "edgy": 0.62, "live": 0.72, "nest_depth": 0.78})),
        ("CONTROL", "Naive A=C, C=D, G=E, T=G Nucleotide Lookup (Human E2F1 Promoter)", lambda: DNA.render_naive_acgt_control(prom_by_gene["E2F1"]["seq"], n_notes=64, bpm=112.0)),
        ("CONTROL", "HYPERTONE Total Sellout (Rank-1 Collapse Control)", lambda: _render_hypertone_8bar(studio, {"preset": "lounge", "bpm": 118, "relax": 0.0, "hit": 1.0, "edgy": 0.0, "live": 0.0, "nest_depth": 0.0, "sellout": True})),
    ]

    rng = random.Random(20270101)
    rng.shuffle(items)

    secret_rows = []
    public_cards = []
    for idx, (cat, desc, fn) in enumerate(items, start=1):
        bid = f"Q{idx:02d}"
        st = fn()
        meta = _export_blind_clip(st, bid, max_s=17.0)
        public_cards.append(dict(blind_id=bid, mp3=meta["mp3"], duration_s=meta["duration_s"]))
        secret_rows.append(dict(blind_id=bid, category=cat, description=desc, duration_s=meta["duration_s"], cutouts=meta["cutouts"]))
        assert meta["cutouts"] == 0, f"Cutout detected in {bid}!"

    with open(os.path.join(OUT_DIR, "blind_music_quiz_v1_secret.json"), "w") as f:
        json.dump({"quiz": "BLIND_MUSIC_DNA_QUIZ_V1", "items": secret_rows}, f, indent=2)

    html_p = build_quiz_html(public_cards)
    print(f"BUILT ZERO-SPOILER QUIZ (10/10 Cut=0) -> {html_p} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
