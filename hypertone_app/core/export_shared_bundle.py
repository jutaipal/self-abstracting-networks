#!/usr/bin/env python3
"""
Exports ONE canonical cross-platform `hypertone_bundle.json` consumed identically by:
  - Desktop macOS / Windows (`hypertone_app/desktop/hypertone_desktop.py`)
  - Mobile Android / iPhone Capacitor + Offline PWA (`hypertone_app/www/`)
  - Portable C++17 / JUCE AU-VST3-AUv3 DSP core (`hypertone_app/cpp_core/`)

Unifies the empirically discovered 6-Pot Music Graph (`Q=0.501`), 3-Level Dual Autoseed
Codec (`2.586 b/note`), `LIVE!` vector (`88.3°`), calibrated Σ⁻¹ projection parameters,
and our real human `MYC-335` / `MYC` Promoter DNA presets!
"""
from __future__ import annotations

import json
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
INST_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument")
DNA_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "dna_to_music_self_abstraction")


def main() -> str:
    pots = json.load(open(os.path.join(INST_DIR, "graph_discovered_style_pots.json")))
    codec = json.load(open(os.path.join(INST_DIR, "autoseed_codec_tables.json")))
    live = json.load(open(os.path.join(INST_DIR, "live_vector_audit.json")))
    dna_p = os.path.join(DNA_DIR, "dna_to_music_audit.json")
    dna_meta = json.load(open(dna_p))["dna_audit"] if os.path.exists(dna_p) else None

    bundle = {
        "schema_version": "hypertone-core-1.0",
        "graph_pots": pots,
        "dual_codec": codec,
        "live_vector": {
            "angle_to_hit_deg": live.get("angle_to_hit_deg", 88.3),
            "top_loadings": live.get("top_loadings", [])[:6],
        },
        "sigma_inv_projection": {
            "control_names": ["hit", "edgy", "live", "nest_amt"],
            "center": [0.35, 0.55, 0.55, 0.50],
            "radius_cap": 2.1,
            "default_relax": 0.20,
        },
        "presets": [
            {
                "id": "lounge_bigband",
                "name": "Edgy Lounge Big Band (Default)",
                "bpm": 112,
                "hostW": [0.25, 0.15, 0.85, 0.20, 0.10, 0.55],
                "nestW": [0.15, 0.65, 0.20, 0.45, 0.15, 0.70],
                "nestAmt": 0.58, "hit": 0.35, "edgy": 0.68, "live": 0.62, "relax": 0.20,
            },
            {
                "id": "myc335_loop",
                "name": "MYC-335 (G) ⊃ MYC Promoter (335kb DNA Loop)",
                "bpm": 108,
                "hostW": [0.15, 0.80, 0.35, 0.60, 0.15, 0.25],
                "nestW": [0.70, 0.20, 0.85, 0.25, 0.20, 0.75],
                "nestAmt": 0.82, "hit": 0.22, "edgy": 0.78, "live": 0.70, "relax": 0.18,
            },
            {
                "id": "organ_boogie",
                "name": "Cathedral Organ ⊃ Boogie Keys",
                "bpm": 124,
                "hostW": [0.10, 0.90, 0.15, 0.75, 0.10, 0.15],
                "nestW": [0.85, 0.15, 0.25, 0.15, 0.80, 0.45],
                "nestAmt": 0.78, "hit": 0.42, "edgy": 0.65, "live": 0.74, "relax": 0.22,
            },
            {
                "id": "crystal_ji",
                "name": "Pure Just-Intonation Crystal",
                "bpm": 92,
                "hostW": [0.10, 0.30, 0.20, 0.95, 0.20, 0.10],
                "nestW": [0.10, 0.25, 0.40, 0.90, 0.15, 0.20],
                "nestAmt": 0.45, "hit": 0.12, "edgy": 0.76, "live": 0.48, "relax": 0.10,
            },
        ],
        "dna_bridge": {
            "oof_promoter_vs_enhancer_auc": dna_meta["oof_prom_vs_enh_auc"] if dna_meta else None,
            "featured_locus": "MYC-335 (GRCh38 chr8:127,401,060 rs6983267 G/T)",
        },
    }
    out_p = os.path.join(SCRIPT_DIR, "hypertone_bundle.json")
    with open(out_p, "w", encoding="utf-8") as f:
        json.dump(bundle, f, separators=(",", ":"))
    print(f"Exported shared HYPERTONE bundle -> {out_p} ({os.path.getsize(out_p) / 1024:.1f} KB)")
    return out_p


if __name__ == "__main__":
    main()
