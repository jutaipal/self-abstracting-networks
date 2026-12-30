#!/usr/bin/env python3
"""
Unsupervised 247-Song Musical Similarity Graph Community Discovery for METAMOOG MK.I!
=====================================================================================
Zero human-defined style pots:
  1. Builds a symmetric k-NN affinity graph (k=10, RBF kernel) over all 247 real MIDI/DCML songs.
  2. Runs Normalized Spectral Clustering on the Graph Laplacian (K=6 communities, zero labels used!).
  3. Automatically names each discovered community by its dominant real Group (preferring groups,
     falling back to top-2 real Artists if mixed/specific).
  4. Extracts EACH community's REAL empirical top-4 pitch-interval 3-mer Autoseed peaks, real
     offbeat rate, real note density, real chromaticism, real register, and real harmonic character
     directly from its actual MIDI members — exported to `graph_discovered_style_pots.json` for
     direct wiring into METAMOOG MK.I!
"""

import collections
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.cluster import KMeans

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from signed_recursive_autoseed.extract_hit_vs_domain_features import (
    BITMIDI_ROOT,
    FEATURE_NAMES,
    MIDI_DATA_ROOT,
    extract_lead_notes_from_midi,
    extract_lead_notes_from_tsv,
    featurize_melody_events,
)

OUT_DIR = os.path.join(REPO_ROOT, "signed_recursive_autoseed", "results", "autoseed_manifold_instrument")
os.makedirs(OUT_DIR, exist_ok=True)


def load_247_songs_with_artist_and_group() -> List[Dict]:
    """Loads all 247 real songs WITH `(group, artist, filename, notes, feat16)` metadata."""
    specs = [
        ("PopRock", [
            ("Van Halen", f"{BITMIDI_ROOT}/Eddie_Van_Halen/*.mid"),
            ("Slash", f"{BITMIDI_ROOT}/Slash/*.mid"),
            ("Knopfler", f"{BITMIDI_ROOT}/Mark_Knopfler/*.mid"),
            ("Clapton", f"{BITMIDI_ROOT}/Eric_Clapton/*.mid"),
            ("Blackmore", f"{BITMIDI_ROOT}/Ritchie_Blackmore/*.mid"),
            ("Gilmour", f"{BITMIDI_ROOT}/David_Gilmour/*.mid"),
            ("Hendrix", f"{BITMIDI_ROOT}/Jimi_Hendrix/*.mid"),
            ("Page", f"{BITMIDI_ROOT}/Jimmy_Page/*.mid"),
        ]),
        ("ReggaeBlues", [
            ("Bob Marley", f"{BITMIDI_ROOT}/Bob_Marley/*.mid"),
            ("Santana", f"{BITMIDI_ROOT}/Carlos_Santana/*.mid"),
            ("Gary Moore", f"{BITMIDI_ROOT}/Gary_Moore/*.mid"),
            ("B.B. King", f"{BITMIDI_ROOT}/BB_King/*.mid"),
        ]),
        ("MetalShred", [
            ("Iron Maiden", f"{BITMIDI_ROOT}/Iron_Maiden/*.mid"),
            ("Megadeth", f"{BITMIDI_ROOT}/Marty_Megadeth/*.mid"),
            ("Pantera", f"{BITMIDI_ROOT}/Dimebag_Pantera/*.mid"),
            ("Nightwish", f"{BITMIDI_ROOT}/Emppu_Nightwish/*.mid"),
            ("Laiho/COB", f"{BITMIDI_ROOT}/Alexi_Laiho_COB/*.mid"),
            ("Rhoads", f"{BITMIDI_ROOT}/Randy_Rhoads_Ozzy/*.mid"),
            ("Iommi", f"{BITMIDI_ROOT}/Tony_Iommi/*.mid"),
            ("Hammett", f"{BITMIDI_ROOT}/Kirk_Hammett/*.mid"),
        ]),
        ("Classical", [
            ("Mozart", f"{MIDI_DATA_ROOT}/mozart_piano_sonatas/notes/*.notes.tsv"),
            ("Beethoven", f"{MIDI_DATA_ROOT}/beethoven_piano_sonatas/notes/*.notes.tsv"),
            ("Tchaikovsky", f"{MIDI_DATA_ROOT}/tchaikovsky_seasons/notes/*.notes.tsv"),
            ("Wagner", f"{MIDI_DATA_ROOT}/wagner_overtures/notes/*.notes.tsv"),
        ]),
        ("ArcadeVGM", [
            ("Dig Dug", f"{MIDI_DATA_ROOT}/digdug/*.mid"),
            ("VGMIDI", f"{MIDI_DATA_ROOT}/vgmidi/labelled/midi/*.mid"),
        ]),
    ]

    songs = []
    for grp, artist_pats in specs:
        items = []
        for art, pat in artist_pats:
            for p in sorted(glob.glob(pat, recursive=True)):
                items.append((art, p))
        if len(items) > 55:
            rng = np.random.default_rng(42)
            idx = sorted(rng.choice(len(items), size=55, replace=False).tolist())
            items = [items[i] for i in idx]
        for art, p in items:
            notes = extract_lead_notes_from_tsv(p) if p.endswith(".tsv") else extract_lead_notes_from_midi(p)
            if notes is not None:
                real_art = art
                if art == "VGMIDI":
                    real_art = os.path.basename(p).split("_")[0].replace("-", " ").strip()
                songs.append({
                    "group": grp,
                    "artist": real_art,
                    "file": os.path.basename(p),
                    "notes": notes,
                    "feat16": featurize_melody_events(notes),
                })
    return songs


def main():
    t0 = time.time()
    print("=== UNSUPERVISED 247-SONG SIMILARITY GRAPH COMMUNITY DISCOVERY (K=6 POTS) ===", flush=True)
    songs = load_247_songs_with_artist_and_group()
    n = len(songs)
    X = np.vstack([s["feat16"] for s in songs])
    mu = np.mean(X, axis=0)
    sd = np.maximum(np.std(X, axis=0), 1e-8)
    Z = (X - mu) / sd

    # 1. Symmetric k-NN Affinity Graph (k=10, adaptive median bandwidth!)
    sq_d = np.sum((Z[:, None, :] - Z[None, :, :]) ** 2, axis=2)
    sigma2 = float(np.median(sq_d[sq_d > 0])) * 0.45
    W = np.zeros((n, n), dtype=np.float64)
    k_nn = 10
    for i in range(n):
        nbrs = np.argsort(sq_d[i])[1 : k_nn + 1]
        for j in nbrs:
            w_ij = math.exp(-sq_d[i, j] / max(sigma2, 1e-6))
            W[i, j] = max(W[i, j], w_ij)
            W[j, i] = max(W[j, i], w_ij)

    # 2. Normalized Spectral Clustering on Graph Laplacian L_sym = I - D^{-1/2} W D^{-1/2}
    deg = np.sum(W, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-12)))
    L_sym = np.eye(n) - d_inv_sqrt @ W @ d_inv_sqrt
    evals, evecs = np.linalg.eigh(L_sym)
    K = 6
    U = evecs[:, :K]
    U_norm = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    labels = KMeans(n_clusters=K, n_init=40, random_state=42).fit_predict(U_norm)

    # Compute Newman-Girvan Graph Modularity Q!
    m2 = float(np.sum(W))
    Q = 0.0
    for c in range(K):
        idx = np.where(labels == c)[0]
        e_in = float(np.sum(W[np.ix_(idx, idx)]))
        a_c = float(np.sum(deg[idx]))
        Q += (e_in / m2) - (a_c / m2) ** 2

    # 3. Auto-name each Graph Cluster (PREFER GROUPS, fall back to closest artists if no dominant group!)
    GROUP_PRETTY = {
        "PopRock": "Rock / Pop",
        "ReggaeBlues": "Reggae / Blues",
        "MetalShred": "Metal / Shred",
        "Classical": "Classical",
        "ArcadeVGM": "Arcade / VGM",
    }

    clusters_out = []
    # Sort clusters from lowest-chromatic/grooviest to highest-chromatic/classical for clean left-to-right pot layout!
    c_order = sorted(range(K), key=lambda c: float(np.mean(X[labels == c, 12])))  # sorted by chromatic_tension_rate

    for pot_i, c in enumerate(c_order):
        idx = np.where(labels == c)[0]
        members = [songs[i] for i in idx]
        g_cnt = collections.Counter(m["group"] for m in members)
        a_cnt = collections.Counter(m["artist"] for m in members)
        top_g, top_gn = g_cnt.most_common(1)[0]
        top_g_frac = top_gn / len(members)
        top2_g = g_cnt.most_common(2)
        top2_a = [a for a, _ in a_cnt.most_common(2)]

        # Centroid-nearest real member in standardized Z-space (for honest artist fallback & exemplar!)
        c_z = np.mean(Z[idx], axis=0)
        dists = np.linalg.norm(Z[idx] - c_z, axis=1)
        nearest_member = members[int(np.argmin(dists))]

        # Naming rule (strictly matching user request: prefer groups; use closest style/artist if no dominant group!)
        if top_g_frac >= 0.50:
            pot_name = GROUP_PRETTY[top_g]
            sub_tag = f"{', '.join(top2_a)} (n={len(members)})"
        elif len(top2_g) >= 2 and (top2_g[0][1] + top2_g[1][1]) / len(members) >= 0.65:
            g1, g2 = GROUP_PRETTY[top2_g[0][0]], GROUP_PRETTY[top2_g[1][0]]
            pot_name = f"{g1.split('/')[0].strip()} × {g2.split('/')[0].strip()}"
            sub_tag = f"{', '.join(top2_a)} (n={len(members)})"
        else:
            # No group dominates -> name from closest centroid artist + top artist!
            a_near = nearest_member["artist"]
            other_a = next((a for a in top2_a if a != a_near), top2_a[0])
            pot_name = f"{a_near} / {other_a}" if other_a != a_near else a_near
            sub_tag = f"Closest: {a_near} (n={len(members)})"

        # Extract REAL empirical top-4 melodic pitch-interval 3-mer peaks from this cluster's actual MIDIs
        # (filtering trivial flat holds and pure ±12 octave-doubling ping-pong so real melodic hooks emerge!)
        tri_c = collections.Counter()
        for m in members:
            ps = [p for _, p in m["notes"][:240]]
            ivs = np.clip(np.diff(ps), -12, 12)
            for k in range(len(ivs) - 2):
                tri = (int(ivs[k]), int(ivs[k + 1]), int(ivs[k + 2]))
                if all(abs(x) in (0, 12) for x in tri):
                    continue
                tri_c[tri] += 1
        top_3mers = [list(k) for k, _ in tri_c.most_common(4)]
        if not top_3mers:
            top_3mers = [[0, 2, 3], [0, -2, -3], [2, 3, -2], [3, -2, -3]]

        # Real cluster acoustic/structural centroid
        xc = np.mean(X[idx], axis=0)
        # Map dominant real corpus profile to natural acoustic voice
        if top_g == "Classical":
            voice = "harp" if xc[11] > 0.24 else "piano"
        elif top_g == "MetalShred":
            voice = "blues"
        elif top_g == "ArcadeVGM":
            voice = "sid"
        elif top_g == "ReggaeBlues":
            voice = "blues" if "Gary Moore" in top2_a or "Santana" in top2_a else "piano"
        else:
            voice = "moog"

        clusters_out.append({
            "pot_id": f"G{pot_i + 1}",
            "cluster_idx": int(c),
            "name": pot_name,
            "sub": sub_tag,
            "n_songs": int(len(members)),
            "dominant_group": top_g,
            "group_purity": round(float(top_g_frac), 3),
            "top_groups": dict(g_cnt.most_common(3)),
            "top_artists": top2_a,
            "centroid_exemplar": f"{nearest_member['artist']} — {nearest_member['file']}",
            "real_top_3mers": top_3mers,
            "voice": voice,
            "profile": {
                "hook_conc": round(float(xc[1]), 3),
                "rep_rate": round(float(xc[3]), 3),
                "breath_ratio": round(float(xc[4]), 3),
                "offbeat_rate": round(float(xc[8]), 3),
                "stepwise_rate": round(float(xc[9]), 3),
                "wide_leap_rate": round(float(xc[10]), 3),
                "density_nps": round(float(xc[11]), 3),
                "chromatic_rate": round(float(xc[12]), 3),
                "median_midi": int(round(48.0 + float(xc[14]) * 36.0)),
            },
        })

    # Disambiguate if two clusters got the exact same group name (e.g., two Metal or Classical clusters!)
    seen_names = collections.Counter(cl["name"] for cl in clusters_out)
    for cl in clusters_out:
        if seen_names[cl["name"]] > 1:
            cl["name"] = f"{cl['name']} ({cl['top_artists'][0]})"

    print(f"  247-Song Graph Modularity Q = {Q:.3f} across K={K} unsupervised communities:", flush=True)
    for cl in clusters_out:
        pr = cl["profile"]
        print(f"    [{cl['pot_id']}] {cl['name']:26s} | {cl['sub']:30s} | Voice={cl['voice']:5s} | "
              f"Chrom={pr['chromatic_rate']:.2f} | Offbt={pr['offbeat_rate']:.2f} | Leap={pr['wide_leap_rate']:.2f} | "
              f"Top3mer={cl['real_top_3mers'][0]}", flush=True)

    out_p = os.path.join(OUT_DIR, "graph_discovered_style_pots.json")
    with open(out_p, "w") as f:
        json.dump({
            "n_songs": n,
            "k_nn": k_nn,
            "graph_modularity_Q": round(float(Q), 4),
            "pots": clusters_out,
        }, f, indent=2)
    print(f"\nGRAPH STYLE POTS SAVED ({round(time.time() - t0, 1)}s) -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
