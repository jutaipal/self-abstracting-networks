#!/usr/bin/env python3
"""
Zero-Leakage Loader for Real Experimental Layer-1 & Layer-2 Human Biophysical Priors:
  - Layer 1: 160 unique human TFs from TFin3D atlas_v03 (Tier 1-3 PDB + 23 Tier-4 Boltz-2)
  - Layer 2A: Real PDB 1KX5 crystal nucleosome clash & pioneer-relief profiles (nucleosome_159tf_clash_atlas.json)
  - Layer 2B: Sparse real experimental CAP-SELEX heterodimer graph (Jolma 2015 + Xie 2025, 1,898 rows / 1,334 pairs):
      * 119 exact TF-TF heterodimer pairs present in the 160-TF human atlas
      * Heterotypic structural family-pair propensity (strictly excluding same-family self-competition!)
      * Exact experimental spacing metadata for the 80 aligned CAP-SELEX motifs

Strictly in vitro / structural priors — zero cellular MPRA label information.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ATLAS_DIR = Path("/workspace/TFin3D/pfmc2/atlas_v03")
META_PATH = Path("/workspace/TFin3D/pfmc2/.tier4_cache/metadata.tsv")
CAP_BENCH_PATH = Path("/workspace/TFin3D/pfmc2/capselex_pilot/capselex_benchmark.json")
NUC_ATLAS_PATH = Path("/home/agy/.gemini/antigravity-cli/scratch/biophys/TFin3D/pfmc2/atlas_v03/nucleosome_159tf_clash_atlas.json")


def _parse_pfmc2_pwm(pfmc2_path: Path) -> np.ndarray:
    """Parse rows 1-4 (A, C, G, T PFM) of a numbers-only .pfmc2 file into centered log-odds PWM (4, W)."""
    rows = []
    with pfmc2_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append([float(x) for x in line.split("\t")])
            if len(rows) == 4:
                break
    pfm = np.asarray(rows, dtype=np.float64)
    assert pfm.shape[0] == 4 and pfm.shape[1] >= 4, f"Bad PFM shape {pfm.shape} in {pfmc2_path}"
    probs = (pfm + 0.5) / (pfm.sum(axis=0, keepdims=True) + 2.0)
    pwm = np.log(np.clip(probs, 1e-4, 1.0) / 0.25)
    pwm = pwm - pwm.mean(axis=0, keepdims=True)
    return pwm.astype(np.float32)


def load_real_160tf_and_l2_priors() -> Dict:
    """
    Returns dictionary containing:
      - tf_names     : list[str] (M=160)
      - families     : list[str] (M=160)
      - tiers        : list[int] (M=160)
      - pwms         : list[np.ndarray (4, W_m)]
      - s_max        : np.ndarray (M,) max log-odds score per TF
      - u_pioneer    : np.ndarray (M,) 1KX5 nucleosome-eviction / pioneer score (mean=1.0)
      - c_clash      : np.ndarray (M,) 1KX5 core nucleosome clash sensitivity in [0, 1]
      - cap_edges    : np.ndarray (E, 2) int64 exact CAP-SELEX TF-TF pair indices (i < j)
      - cap_weights  : np.ndarray (E,) float32 experimental log-count evidence weights
      - J_cap_exact  : np.ndarray (M, M) float32 sparse symmetric normalized exact CAP-SELEX adjacency
      - J_cap_fam    : np.ndarray (M, M) float32 heterotypic CAP-SELEX family-pair adjacency (zero diagonal & zero same-family!)
    """
    # 1. Load 160 unique human TFs prioritizing lowest tier (1 -> 2 -> 3 -> 4), then widest core
    idx_path = ATLAS_DIR / "atlas_v03_index.tsv"
    best: Dict[str, dict] = {}
    with idx_path.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            tf = r["tf"].upper()
            tier = int(r["tier"])
            p = ATLAS_DIR / r["pfmc2_relpath"]
            if not p.exists():
                continue
            cand = {
                "tf": tf,
                "tier": tier,
                "family": r["family"].strip(),
                "path": p,
                "width": int(r["width"]),
                "is_sym": int(r.get("is_sym_rep", 1)),
            }
            if tf not in best or (tier, -cand["is_sym"], -cand["width"]) < (
                best[tf]["tier"], -best[tf]["is_sym"], -best[tf]["width"]
            ):
                best[tf] = cand

    tf_names = sorted(best.keys())
    tf_to_idx = {tf: i for i, tf in enumerate(tf_names)}
    M = len(tf_names)
    families = [best[tf]["family"] for tf in tf_names]
    tiers = [best[tf]["tier"] for tf in tf_names]
    pwms = [_parse_pfmc2_pwm(best[tf]["path"]) for tf in tf_names]
    s_max = np.asarray([float(np.sum(np.max(p, axis=0))) for p in pwms], dtype=np.float32)

    # 2. Load real PDB 1KX5 nucleosome clash atlas (maps 159 motifs -> TF-level pioneer & clash scores)
    nuc_by_tf: Dict[str, List[dict]] = {}
    if NUC_ATLAS_PATH.exists():
        nuc_data = json.load(NUC_ATLAS_PATH.open())
        for e in nuc_data.get("entries", []):
            nuc_by_tf.setdefault(e["tf"].upper(), []).append(e)

    # Default neutral values for the ~23 Tier-4 TFs absent from the 159-motif 1KX5 file (use family mean if available!)
    fam_clash: Dict[str, List[float]] = {}
    fam_pio: Dict[str, List[float]] = {}
    raw_clash = {}
    raw_pio = {}
    for tf, elist in nuc_by_tf.items():
        mc = float(np.mean([e["mean_clash_core"] for e in elist]))
        minc = float(np.mean([e["min_clash_core"] for e in elist]))
        peel = float(np.mean([e["peel_relief_outer36"] for e in elist]))
        # Pioneer score: binds nucleosome surface (low min_clash_core) + relieves clash on outer-arm peel
        pio = max(0.05, (1.0 - min(1.0, minc)) + 1.5 * max(0.0, peel))
        raw_clash[tf] = mc
        raw_pio[tf] = pio
        if tf in best:
            fam = best[tf]["family"]
            fam_clash.setdefault(fam, []).append(mc)
            fam_pio.setdefault(fam, []).append(pio)

    global_clash = float(np.mean(list(raw_clash.values()))) if raw_clash else 0.35
    global_pio = float(np.mean(list(raw_pio.values()))) if raw_pio else 1.0

    c_clash = np.zeros(M, dtype=np.float32)
    u_pioneer = np.zeros(M, dtype=np.float32)
    n_nuc_direct = 0
    for i, tf in enumerate(tf_names):
        if tf in raw_clash:
            c_clash[i] = raw_clash[tf]
            u_pioneer[i] = raw_pio[tf]
            n_nuc_direct += 1
        elif families[i] in fam_clash:
            c_clash[i] = float(np.mean(fam_clash[families[i]]))
            u_pioneer[i] = float(np.mean(fam_pio[families[i]]))
        else:
            c_clash[i] = global_clash
            u_pioneer[i] = global_pio

    # Normalize c_clash into [0, 1] (0 = solvent-face pioneer, 1 = sterically excluded gyre-clasher)
    c_min, c_max = float(c_clash.min()), float(c_clash.max())
    c_clash = np.clip((c_clash - c_min) / max(c_max - c_min, 1e-6), 0.0, 1.0).astype(np.float32)
    # Min-max stretch u_pioneer into [0.2, 2.0] and normalize mean to 1.0 so pioneers genuinely dominate!
    p_min, p_max = float(u_pioneer.min()), float(u_pioneer.max())
    u_pioneer = 0.2 + 1.8 * np.clip((u_pioneer - p_min) / max(p_max - p_min, 1e-6), 0.0, 1.0)
    u_pioneer = (u_pioneer / max(float(u_pioneer.mean()), 1e-6)).astype(np.float32)

    # 3. Load ALL 1,898 real experimental CAP-SELEX rows from metadata.tsv
    pair_counts: Dict[Tuple[int, int], float] = {}
    fam_pair_counts: Dict[Tuple[str, str], float] = {}
    if META_PATH.exists():
        with META_PATH.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                exp = (r.get("experiment") or "").upper()
                sym = (r.get("symbol") or "").upper()
                if "CAP" not in exp and not ("_" in sym and len(sym.split("_")) == 2):
                    continue
                parts = sym.split("_")
                if len(parts) != 2:
                    continue
                a, b = parts[0].strip(), parts[1].strip()
                if a == b:
                    continue
                # Extract family pair from metadata if available
                fams_raw = [x.strip() for x in (r.get("family") or "").split("_") if x.strip()]
                if len(fams_raw) == 2 and fams_raw[0] != fams_raw[1]:
                    fp = tuple(sorted(fams_raw))
                    fam_pair_counts[fp] = fam_pair_counts.get(fp, 0.0) + 1.0
                if a in tf_to_idx and b in tf_to_idx:
                    ia, ib = sorted((tf_to_idx[a], tf_to_idx[b]))
                    pair_counts[(ia, ib)] = pair_counts.get((ia, ib), 0.0) + 1.0
                    fa, fb = families[ia], families[ib]
                    if fa != fb and fa and fb:
                        fp2 = tuple(sorted((fa, fb)))
                        fam_pair_counts[fp2] = fam_pair_counts.get(fp2, 0.0) + 1.0

    # Also boost exact CAP-SELEX edges that passed 3D alignment in capselex_benchmark.json
    if CAP_BENCH_PATH.exists():
        cb = json.load(CAP_BENCH_PATH.open())
        for am in cb.get("aligned_motifs", []):
            a, b = am["tf1"].upper(), am["tf2"].upper()
            if a in tf_to_idx and b in tf_to_idx and a != b:
                ia, ib = sorted((tf_to_idx[a], tf_to_idx[b]))
                # Compatible 3D pairs get +1.5 evidence weight
                bonus = 1.5 if am.get("bal_status") == "compatible" else 0.5
                pair_counts[(ia, ib)] = pair_counts.get((ia, ib), 0.0) + bonus

    cap_edges = np.asarray(sorted(pair_counts.keys()), dtype=np.int64) if pair_counts else np.zeros((0, 2), dtype=np.int64)
    cap_weights = np.asarray([np.log1p(pair_counts[tuple(e)]) for e in cap_edges], dtype=np.float32)
    if len(cap_weights) > 0:
        cap_weights = cap_weights / max(float(cap_weights.mean()), 1e-6)

    # Sparse exact CAP-SELEX symmetric normalized adjacency J_cap_exact
    J_cap_exact = np.zeros((M, M), dtype=np.float32)
    for (ia, ib), w in zip(cap_edges, cap_weights):
        J_cap_exact[ia, ib] = w
        J_cap_exact[ib, ia] = w
    deg_e = np.maximum(J_cap_exact.sum(axis=1, keepdims=True), 1.0)
    J_cap_exact = (J_cap_exact / np.sqrt(deg_e * deg_e.T)).astype(np.float32)

    # Heterotypic CAP-SELEX family-pair adjacency J_cap_fam (strictly fam_i != fam_j, zero self-family!)
    J_cap_fam = np.zeros((M, M), dtype=np.float32)
    for i in range(M):
        for j in range(i + 1, M):
            if families[i] == families[j]:
                continue  # Strictly heterotypic! (Avoids same-family motif competition!)
            fp = tuple(sorted((families[i], families[j])))
            cnt = fam_pair_counts.get(fp, 0.0)
            if cnt >= 2.0:  # Require >= 2 independent CAP-SELEX observations for family-pair transfer
                val = float(np.log1p(cnt))
                J_cap_fam[i, j] = val
                J_cap_fam[j, i] = val
    deg_f = np.maximum(J_cap_fam.sum(axis=1, keepdims=True), 1.0)
    J_cap_fam = (J_cap_fam / np.sqrt(deg_f * deg_f.T)).astype(np.float32)

    return {
        "tf_names": tf_names,
        "families": families,
        "tiers": tiers,
        "pwms": pwms,
        "s_max": s_max,
        "u_pioneer": u_pioneer,
        "c_clash": c_clash,
        "n_nuc_direct": n_nuc_direct,
        "cap_edges": cap_edges,
        "cap_weights": cap_weights,
        "J_cap_exact": J_cap_exact,
        "J_cap_fam": J_cap_fam,
    }


if __name__ == "__main__":
    p = load_real_160tf_and_l2_priors()
    print(f"Loaded {len(p['tf_names'])} unique human TFs (direct 1KX5 coverage: {p['n_nuc_direct']}/{len(p['tf_names'])})")
    print(f"Exact CAP-SELEX edges: {len(p['cap_edges'])} (J_cap_exact nnz={int((p['J_cap_exact'] > 0).sum())})")
    print(f"Heterotypic CAP-SELEX family edges: J_cap_fam nnz={int((p['J_cap_fam'] > 0).sum())} ({100*(p['J_cap_fam']>0).mean():.1f}% density)")
    print(f"1KX5 u_pioneer range: [{p['u_pioneer'].min():.2f}, {p['u_pioneer'].max():.2f}], c_clash range: [{p['c_clash'].min():.2f}, {p['c_clash'].max():.2f}]")
    # Print top 8 pioneers & top 8 gyre-clashers
    top_pio = np.argsort(-p["u_pioneer"])[:8]
    top_cl = np.argsort(-p["c_clash"])[:8]
    print("Top 1KX5 pioneers:", [(p["tf_names"][i], round(float(p["u_pioneer"][i]), 2)) for i in top_pio])
    print("Top 1KX5 clashers:", [(p["tf_names"][i], round(float(p["c_clash"][i]), 2)) for i in top_cl])
