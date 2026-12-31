#!/usr/bin/env python3
"""Step 1: Strict Homology-Cluster-Disjoint Split Builder & Leakage Audit.

Builds 4-way strictly homology-cluster-disjoint vaults (train, val_screen,
val_confirm, test_locked) across all 298 MegaScale WT proteins (271,231 single
amino-acid substitutions), auditing and repairing raw MegaScale split overlaps
(e.g., SH3 circular permutants 1TUD/6SCW, Pin1 WW 2M8I/2KCF, Villin 3MYC/1VII).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices

DATA_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/protein_stability_data")
REPO_DIR = Path("/home/agy/.gemini/antigravity-cli/scratch/hasa-v050-protein-stability")
OUT_DIR = REPO_DIR / "results" / "protein_stability_v050"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def sha256_prefix(path: Path, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def reconstruct_wt_sequences(df: pd.DataFrame) -> Dict[str, Dict[str, object]]:
    wts: Dict[str, Dict[str, object]] = {}
    for wt, g in df.groupby("WT_name", sort=True):
        row = g.iloc[0]
        seq = list(str(row["aa_seq"]))
        mut = str(row["mut_type"])
        pos = int(mut[1:-1]) - 1
        assert seq[pos] == mut[-1], f"Mut mismatch for {wt}: {mut} vs {seq[pos]}"
        seq[pos] = mut[0]
        wt_seq = "".join(seq)
        wts[str(wt)] = {
            "wt_seq": wt_seq,
            "length": len(wt_seq),
            "wt_cluster": str(row["WT_cluster"]),
            "orig_split": str(row["orig_split"]),
            "n_muts": int(len(g)),
            "is_denovo": str(row["WT_cluster"]) in {"EEHEE", "EHEE", "HEEH", "HHH", "hall"},
        }
    return wts


def compute_pairwise_homology(names: List[str], wts: Dict[str, Dict[str, object]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(names)
    g_aln = Align.PairwiseAligner()
    g_aln.mode = "global"
    g_aln.substitution_matrix = substitution_matrices.load("BLOSUM62")
    g_aln.open_gap_score = -10.0
    g_aln.extend_gap_score = -0.5

    l_aln = Align.PairwiseAligner()
    l_aln.mode = "local"
    l_aln.substitution_matrix = substitution_matrices.load("BLOSUM62")
    l_aln.open_gap_score = -10.0
    l_aln.extend_gap_score = -0.5

    glob_id = np.eye(n, dtype=np.float64)
    glob_sc = np.zeros((n, n), dtype=np.float64)
    loc_id = np.eye(n, dtype=np.float64)
    loc_sc = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        si = str(wts[names[i]]["wt_seq"])
        for j in range(i + 1, n):
            sj = str(wts[names[j]]["wt_seq"])
            ga = g_aln.align(si, sj)[0]
            gc = ga.counts()
            gid = gc.identities / max(1, ga.shape[1])
            glob_id[i, j] = glob_id[j, i] = gid
            glob_sc[i, j] = glob_sc[j, i] = float(ga.score)

            la = l_aln.align(si, sj)[0]
            lc = la.counts()
            lid = lc.identities / min(len(si), len(sj))
            loc_id[i, j] = loc_id[j, i] = lid
            loc_sc[i, j] = loc_sc[j, i] = float(la.score)
    return glob_id, glob_sc, loc_id, loc_sc


def main() -> None:
    t0 = time.perf_counter()
    raw_files = [
        "megascale_train0.parquet",
        "megascale_val0.parquet",
        "megascale_test0.parquet",
        "mgnify_dmsv4_splits.csv",
        "domainome/Extended_data_Table_2_fitness_scores_normalized_domainranks.txt",
    ]
    hashes = {f: sha256_prefix(DATA_DIR / f) for f in raw_files}
    print("Dataset SHA-256 prefixes:", json.dumps(hashes, indent=2))

    tr0 = pd.read_parquet(DATA_DIR / "megascale_train0.parquet").assign(orig_split="train0")
    va0 = pd.read_parquet(DATA_DIR / "megascale_val0.parquet").assign(orig_split="val0")
    te0 = pd.read_parquet(DATA_DIR / "megascale_test0.parquet").assign(orig_split="test0")
    df_all = pd.concat([tr0, va0, te0], ignore_index=True)

    # Parse mutation site & amino acids strictly
    mut_s = df_all["mut_type"].astype(str)
    df_all["wt_aa"] = mut_s.str[0]
    df_all["mut_aa"] = mut_s.str[-1]
    df_all["pos_1idx"] = mut_s.str[1:-1].astype(int)
    df_all["ddG_ML"] = pd.to_numeric(df_all["ddG_ML"], errors="coerce")
    df_all["dG_ML"] = pd.to_numeric(df_all["dG_ML"], errors="coerce")
    df_all["deltaG_t"] = pd.to_numeric(df_all["deltaG_t"], errors="coerce")
    df_all["deltaG_c"] = pd.to_numeric(df_all["deltaG_c"], errors="coerce")
    df_all = df_all[df_all["ddG_ML"].notna() & np.isfinite(df_all["ddG_ML"])].reset_index(drop=True)

    wts = reconstruct_wt_sequences(df_all)
    names = sorted(wts.keys())
    n = len(names)
    print(f"Loaded {len(df_all):,} single mutations across {n} WT proteins. Computing pairwise BLOSUM62 homology...")

    glob_id, glob_sc, loc_id, loc_sc = compute_pairwise_homology(names, wts)

    # Audit original split leaks
    orig_leaks = {}
    for s1, s2 in [("test0", "train0"), ("val0", "train0"), ("test0", "val0")]:
        i1 = [i for i in range(n) if wts[names[i]]["orig_split"] == s1]
        i2 = [i for i in range(n) if wts[names[i]]["orig_split"] == s2]
        sub_g = glob_id[np.ix_(i1, i2)]
        sub_l = loc_sc[np.ix_(i1, i2)]
        orig_leaks[f"{s1}_vs_{s2}"] = {
            "max_global_blosum62_id": round(float(sub_g.max()), 4),
            "max_local_blosum62_score": round(float(sub_l.max()), 1),
            "n_wt_over_30pct_global": int((sub_g.max(axis=1) >= 0.30).sum()),
            "n_shared_WT_cluster": len(
                {wts[names[i]]["wt_cluster"] for i in i1} & {wts[names[j]]["wt_cluster"] for j in i2}
            ),
        }
    print("Original MegaScale split leakage audit:", json.dumps(orig_leaks, indent=2))

    # Build strict homology superfamilies:
    # Connect (i, j) iff: same WT_cluster OR (glob_id >= 0.30 & glob_sc >= 60) OR (loc_id >= 0.35 & loc_sc >= 65)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry

    for i in range(n):
        for j in range(i + 1, n):
            same_cl = wts[names[i]]["wt_cluster"] == wts[names[j]]["wt_cluster"]
            hom_g = (glob_id[i, j] >= 0.30) and (glob_sc[i, j] >= 60.0)
            hom_l = (loc_id[i, j] >= 0.25) and (loc_sc[i, j] >= 65.0)
            if same_cl or hom_g or hom_l:
                union(i, j)

    comps: Dict[int, List[int]] = {}
    for i in range(n):
        comps.setdefault(find(i), []).append(i)

    # Create deterministic superfamily IDs sorted by size desc, then canonical name
    sf_list = sorted(comps.values(), key=lambda idxs: (-len(idxs), names[min(idxs)]))
    print(f"Unified strict homology superfamilies: {len(sf_list)} (top 10 sizes: {[len(c) for c in sf_list[:10]]})")

    # Deterministic balanced 4-way superfamily assignment:
    # Keep giant multi-protein superfamilies (>20 WTs) in train so val_screen, val_confirm,
    # and test_locked each hold 15-25 genuinely independent superfamilies for low-variance
    # cluster-level bootstrap CIs and group-robust screening!
    assigned: Dict[int, str] = {}
    split_muts = {"train": 0, "val_screen": 0, "val_confirm": 0, "test_locked": 0}
    split_sfs = {"train": 0, "val_screen": 0, "val_confirm": 0, "test_locked": 0}

    # Target superfamily counts & mutation shares across the 4 vaults
    # Place superfamilies with >18 WTs in train; distribute remaining superfamilies deterministically
    # across (test_locked, val_screen, val_confirm, train) balancing BOTH superfamily diversity and mutation count.
    eval_splits = ["test_locked", "val_screen", "val_confirm"]
    target_sf_weights = {"train": 0.32, "val_screen": 0.21, "val_confirm": 0.21, "test_locked": 0.26}
    target_mut_weights = {"train": 0.56, "val_screen": 0.14, "val_confirm": 0.13, "test_locked": 0.17}
    total_muts = sum(int(wts[nm]["n_muts"]) for nm in names)
    n_sfs_total = len(sf_list)

    for sf_idx, members in enumerate(sf_list):
        m_cnt = sum(int(wts[names[m]]["n_muts"]) for m in members)
        if len(members) >= 18:
            sp = "train"
        else:
            # Combined normalized deficit in BOTH superfamily count and mutation count
            def _score_split(k: str) -> float:
                sf_def = (target_sf_weights[k] * n_sfs_total - split_sfs[k]) / max(target_sf_weights[k] * n_sfs_total, 1.0)
                mut_def = (target_mut_weights[k] * total_muts - split_muts[k]) / max(target_mut_weights[k] * total_muts, 1.0)
                # Ensure eval splits don't starve on superfamily count
                return 0.65 * sf_def + 0.35 * mut_def
            sp = max(target_sf_weights.keys(), key=_score_split)
        assigned[sf_idx] = sp
        split_muts[sp] += m_cnt
        split_sfs[sp] += 1

    wt_to_split: Dict[str, str] = {}
    wt_to_sf: Dict[str, str] = {}
    for sf_idx, members in enumerate(sf_list):
        sf_name = f"SF_{sf_idx:03d}"
        sp = assigned[sf_idx]
        for m in members:
            wt_to_split[names[m]] = sp
            wt_to_sf[names[m]] = sf_name

    # HARD ASSERTIONS: strict disjointness across all 4 vaults!
    split_names = ["train", "val_screen", "val_confirm", "test_locked"]
    cross_audit = {}
    for a_i in range(len(split_names)):
        for b_i in range(a_i + 1, len(split_names)):
            sa, sb = split_names[a_i], split_names[b_i]
            ia = [i for i in range(n) if wt_to_split[names[i]] == sa]
            ib = [i for i in range(n) if wt_to_split[names[i]] == sb]
            # Zero WT overlap, zero WT_cluster overlap, zero SF overlap
            assert not ({names[i] for i in ia} & {names[j] for j in ib})
            assert not ({wts[names[i]]["wt_cluster"] for i in ia} & {wts[names[j]]["wt_cluster"] for j in ib})
            assert not ({wt_to_sf[names[i]] for i in ia} & {wt_to_sf[names[j]] for j in ib})
            sub_g = glob_id[np.ix_(ia, ib)]
            sub_gs = glob_sc[np.ix_(ia, ib)]
            sub_ls = loc_sc[np.ix_(ia, ib)]
            # Verify no pair exceeds the homology edge criterion
            hom_edges = int(((sub_g >= 0.30) & (sub_gs >= 60.0)).sum() + ((loc_id[np.ix_(ia, ib)] >= 0.25) & (sub_ls >= 65.0)).sum())
            assert hom_edges == 0, f"Homology edge leaked between {sa} and {sb}!"
            cross_audit[f"{sa}_vs_{sb}"] = {
                "max_global_blosum62_id": round(float(sub_g.max()), 4),
                "max_global_score": round(float(sub_gs.max()), 1),
                "max_local_score": round(float(sub_ls.max()), 1),
                "shared_wt_clusters": 0,
                "shared_superfamilies": 0,
                "homology_edges": 0,
            }

    df_all["strict_split"] = df_all["WT_name"].map(wt_to_split)
    df_all["superfamily_id"] = df_all["WT_name"].map(wt_to_sf)
    df_all["is_denovo"] = df_all["WT_name"].map(lambda w: bool(wts[w]["is_denovo"]))

    summary = {}
    for sp in split_names:
        sub = df_all[df_all["strict_split"] == sp]
        summary[sp] = {
            "n_mutations": int(len(sub)),
            "n_proteins": int(sub["WT_name"].nunique()),
            "n_superfamilies": int(sub["superfamily_id"].nunique()),
            "n_natural_proteins": int(sub[~sub["is_denovo"]]["WT_name"].nunique()),
            "n_denovo_proteins": int(sub[sub["is_denovo"]]["WT_name"].nunique()),
            "ddG_mean": round(float(sub["ddG_ML"].mean()), 4),
            "ddG_std": round(float(sub["ddG_ML"].std()), 4),
            "stabilizing_frac_gt05": round(float((sub["ddG_ML"] > 0.5).mean()), 4),
            "destabilizing_frac_lt_m2": round(float((sub["ddG_ML"] < -2.0).mean()), 4),
        }

    print("\nStrict Homology-Cluster-Disjoint Vault Summary:")
    print(json.dumps(summary, indent=2))
    print("\nCross-Split Leakage Audit (ALL ZERO):")
    print(json.dumps(cross_audit, indent=2))

    # Save manifest and annotated dataframe
    manifest = {
        "created_seconds": round(time.perf_counter() - t0, 2),
        "dataset_sha256_prefixes": hashes,
        "original_megascale_leakage_audit": orig_leaks,
        "strict_split_summary": summary,
        "strict_cross_split_audit": cross_audit,
        "n_unified_superfamilies": len(sf_list),
        "wt_metadata": {
            nm: {**wts[nm], "strict_split": wt_to_split[nm], "superfamily_id": wt_to_sf[nm]}
            for nm in names
        },
    }
    with open(OUT_DIR / "split_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    df_all.to_parquet(OUT_DIR / "megascale_strict_splits.parquet", index=False)
    print(f"Saved split_manifest.json and megascale_strict_splits.parquet in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
