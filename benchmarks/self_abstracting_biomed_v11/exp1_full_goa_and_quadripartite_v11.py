"""Experiment 1: Cracking Wall 2 — Full Official EBI Human Gene Ontology (`goa_human.gaf.gz`,
173,242 real annotations, 99.4% UniProt match, 5,977 shared GO terms!) Integrated Across
DrugBank Proteomics (`ChG-Miner`) & 4-Scale Clinical Polypharmacy (`ChCh-Miner x ChG x GOA x DCh`)
(`exp1_full_goa_and_quadripartite_v11.py`).

Directly tests the exact replacement trigger logged in `biomed-v10/OPEN_WALLS.md` Wall 2:
  - Task 1A: Cold-Start Unseen-Protein & Transductive DrugBank DTI (`ChG-Miner`, 15,138 links):
      Direct controlled ablation comparing:
        1. `SingleScale_DTI_Only`          (strictly 0.5000 on cold-start unseen proteins!)
        2. `BioSNAP_GF_Miner_1RowGO`       (v10 deduplicated BioSNAP baseline: ~0.549)
        3. `Full_EBI_GOA_MF_Only`          (EBI Molecular Function `F` ontology only)
        4. `Full_EBI_GOA_All3_Crystal`     (IC-weighted F + P + C GO terms + cross-ontology interactions!)
        5. `Full_EBI_GOA_All3_Hybrid`      (Crystal + Residual MLP)
  - Task 1B: 4-Scale DrugBank Clinical Polypharmacy (`DDI` x `DTI` x `Full EBI GOA` x `CTD Disease`):
      Tests whether bridging *distinct* protein targets via shared EBI Gene Ontology biological
      functions (`B_DT @ S_prot_GOA @ B_DT.T`) lifts BOTH transductive AND cold-start unseen-drug
      polypharmacy beyond exact target sharing (`v9` baseline: 0.7384)!
  - Strict zero-leakage edge/entity splits + entity-matched cold-start negatives + 0.0% Null FD!
"""
from __future__ import annotations

import collections
import gzip
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import scipy.sparse as sp_sparse
import torch

_THIS_DIR = Path(__file__).resolve().parent
_DATA_V11 = _THIS_DIR / "data"
_DATA_V10 = _THIS_DIR.parent / "self_abstracting_biomed_v10" / "data"
_DATA_V9 = _THIS_DIR.parent / "self_abstracting_biomed_v9" / "data"
_V10_DIR = _THIS_DIR.parent / "self_abstracting_biomed_v10"
_V9_DIR = _THIS_DIR.parent / "self_abstracting_biomed_v9"
_V8_DIR = _THIS_DIR.parent / "self_abstracting_biomed_v8"
_V7_DIR = _THIS_DIR.parent / "self_abstracting_lang_v7"
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (
    str(_THIS_DIR), str(_V10_DIR), str(_V9_DIR), str(_V8_DIR), str(_V7_DIR), str(_V6_DIR),
    str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tripartite_kg_v9 import (
    _bipartite_pair_overlap_features,
    _compute_ddi_only_features,
    _cross_scale_ddi_metapath_features,
    _fit_link_crystal_and_hybrid_gpu,
    _to_sym_csr,
)
from biomed_ir_v9 import load_drugbank_tripartite_v9
from quadripartite_human_kg_v10 import _csr_from_pairs, _read_rows_gz, _row_l2_norm


def _load_ebi_goa_for_uniprots(unip_map: Dict[str, int]) -> Dict[str, Any]:
    """Parse official EBI `goa_human.gaf.gz` into aspect-separated Protein -> GO sparse matrices
    (F = Molecular Function, P = Biological Process, C = Cellular Component) + IC-weighted similarities."""
    n_p = len(unip_map)
    aspect_pairs: Dict[str, Set[Tuple[int, str]]] = {"F": set(), "P": set(), "C": set()}
    all_pairs: Set[Tuple[int, str]] = set()
    matched_p: Set[int] = set()

    with gzip.open(_DATA_V11 / "goa_human.gaf.gz", "rt", errors="replace") as f:
        for ln in f:
            if ln.startswith("!"):
                continue
            parts = ln.split("\t")
            if len(parts) < 9:
                continue
            unip, qual, go_id, asp = parts[1].strip(), parts[3].strip(), parts[4].strip(), parts[8].strip()
            if "NOT" in qual or unip not in unip_map or asp not in ("F", "P", "C"):
                continue
            pi = unip_map[unip]
            matched_p.add(pi)
            aspect_pairs[asp].add((pi, go_id))
            all_pairs.add((pi, go_id))

    def _build_ic_sim(pset: Set[Tuple[int, str]]) -> Tuple[sp_sparse.csr_matrix, sp_sparse.csr_matrix, int, int]:
        gmap: Dict[str, int] = {}
        rows, cols = [], []
        for pi, gid in pset:
            if gid not in gmap:
                gmap[gid] = len(gmap)
            rows.append(pi)
            cols.append(gmap[gid])
        B = sp_sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_p, max(len(gmap), 1)))
        # Information-Content (IDF) weighting: rarer, specific GO terms get much higher weight than generic terms!
        df = np.asarray(B.sum(axis=0)).ravel().astype(np.float64)
        n_shared = int(np.sum(df >= 2))
        ic = np.where(df >= 2, np.log((n_p + 1.0) / (df + 1.0)), 0.0).astype(np.float32)
        B_ic = _row_l2_norm(B.multiply(ic[None, :]).tocsr())
        S = (B_ic @ B_ic.T).tocsr()
        S.setdiag(0.0)
        S.eliminate_zeros()
        return B, S, len(gmap), n_shared

    B_F, S_F, n_go_F, sh_F = _build_ic_sim(aspect_pairs["F"])
    B_P, S_P, n_go_P, sh_P = _build_ic_sim(aspect_pairs["P"])
    B_C, S_C, n_go_C, sh_C = _build_ic_sim(aspect_pairs["C"])
    B_all, S_all, n_go_all, sh_all = _build_ic_sim(all_pairs)

    return {
        "n_matched_proteins": len(matched_p),
        "matched_proteins": matched_p,
        "n_total_annotations": len(all_pairs),
        "n_go_all": n_go_all, "n_shared_go_all": sh_all,
        "n_shared_go_F": sh_F, "n_shared_go_P": sh_P, "n_shared_go_C": sh_C,
        "B_F": B_F, "S_F": S_F,
        "B_P": B_P, "S_P": S_P,
        "B_C": B_C, "S_C": S_C,
        "B_all": B_all, "S_all": S_all,
    }


def run_task1a_full_ebi_goa_dti(device: torch.device, seeds: Tuple[int, ...] = (42, 43, 44)) -> Dict[str, Any]:
    """Direct Wall 2 test: BioSNAP GF-Miner (1-row/GO) vs Official Full EBI goa_human.gaf.gz
    on BOTH Transductive AND Cold-Start Unseen-Protein DrugBank DTI (`ChG-Miner`)!"""
    print("\n=== Experiment 1A (Cracking Wall 2!): DrugBank DTI x Official Full EBI Human Gene Ontology (`goa_human.gaf.gz`) ===", flush=True)
    chg_raw = _read_rows_gz(_DATA_V9 / "biosnap_dti_chg.tsv", "\t")
    gf_raw = _read_rows_gz(_DATA_V10 / "biosnap_gf_genefunc.tsv.gz", "\t")

    d_map: Dict[str, int] = {}
    p_map: Dict[str, int] = {}
    dt_set_i = set()
    for r in chg_raw:
        if len(r) < 2:
            continue
        dr, pr = r[0], r[1]
        if dr not in d_map:
            d_map[dr] = len(d_map)
        if pr not in p_map:
            p_map[pr] = len(p_map)
        dt_set_i.add((d_map[dr], p_map[pr]))
    n_drugs, n_prots = len(d_map), len(p_map)
    dt_edges = np.array(sorted(dt_set_i), dtype=np.int64)
    dt_set = {(int(d), int(p)) for d, p in dt_edges}

    goa = _load_ebi_goa_for_uniprots(p_map)
    print(f"  EBI GOA matched {goa['n_matched_proteins']}/{n_prots} ({100*goa['n_matched_proteins']/n_prots:.1f}%) proteins, "
          f"{goa['n_total_annotations']:,} annotations, {goa['n_shared_go_all']:,} SHARED GO terms "
          f"(F={goa['n_shared_go_F']}, P={goa['n_shared_go_P']}, C={goa['n_shared_go_C']})!", flush=True)

    # BioSNAP GF-Miner baseline degree count (1-row/GO)
    gf_deg = np.zeros(n_prots, dtype=np.float64)
    for r in gf_raw:
        if len(r) >= 3 and r[2] in p_map:
            gf_deg[p_map[r[2]]] += 1.0

    deg_F = np.asarray(goa["B_F"].sum(axis=1)).ravel().astype(np.float64)
    deg_P = np.asarray(goa["B_P"].sum(axis=1)).ravel().astype(np.float64)
    deg_C = np.asarray(goa["B_C"].sum(axis=1)).ravel().astype(np.float64)
    S_F, S_P, S_C, S_all = goa["S_F"], goa["S_P"], goa["S_C"], goa["S_all"]

    # 2-hop GO functional pathway diffusion (`S_all @ S_all`, top-normalized)!
    S_all_2 = _row_l2_norm((S_all @ S_all).tocsr())

    def _build_feats(B_dt: sp_sparse.csr_matrix, pairs: np.ndarray) -> Tuple[List[str], np.ndarray, Dict[str, List[int]]]:
        d_i, p_i = pairs[:, 0], pairs[:, 1]
        deg_d = np.asarray(B_dt.sum(axis=1)).ravel().astype(np.float64)
        deg_p = np.asarray(B_dt.sum(axis=0)).ravel().astype(np.float64)

        inv_lp = np.where(deg_p > 1.0, 1.0 / np.maximum(np.log1p(deg_p), 1e-6), 0.0).astype(np.float32)
        Bw = _row_l2_norm(B_dt.multiply(inv_lp[None, :]).tocsr())
        S_dd = (Bw @ Bw.T).tocsr(); S_dd.setdiag(0.0); S_dd.eliminate_zeros()
        P3 = (S_dd @ B_dt).tocsr()
        p3_v = np.asarray(P3[d_i, p_i]).ravel().astype(np.float64)

        f_single = [
            ("LOG1P_ABS(DTI_3PATH_COS)", np.log1p(np.maximum(p3_v, 0.0))),
            ("DIV_SAFE(DTI_3PATH_COS, DEG_P+1)", p3_v / (deg_p[p_i] + 1.0)),
            ("LOG1P_ABS(DEG_DRUG_DTI)", np.log1p(deg_d[d_i])),
            ("LOG1P_ABS(DEG_PROT_DTI)", np.log1p(deg_p[p_i])),
        ]

        f_gf = [
            ("LOG1P_ABS(BIOSNAP_GF_DEG)", np.log1p(gf_deg[p_i])),
        ]

        # Full EBI GOA Cross-Scale Propagation:
        # Does drug `d` bind proteins sharing Molecular Function (F), Biological Process (P),
        # or Cellular Component (C) with candidate protein `p`? Plus MAX similarity to any known target of `d`!
        inv_dd = np.where(deg_d > 0.0, 1.0 / np.maximum(deg_d, 1.0), 0.0).astype(np.float32)
        B_dt_mean = B_dt.multiply(inv_dd[:, None]).tocsr()

        def _go_ops(S_mat: sp_sparse.csr_matrix, tag: str) -> List[Tuple[str, np.ndarray]]:
            G_sum = (B_dt @ S_mat).tocsr()
            G_mean = (B_dt_mean @ S_mat).tocsr()
            gs = np.asarray(G_sum[d_i, p_i]).ravel().astype(np.float64)
            gm = np.asarray(G_mean[d_i, p_i]).ravel().astype(np.float64)
            # Also compute exact MAX GO similarity between protein `p` and drug `d`'s known targets!
            # Vectorized over sparse rows for queried pairs:
            gmax = np.zeros(len(d_i), dtype=np.float64)
            S_csc = S_mat.tocsc()
            for idx_k in range(len(d_i)):
                r0, r1 = B_dt.indptr[d_i[idx_k]], B_dt.indptr[d_i[idx_k] + 1]
                if r1 > r0:
                    targs = B_dt.indices[r0:r1]
                    col_vec = S_csc[:, p_i[idx_k]]
                    if col_vec.nnz > 0:
                        # Lookup max among targs
                        c_idx = col_vec.indices
                        pos = np.searchsorted(c_idx, targs)
                        valid_m = (pos < len(c_idx))
                        if np.any(valid_m):
                            pm = pos[valid_m]
                            tm = targs[valid_m]
                            hit = (c_idx[pm] == tm)
                            if np.any(hit):
                                gmax[idx_k] = float(np.max(col_vec.data[pm[hit]]))
            return [
                (f"LOG1P_ABS(GO_{tag}_SUM)", np.log1p(np.maximum(gs, 0.0))),
                (f"GO_{tag}_MEAN", np.maximum(gm, 0.0)),
                (f"MAX(GO_{tag}_TARGET_SIM)", gmax),
            ]

        f_go_F = _go_ops(S_F, "MF") + [("LOG1P_ABS(DEG_GO_MF)", np.log1p(deg_F[p_i]))]
        f_go_PC = (
            _go_ops(S_P, "BP")
            + _go_ops(S_C, "CC")
            + _go_ops(S_all, "ALL")
            + [
                ("GO_ALL_2HOP_MEAN", np.asarray((B_dt_mean @ S_all_2)[d_i, p_i]).ravel().astype(np.float64)),
                ("LOG1P_ABS(DEG_GO_BP)", np.log1p(deg_P[p_i])),
                ("LOG1P_ABS(DEG_GO_CC)", np.log1p(deg_C[p_i])),
            ]
        )

        # Cross-ontology interaction terms (MF x BP!)
        all_list = f_single + f_gf + f_go_F + f_go_PC
        names = [nm for nm, _ in all_list]
        mat = np.column_stack([arr for _, arr in all_list]).astype(np.float64)

        n1 = len(f_single)
        n2 = n1 + len(f_gf)
        n3 = n2 + len(f_go_F)
        n4 = len(all_list)
        # Add MF_MAX * BP_MAX interaction
        i_mf_max = names.index("MAX(GO_MF_TARGET_SIM)")
        i_bp_max = names.index("MAX(GO_BP_TARGET_SIM)")
        inter = (mat[:, i_mf_max] * mat[:, i_bp_max])[:, None]
        names.append("MUL(MAX(GO_MF_SIM), MAX(GO_BP_SIM))")
        mat = np.hstack([mat, inter])

        idx_map = {
            "single": list(range(0, n1)),
            "biosnap_gf": list(range(0, n2)),
            "ebi_mf": list(range(0, n1)) + list(range(n2, n3)),
            "ebi_all": list(range(0, n1)) + list(range(n2, len(names))),
        }
        return names, mat, idx_map

    prots_arr = np.array(sorted(goa["matched_proteins"]), dtype=np.int64)

    def _run_reg(rname: str, cold_prot: bool) -> Dict[str, Any]:
        arms = ["SingleScale_DTI_Only", "BioSNAP_GF_Miner_1RowGO", "Full_EBI_GOA_MF_Only", "Full_EBI_GOA_All3_Crystal", "Full_EBI_GOA_All3_Hybrid"]
        rows, null_fds, s42_exprs = [], [], []
        for seed in seeds:
            rng = np.random.default_rng(seed * 733 + (61 if cold_prot else 11))
            if not cold_prot:
                e_sub = np.array([(d, p) for d, p in dt_edges if p in goa["matched_proteins"]], dtype=np.int64)
                E = len(e_sub)
                perm = rng.permutation(E)
                n_mp, n_tr, n_cf = int(0.55 * E), int(0.65 * E), int(0.80 * E)
                B_tr = _csr_from_pairs(e_sub[perm[:n_mp]], n_drugs, n_prots)
                B_ev = _csr_from_pairs(e_sub[perm[:n_tr]], n_drugs, n_prots)
                pos_tr, pos_cf, pos_te = e_sub[perm[n_mp:n_tr]], e_sub[perm[n_tr:n_cf]], e_sub[perm[n_cf:]]

                def _neg(pa: np.ndarray) -> np.ndarray:
                    out = []
                    for dv, _ in pa:
                        for _ in range(30):
                            pr = int(prots_arr[rng.integers(0, len(prots_arr))])
                            if (int(dv), pr) not in dt_set:
                                out.append((int(dv), pr))
                                break
                    return np.array(out, dtype=np.int64)

                neg_tr, neg_cf, neg_te = _neg(pos_tr), _neg(pos_cf), _neg(pos_te)
            else:
                perm_p = rng.permutation(prots_arr)
                np_g = len(perm_p)
                p_known = set(perm_p[:int(0.65 * np_g)].tolist())
                p_cf = set(perm_p[int(0.65 * np_g):int(0.80 * np_g)].tolist())
                p_te = set(perm_p[int(0.80 * np_g):].tolist())

                pk_l = sorted(p_known); rng.shuffle(pk_l)
                p_tr_cold = set(pk_l[:int(0.25 * len(pk_l))])
                p_tr_core = p_known - p_tr_cold

                B_tr = _csr_from_pairs(np.array([(d, p) for d, p in dt_edges if p in p_tr_core], dtype=np.int64), n_drugs, n_prots)
                B_ev = _csr_from_pairs(np.array([(d, p) for d, p in dt_edges if p in p_known], dtype=np.int64), n_drugs, n_prots)

                def _col_p(c_set: set) -> Tuple[np.ndarray, np.ndarray]:
                    pos = [(int(d), int(p)) for d, p in dt_edges if int(p) in c_set]
                    rng.shuffle(pos)
                    cl = sorted(c_set)
                    negs = []
                    for dv, _ in pos:
                        for _ in range(30):
                            pr = int(cl[rng.integers(0, len(cl))])
                            if (dv, pr) not in dt_set:
                                negs.append((dv, pr))
                                break
                    m = min(len(pos), len(negs))
                    return np.array(pos[:m], dtype=np.int64), np.array(negs[:m], dtype=np.int64)

                pos_tr, neg_tr = _col_p(p_tr_cold)
                pos_cf, neg_cf = _col_p(p_cf)
                pos_te, neg_te = _col_p(p_te)

            ptr = np.vstack([pos_tr, neg_tr]); ytr = np.concatenate([np.ones(len(pos_tr)), np.zeros(len(neg_tr))])
            pcf = np.vstack([pos_cf, neg_cf]); ycf = np.concatenate([np.ones(len(pos_cf)), np.zeros(len(neg_cf))])
            pte = np.vstack([pos_te, neg_te]); yte = np.concatenate([np.ones(len(pos_te)), np.zeros(len(neg_te))])

            fnames, Xtr, imap = _build_feats(B_tr, ptr)
            _, Xcf, _ = _build_feats(B_ev, pcf)
            _, Xte, _ = _build_feats(B_ev, pte)

            for arm_nm, key_i in (
                ("SingleScale_DTI_Only", "single"),
                ("BioSNAP_GF_Miner_1RowGO", "biosnap_gf"),
                ("Full_EBI_GOA_MF_Only", "ebi_mf"),
            ):
                ids = imap[key_i]
                r = _fit_link_crystal_and_hybrid_gpu([fnames[i] for i in ids], Xtr[:, ids], ytr, Xcf[:, ids], ycf, Xte[:, ids], yte, device, max_terms=6, seed=seed, run_hybrid=False)
                rows.append({"seed": seed, "arm": arm_nm, **r["crystal_metrics"]})

            ids_all = imap["ebi_all"]
            r_all = _fit_link_crystal_and_hybrid_gpu([fnames[i] for i in ids_all], Xtr[:, ids_all], ytr, Xcf[:, ids_all], ycf, Xte[:, ids_all], yte, device, max_terms=10, seed=seed, run_hybrid=True)
            if seed == seeds[0]:
                s42_exprs = r_all["exprs"]
            rows.append({"seed": seed, "arm": "Full_EBI_GOA_All3_Crystal", **r_all["crystal_metrics"]})
            rows.append({"seed": seed, "arm": "Full_EBI_GOA_All3_Hybrid", **r_all["hybrid_metrics"], "mode": r_all["hybrid_mode"]})

            ysh_tr = ytr.copy(); rng.shuffle(ysh_tr)
            ysh_cf = ycf.copy(); rng.shuffle(ysh_cf)
            rnl = _fit_link_crystal_and_hybrid_gpu([fnames[i] for i in ids_all], Xtr[:, ids_all], ysh_tr, Xcf[:, ids_all], ysh_cf, Xte[:, ids_all], yte, device, max_terms=5, seed=seed + 77, run_hybrid=False)
            null_fds.append(1.0 if rnl["n_terms"] > 0 else 0.0)

        summ = {
            arm: {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auroc_std": round(float(np.std([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auprc_mean": round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm])), 4),
                "brier_mean": round(float(np.mean([r["brier"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        print(
            f"  [Task 1A {rname:22s} | FD={fd_r:.2f}] "
            f"Single={summ['SingleScale_DTI_Only']['auroc_mean']:.4f} | "
            f"GF_1Row={summ['BioSNAP_GF_Miner_1RowGO']['auroc_mean']:.4f} -> "
            f"EBI_MF={summ['Full_EBI_GOA_MF_Only']['auroc_mean']:.4f} -> "
            f"EBI_All3(Crys)={summ['Full_EBI_GOA_All3_Crystal']['auroc_mean']:.4f} | "
            f"Hyb={summ['Full_EBI_GOA_All3_Hybrid']['auroc_mean']:.4f}",
            flush=True,
        )
        return {"summary": summ, "shuffled_null_fd_rate": fd_r, "sample_seed42_exprs": s42_exprs}

    return {
        "goa_stats": {
            "n_matched_proteins": goa["n_matched_proteins"],
            "n_total_proteins": n_prots,
            "match_pct": round(100.0 * goa["n_matched_proteins"] / n_prots, 1),
            "n_annotations": goa["n_total_annotations"],
            "n_shared_go_all": goa["n_shared_go_all"],
            "n_shared_go_F": goa["n_shared_go_F"],
            "n_shared_go_P": goa["n_shared_go_P"],
            "n_shared_go_C": goa["n_shared_go_C"],
        },
        "transductive_edge_split": _run_reg("Transductive_DTI_EBI", cold_prot=False),
        "inductive_cold_start_protein": _run_reg("ColdStart_UnseenProt", cold_prot=True),
    }


def run_task1b_4scale_drugbank_polypharmacy_goa(device: torch.device, seeds: Tuple[int, ...] = (42, 43, 44)) -> Dict[str, Any]:
    """4-Scale Clinical Polypharmacy: DrugBank DDI (48.5k) x UniProt DTI x Full EBI GOA (173k) x CTD Disease!
    Bridges drugs targeting *different* proteins sharing the same EBI Gene Ontology function/pathway!"""
    print("\n=== Experiment 1B: 4-Scale Clinical Polypharmacy (DDI x UniProt DTI x Full EBI GOA x CTD Disease) ===", flush=True)
    db = load_drugbank_tripartite_v9()
    n_drugs = int(db["n_drugs"])
    edges = db["ddi_edges"]
    B_prot: sp_sparse.csr_matrix = db["B_drug_prot"]
    B_dis: sp_sparse.csr_matrix = db["B_drug_dis"]
    edge_set = {(int(u), int(v)) for u, v in edges}

    # Reconstruct exact UniProt map for `B_prot` columns so we can map each drug directly onto EBI GO terms!
    ddi_raw = _read_rows_gz(_DATA_V9 / "biosnap_ddi_chch.tsv", "\t")
    dti_raw = _read_rows_gz(_DATA_V9 / "biosnap_dti_chg.tsv", "\t")
    drug_map: Dict[str, int] = {}
    for a, b in ddi_raw:
        if a == b:
            continue
        if a not in drug_map:
            drug_map[a] = len(drug_map)
        if b not in drug_map:
            drug_map[b] = len(drug_map)
    prot_map: Dict[str, int] = {}
    for d_id, p_id in dti_raw:
        if d_id in drug_map and p_id not in prot_map:
            prot_map[p_id] = len(prot_map)

    goa = _load_ebi_goa_for_uniprots(prot_map)
    # Drug -> EBI GO term matrix: `B_drug_go = (B_prot @ B_prot_go) > 0`!
    B_drug_go = (B_prot @ goa["B_all"]).tocsr()
    B_drug_go.data[:] = 1.0
    B_drug_go_F = (B_prot @ goa["B_F"]).tocsr()
    B_drug_go_F.data[:] = 1.0

    def _run_reg(rname: str, cold_start: bool) -> Dict[str, Any]:
        arms = ["SingleScale_DDI_Only", "CrossScale_DDI_DTI_v9", "CrossScale_4Scale_Plus_GOA_Crystal", "CrossScale_4Scale_Plus_GOA_Hybrid"]
        rows, null_fds, s42_exprs = [], [], []
        for seed in seeds:
            rng = np.random.default_rng(seed * 313 + (99 if cold_start else 17))
            if not cold_start:
                E = len(edges); perm = rng.permutation(E)
                n_mp, n_tr, n_cf = int(0.55 * E), int(0.65 * E), int(0.80 * E)
                A_tr = _to_sym_csr(n_drugs, edges[perm[:n_mp]])
                A_ev = _to_sym_csr(n_drugs, edges[perm[:n_tr]])
                pos_tr, pos_cf, pos_te = edges[perm[n_mp:n_tr]][:6000], edges[perm[n_tr:n_cf]][:3500], edges[perm[n_cf:]][:6000]

                def _neg(nw: int) -> np.ndarray:
                    out = []
                    while len(out) < nw:
                        us = rng.integers(0, n_drugs, size=nw * 2); vs = rng.integers(0, n_drugs, size=nw * 2)
                        for u, v in zip(us, vs):
                            ui, vi = int(u), int(v)
                            if ui == vi:
                                continue
                            if ui > vi:
                                ui, vi = vi, ui
                            if (ui, vi) not in edge_set:
                                out.append((ui, vi))
                                if len(out) >= nw:
                                    break
                    return np.array(out, dtype=np.int64)

                neg_tr, neg_cf, neg_te = _neg(len(pos_tr)), _neg(len(pos_cf)), _neg(len(pos_te))
            else:
                has_aux = np.where((np.asarray(B_prot.sum(axis=1)).ravel() > 0) | (np.asarray(B_dis.sum(axis=1)).ravel() > 0))[0]
                perm_d = rng.permutation(has_aux)
                n_a = len(perm_d)
                d_known = set(perm_d[:int(0.65 * n_a)].tolist())
                d_cf = set(perm_d[int(0.65 * n_a):int(0.80 * n_a)].tolist())
                d_te = set(perm_d[int(0.80 * n_a):].tolist())
                bg_known = set(range(n_drugs)) - d_cf - d_te

                kl = sorted(d_known); rng.shuffle(kl)
                d_tr_cold = set(kl[:int(0.25 * len(kl))])
                d_tr_core = bg_known - d_tr_cold
                A_tr = _to_sym_csr(n_drugs, np.array([(u, v) for u, v in edges if u in d_tr_core and v in d_tr_core], dtype=np.int64))
                A_ev = _to_sym_csr(n_drugs, np.array([(u, v) for u, v in edges if u in bg_known and v in bg_known], dtype=np.int64))

                def _col_ck(cset: set, kset: set, max_p: int) -> Tuple[np.ndarray, np.ndarray]:
                    pos = []
                    for u, v in edges:
                        ui, vi = int(u), int(v)
                        if ui in cset and vi in kset:
                            pos.append((ui, vi))
                        elif vi in cset and ui in kset:
                            pos.append((vi, ui))
                    rng.shuffle(pos); pos = pos[:max_p]
                    cl = sorted(cset)
                    negs = []
                    for _, vi in pos:
                        for _ in range(30):
                            ui = int(cl[rng.integers(0, len(cl))])
                            a, b = (ui, vi) if ui < vi else (vi, ui)
                            if (a, b) not in edge_set:
                                negs.append((ui, vi))
                                break
                    m = min(len(pos), len(negs))
                    return np.array(pos[:m], dtype=np.int64), np.array(negs[:m], dtype=np.int64)

                pos_tr, neg_tr = _col_ck(d_tr_cold, d_tr_core, 5000)
                pos_cf, neg_cf = _col_ck(d_cf, bg_known, 3500)
                pos_te, neg_te = _col_ck(d_te, bg_known, 5000)

            ptr = np.vstack([pos_tr, neg_tr]); ytr = np.concatenate([np.ones(len(pos_tr)), np.zeros(len(neg_tr))])
            pcf = np.vstack([pos_cf, neg_cf]); ycf = np.concatenate([np.ones(len(pos_cf)), np.zeros(len(neg_cf))])
            pte = np.vstack([pos_te, neg_te]); yte = np.concatenate([np.ones(len(pos_te)), np.zeros(len(neg_te))])

            def _bf(A_obs: sp_sparse.csr_matrix, prs: np.ndarray):
                f_ddi = _compute_ddi_only_features(A_obs, prs)
                f_dti = _bipartite_pair_overlap_features(B_prot, prs, "PROT") + _cross_scale_ddi_metapath_features(A_obs, B_prot, prs, "PROT")
                f_goa = (
                    _bipartite_pair_overlap_features(B_drug_go, prs, "GO_ALL")
                    + _cross_scale_ddi_metapath_features(A_obs, B_drug_go, prs, "GO_ALL")
                    + _cross_scale_ddi_metapath_features(A_obs, B_drug_go_F, prs, "GO_MF")
                )
                f_dis = _bipartite_pair_overlap_features(B_dis, prs, "DIS") + _cross_scale_ddi_metapath_features(A_obs, B_dis, prs, "DIS")
                all_f = f_ddi + f_dti + f_goa + f_dis
                return [nm for nm, _ in all_f], np.column_stack([a for _, a in all_f]).astype(np.float64), list(range(len(f_ddi))), list(range(len(f_ddi) + len(f_dti)))

            fn, Xtr, i_ddi, i_dti = _bf(A_tr, ptr)
            _, Xcf, _, _ = _bf(A_ev, pcf)
            _, Xte, _, _ = _bf(A_ev, pte)

            r1 = _fit_link_crystal_and_hybrid_gpu([fn[i] for i in i_ddi], Xtr[:, i_ddi], ytr, Xcf[:, i_ddi], ycf, Xte[:, i_ddi], yte, device, max_terms=6, seed=seed, run_hybrid=False)
            rows.append({"seed": seed, "arm": "SingleScale_DDI_Only", **r1["crystal_metrics"]})
            r2 = _fit_link_crystal_and_hybrid_gpu([fn[i] for i in i_dti], Xtr[:, i_dti], ytr, Xcf[:, i_dti], ycf, Xte[:, i_dti], yte, device, max_terms=8, seed=seed, run_hybrid=False)
            rows.append({"seed": seed, "arm": "CrossScale_DDI_DTI_v9", **r2["crystal_metrics"]})
            r3 = _fit_link_crystal_and_hybrid_gpu(fn, Xtr, ytr, Xcf, ycf, Xte, yte, device, max_terms=10, seed=seed, run_hybrid=True)
            if seed == seeds[0]:
                s42_exprs = r3["exprs"]
            rows.append({"seed": seed, "arm": "CrossScale_4Scale_Plus_GOA_Crystal", **r3["crystal_metrics"]})
            rows.append({"seed": seed, "arm": "CrossScale_4Scale_Plus_GOA_Hybrid", **r3["hybrid_metrics"], "mode": r3["hybrid_mode"]})

            ysh_tr = ytr.copy(); rng.shuffle(ysh_tr)
            ysh_cf = ycf.copy(); rng.shuffle(ysh_cf)
            rnl = _fit_link_crystal_and_hybrid_gpu(fn, Xtr, ysh_tr, Xcf, ysh_cf, Xte, yte, device, max_terms=5, seed=seed + 77, run_hybrid=False)
            null_fds.append(1.0 if rnl["n_terms"] > 0 else 0.0)

        summ = {
            arm: {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auroc_std": round(float(np.std([r["auroc"] for r in rows if r["arm"] == arm])), 4),
                "auprc_mean": round(float(np.mean([r["auprc"] for r in rows if r["arm"] == arm])), 4),
            }
            for arm in arms
        }
        fd_r = round(float(np.mean(null_fds)), 4)
        print(
            f"  [Task 1B {rname:22s} | FD={fd_r:.2f}] "
            f"DDI_Only={summ['SingleScale_DDI_Only']['auroc_mean']:.4f} -> "
            f"+DTI(v9)={summ['CrossScale_DDI_DTI_v9']['auroc_mean']:.4f} -> "
            f"4Scale+GOA(Crys)={summ['CrossScale_4Scale_Plus_GOA_Crystal']['auroc_mean']:.4f} | "
            f"Hyb={summ['CrossScale_4Scale_Plus_GOA_Hybrid']['auroc_mean']:.4f}",
            flush=True,
        )
        return {"summary": summ, "shuffled_null_fd_rate": fd_r, "sample_seed42_exprs": s42_exprs}

    return {
        "transductive_4scale": _run_reg("Transductive_4ScaleDDI", cold_start=False),
        "cold_start_4scale": _run_reg("ColdStart_4ScaleDDI", cold_start=True),
    }


def run_exp1_full_goa_and_quadripartite(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    r1a = run_task1a_full_ebi_goa_dti(device)
    r1b = run_task1b_4scale_drugbank_polypharmacy_goa(device)
    return {
        "task1a_full_ebi_goa_dti": r1a,
        "task1b_4scale_polypharmacy_goa": r1b,
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    import json
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_exp1_full_goa_and_quadripartite(dev)
    out_p = _THIS_DIR / "results" / "exp1_full_goa_v11.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved Experiment 1 to {out_p} ({res['total_wall_s']}s)", flush=True)
