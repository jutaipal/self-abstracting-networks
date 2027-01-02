"""Experiment 3: Four New Real Biomedical Graph Benchmarks (`Mutagenicity` 4,337, `NCI109` 4,127,
`DHFR` 756, `COX2` 467), Cross-Tumor Zero-Shot Oncology Transfer (`NCI1 <-> NCI109`) &
2-Hop 3D Contact-Motif SGL on `DD` (`V_max = 5,748`, Wall C Test) (`oncology_genotox_motifs_v10.py`)."""
from __future__ import annotations

import collections
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

_THIS_DIR = Path(__file__).resolve().parent
_DATA_V10 = _THIS_DIR / "data"
_DATA_V9 = _THIS_DIR.parent / "self_abstracting_biomed_v9" / "data"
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
    str(_THIS_DIR), str(_V9_DIR), str(_V8_DIR), str(_V7_DIR), str(_V6_DIR),
    str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mol_cls_sparse_v7 import _bern_nll_bits, _cls_metrics
from biomed_ir_v8 import SparseBiomedGraphCollection
from biomed_ir_v9 import _open_maybe_gz
from large_protein_oncology_v9 import (
    _target_entropy_bits,
    _train_sparse_protein_gnn_calibrated,
    build_sparse_graph_candidates_v9,
    discover_block_mdl_crystal_gpu,
)


def load_tu_graph_v10(dataset_name: str, device: torch.device) -> Tuple[SparseBiomedGraphCollection, Dict[str, float]]:
    """Load TUDataset (`Mutagenicity`, `NCI109`, `DHFR`, `COX2`, `NCI1`, `DD`) into O(E) SparseBiomedGraphCollection."""
    d = (_DATA_V10 / dataset_name) if (_DATA_V10 / dataset_name).exists() else (_DATA_V9 / dataset_name)

    with _open_maybe_gz(d / f"{dataset_name}_graph_indicator.txt") as f:
        gi = np.array([int(x.strip()) - 1 for x in f if x.strip()], dtype=np.int64)
    with _open_maybe_gz(d / f"{dataset_name}_graph_labels.txt") as f:
        gl_raw = np.array([int(x.strip()) for x in f if x.strip()], dtype=np.int64)
    uniq_cls = sorted(set(gl_raw.tolist()))
    cls_map = {c: i for i, c in enumerate(uniq_cls)}
    y = np.array([cls_map[c] for c in gl_raw], dtype=np.int64)

    with _open_maybe_gz(d / f"{dataset_name}_node_labels.txt") as f:
        nl = np.array([int(x.strip()) for x in f if x.strip()], dtype=np.int64)
    uniq_nl, counts_nl = np.unique(nl, return_counts=True)
    order_nl = np.argsort(-counts_nl)
    sorted_nl = uniq_nl[order_nl]
    max_explicit = 24
    if len(sorted_nl) > max_explicit:
        nl_map = {int(v): i for i, v in enumerate(sorted_nl[:max_explicit])}
        nl_oh = np.zeros((len(nl), max_explicit + 1), dtype=np.float32)
        for idx, v in enumerate(nl):
            nl_oh[idx, nl_map.get(int(v), max_explicit)] = 1.0
    else:
        nl_map = {int(v): i for i, v in enumerate(sorted_nl)}
        nl_oh = np.zeros((len(nl), len(sorted_nl)), dtype=np.float32)
        for idx, v in enumerate(nl):
            nl_oh[idx, nl_map[int(v)]] = 1.0

    feats_list = [nl_oh]
    attr_path = d / f"{dataset_name}_node_attributes.txt"
    if attr_path.exists() or Path(str(attr_path) + ".gz").exists():
        attr_rows = []
        with _open_maybe_gz(attr_path) as f:
            for line in f:
                vals = [float(x) for x in line.strip().split(",") if x.strip()]
                if vals:
                    attr_rows.append(vals)
        if attr_rows:
            amat = np.array(attr_rows, dtype=np.float32)[:, :8]
            mu_a = amat.mean(0, keepdims=True)
            sd_a = np.maximum(amat.std(0, keepdims=True), 1e-6)
            feats_list.append(np.clip((amat - mu_a) / sd_a, -5.0, 5.0))

    src_l, dst_l = [], []
    with _open_maybe_gz(d / f"{dataset_name}_A.txt") as f:
        for line in f:
            parts = line.strip().split(",")
            if len(parts) == 2:
                src_l.append(int(parts[0]) - 1)
                dst_l.append(int(parts[1]) - 1)

    N_tot, N_g = len(gi), len(y)
    src_np = np.array(src_l, dtype=np.int64)
    dst_np = np.array(dst_l, dtype=np.int64)
    deg = np.bincount(dst_np, minlength=N_tot).astype(np.float32)
    p95 = max(float(np.percentile(deg, 95)), 1.0)
    deg_ch = (deg / p95)[:, None]
    log_deg = (np.log1p(deg) / max(math.log1p(p95), 1.0))[:, None]
    nbr_deg_sum = np.zeros(N_tot, dtype=np.float32)
    np.add.at(nbr_deg_sum, dst_np, deg[src_np])
    nbr_deg_mean = (nbr_deg_sum / np.maximum(deg, 1.0) / p95)[:, None]
    feats_list.extend([deg_ch, log_deg, nbr_deg_mean])

    X_np = np.hstack(feats_list).astype(np.float32)
    g_sizes = np.bincount(gi, minlength=N_g).astype(np.float32)
    v_max = int(g_sizes.max())
    dense_mb = (N_g * v_max * v_max * 4.0) / (1024.0 ** 2)
    sparse_mb = ((len(src_np) * 16) + (N_tot * X_np.shape[1] * 4)) / (1024.0 ** 2)

    col = SparseBiomedGraphCollection(
        name=dataset_name, n_graphs=N_g, n_total_nodes=N_tot,
        n_channels=X_np.shape[1], n_classes=len(uniq_cls),
        src=torch.tensor(src_np, dtype=torch.int64, device=device),
        dst=torch.tensor(dst_np, dtype=torch.int64, device=device),
        deg=torch.tensor(deg, dtype=torch.float32, device=device),
        graph_id=torch.tensor(gi, dtype=torch.int64, device=device),
        graph_sizes=torch.tensor(g_sizes, dtype=torch.float32, device=device),
        X=torch.tensor(X_np, dtype=torch.float32, device=device),
        y=y, device=device,
    )
    return col, {
        "n_graphs": int(N_g), "n_total_nodes": int(N_tot), "n_edges": int(len(src_np)),
        "v_max": v_max, "n_raw_node_labels": int(len(uniq_nl)),
        "mem_reduction_x": round(dense_mb / max(sparse_mb, 1e-3), 1),
    }


def build_2hop_motif_candidates_gpu(col: SparseBiomedGraphCollection) -> Tuple[List[str], torch.Tensor]:
    """Upgrade candidate grammar with 2-hop sparse diffusion (`NBR_MEAN(NBR_MEAN(x))`) &
    local spatial heterogeneity (`SUB(NBR_MAX(x), NBR_MEAN(x))`) — directly testing Wall C on DD!"""
    base_names, F_base = build_sparse_graph_candidates_v9(col)
    C = col.n_channels
    tail = list(range(max(0, C - 3), C))
    key = sorted(set(list(range(min(10, C))) + tail))

    ex_names: List[str] = []
    ex_cols: List[torch.Tensor] = []
    for c in key:
        x = col.X[:, c]
        nm1 = col.nbr_mean(x)
        nm2 = col.nbr_mean(nm1)
        nx1 = col.nbr_max(x)
        het = nx1 - nm1
        for lbl, nf in (
            (f"NBR_MEAN(NBR_MEAN(x{c}))", nm2),
            (f"SUB(NBR_MAX(x{c}), NBR_MEAN(x{c}))", het),
            (f"MUL(x{c}, NBR_MEAN(NBR_MEAN(x{c})))", x * nm2),
        ):
            ex_names.append(f"SUM({lbl})"); ex_cols.append(col.pool_sum(nf))
            ex_names.append(f"MEAN({lbl})"); ex_cols.append(col.pool_mean(nf))

    return base_names + ex_names, torch.cat([F_base, torch.stack(ex_cols, dim=0)], dim=0)


def _eval_graph_dataset_5fold(
    col: SparseBiomedGraphCollection,
    all_names: Sequence[str],
    F_gpu: torch.Tensor,
    device: torch.device,
    *,
    gnn_epochs: int = 120,
    allowed_subset_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Standard 5-fold stratified CV comparing BagOfNodes, Pure Sparse GNN, Block-MDL Crystal,
    and TempCal+MDL Hybrid (+ optional zero-shot transferred macro subset!), with 0.0% Null FD."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    arms = ["BagOfNodes_Linear", "Pure_SparseGNN_Matched", "BiomedLangV10_BlockMDL_Crystal", "BiomedLangV10_TempCal_Hybrid"]
    if allowed_subset_indices is not None:
        arms.append("ZeroShot_CrossTumor_Macro")

    boa_cols = []
    for c in range(col.n_channels):
        boa_cols.append(col.pool_sum(col.X[:, c]).cpu().numpy())
        boa_cols.append(col.pool_mean(col.X[:, c]).cpu().numpy())
    X_boa = np.column_stack(boa_cols).astype(np.float64)

    rows, null_fds, temps, sel_exprs = [], [], [], []
    modes = {"Crystal_Only": 0, "Crystal_Plus_LogitRes": 0, "Joint_Injected_GNN": 0}

    for fold, (tr_val_idx, te_idx) in enumerate(skf.split(np.zeros(col.n_graphs), col.y)):
        rng_f = np.random.default_rng(42 + fold * 13)
        perm = rng_f.permutation(len(tr_val_idx))
        n_cf = max(30, int(0.18 * len(tr_val_idx)))
        cf_idx, tr_idx = tr_val_idx[perm[:n_cf]], tr_val_idx[perm[n_cf:]]

        # 1) BagOfNodes_Linear
        mu_b = X_boa[tr_idx].mean(0, keepdims=True)
        sd_b = np.maximum(X_boa[tr_idx].std(0, keepdims=True), 1e-6)
        clf_b = LogisticRegression(C=0.6, max_iter=350).fit((X_boa[tr_idx] - mu_b) / sd_b, col.y[tr_idx])
        p_b = clf_b.predict_proba((X_boa[te_idx] - mu_b) / sd_b)[:, 1]
        rows.append({"fold": fold, "arm": "BagOfNodes_Linear", **_cls_metrics(col.y[te_idx], p_b), "acc": round(float(accuracy_score(col.y[te_idx], (p_b >= 0.5).astype(int))), 4)})

        # 2) Pure_SparseGNN_Matched
        _, p_g, _, _, _ = _train_sparse_protein_gnn_calibrated(col, tr_idx, cf_idx, te_idx, epochs=gnn_epochs, seed=42 + fold)
        rows.append({"fold": fold, "arm": "Pure_SparseGNN_Matched", **_cls_metrics(col.y[te_idx], p_g), "acc": round(float(accuracy_score(col.y[te_idx], (p_g >= 0.5).astype(int))), 4)})

        # 3) Block-MDL Crystal
        crys = discover_block_mdl_crystal_gpu(all_names, F_gpu, col.y, col.n_classes, tr_idx, cf_idx, te_idx, device, max_terms=16, seed=42 + fold)
        sel_exprs.extend(crys["exprs"])
        p_c = crys["P_te"][:, 1]
        rows.append({"fold": fold, "arm": "BiomedLangV10_BlockMDL_Crystal", **_cls_metrics(col.y[te_idx], p_c), "acc": round(float(accuracy_score(col.y[te_idx], (p_c >= 0.5).astype(int))), 4)})

        # 4) TempCal Hybrid
        ent_h = _target_entropy_bits(col.y[tr_idx], col.n_classes)
        ent_f = min(max(ent_h, 0.25), 1.0)
        s_sc = 0.45 if len(cf_idx) < 200 else 0.85
        mdl_c = crys["nll_cf_bits"]

        p_cf_r, p_te_r, w_r, T_r, _ = _train_sparse_protein_gnn_calibrated(col, tr_idx, cf_idx, te_idx, extra_all=crys["X_all_crys"], base_logits_all=crys["Z_all"], epochs=gnn_epochs, seed=142 + fold)
        mdl_r = _bern_nll_bits(col.y[cf_idx].astype(np.float64), p_cf_r) + s_sc * ent_f * (2.5 + 0.7 * math.log2(1.0 + w_r)) + math.log2(3.0)

        p_cf_j, p_te_j, w_j, T_j, _ = _train_sparse_protein_gnn_calibrated(col, tr_idx, cf_idx, te_idx, extra_all=crys["X_all_crys"], epochs=gnn_epochs, seed=242 + fold)
        mdl_j = _bern_nll_bits(col.y[cf_idx].astype(np.float64), p_cf_j) + s_sc * ent_f * (2.5 + 0.7 * math.log2(1.0 + w_j)) + math.log2(3.0)
        temps.extend([T_r, T_j])

        _, md, ch_p = min([(mdl_c, "Crystal_Only", p_c), (mdl_r, "Crystal_Plus_LogitRes", p_te_r), (mdl_j, "Joint_Injected_GNN", p_te_j)], key=lambda t: t[0])
        modes[md] += 1
        rows.append({"fold": fold, "arm": "BiomedLangV10_TempCal_Hybrid", **_cls_metrics(col.y[te_idx], ch_p), "acc": round(float(accuracy_score(col.y[te_idx], (ch_p >= 0.5).astype(int))), 4)})

        # Optional 5) Zero-Shot Transferred Cross-Tumor Macros ONLY
        if allowed_subset_indices is not None and len(allowed_subset_indices) > 0:
            sub_names = [all_names[i] for i in allowed_subset_indices]
            sub_F = F_gpu[torch.tensor(allowed_subset_indices, dtype=torch.long, device=device)]
            c_zs = discover_block_mdl_crystal_gpu(sub_names, sub_F, col.y, col.n_classes, tr_idx, cf_idx, te_idx, device, max_terms=min(12, len(sub_names)), seed=42 + fold)
            p_zs = c_zs["P_te"][:, 1]
            rows.append({"fold": fold, "arm": "ZeroShot_CrossTumor_Macro", **_cls_metrics(col.y[te_idx], p_zs), "acc": round(float(accuracy_score(col.y[te_idx], (p_zs >= 0.5).astype(int))), 4)})

        # Shuffled-label Null Control
        y_sh = col.y.copy()
        np.random.default_rng(777 + fold * 17).shuffle(y_sh)
        cn = discover_block_mdl_crystal_gpu(all_names, F_gpu, y_sh, col.n_classes, tr_idx, cf_idx, te_idx, device, max_terms=12, seed=99 + fold)
        null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

    summ = {
        arm: {
            "auroc_mean": round(float(np.mean([r["auroc"] for r in rows if r["arm"] == arm])), 4),
            "auroc_std": round(float(np.std([r["auroc"] for r in rows if r["arm"] == arm])), 4),
            "acc_mean": round(float(np.mean([r["acc"] for r in rows if r["arm"] == arm])), 4),
        }
        for arm in arms
    }
    return {
        "summary": summ,
        "mdl_mode_counts": modes,
        "mean_temp_T": round(float(np.mean(temps)), 2),
        "shuffled_null_fd_rate": round(float(np.mean(null_fds)), 4),
        "selected_exprs": sel_exprs,
    }


def run_exp3_oncology_genotox_motifs(device: torch.device) -> Dict[str, Any]:
    print("\n=== Experiment 3: 4 New Biomedical Graph Benchmarks (`Mutagenicity`, `NCI109`, `DHFR`, `COX2`), Cross-Tumor Transfer & DD 2-Hop Motifs ===", flush=True)
    t0 = time.perf_counter()
    datasets_out: Dict[str, Any] = {}
    selected_corpus: List[str] = []

    # 1) Distill NCI1 oncology macros first for strict zero-shot NCI1 -> NCI109 cross-tumor transfer!
    col_nci1, _ = load_tu_graph_v10("NCI1", device)
    nm_nci1, F_nci1 = build_2hop_motif_candidates_gpu(col_nci1)
    r_nci1 = _eval_graph_dataset_5fold(col_nci1, nm_nci1, F_nci1, device, gnn_epochs=115)
    nci1_macros = [e for e, _ in collections.Counter(r_nci1["selected_exprs"]).most_common(16)]

    for ds_name, g_ep in (("Mutagenicity", 115), ("NCI109", 115), ("DHFR", 140), ("COX2", 140), ("DD", 95)):
        col, mstats = load_tu_graph_v10(ds_name, device)
        all_names, F_gpu = build_2hop_motif_candidates_gpu(col)
        zs_ids = None
        if ds_name == "NCI109":
            n2i = {nm: i for i, nm in enumerate(all_names)}
            zs_ids = [n2i[m] for m in nci1_macros if m in n2i]
        res = _eval_graph_dataset_5fold(col, all_names, F_gpu, device, gnn_epochs=g_ep, allowed_subset_indices=zs_ids)
        selected_corpus.extend(res["selected_exprs"])
        datasets_out[ds_name] = {
            "memory_stats": mstats,
            "n_candidates_2hop": len(all_names),
            "summary": res["summary"],
            "mdl_mode_counts": res["mdl_mode_counts"],
            "mean_temp_T": res["mean_temp_T"],
            "shuffled_null_fd_rate": res["shuffled_null_fd_rate"],
            "top_exprs": [e for e, _ in collections.Counter(res["selected_exprs"]).most_common(8)],
        }
        sm = res["summary"]
        zs_str = f" | ZS_NCI1->109={sm['ZeroShot_CrossTumor_Macro']['auroc_mean']:.4f}" if "ZeroShot_CrossTumor_Macro" in sm else ""
        print(
            f"  [{ds_name:12s} | N={col.n_graphs:4d}, Vmax={mstats['v_max']:4d}, FD={res['shuffled_null_fd_rate']:.2f}] "
            f"Bag={sm['BagOfNodes_Linear']['auroc_mean']:.4f} | GNN={sm['Pure_SparseGNN_Matched']['auroc_mean']:.4f} | "
            f"2HopCrys={sm['BiomedLangV10_BlockMDL_Crystal']['auroc_mean']:.4f}{zs_str} | "
            f"V10_Hyb={sm['BiomedLangV10_TempCal_Hybrid']['auroc_mean']:.4f} (Modes={res['mdl_mode_counts']})",
            flush=True,
        )

    return {
        "nci1_source_macros": nci1_macros,
        "datasets": datasets_out,
        "selected_expr_corpus": selected_corpus,
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }


if __name__ == "__main__":
    import json
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = run_exp3_oncology_genotox_motifs(dev)
    out_p = _THIS_DIR / "results" / "exp3_oncology_genotox_motifs_v10.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2))
    print(f"Saved Experiment 3 to {out_p} ({res['total_wall_s']}s)", flush=True)
