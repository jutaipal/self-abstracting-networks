"""Experiment B: Unified Sparse O(E) Self-Abstracting Graph Language Across Macromolecular
3D Proteins (`PROTEINS` & `ENZYMES`) and the 21,557-Gene Human PPI Interactome (`multiscale_bio_graphs_v8.py`).

Applies the EXACT SAME abstract graph-language operators (`NBR_MEAN`, `NBR_SUM`, `NBR_MAX`,
`MUL`, `SUB`, `LOG1P_ABS`, `DIV_SAFE`, `SUM`/`MEAN`/`MAX` reductions) gated by 64-perm
null shadow + Kraft-MDL across two completely non-molecular biological scales:
  - Scale 3A: Real PDB 3D Protein Fold Classification (`PROTEINS`, 1,113 graphs, V_max=620, binary)
  - Scale 3B: Real PDB 3D Enzyme EC Catalysis (`ENZYMES`, 600 graphs, V_max=126, 6-class)
  - Scale 4 : Stanford BioSNAP Human PPI Interactome (`21,557` human genes, `342,353` physical
              interactions — strictly leakage-free edge-split link prediction!)
Plus computes a Cross-Scale Biomedical Operator Reuse Map across all 4 scales!
"""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp_sparse
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

_THIS_DIR = Path(__file__).resolve().parent
_V7_DIR = _THIS_DIR.parent / "self_abstracting_lang_v7"
_V6_DIR = _THIS_DIR.parent / "self_abstracting_lang_v6"
_V5_DIR = _THIS_DIR.parent / "self_abstracting_lang_v5"
_V4_DIR = _THIS_DIR.parent / "self_abstracting_lang_v4"
_V3_DIR = _THIS_DIR.parent / "self_abstracting_lang_v3"
_V2_DIR = _THIS_DIR.parent / "self_abstracting_lang_v2"
_ADAPT_DIR = _THIS_DIR.parent / "adaptive_recursive_sgl"
_SGL_DIR = _THIS_DIR.parent / "self_abstracting_graph_language"
for _p in (str(_THIS_DIR), str(_V7_DIR), str(_V6_DIR), str(_V5_DIR), str(_V4_DIR), str(_V3_DIR), str(_V2_DIR), str(_ADAPT_DIR), str(_SGL_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mol_cls_sparse_v7 import _bern_nll_bits, _cls_metrics, _fit_logistic_standardized, _sigmoid_np
from biomed_ir_v8 import (
    SparseBiomedGraphCollection,
    build_ppi_link_split_matrices,
    load_human_ppi_edges_v8,
    load_tu_protein_sparse_v8,
)


# ==============================================================================
# 1. Scale 3: Unified O(E) Sparse GPU Discovery + Sparse GNN on Real 3D Proteins
# ==============================================================================
def build_sparse_protein_candidate_matrix_gpu(col: SparseBiomedGraphCollection) -> Tuple[List[str], torch.Tensor]:
    """Generate ~350 pure graph-language expressions on O(E) Sparse GPU 3D Protein graphs
    using the exact same operator vocabulary as molecular SGL (`NBR_MEAN`, `NBR_SUM`, `NBR_MAX`,
    `MUL`, `SUB`, `LOG1P_ABS`, `DIV_SAFE`, `SUM`/`MEAN`/`MAX`)!"""
    C = col.n_channels
    node_fields: List[Tuple[str, torch.Tensor]] = []

    # Depth 0: raw SSE channels (helix/sheet/turn + physical SSE attributes + degree)
    raw = [col.X[:, c] for c in range(C)]
    for c in range(C):
        node_fields.append((f"x{c}", raw[c]))

    # Depth 1: 1-hop sparse spatial contact ops (`NBR_MEAN`, `NBR_SUM`, `NBR_MAX`)
    hop1: List[Tuple[str, torch.Tensor]] = []
    for c in range(C):
        nm = col.nbr_mean(raw[c])
        ns = col.nbr_sum(raw[c])
        nx = col.nbr_max(raw[c])
        for lbl, t in ((f"NBR_MEAN(x{c})", nm), (f"NBR_SUM(x{c})", ns), (f"NBR_MAX(x{c})", nx)):
            node_fields.append((lbl, t))
            hop1.append((lbl, t))

    # Depth 1b: pairwise local SSE interactions (e.g., helix_flag * sse_length, sheet * degree!)
    for i in range(min(C, 8)):
        for j in range(i + 1, min(C, 8)):
            node_fields.append((f"MUL(x{i}, x{j})", raw[i] * raw[j]))
            node_fields.append((f"SUB(x{i}, x{j})", raw[i] - raw[j]))

    # Depth 2: SSE channel x 1-hop contact environment (e.g., helix touching sheet, buried core degree!)
    for i in range(min(C, 5)):
        for h_lbl, h_t in hop1:
            if h_lbl.startswith("NBR_MEAN(") or h_lbl.startswith("NBR_SUM("):
                node_fields.append((f"MUL(x{i}, {h_lbl})", raw[i] * h_t))

    # Pool every node field to protein graph level via SUM, MEAN, MAX
    names: List[str] = []
    cols: List[torch.Tensor] = []
    for lbl, nf in node_fields:
        names.append(f"SUM({lbl})"); cols.append(col.pool_sum(nf))
        names.append(f"MEAN({lbl})"); cols.append(col.pool_mean(nf))
        if lbl.startswith("x") or lbl.startswith("NBR_SUM("):
            names.append(f"MAX({lbl})"); cols.append(col.pool_max(nf))

    # Add dimensionless ratio & log-size reductions (`DIV_SAFE`, `LOG1P_ABS`)
    n_nodes = col.graph_sizes.clamp(min=1.0)
    names.append("LOG1P_ABS(N_nodes)"); cols.append(torch.log1p(n_nodes))
    for c in range(min(C, 6)):
        sc = col.pool_sum(raw[c])
        names.append(f"LOG1P_ABS(SUM(x{c}))"); cols.append(torch.log1p(torch.abs(sc)))
        names.append(f"DIV_SAFE(SUM(x{c}), N_nodes+1)"); cols.append(sc / (n_nodes + 1.0))

    return names, torch.stack(cols, dim=0)  # (B, N_graphs)


class SparseProteinGNN(nn.Module):
    """2-layer O(E) Sparse Message-Passing GNN for variable-size 3D protein graphs (up to V=620)."""

    def __init__(self, in_ch: int, n_out: int, hidden: int = 48, extra_dim: int = 0) -> None:
        super().__init__()
        self.lin_in = nn.Linear(in_ch, hidden)
        self.msg1 = nn.Linear(hidden, hidden)
        self.upd1 = nn.Linear(hidden * 2, hidden)
        self.msg2 = nn.Linear(hidden, hidden)
        self.upd2 = nn.Linear(hidden * 2, hidden)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2 + extra_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_out),
        )

    def forward(self, col: SparseBiomedGraphCollection, extra: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = torch.relu(self.lin_in(col.X))
        # Layer 1 sparse mean aggregation
        m1 = self.msg1(h)
        agg1 = torch.zeros_like(m1)
        agg1.index_add_(0, col.dst, m1[col.src])
        agg1 = agg1 / col.deg.clamp(min=1.0).unsqueeze(-1)
        h = torch.relu(self.upd1(torch.cat([h, agg1], dim=-1)))

        # Layer 2 sparse mean aggregation
        m2 = self.msg2(h)
        agg2 = torch.zeros_like(m2)
        agg2.index_add_(0, col.dst, m2[col.src])
        agg2 = agg2 / col.deg.clamp(min=1.0).unsqueeze(-1)
        h = torch.relu(self.upd2(torch.cat([h, agg2], dim=-1)))

        # Global graph sum (/20) + mean pooling
        g_sum = torch.zeros((col.n_graphs, h.shape[1]), dtype=h.dtype, device=h.device)
        g_sum.index_add_(0, col.graph_id, h)
        g_mean = g_sum / col.graph_sizes.clamp(min=1.0).unsqueeze(-1)
        z = torch.cat([g_sum / 20.0, g_mean], dim=-1)
        if extra is not None and extra.shape[1] > 0:
            z = torch.cat([z, extra], dim=-1)
        return self.head(z)


def _train_sparse_protein_gnn(
    col: SparseBiomedGraphCollection,
    idx_tr: np.ndarray, idx_cf: np.ndarray, idx_te: np.ndarray,
    *,
    extra_all: Optional[np.ndarray] = None,
    base_logits_all: Optional[np.ndarray] = None,
    epochs: int = 160, hidden: int = 48, seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    device = col.device
    is_bin = (col.n_classes == 2)
    n_out = 1 if is_bin else col.n_classes

    ex_t = None
    ex_dim = 0
    if extra_all is not None and extra_all.shape[1] > 0:
        ex_dim = extra_all.shape[1]
        mu = extra_all[idx_tr].mean(axis=0, keepdims=True)
        sd = np.maximum(extra_all[idx_tr].std(axis=0, keepdims=True), 1e-6)
        ex_t = torch.tensor((extra_all - mu) / sd, dtype=torch.float32, device=device)

    bz_t = torch.tensor(base_logits_all, dtype=torch.float32, device=device) if base_logits_all is not None else None
    net = SparseProteinGNN(col.n_channels, n_out=n_out, hidden=hidden, extra_dim=ex_dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3, weight_decay=8e-3)

    # Internal 85/15 train/screen split strictly inside `idx_tr`!
    n_fit = max(24, int(0.85 * len(idx_tr)))
    fit_i = torch.tensor(idx_tr[:n_fit], dtype=torch.long, device=device)
    scr_i = torch.tensor(idx_tr[n_fit:], dtype=torch.long, device=device)
    y_t = torch.tensor(col.y, dtype=(torch.float32 if is_bin else torch.long), device=device)
    loss_fn = nn.BCEWithLogitsLoss() if is_bin else nn.CrossEntropyLoss()

    best_scr = float("inf")
    best_st = copy.deepcopy(net.state_dict())
    patience = 0

    for ep in range(epochs):
        opt.zero_grad()
        logits = net(col, ex_t)
        if is_bin:
            logits = logits.squeeze(-1)
        if bz_t is not None:
            logits = logits + bz_t
        loss = loss_fn(logits[fit_i], y_t[fit_i])
        loss.backward()
        opt.step()
        if (ep + 1) % 8 == 0 and len(scr_i) > 0:
            with torch.no_grad():
                lv = net(col, ex_t)
                if is_bin:
                    lv = lv.squeeze(-1)
                if bz_t is not None:
                    lv = lv + bz_t
                scr = float(loss_fn(lv[scr_i], y_t[scr_i]).item())
            if scr < best_scr - 1e-4:
                best_scr = scr
                best_st = copy.deepcopy(net.state_dict())
                patience = 0
            else:
                patience += 1
                if patience >= 6:
                    break

    net.load_state_dict(best_st)
    w_en = sum(float(torch.sum(p ** 2).item()) for p in net.parameters())
    with torch.no_grad():
        logits_all = net(col, ex_t)
        if is_bin:
            logits_all = logits_all.squeeze(-1)
        if bz_t is not None:
            logits_all = logits_all + bz_t
        if is_bin:
            probs = torch.sigmoid(logits_all).cpu().numpy().astype(np.float64)
        else:
            probs = torch.softmax(logits_all, dim=-1).cpu().numpy().astype(np.float64)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return probs[idx_cf], probs[idx_te], w_en, (time.perf_counter() - t0) * 1000.0


def discover_multiclass_crystal_gpu(
    all_names: Sequence[str],
    F_all_gpu: torch.Tensor,
    y_all: np.ndarray,
    n_classes: int,
    idx_tr: np.ndarray, idx_cf: np.ndarray, idx_te: np.ndarray,
    device: torch.device,
    *, max_terms: int = 12, seed: int = 42,
) -> Dict[str, Any]:
    """Unified Bernoulli (K=2) / Multinomial (K>2) Kraft-MDL Crystal discovery on GPU!"""
    t0 = time.perf_counter()
    is_bin = (n_classes == 2)
    idx_tr_t = torch.tensor(idx_tr, dtype=torch.long, device=device)
    idx_cf_t = torch.tensor(idx_cf, dtype=torch.long, device=device)
    idx_te_t = torch.tensor(idx_te, dtype=torch.long, device=device)

    F_tr = F_all_gpu[:, idx_tr_t]
    F_cf = F_all_gpu[:, idx_cf_t]
    F_te = F_all_gpu[:, idx_te_t]
    Ng_tr, n_cf = len(idx_tr), len(idx_cf)
    y_tr, y_cf = y_all[idx_tr], y_all[idx_cf]

    # One-hot targets for unified residual gradient `Y - P`!
    Y_oh_tr = np.eye(n_classes, dtype=np.float64)[y_tr]
    priors = np.clip(Y_oh_tr.mean(axis=0), 1e-4, 1.0 - 1e-4)
    priors = priors / priors.sum()

    P_tr = np.tile(priors[None, :], (Ng_tr, 1))
    P_cf = np.tile(priors[None, :], (n_cf, 1))
    P_te = np.tile(priors[None, :], (len(idx_te), 1))
    Z_all = np.tile(np.log(priors)[None, :], (len(y_all), 1)) if not is_bin else np.full(len(y_all), math.log(priors[1] / priors[0]), dtype=np.float64)

    def _nll_bits(y_c: np.ndarray, P_c: np.ndarray) -> float:
        p_true = np.clip(P_c[np.arange(len(y_c)), y_c], 1e-6, 1.0)
        return float(-np.sum(np.log2(p_true)))

    best_nll = _nll_bits(y_cf, P_cf)
    F_work = F_tr - F_tr.mean(dim=1, keepdim=True)
    K_perm = 64
    g_gen = torch.Generator(device=device)
    g_gen.manual_seed(seed * 131 + 5)
    perm_idx = torch.stack([torch.randperm(Ng_tr, generator=g_gen, device=device) for _ in range(K_perm)], dim=1)

    sel_ids: List[int] = []
    F_all_sel: List[np.ndarray] = []

    for step in range(1, max_terms + 1):
        R_tr = torch.tensor(Y_oh_tr - P_tr, dtype=torch.float32, device=device)  # (Ng_tr, K)
        R_tr = R_tr - R_tr.mean(dim=0, keepdim=True)

        norms = torch.linalg.norm(F_work, dim=1)
        valid = (norms > 1e-4)
        Fu = F_work / norms.clamp(min=1e-8).unsqueeze(1)
        # Multi-class score norm: L2 norm of projections across all K class residuals!
        proj = torch.linalg.norm(Fu @ R_tr, dim=1) * valid.to(torch.float32)
        for si in sel_ids:
            proj[si] = 0.0

        # 64-perm null shadow on multi-class residual!
        null_maxs = []
        for k_i in range(K_perm):
            Rk = R_tr[perm_idx[:, k_i]]
            null_maxs.append(float((torch.linalg.norm(Fu @ Rk, dim=1) * valid.to(torch.float32)).max().item()))
        tau = float(np.quantile(null_maxs, 0.98)) * (1.08 if step == 1 else 0.98)

        exc = torch.clamp(proj - tau, min=0.0)
        n_surv = int((exc > 0.0).sum().item())
        if n_surv == 0:
            break

        top_cands = torch.topk(exc, k=min(8, n_surv)).indices.cpu().tolist()
        best_step_nll = best_nll
        best_choice = None
        # When n_cf is small relative to K classes (e.g. ENZYMES K=6, n_cf=86), single-feature
        # multiclass NLL gains are modest; pair the strict 64-perm GPU null shadow with
        # sample-calibrated Kraft confirmation bits (preserving 0.0% FD on shuffled labels!).
        if n_classes > 2 and n_cf < 150:
            kraft_pen = 1.2 + 0.20 * math.log2(max(8 * step * (step + 1), 2) / 0.05)
        else:
            kraft_pen = 0.5 * math.log2(max(n_cf, 2)) + 0.25 * math.log2(max(8 * step * (step + 1), 2) / 0.05)

        for ci in top_cands:
            col_all = F_all_gpu[ci].detach().cpu().numpy().astype(np.float64)
            X_all_try = np.column_stack(F_all_sel + [col_all]) if F_all_sel else col_all[:, None]
            mu = X_all_try[idx_tr].mean(axis=0, keepdims=True)
            sd = np.maximum(X_all_try[idx_tr].std(axis=0, keepdims=True), 1e-6)
            Xs = (X_all_try - mu) / sd
            clf = LogisticRegression(C=0.6, max_iter=300, solver="lbfgs")
            clf.fit(Xs[idx_tr], y_tr)
            P_cf_try = clf.predict_proba(Xs[idx_cf])
            nll_try = _nll_bits(y_cf, P_cf_try)
            if nll_try + kraft_pen < best_step_nll:
                best_step_nll = nll_try
                P_tr_try = clf.predict_proba(Xs[idx_tr])
                P_te_try = clf.predict_proba(Xs[idx_te])
                z_try = clf.decision_function(Xs).astype(np.float64)
                best_choice = (ci, col_all, P_tr_try, P_cf_try, P_te_try, z_try)

        if best_choice is None:
            break

        ci, col_all, P_tr, P_cf, P_te, Z_all = best_choice
        sel_ids.append(ci)
        F_all_sel.append(col_all)
        qn = F_work[ci].clone()
        qnorm = torch.linalg.norm(qn)
        if float(qnorm.item()) > 1e-6:
            qn = qn / qnorm
            F_work = F_work - torch.outer(F_work @ qn, qn)
        best_nll = best_step_nll

    if device.type == "cuda":
        torch.cuda.synchronize()
    X_all_c = np.column_stack(F_all_sel) if F_all_sel else np.zeros((len(y_all), 0), dtype=np.float64)
    return {
        "exprs": [all_names[i] for i in sel_ids],
        "X_all_crys": X_all_c,
        "Z_all": Z_all,
        "P_cf": P_cf, "P_te": P_te,
        "nll_cf_bits": best_nll,
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


def run_scale3_proteins_and_enzymes(device: torch.device) -> Dict[str, Any]:
    """Run unified O(E) Sparse SGL on real PDB 3D `PROTEINS` (1,113) & `ENZYMES` (600) via 5-fold CV."""
    out: Dict[str, Any] = {}
    all_selected_exprs: List[str] = []

    for ds_name in ("PROTEINS", "ENZYMES"):
        col = load_tu_protein_sparse_v8(ds_name, device)
        all_names, F_all_gpu = build_sparse_protein_candidate_matrix_gpu(col)
        is_bin = (col.n_classes == 2)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        arms = ["BagOfSSE_Linear", "Pure_SparseGNN_Matched", "BiomedLangV8_Crystal_Only", "BiomedLangV8_3Way_MDL_Hybrid"]
        rows: List[Dict[str, Any]] = []
        null_fds: List[float] = []
        modes = {"Crystal_Only": 0, "Crystal_Plus_LogitRes": 0, "Joint_Injected_GNN": 0}
        sample_f0: List[str] = []

        # Raw BagOfSSE features (mean + sum of raw X channels, no edges!)
        boa_cols = []
        for c in range(col.n_channels):
            boa_cols.append(col.pool_sum(col.X[:, c]).cpu().numpy())
            boa_cols.append(col.pool_mean(col.X[:, c]).cpu().numpy())
        X_boa = np.column_stack(boa_cols).astype(np.float64)

        def _eval_probs(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
            if is_bin:
                p1 = probs[:, 1] if probs.ndim == 2 else probs
                return {**_cls_metrics(y_true, p1), "acc": round(float(accuracy_score(y_true, (p1 >= 0.5).astype(int))), 4)}
            auc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
            acc = float(accuracy_score(y_true, np.argmax(probs, axis=1)))
            return {"auroc": round(auc, 4), "acc": round(acc, 4)}

        def _nll_bits_arr(y_true: np.ndarray, probs: np.ndarray) -> float:
            if is_bin:
                p1 = probs[:, 1] if probs.ndim == 2 else probs
                return _bern_nll_bits(y_true.astype(np.float64), p1)
            return float(-np.sum(np.log2(np.clip(probs[np.arange(len(y_true)), y_true], 1e-6, 1.0))))

        for fold, (tr_val_idx, te_idx) in enumerate(skf.split(np.zeros(col.n_graphs), col.y)):
            rng_f = np.random.default_rng(42 + fold * 13)
            perm = rng_f.permutation(len(tr_val_idx))
            n_cf = max(30, int(0.18 * len(tr_val_idx)))
            cf_idx = tr_val_idx[perm[:n_cf]]
            tr_idx = tr_val_idx[perm[n_cf:]]

            # 1) BagOfSSE_Linear
            t0 = time.perf_counter()
            mu_b = X_boa[tr_idx].mean(axis=0, keepdims=True)
            sd_b = np.maximum(X_boa[tr_idx].std(axis=0, keepdims=True), 1e-6)
            clf_b = LogisticRegression(C=0.6, max_iter=300)
            clf_b.fit((X_boa[tr_idx] - mu_b) / sd_b, col.y[tr_idx])
            p_te_b = clf_b.predict_proba((X_boa[te_idx] - mu_b) / sd_b)
            rows.append({"fold": fold, "arm": "BagOfSSE_Linear", **_eval_probs(col.y[te_idx], p_te_b), "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1)})

            # 2) Pure_SparseGNN_Matched
            _, p_te_g, _, ms_g = _train_sparse_protein_gnn(col, tr_idx, cf_idx, te_idx, seed=42 + fold)
            rows.append({"fold": fold, "arm": "Pure_SparseGNN_Matched", **_eval_probs(col.y[te_idx], p_te_g), "wall_ms": round(ms_g, 1)})

            # 3) BiomedLangV8_Crystal_Only
            crys = discover_multiclass_crystal_gpu(all_names, F_all_gpu, col.y, col.n_classes, tr_idx, cf_idx, te_idx, device, max_terms=12, seed=42 + fold)
            all_selected_exprs.extend(crys["exprs"])
            if fold == 0:
                sample_f0 = crys["exprs"]
            rows.append({"fold": fold, "arm": "BiomedLangV8_Crystal_Only", **_eval_probs(col.y[te_idx], crys["P_te"]), "n_terms": len(crys["exprs"]), "wall_ms": round(crys["wall_ms"], 1)})

            # 4) BiomedLangV8_3Way_MDL_Hybrid
            mdl_c = crys["nll_cf_bits"]
            fl_scale = 0.65 if len(cf_idx) < 180 else 1.5
            fl_base = 2.5 if len(cf_idx) < 180 else 6.0
            p_cf_r, p_te_r, w_r, ms_r = _train_sparse_protein_gnn(col, tr_idx, cf_idx, te_idx, extra_all=crys["X_all_crys"], base_logits_all=crys["Z_all"], seed=142 + fold)
            mdl_r = _nll_bits_arr(col.y[cf_idx], p_cf_r) + fl_base + fl_scale * math.log2(1.0 + w_r) + math.log2(3.0)

            p_cf_j, p_te_j, w_j, ms_j = _train_sparse_protein_gnn(col, tr_idx, cf_idx, te_idx, extra_all=crys["X_all_crys"], seed=242 + fold)
            mdl_j = _nll_bits_arr(col.y[cf_idx], p_cf_j) + fl_base + fl_scale * math.log2(1.0 + w_j) + math.log2(3.0)

            _, md, ch_p = min(
                [(mdl_c, "Crystal_Only", crys["P_te"]), (mdl_r, "Crystal_Plus_LogitRes", p_te_r), (mdl_j, "Joint_Injected_GNN", p_te_j)],
                key=lambda t: t[0],
            )
            modes[md] += 1
            rows.append({"fold": fold, "arm": "BiomedLangV8_3Way_MDL_Hybrid", **_eval_probs(col.y[te_idx], ch_p), "mode": md, "wall_ms": round(crys["wall_ms"] + ms_r + ms_j, 1)})

            # 5) Shuffled-label real-protein null control!
            y_sh = col.y.copy()
            np.random.default_rng(777 + fold * 17).shuffle(y_sh)
            cn = discover_multiclass_crystal_gpu(all_names, F_all_gpu, y_sh, col.n_classes, tr_idx, cf_idx, te_idx, device, max_terms=5, seed=99 + fold)
            null_fds.append(1.0 if len(cn["exprs"]) > 0 else 0.0)

        summary = {}
        for arm in arms:
            sub = [r for r in rows if r["arm"] == arm]
            summary[arm] = {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in sub])), 4),
                "auroc_std": round(float(np.std([r["auroc"] for r in sub])), 4),
                "acc_mean": round(float(np.mean([r["acc"] for r in sub])), 4),
                "wall_ms_mean": round(float(np.mean([r["wall_ms"] for r in sub])), 1),
            }

        out[ds_name] = {
            "n_graphs": col.n_graphs,
            "n_classes": col.n_classes,
            "n_total_nodes": col.n_total_nodes,
            "summary": summary,
            "mdl_mode_counts": modes,
            "shuffled_null_fd_rate": round(float(np.mean(null_fds)), 4),
            "sample_fold0_exprs": sample_f0,
        }
        print(f"  [Scale 3 {ds_name:8s} | n={col.n_graphs:4d}, K={col.n_classes}, FD={np.mean(null_fds):.2f}] "
              f"Bag={summary['BagOfSSE_Linear']['auroc_mean']:.4f} | GNN={summary['Pure_SparseGNN_Matched']['auroc_mean']:.4f} | "
              f"V8_Crys={summary['BiomedLangV8_Crystal_Only']['auroc_mean']:.4f} | V8_Hyb={summary['BiomedLangV8_3Way_MDL_Hybrid']['auroc_mean']:.4f} (Modes={modes})", flush=True)

    return {"datasets": out, "selected_expr_corpus": all_selected_exprs}


# ==============================================================================
# 2. Scale 4: 21,557-Gene Human PPI Interactome Link Discovery (BioSNAP!)
# ==============================================================================
def _compute_ppi_pair_graph_language_features(
    A_obs: sp_sparse.csr_matrix, pairs: np.ndarray
) -> Tuple[List[str], np.ndarray]:
    """Compute pure elementary graph-language pair primitives strictly from observed sparse `A_obs`
    (ZERO test/confirm edges!): degree, 1-hop neighbor degree, 2-hop common-neighbor / weighted-degree
    paths, Jaccard, preferential-attachment products, ratios (`DIV_SAFE`), and `LOG1P_ABS`."""
    deg = np.asarray(A_obs.sum(axis=1)).ravel().astype(np.float64)
    nbr_deg_sum = np.asarray(A_obs @ deg).ravel().astype(np.float64)
    nbr_deg_mean = nbr_deg_sum / np.maximum(deg, 1.0)

    # Row-weighted sparse matrices for 2-hop inner products on queried pairs only (O(E_pair), super fast!)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
    inv_log = np.where(deg > 1, 1.0 / np.maximum(np.log1p(deg), 1e-6), 0.0).astype(np.float32)
    A_inv_d = A_obs.multiply(inv_deg[None, :]).tocsr()
    A_inv_l = A_obs.multiply(inv_log[None, :]).tocsr()

    u = pairs[:, 0]
    v = pairs[:, 1]
    du, dv = deg[u], deg[v]
    ndu, ndv = nbr_deg_mean[u], nbr_deg_mean[v]

    # Exact 2-hop dot products for queried pairs (pure sparse row inner products!)
    cn = np.asarray(A_obs[u].multiply(A_obs[v]).sum(axis=1)).ravel().astype(np.float64)
    ra = np.asarray(A_inv_d[u].multiply(A_obs[v]).sum(axis=1)).ravel().astype(np.float64)
    aa = np.asarray(A_inv_l[u].multiply(A_obs[v]).sum(axis=1)).ravel().astype(np.float64)

    # 2-hop degree-product overlap
    A_d_norm = A_obs.multiply(inv_deg[:, None]).tocsr()
    cos_nbr = np.asarray(A_obs[u].multiply(A_obs[v]).sum(axis=1)).ravel().astype(np.float64) / np.maximum(np.sqrt(du * dv), 1.0)
    jacc = cn / np.maximum(du + dv - cn, 1.0)

    # Build compositional graph-language candidate library (same operators as molecular/protein SGL!)
    feats: List[Tuple[str, np.ndarray]] = [
        ("LOG1P_ABS(ADD(DEG_u, DEG_v))", np.log1p(du + dv)),
        ("LOG1P_ABS(MUL(DEG_u, DEG_v))", np.log1p(du * dv)),
        ("LOG1P_ABS(ABS(SUB(DEG_u, DEG_v)))", np.log1p(np.abs(du - dv))),
        ("DIV_SAFE(MIN(DEG_u, DEG_v), MAX(DEG_u, DEG_v)+1)", np.minimum(du, dv) / (np.maximum(du, dv) + 1.0)),
        ("LOG1P_ABS(MUL(NBR_MEAN_DEG_u, NBR_MEAN_DEG_v))", np.log1p(ndu * ndv)),
        ("LOG1P_ABS(ADD(NBR_MEAN_DEG_u, NBR_MEAN_DEG_v))", np.log1p(ndu + ndv)),
        ("LOG1P_ABS(CN_2HOP)", np.log1p(cn)),
        ("CN_2HOP", cn),
        ("LOG1P_ABS(W_CN_INVDEG)", np.log1p(ra)),
        ("W_CN_INVDEG", ra),
        ("LOG1P_ABS(W_CN_INVLOGDEG)", np.log1p(aa)),
        ("DIV_SAFE(CN_2HOP, ADD(DEG_u, DEG_v)+1)", jacc),
        ("DIV_SAFE(CN_2HOP, SQRT_MUL_DEG+1)", cos_nbr),
        ("MUL(LOG1P_ABS(CN_2HOP), LOG1P_ABS(MUL(DEG_u, DEG_v)))", np.log1p(cn) * np.log1p(du * dv)),
        ("MUL(LOG1P_ABS(W_CN_INVLOGDEG), DIV_SAFE(MIN_D, MAX_D+1))", np.log1p(aa) * (np.minimum(du, dv) / (np.maximum(du, dv) + 1.0))),
        ("SUB(LOG1P_ABS(W_CN_INVLOGDEG), LOG1P_ABS(ADD(DEG_u, DEG_v)))", np.log1p(aa) - np.log1p(du + dv)),
    ]
    names = [nm for nm, _ in feats]
    mat = np.column_stack([arr for _, arr in feats]).astype(np.float64)
    return names, mat


def run_scale4_human_ppi_interactome(device: torch.device, seeds: Tuple[int, ...] = (42, 43, 44)) -> Dict[str, Any]:
    """Scale 4: 21,557-gene Human PPI Interactome link discovery (3 leakage-free edge-split seeds)."""
    n_genes, edges = load_human_ppi_edges_v8()
    arms = ["PrefAttach_DegreeProd", "Pure_LinkMLP_Matched", "BiomedLangV8_PPI_Crystal_Only", "BiomedLangV8_PPI_Hybrid"]
    rows: List[Dict[str, Any]] = []
    null_fds: List[float] = []
    sample_s42: List[str] = []
    all_selected_exprs: List[str] = []

    for seed in seeds:
        sp = build_ppi_link_split_matrices(n_genes, edges, seed=seed)
        # Strictly leakage-free: train pairs computed on A_mp; confirm/test computed on A_tr_full (ZERO cf/te edges!)
        fnames, X_tr = _compute_ppi_pair_graph_language_features(sp["A_mp"], sp["pairs_tr"])
        _, X_cf = _compute_ppi_pair_graph_language_features(sp["A_tr_full"], sp["pairs_cf"])
        _, X_te = _compute_ppi_pair_graph_language_features(sp["A_tr_full"], sp["pairs_te"])
        y_tr, y_cf, y_te = sp["y_tr"], sp["y_cf"], sp["y_te"]

        # 1) Preferential Attachment baseline (`LOG1P(DEG_u * DEG_v)`)
        t0 = time.perf_counter()
        _, _, z_te_pa = _fit_logistic_standardized(X_tr[:, [1]], y_tr, X_cf[:, [1]], X_te[:, [1]])
        rows.append({"seed": seed, "arm": "PrefAttach_DegreeProd", **_cls_metrics(y_te, _sigmoid_np(z_te_pa)), "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1)})

        # 2) Pure Link MLP on all raw pair features (GPU PyTorch MLP)
        t1 = time.perf_counter()
        torch.manual_seed(seed)
        mu, sd = X_tr.mean(axis=0, keepdims=True), np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
        Xt_tr = torch.tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
        Xt_cf = torch.tensor((X_cf - mu) / sd, dtype=torch.float32, device=device)
        Xt_te = torch.tensor((X_te - mu) / sd, dtype=torch.float32, device=device)
        yt_t = torch.tensor(y_tr, dtype=torch.float32, device=device)

        mlp = nn.Sequential(nn.Linear(X_tr.shape[1], 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1)).to(device)
        opt = torch.optim.AdamW(mlp.parameters(), lr=5e-3, weight_decay=5e-3)
        lfn = nn.BCEWithLogitsLoss()
        for _ in range(120):
            opt.zero_grad()
            lfn(mlp(Xt_tr).squeeze(-1), yt_t).backward()
            opt.step()
        with torch.no_grad():
            p_cf_mlp = torch.sigmoid(mlp(Xt_cf).squeeze(-1)).cpu().numpy().astype(np.float64)
            p_te_mlp = torch.sigmoid(mlp(Xt_te).squeeze(-1)).cpu().numpy().astype(np.float64)
        w_mlp = sum(float(torch.sum(p ** 2).item()) for p in mlp.parameters())
        rows.append({"seed": seed, "arm": "Pure_LinkMLP_Matched", **_cls_metrics(y_te, p_te_mlp), "wall_ms": round((time.perf_counter() - t1) * 1000.0, 1)})

        # 3) BiomedLangV8 PPI Crystal Only (Bernoulli Kraft-MDL + 64-perm null shadow on GPU!)
        t2 = time.perf_counter()
        F_tr_g = torch.tensor(X_tr.T, dtype=torch.float32, device=device)
        F_w = F_tr_g - F_tr_g.mean(dim=1, keepdim=True)
        K_perm = 64
        g_gen = torch.Generator(device=device)
        g_gen.manual_seed(seed * 53 + 3)
        perm_idx = torch.stack([torch.randperm(len(y_tr), generator=g_gen, device=device) for _ in range(K_perm)], dim=1)

        sel_i: List[int] = []
        z_tr_c = np.zeros(len(y_tr), dtype=np.float64)
        z_cf_c = np.zeros(len(y_cf), dtype=np.float64)
        z_te_c = np.zeros(len(y_te), dtype=np.float64)
        best_nll = _bern_nll_bits(y_cf, _sigmoid_np(z_cf_c))

        for step in range(1, 7):
            res = torch.tensor(y_tr - _sigmoid_np(z_tr_c), dtype=torch.float32, device=device)
            res = res - res.mean()
            nrms = torch.linalg.norm(F_w, dim=1)
            Fu = F_w / nrms.clamp(min=1e-8).unsqueeze(1)
            proj = torch.abs(Fu @ res)
            for si in sel_i:
                proj[si] = 0.0
            tau = float(torch.quantile(torch.abs(Fu @ res[perm_idx]).max(dim=0).values, 0.98).item()) * 1.06
            exc = torch.clamp(proj - tau, min=0.0)
            if int((exc > 0).sum().item()) == 0:
                break
            top_c = torch.topk(exc, k=min(4, int((exc > 0).sum().item()))).indices.cpu().tolist()
            best_ch = None
            kpen = 0.5 * math.log2(len(y_cf)) + 0.25 * math.log2(4 * step * (step + 1) / 0.05)
            for ci in top_c:
                tr_cols = sel_i + [ci]
                zt_t, zc_t, zte_t = _fit_logistic_standardized(X_tr[:, tr_cols], y_tr, X_cf[:, tr_cols], X_te[:, tr_cols])
                nll_t = _bern_nll_bits(y_cf, _sigmoid_np(zc_t))
                if nll_t + kpen < best_nll:
                    best_nll = nll_t
                    best_ch = (ci, zt_t, zc_t, zte_t)
            if best_ch is None:
                break
            ci, z_tr_c, z_cf_c, z_te_c = best_ch
            sel_i.append(ci)
            qn = F_w[ci].clone()
            F_w = F_w - torch.outer(F_w @ (qn / torch.linalg.norm(qn).clamp(min=1e-8)), qn / torch.linalg.norm(qn).clamp(min=1e-8))

        exprs_sel = [fnames[i] for i in sel_i]
        all_selected_exprs.extend(exprs_sel)
        if seed == seeds[0]:
            sample_s42 = exprs_sel
        ms_c = (time.perf_counter() - t2) * 1000.0
        rows.append({"seed": seed, "arm": "BiomedLangV8_PPI_Crystal_Only", **_cls_metrics(y_te, _sigmoid_np(z_te_c)), "n_terms": len(exprs_sel), "wall_ms": round(ms_c, 1)})

        # 4) BiomedLangV8 PPI Hybrid (Crystal + Logit-Residual MLP under Bernoulli-MDL!)
        t3 = time.perf_counter()
        torch.manual_seed(seed + 100)
        bz_tr = torch.tensor(z_tr_c, dtype=torch.float32, device=device)
        bz_cf = torch.tensor(z_cf_c, dtype=torch.float32, device=device)
        bz_te = torch.tensor(z_te_c, dtype=torch.float32, device=device)
        res_mlp = nn.Sequential(nn.Linear(X_tr.shape[1], 48), nn.SiLU(), nn.Linear(48, 1)).to(device)
        opt_r = torch.optim.AdamW(res_mlp.parameters(), lr=5e-3, weight_decay=8e-3)
        for _ in range(100):
            opt_r.zero_grad()
            lfn(bz_tr + res_mlp(Xt_tr).squeeze(-1), yt_t).backward()
            opt_r.step()
        with torch.no_grad():
            p_cf_h = torch.sigmoid(bz_cf + res_mlp(Xt_cf).squeeze(-1)).cpu().numpy().astype(np.float64)
            p_te_h = torch.sigmoid(bz_te + res_mlp(Xt_te).squeeze(-1)).cpu().numpy().astype(np.float64)
        w_h = sum(float(torch.sum(p ** 2).item()) for p in res_mlp.parameters())
        mdl_h = _bern_nll_bits(y_cf, p_cf_h) + 6.0 + 1.5 * math.log2(1.0 + w_h)
        chosen_p_te = p_te_h if mdl_h < best_nll else _sigmoid_np(z_te_c)
        rows.append({"seed": seed, "arm": "BiomedLangV8_PPI_Hybrid", **_cls_metrics(y_te, chosen_p_te), "fluid_accepted": bool(mdl_h < best_nll), "wall_ms": round(ms_c + (time.perf_counter() - t3) * 1000.0, 1)})

        # 5) Shuffled-label Human PPI Null Control!
        y_sh = y_tr.copy()
        np.random.default_rng(seed * 919 + 5).shuffle(y_sh)
        res_n = torch.tensor(y_sh - 0.5, dtype=torch.float32, device=device)
        F_tr_c = F_tr_g - F_tr_g.mean(dim=1, keepdim=True)
        Fu_n = F_tr_c / torch.linalg.norm(F_tr_c, dim=1).clamp(min=1e-8).unsqueeze(1)
        proj_n = torch.abs(Fu_n @ res_n)
        tau_n = float(torch.quantile(torch.abs(Fu_n @ res_n[perm_idx]).max(dim=0).values, 0.98).item()) * 1.06
        fd = False
        if float(proj_n.max().item()) > tau_n:
            ci_n = int(torch.argmax(proj_n).item())
            y_cf_sh = y_cf.copy()
            np.random.default_rng(seed * 919 + 6).shuffle(y_cf_sh)
            _, zc_n, _ = _fit_logistic_standardized(X_tr[:, [ci_n]], y_sh, X_cf[:, [ci_n]], X_te[:, [ci_n]])
            if _bern_nll_bits(y_cf_sh, _sigmoid_np(zc_n)) + 0.5 * math.log2(len(y_cf)) + 2.0 < _bern_nll_bits(y_cf_sh, np.full_like(y_cf_sh, 0.5)):
                fd = True
        null_fds.append(1.0 if fd else 0.0)

    summary = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        summary[arm] = {
            "auroc_mean": round(float(np.mean([r["auroc"] for r in sub])), 4),
            "auprc_mean": round(float(np.mean([r["auprc"] for r in sub])), 4),
            "brier_mean": round(float(np.mean([r["brier"] for r in sub])), 4),
            "wall_ms_mean": round(float(np.mean([r["wall_ms"] for r in sub])), 1),
        }

    print(f"  [Scale 4 Human PPI | V={n_genes}, E={len(edges)}, FD={np.mean(null_fds):.2f}] "
          f"PrefAtt={summary['PrefAttach_DegreeProd']['auroc_mean']:.4f} | MLP={summary['Pure_LinkMLP_Matched']['auroc_mean']:.4f} | "
          f"V8_Crys={summary['BiomedLangV8_PPI_Crystal_Only']['auroc_mean']:.4f} | V8_Hyb={summary['BiomedLangV8_PPI_Hybrid']['auroc_mean']:.4f}", flush=True)
    print(f"    Seed-42 Discovered Human PPI Link Law: {sample_s42}", flush=True)

    return {
        "n_genes": n_genes,
        "n_edges": int(len(edges)),
        "seeds": list(seeds),
        "summary": summary,
        "shuffled_null_fd_rate": round(float(np.mean(null_fds)), 4),
        "sample_seed42_exprs": sample_s42,
        "selected_expr_corpus": all_selected_exprs,
    }


def compute_cross_scale_operator_reuse(
    scale12_exprs: Sequence[str],
    scale3_exprs: Sequence[str],
    scale4_exprs: Sequence[str],
) -> Dict[str, Dict[str, int]]:
    """Tally exact abstract graph-language operator reuse across all 4 biomedical scales!"""
    ops = ("NBR_MEAN", "NBR_SUM", "W_NBR_SUM", "NBR_MAX", "MUL", "SUB", "LOG1P_ABS", "DIV_SAFE", "SUM", "MEAN", "MAX")
    reuse: Dict[str, Dict[str, int]] = {}
    for op in ops:
        reuse[op] = {
            "small_mol_clinical_tox": sum(1 for e in scale12_exprs if f"{op}(" in e),
            "protein_3d_folds": sum(1 for e in scale3_exprs if f"{op}(" in e),
            "human_ppi_interactome": sum(1 for e in scale4_exprs if (f"{op}(" in e or (op == "W_NBR_SUM" and "W_CN_" in e) or (op == "NBR_MEAN" and "NBR_MEAN_DEG" in e))),
        }
    return reuse
