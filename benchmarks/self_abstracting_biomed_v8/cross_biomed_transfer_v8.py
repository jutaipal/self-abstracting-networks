"""Experiment A: Cross-Dataset Biomedical Language Consolidation & Zero-Shot Vocabulary Transfer
Across 9 Real MoleculeNet / Clinical Toxicology & Human Organ-ADR Datasets (`cross_biomed_transfer_v8.py`).

Two-stage scientific integration test:
  Stage 1 (Distill Shared Physical-Chemistry Macro-Vocabulary):
    Runs LangV6 Crystal discovery strictly on ESOL, FreeSolv, and Lipophilicity (5,968 molecules —
    ZERO pharmacology, ZERO clinical trial, ZERO toxicology, ZERO side-effect labels!) and
    consolidates recurring symbolic graph expressions into a compact Shared Biomedical Macro-Library.
  Stage 2 (Zero-Shot Transfer & Integrated Hybrid Across 6 Downstream Clinical/Tox Endpoints):
    Evaluates BBBP (CNS barrier), BACE (Alzheimer's protease), Tox21_SR-MMP (mitochondrial toxicity),
    Tox21_NR-AhR (xenobiotic receptor), ClinTox_CT_TOX (FDA clinical trial failure), and
    SIDER_Hepatobiliary (human clinical liver ADR) under 5 balanced Bemis-Murcko scaffold splits:
      1. Pure_MPNN_Cls_12ch_Matched      : Matched 12-ch 2-layer MPNN from scratch
      2. Scratch_Crystal_Only            : Full ~1,500-expr Bernoulli Kraft-MDL from scratch
      3. ZeroShot_PhysChem_Macro_Crystal : Restricted ONLY to the ~24 transferred PhysChem macros!
                                           (Tests pure zero-shot cross-dataset language transfer!)
      4. BiomedLangV8_Integrated_Hybrid  : Warm-started with PhysChem macros + target-specific
                                           residual peeling + 3-Way Bernoulli-MDL Hybrid!
    + Shuffled-label real-molecule null control on EVERY endpoint (`0.0%` FD check!).
"""
from __future__ import annotations

import collections
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Set, Tuple

import numpy as np
import torch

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

from lang_v4 import V4NodeProgram, _mk_arg, _mk_op
from mol_lang_v5 import _eval_mol_features_chunked_gpu, balanced_scaffold_split
from mol_lang_v6 import discover_molecular_crystal_lang_v6
from mol_cls_sparse_v7 import (
    _bern_nll_bits,
    _cls_metrics,
    _fit_logistic_standardized,
    _sigmoid_np,
    _train_binary_mpnn,
)
from biomed_ir_v8 import load_biomed_mol_endpoint


# ==============================================================================
# 1. Shared Candidate Matrix Builder (Exact Consistency Between Source & Target!)
# ==============================================================================
def build_v8_mol_candidate_specs(C: int = 16) -> Tuple[List[Tuple[str, V4NodeProgram, str]], List[str]]:
    """Deterministic molecular graph candidate grammar identical across ALL 9 endpoints."""
    args = [_mk_arg(c) for c in range(C)]
    node_progs: List[V4NodeProgram] = []
    seen_n: Set[str] = set()

    def _add_n(p: V4NodeProgram) -> None:
        if p.expr not in seen_n:
            seen_n.add(p.expr)
            node_progs.append(p)

    for a in args:
        _add_n(a)
    hop1: List[V4NodeProgram] = []
    for op in ("NBR_SUM", "NBR_MEAN", "W_NBR_SUM"):
        for c in range(12):
            p = _mk_op(op, [args[c]])
            _add_n(p)
            hop1.append(p)
    for op in ("NBR_MEAN", "W_NBR_SUM"):
        for c in (12, 13, 14, 15):
            if c < C:
                p = _mk_op(op, [args[c]])
                _add_n(p)
                hop1.append(p)

    key_ch = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15)
    for i_idx in range(len(key_ch)):
        ci = key_ch[i_idx]
        for j_idx in range(i_idx + 1, len(key_ch)):
            cj = key_ch[j_idx]
            _add_n(_mk_op("MUL", [args[ci], args[cj]]))
            if ci < 10 and cj < 10:
                _add_n(_mk_op("SUB", [args[ci], args[cj]]))
    for ci in (0, 1, 2, 3, 6, 7, 8, 9):
        for h in hop1:
            if h.op in ("NBR_SUM", "W_NBR_SUM", "NBR_MEAN") and h.children[0].arg_idx in (0, 1, 2, 3, 4, 6, 7, 8, 9):
                _add_n(_mk_op("MUL", [args[ci], h]))
                if ci in (0, 1, 6, 7, 8) and h.children[0].arg_idx in (0, 1, 7, 8):
                    _add_n(_mk_op("SUB", [args[ci], h]))

    mol_specs: List[Tuple[str, V4NodeProgram, str]] = []
    for npg in node_progs:
        for pop in ("SUM", "MEAN"):
            mol_specs.append((pop, npg, f"{pop}({npg.expr})"))
        if npg.op in ("ARG", "W_NBR_SUM"):
            mol_specs.append(("MAX", npg, f"MAX({npg.expr})"))

    ratio_nums = [
        "SUM(x1)", "SUM(x2)", "SUM(x3)", "SUM(x4)", "SUM(x5)", "SUM(x6)", "SUM(x7)", "SUM(x8)", "SUM(x9)",
        "SUM(x10)", "SUM(x11)", "SUM(x12)", "SUM(x13)", "SUM(x14)", "SUM(x15)",
        "SUM(MUL(x1, x4))", "SUM(MUL(x6, x13))", "SUM(W_NBR_SUM(x1))", "SUM(W_NBR_SUM(x8))",
        "SUM(MUL(x7, x9))", "SUM(MUL(x8, x9))", "MAX(x12)",
    ]
    return mol_specs, ratio_nums


def eval_full_v8_mol_matrix_gpu(
    mol_specs: Sequence[Tuple[str, V4NodeProgram, str]],
    ratio_nums: Sequence[str],
    A: np.ndarray, W: np.ndarray, X16: np.ndarray, M: np.ndarray,
    device: torch.device,
) -> Tuple[List[str], torch.Tensor]:
    """Evaluate all candidate expressions (base + ratios + log1p + quad) ONCE per dataset on GPU!"""
    F_base = _eval_mol_features_chunked_gpu(mol_specs, A, W, X16, M, device)
    expr_to_idx = {lbl: i for i, (_, _, lbl) in enumerate(mol_specs)}
    ac = torch.tensor(M.sum(axis=-1), dtype=torch.float32, device=device)
    s_x0 = F_base[expr_to_idx["SUM(x0)"]]

    extra_names: List[str] = []
    ex_l: List[torch.Tensor] = []
    for nk in ratio_nums:
        if nk not in expr_to_idx:
            continue
        ni = expr_to_idx[nk]
        extra_names.append(f"DIV_SAFE({nk}, N_atoms+1)")
        ex_l.append(F_base[ni] / (ac.clamp(min=0.0) + 1.0))
        extra_names.append(f"DIV_SAFE({nk}, SUM(x0)+1)")
        ex_l.append(F_base[ni] / (s_x0.clamp(min=0.0) + 1.0))
        extra_names.append(f"LOG1P_ABS({nk})")
        ex_l.append(torch.log1p(torch.abs(F_base[ni])))
        extra_names.append(f"SQ_NORM({nk})")
        ex_l.append((F_base[ni] / 10.0) ** 2)

    all_names = [lbl for _, _, lbl in mol_specs] + extra_names
    F_all = torch.cat([F_base, torch.stack(ex_l, dim=0)], dim=0)
    return all_names, F_all


# ==============================================================================
# 2. Stage 1: Distill Shared Physical-Chemistry Macro-Vocabulary (ZERO Tox/Clinical Labels!)
# ==============================================================================
def distill_physchem_macro_library(
    device: torch.device,
    max_macros: int = 28,
) -> Dict[str, Any]:
    """Discover symbolic graph primitives strictly on ESOL, FreeSolv, and Lipophilicity
    (3 seeds each) and consolidate the highest-recurrence primitives into a Shared Macro-Library."""
    t0 = time.perf_counter()
    expr_counts: collections.Counter = collections.Counter()
    expr_sources: Dict[str, Set[str]] = {}

    for src_ds in ("ESOL", "FreeSolv", "Lipophilicity"):
        ep = load_biomed_mol_endpoint(src_ds, device)
        for s in (42, 43, 44):
            itr, icf, ite = balanced_scaffold_split(ep["scaffolds"], seed=s)
            crys = discover_molecular_crystal_lang_v6(
                ep["A"], ep["W"], ep["X16"], ep["M"], ep["y"],
                itr, icf, ite, device, max_terms=12, seed=s,
            )
            for ex in crys["exprs"]:
                expr_counts[ex] += 1
                expr_sources.setdefault(ex, set()).add(src_ds)

    # Rank macros by (cross-dataset breadth, frequency) so shared universal chemistry terms come first!
    ranked = sorted(
        expr_counts.keys(),
        key=lambda e: (len(expr_sources[e]), expr_counts[e], -len(e)),
        reverse=True,
    )
    macros = ranked[:max_macros]
    return {
        "source_datasets": ["ESOL", "FreeSolv", "Lipophilicity"],
        "n_source_molecules": 5968,
        "n_macros": len(macros),
        "macros": macros,
        "macro_sources": {m: sorted(list(expr_sources[m])) for m in macros[:12]},
        "distill_wall_s": round(time.perf_counter() - t0, 2),
    }


# ==============================================================================
# 3. Bernoulli Kraft-MDL Selector on Precomputed GPU Candidate Matrix (Scratch vs Macro!)
# ==============================================================================
def select_binary_crystal_from_matrix_gpu(
    all_names: Sequence[str],
    F_all_gpu: torch.Tensor,  # (B, N_total)
    y_np: np.ndarray,
    idx_tr: np.ndarray,
    idx_cf: np.ndarray,
    idx_te: np.ndarray,
    device: torch.device,
    *,
    allowed_indices: Sequence[int],
    warm_macro_indices: Sequence[int] = (),
    max_terms: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """GPU Gram-Schmidt Bernoulli Kraft-MDL Crystal discovery over `allowed_indices`.
    When `warm_macro_indices` is provided (Integrated mode), tries transferred PhysChem macros
    first (paying lower Kraft multiplicity for compact macro library) before residual peeling
    over target-specific raw primitives!"""
    t0 = time.perf_counter()
    idx_tr_t = torch.tensor(idx_tr, dtype=torch.long, device=device)
    idx_cf_t = torch.tensor(idx_cf, dtype=torch.long, device=device)
    idx_te_t = torch.tensor(idx_te, dtype=torch.long, device=device)

    y_tr_np = y_np[idx_tr].astype(np.float64)
    y_cf_np = y_np[idx_cf].astype(np.float64)
    Ng_tr, n_cf = len(idx_tr), len(idx_cf)
    p0 = float(np.clip(np.mean(y_tr_np), 1e-4, 1.0 - 1e-4))
    z0 = math.log(p0 / (1.0 - p0))

    z_tr = np.full(Ng_tr, z0, dtype=np.float64)
    z_cf = np.full(n_cf, z0, dtype=np.float64)
    z_te = np.full(len(idx_te), z0, dtype=np.float64)
    best_nll_cf = _bern_nll_bits(y_cf_np, _sigmoid_np(z_cf))

    selected_global: List[int] = []
    F_tr_sel, F_cf_sel, F_te_sel = [], [], []
    n_from_macro = 0
    n_from_scratch = 0

    K_perm = 64
    g_gen = torch.Generator(device=device)
    g_gen.manual_seed(seed * 113 + 7)
    perm_idx = torch.stack([torch.randperm(Ng_tr, generator=g_gen, device=device) for _ in range(K_perm)], dim=1)

    def _peel_stage(cand_global_ids: Sequence[int], stage_max: int, is_macro_stage: bool) -> None:
        nonlocal z_tr, z_cf, z_te, best_nll_cf, n_from_macro, n_from_scratch
        if not cand_global_ids:
            return
        cid_t = torch.tensor(cand_global_ids, dtype=torch.long, device=device)
        F_tr_sub = F_all_gpu[cid_t][:, idx_tr_t]  # (Bs, Ng_tr)
        F_cf_sub = F_all_gpu[cid_t][:, idx_cf_t]
        F_te_sub = F_all_gpu[cid_t][:, idx_te_t]

        F_work = F_tr_sub - F_tr_sub.mean(dim=1, keepdim=True)
        # Orthogonalize against any already-selected terms from earlier stage!
        for col_np in F_tr_sel:
            q = torch.tensor(col_np - col_np.mean(), dtype=torch.float32, device=device)
            qn = torch.linalg.norm(q)
            if float(qn.item()) > 1e-6:
                q = q / qn
                F_work = F_work - torch.outer(F_work @ q, q)

        sel_set = set(selected_global)
        for loc_step in range(1, stage_max + 1):
            if len(selected_global) >= max_terms:
                break
            res_t = torch.tensor(y_tr_np - _sigmoid_np(z_tr), dtype=torch.float32, device=device)
            res_t = res_t - res_t.mean()

            norms = torch.linalg.norm(F_work, dim=1)
            valid = (norms > 1e-4)
            Fu = F_work / norms.clamp(min=1e-8).unsqueeze(1)
            proj = torch.abs(Fu @ res_t) * valid.to(torch.float32)
            for li, gi in enumerate(cand_global_ids):
                if gi in sel_set:
                    proj[li] = 0.0

            R_null = res_t[perm_idx]
            null_max = (torch.abs(Fu @ R_null) * valid.to(torch.float32).unsqueeze(1)).max(dim=0).values
            tau = float(torch.quantile(null_max, 0.98).item()) * (1.06 if len(selected_global) == 0 else 0.98)
            exc = torch.clamp(proj - tau, min=0.0)
            n_surv = int((exc > 0.0).sum().item())
            if n_surv == 0:
                break

            k_try = min(8 if is_macro_stage else 10, n_surv)
            top_loc = torch.topk(exc, k=k_try).indices.cpu().tolist()
            best_step_nll = best_nll_cf
            best_choice = None
            tot_step = len(selected_global) + 1
            # Compact macro vocabulary naturally pays smaller search-multiplicity Kraft penalty!
            mult_scale = 0.18 if is_macro_stage else 0.25
            kraft_pen = 0.5 * math.log2(max(n_cf, 2)) + mult_scale * math.log2(max(k_try * tot_step * (tot_step + 1), 2) / 0.05)

            for li in top_loc:
                gi = int(cand_global_ids[li])
                col_tr = F_tr_sub[li].detach().cpu().numpy().astype(np.float64)
                col_cf = F_cf_sub[li].detach().cpu().numpy().astype(np.float64)
                col_te = F_te_sub[li].detach().cpu().numpy().astype(np.float64)
                X_tr_try = np.column_stack(F_tr_sel + [col_tr]) if F_tr_sel else col_tr[:, None]
                X_cf_try = np.column_stack(F_cf_sel + [col_cf]) if F_cf_sel else col_cf[:, None]
                X_te_try = np.column_stack(F_te_sel + [col_te]) if F_te_sel else col_te[:, None]
                zt_try, zc_try, zte_try = _fit_logistic_standardized(X_tr_try, y_tr_np, X_cf_try, X_te_try)
                nll_try = _bern_nll_bits(y_cf_np, _sigmoid_np(zc_try))
                if nll_try + kraft_pen < best_step_nll:
                    best_step_nll = nll_try
                    best_choice = (li, gi, col_tr, col_cf, col_te, zt_try, zc_try, zte_try)

            if best_choice is None:
                break

            li, gi, col_tr, col_cf, col_te, z_tr, z_cf, z_te = best_choice
            selected_global.append(gi)
            sel_set.add(gi)
            F_tr_sel.append(col_tr)
            F_cf_sel.append(col_cf)
            F_te_sel.append(col_te)
            if is_macro_stage:
                n_from_macro += 1
            else:
                n_from_scratch += 1
            qn = F_work[li].clone()
            qnorm = torch.linalg.norm(qn)
            if float(qnorm.item()) > 1e-6:
                qn = qn / qnorm
                F_work = F_work - torch.outer(F_work @ qn, qn)
            best_nll_cf = best_step_nll

    if warm_macro_indices:
        _peel_stage(warm_macro_indices, stage_max=min(6, max_terms), is_macro_stage=True)
    _peel_stage(allowed_indices, stage_max=max_terms, is_macro_stage=(len(allowed_indices) <= 40))

    if device.type == "cuda":
        torch.cuda.synchronize()
    X_tr_c = np.column_stack(F_tr_sel) if F_tr_sel else np.zeros((Ng_tr, 0), dtype=np.float64)
    X_cf_c = np.column_stack(F_cf_sel) if F_cf_sel else np.zeros((n_cf, 0), dtype=np.float64)
    X_te_c = np.column_stack(F_te_sel) if F_te_sel else np.zeros((len(idx_te), 0), dtype=np.float64)

    return {
        "exprs": [all_names[i] for i in selected_global],
        "n_from_macro": n_from_macro,
        "n_from_scratch": n_from_scratch,
        "X_tr_crys": X_tr_c, "X_cf_crys": X_cf_c, "X_te_crys": X_te_c,
        "z_tr": z_tr, "z_cf": z_cf, "z_te": z_te,
        "p_cf": _sigmoid_np(z_cf), "p_te": _sigmoid_np(z_te),
        "wall_ms": (time.perf_counter() - t0) * 1000.0,
    }


def run_exp_a_cross_biomed_transfer(
    device: torch.device,
    endpoints: Sequence[str] = ("BBBP", "BACE", "Tox21_SR-MMP", "Tox21_NR-AhR", "ClinTox_CT_TOX", "SIDER_Hepatobiliary"),
    seeds: Tuple[int, ...] = (42, 43, 44, 45, 46),
) -> Dict[str, Any]:
    """Full Experiment A: Distill PhysChem macros -> test zero-shot transfer & integrated hybrid
    across 6 clinical pharmacology, cellular toxicology, and human organ-ADR endpoints!"""
    macro_info = distill_physchem_macro_library(device, max_macros=28)
    macro_set = set(macro_info["macros"])
    mol_specs, ratio_nums = build_v8_mol_candidate_specs(16)

    endpoint_results: Dict[str, Any] = {}
    all_selected_exprs: List[str] = []

    for ep_name in endpoints:
        ep = load_biomed_mol_endpoint(ep_name, device)
        A, W, X12, X16, M, y, sc = ep["A"], ep["W"], ep["X12"], ep["X16"], ep["M"], ep["y"], ep["scaffolds"]
        all_names, F_all_gpu = eval_full_v8_mol_matrix_gpu(mol_specs, ratio_nums, A, W, X16, M, device)

        all_ids = list(range(len(all_names)))
        macro_ids = [i for i, nm in enumerate(all_names) if nm in macro_set]

        arms = [
            "Pure_MPNN_Cls_12ch_Matched",
            "Scratch_Crystal_Only",
            "ZeroShot_PhysChem_Macro_Crystal",
            "BiomedLangV8_Integrated_Hybrid",
        ]
        rows: List[Dict[str, Any]] = []
        null_fds: List[float] = []
        mode_counts = {"Crystal_Only": 0, "Crystal_Plus_LogitRes": 0, "Joint_Injected_MPNN": 0}
        sample_s42: Dict[str, Any] = {}

        for seed in seeds:
            idx_tr, idx_cf, idx_te = balanced_scaffold_split(sc, seed=seed)
            y_tr, y_cf, y_te = y[idx_tr].astype(np.float64), y[idx_cf].astype(np.float64), y[idx_te].astype(np.float64)
            # Ensure both classes present in test/confirm (important for rare 7.5% ClinTox!)
            if len(np.unique(y_te)) < 2 or len(np.unique(y_cf)) < 2:
                idx_tr, idx_cf, idx_te = balanced_scaffold_split(sc, seed=seed + 500)
                y_tr, y_cf, y_te = y[idx_tr].astype(np.float64), y[idx_cf].astype(np.float64), y[idx_te].astype(np.float64)

            # 1) Fair 12-ch Pure MPNN Classifier
            _, p_te_gnn, _, ms_gnn = _train_binary_mpnn(A, W, X12, M, idx_tr, idx_cf, idx_te, y_tr, device, epochs=85, seed=seed)
            rows.append({"seed": seed, "arm": "Pure_MPNN_Cls_12ch_Matched", **_cls_metrics(y_te, p_te_gnn), "n_terms": 0, "wall_ms": round(ms_gnn, 1)})

            # 2) Scratch Crystal Only (~1,600 raw expressions from scratch)
            c_scr = select_binary_crystal_from_matrix_gpu(all_names, F_all_gpu, y, idx_tr, idx_cf, idx_te, device, allowed_indices=all_ids, max_terms=12, seed=seed)
            rows.append({"seed": seed, "arm": "Scratch_Crystal_Only", **_cls_metrics(y_te, c_scr["p_te"]), "n_terms": len(c_scr["exprs"]), "wall_ms": round(c_scr["wall_ms"], 1)})

            # 3) Zero-Shot Transferred PhysChem Macro Crystal ONLY (~24 macros!)
            c_mac = select_binary_crystal_from_matrix_gpu(all_names, F_all_gpu, y, idx_tr, idx_cf, idx_te, device, allowed_indices=macro_ids, max_terms=10, seed=seed)
            rows.append({"seed": seed, "arm": "ZeroShot_PhysChem_Macro_Crystal", **_cls_metrics(y_te, c_mac["p_te"]), "n_terms": len(c_mac["exprs"]), "wall_ms": round(c_mac["wall_ms"], 1)})

            # 4) BiomedLangV8 Integrated Hybrid (Warm PhysChem macros + target residual peeling + 3-Way Bernoulli-MDL!)
            c_int = select_binary_crystal_from_matrix_gpu(all_names, F_all_gpu, y, idx_tr, idx_cf, idx_te, device, allowed_indices=all_ids, warm_macro_indices=macro_ids, max_terms=12, seed=seed)
            all_selected_exprs.extend(c_int["exprs"])
            if seed == seeds[0]:
                sample_s42 = {"exprs": c_int["exprs"], "n_from_macro": c_int["n_from_macro"], "n_from_scratch": c_int["n_from_scratch"]}

            mdl_c = _bern_nll_bits(y_cf, c_int["p_cf"])
            p_cf_res, p_te_res, w_res, ms_res = _train_binary_mpnn(
                A, W, X16, M, idx_tr, idx_cf, idx_te, y_tr, device,
                base_z_tr=c_int["z_tr"], base_z_cf=c_int["z_cf"], base_z_te=c_int["z_te"],
                extra_tr=c_int["X_tr_crys"], extra_cf=c_int["X_cf_crys"], extra_te=c_int["X_te_crys"],
                epochs=85, seed=seed + 100,
            )
            mdl_res = _bern_nll_bits(y_cf, p_cf_res) + 6.0 + 1.5 * math.log2(1.0 + w_res) + math.log2(3.0)

            p_cf_jnt, p_te_jnt, w_jnt, ms_jnt = _train_binary_mpnn(
                A, W, X16, M, idx_tr, idx_cf, idx_te, y_tr, device,
                extra_tr=c_int["X_tr_crys"], extra_cf=c_int["X_cf_crys"], extra_te=c_int["X_te_crys"],
                epochs=85, seed=seed + 200,
            )
            mdl_jnt = _bern_nll_bits(y_cf, p_cf_jnt) + 6.0 + 1.5 * math.log2(1.0 + w_jnt) + math.log2(3.0)

            _, mode, chosen_p = min(
                [(mdl_c, "Crystal_Only", c_int["p_te"]), (mdl_res, "Crystal_Plus_LogitRes", p_te_res), (mdl_jnt, "Joint_Injected_MPNN", p_te_jnt)],
                key=lambda t: t[0],
            )
            mode_counts[mode] += 1
            rows.append({
                "seed": seed, "arm": "BiomedLangV8_Integrated_Hybrid",
                **_cls_metrics(y_te, chosen_p), "n_terms": len(c_int["exprs"]), "chosen_mode": mode,
                "n_from_macro": c_int["n_from_macro"], "wall_ms": round(c_int["wall_ms"] + ms_res + ms_jnt, 1),
            })

            # 5) Real-Molecule Shuffled-Label Null Control!
            y_sh = y.copy()
            np.random.default_rng(seed * 971 + 19).shuffle(y_sh)
            c_nl = select_binary_crystal_from_matrix_gpu(all_names, F_all_gpu, y_sh, idx_tr, idx_cf, idx_te, device, allowed_indices=all_ids, warm_macro_indices=macro_ids, max_terms=6, seed=seed + 77)
            null_fds.append(1.0 if len(c_nl["exprs"]) > 0 else 0.0)

        summary = {}
        for arm in arms:
            sub = [r for r in rows if r["arm"] == arm]
            summary[arm] = {
                "auroc_mean": round(float(np.mean([r["auroc"] for r in sub])), 4),
                "auroc_std": round(float(np.std([r["auroc"] for r in sub])), 4),
                "auprc_mean": round(float(np.mean([r["auprc"] for r in sub])), 4),
                "brier_mean": round(float(np.mean([r["brier"] for r in sub])), 4),
                "wall_ms_mean": round(float(np.mean([r["wall_ms"] for r in sub])), 1),
            }

        endpoint_results[ep_name] = {
            "n_molecules": ep["n_molecules"],
            "pos_rate": round(float(np.mean(y)), 4),
            "n_scaffolds": ep["n_scaffolds"],
            "n_macros_matched": len(macro_ids),
            "summary": summary,
            "mdl_mode_counts": mode_counts,
            "shuffled_real_mol_null_fd_rate": round(float(np.mean(null_fds)), 4),
            "sample_seed42": sample_s42,
        }
        print(f"  [{ep_name:20s} | n={ep['n_molecules']:4d}, pos={np.mean(y):.2f}, FD={np.mean(null_fds):.2f}] "
              f"MPNN={summary['Pure_MPNN_Cls_12ch_Matched']['auroc_mean']:.4f} | "
              f"ScratchCrys={summary['Scratch_Crystal_Only']['auroc_mean']:.4f} | "
              f"ZeroShotMacro={summary['ZeroShot_PhysChem_Macro_Crystal']['auroc_mean']:.4f} ({summary['ZeroShot_PhysChem_Macro_Crystal']['wall_ms_mean']:.0f}ms) | "
              f"V8_Integ={summary['BiomedLangV8_Integrated_Hybrid']['auroc_mean']:.4f} (Modes={mode_counts})", flush=True)

    return {
        "physchem_macro_library": macro_info,
        "endpoints": endpoint_results,
        "selected_expr_corpus": all_selected_exprs,
    }
