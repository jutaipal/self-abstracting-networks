"""Dark-Valley Multi-Op Composition Search & Neural Pioneer Node-Saliency Scout.

Constructs multi-operation computational subgraphs strictly from 1-operation
elementary steps (ZERO pre-bundled expand/shell/bridge/laplacian/parity templates!)
while crossing "dark valleys" whose intermediate stages have little or zero
first-moment predictive correlation with the residual.

Four synergistic, domain-independent signals guide the intermediate beam:
  1. First-moment linear readout alignment: max |corr(Readout(u), r)|
  2. Second-moment heteroskedastic residual alignment: |corr(sum(u), r^2)|
     (detects zero-mean dark intermediates like 1-2-1 mediators & odd parity shells!)
  3. Neural Pioneer node-level saliency alignment: cosine(|u|, |d f_pioneer / d x_v|)
     from a compact 2-layer PyTorch MPNN residual critic trained strictly on
     (train, val_screen) — with an honesty brake (`val_screen R^2 < 0.04 -> abort`).
  4. Behavioral-equivalence quotienting (on a 12-graph probe batch) + structural
     novelty quota so distinct non-degenerate elementary op families survive to compose.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .ir import (
    ComputationalGraph,
    Expr,
    FieldVal,
    GranularLibrary,
    GranularMacro,
    GraphBatch,
    GraphInstance,
    _as_array,
    certify_fixpoint_admissibility,
    detect_arbitrary_granularity_repetitions,
    evaluate_expr,
    expand_macros,
    expr_atomic_ops,
    expr_compressed_bits,
    expr_hop_depth,
    expr_param_names,
    expr_uses_recursion,
    fit_leashed_graph,
    replace_subexpr,
)
from graph_rule_learner.active_query import (
    DisambiguationResult,
    QueryDomainSpec,
    run_active_disambiguation,
)


@dataclass
class PioneerSaliencyReport:
    critic_val_r2: float
    aborted_low_signal: bool
    probe_node_saliency: Optional[np.ndarray]  # shape (n_probe_nodes,)
    wall_seconds: float = 0.0


@dataclass
class DarkValleyAudit:
    selected_expr: str
    selected_corr: float
    min_intermediate_corr: float
    n_dark_intermediates: int
    granularity_ops: int
    intermediate_profile: List[Tuple[str, float, float]]  # (expr_str, corr_1st, corr_2nd)


@dataclass
class GranularDiscoveryResult:
    task_id: str
    arm_name: str
    model: ComputationalGraph
    competing_models: List[ComputationalGraph]
    ambiguous_before_query: bool
    disambiguation: Optional[DisambiguationResult]
    discovered_macros: List[GranularMacro]
    dark_audits: List[DarkValleyAudit]
    disaggregated_macros: List[str]
    n_candidates_evaluated: int
    n_beam_fields_explored: int
    n_rounds: int
    train_rmse: float
    val_confirm_rmse: float
    atomic_bits: float
    compressed_bits: float
    used_recursion: bool
    pioneer_val_r2: float
    trace: List[str]
    wall_seconds: float


def _nll_gain_bits(y_true: np.ndarray, pred_old: np.ndarray, pred_new: np.ndarray) -> float:
    mse_old = float(np.mean((y_true - pred_old) ** 2))
    mse_new = float(np.mean((y_true - pred_new) ** 2))
    floor = max(1e-12, 1e-10 * (float(np.var(y_true)) + 1e-8))
    return 0.5 * len(y_true) * math.log2((mse_old + floor) / (mse_new + floor))


def _gaussian_nll_bits(y_true: np.ndarray, y_pred: np.ndarray, sigma_ref: float) -> float:
    err2 = float(np.sum((y_true - y_pred) ** 2))
    var = max(float(sigma_ref) ** 2, 1e-10)
    return 0.5 * (err2 / var + len(y_true) * math.log(2.0 * math.pi * var)) / math.log(2.0)


def _abs_corr(x: np.ndarray, y: np.ndarray) -> float:
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx < 1e-10 or sy < 1e-10 or not np.all(np.isfinite(x)):
        return 0.0
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    return abs(float((xc @ yc) / ((float(np.linalg.norm(xc)) + 1e-12) * (float(np.linalg.norm(yc)) + 1e-12))))


def _pioneer_mpnn_saliency(
    train_batch: GraphBatch,
    r_tr: np.ndarray,
    val_screen_batch: GraphBatch,
    r_sc: np.ndarray,
    probe_batch: GraphBatch,
    *,
    min_val_r2: float = 0.04,
    epochs: int = 55,
    seed: int = 42,
) -> PioneerSaliencyReport:
    """Compact 2-layer PyTorch MPNN residual critic producing node-level saliency on `probe_batch`.

    Strictly trained on `train_batch`, early-stopped on `val_screen_batch` (never touches
    `val_confirm` or `test`). Aborts with `aborted_low_signal=True` if residual has no
    structured graph signal (`val_screen R^2 < min_val_r2`).
    """
    t0 = time.perf_counter()
    if float(np.std(r_tr)) < 1e-8 or float(np.std(r_sc)) < 1e-8:
        return PioneerSaliencyReport(0.0, True, None, time.perf_counter() - t0)

    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    obs_states = train_batch.observed_states
    has_f = train_batch.node_feats is not None
    d_cont = train_batch.node_feats.shape[1] if has_f else 0

    def _pack(b: GraphBatch):
        cols = [b.seed_mask, b.eq_seed]
        for st in obs_states:
            cols.append((b.node_states == st).astype(np.float32))
        if has_f and b.node_feats is not None:
            for j in range(d_cont):
                # Standardize continuous features softly per-batch for critic stability
                col = b.node_feats[:, j].astype(np.float32)
                cols.append((col - float(np.mean(col))) / (float(np.std(col)) + 1e-5))
        nf = np.column_stack(cols).astype(np.float32)
        coo = b.adj.tocoo()
        if len(coo.row) > 0:
            idx = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
            adj_t = torch.sparse_coo_tensor(idx, torch.ones(len(coo.row), dtype=torch.float32, device=device), (b.n_total, b.n_total), device=device).coalesce()
            cn = b.adj_norm.tocoo()
            idx_n = torch.tensor(np.vstack([cn.row, cn.col]), dtype=torch.long, device=device)
            adj_nt = torch.sparse_coo_tensor(idx_n, torch.tensor(cn.data, dtype=torch.float32, device=device), (b.n_total, b.n_total), device=device).coalesce()
        else:
            z = torch.zeros((2, 0), dtype=torch.long, device=device)
            adj_t = torch.sparse_coo_tensor(z, torch.zeros(0, device=device), (b.n_total, b.n_total), device=device).coalesce()
            adj_nt = adj_t
        gid = torch.tensor(b.graph_id, dtype=torch.long, device=device)
        return torch.tensor(nf, dtype=torch.float32, device=device), adj_t, adj_nt, gid, b.n_graphs

    class TinyMPNN(nn.Module):
        def __init__(self, d_in: int, h: int = 32):
            super().__init__()
            self.enc = nn.Linear(d_in, h)
            self.l1_s, self.l1_n, self.l1_m = nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, h)
            self.l2_s, self.l2_n, self.l2_m = nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, h)
            self.head = nn.Sequential(nn.Linear(h * 2, h), nn.SiLU(), nn.Linear(h, 1))

        def forward(self, x, adj_t, adj_nt, gid, n_g: int):
            h = nn.functional.silu(self.enc(x))
            h = nn.functional.silu(self.l1_s(h) + 0.25 * self.l1_n(torch.sparse.mm(adj_t, h)) + self.l1_m(torch.sparse.mm(adj_nt, h)))
            h = nn.functional.silu(self.l2_s(h) + 0.25 * self.l2_n(torch.sparse.mm(adj_t, h)) + self.l2_m(torch.sparse.mm(adj_nt, h)))
            ps = torch.zeros((n_g, h.shape[1]), dtype=h.dtype, device=h.device)
            ps.index_add_(0, gid, h)
            cnt = torch.zeros((n_g, 1), dtype=h.dtype, device=h.device)
            cnt.index_add_(0, gid, torch.ones((h.shape[0], 1), dtype=h.dtype, device=h.device))
            return self.head(torch.cat([ps, ps / torch.clamp(cnt, min=1.0)], dim=1)).squeeze(-1)

    r_mu = float(np.mean(r_tr))
    r_sd = max(float(np.std(r_tr)), 1e-8)
    y_tr_t = torch.tensor((r_tr - r_mu) / r_sd, dtype=torch.float32, device=device)
    y_sc_t = torch.tensor((r_sc - r_mu) / r_sd, dtype=torch.float32, device=device)
    tr_p = _pack(train_batch)
    sc_p = _pack(val_screen_batch)

    net = TinyMPNN(tr_p[0].shape[1], h=32).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=6e-3, weight_decay=2e-2)
    best_vl = float("inf")
    best_st = None
    var_sc = float(torch.var(y_sc_t).item()) + 1e-12
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        loss = torch.mean((net(*tr_p) - y_tr_t) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(torch.mean((net(*sc_p) - y_sc_t) ** 2).item())
        if vl < best_vl:
            best_vl = vl
            best_st = {k: v.detach().clone() for k, v in net.state_dict().items()}

    if best_st is not None:
        net.load_state_dict(best_st)
    val_r2 = 1.0 - best_vl / var_sc
    if val_r2 < min_val_r2:
        return PioneerSaliencyReport(round(float(val_r2), 4), True, None, round(time.perf_counter() - t0, 3))

    # Extract node-level saliency |d f_critic / d x_v| on probe_batch
    net.eval()
    pr_x, pr_a, pr_an, pr_g, pr_ng = _pack(probe_batch)
    pr_x = pr_x.detach().clone().requires_grad_(True)
    out = net(pr_x, pr_a, pr_an, pr_g, pr_ng)
    torch.sum(out ** 2).backward()
    sal = pr_x.grad.detach().abs().sum(dim=1).cpu().numpy().astype(np.float64)
    return PioneerSaliencyReport(round(float(val_r2), 4), False, sal, round(time.perf_counter() - t0, 3))


def _atomic_leaves(batch: GraphBatch) -> Tuple[List[Expr], List[Expr], List[Expr]]:
    """Return `(base_fields, discrete_masks, continuous_fields)` with observational deduplication."""
    raw_masks: List[Expr] = []
    if batch.has_seed:
        raw_masks.append(Expr("eq_seed"))
        raw_masks.append(Expr("neq_seed"))
    for st in batch.observed_states[:4]:
        raw_masks.append(Expr("eq_state", (), int(st)))

    masks: List[Expr] = []
    seen_sigs: List[np.ndarray] = []
    cache: Dict[Expr, FieldVal] = {}
    for m in raw_masks:
        v = _as_array(evaluate_expr(m, batch, cache=cache))
        if float(np.std(v)) < 1e-9:
            continue
        if not any(np.allclose(v, prev, atol=1e-9) for prev in seen_sigs):
            seen_sigs.append(v)
            masks.append(m)

    bases: List[Expr] = []
    if batch.has_seed:
        bases.append(Expr("seed"))
    bases.append(Expr("ones"))

    conts: List[Expr] = []
    if batch.node_feats is not None:
        for j in range(min(2, batch.node_feats.shape[1])):
            conts.append(Expr("node_feat", (), j))

    return bases, masks, conts


def _is_binary_01(v: np.ndarray) -> bool:
    return bool(np.all((v >= -1e-7) & (v <= 1.0 + 1e-7)) and np.all(np.minimum(np.abs(v), np.abs(v - 1.0)) < 1e-4))


def _audit_dark_intermediates(
    expr: Expr,
    train_batch: GraphBatch,
    r_tr: np.ndarray,
    lib: GranularLibrary,
    params: Dict[str, float],
) -> DarkValleyAudit:
    """Measure the 1st- and 2nd-moment residual correlation of EVERY intermediate sub-expression."""
    cache: Dict[Expr, FieldVal] = {}
    sel_val = _as_array(evaluate_expr(expr, train_batch, lib=lib, params=params, cache=cache))
    sel_corr = _abs_corr(sel_val, r_tr)
    r2_sq = (r_tr - float(np.mean(r_tr))) ** 2

    expanded = expand_macros(expr, lib)
    profile: List[Tuple[str, float, float]] = []
    seen: set = set()

    def _walk(e: Expr) -> None:
        if e in seen:
            return
        seen.add(e)
        if e != expanded and (not e.is_scalar()) and e.op not in ("seed", "ones", "zeros", "eq_seed", "neq_seed", "eq_state"):
            # Skip the immediate child of the outer scalar reduction (that's the final readout field itself!)
            is_final_field = (expanded.is_scalar() and len(expanded.args) == 1 and e == expanded.args[0])
            if not is_final_field:
                s_sum = _as_array(evaluate_expr(Expr("sum", (e,)), train_batch, lib=lib, params=params, cache=cache))
                s_mean = _as_array(evaluate_expr(Expr("mean", (e,)), train_batch, lib=lib, params=params, cache=cache))
                c1 = max(_abs_corr(s_sum, r_tr), _abs_corr(s_mean, r_tr))
                c2 = max(_abs_corr(s_sum, r2_sq), _abs_corr(s_mean, r2_sq))
                if train_batch.has_seed:
                    s_at = _as_array(evaluate_expr(Expr("at_seed", (e,)), train_batch, lib=lib, params=params, cache=cache))
                    c1 = max(c1, _abs_corr(s_at, r_tr))
                    c2 = max(c2, _abs_corr(s_at, r2_sq))
                if train_batch.node_feats is not None and e.op != "node_feat":
                    wf = _as_array(evaluate_expr(Expr("sum", (Expr("mul", (e, Expr("node_feat", (), 0))),)), train_batch, lib=lib, params=params, cache=cache))
                    c1 = max(c1, _abs_corr(wf, r_tr))
                    c2 = max(c2, _abs_corr(wf, r2_sq))
                profile.append((e.pretty(), round(c1, 4), round(c2, 4)))
        for a in e.args:
            _walk(a)

    _walk(expanded)
    min_c = min((c1 for _, c1, _ in profile), default=sel_corr)
    n_dark = sum(1 for _, c1, _ in profile if c1 < 0.20 and sel_corr > 0.45)
    return DarkValleyAudit(
        selected_expr=expr.pretty(),
        selected_corr=round(sel_corr, 4),
        min_intermediate_corr=round(min_c, 4),
        n_dark_intermediates=n_dark,
        granularity_ops=expr_atomic_ops(expr, lib),
        intermediate_profile=profile[:8],
    )


class DarkValleyGraphWriter:
    """Zero-pre-bundled elementary graph writer with Dark-Valley multi-op beam search,
    arbitrary-granularity repetition compression, coupled-pair recursion, and reversible
    macro disaggregation (IAD split).
    """

    def __init__(
        self,
        *,
        arm_name: str = "san_dark_valley",
        library: Optional[GranularLibrary] = None,
        lookahead_depth: int = 4,      # elementary 1-op composition depth per round!
        beam_width: int = 28,          # behaviorally distinct intermediate fields per depth
        eval_budget_per_round: int = 12,
        max_rounds: int = 4,
        max_branches: int = 3,
        kraft_alpha: float = 0.01,
        mdl_weight: float = 0.12,
        use_dark_scout: bool = True,   # 2nd-moment r^2 + diversity quota (False = greedy 1-step!)
        use_pioneer: bool = True,      # MPNN node-saliency & low-signal honesty brake
        enable_pair_states: bool = True,
        enable_compression: bool = True,
        enable_recursion: bool = True,
        enable_reversible_split: bool = True,
        seed: int = 42,
    ) -> None:
        self.arm_name = arm_name
        self.init_library = library.clone() if library is not None else GranularLibrary()
        self.lookahead_depth = int(lookahead_depth)
        self.beam_width = int(beam_width)
        self.eval_budget_per_round = int(eval_budget_per_round)
        self.max_rounds = int(max_rounds)
        self.max_branches = int(max_branches)
        self.kraft_alpha = float(kraft_alpha)
        self.mdl_weight = float(mdl_weight)
        self.use_dark_scout = bool(use_dark_scout)
        self.use_pioneer = bool(use_pioneer)
        self.enable_pair_states = bool(enable_pair_states)
        self.enable_compression = bool(enable_compression)
        self.enable_recursion = bool(enable_recursion)
        self.enable_reversible_split = bool(enable_reversible_split)
        self.seed = int(seed)

    def _compose_elementary_frontier(
        self,
        active_fields: Sequence[Expr],
        active_pairs: Sequence[Expr],
        probe_batch: GraphBatch,
        r_probe: np.ndarray,
        lib: GranularLibrary,
        pioneer_sal: Optional[np.ndarray],
        disagg_frags: Sequence[Expr],
    ) -> Tuple[List[Expr], List[Expr]]:
        """Build multi-operation compositions strictly from 1-op elementary steps using
        behavioral equivalence quotienting and 4-signal dark-valley priority scoring!"""
        bases, masks, conts = _atomic_leaves(probe_batch)
        r_p_sq = (r_probe - float(np.mean(r_probe))) ** 2
        sal_norm = float(np.linalg.norm(pioneer_sal)) + 1e-12 if pioneer_sal is not None else 1.0

        probe_cache: Dict[Expr, FieldVal] = {}
        seen_sigs: Dict[bytes, Expr] = {}
        all_fields: List[Expr] = []
        all_pairs: List[Expr] = []

        def _sig(arr: np.ndarray) -> Optional[bytes]:
            if not np.all(np.isfinite(arr)):
                return None
            if float(np.std(arr)) < 1e-9:
                return None
            if float(np.max(np.abs(arr))) > 1e5:
                return None
            return np.round(arr, 4).tobytes()

        def _register_field(e: Expr, target_list: List[Expr]) -> bool:
            fv = evaluate_expr(e, probe_batch, lib=lib, params={"gamma": 0.5}, cache=probe_cache)
            arr = _as_array(fv)
            sg = _sig(arr)
            if sg is None:
                return False
            if sg in seen_sigs:
                # Keep shorter AST if behaviorally identical on probe batch
                if expr_atomic_ops(e, lib) < expr_atomic_ops(seen_sigs[sg], lib):
                    seen_sigs[sg] = e
                    target_list.append(e)
                    return True
                return False
            seen_sigs[sg] = e
            target_list.append(e)
            return True

        def _score_intermediate(e: Expr) -> Tuple[float, float, float, str]:
            """Return (dark_priority_score, first_moment, second_moment, op_tag)."""
            arr = _as_array(evaluate_expr(e, probe_batch, lib=lib, params={"gamma": 0.5}, cache=probe_cache))
            s_sum = _as_array(evaluate_expr(Expr("sum", (e,)), probe_batch, lib=lib, params={"gamma": 0.5}, cache=probe_cache))
            s_mean = _as_array(evaluate_expr(Expr("mean", (e,)), probe_batch, lib=lib, params={"gamma": 0.5}, cache=probe_cache))
            c1 = max(_abs_corr(s_sum, r_probe), _abs_corr(s_mean, r_probe))
            c2 = max(_abs_corr(s_sum, r_p_sq), _abs_corr(s_mean, r_p_sq))
            if conts:
                wf = _as_array(evaluate_expr(Expr("sum", (Expr("mul", (e, conts[0])),)), probe_batch, lib=lib, params={"gamma": 0.5}, cache=probe_cache))
                c1 = max(c1, _abs_corr(wf, r_probe))
                c2 = max(c2, _abs_corr(wf, r_p_sq))
            sal_s = 0.0
            if pioneer_sal is not None and len(arr) == len(pioneer_sal):
                a_abs = np.abs(arr)
                an = float(np.linalg.norm(a_abs))
                if an > 1e-9:
                    sal_s = float((a_abs @ pioneer_sal) / (an * sal_norm))
            if not self.use_dark_scout:
                score = c1
            else:
                score = max(c1, 0.85 * c2, 0.70 * sal_s) + 0.20 * c1 + 0.15 * c2 + 0.15 * sal_s
            return score, c1, c2, e.op

        # Seed level 0 beam with active fields, continuous leaves, self-composed blocks, and library macros!
        beam: List[Expr] = []
        for f in list(active_fields) + list(conts):
            _register_field(f, beam)
            if f not in all_fields:
                all_fields.append(f)

        # Intra-problem self-composition hypothesis: if a discovered multi-op block `f = B(anc)`
        # was constructed from an earlier leaf/field `anc`, immediately propose `B(f)` so
        # arbitrary-granularity repeated blocks (g=2, 3, 5, ...) can iterate without re-paying depth!
        if self.use_dark_scout:
            from .ir import contains_subexpr
            anc_pool = list(bases) + list(conts) + list(active_fields)
            for f in list(active_fields):
                if expr_atomic_ops(f, lib) < 2 or expr_hop_depth(f, lib) < 1:
                    continue
                for anc in anc_pool:
                    if anc != f and contains_subexpr(f, anc) and expr_atomic_ops(anc, lib) < expr_atomic_ops(f, lib):
                        self_comp = replace_subexpr(f, anc, f)
                        if expr_atomic_ops(self_comp, lib) <= 24:
                            if _register_field(self_comp, all_fields):
                                beam.append(self_comp)

        # Instantiate transferred library macros & certified FixPoints into level 0/1!
        if lib.macros:
            for mid, mdef in lib.macros.items():
                if mdef.is_pair_endo:
                    # Pair-state macro: initial pair is (seed, zeros)
                    if probe_batch.has_seed:
                        p0 = Expr("pair", (Expr("seed"), Expr("zeros")))
                        ctx_pool = [(m,) for m in masks] if mdef.n_slots == 2 else [()]
                        for ctx in ctx_pool:
                            for p_base in list(active_pairs) + [p0]:
                                pm = Expr("macro_call", (p_base,) + ctx, mid)
                                all_pairs.append(pm)
                                _register_field(Expr("fst", (pm,)), all_fields)
                                _register_field(Expr("snd", (pm,)), all_fields)
                            if self.enable_recursion and mdef.is_fixpoint_admissible:
                                pfp = Expr("fixpoint", (p0,) + ctx, mid)
                                all_pairs.append(pfp)
                                _register_field(Expr("fst", (pfp,)), all_fields)
                                _register_field(Expr("snd", (pfp,)), all_fields)
                    continue

                # Scalar macro instantiation
                ctx_lists: List[Tuple[Expr, ...]] = []
                if mdef.n_slots == 1:
                    ctx_lists = [()]
                elif mdef.n_slots == 2:
                    if mdef.uses_param is not None and probe_batch.has_seed:
                        ctx_lists = [(Expr("seed"),)]
                    else:
                        ctx_lists = [(m,) for m in masks]
                elif mdef.n_slots == 3:
                    # 3-slot macros: either (H, seed, mask) when body starts with nbr_any,
                    # or (H, mask_1, mask_2) for 2-hop mediated/parity bridges (allowing m1 == m2!)
                    if probe_batch.has_seed and mdef.body.op == "nbr_any":
                        ctx_lists = [(Expr("seed"), m) for m in masks]
                    else:
                        ctx_lists = [(m1, m2) for m1 in masks for m2 in masks][:16]
                h_pool = list(active_fields) + list(conts)
                if probe_batch.has_seed and mdef.body.op == "nbr_any":
                    h_pool = [Expr("nbr_any", (Expr("seed"),))] + h_pool
                for h in h_pool:
                    for ctx in ctx_lists:
                        mc = Expr("macro_call", (h,) + ctx, mid)
                        if _register_field(mc, all_fields):
                            beam.append(mc)
                        if self.enable_recursion and mdef.is_fixpoint_admissible and expr_hop_depth(h, lib) <= 1:
                            fp = Expr("fixpoint", (h,) + ctx, mid)
                            if _register_field(fp, all_fields):
                                beam.append(fp)

        # Also instantiate disaggregated sub-fragments if reversible split was triggered!
        for frag in disagg_frags:
            max_slot = 0
            def _ms(e: Expr) -> None:
                nonlocal max_slot
                if e.op == "slot":
                    max_slot = max(max_slot, int(e.val))
                for a in e.args:
                    _ms(a)
            _ms(frag)
            from .ir import substitute_slots
            if max_slot == 0:
                for h in list(active_fields) + list(conts):
                    inst = substitute_slots(frag, (h,))
                    if _register_field(inst, all_fields):
                        beam.append(inst)
            elif max_slot == 1:
                for h in list(active_fields) + list(conts):
                    for m in masks:
                        inst = substitute_slots(frag, (h, m))
                        if _register_field(inst, all_fields):
                            beam.append(inst)

        # Elementary 1-op composition loop (`lookahead_depth` steps — ZERO pre-bundling!)
        cur_beam = list(beam)
        anchors = list(active_fields) + list(conts)

        for depth_i in range(1, self.lookahead_depth + 1):
            next_cands: List[Expr] = []
            for u in cur_beam:
                u_arr = _as_array(evaluate_expr(u, probe_batch, lib=lib, params={"gamma": 0.5}, cache=probe_cache))
                u_bin = _is_binary_01(u_arr)

                # 1. Elementary single-hop local graph ops
                if u_bin:
                    _register_field(Expr("nbr_any", (u,)), next_cands)
                _register_field(Expr("nbr_mean", (u,)), next_cands)
                if depth_i <= 2 and u.op in ("seed", "ones", "nbr_sum", "node_feat"):
                    _register_field(Expr("nbr_sum", (u,)), next_cands)

                # 2. Elementary local binary ops with discrete masks (strictly 1 op!)
                for m in masks:
                    if u != m:
                        _register_field(Expr("mul", (u, m)), next_cands)

                # 3. Elementary local binary ops with active anchor fields (strictly 1 op: or, and_not, sub, damp_mix!)
                for anc in anchors:
                    if anc == u:
                        continue
                    anc_arr = _as_array(evaluate_expr(anc, probe_batch, lib=lib, params={"gamma": 0.5}, cache=probe_cache))
                    anc_bin = _is_binary_01(anc_arr)
                    if u_bin and anc_bin:
                        _register_field(Expr("or", (anc, u)), next_cands)
                        _register_field(Expr("and_not", (u, anc)), next_cands)
                    elif not u_bin and not anc_bin:
                        # Continuous difference (discovers Laplacian `sub(x, nbr_mean(x))` without pre-bundling!)
                        _register_field(Expr("sub", (anc, u)), next_cands)
                    if probe_batch.has_seed and anc == Expr("seed") and u.op == "nbr_mean":
                        _register_field(Expr("damp_mix", (anc, u), "gamma"), next_cands)

                # 4. Also allow `and_not(u, prev)` / `sub(prev, u)` against beam elements from previous hop
                if u.op == "nbr_any" and u.args:
                    src_u = u.args[0]
                    if src_u != u:
                        _register_field(Expr("and_not", (u, src_u)), next_cands)
                if u.op == "nbr_mean" and u.args:
                    src_u = u.args[0]
                    if src_u != u:
                        _register_field(Expr("sub", (src_u, u)), next_cands)

            if not next_cands:
                break

            # Add all behaviorally unique fields to readout pool, and select a TYPE-BALANCED
            # diverse beam (50% binary indicator fields, 50% continuous fields) so continuous
            # smoothing never starves discrete multi-hop dark intermediates!
            all_fields.extend(next_cands)
            scored_bin: List[Tuple[Tuple[float, float, float, str], Expr]] = []
            scored_cnt: List[Tuple[Tuple[float, float, float, str], Expr]] = []
            for e in next_cands:
                sc_t = _score_intermediate(e)
                arr_e = _as_array(evaluate_expr(e, probe_batch, lib=lib, params={"gamma": 0.5}, cache=probe_cache))
                if _is_binary_01(arr_e):
                    scored_bin.append((sc_t, e))
                else:
                    scored_cnt.append((sc_t, e))
            scored_bin.sort(key=lambda t: (-t[0][0], expr_atomic_ops(t[1], lib)))
            scored_cnt.sort(key=lambda t: (-t[0][0], expr_atomic_ops(t[1], lib)))

            half_w = max(6, self.beam_width // 2)
            chosen: List[Expr] = [e for _, e in scored_bin[:half_w]] + [e for _, e in scored_cnt[:half_w]]
            chosen_set = set(chosen)
            # Fill any remaining slots if one type had fewer than half_w candidates
            rem = scored_bin[half_w:] + scored_cnt[half_w:]
            rem.sort(key=lambda t: (-t[0][0], expr_atomic_ops(t[1], lib)))
            if self.use_dark_scout:
                by_op: Dict[str, List[Expr]] = {}
                for (_, _, _, op_t), e in rem:
                    by_op.setdefault(op_t, []).append(e)
                op_keys = list(by_op.keys())
                idx_rr = 0
                while len(chosen) < self.beam_width and op_keys:
                    k = op_keys[idx_rr % len(op_keys)]
                    if by_op[k]:
                        e_pick = by_op[k].pop(0)
                        if e_pick not in chosen_set:
                            chosen.append(e_pick)
                            chosen_set.add(e_pick)
                    else:
                        op_keys.remove(k)
                        continue
                    idx_rr += 1
            else:
                for _, e in rem:
                    if len(chosen) >= self.beam_width:
                        break
                    if e not in chosen_set:
                        chosen.append(e)
                        chosen_set.add(e)
            cur_beam = chosen

        # Generic 2-channel coupled state-pair step (for non-monotone alternating waves like Z_2 parity!)
        # Built strictly from elementary ops: given a pair p = (a, b) and any mask m,
        # advance channel 1 from nbr_any(a) excluding (a|b), then channel 0 from nbr_any(b') excluding (a|b').
        # Note: NO parity assumption — purely a generic 2-channel disjoint alternating wave!
        if self.enable_pair_states and probe_batch.has_seed:
            p_bases = list(active_pairs) if active_pairs else [Expr("pair", (Expr("seed"), Expr("zeros")))]
            for p_cur in p_bases:
                a_ch = Expr("fst", (p_cur,))
                b_ch = Expr("snd", (p_cur,))
                vis0 = Expr("or", (a_ch, b_ch))
                for m in masks:
                    b_new = Expr("or", (b_ch, Expr("and_not", (Expr("mul", (Expr("nbr_any", (a_ch,)), m)), vis0))))
                    vis1 = Expr("or", (a_ch, b_new))
                    a_new = Expr("or", (a_ch, Expr("and_not", (Expr("mul", (Expr("nbr_any", (b_new,)), m)), vis1))))
                    p_nxt = Expr("pair", (a_new, b_new))
                    all_pairs.append(p_nxt)
                    _register_field(Expr("fst", (p_nxt,)), all_fields)
                    _register_field(Expr("snd", (p_nxt,)), all_fields)

        return all_fields, all_pairs

    def _try_self_abstraction(
        self,
        model: ComputationalGraph,
        train_batch: GraphBatch,
        y_train: np.ndarray,
        val_confirm_batch: GraphBatch,
        y_val_confirm: np.ndarray,
        lib: GranularLibrary,
        dark_audits: Sequence[DarkValleyAudit],
        trace: List[str],
    ) -> Tuple[ComputationalGraph, List[ComputationalGraph], List[GranularMacro]]:
        """Detect arbitrary-granularity repeated blocks (scalar OR 2-channel tuple!),
        certify generalized Knaster-Tarski / Banach convergence, and preserve ties!"""
        discovered: List[GranularMacro] = []
        if not self.enable_compression or not model.branches:
            return model, [model], discovered

        comp_branches = list(model.branches)
        fix_variants: List[Tuple[ComputationalGraph, str]] = []

        for bi, br in enumerate(model.branches):
            if expr_uses_recursion(br):
                continue
            reps = detect_arbitrary_granularity_repetitions(br, lib)
            if not reps:
                continue
            outer_chain, body, base_init, ctx_args, k_rep, gran = reps[0]
            p_names = expr_param_names(body)
            uses_p = p_names[0] if p_names else None
            is_pair = (body.op == "pair")
            prefix = "P" if is_pair else "M"
            new_id = f"{prefix}{len(lib.macros) + 1}"
            n_dark = max((a.n_dark_intermediates for a in dark_audits), default=0)

            mdef = GranularMacro(
                macro_id=new_id,
                body=body,
                n_slots=1 + len(ctx_args),
                granularity=gran,
                hop_span=expr_hop_depth(body),
                is_endomorphism=True,
                is_pair_endo=is_pair,
                is_fixpoint_admissible=False,
                convergence_mode="none",
                uses_param=uses_p,
                dark_intermediates=n_dark,
                usage_count=1,
                origin="repetition",
            )
            ok, cmode, _ = certify_fixpoint_admissibility(mdef, base_init, ctx_args, train_batch, lib=lib, params=model.internal_params)
            mdef.is_fixpoint_admissible = ok
            mdef.convergence_mode = cmode
            mid = lib.add(mdef)
            m_reg = lib.macros[mid]
            discovered.append(m_reg)

            # Compress bounded chain
            cur_c = base_init
            for _ in range(k_rep):
                cur_c = Expr("macro_call", (cur_c,) + ctx_args, mid)
            comp_branches[bi] = replace_subexpr(expand_macros(br, lib), outer_chain, cur_c)
            trace.append(
                f"SELF-ABSTRACT: Detected {k_rep}x repeated block (granularity g={gran}, hops={m_reg.hop_span}, pair={is_pair}) "
                f"-> {mid} = {body.pretty()} [fixpoint={ok}, mode={cmode}]"
            )

            if self.enable_recursion and ok:
                fp_node = Expr("fixpoint", (base_init,) + ctx_args, mid)
                fp_br = replace_subexpr(expand_macros(br, lib), outer_chain, fp_node)
                fp_list = list(comp_branches)
                fp_list[bi] = fp_br
                fp_model = fit_leashed_graph(fp_list, train_batch, y_train, lib=lib)
                fp_model.name = f"recursive_{mid}_g{gran}"
                fix_variants.append((fp_model, mid))

        bounded_m = fit_leashed_graph(comp_branches, train_batch, y_train, lib=lib)
        bounded_m.name = f"bounded_d{bounded_m.max_hop_depth()}"

        pred_b = bounded_m.predict(val_confirm_batch)
        mse_b = float(np.mean((y_val_confirm - pred_b) ** 2))
        competing: List[ComputationalGraph] = [bounded_m]
        chosen = bounded_m

        for fp_m, mid in fix_variants:
            pred_fp = fp_m.predict(val_confirm_batch)
            mse_fp = float(np.mean((y_val_confirm - pred_fp) ** 2))
            gain = _nll_gain_bits(y_val_confirm, pred_b, pred_fp)
            trace.append(f"RIVAL CHECK ({mid}): bounded_val={math.sqrt(mse_b):.5f} vs recursive_val={math.sqrt(mse_fp):.5f} (delta={gain:+.2f} bits)")
            if gain > 3.0:
                chosen = fp_m
                competing = [fp_m]
            elif gain < -3.0:
                trace.append(f"  -> Recursive {mid} FALSIFIED on val_confirm; keeping bounded.")
            else:
                competing.append(fp_m)
                trace.append(f"  -> TIE PRESERVED between bounded and recursive {mid}!")

        return chosen, competing, discovered

    def fit(
        self,
        task_id: str,
        train_batch: GraphBatch,
        y_train: np.ndarray,
        val_batch: GraphBatch,
        y_val: np.ndarray,
        *,
        oracle_fn: Optional[Callable[[GraphInstance], float]] = None,
        query_spec: Optional[QueryDomainSpec] = None,
        query_budget: int = 0,
        query_strategy: str = "active",
        include_spurious_scale_rival: bool = False,
    ) -> GranularDiscoveryResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed)
        y_tr = np.asarray(y_train, dtype=np.float64).ravel()
        y_va = np.asarray(y_val, dtype=np.float64).ravel()

        # Strict internal split: val_screen (Pioneer + screening) vs untouched val_confirm (Kraft gate!)
        perm_va = rng.permutation(len(y_va))
        mid_va = max(1, len(y_va) // 2)
        val_sc = val_batch.subset(perm_va[:mid_va])
        y_sc = y_va[perm_va[:mid_va]]
        val_cf = val_batch.subset(perm_va[mid_va:] if mid_va < len(y_va) else perm_va[:mid_va])
        y_cf = y_va[perm_va[mid_va:] if mid_va < len(y_va) else perm_va[:mid_va]]

        # Compact 16-graph probe batch from train for fast behavioral deduplication & saliency
        n_pr = min(16, train_batch.n_graphs)
        pr_idx = rng.choice(train_batch.n_graphs, size=n_pr, replace=False)
        probe_b = train_batch.subset(pr_idx)

        lib = self.init_library.clone()
        current = fit_leashed_graph((), train_batch, y_tr, lib=lib)
        current.name = "const_base"

        bases, _, conts = _atomic_leaves(train_batch)
        active_fields: List[Expr] = list(bases)
        active_pairs: List[Expr] = []
        disagg_frags: List[Expr] = []
        disaggregated_ids: List[str] = []

        trace: List[str] = [f"INIT {task_id} [{self.arm_name}]: base val_cf_rmse={math.sqrt(float(np.mean((y_cf - current.predict(val_cf))**2))):.5f}"]
        dark_audits: List[DarkValleyAudit] = []
        discovered_macros: List[GranularMacro] = []
        n_evals = 0
        n_fields_total = 0
        rounds_done = 0
        pioneer_r2_last = 0.0

        for r_idx in range(1, self.max_rounds + 1):
            rounds_done = r_idx
            pred_tr = current.predict(train_batch)
            pred_sc = current.predict(val_sc)
            pred_cf = current.predict(val_cf)
            r_tr = y_tr - pred_tr
            r_sc = y_sc - pred_sc

            tr_rmse = math.sqrt(float(np.mean(r_tr ** 2)))
            cf_rmse = math.sqrt(float(np.mean((y_cf - pred_cf) ** 2)))
            if tr_rmse < 1e-6 and cf_rmse < 1e-6:
                trace.append(f"Round {r_idx}: Exact fit reached, stopping.")
                break

            # Role 1+2: Lazy-PyTorch MPNN Pioneer Critic (node-saliency + pure-noise honesty brake!)
            p_sal: Optional[np.ndarray] = None
            if self.use_pioneer and r_idx in (1, 3):
                prep = _pioneer_mpnn_saliency(train_batch, r_tr, val_sc, r_sc, probe_b, seed=self.seed + r_idx)
                pioneer_r2_last = prep.critic_val_r2
                if prep.aborted_low_signal and r_idx == 1:
                    trace.append(f"Round {r_idx}: Neural Pioneer honesty brake (val_screen R2={prep.critic_val_r2:.4f} < 0.04).")
                    # Still verify top 1-hop linear candidates just in case linear signal is tiny/exact, else stop
                else:
                    p_sal = prep.probe_node_saliency
                    trace.append(f"Round {r_idx}: Pioneer critic val_screen R2={prep.critic_val_r2:.4f} (saliency active).")

            # Multi-op elementary composition search across dark valleys!
            r_probe = r_tr[pr_idx]
            cand_fields, cand_pairs = self._compose_elementary_frontier(
                active_fields, active_pairs, probe_b, r_probe, lib, p_sal, disagg_frags,
            )
            n_fields_total += len(cand_fields)

            # Wire scalar readouts (sum, mean, at_seed, and feature-weighted sum)
            readout_exprs: List[Tuple[Expr, Expr]] = []  # (scalar_expr, underlying_node_field)
            seen_sc: set = set()
            for nf in cand_fields:
                rops = ("sum", "mean", "at_seed") if train_batch.has_seed else ("sum", "mean")
                for rop in rops:
                    se = Expr(rop, (nf,))
                    if se not in seen_sc:
                        seen_sc.add(se)
                        readout_exprs.append((se, nf))
                if conts and nf.op not in ("node_feat", "mul"):
                    w_nf = Expr("mul", (nf, conts[0]))
                    for rop in ("sum", "mean"):
                        se = Expr(rop, (w_nf,))
                        if se not in seen_sc:
                            seen_sc.add(se)
                            readout_exprs.append((se, nf))

            # Fast zero-refit ranking on FULL `train_batch` using scale-invariant orthogonal partial correlation!
            tr_cache: Dict[Expr, FieldVal] = {}
            cur_b_vals = [_as_array(evaluate_expr(b, train_batch, lib=lib, params=current.internal_params, cache=tr_cache)) for b in current.branches]
            r_c = r_tr - float(np.mean(r_tr))
            r_n = float(np.linalg.norm(r_c)) + 1e-12

            scored_cands: List[Tuple[float, str, Tuple[Expr, ...], Expr, Expr]] = []
            for se, nf in readout_exprs:
                if se in current.branches:
                    continue
                vals = _as_array(evaluate_expr(se, train_batch, lib=lib, params={"gamma": 0.5}, cache=tr_cache))
                if not np.all(np.isfinite(vals)) or float(np.std(vals)) < 1e-10:
                    continue
                vc = vals - float(np.mean(vals))
                c_add = abs(float((vc @ r_c) / ((float(np.linalg.norm(vc)) + 1e-12) * r_n)))
                bits_n = max(0.25, expr_compressed_bits(se, lib) / 32.0)

                if len(current.branches) < self.max_branches:
                    sc_add = c_add * c_add + 0.04 * (c_add * c_add) / bits_n
                    scored_cands.append((sc_add, "add", current.branches + (se,), se, nf))

                # Reversible swap with exact orthogonalized partial correlation!
                for bi, old_v in enumerate(cur_b_vals):
                    oc = old_v - float(np.mean(old_v))
                    on2 = float(oc @ oc)
                    dv = vc - (((vc @ oc) / on2) * oc if on2 > 1e-12 else 0.0)
                    c_sw = abs(float((dv @ r_c) / ((float(np.linalg.norm(dv)) + 1e-12) * r_n))) if float(np.std(dv)) > 1e-10 else 0.0
                    c_eff = max(c_add, c_sw)
                    nb = list(current.branches); nb[bi] = se
                    sc_sw = c_eff * c_eff + 0.05 * (c_eff * c_eff) / bits_n
                    scored_cands.append((sc_sw, "swap", tuple(nb), se, nf))

            if not scored_cands:
                break

            scored_cands.sort(key=lambda t: (-t[0], expr_compressed_bits(t[3], lib)))
            k_try = min(len(scored_cands), self.eval_budget_per_round)

            best_adj = -1e18
            best_m: Optional[ComputationalGraph] = None
            best_meta: Optional[Tuple[str, Expr, Expr]] = None

            for _, kind, new_br, se, nf in scored_cands[:k_try]:
                mc = fit_leashed_graph(new_br, train_batch, y_tr, lib=lib)
                n_evals += 1
                g_sc = _nll_gain_bits(y_sc, pred_sc, mc.predict(val_sc))
                d_bits = max(0.0, mc.compressed_bits() - current.compressed_bits())
                adj = g_sc - self.mdl_weight * d_bits
                if adj > best_adj:
                    best_adj = adj
                    best_m = mc
                    best_meta = (kind, se, nf)

            if best_m is None or best_meta is None:
                break

            # Role 3 (Kraft-MDL Surveyor): strict untouched `val_confirm` check!
            g_cf = _nll_gain_bits(y_cf, pred_cf, best_m.predict(val_cf))
            kraft_tax = math.log2(2.0 * max(k_try, 1) / self.kraft_alpha)
            d_bits_cf = max(0.0, best_m.compressed_bits() - current.compressed_bits())
            req_bits = kraft_tax + self.mdl_weight * d_bits_cf

            if g_cf <= req_bits:
                # Reversible IAD Disaggregation Trigger!
                # If we have coarse transferred macros and haven't unpacked them yet, split & retry once!
                if self.enable_reversible_split and lib.macros and not disagg_frags and pioneer_r2_last >= 0.15:
                    for mid in list(lib.macros.keys()):
                        frags = lib.disaggregate_macro(mid)
                        if frags:
                            disagg_frags.extend(frags)
                            disaggregated_ids.append(mid)
                    if disagg_frags:
                        trace.append(f"Round {r_idx}: REVERSIBLE DISAGGREGATION unpacked {disaggregated_ids} into {len(disagg_frags)} finer sub-fragments!")
                        continue
                trace.append(f"Round {r_idx}: REJECTED {best_meta[1].pretty()} (val_cf={g_cf:+.2f} <= req={req_bits:.2f} bits)")
                break

            # Accept edit & audit dark intermediates!
            aud = _audit_dark_intermediates(best_meta[1], train_batch, r_tr, lib, best_m.internal_params)
            dark_audits.append(aud)
            current = best_m

            # Advance active fields and active pairs for next round (including inner state fields
            # sitting inside an outer mask/and_not readout wrapper, e.g. `h` inside `mul(and_not(nbr_any(h), h), m)`!)
            nf_sel = best_meta[2]
            if nf_sel.op in ("fst", "snd") and nf_sel.args and nf_sel.args[0] not in active_pairs:
                active_pairs.append(nf_sel.args[0])
                active_pairs = active_pairs[-2:]
            else:
                to_add: List[Expr] = []
                # Unwrap outer `mul(..., mask)` or `and_not(nbr_any(h), h)` generically to expose inner state field `h`
                cur_u = nf_sel
                if cur_u.op == "mul" and len(cur_u.args) == 2:
                    if cur_u.args[0].op == "and_not" and len(cur_u.args[0].args) == 2:
                        to_add.append(cur_u.args[0].args[1])
                    elif expr_hop_depth(cur_u.args[0], lib) >= 1:
                        to_add.append(cur_u.args[0])
                elif cur_u.op == "and_not" and len(cur_u.args) == 2 and expr_hop_depth(cur_u.args[1], lib) >= 1:
                    to_add.append(cur_u.args[1])
                to_add.append(nf_sel)
                for f_add in to_add:
                    if f_add not in active_fields and f_add.op not in ("eq_seed", "neq_seed", "eq_state"):
                        active_fields.append(f_add)
                if len(active_fields) > len(bases) + 4:
                    active_fields = list(bases) + active_fields[-4:]

            trace.append(
                f"Round {r_idx}: ACCEPTED {best_meta[0]} -> {current.describe()} "
                f"(val_cf={g_cf:+.2f} bits, g={aud.granularity_ops}, dark_inter={aud.n_dark_intermediates}, min_ic={aud.min_intermediate_corr:.3f})"
            )

            # Reversible branch pruning
            if len(current.branches) > 1:
                p_cur_cf = current.predict(val_cf)
                for di in range(len(current.branches) - 1, -1, -1):
                    red_br = tuple(b for j, b in enumerate(current.branches) if j != di)
                    m_red = fit_leashed_graph(red_br, train_batch, y_tr, lib=lib)
                    if _nll_gain_bits(y_cf, m_red.predict(val_cf), p_cur_cf) < 2.0:
                        current = m_red
                        p_cur_cf = current.predict(val_cf)

        # ------------------------------------------------------------------
        # Autonomous Arbitrary-Granularity Repetition Compression & Recursion
        # ------------------------------------------------------------------
        current, competing, disc_m = self._try_self_abstraction(
            current, train_batch, y_tr, val_cf, y_cf, lib, dark_audits, trace,
        )
        discovered_macros.extend(disc_m)

        # If a transferred FixPoint was selected directly, check bounded depth-1/2 rival for ambiguity!
        if self.enable_recursion and current.uses_recursion() and len(competing) == 1:
            for bi, br in enumerate(current.branches):
                if expr_uses_recursion(br):
                    def _unroll(e: Expr, k: int) -> Expr:
                        if e.op == "fixpoint" and str(e.val) in lib.macros:
                            mid = str(e.val)
                            u = e.args[0]
                            for _ in range(k):
                                u = Expr("macro_call", (u,) + e.args[1:], mid)
                            return u
                        if not e.args:
                            return e
                        return Expr(e.op, tuple(_unroll(a, k) for a in e.args), e.val)

                    # Unroll 1 step if macro spans >=2 hops (e.g. bridge/parity), else 2 steps
                    k_unr = 1
                    for mid, mdef in lib.macros.items():
                        if f"Fix[{mid}]" in br.pretty() and mdef.hop_span <= 1:
                            k_unr = 2
                    ubr = list(current.branches); ubr[bi] = _unroll(br, k_unr)
                    b_riv = fit_leashed_graph(ubr, train_batch, y_tr, lib=lib)
                    b_riv.name = f"bounded_k{k_unr}_rival"
                    diff_b = _nll_gain_bits(y_cf, b_riv.predict(val_cf), current.predict(val_cf))
                    if abs(diff_b) <= 3.0:
                        current.name = current.name or "recursive_selected"
                        competing = [b_riv, current]
                        trace.append(f"AMBIGUITY CHECK: recursive ties with bounded_k{k_unr} on val_cf ({diff_b:+.2f} bits) -> preserving both!")
                    elif diff_b < -3.0:
                        current = b_riv
                        competing = [b_riv]
                        trace.append(f"REVERSIBLE SPLIT: bounded_k{k_unr} beats recursive on val_cf ({-diff_b:+.2f} bits)!")
                    break

        # Optional degree-scaling identifiability rival check (for constant-degree Go center boards)
        if include_spurious_scale_rival and train_batch.has_seed and competing:
            deg_s = Expr("at_seed", (Expr("nbr_sum", (Expr("ones"),)),))
            dv = _as_array(evaluate_expr(deg_s, train_batch, lib=lib))
            if float(np.std(dv)) < 1e-9 and float(np.mean(dv)) > 0.0:
                extras = []
                for hm in competing:
                    if len(hm.branches) == 1:
                        sm = fit_leashed_graph((Expr("s_mul", (hm.branches[0], deg_s)),), train_batch, y_tr, lib=lib)
                        sm.name = f"{hm.name}_deg_scaled"
                        if abs(_nll_gain_bits(y_cf, hm.predict(val_cf), sm.predict(val_cf))) <= 1.0:
                            extras.append(sm)
                competing.extend(extras)

        ambig_before = len(competing) > 1
        disambig: Optional[DisambiguationResult] = None
        if ambig_before and oracle_fn is not None and query_spec is not None and query_budget > 0:
            sig_est = max(math.sqrt(float(np.mean((y_cf - current.predict(val_cf)) ** 2))), query_spec.noise_std, 1e-4)
            init_lw = np.array([-_gaussian_nll_bits(y_cf, m.predict(val_cf), sig_est) * math.log(2.0) for m in competing])
            disambig = run_active_disambiguation(
                competing, oracle_fn, query_spec,
                query_budget=query_budget, strategy=query_strategy,
                base_instances=train_batch.instances, init_log_weights=init_lw, seed=self.seed + 777,
            )
            current = competing[disambig.selected_index]
            trace.append(f"ACTIVE QUERY ({query_strategy}, Q={disambig.queries_used}): resolved={disambig.resolved}, selected={current.name}")

        return GranularDiscoveryResult(
            task_id=task_id,
            arm_name=self.arm_name,
            model=current,
            competing_models=competing,
            ambiguous_before_query=ambig_before,
            disambiguation=disambig,
            discovered_macros=discovered_macros,
            dark_audits=dark_audits,
            disaggregated_macros=disaggregated_ids,
            n_candidates_evaluated=n_evals,
            n_beam_fields_explored=n_fields_total,
            n_rounds=rounds_done,
            train_rmse=round(math.sqrt(float(np.mean((y_tr - current.predict(train_batch)) ** 2))), 6),
            val_confirm_rmse=round(math.sqrt(float(np.mean((y_cf - current.predict(val_cf)) ** 2))), 6),
            atomic_bits=round(current.atomic_bits(), 2),
            compressed_bits=round(current.compressed_bits(), 2),
            used_recursion=current.uses_recursion(),
            pioneer_val_r2=pioneer_r2_last,
            trace=trace,
            wall_seconds=round(time.perf_counter() - t0, 3),
        )
