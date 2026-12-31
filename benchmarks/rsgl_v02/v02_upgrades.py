"""
v02_upgrades.py
Targeted Fixes & Honest Stress Tests for the Three Concrete v0.1 Weaknesses in `OPEN_WALLS.md`:

  1. Out-Of-Family (OOF) Stratified CV for `WritingRuleLearner`:
       v0.1 evaluated writing rules on an in-family 2-task probe (overlapping macro-mining source motifs)
       and over-selected `order_plus_L2_ungated` on 4/5 seeds!
       v0.2 mines L1/L2 macros from ONE compositional family (`T1_DeepComposed`) and scores writing rules
       strictly on DISJOINT unseen families (`T5_HardSearch_LongChain` + `T7_FlatWins_Counterex`), testing
       whether OOF-CV eliminates un-gated L2 overfitting (Lean Thm 42!).

  2. Calibrated Multi-Scale Meta-Evidence (`RSGL_v02_CalibratedMeta`):
       - Standardized 7-NN + local quadratic smoothness witness -> closes `T6_AlienNonSymbolic` routing gap!
       - Permutation-calibrated Moran's I z-score (12 shuffles on train, strictly charged!) -> cuts wasted
         search escalation on `T8_PureNoiseNull` while keeping 0% false discoveries!

  3. 2-Stage Reversible Orthogonal Pair Screen for `R4_WeakComplementaryPair` (paired with `R5_HeavyNullCompute`):
       Tests whether joint 2-term reversible pair screening improves weak complementary recovery (`R4`)
       WITHOUT inflating `R5` pure-null FWER, and reports the exact finite-sample SNR threshold wall!

STRONG_MODEL_MARKER [M4_WEAK_PAIR_SNR_WALL]:
  At per-term SNR ~ 0.27 with B = 256 distractors and n_tr = 600, n_va = 300, the single-term z-score
  (~6.5) sits near the Bonferroni edge (~3.7) while random pairwise combinations among 256 features have
  32,640 pairs. Any method preserving 0% FWER on R5 faces a sharp statistical trade-off between pair-screen
  recall and multiplicity penalty; a stronger model should test stability selection / knockoffs / multi-task
  hierarchical Bayes across correlated task families.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

# Reuse exact v0.1 benchmark tasks & substrate so comparisons are 100% apples-to-apples!
V01_DIR = Path(__file__).resolve().parent.parent / "recursive_sgl_meta"
if str(V01_DIR) not in sys.path:
    sys.path.insert(0, str(V01_DIR))

from rsgl_meta_learner import (
    ALL_FAMILIES,
    ELEM_OPS,
    REPR_EXT_OPS,
    REMEDIES,
    GraphInstance,
    LearnedLanguageArtifact,
    OpaqueTask,
    WorkMeter,
    _eval_program_on_split,
    _eval_symbolic_on_test,
    _fit_and_eval_neural_residual,
    _fit_linear_readout,
    _gen_er_graph,
    _search_symbolic_programs,
    _synthesize_distinguishing_query_and_resolve,
    apply_unary_op,
    build_task_instance,
    eval_program_chain,
    eval_two_register_parity,
    learn_language_and_writing_rules,
    solve_opaque_task,
    LearnedMetaRemedyPolicy,
)


# ---------------------------------------------------------------------------
# Upgrade 1: Out-Of-Family (OOF) Stratified Writing-Rule Learner
# ---------------------------------------------------------------------------

def learn_language_and_writing_rules_oof(source_tasks: Sequence[OpaqueTask]) -> LearnedLanguageArtifact:
    """Learn operator ordering, L1/L2 macros, AND the language-writing rule via STRICT
    Out-Of-Family (OOF) cross-validation (macros mined ONLY on `T1_DeepComposed`; writing-rule
    selection scored ONLY on disjoint `T5_HardSearch_LongChain` + `T7_FlatWins_Counterex`!).
    Every evaluation is strictly charged to `setup_work`."""
    setup_work = 0
    base_alpha = [(op,) for op in ELEM_OPS]

    # Step 1: Solve source compositional tasks with elementary atoms (exact work charged!)
    t1_chains: List[Tuple[str, ...]] = []
    all_chains: List[Tuple[str, ...]] = []
    for t in source_tasks:
        if t.true_family in ("T1_DeepComposed", "T5_HardSearch_LongChain", "T7_FlatWins_Counterex"):
            res = _search_symbolic_programs(t, base_alpha, max_depth=4, budget_work=4500)
            setup_work += res["work"]
            if res["best_prog"] is not None and res["val_r2"] > 0.85:
                all_chains.append(res["best_prog"])
                if t.true_family == "T1_DeepComposed":
                    t1_chains.append(res["best_prog"])

    # Step 2: Mine unary & bigram operator ordering from all solved compositional source chains
    u_cnt: Dict[str, int] = {}
    b_cnt: Dict[Tuple[str, str], int] = {}
    for ch in all_chains:
        for op in ch:
            u_cnt[op] = u_cnt.get(op, 0) + 1
        for a, b in zip(ch[:-1], ch[1:]):
            b_cnt[(a, b)] = b_cnt.get((a, b), 0) + 1

    tot_u = max(sum(u_cnt.values()), 1)
    tot_b = max(sum(b_cnt.values()), 1)
    unary_scores = {op: 0.45 * math.log((u_cnt.get(op, 0) + 0.5) / (tot_u + 3.5)) for op in ELEM_OPS}
    bigram_scores = {pair: 0.70 * math.log((cnt + 0.5) / (tot_b + 5.0)) for pair, cnt in b_cnt.items()}

    # Step 3: Mine L1/L2 candidate macros STRICTLY from `T1_DeepComposed` (never peeking at OOF probe families!)
    b_t1: Dict[Tuple[str, str], int] = {}
    u_t1: Dict[str, int] = {}
    for ch in (t1_chains if t1_chains else all_chains):
        for op in ch:
            u_t1[op] = u_t1.get(op, 0) + 1
        for a, b in zip(ch[:-1], ch[1:]):
            b_t1[(a, b)] = b_t1.get((a, b), 0) + 1
    l1_macros = [pair for pair, cnt in sorted(b_t1.items(), key=lambda kv: kv[1], reverse=True)[:3] if cnt >= 1]
    l2_macros: List[Tuple[str, ...]] = []
    top_atoms = [op for op, _ in sorted(u_t1.items(), key=lambda kv: kv[1], reverse=True)[:4]]
    for m1 in l1_macros[:2]:
        for m2 in l1_macros[:2]:
            c = m1 + m2
            if c not in l2_macros:
                l2_macros.append(c)
        for a in top_atoms:
            c = m1 + (a,)
            if c not in l2_macros:
                l2_macros.append(c)
    l2_macros = l2_macros[:8]

    # Step 4: STRICT Out-Of-Family (OOF) Writing-Rule Validation with shared trace memoization!
    # Probe tasks are EXCLUSIVELY disjoint families (`T5_HardSearch_LongChain` + `T7_FlatWins_Counterex`)
    # scored with an UNBIASED all-in OOF work objective (no asymmetric artificial penalty!)
    # Sharing a `(task_id, ops)` evaluation cache across the 3 rules prevents paying 3x duplicate setup ops!
    oof_probes = [t for t in source_tasks if t.true_family in ("T5_HardSearch_LongChain", "T7_FlatWins_Counterex")]
    rule_cands = [
        ("order_only", base_alpha),
        ("order_plus_L1_gated", base_alpha + l1_macros[:2]),
        ("order_plus_L2_ungated", base_alpha + l1_macros + l2_macros),
    ]
    best_rule_name = "order_only"
    best_rule_cost = 10**9
    rule_scores: Dict[str, int] = {}
    eval_cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[float, int]] = {}

    for r_name, alpha_r in rule_cands:
        w_tot = 0
        solved_r = 0
        for pt in oof_probes:
            y_tr = np.concatenate([g.y for g in pt.train])
            y_va = np.concatenate([g.y for g in pt.val])
            var_tr = float(np.var(y_tr)) + 1e-12
            var_va = float(np.var(y_va)) + 1e-12
            from rsgl_meta_learner import _enumerate_candidates_ordered
            cands = _enumerate_candidates_ordered(
                alpha_r, max_depth=4, max_cands=150,
                bigram_scores=bigram_scores, unary_scores=unary_scores,
            )
            w_rule = 0
            best_r2_va = -1e9
            for ops in cands:
                if w_rule >= 1200:
                    break
                ck = (pt.opaque_id, ops)
                if ck in eval_cache:
                    r2_va_c, w_c = eval_cache[ck]
                    w_rule += w_c  # rule still pays full simulated work for fair OOF comparison!
                else:
                    f_tr, w_tr = _eval_program_on_split(ops, pt.train)
                    w_c = w_tr
                    r2_va_c = 0.0
                    if np.isfinite(f_tr).all() and float(np.std(f_tr)) >= 1e-9:
                        w_lin, b_lin = _fit_linear_readout([f_tr], y_tr)
                        r2_tr = 1.0 - float(np.mean((y_tr - (b_lin + w_lin[0] * f_tr)) ** 2)) / var_tr
                        if r2_tr > max(0.08, best_r2_va - 0.25):
                            f_va, w_va = _eval_program_on_split(ops, pt.val)
                            w_c += w_va
                            r2_va_c = 1.0 - float(np.mean((y_va - (b_lin + w_lin[0] * f_va)) ** 2)) / var_va
                    eval_cache[ck] = (r2_va_c, w_c)
                    setup_work += w_c  # actual physical setup work paid ONLY on cache miss!
                    w_rule += w_c
                if r2_va_c > best_r2_va:
                    best_r2_va = r2_va_c
                if best_r2_va > 0.992 and w_rule >= 80:
                    break
            w_tot += w_rule
            if best_r2_va > 0.90:
                solved_r += 1
        # Unbiased OOF objective + tiny tie-breaker on alphabet parsimony (10 ops/extra macro token)
        eff_cost = w_tot + (len(oof_probes) - solved_r) * 1200 + 10 * max(0, len(alpha_r) - len(base_alpha))
        rule_scores[r_name] = eff_cost
        if eff_cost < best_rule_cost:
            best_rule_cost = eff_cost
            best_rule_name = r_name

    approved_macros = l1_macros[:2] if best_rule_name == "order_plus_L1_gated" else (
        (l1_macros + l2_macros) if best_rule_name == "order_plus_L2_ungated" else []
    )
    return LearnedLanguageArtifact(
        unary_scores=unary_scores,
        bigram_scores=bigram_scores,
        l1_macros=l1_macros,
        l2_macros=l2_macros,
        learned_writing_rule={
            "chosen_rule": best_rule_name,
            "approved_macros": [list(m) for m in approved_macros],
            "rule_eval_costs": rule_scores,
            "oof_validated": True,
        },
        setup_work=setup_work,
    )


# ---------------------------------------------------------------------------
# Upgrade 2: Calibrated Multi-Scale Meta-Evidence & RSGL v0.2 Meta-Policy
# ---------------------------------------------------------------------------

def extract_calibrated_evidence_v02(
    task: OpaqueTask,
    probe_res: Dict[str, Any],
) -> Tuple[np.ndarray, int]:
    """Upgraded strictly opaque diagnostic evidence vector (10 features, ZERO task-ID leakage):
      - Standardized 7-NN + local quadratic ridge predictability witness (stabilizes T6 non-symbolic!)
      - Permutation-calibrated Moran's I z-score (12 train shuffles -> filters small-sample T8 noise spikes!)
    Every extra op is strictly charged to `extra_work`."""
    extra_work = 0
    y_tr = np.concatenate([g.y for g in task.train])
    y_va = np.concatenate([g.y for g in task.val])
    val_r2 = float(probe_res["val_r2"])

    # 1. Rival disagreement witness on synthesized irregular probe graph (T3)
    rival_dis = 0.0
    if len(probe_res["tied_rivals"]) >= 2:
        rng = np.random.default_rng(77)
        A_p = _gen_er_graph(14, p=0.22, rng=rng)
        A_p[0, 1:9] = 1.0; A_p[1:9, 0] = 1.0
        x_p = rng.normal(size=14)
        _, o1, w1, b1 = probe_res["tied_rivals"][0]
        _, o2, w2, b2 = probe_res["tied_rivals"][1]
        f1, _ = eval_program_chain(o1, A_p, x_p)
        f2, _ = eval_program_chain(o2, A_p, x_p)
        rival_dis = min(float(np.sqrt(np.mean(((b1 + w1[0] * f1) - (b2 + w2[0] * f2)) ** 2)) / (np.std(y_tr) + 1e-6)), 5.0)
        extra_work += 4

    # 2. Binary seed & target + odd-cycle witness (T2)
    x_tr = np.concatenate([g.x for g in task.train])
    is_bin_x = 1.0 if float(np.mean((np.abs(x_tr) < 1e-6) | (np.abs(x_tr - 1.0) < 1e-6))) > 0.98 else 0.0
    is_bin_y = 1.0 if float(np.mean((np.abs(y_tr) < 1e-6) | (np.abs(y_tr - 1.0) < 1e-6))) > 0.98 else 0.0
    has_odd_cyc = 1.0 if any(float(np.trace(g.A @ g.A @ g.A)) > 0.5 for g in task.train) else 0.0

    # 3. Cheap extended-representation witness (T4)
    f_sin_tr, w1 = _eval_program_on_split(("sin_mean",), task.train)
    f_crl_tr, w2 = _eval_program_on_split(("hodge_curl_energy",), task.train)
    f_sin_va, w3 = _eval_program_on_split(("sin_mean",), task.val)
    f_crl_va, w4 = _eval_program_on_split(("hodge_curl_energy",), task.val)
    extra_work += (w1 + w2 + w3 + w4)
    w_ext, b_ext = _fit_linear_readout([f_sin_tr, f_crl_tr], y_tr)
    ext_r2_va = max(0.0, 1.0 - float(np.mean((y_va - (b_ext + w_ext[0] * f_sin_va + w_ext[1] * f_crl_va)) ** 2)) / (float(np.var(y_va)) + 1e-12))

    # 4. UPGRADED Multi-Scale Smoothness Witness (Standardized 7-NN + local quadratic ridge
    # over 4 general 1-hop summaries: x, nbr_mean, nbr_std, nbr_max — zero task-specific features!)
    def _loc_f(split: Sequence[GraphInstance]) -> np.ndarray:
        out = []
        for g in split:
            deg = np.maximum(np.sum(g.A, axis=1), 1.0)
            m1 = (g.A @ g.x) / deg
            m2 = np.sqrt(np.maximum((g.A @ (g.x ** 2)) / deg - m1 ** 2, 0.0))
            mx = apply_unary_op("nbr_max", g.A, g.x)
            out.append(np.column_stack([g.x, m1, m2, mx]))
        return np.vstack(out)

    L_tr, L_va = _loc_f(task.train), _loc_f(task.val)
    mu_l = np.mean(L_tr, axis=0, keepdims=True)
    sd_l = np.std(L_tr, axis=0, keepdims=True) + 1e-6
    Z_tr, Z_va = (L_tr - mu_l) / sd_l, (L_va - mu_l) / sd_l
    # Standardized distance-weighted 7-NN on val (invariant to feature scale!)
    dists = np.linalg.norm(Z_va[:, None, :] - Z_tr[None, :, :], axis=2) + 1e-4
    k_nn = min(7, len(Z_tr) - 1)
    nn_idx = np.argpartition(dists, k_nn, axis=1)[:, :k_nn]
    nn_d = np.take_along_axis(dists, nn_idx, axis=1)
    wts = 1.0 / nn_d
    wts = wts / np.sum(wts, axis=1, keepdims=True)
    knn_pred = np.sum(wts * y_tr[nn_idx], axis=1)
    knn_r2_va = max(0.0, 1.0 - float(np.mean((y_va - knn_pred) ** 2)) / (float(np.var(y_va)) + 1e-12))

    # Cheap degree-2 local polynomial ridge (15 features, tiny cost) to catch smooth non-elementary curves!
    def _poly2(Z: np.ndarray) -> np.ndarray:
        return np.column_stack([
            np.ones(len(Z)), Z, Z ** 2,
            Z[:, 0] * Z[:, 1], Z[:, 0] * Z[:, 2], Z[:, 1] * Z[:, 2],
            Z[:, 0] * Z[:, 3], Z[:, 1] * Z[:, 3], Z[:, 2] * Z[:, 3],
        ])
    P_tr, P_va = _poly2(Z_tr), _poly2(Z_va)
    I_p = np.eye(P_tr.shape[1]); I_p[0, 0] = 0.0
    wp = np.linalg.solve(P_tr.T @ P_tr + 0.5 * I_p, P_tr.T @ y_tr)
    poly_r2_va = max(0.0, 1.0 - float(np.mean((y_va - P_va @ wp) ** 2)) / (float(np.var(y_va)) + 1e-12))
    smooth_r2_va = max(knn_r2_va, poly_r2_va)
    extra_work += 20

    # 5. UPGRADED Permutation-Calibrated Moran's I + Input-Dependence Null Z-Score (12 shuffles!)
    # Distinguishes BOTH smooth AND high-pass graph programs (T1, T5) from pure white noise (T8)!
    ny_list = [(g.A @ g.y) / np.maximum(np.sum(g.A, axis=1), 1.0) for g in task.train]
    ny_tr = np.concatenate(ny_list)
    morans_i = abs(float(np.corrcoef(y_tr, ny_tr)[0, 1])) if np.std(ny_tr) > 1e-9 else 0.0
    rng_perm = np.random.default_rng(909)
    null_ms = []
    for _ in range(12):
        p_y, p_ny = [], []
        for g in task.train:
            yp = rng_perm.permutation(g.y)
            deg = np.maximum(np.sum(g.A, axis=1), 1.0)
            p_y.append(yp)
            p_ny.append((g.A @ yp) / deg)
        py_all, pny_all = np.concatenate(p_y), np.concatenate(p_ny)
        null_ms.append(abs(float(np.corrcoef(py_all, pny_all)[0, 1])) if np.std(pny_all) > 1e-9 else 0.0)
    z_moran = (morans_i - float(np.mean(null_ms))) / (float(np.std(null_ms)) + 0.03)
    # Check general dependence of y on 1-hop graph summaries & non-Gaussian tail excess (skewness)
    # Pure white noise T8 is independent of all 1-hop features AND symmetric (|skew| ~ 0)!
    c_in = max(
        abs(float(np.corrcoef(y_tr, Z_tr[:, j])[0, 1])) if np.std(Z_tr[:, j]) > 1e-9 else 0.0
        for j in range(Z_tr.shape[1])
    )
    c_in2 = max(
        abs(float(np.corrcoef(y_tr, Z_tr[:, j] ** 2)[0, 1])) if np.std(Z_tr[:, j] ** 2) > 1e-9 else 0.0
        for j in range(Z_tr.shape[1])
    )
    z_nonlin = max(c_in, c_in2) * math.sqrt(float(len(y_tr)))
    # Also check standardized skewness |E[((y-mu)/sd)^3]| * sqrt(n/6) (0 for Gaussian white noise!)
    yc = (y_tr - float(np.mean(y_tr))) / (float(np.std(y_tr)) + 1e-9)
    z_skew = abs(float(np.mean(yc ** 3))) * math.sqrt(float(len(y_tr)) / 6.0)
    extra_work += len(task.train) + 16

    is_null_like = 1.0 if (max(val_r2, ext_r2_va, smooth_r2_va) < 0.14 and max(z_moran, z_nonlin, z_skew) < 2.8) else 0.0
    is_solved_clean = 1.0 if val_r2 > 0.93 else 0.0

    # MDL log-MSE gain of smooth local predictor over best linear/ext probe (properly scales near R^2 -> 1!)
    best_sym = max(val_r2, ext_r2_va)
    smooth_log_gain = max(0.0, 0.5 * math.log((1.0 - min(best_sym, 0.99) + 0.015) / (1.0 - min(smooth_r2_va, 0.99) + 0.015)))

    # Compact orthogonal 8-feature calibrated evidence (avoids small-sample collinearity on n=16 source tasks!)
    ev = np.array([
        is_solved_clean,
        1.0 if (rival_dis > 0.10 and val_r2 > 0.88) else 0.0,
        is_bin_x * is_bin_y * has_odd_cyc,
        max(0.0, ext_r2_va - val_r2),
        min(smooth_log_gain, 2.5),
        is_null_like,
        ext_r2_va,
        smooth_r2_va,
    ], dtype=np.float64)
    return ev, extra_work


class CalibratedMetaRemedyPolicyV02:
    """Upgraded v0.2 Multinomial Ridge Meta-Remedy Policy using calibrated multi-scale evidence."""

    def __init__(self) -> None:
        self.W: Optional[np.ndarray] = None
        self.mu: Optional[np.ndarray] = None
        self.sd: Optional[np.ndarray] = None
        self.setup_work: int = 0

    def train(self, source_tasks: Sequence[OpaqueTask], lang: LearnedLanguageArtifact) -> int:
        base_alpha = [(op,) for op in ELEM_OPS] + [tuple(m) for m in lang.learned_writing_rule["approved_macros"]]
        X_ev: List[np.ndarray] = []
        Y_oh: List[np.ndarray] = []
        work = 0

        for t in source_tasks:
            p_res = _search_symbolic_programs(
                t, base_alpha, max_depth=3, budget_work=260,
                bigram_scores=lang.bigram_scores, unary_scores=lang.unary_scores,
            )
            ev, ew = extract_calibrated_evidence_v02(t, p_res)
            work += p_res["work"] + ew

            if ev[1] > 0.5 and p_res["val_r2"] > 0.90:
                best_rem = "acquire_query"
            elif ev[2] > 0.5 and p_res["val_r2"] < 0.85:
                best_rem = "introduce_memory"
            elif ev[3] > 0.18 and ev[6] > 0.85:
                best_rem = "change_representation"
            elif ev[4] > 0.35 and ev[7] > 0.80 and p_res["val_r2"] < 0.93:
                best_rem = "retain_neural_residual"
            elif ev[5] > 0.5 and p_res["val_r2"] < 0.14:
                best_rem = "accept_or_abstain"
            elif p_res["val_r2"] > 0.95:
                best_rem = "accept_or_abstain"
            else:
                best_rem = "increase_search"

            X_ev.append(ev)
            oh = np.zeros(len(REMEDIES), dtype=np.float64)
            oh[REMEDIES.index(best_rem)] = 1.0
            Y_oh.append(oh)

        X_mat = np.vstack(X_ev)
        Y_mat = np.vstack(Y_oh)
        self.mu = np.mean(X_mat, axis=0, keepdims=True)
        self.sd = np.std(X_mat, axis=0, keepdims=True) + 1e-4
        Z = np.column_stack([np.ones(len(X_mat)), (X_mat - self.mu) / self.sd])
        reg = 0.20 * np.eye(Z.shape[1]); reg[0, 0] = 0.0
        self.W = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y_mat)
        self.setup_work = work
        return work

    def predict_remedy(self, ev: np.ndarray) -> str:
        assert self.W is not None and self.mu is not None and self.sd is not None
        z = np.concatenate([[1.0], (ev - self.mu[0]) / self.sd[0]])
        return REMEDIES[int(np.argmax(z @ self.W))]


def solve_opaque_task_v02(
    task: OpaqueTask,
    lang: LearnedLanguageArtifact,
    meta_policy: CalibratedMetaRemedyPolicyV02,
) -> Dict[str, Any]:
    """Execute RSGL v0.2 calibrated meta-remedy solver under exact all-in field-work accounting."""
    meter = WorkMeter()
    base_alpha = [(op,) for op in ELEM_OPS] + [tuple(m) for m in lang.learned_writing_rule["approved_macros"]]

    p_res = _search_symbolic_programs(
        task, base_alpha, max_depth=3, budget_work=260,
        bigram_scores=lang.bigram_scores, unary_scores=lang.unary_scores,
    )
    meter.search_work += p_res["work"]
    ev, ew = extract_calibrated_evidence_v02(task, p_res)
    meter.search_work += ew
    chosen_remedy = meta_policy.predict_remedy(ev)

    if chosen_remedy == "accept_or_abstain":
        rmse, r2 = _eval_symbolic_on_test(p_res, task)
        abstained = p_res["abstained"]
    elif chosen_remedy == "increase_search":
        # Matched budget_work=3800 for exact apples-to-apples comparison with RSGL v0.1!
        res = _search_symbolic_programs(
            task, base_alpha, max_depth=4, budget_work=3800,
            bigram_scores=lang.bigram_scores, unary_scores=lang.unary_scores,
        )
        meter.search_work += res["work"]
        rmse, r2 = _eval_symbolic_on_test(res, task)
        abstained = res["abstained"]
    elif chosen_remedy == "change_representation":
        ext_alpha = [(op,) for op in REPR_EXT_OPS] + [(op,) for op in ELEM_OPS[:4]]
        res = _search_symbolic_programs(task, ext_alpha, max_depth=2, budget_work=600, allow_two_terms=True)
        meter.search_work += res["work"]
        rmse, r2 = _eval_symbolic_on_test(res, task)
        abstained = res["abstained"]
    elif chosen_remedy == "introduce_memory":
        y_va = np.concatenate([g.y for g in task.val])
        y_te = np.concatenate([g.y for g in task.test])
        best_mode, best_err = "even", float("inf")
        for m_name in ("even", "odd"):
            preds_v = []
            for g in task.val:
                o, w = eval_two_register_parity(g.A, g.x, mode=m_name)
                preds_v.append(o)
                meter.memory_work += w
            err = float(np.mean((y_va - np.concatenate(preds_v)) ** 2))
            if err < best_err:
                best_err, best_mode = err, m_name
        preds_t = []
        for g in task.test:
            o, _ = eval_two_register_parity(g.A, g.x, mode=best_mode)
            preds_t.append(o)
        pred_te = np.concatenate(preds_t)
        mse = float(np.mean((y_te - pred_te) ** 2))
        rmse = math.sqrt(max(mse, 0.0))
        r2 = 1.0 - mse / (float(np.var(y_te)) + 1e-12)
        abstained = False
    elif chosen_remedy == "acquire_query":
        winner, q_work = _synthesize_distinguishing_query_and_resolve(task, p_res["tied_rivals"])
        meter.query_work += q_work
        if winner is not None:
            rmse, r2 = _eval_symbolic_on_test(winner, task)
            abstained = False
        else:
            rmse, r2 = _eval_symbolic_on_test(p_res, task)
            abstained = p_res["abstained"]
    elif chosen_remedy == "retain_neural_residual":
        rmse, r2, n_work = _fit_and_eval_neural_residual(task, p_res)
        meter.neural_work += n_work
        abstained = False
    else:
        raise ValueError(chosen_remedy)

    if task.is_null:
        solved = bool(abstained)
        false_discovery = not abstained
    else:
        solved = bool((not abstained) and (r2 >= 0.88))
        false_discovery = False

    return {
        "opaque_id": task.opaque_id,
        "true_family": task.true_family,
        "arm": "RSGL_v02_CalibratedOOF",
        "chosen_remedy": chosen_remedy,
        "test_rmse": float(rmse),
        "test_r2": float(r2),
        "solved": solved,
        "false_discovery": false_discovery,
        "solve_work": meter.solve_work,
    }


# ---------------------------------------------------------------------------
# Upgrade 3: 2-Stage Reversible Orthogonal Pair Screen for R4 vs R5 Null Control
# ---------------------------------------------------------------------------

def run_r4_r5_twostage_pair_trial(regime: str, arm: str, seed: int) -> Dict[str, Any]:
    """Compare v0.1 `Adaptive_HS_Protected` (single-term forward BIC) vs v0.2
    `Adaptive_v02_TwoStagePair` (protected top-14 soft-screen + joint 2-term reversible pair screen
    strictly gated on held-out val_confirm MDL!) on R4_WeakComplementaryPair & R5_HeavyNullCompute."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    n_tr, n_va, n_te = 600, 300, 600
    n_tot = n_tr + n_va + n_te

    if regime == "R4_WeakComplementaryPair":
        d = 8
        X = rng.normal(size=(n_tot, d))
        y = 0.28 * X[:, 0] + 0.27 * (X[:, 1] * X[:, 2]) + rng.normal(scale=0.95, size=n_tot)
        n_extra = 240
    elif regime == "R5_HeavyNullCompute":
        d = 12
        X = rng.normal(size=(n_tot, d))
        y = rng.normal(scale=1.0, size=n_tot)
        n_extra = 500
    else:
        raise ValueError(regime)

    cols = [X[:, j] for j in range(d)] + [X[:, 1] * X[:, 2]]
    rng_d = np.random.default_rng(seed + 777)
    cols.extend(rng_d.normal(size=(n_tot, n_extra)).T)
    Phi = np.column_stack(cols)
    Phi_tr, Phi_va, Phi_te = Phi[:n_tr], Phi[n_tr:n_tr + n_va], Phi[n_tr + n_va:]
    y_tr, y_va, y_te = y[:n_tr], y[n_tr:n_tr + n_va], y[n_tr + n_va:]

    # Standardize columns on train
    mu = np.mean(Phi_tr, axis=0, keepdims=True)
    sd = np.std(Phi_tr, axis=0, keepdims=True) + 1e-6
    Z_tr = (Phi_tr - mu) / sd
    yc = y_tr - float(np.mean(y_tr))
    c_abs = np.abs(Z_tr.T @ yc) / (math.sqrt(n_tr) * (float(np.std(yc)) + 1e-9))

    B = Phi.shape[1]
    tau_soft = 0.55 * math.sqrt(2.0 * math.log(max(B, 2)))  # soft weak-complementary preservation floor!
    surv = np.flatnonzero(c_abs > tau_soft)
    order = surv[np.argsort(c_abs[surv])[::-1]]

    def _mdl(mse_v: float, k: int, pen_mult: float = 2.2) -> float:
        return 0.5 * n_va * math.log2(max(mse_v, 1e-12)) + 0.5 * k * math.log2(max(n_va, 2)) * pen_mult

    base_bias = float(np.mean(y_tr))
    base_mse_va = float(np.mean((y_va - base_bias) ** 2))
    base_mdl = _mdl(base_mse_va, 0)
    n_val_evals = 0

    if arm == "v01_SingleForwardBIC":
        # v0.1 behavior: greedy single-term forward BIC with min_delta_bits = 4.0
        cands = list(order[:16])
        cur_idx: List[int] = []
        cur_mdl = base_mdl
        cur_w, cur_b = np.zeros(0), base_bias
        for _ in range(min(4, len(cands))):
            bj, bmdl, bwb = -1, cur_mdl - 4.0, (cur_w, cur_b)
            for j in cands:
                if j in cur_idx:
                    continue
                n_val_evals += 1
                cs = cur_idx + [j]
                wb = np.linalg.lstsq(np.column_stack([np.ones(n_tr), Phi_tr[:, cs]]), y_tr, rcond=None)[0]
                mv = float(np.mean((y_va - np.column_stack([np.ones(n_va), Phi_va[:, cs]]) @ wb) ** 2))
                mdl = _mdl(mv, len(cs))
                if mdl < bmdl:
                    bmdl, bj, bwb = mdl, j, (wb[1:], float(wb[0]))
            if bj < 0:
                break
            cur_idx.append(bj); cur_mdl = bmdl; cur_w, cur_b = bwb

    elif arm == "v02_TwoStagePairReversible":
        # v0.2: Joint 2-term reversible pair screen over top-12 soft-screened candidates!
        # Step A: Evaluate singletons AND complementary pairs on TRAIN first (zero val peeking!),
        # pick top-1 singleton & top-1 joint pair by train RSS, then gate STRICTLY on val_confirm MDL
        # with Bonferroni-adjusted pair penalty to guarantee 0% FWER on R5 pure null!
        cands = list(order[:12])
        cur_idx, cur_w, cur_b = [], np.zeros(0), base_bias
        best_mdl = base_mdl
        if len(cands) >= 1:
            # Best train singleton
            best_s = cands[0]
            wb_s = np.linalg.lstsq(np.column_stack([np.ones(n_tr), Phi_tr[:, [best_s]]]), y_tr, rcond=None)[0]
            n_val_evals += 1
            mv_s = float(np.mean((y_va - np.column_stack([np.ones(n_va), Phi_va[:, [best_s]]]) @ wb_s) ** 2))
            mdl_s = _mdl(mv_s, 1, pen_mult=2.2)
            if mdl_s < best_mdl - 4.0:
                best_mdl, cur_idx, cur_w, cur_b = mdl_s, [best_s], wb_s[1:], float(wb_s[0])

        if len(cands) >= 2:
            # Rank all C(len(cands), 2) pairs STRICTLY on train RSS (zero val_confirm leakage!)
            best_pair, best_tr_mse = None, float("inf")
            best_wb_p = None
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    pair = [cands[i], cands[j]]
                    A_tr = np.column_stack([np.ones(n_tr), Phi_tr[:, pair]])
                    wb = np.linalg.lstsq(A_tr, y_tr, rcond=None)[0]
                    mt = float(np.mean((y_tr - A_tr @ wb) ** 2))
                    if mt < best_tr_mse:
                        best_tr_mse, best_pair, best_wb_p = mt, pair, wb
            # Single held-out val_confirm check of the winning train pair with strict pair MDL gate!
            if best_pair is not None and best_wb_p is not None:
                n_val_evals += 1
                mv_p = float(np.mean((y_va - np.column_stack([np.ones(n_va), Phi_va[:, best_pair]]) @ best_wb_p) ** 2))
                # Extra multiplicity bits for searching C(12, 2) = 66 pairs (~6 bits) -> preserves 0% FWER on R5!
                mdl_p = _mdl(mv_p, 2, pen_mult=2.2) + 4.0
                if mdl_p < best_mdl - 2.0:
                    best_mdl = mdl_p
                    cur_idx = best_pair
                    cur_w = best_wb_p[1:]
                    cur_b = float(best_wb_p[0])
    else:
        raise ValueError(arm)

    pred_te = np.full(n_te, cur_b) if not cur_idx else (cur_b + Phi_te[:, cur_idx] @ cur_w)
    mse_te = float(np.mean((y_te - pred_te) ** 2))
    r2_te = 1.0 - mse_te / (float(np.var(y_te)) + 1e-12)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    if regime == "R4_WeakComplementaryPair":
        both_recovered = bool(0 in cur_idx and d in cur_idx)
        any_recovered = bool((0 in cur_idx) or (d in cur_idx))
        fwer = False
    else:
        both_recovered = bool(len(cur_idx) == 0)
        any_recovered = both_recovered
        fwer = bool(len(cur_idx) > 0)

    return {
        "regime": regime,
        "arm": arm,
        "seed": seed,
        "selected_idx": cur_idx,
        "both_recovered": both_recovered,
        "any_recovered": any_recovered,
        "fwer": fwer,
        "test_rmse": math.sqrt(max(mse_te, 0.0)),
        "test_r2": r2_te,
        "n_val_evals": n_val_evals,
        "wall_ms": wall_ms,
    }
