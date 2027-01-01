"""H-ASA Self-Abstracting Graph Language & Search Strategy Learner (`hasa_lang_learner.py`).

Learns BOTH:
  1. **The Language (`LanguageLearner`)**: Recursively promotes repeated computational subgraphs
     across preserved alternative solutions into first-class reusable `GraphPrimitive`s
     (Level 0 -> Level 1 -> Level 2 -> Level 3...) via cross-task Two-Part MDL compression,
     with strict reversibility (`demote`, `inline_expand`, `rollback`).
  2. **How to Program in It (`SearchPolicyLearner`)**: Learns a conditional op-selection policy
     `pi(op | task_context)` mapping graph/residual diagnostic features (multi-hop correlation
     decay, homophily, binary-mask presence, pointwise nonlinearity) to primitive priorities.
  3. **GPU-Parallel Trial-and-Error Solver (`HASAGraphProgramSolver`)**: Evaluates `B` candidate
     subroutines in parallel on CUDA (RTX 3060), strips sampling noise + parallel-search
     multiplicity via **Exact Graph Hypersphere Subtraction**, confirms strictly on untouched
     `val_confirm` under anytime telescoping Kraft-MDL, and preserves **Top-K competing
     alternative solutions** per problem!
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from san.fhs.operators import (
    compute_replica_gradients,
    fhs_gradient_cross_covariance,
    fhs_hessian_cross_covariance,
)
from san.fhs.noise_primitives import (
    HeteroscedasticVarianceModel,
    NoiseCharacterDiagnosis,
    diagnose_noise_character,
    make_fixed_noise_diagnosis,
    proper_nll_with_primitive,
)

from graph_lang import (
    BASE_OPS,
    GraphNode,
    GraphPrimitive,
    GraphProgram,
    LanguageLibrary,
    build_apply_op,
    extract_candidate_subgraphs,
    is_algebraically_redundant,
    make_arg_program,
    prune_dead_nodes,
    rewrite_program_with_primitive,
)
from gpu_executor import (
    GraphDatasetSplit,
    eval_programs_batched_gpu,
    fit_leashed_step_programs_gpu,
    hypersphere_score_batch_gpu,
)
from tasks import GraphTaskBundle


def _gaussian_nll_bits(y: np.ndarray, mu: np.ndarray) -> float:
    mse = max(float(np.mean((y - mu) ** 2)), 1e-12)
    return float(0.5 * len(y) * math.log2(2.0 * math.pi * math.e * mse))


def _kraft_bits(n_candidates: int, step_idx: int, alpha: float = 0.05) -> float:
    m = max(1, int(n_candidates))
    t = max(1, int(step_idx))
    return float(math.log2(m * t * (t + 1) / max(alpha, 1e-9)))


# ==============================================================================
# 1. Domain-Independent Graph-Task Diagnostic Context `psi(A, X, y)`
# ==============================================================================
def extract_task_context(split: GraphDatasetSplit) -> np.ndarray:
    """Extract a 10-dim scale-free diagnostic vector strictly from `(A_tr, X_tr, y_tr)`.

    Captures:
      0: binary_ch0_flag       (1 if x0 is sparse binary seed, e.g., Go / reachability)
      1: binary_mask_ch2_flag  (1 if x2 is binary mask)
      2: y_edge_homophily      (corr(y, A_norm y) — high for smooth diffusion/reach, low/neg for contrast)
      3: corr(y, x0)
      4: corr(y, x1)
      5: corr(y, A_norm x0)    (1-hop graph correlation)
      6: corr(y, A_norm^2 x0)  (2-hop graph correlation)
      7: corr(y, A_norm^4 x0)  (4-hop deep reach correlation)
      8: pointwise_quad_r2     (corr(y, x0^2) + corr(y, x0*x1) — high for non-recursive pointwise laws!)
      9: mask_y_alignment      (corr(y, x2) — high for masked propagation!)
    """
    with torch.no_grad():
        A_n = split.A_norm
        x0 = split.X[:, 0, :]
        x1 = split.X[:, 1, :]
        x2 = split.X[:, 2, :]
        y = split.y

        def _corr(a: torch.Tensor, b: torch.Tensor) -> float:
            af = a.reshape(-1) - a.mean()
            bf = b.reshape(-1) - b.mean()
            d = torch.linalg.norm(af) * torch.linalg.norm(bf)
            if float(d.item()) < 1e-8:
                return 0.0
            return float(torch.clamp(torch.dot(af, bf) / d, -1.0, 1.0).item())

        u0_uniq = torch.unique(torch.round(x0 * 100.0) / 100.0)
        bin_ch0 = 1.0 if (u0_uniq.numel() <= 2 and float(x0.min()) >= -0.01 and float(x0.max()) <= 1.01) else 0.0
        u2_uniq = torch.unique(torch.round(x2 * 100.0) / 100.0)
        bin_ch2 = 1.0 if (u2_uniq.numel() <= 2 and float(x2.min()) >= -0.01 and float(x2.max()) <= 1.01) else 0.0

        ay = torch.einsum("gnm,gm->gn", A_n, y)
        h1 = torch.einsum("gnm,gm->gn", A_n, x0)
        h2 = torch.einsum("gnm,gm->gn", A_n, h1)
        h3 = torch.einsum("gnm,gm->gn", A_n, h2)
        h4 = torch.einsum("gnm,gm->gn", A_n, h3)

        pw_quad = max(abs(_corr(y, x0 * x0)), abs(_corr(y, x0 * x1)), abs(_corr(y, torch.abs(x1))))
        vec = np.array([
            bin_ch0,
            bin_ch2,
            _corr(y, ay),
            abs(_corr(y, x0)),
            abs(_corr(y, x1)),
            abs(_corr(y, h1)),
            abs(_corr(y, h2)),
            abs(_corr(y, h4)),
            pw_quad,
            abs(_corr(y, x2)),
        ], dtype=np.float64)
    return vec


# ==============================================================================
# 2. Learned Conditional Search Policy `pi(op | psi)`
# ==============================================================================
class SearchPolicyLearner:
    """Learns how to program in the current language by mapping task diagnostic contexts
    `psi` to sampling probabilities over ops (both Level-0 base ops and promoted primitives!)."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        # Experience records: (context_vec, op_counts_dict)
        self.experiences: List[Tuple[np.ndarray, Dict[str, float]]] = []

    def clone(self) -> "SearchPolicyLearner":
        p = SearchPolicyLearner(enabled=self.enabled)
        p.experiences = copy.deepcopy(self.experiences)
        return p

    def record_solution(self, context: np.ndarray, programs: Sequence[GraphProgram], lib: LanguageLibrary) -> None:
        if not self.enabled or not programs:
            return
        counts: Dict[str, float] = {}
        for prog in programs:
            for nd in prog.nodes:
                if nd.op != "ARG":
                    counts[nd.op] = counts.get(nd.op, 0.0) + (2.0 if nd.op in lib.primitives else 1.0)
        if counts:
            self.experiences.append((np.asarray(context, dtype=np.float64).copy(), counts))

    def op_weights(self, context: np.ndarray, lib: LanguageLibrary) -> Dict[str, float]:
        """Return positive sampling weights for every op in `lib.all_op_names()`."""
        all_ops = lib.all_op_names()
        # Base uniform prior (slight boost for higher-level promoted primitives only when policy is enabled)
        weights = {op: 1.0 for op in all_ops}
        if not self.enabled:
            return weights

        ctx = np.asarray(context, dtype=np.float64)
        # General structural inductive bias from context (strictly domain-independent):
        # If strong pointwise quadratic/product signal AND low edge homophily -> favor pointwise ops!
        is_pointwise_like = (ctx[8] > 0.35 and ctx[2] < 0.15 and ctx[5] < 0.20)
        is_binary_reach = (ctx[0] > 0.5 and ctx[1] > 0.5)

        for op in all_ops:
            if is_pointwise_like and lib.op_uses_graph(op):
                weights[op] *= 0.25
            elif is_pointwise_like and not lib.op_uses_graph(op):
                weights[op] *= 2.5
            if is_binary_reach and op in ("MASK", "STEP", "NBR_SUM", "ADD"):
                weights[op] *= 2.2

        # Nearest-context kernel transfer from past solved experiences!
        if self.experiences:
            for exp_ctx, exp_counts in self.experiences:
                dist2 = float(np.sum((ctx - exp_ctx) ** 2))
                sim = math.exp(-1.8 * dist2)
                for op, cnt in exp_counts.items():
                    if op in weights:
                        weights[op] += 3.5 * sim * min(cnt, 4.0)

        # Promote-level priority: higher-level primitives matching context similarity get extra boost
        for pname, prim in lib.primitives.items():
            if not is_pointwise_like:
                weights[pname] *= (1.3 + 0.5 * prim.level)
        return weights


# ==============================================================================
# 3. Multi-Term Graph Model & Preserved Alternative Solutions
# ==============================================================================
@dataclass
class SolvedGraphModel:
    """Linear readout on a leash over `K` confirmed `GraphProgram` terms."""

    terms: List[GraphProgram]
    col_mean: np.ndarray
    col_std: np.ndarray
    weights: np.ndarray
    bias: float
    confirm_rmse: float
    confirm_r2: float
    confirm_mdl_bits: float
    code_bits: float
    n_candidates_tested: int

    def predict_on_split(self, split: GraphDatasetSplit, lib: LanguageLibrary) -> np.ndarray:
        n_tot = split.n_graphs * split.n_nodes
        if not self.terms or len(self.weights) == 0:
            return np.full(n_tot, float(self.bias), dtype=np.float64)
        Phi = eval_programs_batched_gpu(self.terms, split, lib).reshape(len(self.terms), -1).detach().cpu().numpy().T
        Z = (Phi - self.col_mean[None, :]) / self.col_std[None, :]
        return float(self.bias) + Z @ self.weights


@dataclass
class TaskSolveResult:
    task_name: str
    best_model: SolvedGraphModel
    alternatives: List[SolvedGraphModel]   # Preserved structurally distinct competing solutions!
    test_rmse: float
    test_r2: float
    test_cat_rate: float
    program_code_bits: float
    max_primitive_level_used: int
    used_promoted_primitives: List[str]
    n_gpu_candidates_evaluated: int
    hypersphere_zeroed_frac: float
    wall_seconds: float
    context_vec: np.ndarray

    def to_summary_dict(self) -> Dict[str, Any]:
        return {
            "task": self.task_name,
            "test_rmse": round(float(self.test_rmse), 4),
            "test_r2": round(float(self.test_r2), 4),
            "test_cat_pct": round(100.0 * float(self.test_cat_rate), 2),
            "confirm_rmse": round(float(self.best_model.confirm_rmse), 4),
            "confirm_mdl_bits": round(float(self.best_model.confirm_mdl_bits), 2),
            "program_code_bits": round(float(self.program_code_bits), 2),
            "n_terms": len(self.best_model.terms),
            "terms_expr": [t.to_expr() for t in self.best_model.terms],
            "n_alternatives": len(self.alternatives),
            "max_primitive_level_used": int(self.max_primitive_level_used),
            "used_promoted_primitives": list(self.used_promoted_primitives),
            "n_gpu_candidates_evaluated": int(self.n_gpu_candidates_evaluated),
            "hypersphere_zeroed_frac": round(float(self.hypersphere_zeroed_frac), 4),
            "wall_seconds": round(float(self.wall_seconds), 4),
        }


# ==============================================================================
# 4. GPU-Parallel Candidate Subroutine Generator & Solver
# ==============================================================================
class HASAGraphProgramSolver:
    """Solves a graph task via GPU-parallel trial-and-error of `B` candidate subroutines,
    Exact Graph Hypersphere Subtraction, untouched `val_confirm` Kraft-MDL gating, and
    preservation of Top-K competing alternative solutions."""

    def __init__(
        self,
        *,
        device: torch.device,
        candidates_per_round: int = 256,
        max_rounds: int = 3,
        max_terms: int = 4,
        enable_hypersphere: bool = True,
        sphere_gamma: float = 1.6,
        kraft_alpha: float = 0.05,
        ridge_alpha: float = 1e-2,
        max_alternatives: int = 4,
        enable_reversible_fallback: bool = False,
        enable_fhs_hessian_pioneer: bool = False,
        enable_adaptive_noise: bool = False,
        enable_leashed_params: bool = False,
        seed: int = 42,
    ) -> None:
        self.device = device
        self.candidates_per_round = int(candidates_per_round)
        self.max_rounds = int(max_rounds)
        self.max_terms = int(max_terms)
        self.enable_hypersphere = bool(enable_hypersphere)
        self.sphere_gamma = float(sphere_gamma)
        self.kraft_alpha = float(kraft_alpha)
        self.ridge_alpha = float(ridge_alpha)
        self.max_alternatives = int(max_alternatives)
        self.enable_reversible_fallback = bool(enable_reversible_fallback)
        self.enable_fhs_hessian_pioneer = bool(enable_fhs_hessian_pioneer)
        self.enable_adaptive_noise = bool(enable_adaptive_noise)
        self.enable_leashed_params = bool(enable_leashed_params)
        self.seed = int(seed)
        self.last_solve_meta: Dict[str, Any] = {}

    @staticmethod
    def _node_features_np(sp: GraphDatasetSplit) -> np.ndarray:
        """Flatten node feature matrix `(N_g, C, V) -> (N_g * V, C)` for noise-variance modeling."""
        return sp.X.permute(0, 2, 1).reshape(-1, sp.n_channels).detach().cpu().numpy().astype(np.float64)

    def _diagnose_graph_noise(
        self,
        sp_tr: GraphDatasetSplit,
        seed: int,
    ) -> NoiseCharacterDiagnosis:
        """Leak-free out-of-graph-split random-noise diagnosis strictly on `sp_tr`.

        Fits two fast Huber 1-hop node critics on disjoint graph halves, evaluates OOF
        residuals, and dispatches `student_t_robust`, `heteroscedastic_precision`,
        `compound_hetero_t`, or `gaussian_l2` (avoiding spurious `correlated_field` triggers
        from unmodeled multi-hop graph structure).
        """
        n_g, n_ch, v = sp_tr.X.shape
        if n_g < 4:
            return make_fixed_noise_diagnosis("gaussian_l2")
        with torch.no_grad():
            h1 = torch.einsum("gnm,gcm->gcn", sp_tr.A_norm, sp_tr.X)
            F_all = torch.cat([sp_tr.X, h1], dim=1).permute(0, 2, 1).reshape(n_g, v, 2 * n_ch).detach().cpu().numpy().astype(np.float64)
        X_node = self._node_features_np(sp_tr)
        y_g = sp_tr.y.detach().cpu().numpy().astype(np.float64)  # (N_g, V)
        half = n_g // 2

        def _fit_tiny_huber(Xf: np.ndarray, yf: np.ndarray, s_seed: int) -> torch.nn.Module:
            torch.manual_seed(s_seed)
            mod = torch.nn.Sequential(
                torch.nn.Linear(Xf.shape[1], 32),
                torch.nn.GELU(),
                torch.nn.Linear(32, 1),
            )
            xt = torch.as_tensor(Xf, dtype=torch.float32)
            yt = torch.as_tensor(yf, dtype=torch.float32)
            mad = max(1.4826 * float(np.median(np.abs(yf - float(np.median(yf))))), 0.25)
            opt = torch.optim.AdamW(mod.parameters(), lr=1.2e-2, weight_decay=3e-3)
            for _ in range(70):
                opt.zero_grad()
                loss = torch.nn.functional.huber_loss(mod(xt).squeeze(-1), yt, delta=1.4 * mad)
                loss.backward()
                opt.step()
            mod.eval()
            return mod

        Fa = F_all[:half].reshape(-1, 2 * n_ch)
        ya = y_g[:half].reshape(-1)
        Fb = F_all[half:].reshape(-1, 2 * n_ch)
        yb = y_g[half:].reshape(-1)
        ma = _fit_tiny_huber(Fa, ya, 9100 + seed)
        mb = _fit_tiny_huber(Fb, yb, 9101 + seed)
        with torch.no_grad():
            pa = mb(torch.as_tensor(Fa, dtype=torch.float32)).squeeze(-1).numpy()
            pb = ma(torch.as_tensor(Fb, dtype=torch.float32)).squeeze(-1).numpy()
        r_oof = np.concatenate([ya - pa, yb - pb])
        return self._classify_graph_residual_noise(X_node, r_oof)

    @staticmethod
    def _classify_graph_residual_noise(
        X_node: np.ndarray,
        resid: np.ndarray,
    ) -> NoiseCharacterDiagnosis:
        """Classify random-noise character from graph-node residuals strictly on sp_tr.

        Distinguishes heteroscedastic variance (r2_logvar >= 0.14) and genuine extreme
        impulsive spikes (|r - med| > 7.5 * MAD >= 2% or kurtosis >= 20) from unmodeled
        sparse multi-hop graph signals whose active nodes sit around 3-6 * MAD.
        """
        rc = resid - float(np.mean(resid))
        var_mod = HeteroscedasticVarianceModel(ridge=25.0).fit(X_node, rc ** 2)
        med = float(np.median(resid))
        mad = max(1.4826 * float(np.median(np.abs(resid - med))), 1e-8)
        out_ext = float(np.mean(np.abs(resid - med) > 7.5 * mad))
        kurt = float(np.mean(rc ** 4)) / max(float(np.mean(rc ** 2)) ** 2, 1e-12) - 3.0

        if var_mod.r2_logvar >= 0.14:
            z_w = rc / np.maximum(np.sqrt(var_mod.predict_var(X_node)), 1e-4)
            med_z = float(np.median(z_w))
            mad_z = max(1.4826 * float(np.median(np.abs(z_w - med_z))), 1e-8)
            out_z = float(np.mean(np.abs(z_w - med_z) > 7.0 * mad_z))
            kurt_z = float(np.mean(z_w ** 4)) / max(float(np.mean(z_w ** 2)) ** 2, 1e-12) - 3.0
            if out_z >= 0.025 or kurt_z >= 18.0:
                return make_fixed_noise_diagnosis("compound_hetero_t", X_disc=X_node, residuals_disc=resid, nu=2.5)
            return make_fixed_noise_diagnosis("heteroscedastic_precision", X_disc=X_node, residuals_disc=resid)
        if out_ext >= 0.025 or kurt >= 20.0:
            return make_fixed_noise_diagnosis("student_t_robust", nu=2.5)
        return make_fixed_noise_diagnosis("gaussian_l2")

    def _propose_fhs_hessian_cross_pairs(
        self,
        lib: LanguageLibrary,
        sp_tr: GraphDatasetSplit,
        target_tr_np: np.ndarray,
        cache_tr: Dict[str, torch.Tensor],
        arity: int,
        noise_diag: Optional[NoiseCharacterDiagnosis],
        seed: int,
    ) -> List[GraphProgram]:
        """Exact Graph-Level Split-Half Cross-Replica FHS Bilinear Pioneer (breaks SGL Wall 1).

        Splits `sp_tr` strictly by disjoint graph halves (Half A vs Half B; zero intra-graph
        leakage), evaluates every unordered pair `MUL(P_i, P_j)` of promoted-primitive
        applications, and computes the exact 2-replica FHS cross-product of per-graph
        standardized covariances `T_FHS(i, j) = t_A(i, j) * t_B(i, j)` alongside the
        cross-replica correlation product `S2(i, j) = c_A(i, j) * c_B(i, j)`.

        Because graphs are i.i.d. across halves, `T_FHS` respects intra-graph spatial
        correlation (F08/F35), rejects pure-noise nulls (`U5_pure_noise_null`, `U5_Outlier_Null`)
        with 0 proposals, and deterministically surfaces zero-marginal dark-valley products
        (`U3`: `REACH_2 * LAPLACIAN`) in milliseconds!
        """
        if not lib.primitives or sp_tr.X.shape[0] < 6:
            return []
        base_args = [make_arg_program(c, arity=arity) for c in range(arity)]
        prim_progs: List[GraphProgram] = []
        seen_k: set = set()
        for pname in sorted(lib.primitives.keys()):
            pa = lib.op_arity(pname)
            cand_list = (
                [build_apply_op(pname, [u], arity=arity) for u in base_args]
                if pa == 1
                else [build_apply_op(pname, [u, v], arity=arity) for u in base_args for v in base_args]
            )
            for cp in cand_list:
                cp = prune_dead_nodes(cp)
                kl = lib.canonical_level0_key(cp)
                if kl not in seen_k:
                    seen_k.add(kl)
                    prim_progs.append(cp)
        if len(prim_progs) < 2:
            return []

        n_g, _, v = sp_tr.X.shape
        Phi_raw = (
            eval_programs_batched_gpu(prim_progs, sp_tr, lib, op_cache=cache_tr)
            .reshape(len(prim_progs), n_g * v)
            .detach()
            .cpu()
            .numpy()
            .T.astype(np.float64)
        )
        stds = np.std(Phi_raw, axis=0)
        keep_idx = [i for i, s in enumerate(stds) if s > 1e-5]
        if len(keep_idx) < 2:
            return []
        # Cap at 64 promoted primitive applications if a future library grows huge
        if len(keep_idx) > 64:
            keep_idx = sorted(keep_idx, key=lambda i: stds[i], reverse=True)[:64]
        prim_progs = [prim_progs[i] for i in keep_idx]
        Phi = Phi_raw[:, keep_idx]
        K = Phi.shape[1]

        # Noise-matched target preparation strictly on sp_tr (robust winsorization + precision weights)
        y_use = target_tr_np.astype(np.float64).copy()
        prim_name = noise_diag.chosen_primitive if noise_diag is not None else "gaussian_l2"
        if prim_name in ("student_t_robust", "compound_hetero_t"):
            med_y = float(np.median(y_use))
            mad_y = max(1.4826 * float(np.median(np.abs(y_use - med_y))), 1e-4)
            y_use = np.clip(y_use, med_y - 5.0 * mad_y, med_y + 5.0 * mad_y)

        w_node = np.ones(n_g * v, dtype=np.float64)
        if prim_name in ("heteroscedastic_precision", "compound_hetero_t") and noise_diag is not None and noise_diag.variance_model is not None:
            w_node = noise_diag.variance_model.precision_weights(self._node_features_np(sp_tr))
            w_node = w_node / max(float(np.mean(w_node)), 1e-12)

        idx_i, idx_j = np.triu_indices(K, k=1)
        M = len(idx_i)
        if M == 0:
            return []

        g_half = n_g // 2
        Phi_g = Phi.reshape(n_g, v, K)
        y_g = y_use.reshape(n_g, v)
        w_g = w_node.reshape(n_g, v)

        def _half_stats(P_sub: np.ndarray, y_sub: np.ndarray, w_sub: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            """Compute pooled correlation c(m) and graph-level i.i.d. t-statistic t(m) for all M pairs."""
            G_sub = P_sub.shape[0]
            # Exact MUL(P_i, P_j) outputs: shape (G_sub, v, M)
            Prod = P_sub[:, :, idx_i] * P_sub[:, :, idx_j]
            # Pooled weighted correlation across all nodes in this half
            w_flat = w_sub.reshape(-1)
            w_sum = max(float(np.sum(w_flat)), 1e-12)
            y_flat = y_sub.reshape(-1)
            y_bar = float(np.sum(w_flat * y_flat) / w_sum)
            yc = y_flat - y_bar
            y_norm = math.sqrt(max(float(np.sum(w_flat * yc * yc)), 1e-12))

            P_flat = Prod.reshape(-1, M)
            p_bar = (w_flat @ P_flat) / w_sum
            Pc = P_flat - p_bar[None, :]
            p_norm = np.sqrt(np.maximum(w_flat @ (Pc * Pc), 1e-12))
            corr = ((w_flat * yc) @ Pc) / (y_norm * p_norm)

            # Per-graph i.i.d. covariance samples u[g, m] (strictly independent across graphs!)
            yc_g = (y_sub - y_bar) * w_sub
            Pc_g = Prod - p_bar[None, None, :]
            u_gm = np.mean(Pc_g * yc_g[:, :, None], axis=1)  # (G_sub, M)
            u_mean = np.mean(u_gm, axis=0)
            u_sd = np.maximum(np.std(u_gm, axis=0, ddof=1), 1e-12)
            t_stat = math.sqrt(float(G_sub)) * u_mean / u_sd
            return corr, t_stat

        c_a, t_a = _half_stats(Phi_g[:g_half], y_g[:g_half], w_g[:g_half])
        c_b, t_b = _half_stats(Phi_g[g_half:], y_g[g_half:], w_g[g_half:])

        # Exact 2-replica FHS cross-products: positive iff BOTH disjoint graph halves agree in sign!
        s2_corr = c_a * c_b
        t_fhs = t_a * t_b
        # FWER-calibrated graph-level threshold across all M pairs (2-replica product of independent t's)
        t_thr = 2.0 * math.log(max(2.0 * float(M) / max(self.kraft_alpha, 1e-4), 20.0))
        valid = np.flatnonzero((s2_corr > 0.04) & (t_fhs > t_thr))
        if len(valid) == 0:
            return []

        order = valid[np.argsort(s2_corr[valid])[::-1][:6]]
        proposals: List[GraphProgram] = []
        for m_idx in order:
            a_i = int(idx_i[m_idx])
            b_i = int(idx_j[m_idx])
            proposals.append(build_apply_op("MUL", [prim_progs[a_i], prim_progs[b_i]], arity=arity))
        return proposals

    def _fit_readout(
        self,
        terms: Sequence[GraphProgram],
        sp_tr: GraphDatasetSplit,
        lib: LanguageLibrary,
        cache_tr: Dict[str, torch.Tensor],
        noise_diag: Optional[NoiseCharacterDiagnosis] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        y_tr = sp_tr.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        prim = noise_diag.chosen_primitive if noise_diag is not None else "gaussian_l2"
        var_mod = noise_diag.variance_model if noise_diag is not None else None
        X_node = self._node_features_np(sp_tr) if (var_mod is not None) else None

        if not terms:
            if prim == "student_t_robust":
                bias = float(np.median(y_tr))
            elif prim == "compound_hetero_t" and var_mod is not None and X_node is not None:
                w_het = var_mod.precision_weights(X_node)
                sig = np.sqrt(var_mod.predict_var(X_node))
                mu0 = float(np.median(y_tr))
                for _ in range(6):
                    z = (y_tr - mu0) / np.maximum(sig, 1e-4)
                    s = max(1.4826 * float(np.median(np.abs(z - float(np.median(z))))), 1e-3)
                    w = w_het * (4.0 / (3.0 + (z / s) ** 2))
                    mu0 = float(np.sum(w * y_tr) / max(float(np.sum(w)), 1e-12))
                bias = mu0
            elif prim == "heteroscedastic_precision" and var_mod is not None and X_node is not None:
                w = var_mod.precision_weights(X_node)
                bias = float(np.sum(w * y_tr) / max(float(np.sum(w)), 1e-12))
            else:
                bias = float(np.mean(y_tr))
            return (
                np.zeros(0), np.ones(0), np.zeros(0), bias,
                np.full(len(y_tr), bias, dtype=np.float64),
            )

        Phi = eval_programs_batched_gpu(terms, sp_tr, lib, op_cache=cache_tr).reshape(len(terms), -1).detach().cpu().numpy().T.astype(np.float64)
        mu = np.mean(Phi, axis=0)
        sd = np.maximum(np.std(Phi, axis=0), 1e-6)
        Z = (Phi - mu[None, :]) / sd[None, :]
        n, k = Z.shape
        A = np.column_stack([Z, np.ones(n, dtype=np.float64)])
        reg = (self.ridge_alpha / float(max(n, 1))) * np.eye(k + 1, dtype=np.float64)
        reg[-1, -1] = 1e-9

        if prim == "compound_hetero_t" and var_mod is not None and X_node is not None:
            w_het = var_mod.precision_weights(X_node)
            sig = np.sqrt(var_mod.predict_var(X_node))
            theta = np.zeros(k + 1, dtype=np.float64)
            theta[-1] = float(np.median(y_tr))
            for _ in range(8):
                res = y_tr - A @ theta
                z = res / np.maximum(sig, 1e-4)
                s = max(1.4826 * float(np.median(np.abs(z - float(np.median(z))))), 1e-3)
                w = w_het * (4.0 / (3.0 + (z / s) ** 2))
                wn = w / max(float(np.mean(w)), 1e-12)
                Aw = A * wn[:, None]
                theta = np.linalg.solve((Aw.T @ A) / float(n) + reg, (Aw.T @ y_tr) / float(n))
        elif prim == "heteroscedastic_precision" and var_mod is not None and X_node is not None:
            w = var_mod.precision_weights(X_node)
            wn = w / max(float(np.mean(w)), 1e-12)
            Aw = A * wn[:, None]
            theta = np.linalg.solve((Aw.T @ A) / float(n) + reg, (Aw.T @ y_tr) / float(n))
        elif prim in ("student_t_robust", "compound_hetero_t"):
            theta = np.zeros(k + 1, dtype=np.float64)
            theta[-1] = float(np.median(y_tr))
            for _ in range(8):
                res = y_tr - A @ theta
                s = max(1.4826 * float(np.median(np.abs(res - float(np.median(res))))), 1e-4)
                w = 4.0 / (3.0 + (res / s) ** 2)
                wn = w / max(float(np.mean(w)), 1e-12)
                Aw = A * wn[:, None]
                theta = np.linalg.solve((Aw.T @ A) / float(n) + reg, (Aw.T @ y_tr) / float(n))
        else:
            bias = float(np.mean(y_tr))
            w_sol = np.linalg.solve(Z.T @ Z + self.ridge_alpha * np.eye(k), Z.T @ (y_tr - bias))
            pred_tr = bias + Z @ w_sol
            return mu, sd, w_sol, bias, pred_tr

        w_sol = theta[:k]
        bias = float(theta[k])
        pred_tr = bias + Z @ w_sol
        return mu, sd, w_sol, bias, pred_tr

    def _generate_candidate_batch(
        self,
        frontier: Sequence[GraphProgram],
        lib: LanguageLibrary,
        op_weights: Dict[str, float],
        budget: int,
        rng: np.random.Generator,
        *,
        arity: int = 3,
        seen_l0_keys: set,
        allow_promoted: bool = True,
        priority_cands: Optional[Sequence[GraphProgram]] = None,
    ) -> List[GraphProgram]:
        """Generate up to `budget` diverse candidate subroutines using the current language
        (base ops + recursively promoted primitives!) guided by `op_weights`."""
        cands: List[GraphProgram] = []
        local_seen = set(seen_l0_keys)

        def _try_add(p: GraphProgram) -> bool:
            p_clean = prune_dead_nodes(p)
            if p_clean.op_count() > 18:
                return False
            k_l0 = lib.canonical_level0_key(p_clean)
            if k_l0 in local_seen:
                return False
            local_seen.add(k_l0)
            cands.append(p_clean)
            return True

        # 0. Priority candidates (e.g., Cross-Replica FHS Hessian Pioneer pairs!)
        if priority_cands:
            for pc in priority_cands:
                _try_add(pc)
                if len(cands) >= budget:
                    return cands

        # 1. Always reserve compact Level-0 atomic base (~35 slots)
        base_args = [make_arg_program(c, arity=arity) for c in range(arity)]
        for ba in base_args:
            _try_add(ba)
        ops_list = [op for op in lib.all_op_names() if (allow_promoted or op not in lib.primitives)]
        w_arr = np.array([max(op_weights.get(op, 1.0), 1e-3) for op in ops_list], dtype=np.float64)
        w_arr /= w_arr.sum()

        d1_clean: List[GraphProgram] = []
        for op in ops_list:
            if op in lib.primitives:
                continue
            oa = lib.op_arity(op)
            if oa == 1:
                for u in base_args:
                    if not is_algebraically_redundant(op, [u]):
                        p1 = build_apply_op(op, [u], arity=arity)
                        if _try_add(p1) and op in ("NBR_SUM", "NBR_MEAN", "NBR_MAX", "ABS", "SQ"):
                            d1_clean.append(p1)
            elif oa == 2:
                for i_u, u in enumerate(base_args):
                    for j_v, v in enumerate(base_args):
                        if op in ("ADD", "MUL") and j_v < i_u:
                            continue
                        if is_algebraically_redundant(op, [u, v]):
                            continue
                        p2 = build_apply_op(op, [u, v], arity=arity)
                        if _try_add(p2) and op in ("ADD", "SUB", "MUL"):
                            d1_clean.append(p2)
            if len(cands) >= budget:
                return cands

        # 2. Policy-ranked promoted primitive sweep (skipped cleanly under Reversible Language Fallback!)
        seed_pool = list(base_args) + [f for f in frontier[:8]]
        cross_pool: List[GraphProgram] = []
        if allow_promoted and lib.primitives:
            promoted_names = sorted(
                lib.primitives.keys(),
                key=lambda nm: (op_weights.get(nm, 1.0), lib.primitives[nm].level),
                reverse=True,
            )
            per_prim_apps: Dict[str, List[GraphProgram]] = {}
            for pname in promoted_names:
                if op_weights.get(pname, 1.0) < 0.45:
                    continue
                pa = lib.op_arity(pname)
                apps_base: List[GraphProgram] = []
                apps_rec: List[GraphProgram] = []
                if pa == 1:
                    for u in base_args:
                        p_u = build_apply_op(pname, [u], arity=arity)
                        if _try_add(p_u):
                            apps_base.append(p_u)
                        p_pp = build_apply_op(pname, [p_u], arity=arity)
                        if _try_add(p_pp):
                            apps_rec.append(p_pp)
                        if len(cands) >= budget:
                            return cands
                elif pa == 2:
                    for u in base_args:
                        for v in base_args:
                            p_uv = build_apply_op(pname, [u, v], arity=arity)
                            if _try_add(p_uv):
                                apps_base.append(p_uv)
                            if len(cands) >= budget:
                                return cands
                            if u.canonical_key() != v.canonical_key():
                                p_rec1 = build_apply_op(pname, [p_uv, v], arity=arity)
                                if _try_add(p_rec1):
                                    apps_rec.append(p_rec1)
                            else:
                                p_rec2 = build_apply_op(pname, [p_uv, p_uv], arity=arity)
                                if _try_add(p_rec2):
                                    apps_rec.append(p_rec2)
                            if len(cands) >= budget:
                                return cands
                apps_p = apps_base + apps_rec
                if apps_p:
                    per_prim_apps[pname] = apps_p

            for k_rr in range(9):
                for pname in promoted_names:
                    lst = per_prim_apps.get(pname, [])
                    if k_rr < len(lst):
                        cross_pool.append(lst[k_rr])
            cross_pool = cross_pool[:24]
            for ia in range(len(cross_pool)):
                for ib in range(ia + 1, len(cross_pool)):
                    if len(cands) >= int(0.80 * budget):
                        break
                    _try_add(build_apply_op("MUL", [cross_pool[ia], cross_pool[ib]], arity=arity))

        # 3. Clean depth-2 structural bridge pool (includes 2-hop NBR_MAX expansion under fallback!)
        d2_bridge: List[GraphProgram] = []
        graph_d1 = [p for p in d1_clean if p.nodes[p.output_idx].op in ("NBR_MEAN", "NBR_SUM", "NBR_MAX")]
        for gp in graph_d1:
            g_op = gp.nodes[gp.output_idx].op
            for u in base_args:
                if g_op == "NBR_MEAN":
                    p_sub = build_apply_op("SUB", [gp, u], arity=arity)
                    if _try_add(p_sub):
                        d2_bridge.append(p_sub)
                elif g_op == "NBR_SUM":
                    p_add = build_apply_op("ADD", [u, gp], arity=arity)
                    if _try_add(p_add):
                        d2_bridge.append(p_add)
                if len(cands) >= budget:
                    return cands
        if not allow_promoted:
            # Reversible Level-0 alien-domain expansion: 2-hop NBR_MAX & MUL->NBR_MAX chains!
            mul_d1 = [p for p in d1_clean if p.nodes[p.output_idx].op == "MUL"]
            for mp in mul_d1:
                m1 = build_apply_op("NBR_MAX", [mp], arity=arity)
                if _try_add(m1):
                    d2_bridge.append(m1)
                m2 = build_apply_op("NBR_MAX", [m1], arity=arity)
                if _try_add(m2):
                    d2_bridge.append(m2)
                if len(cands) >= budget:
                    return cands
            for gp in graph_d1:
                if gp.nodes[gp.output_idx].op == "NBR_MAX":
                    m2 = build_apply_op("NBR_MAX", [gp], arity=arity)
                    if _try_add(m2):
                        d2_bridge.append(m2)
                    if len(cands) >= budget:
                        return cands
        for bp in d2_bridge:
            b_op = bp.nodes[bp.output_idx].op
            if b_op == "SUB":
                _try_add(build_apply_op("ABS", [bp], arity=arity))
            elif b_op == "ADD":
                st_p = build_apply_op("STEP", [bp], arity=arity)
                _try_add(st_p)
                for m_arg in base_args:
                    _try_add(build_apply_op("MASK", [st_p, m_arg], arity=arity))
            if len(cands) >= budget:
                return cands

        # 4. Policy-guided stochastic expansion
        pool_grow = list(seed_pool) + d1_clean[:20] + d2_bridge[:16] + cross_pool[:12] + cands[: min(24, len(cands))]
        attempts = 0
        max_attempts = budget * 14
        while len(cands) < budget and attempts < max_attempts:
            attempts += 1
            op = str(rng.choice(ops_list, p=w_arr))
            oa = lib.op_arity(op)
            if oa == 1:
                u = pool_grow[int(rng.integers(0, len(pool_grow)))]
                if is_algebraically_redundant(op, [u]):
                    continue
                p_new = build_apply_op(op, [u], arity=arity)
            else:
                u = pool_grow[int(rng.integers(0, len(pool_grow)))]
                v = pool_grow[int(rng.integers(0, len(pool_grow)))]
                if is_algebraically_redundant(op, [u, v]):
                    continue
                p_new = build_apply_op(op, [u, v], arity=arity)
            if _try_add(p_new):
                if p_new.op_count() <= 8 and len(pool_grow) < 180:
                    pool_grow.append(p_new)

        return cands[:budget]

    def solve(
        self,
        task: GraphTaskBundle,
        lib: LanguageLibrary,
        policy: SearchPolicyLearner,
        *,
        seed_offset: int = 0,
    ) -> TaskSolveResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(self.seed + seed_offset)

        sp_tr = GraphDatasetSplit.from_numpy(task.A_tr, task.X_tr, task.y_tr, self.device)
        sp_sc = GraphDatasetSplit.from_numpy(task.A_sc, task.X_sc, task.y_sc, self.device)
        sp_cf = GraphDatasetSplit.from_numpy(task.A_cf, task.X_cf, task.y_cf, self.device)
        sp_te = GraphDatasetSplit.from_numpy(task.A_te, task.X_te, task.y_te, self.device)

        ctx = extract_task_context(sp_tr)
        op_weights = policy.op_weights(ctx, lib)

        # Optional autonomous random-noise character diagnosis strictly on sp_tr (zero test peeking!)
        noise_diag: Optional[NoiseCharacterDiagnosis] = None
        if self.enable_adaptive_noise:
            noise_diag = self._diagnose_graph_noise(sp_tr, seed=self.seed + seed_offset)

        X_tr_node = self._node_features_np(sp_tr)
        X_sc_node = self._node_features_np(sp_sc)
        X_cf_node = self._node_features_np(sp_cf)

        cache_tr: Dict[str, torch.Tensor] = {}
        cache_sc: Dict[str, torch.Tensor] = {}
        cache_cf: Dict[str, torch.Tensor] = {}

        y_tr_np = sp_tr.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        y_sc_np = sp_sc.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        y_cf_np = sp_cf.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        y_te_np = sp_te.y.reshape(-1).detach().cpu().numpy().astype(np.float64)
        n_cf = len(y_cf_np)
        y_cf_var = max(float(np.var(y_cf_np)), 1e-12)
        y_te_var = max(float(np.var(y_te_np)), 1e-12)

        def _nll_bits(y_true: np.ndarray, pred: np.ndarray, X_nd: np.ndarray) -> float:
            if noise_diag is not None:
                return proper_nll_with_primitive(y_true, pred, X_nd, noise_diag)
            return _gaussian_nll_bits(y_true, pred)

        active_terms: List[GraphProgram] = []
        frontier: List[GraphProgram] = [make_arg_program(c, arity=sp_tr.n_channels) for c in range(sp_tr.n_channels)]
        seen_l0: set = set()
        kraft_step = 0
        total_evals = 0
        hs_zeroed_total = 0
        hs_checked_total = 0
        alternatives: List[SolvedGraphModel] = []
        allow_promoted = True
        fallback_triggered = False
        hessian_pairs_proposed = 0
        hessian_ran = False
        leashed_params_proposed = 0

        def _make_model(terms_list: List[GraphProgram]) -> SolvedGraphModel:
            mu, sd, w, bias, _ = self._fit_readout(terms_list, sp_tr, lib, cache_tr, noise_diag=noise_diag)
            if terms_list:
                Phi_cf = eval_programs_batched_gpu(terms_list, sp_cf, lib, op_cache=cache_cf).reshape(len(terms_list), -1).detach().cpu().numpy().T.astype(np.float64)
                pred_cf = bias + ((Phi_cf - mu[None, :]) / sd[None, :]) @ w
            else:
                pred_cf = np.full(n_cf, bias, dtype=np.float64)
            nll_cf = _nll_bits(y_cf_np, pred_cf, X_cf_node)
            cbits = sum(
                lib.program_code_bits(p) + 0.5 * (1 + p.n_leashed_params()) * math.log2(max(n_cf, 2))
                for p in terms_list
            )
            rmse_cf = math.sqrt(max(float(np.mean((y_cf_np - pred_cf) ** 2)), 1e-12))
            r2_cf = float(1.0 - float(np.mean((y_cf_np - pred_cf) ** 2)) / y_cf_var)
            return SolvedGraphModel(
                terms=list(terms_list),
                col_mean=mu,
                col_std=sd,
                weights=w,
                bias=bias,
                confirm_rmse=rmse_cf,
                confirm_r2=r2_cf,
                confirm_mdl_bits=nll_cf + cbits,
                code_bits=cbits,
                n_candidates_tested=total_evals,
            )

        best_model = _make_model([])

        for r_idx in range(1, self.max_rounds + 1):
            if len(active_terms) >= self.max_terms:
                break

            _, _, _, _, pred_tr_np = self._fit_readout(active_terms, sp_tr, lib, cache_tr, noise_diag=noise_diag)
            resid_raw_np = y_tr_np - pred_tr_np

            # Prepare noise-matched residual & precision scaling for GPU Graph Hypersphere Subtraction!
            prim_now = noise_diag.chosen_primitive if noise_diag is not None else "gaussian_l2"
            var_mod_now = noise_diag.variance_model if noise_diag is not None else None
            resid_hs_np = resid_raw_np.copy()
            if prim_now in ("student_t_robust", "compound_hetero_t"):
                med_r = float(np.median(resid_hs_np))
                mad_r = max(1.4826 * float(np.median(np.abs(resid_hs_np - med_r))), 1e-4)
                resid_hs_np = np.clip(resid_hs_np, med_r - 4.5 * mad_r, med_r + 4.5 * mad_r)

            sqrt_w_t: Optional[torch.Tensor] = None
            if prim_now in ("heteroscedastic_precision", "compound_hetero_t") and var_mod_now is not None:
                w_het_np = var_mod_now.precision_weights(X_tr_node)
                sqrt_w_t = torch.tensor(np.sqrt(np.maximum(w_het_np, 1e-5)), dtype=torch.float32, device=self.device)
                resid_tr_t = torch.tensor(resid_hs_np, dtype=torch.float32, device=self.device) * sqrt_w_t
            else:
                resid_tr_t = torch.tensor(resid_hs_np, dtype=torch.float32, device=self.device)

            if active_terms:
                Phi_act = eval_programs_batched_gpu(active_terms, sp_tr, lib, op_cache=cache_tr).reshape(len(active_terms), -1).T
                M_act = torch.cat([torch.ones((Phi_act.shape[0], 1), device=self.device), Phi_act], dim=1)
                if sqrt_w_t is not None:
                    M_act = M_act * sqrt_w_t[:, None]
                Q_tr, _ = torch.linalg.qr(M_act, mode="reduced")
            else:
                if sqrt_w_t is not None:
                    Q_tr = (sqrt_w_t / torch.clamp(torch.linalg.norm(sqrt_w_t), min=1e-8))[:, None]
                else:
                    Q_tr = torch.ones((len(y_tr_np), 1), device=self.device) / math.sqrt(max(len(y_tr_np), 1))

            # Optional Split-Half Cross-Replica FHS Bilinear Pioneer (breaks zero-marginal dark valley U3!)
            priority_cands: List[GraphProgram] = []
            if (
                self.enable_fhs_hessian_pioneer
                and (not hessian_ran)
                and r_idx == 2
                and allow_promoted
                and len(lib.primitives) > 0
                and best_model.confirm_r2 < 0.85
            ):
                hessian_ran = True
                priority_cands = self._propose_fhs_hessian_cross_pairs(
                    lib, sp_tr, y_tr_np, cache_tr, sp_tr.n_channels, noise_diag, self.seed + seed_offset
                )
                hessian_pairs_proposed = len(priority_cands)

            # Reversible Language Fallback (SGL Wall 2): if promoted primitives fail to confirm
            # either directly in Round 1 (with 0 bilinear pairs) OR after Round 2's bilinear pioneer
            # attempt (r_idx == 3), reversibly disable promoted macros to expand pure Level-0 alien ops!
            if (
                self.enable_reversible_fallback
                and allow_promoted
                and len(lib.primitives) > 0
                and best_model.confirm_r2 < 0.25
                and not any(nd.op in lib.primitives for t in active_terms for nd in t.nodes)
                and ((r_idx == 2 and hessian_pairs_proposed == 0) or r_idx == 3)
            ):
                allow_promoted = False
                fallback_triggered = True

            cands = self._generate_candidate_batch(
                frontier, lib, op_weights, self.candidates_per_round, rng,
                arity=sp_tr.n_channels, seen_l0_keys=seen_l0,
                allow_promoted=allow_promoted, priority_cands=priority_cands,
            )
            if not cands:
                break

            # Optional GPU-Leashed Continuous Threshold Optimization inside STEP / promoted macros (SGL Wall 3)
            if self.enable_leashed_params:
                leashed_cands = fit_leashed_step_programs_gpu(
                    cands,
                    sp_tr,
                    resid_tr_t,
                    Q_tr,
                    lib,
                    sqrt_w_t=sqrt_w_t,
                    op_cache=cache_tr,
                    enable_hypersphere=self.enable_hypersphere,
                    sphere_gamma=self.sphere_gamma,
                    delta_fwer=self.kraft_alpha,
                    base_trials=max(total_evals + len(cands), 256),
                    max_return=8,
                )
                if leashed_cands:
                    existing_keys = {lib.canonical_level0_key(p) for p in cands} | set(seen_l0)
                    for lp in leashed_cands:
                        kl = lib.canonical_level0_key(lp)
                        if kl not in existing_keys:
                            cands.append(lp)
                            existing_keys.add(kl)
                            leashed_params_proposed += 1

            total_evals += len(cands)

            cand_tr_mat = eval_programs_batched_gpu(cands, sp_tr, lib, op_cache=cache_tr).reshape(len(cands), -1)
            cand_hs_mat = cand_tr_mat * sqrt_w_t[None, :] if sqrt_w_t is not None else cand_tr_mat

            clean_gain, raw_corr, shrink = hypersphere_score_batch_gpu(
                cand_hs_mat,
                resid_tr_t,
                Q_tr,
                enable_hypersphere=self.enable_hypersphere,
                sphere_gamma=self.sphere_gamma,
                delta_fwer=self.kraft_alpha,
                n_total_trials=max(total_evals, len(cands)),
            )
            hs_checked_total += len(cands)
            hs_zeroed_total += int(torch.sum(shrink <= 1e-8).item())

            top_f_idx = torch.argsort(raw_corr, descending=True)[:10].detach().cpu().tolist()
            for fi in top_f_idx:
                if float(raw_corr[fi].item()) > 0.08:
                    frontier.append(cands[fi])
            if len(frontier) > 22:
                frontier = frontier[: sp_tr.n_channels] + frontier[-18:]

            clean_np = clean_gain.detach().cpu().numpy()
            surv_idx = np.flatnonzero(clean_np > 1e-8)

            if self.enable_reversible_fallback and r_idx == 1 and allow_promoted and len(lib.primitives) > 0:
                n_prom_surv = sum(
                    1 for si in surv_idx if any(nd.op in lib.primitives for nd in cands[si].nodes)
                )
                if n_prom_surv == 0 and not self.enable_fhs_hessian_pioneer:
                    allow_promoted = False
                    fallback_triggered = True

            if len(surv_idx) == 0:
                continue

            top_s = surv_idx[np.argsort(clean_np[surv_idx])[::-1][:12]]
            top_cands = [cands[i] for i in top_s]

            Phi_sc_top = eval_programs_batched_gpu(top_cands, sp_sc, lib, op_cache=cache_sc).reshape(len(top_cands), -1).detach().cpu().numpy().T.astype(np.float64)
            base_nll_sc = _nll_bits(y_sc_np, best_model.predict_on_split(sp_sc, lib), X_sc_node)
            screen_ranked: List[Tuple[float, GraphProgram]] = []
            for loc_i, cp in enumerate(top_cands):
                trial = active_terms + [cp]
                try:
                    mu, sd, w, bias, _ = self._fit_readout(trial, sp_tr, lib, cache_tr, noise_diag=noise_diag)
                except np.linalg.LinAlgError:
                    continue
                if active_terms:
                    Phi_sc_act = eval_programs_batched_gpu(active_terms, sp_sc, lib, op_cache=cache_sc).reshape(len(active_terms), -1).detach().cpu().numpy().T.astype(np.float64)
                    Phi_sc_all = np.column_stack([Phi_sc_act, Phi_sc_top[:, loc_i]])
                else:
                    Phi_sc_all = Phi_sc_top[:, loc_i : loc_i + 1]
                pred_sc = bias + ((Phi_sc_all - mu[None, :]) / sd[None, :]) @ w
                gain_sc = (base_nll_sc - _nll_bits(y_sc_np, pred_sc, X_sc_node)) - lib.program_code_bits(cp)
                screen_ranked.append((gain_sc, cp))

            screen_ranked.sort(key=lambda t: t[0], reverse=True)
            if not screen_ranked or screen_ranked[0][0] <= 0.0:
                continue

            kraft_step += 1
            best_cand = screen_ranked[0][1]
            cand_model = _make_model(active_terms + [best_cand])
            kraft_pen = _kraft_bits(len(cands), kraft_step, alpha=self.kraft_alpha)
            mdl_gain_cf = best_model.confirm_mdl_bits - cand_model.confirm_mdl_bits
            if mdl_gain_cf > kraft_pen:
                active_terms.append(best_cand)
                best_model = cand_model
                seen_l0.add(lib.canonical_level0_key(best_cand))
                # Closed-loop post-peel noise refinement strictly on sp_tr (zero test peeking):
                # once a sparse/multi-hop mechanism is peeled, the true residual noise character
                # becomes sharply visible (e.g., cleaner sigma(x) or pure Gaussian after U3 peel!).
                if self.enable_adaptive_noise:
                    _, _, _, _, pred_tr_after = self._fit_readout(
                        active_terms, sp_tr, lib, cache_tr, noise_diag=noise_diag
                    )
                    noise_diag = self._classify_graph_residual_noise(X_tr_node, y_tr_np - pred_tr_after)
                    best_model = _make_model(active_terms)
                alt_keys = {tuple(t.canonical_key() for t in best_model.terms)}
                for _, alt_cp in screen_ranked[1 : self.max_alternatives + 1]:
                    alt_terms = active_terms[:-1] + [alt_cp]
                    ak = tuple(t.canonical_key() for t in alt_terms)
                    if ak in alt_keys:
                        continue
                    alt_m = _make_model(alt_terms)
                    if alt_m.confirm_mdl_bits <= best_model.confirm_mdl_bits + 12.0:
                        alternatives.append(alt_m)
                        alt_keys.add(ak)
            else:
                if not self.enable_hypersphere:
                    break

            # Stop early only under clean homoscedastic noise when near noise floor on val_screen
            if noise_diag is None or noise_diag.chosen_primitive == "gaussian_l2":
                cur_sc_mse = float(np.mean((y_sc_np - best_model.predict_on_split(sp_sc, lib)) ** 2))
                if cur_sc_mse < 1.15 * (task.noise_sd ** 2) and r_idx >= 1:
                    break

        all_alts: List[SolvedGraphModel] = [best_model]
        seen_ak = {tuple(t.canonical_key() for t in best_model.terms)}
        for am in sorted(alternatives, key=lambda m: m.confirm_mdl_bits):
            ak = tuple(t.canonical_key() for t in am.terms)
            if ak not in seen_ak and len(all_alts) < self.max_alternatives:
                seen_ak.add(ak)
                all_alts.append(am)

        pred_te = best_model.predict_on_split(sp_te, lib)
        err_te = np.abs(y_te_np - pred_te)
        te_rmse = float(math.sqrt(max(float(np.mean(err_te ** 2)), 1e-12)))
        te_r2 = float(1.0 - float(np.mean(err_te ** 2)) / y_te_var)
        te_cat = float(np.mean(err_te > task.cat_thr))

        used_prom = sorted({nd.op for t in best_model.terms for nd in t.nodes if nd.op in lib.primitives})
        max_lvl = max((lib.op_level(op) for op in used_prom), default=0)
        hs_frac = float(hs_zeroed_total) / float(max(hs_checked_total, 1))

        self.last_solve_meta = {
            "diagnosed_noise_primitive": noise_diag.chosen_primitive if noise_diag is not None else "gaussian_l2",
            "fallback_triggered": fallback_triggered,
            "hessian_pairs_proposed": hessian_pairs_proposed,
            "leashed_params_proposed": leashed_params_proposed,
        }

        return TaskSolveResult(
            task_name=task.name,
            best_model=best_model,
            alternatives=all_alts,
            test_rmse=te_rmse,
            test_r2=te_r2,
            test_cat_rate=te_cat,
            program_code_bits=best_model.code_bits,
            max_primitive_level_used=max_lvl,
            used_promoted_primitives=used_prom,
            n_gpu_candidates_evaluated=total_evals,
            hypersphere_zeroed_frac=hs_frac,
            wall_seconds=time.perf_counter() - t0,
            context_vec=ctx,
        )


# ==============================================================================
# 5. Recursive, Reversible Cross-Task Language Self-Abstraction (`LanguageLearner`)
# ==============================================================================
class LanguageLearner:
    """Discovers reusable graph primitives across solved tasks (including alternative solutions!),
    promotes them recursively (Level 0 -> 1 -> 2 -> 3...) via Two-Part MDL compression,
    and reversibly demotes redundant primitives."""

    def __init__(self, *, max_primitives: int = 10, min_net_mdl_saving_bits: float = 2.0) -> None:
        self.max_primitives = int(max_primitives)
        self.min_net_mdl_saving_bits = float(min_net_mdl_saving_bits)

    def abstract_and_promote(
        self,
        lib: LanguageLibrary,
        solved_results: Sequence[TaskSolveResult],
        *,
        max_new_primitives: int = 3,
    ) -> List[GraphPrimitive]:
        """Extract candidate subgraphs across all solved tasks (and their preserved alternative
        solutions!) and promote those yielding strictly positive Two-Part MDL compression!

        Crucially: also considers promoting complete non-trivial task-winning subgraphs that
        appear with strong test/confirm R^2 (> 0.60) so reusable domain building blocks
        (like `LAPLACIAN`, `MASKED_PROP`, `CONTRAST`, `BIHARMONIC`, `REACH_2`) become
        available recursively for the next curriculum stage!
        """
        promoted_now: List[GraphPrimitive] = []
        # Gather corpus of programs from solved tasks (primary + preserved alternatives)
        corpus_by_task: Dict[str, List[GraphProgram]] = {}
        for sr in solved_results:
            if sr.best_model.confirm_r2 < 0.25:
                continue
            task_progs: List[GraphProgram] = []
            for alt_m in sr.alternatives[:3]:
                for t in alt_m.terms:
                    if t.op_count() >= 2:
                        task_progs.append(t)
            if task_progs:
                corpus_by_task[sr.task_name] = task_progs

        if not corpus_by_task:
            return promoted_now

        # First rewrite ALL corpus programs with already-promoted primitives so Stage 2+
        # never re-extracts redundant Level-0 sub-fragments already encapsulated inside Level-1 macros!
        for ex_prim in lib.primitives.values():
            for tname in list(corpus_by_task.keys()):
                corpus_by_task[tname] = [rewrite_program_with_primitive(p, ex_prim) for p in corpus_by_task[tname]]

        for _slot in range(max_new_primitives):
            if len(lib.primitives) >= self.max_primitives:
                break

            # Extract all candidate subgraphs across the corpus
            cand_map: Dict[str, Tuple[GraphProgram, set]] = {}
            for tname, progs in corpus_by_task.items():
                for prog in progs:
                    for sub in extract_candidate_subgraphs(prog, min_ops=2, max_ops=6, max_arity=2):
                        k_l0 = lib.canonical_level0_key(sub)
                        if any(lib.canonical_level0_key(ex.body) == k_l0 for ex in lib.primitives.values()):
                            continue
                        if k_l0 not in cand_map:
                            cand_map[k_l0] = (sub, set())
                        cand_map[k_l0][1].add(tname)

            if not cand_map:
                break

            best_sub: Optional[GraphProgram] = None
            best_tasks: List[str] = []
            best_score = -float("inf")

            # Score each candidate subgraph by exact cross-task Two-Part MDL compression!
            for k_l0, (sub, tset) in cand_map.items():
                # Simulate promoting `sub` on a temporary clone
                tmp_lib = lib.clone()
                try:
                    tmp_prim = tmp_lib.promote(sub, name="__CAND__")
                except ValueError:
                    continue

                # Compute exact program-code savings across ALL tasks (best rewrite among preserved alternatives!)
                total_prog_saving = 0.0
                n_tasks_compressed = 0
                for tname, progs in corpus_by_task.items():
                    best_task_save = 0.0
                    for p in progs:
                        before = lib.program_code_bits(p)
                        rew = rewrite_program_with_primitive(p, tmp_prim)
                        after = tmp_lib.program_code_bits(rew)
                        save = before - after
                        if save > best_task_save:
                            best_task_save = save
                    if best_task_save > 0.5:
                        n_tasks_compressed += 1
                        total_prog_saving += best_task_save

                # Cross-task amortized MDL score:
                # Reward subgraphs that compress multiple tasks OR recursively compose already-promoted
                # primitives into deeper abstractions (Level 1 -> Level 2 -> Level 3)!
                amortized_def_cost = tmp_prim.definition_bits / max(1.5, float(n_tasks_compressed) + 0.5)
                rec_bonus = 3.5 * (tmp_prim.level - 1) if tmp_prim.level >= 2 else 0.0
                # Prefer clean full-task abstractions over single-op sub-slices when saving is equal
                net_saving = total_prog_saving + rec_bonus - 0.50 * amortized_def_cost
                if (n_tasks_compressed >= 2 or sub.op_count() >= 2) and net_saving > best_score:
                    best_score = net_saving
                    best_sub = sub
                    best_tasks = sorted(tset)

            if best_sub is None or best_score < self.min_net_mdl_saving_bits:
                break

            prim = lib.promote(
                best_sub,
                origin_tasks=best_tasks,
                metadata={"net_mdl_score": round(best_score, 3)},
            )
            promoted_now.append(prim)

            # Rewrite corpus programs with the newly promoted primitive so the next slot can
            # discover HIGHER-LEVEL recursive compositions on top of `prim`!
            for tname in list(corpus_by_task.keys()):
                corpus_by_task[tname] = [rewrite_program_with_primitive(p, prim) for p in corpus_by_task[tname]]

        return promoted_now
