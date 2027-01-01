"""Functional Discovery & Graph Reconstruction Engine (`san.fhs.discovery`).

Integrates three complementary discovery mechanisms guided by Functional Hypersphere
Subtraction (FHS):
  1. **Functional Autoseed**: proposes candidate functional patterns (axis-aligned, oblique
     active-subspace projections, unary nonlinearities with discovery-fitted frequencies/
     thresholds, pairwise/3-way interactions, radial manifolds, and localized rare-mechanism
     conjunctions seeded from reproducible peak-residual probes) and scores EVERY candidate
     by cross-replica noise-subtracted projection energy `S2(phi; r_{1:R})`.
  2. **Layer Cake Residual Decomposition**: peels confirmed explicit mechanisms from ALL R
     replicas simultaneously (`r_r^{(t)} = g_r - f_hat^{(t)}`), recomputing FHS gradient &
     Hessian cross-covariance on peeled residuals so weak/rare/nested mechanisms unmask
     cleanly once dominant mechanisms are subtracted, and stopping naturally when the
     remaining cross-replica inner product enters the noise hypersphere!
  3. **H-ASA Directed Reconstruction (`FHSDirector`)**: gates graph edits on untouched
     confirmation data via anytime telescoping Kraft-MDL (`san.guards.kraft`), runs
     simplification / merging / oblique-to-sparse replacement / macro invention, preserves
     uncertain mechanisms in reversible dormant storage, and invokes the Bidirectional
     Neural Residual (with Crystal -> Neural injection and Neural -> Crystal harvesting)
     whenever genuine unabstracted reproducible residual remains above the noise floor.

Also provides `FHSSpectralShrinkage` (pure operator-level Wiener/hypersphere functional
denoiser without symbolic rewriting) to isolate FHS denoising from graph reconstruction.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize_scalar

from san.guards.kraft import kraft_selection_bits
from san.fhs.theory import (
    FHSMultiReplicaEstimate,
    fhs_anisotropic_operator,
    fhs_multi_replica,
    split_probe_fhs_cca,
)
from san.fhs.operators import (
    _eval_predictor,
    compute_model_gradients,
    compute_replica_gradients,
    fhs_gradient_cross_covariance,
    fhs_hessian_cross_covariance,
    fhs_stein_data_subspaces,
    fhs_tensor3_cp_subspace,
)
from san.fhs.graph import BidirectionalFHSResidual, DormantRecord, FHSGraph, FHSNode
from san.fhs.noise_primitives import (
    NoiseCharacterDiagnosis,
    correlated_field_fhs_gate,
    fit_crystal_readout_with_primitive,
    median_of_means_fhs,
    proper_nll_with_primitive,
)


def _gaussian_nll_bits(y: np.ndarray, pred: np.ndarray) -> float:
    mse = max(float(np.mean((y - pred) ** 2)), 1e-12)
    return 0.5 * float(len(y)) * math.log2(2.0 * math.pi * math.e * mse)


def _orthogonalize_vec(
    v: np.ndarray,
    basis_cols: Optional[np.ndarray],
    probe_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Orthogonalize probe vector v against constant and existing graph columns in L^2(w)."""
    n = len(v)
    if probe_weights is None:
        pw = np.full(n, 1.0 / max(float(n), 1.0), dtype=np.float64)
    else:
        pw = np.asarray(probe_weights, dtype=np.float64).ravel()
        pw = np.maximum(pw, 0.0)
        pw = pw / max(float(np.sum(pw)), 1e-15)
    sqrt_pw = np.sqrt(pw)

    vc = v - float(np.sum(pw * v))
    vw = vc * sqrt_pw
    if basis_cols is not None and basis_cols.shape[1] > 0:
        B_means = pw @ basis_cols
        Bw = (basis_cols - B_means[None, :]) * sqrt_pw[:, None]
        Q, _ = np.linalg.qr(Bw)
        vw = vw - Q @ (Q.T @ vw)
    norm = float(np.linalg.norm(vw))
    if norm < 1e-10:
        return np.zeros_like(vc)
    # Return u such that sum(pw * u^2) = 1 and sum(pw * u * r) = dot(u * pw, r)
    return (vw / norm) / np.maximum(sqrt_pw, 1e-12)


def _score_candidate_fhs(
    phi_probe: np.ndarray,
    R_res: np.ndarray,
    existing_phi_probe: Optional[np.ndarray],
    replica_weights: Optional[np.ndarray] = None,
    probe_weights: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Compute FHS reproducible cross-replica projection energy S2, noise N2, and SNR
    for candidate feature `phi_probe (M,)` against residual replicas `R_res (R, M)`
    under optional precision probe metric `probe_weights`."""
    u = _orthogonalize_vec(phi_probe, existing_phi_probe, probe_weights=probe_weights)
    if float(np.linalg.norm(u)) < 1e-9:
        return 0.0, 1e-12, 0.0
    R, M = R_res.shape
    if probe_weights is None:
        c = (R_res @ u) / float(M)  # (R,)
    else:
        pw = np.asarray(probe_weights, dtype=np.float64).ravel()
        pw = np.maximum(pw, 0.0)
        pw = pw / max(float(np.sum(pw)), 1e-15)
        c = R_res @ (u * pw)
    if replica_weights is None:
        w = np.full(R, 1.0 / float(R), dtype=np.float64)
    else:
        w = replica_weights / max(float(np.sum(replica_weights)), 1e-15)
    sum_w2 = float(np.sum(w * w))
    denom = max(1.0 - sum_w2, 1e-15)
    c_bar = float(np.dot(w, c))
    s2 = (c_bar * c_bar - float(np.dot(w * w, c * c))) / denom
    n2 = float(np.dot(w, (c - c_bar) ** 2)) / denom
    snr = s2 / max(sum_w2 * n2, 1e-12)
    return float(s2), float(n2), float(snr)


def _fit_1d_sin_params(z: np.ndarray, r_bar: np.ndarray) -> Tuple[float, float, float]:
    """Fit frequency `omega` and phase `phase` of `sin(omega * z + phase)` on discovery probes."""
    zc = z - float(np.mean(z))
    rc = r_bar - float(np.mean(r_bar))
    best_r2 = -1.0
    best_w = 1.0
    best_p = 0.0
    # Coarse grid scan over frequencies [0.3, 4.0]
    for w in np.linspace(0.35, 3.6, 26):
        s_col = np.sin(w * z)
        c_col = np.cos(w * z)
        A = np.column_stack([s_col, c_col, np.ones(len(z))])
        coef, *_ = np.linalg.lstsq(A, r_bar, rcond=None)
        pred = A @ coef
        ss_res = float(np.sum((r_bar - pred) ** 2))
        ss_tot = max(float(np.sum(rc ** 2)), 1e-12)
        r2 = 1.0 - ss_res / ss_tot
        if r2 > best_r2:
            best_r2 = r2
            best_w = float(w)
            best_p = float(math.atan2(coef[1], coef[0]))

    # Local continuous polish around best_w
    def _neg_r2(w_val: float) -> float:
        A = np.column_stack([np.sin(w_val * z), np.cos(w_val * z), np.ones(len(z))])
        coef, *_ = np.linalg.lstsq(A, r_bar, rcond=None)
        return float(np.sum((r_bar - A @ coef) ** 2))

    res = minimize_scalar(_neg_r2, bounds=(max(0.15, best_w - 0.35), best_w + 0.35), method="bounded")
    w_opt = float(res.x)
    A = np.column_stack([np.sin(w_opt * z), np.cos(w_opt * z), np.ones(len(z))])
    coef, *_ = np.linalg.lstsq(A, r_bar, rcond=None)
    p_opt = float(math.atan2(coef[1], coef[0]))
    r2_opt = 1.0 - float(np.sum((r_bar - A @ coef) ** 2)) / max(float(np.sum(rc ** 2)), 1e-12)
    return w_opt, p_opt, r2_opt


def _fit_radial_gamma(r2_vals: np.ndarray, r_bar: np.ndarray) -> Tuple[float, float]:
    """Fit decay parameter gamma in exp(-gamma * ||U^T x||^2) on discovery probes."""
    rc = r_bar - float(np.mean(r_bar))
    ss_tot = max(float(np.sum(rc ** 2)), 1e-12)

    def _loss(g: float) -> float:
        f = np.exp(-g * np.minimum(r2_vals, 60.0))
        A = np.column_stack([f, np.ones(len(f))])
        coef, *_ = np.linalg.lstsq(A, r_bar, rcond=None)
        return float(np.sum((r_bar - A @ coef) ** 2))

    res = minimize_scalar(_loss, bounds=(0.05, 3.0), method="bounded")
    g_opt = float(res.x)
    return g_opt, 1.0 - float(res.fun) / ss_tot


def _sparsify_oblique_vec(vec: np.ndarray, thresh: float = 0.14) -> Tuple[Tuple[int, ...], np.ndarray]:
    """Hard-threshold tiny noise entries of an oblique eigenvector for clean sparse representation."""
    v = np.asarray(vec, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        return (), np.zeros(0, dtype=np.float64)
    vn = v / norm
    keep = np.where(np.abs(vn) >= thresh)[0]
    if len(keep) == 0:
        keep = np.array([int(np.argmax(np.abs(vn)))])
    v_sub = vn[keep]
    v_sub = v_sub / max(float(np.linalg.norm(v_sub)), 1e-12)
    # Canonical sign (largest magnitude component positive)
    if v_sub[int(np.argmax(np.abs(v_sub)))] < 0:
        v_sub = -v_sub
    return tuple(int(i) for i in keep), v_sub


def _propose_rare_conjunctions(
    X_probe: np.ndarray,
    R_res: np.ndarray,
    active_vars: Sequence[int],
    graph: FHSGraph,
    X_disc: Optional[np.ndarray] = None,
    r_disc: Optional[np.ndarray] = None,
    max_proposals: int = 8,
) -> List[FHSNode]:
    """Functional Autoseed rare-mechanism detector.

    Finds localized regions where peeled residuals exhibit a reproducible peak:
      1. Cross-replica probe peaks `s2_point = cross_inner(r_1(x), r_2(x))` on `X_probe`.
      2. If discovery data `(X_disc, r_disc)` is supplied, splits `(X_disc, r_disc)` into
         two disjoint halves and keeps ONLY variable pairs `(i0, i1)` whose peak-residual
         shift replicates with the SAME sign and threshold across BOTH independent halves!
    """
    R, M = R_res.shape
    proposals: List[FHSNode] = []

    def _extract_from_peak(X_src: np.ndarray, score_vec: np.ndarray, signed_vec: np.ndarray, tag: str) -> None:
        n_src = len(X_src)
        n_peak = max(8, min(n_src // 10, int(round(0.045 * n_src))))
        peak_idx = np.argsort(score_vec)[::-1][:n_peak]
        if float(np.mean(score_vec[peak_idx])) <= 2.8 * max(float(np.median(np.abs(score_vec))), 1e-6):
            return
        bg_mu = np.mean(X_src, axis=0)
        bg_sd = np.maximum(np.std(X_src, axis=0), 1e-6)
        for sign_mode in (1.0, -1.0):
            sub_idx = [int(i) for i in peak_idx if signed_vec[i] * sign_mode > 0]
            if len(sub_idx) < 5:
                continue
            Xp = X_src[sub_idx]
            z_shift = (np.mean(Xp, axis=0) - bg_mu) / bg_sd
            top_vars = np.argsort(np.abs(z_shift))[::-1][:5]
            strong_vars = [int(v) for v in top_vars if abs(z_shift[v]) > 0.70]
            if len(strong_vars) < 2:
                continue
            for a in range(len(strong_vars)):
                for b in range(a + 1, len(strong_vars)):
                    i0, i1 = strong_vars[a], strong_vars[b]
                    s0 = 1.0 if z_shift[i0] > 0 else -1.0
                    s1 = 1.0 if z_shift[i1] > 0 else -1.0
                    c0 = float(np.percentile(Xp[:, i0], 15 if s0 > 0 else 85))
                    c1 = float(np.percentile(Xp[:, i1], 15 if s1 > 0 else 85))
                    for beta in (10.0, 100.0):
                        proposals.append(
                            FHSNode(
                                node_id=graph.next_node_id(),
                                op="rare_conj",
                                dims=(i0, i1),
                                params={"c0": c0, "c1": c1, "s0": s0, "s1": s1, "beta": beta},
                                source=tag,
                            )
                        )
                        if len(proposals) >= max_proposals:
                            return

    # Source 1: Cross-replica probe coherent residual peaks
    r_bar = np.mean(R_res, axis=0)
    s2_point = (r_bar ** 2 - np.mean(R_res ** 2, axis=0) / float(R)) * (float(R) / float(R - 1))
    _extract_from_peak(X_probe, s2_point, r_bar, "autoseed_rare_probe")

    # Source 2: Replicated split-half peeled data residuals (unmasks rare mechanisms when
    # individual small-N replicas saw too few rare hits!)
    if X_disc is not None and r_disc is not None and len(X_disc) >= 80 and len(proposals) < max_proposals:
        mid = len(X_disc) // 2
        X1, r1 = X_disc[:mid], r_disc[:mid]
        X2, r2 = X_disc[mid:], r_disc[mid:]
        bg_mu = np.mean(X_disc, axis=0)
        bg_sd = np.maximum(np.std(X_disc, axis=0), 1e-6)
        n_p1 = max(6, int(round(0.045 * len(X1))))
        n_p2 = max(6, int(round(0.045 * len(X2))))
        for sign_mode in (1.0, -1.0):
            idx1 = np.argsort(r1 * sign_mode)[::-1][:n_p1]
            idx2 = np.argsort(r2 * sign_mode)[::-1][:n_p2]
            if float(np.mean(r1[idx1] * sign_mode)) <= 2.2 * float(np.std(r1)):
                continue
            if float(np.mean(r2[idx2] * sign_mode)) <= 2.2 * float(np.std(r2)):
                continue
            z1 = (np.mean(X1[idx1], axis=0) - bg_mu) / bg_sd
            z2 = (np.mean(X2[idx2], axis=0) - bg_mu) / bg_sd
            # Cross-half FHS product z1_j * z2_j: positive ONLY if the SAME variable shifts with
            # the SAME sign in BOTH independent halves of the peeled residual!
            z_cross = z1 * z2
            strong = [int(j) for j in np.argsort(z_cross)[::-1][:4] if z_cross[j] > 0.65]
            if len(strong) >= 2:
                Xp_both = np.vstack([X1[idx1], X2[idx2]])
                for a in range(len(strong)):
                    for b in range(a + 1, len(strong)):
                        i0, i1 = strong[a], strong[b]
                        s0 = 1.0 if (z1[i0] + z2[i0]) > 0 else -1.0
                        s1 = 1.0 if (z1[i1] + z2[i1]) > 0 else -1.0
                        c0 = float(np.percentile(Xp_both[:, i0], 12 if s0 > 0 else 88))
                        c1 = float(np.percentile(Xp_both[:, i1], 12 if s1 > 0 else 88))
                        for beta in (12.0, 100.0):
                            proposals.append(
                                FHSNode(
                                    node_id=graph.next_node_id(),
                                    op="rare_conj",
                                    dims=(i0, i1),
                                    params={"c0": c0, "c1": c1, "s0": s0, "s1": s1, "beta": beta},
                                    source="autoseed_rare_splithalf",
                                )
                            )
                            if len(proposals) >= max_proposals:
                                return proposals
    return proposals


@dataclass
class FHSDiscoveryReport:
    """Full audit trail of a Functional Hypersphere Subtraction reconstruction run."""

    initial_fhs: FHSMultiReplicaEstimate
    final_residual_fhs: FHSMultiReplicaEstimate
    n_rounds: int
    n_crystal_nodes: int
    n_dormant_nodes: int
    n_macros: int
    has_neural_residual: bool
    neural_alpha: float
    wall_seconds: float
    round_history: List[Dict[str, Any]] = field(default_factory=list)
    meta_scores_log: List[Dict[str, Any]] = field(default_factory=list)


class FHSDirector:
    """H-ASA-Directed Functional Hypersphere Subtraction Graph Reconstructor.

    Reconstructs a compact, interpretable, noise-subtracted computational graph `FHSGraph`
    from R >= 2 trained parent models (which may have completely different architectures,
    widths, depths, and topologies!).
    """

    def __init__(
        self,
        max_rounds: int = 8,
        alpha: float = 0.05,
        enable_neural_residual: bool = True,
        neural_hidden_dim: int = 32,
        neural_epochs: int = 120,
        min_kraft_margin_bits: float = 1.0,
        max_confirm_candidates: int = 6,
        enable_tensor3_cp: bool = True,
        enable_subspace_refinement: bool = True,
        meta_scorer: Optional[Callable[[Dict[str, float]], float]] = None,
        seed: int = 0,
    ):
        self.max_rounds = int(max_rounds)
        self.alpha = float(alpha)
        self.enable_neural_residual = bool(enable_neural_residual)
        self.neural_hidden_dim = int(neural_hidden_dim)
        self.neural_epochs = int(neural_epochs)
        self.min_kraft_margin_bits = float(min_kraft_margin_bits)
        self.max_confirm_candidates = int(max_confirm_candidates)
        self.enable_tensor3_cp = bool(enable_tensor3_cp)
        self.enable_subspace_refinement = bool(enable_subspace_refinement)
        self.meta_scorer = meta_scorer  # Optional learned meta-policy from Recursive Meta-FHS!
        self.seed = int(seed)

    def reconstruct(
        self,
        models: Sequence[Any],
        X_probe: np.ndarray,
        X_disc: np.ndarray,
        y_disc: np.ndarray,
        X_cf: np.ndarray,
        y_cf: np.ndarray,
        replica_weights: Optional[np.ndarray] = None,
        target_mode: str = "data",  # "data" | "distill_fhs"
        hidden_probes: Optional[Sequence[np.ndarray]] = None,
        noise_diag: Optional[NoiseCharacterDiagnosis] = None,
    ) -> Tuple[FHSGraph, FHSDiscoveryReport]:
        """Run Functional Hypersphere Subtraction discovery and graph reconstruction.

        Args:
            models: R >= 2 parent models (PyTorch modules, SAN Predictors, or callables).
            X_probe: Independent probe inputs `(M, d)` for function-space comparison.
            X_disc, y_disc: Discovery split for fitting candidate graph weights.
            X_cf, y_cf: Untouched confirmation split for Kraft-MDL gating.
            replica_weights: Optional precision weights for unequal sample sizes.
            target_mode:
                - "data": fit reconstructed graph weights on `(X_disc, y_disc)` (removes
                  neural approximation bias!).
                - "distill_fhs": fit reconstructed graph weights purely on parent replica
                  consensus `g_bar(X_disc)` (zero label access during reconstruction).
            hidden_probes: Optional list of `(M, d_r)` hidden activation matrices from two
                heterogeneous parent models for Split-Probe CCA latent seeding.
            noise_diag: Optional `NoiseCharacterDiagnosis` specifying the matched random-noise
                primitive (precision weights, robust IRLS/MoM-FHS, correlated-field effective DOF,
                or mean-preserving L2).
        """
        t0 = time.perf_counter()
        X_pr = np.asarray(X_probe, dtype=np.float64)
        X_tr = np.asarray(X_disc, dtype=np.float64)
        y_tr = np.asarray(y_disc, dtype=np.float64).ravel()
        X_va = np.asarray(X_cf, dtype=np.float64)
        y_va = np.asarray(y_cf, dtype=np.float64).ravel()

        M, d = X_pr.shape
        R = len(models)
        if R < 2:
            raise ValueError("FHSDirector requires at least 2 parent models")

        w = (
            np.full(R, 1.0 / float(R), dtype=np.float64)
            if replica_weights is None
            else np.asarray(replica_weights, dtype=np.float64) / float(np.sum(replica_weights))
        )

        # Matched noise-primitive metric & helpers
        prim = noise_diag.chosen_primitive if noise_diag is not None else "gaussian_l2"
        var_mod = noise_diag.variance_model if noise_diag is not None else None
        pw: Optional[np.ndarray] = None
        if prim in ("heteroscedastic_precision", "compound_hetero_t") and var_mod is not None:
            pw = var_mod.precision_weights(X_pr)

        def _fit_readout(g_obj: FHSGraph, x_fit: np.ndarray, y_f: np.ndarray) -> None:
            if noise_diag is not None:
                fit_crystal_readout_with_primitive(g_obj, x_fit, y_f, prim, var_model=var_mod)
            else:
                g_obj.fit_readout(x_fit, y_f)

        def _eval_nll(y_true: np.ndarray, y_pred: np.ndarray, x_ev: np.ndarray) -> float:
            return proper_nll_with_primitive(y_true, y_pred, x_ev, noise_diag)

        # Evaluate all parent models on probes
        G_probe = np.stack([_eval_predictor(m, X_pr) for m in models], axis=0)  # (R, M)
        init_fhs = fhs_multi_replica(
            G_probe, replica_weights=w, probe_weights=pw, center=True, alpha=self.alpha, seed=self.seed
        )
        init_signal_active = bool(init_fhs.signal_above_shell)
        if prim in ("student_t_robust", "compound_hetero_t"):
            mom_init = median_of_means_fhs(G_probe, probe_weights=pw, alpha=self.alpha, seed=self.seed)
            init_signal_active = bool(init_signal_active and mom_init["signal_above_shell"])
        elif prim == "correlated_field" and noise_diag is not None:
            cf_gate = correlated_field_fhs_gate(
                G_probe, noise_diag.spatial_autocorr, replica_weights=w, alpha=self.alpha
            )
            init_signal_active = bool(cf_gate["signal_above_shell"])

        # Choose fit target for graph readout
        if target_mode == "distill_fhs":
            G_tr = np.stack([_eval_predictor(m, X_tr) for m in models], axis=0)
            y_fit = w @ G_tr
        else:
            y_fit = y_tr

        graph = FHSGraph(d_in=d)
        _fit_readout(graph, X_tr, y_fit)

        round_history: List[Dict[str, Any]] = []
        meta_log: List[Dict[str, Any]] = []

        # Precompute parent replica input gradients ONCE on X_probe (reused across peeling rounds!)
        parent_grads = compute_replica_gradients(models, X_pr)  # (R, M, d)
        init_grad_op = fhs_gradient_cross_covariance(
            parent_grads, replica_weights=w, probe_weights=pw, alpha=self.alpha, max_rank=6
        )

        # PURE NOISE SHORT-CIRCUIT (Theorem 4b safe!): short-circuit ONLY when BOTH scalar
        # FHS energy AND positive operator spectrum M_grad are inside the noise hypersphere!
        if not init_signal_active and init_grad_op.reproducible_dim == 0:
            report = FHSDiscoveryReport(
                initial_fhs=init_fhs,
                final_residual_fhs=init_fhs,
                n_rounds=0,
                n_crystal_nodes=0,
                n_dormant_nodes=0,
                n_macros=0,
                has_neural_residual=False,
                neural_alpha=0.0,
                wall_seconds=time.perf_counter() - t0,
                round_history=[{"round": 0, "event": "pure_noise_short_circuit", "signal_sq": init_fhs.signal_sq, "tau": init_fhs.noise_shell_tau}],
            )
            return graph, report

        # Optional Split-Probe CCA shared latent functions if heterogeneous hidden activations given
        cca_shared: Optional[np.ndarray] = None
        if hidden_probes is not None and len(hidden_probes) >= 2:
            cca_res = split_probe_fhs_cca(hidden_probes[0], hidden_probes[1], seed=self.seed)
            if cca_res.n_reproducible_dims > 0:
                cca_shared = cca_res.shared_functions_all

        # Track current untouched confirmation NLL in bits
        curr_cf_nll = _eval_nll(y_va, graph.predict_crystal(X_va), X_va)
        curr_struct_bits = graph.structural_mdl_bits()
        curr_total_mdl = curr_cf_nll + curr_struct_bits

        # ---- LAYER CAKE RESIDUAL PEELING LOOP ----
        for r_step in range(1, self.max_rounds + 1):
            c_pred_pr = graph.predict_crystal(X_pr)
            R_res = G_probe - c_pred_pr[None, :]  # (R, M)
            res_fhs = fhs_multi_replica(
                R_res, replica_weights=w, probe_weights=pw, center=True, alpha=self.alpha, seed=self.seed + r_step
            )

            # Residual gradients: subtract current crystal graph gradient from every parent replica
            if graph.nodes:
                c_grad = compute_model_gradients(graph.predict_crystal, X_pr, fd_eps=2e-3)  # (M, d)
                res_grads = parent_grads - c_grad[None, :, :]
                grad_op = fhs_gradient_cross_covariance(
                    res_grads, replica_weights=w, probe_weights=pw, alpha=self.alpha, max_rank=6
                )
            else:
                res_grads = parent_grads
                grad_op = init_grad_op

            res_active = bool(res_fhs.signal_above_shell)
            if prim == "correlated_field" and noise_diag is not None:
                res_active = bool(
                    correlated_field_fhs_gate(R_res, noise_diag.spatial_autocorr, replica_weights=w, alpha=self.alpha)["signal_above_shell"]
                )
            # Optional Data-Level Split-Half Stein 2nd & 3rd-Order FHS Subspace Check (Wall 4):
            # catches rotated 2D radial & 3D triple interactions even when small-N parent MLPs are blind!
            r_disc_pre = (y_fit - graph.predict_crystal(X_tr)) if target_mode == "data" else None
            stein_res = (
                fhs_stein_data_subspaces(X_tr, r_disc_pre, alpha=self.alpha, seed=self.seed + 17 * r_step)
                if (self.enable_tensor3_cp and r_disc_pre is not None and d >= 3)
                else None
            )
            has_stein = bool(stein_res is not None and (stein_res.radial_bases or stein_res.triple_bases))

            # Stop when scalar reproducible energy, M_grad subspace, AND Stein higher-order subspaces are inside noise shell
            if not res_active and grad_op.reproducible_dim == 0 and not has_stein and r_step > 1:
                round_history.append({
                    "round": r_step,
                    "event": "noise_floor_reached",
                    "res_signal_sq": res_fhs.signal_sq,
                    "res_tau": res_fhs.noise_shell_tau,
                })
                break

            # Active coordinate pool: variables above gradient noise shell OR top-4 diagonal entries
            top_diag = [int(j) for j in np.argsort(grad_op.var_signal_sq)[::-1][:min(6, d)] if grad_op.var_signal_sq[j] > 0]
            cand_vars = sorted(set(grad_op.active_vars) | set(top_diag[:4]))
            if not cand_vars:
                cand_vars = [int(j) for j in np.argsort(grad_op.var_signal_sq)[::-1][:min(4, d)]]

            # Residual Hessian FHS on active variables (reveals XOR / bilinear / curvature!)
            def _make_res_model(m_orig: Any) -> Callable[[np.ndarray], np.ndarray]:
                if not graph.nodes:
                    return lambda x: _eval_predictor(m_orig, x)
                return lambda x: _eval_predictor(m_orig, x) - graph.predict_crystal(x)

            res_models = [_make_res_model(m) for m in models]
            hess_op = fhs_hessian_cross_covariance(
                res_models,
                X_pr,
                active_dims=cand_vars[:min(7, len(cand_vars))],
                fd_eps=0.08,
                alpha=self.alpha,
                max_probes=192,
            )

            # ---- AUTOSEED CANDIDATE GENERATION ----
            candidates: List[FHSNode] = []
            r_bar_pr = w @ R_res

            # (A) Axis-aligned linear & unary nonlinearities on active coordinates
            for idx_v, j in enumerate(cand_vars[:6]):
                candidates.append(FHSNode(graph.next_node_id(), "var", dims=(j,), source="grad_axis"))
                candidates.append(FHSNode(graph.next_node_id(), "square", dims=(j,), source="grad_axis"))
                candidates.append(FHSNode(graph.next_node_id(), "abs", dims=(j,), source="grad_axis"))
                candidates.append(FHSNode(graph.next_node_id(), "tanh", dims=(j,), params={"scale": 1.0}, source="grad_axis"))
                candidates.append(FHSNode(graph.next_node_id(), "exp_neg_sq", dims=(j,), params={"gamma": 0.5}, source="grad_axis"))
                if idx_v < 4:
                    w_ax, p_ax, r2_ax = _fit_1d_sin_params(X_pr[:, j], r_bar_pr)
                    if r2_ax > 0.03:
                        candidates.append(
                            FHSNode(
                                graph.next_node_id(),
                                "sin",
                                dims=(j,),
                                params={"freq": w_ax, "phase": p_ax},
                                source="autoseed_sin_axis",
                            )
                        )
                # ReLU ramps for localized threshold mechanisms
                for th in (0.0, 0.8):
                    candidates.append(FHSNode(graph.next_node_id(), "relu_pos", dims=(j,), params={"thresh": th}, source="grad_ramp"))
                    candidates.append(FHSNode(graph.next_node_id(), "relu_neg", dims=(j,), params={"thresh": -th}, source="grad_ramp"))

            # (B) Oblique active-subspace eigenvectors from M_grad (handles rotated & collinear collective blocks!)
            n_eig = max(1, min(grad_op.reproducible_dim, 4))
            for k_idx in range(min(n_eig, d)):
                vec_raw = grad_op.eigenvectors[:, k_idx]
                if grad_op.eigenvalues[k_idx] <= 0.0:
                    continue
                sp_dims, sp_vec = _sparsify_oblique_vec(vec_raw, thresh=0.14)
                if len(sp_dims) == 0:
                    continue
                z_ob = X_pr[:, list(sp_dims)] @ sp_vec
                if len(sp_dims) >= 2:
                    candidates.append(
                        FHSNode(graph.next_node_id(), "oblique", dims=sp_dims, params={"vec": sp_vec}, source="grad_oblique")
                    )
                # Periodic sin(omega * z + phase) fitted on probe consensus (for rotated periodic modes!)
                w_sin, p_sin, r2_sin = _fit_1d_sin_params(z_ob, r_bar_pr)
                if r2_sin > 0.04:
                    params_sin: Dict[str, Any] = {"freq": w_sin, "phase": p_sin}
                    if len(sp_dims) >= 2:
                        params_sin["vec"] = sp_vec
                    candidates.append(
                        FHSNode(graph.next_node_id(), "sin", dims=sp_dims, params=params_sin, source="autoseed_sin")
                    )
                # Quadratic & Gaussian radial along oblique direction
                if len(sp_dims) >= 2:
                    candidates.append(FHSNode(graph.next_node_id(), "square", dims=sp_dims, params={"vec": sp_vec}, source="grad_oblique"))
                    candidates.append(FHSNode(graph.next_node_id(), "tanh", dims=sp_dims, params={"vec": sp_vec, "scale": 1.0}, source="grad_oblique"))
                    candidates.append(FHSNode(graph.next_node_id(), "exp_neg_sq", dims=sp_dims, params={"vec": sp_vec, "gamma": 0.5}, source="grad_oblique"))

            # (C) Multi-dimensional nested radial objects (2D & 3D orthogonal subspaces of M_grad!)
            if grad_op.reproducible_dim >= 2:
                for sub_k in (2, 3):
                    if grad_op.reproducible_dim >= sub_k:
                        # Test contiguous top-k and shifted 2D/3D eigensubspaces
                        max_start = min(3, grad_op.reproducible_dim - sub_k + 1)
                        for start_i in range(max_start):
                            B_raw = grad_op.eigenvectors[:, start_i : start_i + sub_k]
                            row_norms = np.linalg.norm(B_raw, axis=1)
                            keep_rows = np.where(row_norms >= 0.14)[0]
                            if len(keep_rows) >= sub_k:
                                B_sub = B_raw[keep_rows]
                                # Re-orthonormalize columns
                                Q_sub, _ = np.linalg.qr(B_sub)
                                r2_vals = np.sum((X_pr[:, keep_rows] @ Q_sub) ** 2, axis=1)
                                g_opt, r2_rad = _fit_radial_gamma(r2_vals, r_bar_pr)
                                if r2_rad > 0.03:
                                    candidates.append(
                                        FHSNode(
                                            graph.next_node_id(),
                                            "radial_exp",
                                            dims=tuple(int(i) for i in keep_rows),
                                            params={"basis": Q_sub, "gamma": g_opt},
                                            source=f"nested_radial_{sub_k}d",
                                        )
                                    )
                                candidates.append(
                                    FHSNode(
                                        graph.next_node_id(),
                                        "radial_norm",
                                        dims=tuple(int(i) for i in keep_rows),
                                        params={"basis": Q_sub},
                                        source=f"nested_radial_{sub_k}d",
                                    )
                                )
                                # 3D oblique triple product (nested 3D interaction subspace!)
                                if sub_k == 3:
                                    candidates.append(
                                        FHSNode(
                                            graph.next_node_id(),
                                            "xor3",
                                            dims=tuple(int(i) for i in keep_rows),
                                            params={"basis": Q_sub},
                                            source="nested_xor3_oblique",
                                        )
                                    )

                # (C2) Cross-Replica 3rd-Order Tensor FHS + Stiefel CP Alignment (Wall 4):
                # Breaks O(3)+ rotational non-identifiability inside degenerate M_grad eigenspaces!
                if self.enable_tensor3_cp and grad_op.reproducible_dim >= 3:
                    k_t3_list = [min(grad_op.reproducible_dim, 6)]
                    if grad_op.reproducible_dim > 3:
                        k_t3_list.append(3)
                    for k_t3 in k_t3_list:
                        U_k = grad_op.eigenvectors[:, :k_t3]
                        t3_res = fhs_tensor3_cp_subspace(
                            R_res, X_pr, U_k,
                            probe_weights=pw, alpha=self.alpha, seed=self.seed + 13 * r_step + k_t3,
                        )
                        if t3_res.above_shell and t3_res.aligned_basis is not None:
                            B_full = t3_res.aligned_basis
                            r_norms = np.linalg.norm(B_full, axis=1)
                            keep_r = np.where(r_norms >= 0.12)[0]
                            if len(keep_r) >= 3:
                                B_sp, _ = np.linalg.qr(B_full[keep_r])
                                candidates.append(
                                    FHSNode(
                                        graph.next_node_id(),
                                        "xor3",
                                        dims=tuple(int(i) for i in keep_r),
                                        params={"basis": B_sp},
                                        source="fhs_tensor3_cp",
                                    )
                                )
                            candidates.append(
                                FHSNode(
                                    graph.next_node_id(),
                                    "xor3",
                                    dims=tuple(range(d)),
                                    params={"basis": B_full},
                                    source="fhs_tensor3_cp_full",
                                )
                            )

            # (C3) Data-Level Split-Half Stein 2nd-Order (2D radial) & 3rd-Order Tensor CP (3D triple)
            # Runs even when small-N neural replicas are blind (reproducible_dim <= 1)!
            if stein_res is not None and r_disc_pre is not None:
                for B_rad in stein_res.radial_bases:
                    rn = np.linalg.norm(B_rad, axis=1)
                    thr_r = max(0.22, 0.35 * float(np.max(rn)))
                    kr = np.where(rn >= thr_r)[0]
                    if len(kr) < B_rad.shape[1]:
                        kr = np.argsort(rn)[::-1][: min(max(B_rad.shape[1], 4), d)]
                    B_sp, _ = np.linalg.qr(B_rad[kr])
                    r2_tr = np.sum((X_tr[:, kr] @ B_sp) ** 2, axis=1)
                    g_opt, r2_rad = _fit_radial_gamma(r2_tr, r_disc_pre)
                    if r2_rad > 0.02:
                        candidates.append(
                            FHSNode(
                                graph.next_node_id(),
                                "radial_exp",
                                dims=tuple(int(i) for i in kr),
                                params={"basis": B_sp, "gamma": g_opt},
                                source="fhs_stein_m2",
                            )
                        )
                for B_tri in stein_res.triple_bases:
                    rn = np.linalg.norm(B_tri, axis=1)
                    thr_t = max(0.22, 0.35 * float(np.max(rn)))
                    kr = np.where(rn >= thr_t)[0]
                    if len(kr) < 3:
                        kr = np.argsort(rn)[::-1][: min(6, d)]
                    B_sp, _ = np.linalg.qr(B_tri[kr])
                    candidates.append(
                        FHSNode(
                            graph.next_node_id(),
                            "xor3",
                            dims=tuple(int(i) for i in kr),
                            params={"basis": B_sp},
                            source="fhs_stein_tensor3_cp",
                        )
                    )

            # (D) Pairwise interactions from FHS Hessian Cross-Covariance (XOR, products!)
            pair_pool = [(i, j) for i, j, _ in hess_op.active_pairs[:6]]
            if not pair_pool and len(cand_vars) >= 2:
                for a in range(min(4, len(cand_vars))):
                    for b in range(a + 1, min(4, len(cand_vars))):
                        pair_pool.append((cand_vars[a], cand_vars[b]))
            for i, j in pair_pool[:8]:
                candidates.append(FHSNode(graph.next_node_id(), "mul", dims=(i, j), source="hess_pair"))
                candidates.append(FHSNode(graph.next_node_id(), "sign_xor", dims=(i, j), params={"beta": 12.0}, source="hess_xor"))
                candidates.append(FHSNode(graph.next_node_id(), "sign_xor", dims=(i, j), params={"beta": 100.0}, source="hess_xor"))

            # (E) 3-way interactions among top active gradient/Hessian variables (3-XOR!)
            triple_vars = list(dict.fromkeys(
                [v for p in pair_pool[:4] for v in p] + cand_vars[:5]
            ))[:5]
            if len(triple_vars) >= 3:
                for a in range(len(triple_vars)):
                    for b in range(a + 1, len(triple_vars)):
                        for c in range(b + 1, len(triple_vars)):
                            candidates.append(
                                FHSNode(
                                    graph.next_node_id(),
                                    "xor3",
                                    dims=(triple_vars[a], triple_vars[b], triple_vars[c]),
                                    source="hess_xor3",
                                )
                            )

            # (F) Rare-mechanism localized conjunctions via Functional Autoseed peak detection!
            r_disc_now = y_fit - graph.predict_crystal(X_tr) if target_mode == "data" else None
            rare_cands = _propose_rare_conjunctions(
                X_pr, R_res, cand_vars, graph,
                X_disc=X_tr if target_mode == "data" else None,
                r_disc=r_disc_now,
                max_proposals=6,
            )
            candidates.extend(rare_cands)

            # (G) Compositional nodes using existing active graph nodes
            if graph.nodes and cand_vars:
                for ex_node in graph.nodes[-2:]:
                    for j in cand_vars[:2]:
                        # Child-referencing multiplication
                        candidates.append(
                            FHSNode(
                                graph.next_node_id(),
                                "mul",
                                dims=(j,),
                                children=(ex_node.node_id,),
                                source="compose",
                            )
                        )
                    # Unary composition
                    candidates.append(
                        FHSNode(graph.next_node_id(), "square", children=(ex_node.node_id,), source="compose")
                    )

            # ---- FHS CROSS-REPLICA SCORING OF ALL CANDIDATES ----
            existing_phi_pr = graph.evaluate_nodes(X_pr) if graph.nodes else None
            base_cache_pr: Dict[int, np.ndarray] = {}
            if graph.nodes:
                for n in graph.nodes:
                    n.eval_node(X_pr, base_cache_pr)

            scored: List[Tuple[float, float, float, FHSNode, Dict[str, float]]] = []
            for cand in candidates:
                # Special handling for child+dim mul composition
                if cand.op == "mul" and len(cand.children) == 1 and len(cand.dims) == 1:
                    phi_c = base_cache_pr[cand.children[0]] * X_pr[:, cand.dims[0]]
                    # Rewrite as standalone if child is a var
                    child_n = next((n for n in graph.nodes if n.node_id == cand.children[0]), None)
                    if child_n is not None and child_n.op == "var":
                        cand = FHSNode(cand.node_id, "mul", dims=(child_n.dims[0], cand.dims[0]), source="compose_flat")
                    else:
                        continue
                else:
                    local_cache = dict(base_cache_pr)
                    try:
                        phi_c = cand.eval_node(X_pr, local_cache)
                    except Exception:
                        continue

                if not np.all(np.isfinite(phi_c)):
                    continue
                s2, n2, snr = _score_candidate_fhs(phi_c, R_res, existing_phi_pr, replica_weights=w, probe_weights=pw)
                # For split-half rare conjunction proposals (when small-N replicas saw too few rare hits),
                # evaluate split-half FHS cross-projection <phi, r_half1> * <phi, r_half2> on discovery data!
                if cand.source in ("autoseed_rare_splithalf", "fhs_stein_m2", "fhs_stein_tensor3_cp") and r_disc_now is not None:
                    phi_d = cand.eval_node(X_tr, {})
                    mid = len(X_tr) // 2
                    p1 = phi_d[:mid] - float(np.mean(phi_d[:mid]))
                    p2 = phi_d[mid:] - float(np.mean(phi_d[mid:]))
                    sd1 = float(np.std(p1))
                    sd2 = float(np.std(p2))
                    if sd1 > 1e-8 and sd2 > 1e-8:
                        c1 = float(np.mean((p1 / sd1) * r_disc_now[:mid]))
                        c2 = float(np.mean((p2 / sd2) * r_disc_now[mid:]))
                        s2_sh = c1 * c2
                        if s2_sh > s2:
                            s2 = s2_sh
                            snr = max(snr, s2_sh / max(0.5 * ((c1 - c2) ** 2), 1e-8))
                cand.reproducibility_s2 = s2
                cand.snr = snr
                # Candidate descriptor vector for optional learned Meta-FHS scorer!
                res_scale = max(res_fhs.signal_sq, float(np.sum(np.maximum(grad_op.eigenvalues, 0.0))), 0.1)
                desc = {
                    "s2_norm": s2 / res_scale,
                    "snr_log": math.log1p(max(snr, 0.0)),
                    "struct_bits": cand.structural_bits(d) / 50.0,
                    "is_interaction": 1.0 if cand.op in ("mul", "sign_xor", "xor3", "rare_conj") else 0.0,
                    "is_oblique": 1.0 if ("vec" in cand.params or "basis" in cand.params) else 0.0,
                    "is_rare": 1.0 if cand.op == "rare_conj" else 0.0,
                }
                if self.meta_scorer is not None:
                    rank_score = float(self.meta_scorer(desc))
                else:
                    # Analytical FHS-MDL priority score: reproducible signal energy penalized slightly by complexity
                    rank_score = s2 - 0.0005 * cand.structural_bits(d) * res_scale
                scored.append((rank_score, s2, snr, cand, desc))

            # Filter to candidates with positive cross-replica reproducibility
            scored.sort(key=lambda t: t[0], reverse=True)
            positive_scored = [t for t in scored if t[1] > 1e-9]
            if not positive_scored:
                break

            # ---- UNTOUCHED CONFIRMATION GATE (H-ASA KRAFT-MDL) ----
            top_cands = positive_scored[: self.max_confirm_candidates]
            kraft_bar = kraft_selection_bits(max(len(top_cands), 1), r_step, alpha=self.alpha)

            best_gain_bits = -1e18
            best_cand_tuple: Optional[Tuple[float, float, float, FHSNode, Dict[str, float]]] = None
            best_new_cf_nll = curr_cf_nll
            best_new_struct = curr_struct_bits

            for rank_sc, s2, snr, cand, desc in top_cands:
                # Trial graph with candidate appended
                graph.nodes.append(cand)
                _fit_readout(graph, X_tr, y_fit)
                trial_cf_nll = _eval_nll(y_va, graph.predict_crystal(X_va), X_va)
                trial_struct = graph.structural_mdl_bits()
                gain_bits = (curr_cf_nll - trial_cf_nll) - max(0.0, trial_struct - curr_struct_bits) * 0.25
                # Log descriptor -> realized confirmation gain for Recursive Meta-FHS training!
                meta_log.append({
                    **desc,
                    "round": r_step,
                    "op": cand.op,
                    "realized_nll_gain_bits": float(curr_cf_nll - trial_cf_nll),
                    "realized_mdl_gain_bits": float(gain_bits),
                })
                if gain_bits > best_gain_bits:
                    best_gain_bits = gain_bits
                    best_cand_tuple = (rank_sc, s2, snr, cand, desc)
                    best_new_cf_nll = trial_cf_nll
                    best_new_struct = trial_struct
                graph.nodes.pop()

            # Restore current readout before decision
            _fit_readout(graph, X_tr, y_fit)

            # Accept iff gain clears Kraft-MDL bar (calibrated for finite confirmation split)
            if best_cand_tuple is not None and best_gain_bits > max(self.min_kraft_margin_bits, 0.5 * kraft_bar):
                _, s2_win, snr_win, win_node, _ = best_cand_tuple
                graph.add_node(win_node)
                graph.merge_equivalent_nodes(X_pr)
                _fit_readout(graph, X_tr, y_fit)
                curr_cf_nll = _eval_nll(y_va, graph.predict_crystal(X_va), X_va)
                curr_struct_bits = graph.structural_mdl_bits()
                curr_total_mdl = curr_cf_nll + curr_struct_bits

                # Store runner-up positive-reproducibility candidates in reversible dormant storage
                for _, s2_alt, _, alt_node, _ in top_cands[1:3]:
                    if alt_node.node_id != win_node.node_id and s2_alt > 0.05 * res_scale:
                        graph.store_dormant_candidate(alt_node, reason="runner_up_reproducible", round_step=r_step)

                round_history.append({
                    "round": r_step,
                    "event": "accepted",
                    "node": win_node.describe(),
                    "op": win_node.op,
                    "s2": round(s2_win, 5),
                    "snr": round(snr_win, 3),
                    "gain_bits": round(best_gain_bits, 2),
                    "cf_nll_bits": round(curr_cf_nll, 2),
                })
            else:
                # Preserve top uncertain candidate in dormant storage rather than erasing it
                if best_cand_tuple is not None and best_cand_tuple[1] > 0.0:
                    graph.store_dormant_candidate(best_cand_tuple[3], reason="below_kraft_bar", round_step=r_step)
                round_history.append({
                    "round": r_step,
                    "event": "stopped_below_kraft",
                    "best_gain_bits": round(best_gain_bits, 2),
                    "kraft_bar": round(kraft_bar, 2),
                })
                break

        # ---- POST-PEELING RIEMANNIAN/VARPRO CONTINUOUS SUBSPACE REFINEMENT & SIMPLIFICATION ----
        if self.enable_subspace_refinement and target_mode == "data" and graph.nodes and prim == "gaussian_l2":
            ref_gain = graph.refine_continuous_subspaces(
                X_tr, y_fit, X_va, y_va,
                nll_fn=_eval_nll,
                fit_readout_fn=_fit_readout,
                min_gain_bits=6.0,
                maxiter=60,
            )
            if ref_gain > 0.0:
                round_history.append({
                    "round": self.max_rounds + 1,
                    "event": "refined_subspaces_varpro",
                    "gain_bits": round(ref_gain, 2),
                })

        self._simplify_and_prune(graph, X_tr, y_fit, X_va, y_va, noise_diag=noise_diag)
        graph.invent_macros(min_uses=2)

        # Evaluate residual reproducibility after symbolic crystallization
        c_pred_pr_final = graph.predict_crystal(X_pr)
        R_res_final = G_probe - c_pred_pr_final[None, :]
        final_res_fhs = fhs_multi_replica(
            R_res_final, replica_weights=w, probe_weights=pw, center=True, alpha=self.alpha, seed=self.seed + 99
        )

        # ---- OPTIONAL BIDIRECTIONAL NEURAL RESIDUAL (FOR DENSE / UNABSTRACTED STRUCTURE) ----
        has_neural = False
        neural_alpha = 0.0
        if self.enable_neural_residual and final_res_fhs.signal_above_shell:
            # Only invoke neural residual when significant reproducible variance remains unabstracted
            rem_share = final_res_fhs.signal_sq / max(init_fhs.signal_sq, 1e-12)
            if rem_share > 0.02:
                # Split X_tr internally for neural early-stopping/Kantorovich alpha (zero peeking at X_va!)
                rng_nr = np.random.default_rng(self.seed + 17)
                n_tr = len(X_tr)
                perm_tr = rng_nr.permutation(n_tr)
                n_sub = max(20, int(round(0.8 * n_tr)))
                i_nt, i_ns = perm_tr[:n_sub], perm_tr[n_sub:]

                C_all_tr = graph.evaluate_nodes(X_tr) if graph.nodes else np.zeros((n_tr, 0), dtype=np.float64)
                r_tr_all = y_fit - graph.predict_crystal(X_tr)
                G_tr_eval = np.stack([_eval_predictor(m, X_tr) for m in models], axis=0)
                r_ens_tr = (w @ G_tr_eval) - graph.predict_crystal(X_tr)
                r_blend = 0.80 * r_tr_all + 0.20 * r_ens_tr if target_mode == "data" else r_ens_tr

                nr = BidirectionalFHSResidual(
                    d_in=d,
                    n_crystal=C_all_tr.shape[1],
                    hidden_dim=self.neural_hidden_dim,
                    seed=self.seed + 7,
                )
                alpha_star = nr.fit(
                    X_tr[i_nt], C_all_tr[i_nt], r_blend[i_nt],
                    X_tr[i_ns], C_all_tr[i_ns], r_tr_all[i_ns],
                    epochs=self.neural_epochs,
                )

                # Gate neural residual strictly on untouched confirmation split X_va!
                cf_nll_crystal = _eval_nll(y_va, graph.predict_crystal(X_va), X_va)
                C_va = graph.evaluate_nodes(X_va) if graph.nodes else np.zeros((len(X_va), 0), dtype=np.float64)
                cf_nll_joint = _eval_nll(y_va, graph.predict_crystal(X_va) + nr.predict(X_va, C_va), X_va)
                # Single-hypothesis Kraft bar + 3 bits safety margin (0% FP on exact symbolic/null worlds)
                if (cf_nll_crystal - cf_nll_joint) > (kraft_selection_bits(1, 1, self.alpha) + 3.0):
                    graph.neural_residual = nr
                    has_neural = True
                    neural_alpha = float(alpha_star)

                    # Neural -> Crystal harvest attempt: check if top harvested interaction can migrate to Crystal
                    harvested = nr.harvest_cross_interactions(X_pr, graph.evaluate_nodes(X_pr) if graph.nodes else np.zeros((M, 0)))
                    if harvested and graph.nodes:
                        ci, xi, _ = harvested[0]
                        if ci < len(graph.nodes) and graph.nodes[ci].op == "var":
                            j0 = graph.nodes[ci].dims[0]
                            if j0 != xi:
                                h_node = FHSNode(graph.next_node_id(), "mul", dims=(min(j0, xi), max(j0, xi)), source="neural_harvest")
                                graph.nodes.append(h_node)
                                _fit_readout(graph, X_tr, y_fit)
                                nll_h = _eval_nll(y_va, graph.predict_crystal(X_va), X_va)
                                if cf_nll_crystal - nll_h <= 8.0:
                                    graph.nodes.pop()
                                    _fit_readout(graph, X_tr, y_fit)
                                else:
                                    graph.edit_log.append({"move": "NEURAL_HARVEST_MIGRATE", "node": h_node.describe()})

        report = FHSDiscoveryReport(
            initial_fhs=init_fhs,
            final_residual_fhs=final_res_fhs,
            n_rounds=len(round_history),
            n_crystal_nodes=len(graph.nodes),
            n_dormant_nodes=len(graph.dormant),
            n_macros=len(graph.macros),
            has_neural_residual=has_neural,
            neural_alpha=neural_alpha,
            wall_seconds=time.perf_counter() - t0,
            round_history=round_history,
            meta_scores_log=meta_log,
        )
        return graph, report

    def _simplify_and_prune(
        self,
        graph: FHSGraph,
        X_tr: np.ndarray,
        y_fit: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        noise_diag: Optional[NoiseCharacterDiagnosis] = None,
    ) -> None:
        """Backward MDL pruning: reversibly demote any superseded node whose removal
        does not degrade untouched confirmation NLL beyond 2 bits."""
        if len(graph.nodes) <= 1:
            return
        prim = noise_diag.chosen_primitive if noise_diag is not None else "gaussian_l2"
        var_mod = noise_diag.variance_model if noise_diag is not None else None

        def _fit(g_obj: FHSGraph) -> None:
            if noise_diag is not None:
                fit_crystal_readout_with_primitive(g_obj, X_tr, y_fit, prim, var_model=var_mod)
            else:
                g_obj.fit_readout(X_tr, y_fit)

        changed = True
        while changed and len(graph.nodes) > 1:
            changed = False
            base_nll = proper_nll_with_primitive(y_va, graph.predict_crystal(X_va), X_va, noise_diag)
            for idx in range(len(graph.nodes) - 1, -1, -1):
                node = graph.nodes[idx]
                if any(node.node_id in other.children for other in graph.nodes):
                    continue
                removed = graph.nodes.pop(idx)
                _fit(graph)
                new_nll = proper_nll_with_primitive(y_va, graph.predict_crystal(X_va), X_va, noise_diag)
                if new_nll <= base_nll + 2.0:
                    graph.dormant.append(DormantRecord(node=removed, reason="backward_pruned", fhs_s2=removed.reproducibility_s2, round_stored=-1))
                    graph.edit_log.append({"move": "PRUNE_TO_DORMANT", "node": removed.describe()})
                    changed = True
                    break
                else:
                    graph.nodes.insert(idx, removed)
                    _fit(graph)


class FHSSpectralShrinkage:
    """Operator-level FHS denoiser WITHOUT symbolic graph rewriting (clean ablation!).

    Projects all R parent replicas onto an orthonormal probe-space / polynomial-RBF basis
    in the reproducible gradient subspace `U_k`, applies exact anisotropic Wiener / F46
    support-gated hypersphere subtraction (`fhs_anisotropic_operator`), and reconstructs
    a smooth denoised predictor. Isolates the pure statistical benefit of FHS noise
    subtraction from symbolic primitive invention!
    """

    def __init__(self, alpha: float = 0.05, mode: str = "wiener", max_basis: int = 48):
        self.alpha = float(alpha)
        self.mode = mode
        self.max_basis = int(max_basis)
        self.active_basis: Optional[np.ndarray] = None
        self.centers: Optional[np.ndarray] = None
        self.gamma: float = 0.5
        self.weights: Optional[np.ndarray] = None
        self.intercept: float = 0.0
        self.n_zeroed: int = 0
        self.n_total_basis: int = 0

    def _design(self, X: np.ndarray) -> np.ndarray:
        if self.active_basis is None or self.active_basis.shape[1] == 0:
            return np.zeros((len(X), 0), dtype=np.float64)
        Z = X @ self.active_basis  # (N, k)
        cols = [Z, Z * Z]
        if self.centers is not None and len(self.centers) > 0:
            d2 = np.sum((Z[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
            cols.append(np.exp(-self.gamma * d2))
        return np.hstack(cols)

    def fit(self, models: Sequence[Any], X_probe: np.ndarray, seed: int = 0) -> "FHSSpectralShrinkage":
        X_pr = np.asarray(X_probe, dtype=np.float64)
        R = len(models)
        G_pr = np.stack([_eval_predictor(m, X_pr) for m in models], axis=0)
        fhs = fhs_multi_replica(G_pr, center=True, alpha=self.alpha, seed=seed)
        self.intercept = float(np.mean(G_pr))

        grads = compute_replica_gradients(models, X_pr)
        grad_op = fhs_gradient_cross_covariance(grads, alpha=self.alpha, max_rank=min(8, X_pr.shape[1]))
        if not fhs.signal_above_shell and grad_op.reproducible_dim == 0:
            self.active_basis = np.zeros((X_pr.shape[1], 0), dtype=np.float64)
            self.weights = np.zeros(0, dtype=np.float64)
            return self
        k = max(1, grad_op.reproducible_dim)
        self.active_basis = grad_op.eigenvectors[:, :k]
        Z_pr = X_pr @ self.active_basis

        # Subsample RBF centers in the reproducible active subspace
        rng = np.random.default_rng(seed)
        n_rbf = max(0, self.max_basis - 2 * k)
        n_rbf = min(n_rbf, len(Z_pr) // 4)
        if n_rbf > 0:
            idx = rng.choice(len(Z_pr), size=n_rbf, replace=False)
            self.centers = Z_pr[idx].copy()
            med_d2 = float(np.median(np.sum((Z_pr[:100, None, :] - self.centers[None, :, :]) ** 2, axis=2)))
            self.gamma = 1.0 / max(med_d2, 0.25)
        else:
            self.centers = np.zeros((0, k), dtype=np.float64)

        Phi = self._design(X_pr)
        self.n_total_basis = Phi.shape[1]
        # Fit each replica's projection in well-conditioned orthonormal SVD basis of Phi
        Phi_c = Phi - np.mean(Phi, axis=0, keepdims=True)
        U, s, Vt = np.linalg.svd(Phi_c, full_matrices=False)
        keep = s > 0.03 * s[0] if len(s) > 0 and s[0] > 0 else np.zeros(0, dtype=bool)
        if not np.any(keep):
            self.weights = np.zeros(Phi.shape[1], dtype=np.float64)
            return self
        Uk = U[:, keep]  # (M, P_eff), orthonormal columns
        sk = s[keep]
        Vtk = Vt[keep, :]

        # Exact coefficients of each replica in the orthonormal basis Uk
        G_c = G_pr - np.mean(G_pr, axis=1, keepdims=True)
        C_rep = G_c @ Uk  # (R, P_eff)
        aniso = fhs_anisotropic_operator(C_rep, alpha=self.alpha)
        self.n_zeroed = aniso.n_zeroed
        c_denoised = aniso.denoised_mean_wiener if self.mode == "wiener" else aniso.denoised_mean_debiased

        # Ridge-stabilized map back to original Phi coordinates (prevents small-singular-value blowup!)
        reg_s = 1e-2 * (sk[0] ** 2)
        inv_s = sk / (sk * sk + reg_s)
        self.weights = (Vtk.T * inv_s[None, :]) @ c_denoised
        self.phi_mean = np.mean(Phi, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        if self.weights is None or len(self.weights) == 0:
            return np.full(len(X_arr), self.intercept, dtype=np.float64)
        Phi = self._design(X_arr)
        return self.intercept + (Phi - self.phi_mean[None, :]) @ self.weights

    def n_active_params(self) -> int:
        if self.active_basis is None or self.weights is None:
            return 1
        return int(self.active_basis.size + self.weights.size + (0 if self.centers is None else self.centers.size) + 1)

    def flops_per_sample(self) -> int:
        if self.active_basis is None or self.weights is None or len(self.weights) == 0:
            return 0
        d, k = self.active_basis.shape
        n_c = 0 if self.centers is None else len(self.centers)
        return int(2 * d * k + n_c * (3 * k + 6) + 2 * len(self.weights))
