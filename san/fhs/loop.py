"""Closed-Loop Iterative Functional Hypersphere Subtraction (`san.fhs.loop`).

Tests whether training on noisy data, running FHS to self-abstract explicit mechanisms,
peeling them off the noisy labels, injecting the discovered crystal abstractions into
fresh independent neural replicas, and looping can progressively unmask buried, weak,
and compositional mechanisms — WITHOUT falling into self-distillation echo chambers (F31).

Two strict anti-echo-chamber mechanisms enforce cross-replica independence across rounds:
  1. **Cross-Fitted Residual Peeling:** When constructing the peeled residual target for
     disjoint data partition `r`, crystal readout weights are fit on `D_disc \\ D_r` (out-of-fold)
     so fold `r`'s own noise never leaks into its residual target.
  2. **Raw-Label Grounding + Untouched Confirmation Kraft-MDL:** Every round's new replicas
     train on the peeled REAL noisy labels `y - f_crystal(x)` (NEVER on synthetic self-distilled
     teacher predictions!), and every proposed crystal addition must clear the anytime
     telescoping Kraft-MDL bar on untouched confirmation split `(X_cf, y_cf)`.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn

from san.guards.kraft import kraft_selection_bits
from san.fhs.theory import fhs_multi_replica
from san.fhs.operators import (
    _eval_predictor,
    compute_replica_gradients,
    fhs_gradient_cross_covariance,
)
from san.fhs.graph import FHSGraph, FHSNode
from san.fhs.discovery import FHSDirector
from san.fhs.noise_primitives import (
    NoiseCharacterDiagnosis,
    correlated_field_fhs_gate,
    cross_split_consistent_burst_gate,
    diagnose_noise_character,
    fit_crystal_readout_with_primitive,
    make_fixed_noise_diagnosis,
    median_of_means_fhs,
    proper_nll_with_primitive,
)


class _InjectedReplicaMLP(nn.Module):
    """Replica neural network operating on raw `x` PLUS standardized crystal features `phi(x)`.

    Exposes a standard `forward(x)` taking raw `x` (wrapping the deterministic crystal
    projection inside forward!) so function-space FHS (`compute_replica_gradients`,
    `fhs_gradient_cross_covariance`, `FHSDirector`) works seamlessly on raw `x`!
    """

    def __init__(
        self,
        d_in: int,
        crystal_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        c_mean: Optional[np.ndarray] = None,
        c_std: Optional[np.ndarray] = None,
        hidden: int = 64,
    ):
        super().__init__()
        self.d_in = int(d_in)
        self.crystal_fn = crystal_fn
        self.c_mean = c_mean
        self.c_std = c_std
        self.d_c = 0 if (c_mean is None) else len(c_mean)
        self.fc1 = nn.Linear(self.d_in + self.d_c, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        if self.d_c == 0 or self.crystal_fn is None:
            return x
        x_np = x.detach().cpu().numpy().astype(np.float64)
        c_np = self.crystal_fn(x_np)
        c_n = (c_np - self.c_mean[None, :]) / self.c_std[None, :]
        c_safe = 8.0 * np.tanh(c_n / 8.0)
        ct = torch.as_tensor(c_safe, dtype=x.dtype, device=x.device)
        return torch.cat([x, ct], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._augment(x)
        h = torch.nn.functional.gelu(self.fc1(z))
        h = torch.nn.functional.gelu(self.fc2(h))
        return self.out(h).squeeze(-1)


def _train_replica(
    model: nn.Module,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = 160,
    lr: float = 6e-3,
    weight_decay: float = 2e-3,
    seed: int = 0,
    loss_mode: str = "mse",  # "mse" | "huber" | "student_t" | "weighted_mse" | "weighted_student_t"
    sample_weights: Optional[np.ndarray] = None,
    robust_scale: float = 1.0,
    student_nu: float = 3.0,
    protected_mask: Optional[np.ndarray] = None,
) -> nn.Module:
    torch.manual_seed(seed)
    n = len(X_tr)
    n_es = max(16, int(round(0.15 * n)))
    xt = torch.as_tensor(X_tr[:-n_es], dtype=torch.float32)
    yt = torch.as_tensor(y_tr[:-n_es], dtype=torch.float32)
    xv = torch.as_tensor(X_tr[-n_es:], dtype=torch.float32)
    yv = torch.as_tensor(y_tr[-n_es:], dtype=torch.float32)

    wt = None
    wv = None
    if sample_weights is not None:
        sw = np.asarray(sample_weights, dtype=np.float32).ravel()
        wt = torch.as_tensor(sw[:-n_es] / max(float(np.mean(sw[:-n_es])), 1e-6), dtype=torch.float32)
        wv = torch.as_tensor(sw[-n_es:] / max(float(np.mean(sw[-n_es:])), 1e-6), dtype=torch.float32)

    pt = None
    pv = None
    if protected_mask is not None and len(protected_mask) == n:
        pm = np.asarray(protected_mask, dtype=bool).ravel()
        if np.any(pm):
            pt = torch.as_tensor(pm[:-n_es], dtype=torch.bool)
            pv = torch.as_tensor(pm[-n_es:], dtype=torch.bool)

    scale = max(float(robust_scale), 0.20)
    nu = max(float(student_nu), 2.1)

    def _loss_fn(
        pred: torch.Tensor,
        target: torch.Tensor,
        w_t: Optional[torch.Tensor],
        p_t: Optional[torch.Tensor],
        ep_i: int,
    ) -> torch.Tensor:
        if loss_mode == "weighted_mse" and w_t is not None:
            return torch.mean(w_t * ((pred - target) ** 2))
        if loss_mode == "weighted_student_t" and w_t is not None:
            # Precision-whitened Student-t NLL: z_i = sqrt(w_i) * (pred_i - target_i) / scale
            sqrt_w = torch.sqrt(torch.clamp(w_t, min=1e-5))
            z = sqrt_w * (pred - target)
            if ep_i < max(15, epochs // 4):
                per_el = torch.nn.functional.huber_loss(z, torch.zeros_like(z), delta=1.35 * scale, reduction="none")
            else:
                z2 = (z / scale) ** 2
                per_el = 0.5 * (nu + 1.0) * torch.log1p(z2 / nu)
            if p_t is not None:
                # Cross-split-verified rare bursts keep bounded quadratic sensitivity instead of redescending!
                quad_el = 0.5 * torch.clamp((z / scale) ** 2, max=36.0)
                per_el = torch.where(p_t, quad_el, per_el)
            return torch.mean(per_el)
        if loss_mode == "huber":
            return torch.nn.functional.huber_loss(pred, target, delta=1.35 * scale)
        if loss_mode == "student_t":
            # Warm up with convex Huber for 25% of epochs, then redescending Student-t NLL
            # so extreme 15-sigma impulsive spikes receive near-zero gradient!
            if ep_i < max(15, epochs // 4):
                per_el = torch.nn.functional.huber_loss(pred, target, delta=1.35 * scale, reduction="none")
            else:
                z2 = ((pred - target) / scale) ** 2
                per_el = 0.5 * (nu + 1.0) * torch.log1p(z2 / nu)
            if p_t is not None:
                quad_el = 0.5 * torch.clamp(((pred - target) / scale) ** 2, max=36.0)
                per_el = torch.where(p_t, quad_el, per_el)
            return torch.mean(per_el)
        return torch.mean((pred - target) ** 2)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_v = float("inf")
    best_st = None
    for ep in range(int(epochs)):
        model.train()
        opt.zero_grad()
        loss = _loss_fn(model(xt), yt, wt, pt, ep)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if (ep + 1) % 6 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                # Always validate with the terminal loss metric for early stopping
                vl = float(_loss_fn(model(xv), yv, wv, pv, epochs).item())
            if vl < best_v:
                best_v = vl
                best_st = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    return model


@dataclass
class LoopRoundTelemetry:
    round_idx: int
    residual_signal_sq: float
    residual_noise_sq: float
    residual_above_shell: bool
    nodes_added: List[str]
    total_nodes: int
    cf_rmse: float
    cf_nll_bits: float
    noise_primitive: str = "gaussian_l2"
    stopped_reason: Optional[str] = None


class IterativeFHSLoop:
    """Closed-loop noisy-data training -> noise-character diagnosis -> FHS self-abstraction ->
    cross-fitted peeling -> crystal feature injection -> fresh replica retraining."""

    def __init__(
        self,
        n_outer_rounds: int = 3,
        n_replicas: int = 4,
        replica_hidden: int = 64,
        replica_epochs: int = 160,
        inner_max_rounds: int = 4,
        inject_crystal_features: bool = True,
        cross_fit_peeling: bool = True,
        noise_primitive: str = "gaussian_l2",  # "auto" | "gaussian_l2" | "student_t_robust" | "heteroscedastic_precision" | "compound_hetero_t" | "skewed_mean_preserving" | "correlated_field"
        enable_cross_split_burst_gate: bool = True,
        alpha: float = 0.05,
        seed: int = 0,
    ):
        self.n_outer_rounds = int(n_outer_rounds)
        self.n_replicas = int(n_replicas)
        self.replica_hidden = int(replica_hidden)
        self.replica_epochs = int(replica_epochs)
        self.inner_max_rounds = int(inner_max_rounds)
        self.inject_crystal_features = bool(inject_crystal_features)
        self.cross_fit_peeling = bool(cross_fit_peeling)
        self.noise_primitive = str(noise_primitive)
        self.enable_cross_split_burst_gate = bool(enable_cross_split_burst_gate)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.last_noise_diagnosis: Optional[NoiseCharacterDiagnosis] = None

    def _diagnose_noise_oof(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        splits: List[np.ndarray],
    ) -> NoiseCharacterDiagnosis:
        """Leak-free out-of-split noise character diagnosis strictly on `(X_disc, y_disc)`.

        Uses 2 fast Huber-loss diagnostic MLPs trained on complementary halves of `splits`
        so every split `sp` is predicted out-of-split (immune to 15-sigma spikes and preserving
        within-split spatial correlation of random fields!).
        """
        if self.noise_primitive not in ("auto", "heteroscedastic_precision", "compound_hetero_t"):
            return make_fixed_noise_diagnosis(self.noise_primitive)

        d = X_tr.shape[1]
        n_sp = len(splits)
        half = max(1, n_sp // 2)
        idx_a = np.concatenate(splits[:half])
        idx_b = np.concatenate(splits[half:])
        mad_y = max(1.4826 * float(np.median(np.abs(y_tr - float(np.median(y_tr))))), 0.3)

        m_a = _InjectedReplicaMLP(d_in=d, hidden=64)
        m_b = _InjectedReplicaMLP(d_in=d, hidden=64)
        _train_replica(
            m_a, X_tr[idx_a], y_tr[idx_a],
            epochs=130, lr=7e-3, weight_decay=2e-3, seed=7000 + self.seed,
            loss_mode="student_t", robust_scale=mad_y, student_nu=2.6,
        )
        _train_replica(
            m_b, X_tr[idx_b], y_tr[idx_b],
            epochs=130, lr=7e-3, weight_decay=2e-3, seed=7001 + self.seed,
            loss_mode="student_t", robust_scale=mad_y, student_nu=2.6,
        )
        oof = np.zeros(len(y_tr), dtype=np.float64)
        oof[idx_b] = _eval_predictor(m_a, X_tr[idx_b])
        oof[idx_a] = _eval_predictor(m_b, X_tr[idx_a])
        r_oof = y_tr - oof

        if self.noise_primitive == "auto":
            return diagnose_noise_character(X_tr, r_oof, splits=splits)
        return make_fixed_noise_diagnosis(self.noise_primitive, X_disc=X_tr, residuals_disc=r_oof)

    def _cross_fitted_crystal_preds(
        self,
        graph: FHSGraph,
        X_disc: np.ndarray,
        y_disc: np.ndarray,
        splits: List[np.ndarray],
        noise_diag: Optional[NoiseCharacterDiagnosis] = None,
    ) -> np.ndarray:
        """Compute out-of-fold crystal predictions for each disjoint partition r so fold r's
        label noise does NOT contaminate its own peeled residual target!"""
        import copy

        n = len(X_disc)
        prim = noise_diag.chosen_primitive if noise_diag is not None else "gaussian_l2"
        var_mod = noise_diag.variance_model if noise_diag is not None else None
        if not graph.nodes:
            if prim in ("student_t_robust", "compound_hetero_t"):
                return np.full(n, float(np.median(y_disc)), dtype=np.float64)
            return np.full(n, float(np.mean(y_disc)), dtype=np.float64)
        if not self.cross_fit_peeling:
            return graph.predict_crystal(X_disc)

        oof = np.zeros(n, dtype=np.float64)
        g_tmp = copy.deepcopy(graph)
        for idx_r in splits:
            mask_tr = np.ones(n, dtype=bool)
            mask_tr[idx_r] = False
            fit_crystal_readout_with_primitive(
                g_tmp, X_disc[mask_tr], y_disc[mask_tr], prim, var_model=var_mod
            )
            oof[idx_r] = g_tmp.predict_crystal(X_disc[idx_r])
        return oof

    def fit(
        self,
        X_disc: np.ndarray,
        y_disc: np.ndarray,
        X_cf: np.ndarray,
        y_cf: np.ndarray,
        X_probe: np.ndarray,
    ) -> Tuple[FHSGraph, List[LoopRoundTelemetry], List[FHSGraph]]:
        """Run the closed FHS self-abstraction loop and return:
          - final `FHSGraph`,
          - per-round telemetry list,
          - list of snapshot graphs after each outer round (for exact learning-curve evaluation!).
        """
        import copy

        X_tr = np.asarray(X_disc, dtype=np.float64)
        y_tr = np.asarray(y_disc, dtype=np.float64).ravel()
        X_va = np.asarray(X_cf, dtype=np.float64)
        y_va = np.asarray(y_cf, dtype=np.float64).ravel()
        X_pr = np.asarray(X_probe, dtype=np.float64)
        d = X_tr.shape[1]

        splits = [arr for arr in np.array_split(np.arange(len(X_tr)), self.n_replicas)]
        noise_diag = self._diagnose_noise_oof(X_tr, y_tr, splits)
        self.last_noise_diagnosis = noise_diag
        prim = noise_diag.chosen_primitive
        var_mod = noise_diag.variance_model
        pw_pr = (
            var_mod.precision_weights(X_pr)
            if (prim in ("heteroscedastic_precision", "compound_hetero_t") and var_mod is not None)
            else None
        )

        master_graph = FHSGraph(d_in=d)
        fit_crystal_readout_with_primitive(master_graph, X_tr, y_tr, prim, var_model=var_mod)

        curr_cf_nll = proper_nll_with_primitive(y_va, master_graph.predict_crystal(X_va), X_va, noise_diag)
        telemetry: List[LoopRoundTelemetry] = []
        snapshots: List[FHSGraph] = []
        prot_mask = np.zeros(len(X_tr), dtype=bool)

        for outer_t in range(self.n_outer_rounds):
            # 1. Compute cross-fitted peeled residual targets on discovery & confirmation splits
            if master_graph.nodes:
                oof_pred = self._cross_fitted_crystal_preds(master_graph, X_tr, y_tr, splits, noise_diag=noise_diag)
                r_tr = y_tr - oof_pred
                r_va = y_va - master_graph.predict_crystal(X_va)
                # Closed-loop Noise Refinement: after Round 0 peels dominant signal, re-diagnose
                # noise on the cleaner peeled residual so unmodeled signal cannot mask sigma(x)!
                if outer_t == 1 and self.noise_primitive == "auto":
                    refined_diag = diagnose_noise_character(X_tr, r_tr, splits=splits)
                    # Upgrade to heteroscedastic/compound if peeled residuals cleanly expose sigma(x)!
                    if refined_diag.chosen_primitive in ("heteroscedastic_precision", "compound_hetero_t"):
                        noise_diag = refined_diag
                        self.last_noise_diagnosis = noise_diag
                        prim = noise_diag.chosen_primitive
                        var_mod = noise_diag.variance_model
                        pw_pr = var_mod.precision_weights(X_pr) if var_mod is not None else None
                        fit_crystal_readout_with_primitive(
                            master_graph, X_tr, y_tr, prim, var_model=var_mod,
                            protected_mask=prot_mask if np.any(prot_mask) else None,
                        )
                        curr_cf_nll = proper_nll_with_primitive(y_va, master_graph.predict_crystal(X_va), X_va, noise_diag)
                        oof_pred = self._cross_fitted_crystal_preds(master_graph, X_tr, y_tr, splits, noise_diag=noise_diag)
                        r_tr = y_tr - oof_pred
                        r_va = y_va - master_graph.predict_crystal(X_va)
            else:
                r_tr = y_tr.copy()
                r_va = y_va.copy()

            # Cross-Split Consistency-Gated Rare-Burst Detection (Wall 6):
            # Strictly on (X_tr, r_tr, splits) — separates genuine rare replicating mechanisms
            # (e.g., 2% dimers M11*M12, M13*M14) from random non-replicating impulsive spikes!
            burst_cands: List[FHSNode] = []
            if self.enable_cross_split_burst_gate and prim in ("student_t_robust", "compound_hetero_t"):
                burst_res = cross_split_consistent_burst_gate(X_tr, r_tr, splits, var_model=var_mod)
                if burst_res.n_protected > 0:
                    prot_mask |= burst_res.protected_mask
                for j_b, k_b, thr_j, thr_k, s2_b in burst_res.verified_pairs:
                    burst_cands.append(FHSNode(
                        master_graph.next_node_id(), "mul", dims=(j_b, k_b),
                        reproducibility_s2=s2_b, source="cross_split_rare_burst",
                    ))
                    burst_cands.append(FHSNode(
                        master_graph.next_node_id(), "rare_conj", dims=(j_b, k_b),
                        params={"c0": thr_j, "c1": thr_k, "s0": 1.0, "s1": 1.0, "beta": 60.0},
                        reproducibility_s2=s2_b, source="cross_split_rare_burst",
                    ))
                for j_b, thr_j, s2_b in burst_res.verified_singles:
                    burst_cands.append(FHSNode(
                        master_graph.next_node_id(), "relu_pos", dims=(j_b,),
                        params={"thresh": thr_j}, reproducibility_s2=s2_b, source="cross_split_rare_burst",
                    ))

            # Prepare Crystal -> Neural feature injection from current master_graph
            c_fn = None
            c_mean = None
            c_std = None
            if self.inject_crystal_features and master_graph.nodes:
                g_snap = copy.deepcopy(master_graph)
                c_tr = g_snap.evaluate_nodes(X_tr)
                c_fn = g_snap.evaluate_nodes
                c_mean = np.mean(c_tr, axis=0)
                c_std = np.maximum(np.std(c_tr, axis=0), 1e-6)

            # Determine matched PyTorch training loss for this noise primitive
            if prim == "compound_hetero_t" and var_mod is not None:
                loss_mode = "weighted_student_t"
                w_all = var_mod.precision_weights(X_tr)
                z_tr = np.sqrt(w_all) * r_tr
                r_scale = max(1.4826 * float(np.median(np.abs(z_tr - float(np.median(z_tr))))), 0.20)
            elif prim in ("student_t_robust", "compound_hetero_t"):
                loss_mode = "student_t"
                r_scale = max(1.4826 * float(np.median(np.abs(r_tr - float(np.median(r_tr))))), 0.25)
            elif prim == "heteroscedastic_precision" and var_mod is not None:
                loss_mode = "weighted_mse"
                r_scale = 1.0
            else:
                loss_mode = "mse"
                r_scale = 1.0

            # 2. Train R fresh independent neural replicas on disjoint partitions of the PEELED noisy residual!
            reps: List[nn.Module] = []
            has_prot = bool(np.any(prot_mask))
            for r_idx, sp in enumerate(splits):
                rep_seed = 1000 * self.seed + 100 * outer_t + r_idx
                mod = _InjectedReplicaMLP(
                    d_in=d,
                    crystal_fn=c_fn,
                    c_mean=c_mean,
                    c_std=c_std,
                    hidden=self.replica_hidden,
                )
                sw_sp = (
                    var_mod.precision_weights(X_tr[sp])
                    if (loss_mode in ("weighted_mse", "weighted_student_t") and var_mod is not None)
                    else None
                )
                _train_replica(
                    mod, X_tr[sp], r_tr[sp],
                    epochs=self.replica_epochs, lr=6e-3, weight_decay=2e-3, seed=rep_seed,
                    loss_mode=loss_mode, sample_weights=sw_sp,
                    robust_scale=r_scale, student_nu=noise_diag.estimated_nu,
                    protected_mask=prot_mask[sp] if has_prot else None,
                )
                reps.append(mod)

            # 3. Audit residual replicas via matched-primitive FHS on independent probes X_probe
            G_pr = np.stack([_eval_predictor(m, X_pr) for m in reps], axis=0)
            res_fhs = fhs_multi_replica(G_pr, probe_weights=pw_pr, center=True, alpha=self.alpha, seed=self.seed + outer_t)
            res_active = bool(res_fhs.signal_above_shell)
            if prim in ("student_t_robust", "compound_hetero_t"):
                mom = median_of_means_fhs(G_pr, probe_weights=pw_pr, alpha=self.alpha, seed=self.seed + outer_t)
                res_active = bool(res_active and mom["signal_above_shell"])
            elif prim == "correlated_field":
                cf_g = correlated_field_fhs_gate(G_pr, noise_diag.spatial_autocorr, alpha=self.alpha)
                res_active = bool(cf_g["signal_above_shell"])

            grads_pr = compute_replica_gradients(reps, X_pr, fd_eps=2e-3)
            grad_op = fhs_gradient_cross_covariance(grads_pr, probe_weights=pw_pr, alpha=self.alpha, max_rank=6)

            has_stein_loop = False
            if not res_active and grad_op.reproducible_dim == 0 and not burst_cands and d >= 3:
                from san.fhs.operators import fhs_stein_data_subspaces
                st_l = fhs_stein_data_subspaces(X_tr, r_tr, alpha=self.alpha, seed=self.seed + 19 * outer_t)
                has_stein_loop = bool(st_l.radial_bases or st_l.triple_bases)

            if not res_active and grad_op.reproducible_dim == 0 and not burst_cands and not has_stein_loop:
                telemetry.append(LoopRoundTelemetry(
                    round_idx=outer_t,
                    residual_signal_sq=round(res_fhs.signal_sq, 5),
                    residual_noise_sq=round(res_fhs.noise_sq, 5),
                    residual_above_shell=False,
                    nodes_added=[],
                    total_nodes=len(master_graph.nodes),
                    cf_rmse=round(float(np.sqrt(np.mean((y_va - master_graph.predict_crystal(X_va)) ** 2))), 5),
                    cf_nll_bits=round(curr_cf_nll, 2),
                    noise_primitive=prim,
                    stopped_reason="residual_inside_noise_hypersphere",
                ))
                snapshots.append(copy.deepcopy(master_graph))
                break

            # 4. Run FHSDirector on the fresh peeled-residual replicas with matched noise_diag
            delta_nodes_clean: List[FHSNode] = []
            if res_active or grad_op.reproducible_dim > 0 or has_stein_loop:
                director = FHSDirector(
                    max_rounds=self.inner_max_rounds,
                    alpha=self.alpha,
                    enable_neural_residual=False,
                    seed=self.seed + 31 * outer_t,
                )
                delta_graph, _ = director.reconstruct(
                    reps, X_pr, X_tr, r_tr, X_va, r_va,
                    target_mode="data",
                    noise_diag=noise_diag,
                )
                delta_nodes_clean = list(delta_graph.nodes)

            # 5. Also check direct compositions of existing crystal nodes (sin(c_a), c_a * x_j)
            extra_cands: List[FHSNode] = list(burst_cands)
            if master_graph.nodes and (res_active or grad_op.reproducible_dim > 0):
                from san.fhs.discovery import _fit_1d_sin_params, _score_candidate_fhs

                existing_c_pr = master_graph.evaluate_nodes(X_pr)
                r_bar_pr = np.mean(G_pr, axis=0)
                top_vars = [int(j) for j in np.argsort(grad_op.var_signal_sq)[::-1][:4] if grad_op.var_signal_sq[j] > 0]
                for idx_n, ex_n in enumerate(master_graph.nodes[:3]):
                    z_pr = existing_c_pr[:, idx_n]
                    w_s, p_s, r2_s = _fit_1d_sin_params(z_pr, r_bar_pr)
                    if r2_s > 0.04:
                        cand_sin = FHSNode(
                            master_graph.next_node_id(), "sin",
                            children=(ex_n.node_id,),
                            params={"freq": w_s, "phase": p_s},
                            source="loop_compose_sin",
                        )
                        s2_c, _, _ = _score_candidate_fhs(np.sin(w_s * z_pr + p_s), G_pr, None, probe_weights=pw_pr)
                        if s2_c > 0.02 * max(res_fhs.signal_sq, 0.1):
                            extra_cands.append(cand_sin)
                    for j in top_vars[:3]:
                        cand_mul = FHSNode(
                            master_graph.next_node_id(), "mul",
                            dims=(j,),
                            children=(ex_n.node_id,),
                            source="loop_compose_mul",
                        )
                        phi_m = z_pr * X_pr[:, j]
                        s2_m, _, _ = _score_candidate_fhs(phi_m, G_pr, None, probe_weights=pw_pr)
                        if s2_m > 0.02 * max(res_fhs.signal_sq, 0.1):
                            extra_cands.append(cand_mul)

            # 6. Gate every newly proposed node strictly on untouched X_cf using matched proper NLL!
            proposed_nodes = []
            for dn in delta_nodes_clean:
                if not dn.children:
                    dn_copy = copy.deepcopy(dn)
                    dn_copy.node_id = master_graph.next_node_id()
                    proposed_nodes.append(dn_copy)
            proposed_nodes.extend(extra_cands)

            nodes_added_desc: List[str] = []
            kraft_outer = kraft_selection_bits(max(len(proposed_nodes), 1), outer_t + 1, alpha=self.alpha)
            prot_arg = prot_mask if np.any(prot_mask) else None

            for cand in proposed_nodes:
                added_helper = False
                cand_to_add = cand
                if cand.op == "mul" and len(cand.children) == 1 and len(cand.dims) == 1:
                    var_node = next((n for n in master_graph.nodes if n.op == "var" and n.dims == cand.dims), None)
                    if var_node is None:
                        var_node = FHSNode(master_graph.next_node_id(), "var", dims=cand.dims, source="loop_helper_var")
                        master_graph.nodes.append(var_node)
                        added_helper = True
                    cand_to_add = FHSNode(
                        master_graph.next_node_id(), "mul",
                        children=(cand.children[0], var_node.node_id),
                        source=cand.source,
                    )
                else:
                    cand_to_add = copy.deepcopy(cand)
                    cand_to_add.node_id = master_graph.next_node_id()

                master_graph.nodes.append(cand_to_add)
                fit_crystal_readout_with_primitive(
                    master_graph, X_tr, y_tr, prim, var_model=var_mod, protected_mask=prot_arg
                )
                trial_nll = proper_nll_with_primitive(y_va, master_graph.predict_crystal(X_va), X_va, noise_diag)
                gain_bits = curr_cf_nll - trial_nll
                if gain_bits > max(2.0, 0.5 * kraft_outer):
                    curr_cf_nll = trial_nll
                    nodes_added_desc.append(cand_to_add.describe())
                else:
                    master_graph.nodes.pop()
                    if added_helper:
                        master_graph.nodes.pop()
                    fit_crystal_readout_with_primitive(
                        master_graph, X_tr, y_tr, prim, var_model=var_mod, protected_mask=prot_arg
                    )

            if nodes_added_desc:
                master_graph.merge_equivalent_nodes(X_pr)
                fit_crystal_readout_with_primitive(
                    master_graph, X_tr, y_tr, prim, var_model=var_mod, protected_mask=prot_arg
                )
                master_graph.invent_macros(min_uses=2)
                curr_cf_nll = proper_nll_with_primitive(y_va, master_graph.predict_crystal(X_va), X_va, noise_diag)

            cf_rmse_now = float(np.sqrt(np.mean((y_va - master_graph.predict_crystal(X_va)) ** 2)))
            stopped = None if nodes_added_desc else "no_new_node_cleared_kraft"
            telemetry.append(LoopRoundTelemetry(
                round_idx=outer_t,
                residual_signal_sq=round(res_fhs.signal_sq, 5),
                residual_noise_sq=round(res_fhs.noise_sq, 5),
                residual_above_shell=bool(res_active or grad_op.reproducible_dim > 0 or bool(burst_cands)),
                nodes_added=nodes_added_desc,
                total_nodes=len(master_graph.nodes),
                cf_rmse=round(cf_rmse_now, 5),
                cf_nll_bits=round(curr_cf_nll, 2),
                noise_primitive=prim,
                stopped_reason=stopped,
            ))
            snapshots.append(copy.deepcopy(master_graph))
            if stopped is not None:
                break

        return master_graph, telemetry, snapshots
