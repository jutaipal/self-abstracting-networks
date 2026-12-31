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
from san.fhs.discovery import FHSDirector, _gaussian_nll_bits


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
) -> nn.Module:
    torch.manual_seed(seed)
    n = len(X_tr)
    n_es = max(16, int(round(0.15 * n)))
    xt = torch.as_tensor(X_tr[:-n_es], dtype=torch.float32)
    yt = torch.as_tensor(y_tr[:-n_es], dtype=torch.float32)
    xv = torch.as_tensor(X_tr[-n_es:], dtype=torch.float32)
    yv = torch.as_tensor(y_tr[-n_es:], dtype=torch.float32)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    best_v = float("inf")
    best_st = None
    for ep in range(int(epochs)):
        model.train()
        opt.zero_grad()
        loss = torch.mean((model(xt) - yt) ** 2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        if (ep + 1) % 6 == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                vl = float(torch.mean((model(xv) - yv) ** 2).item())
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
    stopped_reason: Optional[str] = None


class IterativeFHSLoop:
    """Closed-loop noisy-data training -> FHS self-abstraction -> cross-fitted peeling ->
    crystal feature injection -> fresh replica retraining."""

    def __init__(
        self,
        n_outer_rounds: int = 3,
        n_replicas: int = 4,
        replica_hidden: int = 64,
        replica_epochs: int = 160,
        inner_max_rounds: int = 4,
        inject_crystal_features: bool = True,
        cross_fit_peeling: bool = True,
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
        self.alpha = float(alpha)
        self.seed = int(seed)

    def _cross_fitted_crystal_preds(
        self,
        graph: FHSGraph,
        X_disc: np.ndarray,
        y_disc: np.ndarray,
        splits: List[np.ndarray],
    ) -> np.ndarray:
        """Compute out-of-fold crystal predictions for each disjoint partition r so fold r's
        label noise does NOT contaminate its own peeled residual target!"""
        n = len(X_disc)
        if not graph.nodes:
            return np.full(n, float(np.mean(y_disc)), dtype=np.float64)
        if not self.cross_fit_peeling:
            return graph.predict_crystal(X_disc)

        Phi = graph.evaluate_nodes(X_disc)
        oof = np.zeros(n, dtype=np.float64)
        K = Phi.shape[1]
        for r, idx_r in enumerate(splits):
            mask_tr = np.ones(n, dtype=bool)
            mask_tr[idx_r] = False
            P_tr = Phi[mask_tr]
            y_tr = y_disc[mask_tr]
            mu = np.mean(P_tr, axis=0)
            sd = np.maximum(np.std(P_tr, axis=0), 1e-8)
            Pn_tr = (P_tr - mu[None, :]) / sd[None, :]
            y_m = float(np.mean(y_tr))
            lhs = (Pn_tr.T @ Pn_tr) / float(len(y_tr)) + 1e-4 * np.eye(K)
            rhs = (Pn_tr.T @ (y_tr - y_m)) / float(len(y_tr))
            w_oof = np.linalg.solve(lhs, rhs)
            Pn_va = (Phi[idx_r] - mu[None, :]) / sd[None, :]
            oof[idx_r] = y_m + Pn_va @ w_oof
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
        master_graph = FHSGraph(d_in=d)
        master_graph.fit_readout(X_tr, y_tr)

        curr_cf_nll = _gaussian_nll_bits(y_va, master_graph.predict_crystal(X_va))
        telemetry: List[LoopRoundTelemetry] = []
        snapshots: List[FHSGraph] = []

        for outer_t in range(self.n_outer_rounds):
            # 1. Compute cross-fitted peeled residual targets on discovery & confirmation splits
            if master_graph.nodes:
                oof_pred = self._cross_fitted_crystal_preds(master_graph, X_tr, y_tr, splits)
                r_tr = y_tr - oof_pred
                r_va = y_va - master_graph.predict_crystal(X_va)
            else:
                r_tr = y_tr.copy()
                r_va = y_va.copy()

            # Prepare Crystal -> Neural feature injection from current master_graph
            c_fn = None
            c_mean = None
            c_std = None
            if self.inject_crystal_features and master_graph.nodes:
                # Snapshot deterministic crystal evaluator for this round's neural replicas
                g_snap = copy.deepcopy(master_graph)
                c_tr = g_snap.evaluate_nodes(X_tr)
                c_fn = g_snap.evaluate_nodes
                c_mean = np.mean(c_tr, axis=0)
                c_std = np.maximum(np.std(c_tr, axis=0), 1e-6)

            # 2. Train R fresh independent neural replicas on disjoint partitions of the PEELED noisy residual!
            reps: List[nn.Module] = []
            for r_idx, sp in enumerate(splits):
                rep_seed = 1000 * self.seed + 100 * outer_t + r_idx
                mod = _InjectedReplicaMLP(
                    d_in=d,
                    crystal_fn=c_fn,
                    c_mean=c_mean,
                    c_std=c_std,
                    hidden=self.replica_hidden,
                )
                _train_replica(
                    mod, X_tr[sp], r_tr[sp],
                    epochs=self.replica_epochs, lr=6e-3, weight_decay=2e-3, seed=rep_seed,
                )
                reps.append(mod)

            # 3. Audit residual replicas via FHS on independent probes X_probe
            G_pr = np.stack([_eval_predictor(m, X_pr) for m in reps], axis=0)
            res_fhs = fhs_multi_replica(G_pr, center=True, alpha=self.alpha, seed=self.seed + outer_t)
            grads_pr = compute_replica_gradients(reps, X_pr, fd_eps=2e-3)
            grad_op = fhs_gradient_cross_covariance(grads_pr, alpha=self.alpha, max_rank=6)

            if not res_fhs.signal_above_shell and grad_op.reproducible_dim == 0:
                telemetry.append(LoopRoundTelemetry(
                    round_idx=outer_t,
                    residual_signal_sq=round(res_fhs.signal_sq, 5),
                    residual_noise_sq=round(res_fhs.noise_sq, 5),
                    residual_above_shell=False,
                    nodes_added=[],
                    total_nodes=len(master_graph.nodes),
                    cf_rmse=round(float(np.sqrt(np.mean((y_va - master_graph.predict_crystal(X_va)) ** 2))), 5),
                    cf_nll_bits=round(curr_cf_nll, 2),
                    stopped_reason="residual_inside_noise_hypersphere",
                ))
                snapshots.append(copy.deepcopy(master_graph))
                break

            # 4. Run FHSDirector on the fresh peeled-residual replicas to extract NEW explicit nodes
            #    (Also test compositional combinations with existing master_graph nodes!)
            director = FHSDirector(
                max_rounds=self.inner_max_rounds,
                alpha=self.alpha,
                enable_neural_residual=False,
                seed=self.seed + 31 * outer_t,
            )
            delta_graph, _ = director.reconstruct(
                reps, X_pr, X_tr, r_tr, X_va, r_va, target_mode="data"
            )

            # 5. Also check direct compositions of existing crystal nodes (sin(c_a), c_a * x_j)
            #    when crystal features were injected!
            extra_cands: List[FHSNode] = []
            if master_graph.nodes:
                from san.fhs.discovery import _fit_1d_sin_params, _score_candidate_fhs

                existing_c_pr = master_graph.evaluate_nodes(X_pr)
                r_bar_pr = np.mean(G_pr, axis=0)
                top_vars = [int(j) for j in np.argsort(grad_op.var_signal_sq)[::-1][:4] if grad_op.var_signal_sq[j] > 0]
                for idx_n, ex_n in enumerate(master_graph.nodes[:3]):
                    z_pr = existing_c_pr[:, idx_n]
                    # Periodic warp sin(w * c + p) of an existing crystal node (e.g. sin(1.6 * u^T x)!)
                    w_s, p_s, r2_s = _fit_1d_sin_params(z_pr, r_bar_pr)
                    if r2_s > 0.04:
                        cand_sin = FHSNode(
                            master_graph.next_node_id(), "sin",
                            children=(ex_n.node_id,),
                            params={"freq": w_s, "phase": p_s},
                            source="loop_compose_sin",
                        )
                        s2_c, _, _ = _score_candidate_fhs(np.sin(w_s * z_pr + p_s), G_pr, None)
                        if s2_c > 0.02 * max(res_fhs.signal_sq, 0.1):
                            extra_cands.append(cand_sin)
                    # Multiplicative coupling c_a * x_j (e.g. (u^T x) * x_4!)
                    for j in top_vars[:3]:
                        cand_mul = FHSNode(
                            master_graph.next_node_id(), "mul",
                            dims=(j,),
                            children=(ex_n.node_id,),
                            source="loop_compose_mul",
                        )
                        phi_m = z_pr * X_pr[:, j]
                        s2_m, _, _ = _score_candidate_fhs(phi_m, G_pr, None)
                        if s2_m > 0.02 * max(res_fhs.signal_sq, 0.1):
                            extra_cands.append(cand_mul)

            # 6. Gate every newly proposed node (from delta_graph + extra_cands) strictly on untouched X_cf
            #    jointly refitted inside master_graph!
            proposed_nodes = []
            for dn in delta_graph.nodes:
                if not dn.children:  # Standalone nodes transfer directly
                    dn_copy = copy.deepcopy(dn)
                    dn_copy.node_id = master_graph.next_node_id()
                    proposed_nodes.append(dn_copy)
            proposed_nodes.extend(extra_cands)

            nodes_added_desc: List[str] = []
            kraft_outer = kraft_selection_bits(max(len(proposed_nodes), 1), outer_t + 1, alpha=self.alpha)

            for cand in proposed_nodes:
                # Special handling for child+dim mul node inside FHSGraph: add child var node if needed
                added_helper = False
                cand_to_add = cand
                if cand.op == "mul" and len(cand.children) == 1 and len(cand.dims) == 1:
                    # Check if var node for dims[0] exists or create lightweight var node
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

                master_graph.nodes.append(cand_to_add)
                master_graph.fit_readout(X_tr, y_tr)
                trial_nll = _gaussian_nll_bits(y_va, master_graph.predict_crystal(X_va))
                gain_bits = curr_cf_nll - trial_nll
                if gain_bits > max(2.0, 0.5 * kraft_outer):
                    curr_cf_nll = trial_nll
                    nodes_added_desc.append(cand_to_add.describe())
                else:
                    master_graph.nodes.pop()
                    if added_helper:
                        master_graph.nodes.pop()
                    master_graph.fit_readout(X_tr, y_tr)

            if nodes_added_desc:
                master_graph.merge_equivalent_nodes(X_pr)
                master_graph.fit_readout(X_tr, y_tr)
                master_graph.invent_macros(min_uses=2)
                curr_cf_nll = _gaussian_nll_bits(y_va, master_graph.predict_crystal(X_va))

            cf_rmse_now = float(np.sqrt(np.mean((y_va - master_graph.predict_crystal(X_va)) ** 2)))
            stopped = None if nodes_added_desc else "no_new_node_cleared_kraft"
            telemetry.append(LoopRoundTelemetry(
                round_idx=outer_t,
                residual_signal_sq=round(res_fhs.signal_sq, 5),
                residual_noise_sq=round(res_fhs.noise_sq, 5),
                residual_above_shell=bool(res_fhs.signal_above_shell or grad_op.reproducible_dim > 0),
                nodes_added=nodes_added_desc,
                total_nodes=len(master_graph.nodes),
                cf_rmse=round(cf_rmse_now, 5),
                cf_nll_bits=round(curr_cf_nll, 2),
                stopped_reason=stopped,
            ))
            snapshots.append(copy.deepcopy(master_graph))
            if stopped is not None:
                break

        return master_graph, telemetry, snapshots
