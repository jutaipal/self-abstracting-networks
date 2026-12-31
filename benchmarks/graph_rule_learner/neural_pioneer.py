"""Neural Pioneer Residual Graph Critic (Lazy PyTorch, strict val_screen isolation).

Implements SAN's 3-role Pioneer-Frontier-Surveyor architecture for computational
graph discovery:
  - Role 1 (Critic): Fits a compact SiLU MLP strictly on `(probe_tr, residual_tr)`,
    early-stopped strictly on `val_screen` (NEVER sees `val_confirm` or `test`).
    Aborts with `aborted_low_signal=True` if `val_screen R^2 < min_val_r2`,
    providing a calibrated honesty brake against hallucinating graphs on pure noise.
  - Role 2 (Gradient Harvester): Computes exact autograd input sensitivities
    `E[|d f_critic / d probe_j|]` over domain-independent structural probe channels
    (1..4-hop propagation energies for `nbr_any`, `nbr_mean`, `nbr_sum`, `nbr_max`,
    and whole-graph degree/state stats) to emit soft directional hints (`op_affinity`,
    `needs_deeper_hops`, `needs_global`, `needs_continuous`) for the graph writer.
  - Role 3 (Kraft Surveyor): Enforced strictly inside `graph_writer.py` on untouched
    `val_confirm` — the Pioneer NEVER directly enters predictions or accepts edits.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from .graph_ir import Expr, GraphBatch, evaluate_expr


@dataclass
class PioneerReport:
    critic_val_r2: float
    aborted_low_signal: bool
    op_affinity: Dict[str, float] = field(default_factory=dict)
    depth_affinity: Dict[int, float] = field(default_factory=dict)
    needs_deeper_hops: bool = False
    needs_continuous: bool = False
    needs_global: bool = False
    wall_seconds: float = 0.0


def _build_diagnostic_probes(batch: GraphBatch) -> Tuple[np.ndarray, List[Tuple[str, int]]]:
    """Compute strictly domain-independent multi-hop diagnostic probe statistics.

    Returns `(P, meta)` where each column `j` has metadata `(op_family, hop_depth)`.
    These probes NEVER enter the final computational graph predictor; they only
    inform the residual critic about *what kind* of missing structure remains.
    """
    cache: Dict[Expr, np.ndarray] = {}
    cols: List[np.ndarray] = []
    meta: List[Tuple[str, int]] = []

    base_field = Expr("seed") if batch.has_seed else Expr("ones")
    mask_field = Expr("eq_seed") if batch.has_seed else Expr("ones")

    # 1. Boolean masked & unmasked propagation probes at hops 1..4
    h_m = base_field
    h_u = base_field
    for hop in range(1, 5):
        h_m = Expr("or", (h_m, Expr("mul", (Expr("nbr_any", (h_m,)), mask_field))))
        h_u = Expr("or", (h_u, Expr("nbr_any", (h_u,))))
        shell_m = Expr("and_not", (Expr("nbr_any", (h_m,)), h_m))
        cols.append(evaluate_expr(Expr("sum", (h_m,)), batch, cache=cache))
        meta.append(("nbr_any", hop))
        cols.append(evaluate_expr(Expr("sum", (shell_m,)), batch, cache=cache))
        meta.append(("nbr_any", hop))
        cols.append(evaluate_expr(Expr("sum", (h_u,)), batch, cache=cache))
        meta.append(("nbr_any", hop))
        if 0 in batch.observed_states:
            cols.append(evaluate_expr(Expr("sum", (Expr("mul", (shell_m, Expr("eq_state", (), 0))),)), batch, cache=cache))
            meta.append(("nbr_any", hop))

    # 2. Continuous diffusion (`nbr_mean`) and additive walk (`nbr_sum`) probes at hops 1..3
    hm = base_field
    hs = base_field
    for hop in range(1, 4):
        hm = Expr("nbr_mean", (hm,))
        hs = Expr("nbr_sum", (hs,))
        cols.append(evaluate_expr(Expr("sum", (hm,)), batch, cache=cache))
        meta.append(("nbr_mean", hop))
        cols.append(evaluate_expr(Expr("at_seed", (hm,)) if batch.has_seed else Expr("mean", (hm,)), batch, cache=cache))
        meta.append(("nbr_mean", hop))
        if batch.node_feats is not None:
            cols.append(evaluate_expr(Expr("sum", (Expr("mul", (hm, Expr("node_feat", (), 0))),)), batch, cache=cache))
            meta.append(("nbr_mean", hop))
            cols.append(evaluate_expr(Expr("sum", (Expr("mul", (hs, Expr("node_feat", (), 0))),)), batch, cache=cache))
            meta.append(("nbr_sum", hop))
        cols.append(evaluate_expr(Expr("sum", (hs,)), batch, cache=cache))
        meta.append(("nbr_sum", hop))

    # 3. Global graph statistics (size, degree sum, state counts)
    deg = Expr("nbr_sum", (Expr("ones"),))
    cols.append(evaluate_expr(Expr("sum", (Expr("ones"),)), batch, cache=cache))
    meta.append(("global", 0))
    cols.append(evaluate_expr(Expr("sum", (deg,)), batch, cache=cache))
    meta.append(("global", 1))
    cols.append(evaluate_expr(Expr("max", (deg,)), batch, cache=cache))
    meta.append(("global", 1))

    P = np.column_stack(cols).astype(np.float64)
    P = np.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
    # Clip extreme magnitudes (e.g. high-degree nbr_sum^3) for numerical stability
    P = np.clip(P, -1e6, 1e6)
    return P, meta


class GraphNeuralPioneer:
    """Lazy-PyTorch residual critic for graph-writing guidance."""

    def __init__(
        self,
        *,
        min_val_r2: float = 0.04,
        epochs: int = 45,
        hidden: Tuple[int, int] = (48, 24),
        seed: int = 42,
    ) -> None:
        self.min_val_r2 = float(min_val_r2)
        self.epochs = int(epochs)
        self.hidden = hidden
        self.seed = int(seed)
        self._cache_tr: Optional[Tuple[np.ndarray, List[Tuple[str, int]]]] = None
        self._cache_sc: Optional[np.ndarray] = None

    def diagnose(
        self,
        train_batch: GraphBatch,
        r_tr: np.ndarray,
        val_screen_batch: GraphBatch,
        r_sc: np.ndarray,
        *,
        current_depth: int = 0,
    ) -> PioneerReport:
        t0 = time.perf_counter()
        r_tr = np.asarray(r_tr, dtype=np.float64).ravel()
        r_sc = np.asarray(r_sc, dtype=np.float64).ravel()
        if float(np.std(r_tr)) < 1e-8 or float(np.std(r_sc)) < 1e-8:
            return PioneerReport(critic_val_r2=0.0, aborted_low_signal=True, wall_seconds=time.perf_counter() - t0)

        if self._cache_tr is None:
            self._cache_tr = _build_diagnostic_probes(train_batch)
            self._cache_sc, _ = _build_diagnostic_probes(val_screen_batch)

        P_tr, meta = self._cache_tr
        P_sc = self._cache_sc

        mu = np.mean(P_tr, axis=0)
        sd = np.std(P_tr, axis=0)
        keep = sd > 1e-9
        if not np.any(keep):
            return PioneerReport(critic_val_r2=0.0, aborted_low_signal=True, wall_seconds=time.perf_counter() - t0)

        Z_tr = (P_tr[:, keep] - mu[keep]) / sd[keep]
        Z_sc = (P_sc[:, keep] - mu[keep]) / sd[keep]
        meta_kept = [m for m, k in zip(meta, keep) if k]

        # Standardize residual strictly on train
        r_mu = float(np.mean(r_tr))
        r_sd = max(float(np.std(r_tr)), 1e-8)
        y_tr_n = (r_tr - r_mu) / r_sd
        y_sc_n = (r_sc - r_mu) / r_sd

        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        d_in = Z_tr.shape[1]
        net = nn.Sequential(
            nn.Linear(d_in, self.hidden[0]),
            nn.SiLU(),
            nn.Linear(self.hidden[0], self.hidden[1]),
            nn.SiLU(),
            nn.Linear(self.hidden[1], 1),
        )
        opt = torch.optim.AdamW(net.parameters(), lr=8e-3, weight_decay=2e-2)
        Xtr_t = torch.tensor(Z_tr, dtype=torch.float32)
        ytr_t = torch.tensor(y_tr_n, dtype=torch.float32).unsqueeze(1)
        Xsc_t = torch.tensor(Z_sc, dtype=torch.float32)
        ysc_t = torch.tensor(y_sc_n, dtype=torch.float32).unsqueeze(1)

        best_val_loss = float("inf")
        best_state = None
        var_sc = float(torch.var(ysc_t).item()) + 1e-12

        for _ in range(self.epochs):
            net.train()
            opt.zero_grad()
            loss = torch.mean((net(Xtr_t) - ytr_t) ** 2)
            loss.backward()
            opt.step()
            net.eval()
            with torch.no_grad():
                v_loss = float(torch.mean((net(Xsc_t) - ysc_t) ** 2).item())
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict(best_state)
        val_r2 = 1.0 - best_val_loss / var_sc
        if val_r2 < self.min_val_r2:
            return PioneerReport(
                critic_val_r2=round(float(val_r2), 4),
                aborted_low_signal=True,
                wall_seconds=round(time.perf_counter() - t0, 4),
            )

        # Role 2: Exact autograd sensitivity harvesting on train probes
        net.eval()
        Xg = Xtr_t.detach().clone().requires_grad_(True)
        out = net(Xg).sum()
        out.backward()
        grads = Xg.grad.detach().abs().mean(dim=0).numpy()
        g_sum = float(np.sum(grads)) + 1e-12
        norm_grads = grads / g_sum

        op_aff: Dict[str, float] = {"nbr_any": 0.0, "nbr_mean": 0.0, "nbr_sum": 0.0, "global": 0.0}
        depth_aff: Dict[int, float] = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
        for (op_fam, hop), w in zip(meta_kept, norm_grads):
            op_aff[op_fam] = op_aff.get(op_fam, 0.0) + float(w)
            depth_aff[hop] = depth_aff.get(hop, 0.0) + float(w)

        deeper_mass = sum(v for h, v in depth_aff.items() if h > current_depth)
        cont_mass = op_aff.get("nbr_mean", 0.0) + op_aff.get("nbr_sum", 0.0)
        return PioneerReport(
            critic_val_r2=round(float(val_r2), 4),
            aborted_low_signal=False,
            op_affinity={k: round(v, 4) for k, v in op_aff.items()},
            depth_affinity={k: round(v, 4) for k, v in depth_aff.items()},
            needs_deeper_hops=(deeper_mass > 0.35),
            needs_continuous=(cont_mass > 0.45),
            needs_global=(op_aff.get("global", 0.0) > 0.35),
            wall_seconds=round(time.perf_counter() - t0, 4),
        )
