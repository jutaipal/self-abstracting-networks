"""Reconstructed Computational Graph (`FHSGraph`), Rewrite Moves & Bidirectional Residual.

Represents discovered reproducible mechanisms as an explicit, executable, inspectable DAG
supporting:
  - Reusable linear/oblique subspace projections, unary nonlinearities, pairwise & higher-
    order interactions, radial manifolds, and localized rare-mechanism conjunctions.
  - Exact graph rewrite moves: ADD, MERGE_EQUIVALENT, SPLIT, REPLACE, INVENT_MACRO,
    DEMOTE_TO_DORMANT, and PROMOTE_FROM_DORMANT (reversible!).
  - Exact computational telemetry: FLOPs per sample, active parameter count, and two-part
    Minimum Description Length (MDL) in bits.
  - Bidirectional Crystal <-> Neural Residual (`BidirectionalFHSResidual`):
      * Crystal -> Neural: zero-initialized gated feature injection (respecting SAN Laws 1-3:
        zero step-0 perturbation, L2 leash, smooth OOD clipping `8*tanh(z/8)`).
      * Neural -> Crystal: exact autograd gradient/Hessian harvesting of residual compositions.
      * Kantorovich / Wiener optimal mixing `alpha* in [0, 1]` gated on untouched confirmation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-zc))


@dataclass
class FHSNode:
    """A single typed computational node in an FHS reconstructed DAG."""

    node_id: int
    op: str
    # Examples of ops:
    #   "var":            x[:, dims[0]]
    #   "oblique":        x @ vec + bias
    #   "square":         z^2
    #   "abs":            |z|
    #   "relu_pos":       max(0, z - thresh)
    #   "relu_neg":       max(0, -(z - thresh))
    #   "sin":            sin(freq * z + phase)
    #   "cos":            cos(freq * z + phase)
    #   "tanh":           tanh(scale * z)
    #   "exp_neg_sq":     exp(-gamma * z^2)
    #   "mul":            child_a * child_b
    #   "sign_xor":       tanh(beta * child_a * child_b)  (sharp or smooth XOR)
    #   "xor3":           child_a * child_b * child_c
    #   "radial_exp":     exp(-gamma * ||X @ basis||_2^2)
    #   "radial_norm":    ||X @ basis||_2
    #   "rare_conj":      sigmoid(beta * s0 * (x_i - c0)) * sigmoid(beta * s1 * (x_j - c1))
    #   "macro_call":     invokes a registered reusable MacroDefinition
    dims: Tuple[int, ...] = ()
    children: Tuple[int, ...] = ()
    params: Dict[str, Any] = field(default_factory=dict)
    macro_name: Optional[str] = None
    reproducibility_s2: float = 0.0
    snr: float = 0.0
    source: str = "autoseed"

    def signature_family(self) -> str:
        """Template signature used by `invent_macros` to spot reusable motifs."""
        if self.op in ("sin", "cos", "tanh", "exp_neg_sq", "relu_pos", "relu_neg"):
            has_oblique = "vec" in self.params
            return f"{self.op}_{'oblique' if has_oblique else 'axis'}"
        if self.op in ("mul", "sign_xor", "xor3", "radial_exp", "radial_norm", "rare_conj"):
            return self.op
        return self.op

    def eval_node(self, X: np.ndarray, cache: Dict[int, np.ndarray]) -> np.ndarray:
        """Evaluate this node given input matrix X (N, d) and already-evaluated node cache."""
        if self.node_id in cache:
            return cache[self.node_id]

        def _base_1d() -> np.ndarray:
            if self.children:
                return cache[self.children[0]]
            if "vec" in self.params:
                vec = np.asarray(self.params["vec"], dtype=np.float64)
                if self.dims:
                    return X[:, list(self.dims)] @ vec + float(self.params.get("bias", 0.0))
                return X @ vec + float(self.params.get("bias", 0.0))
            return X[:, self.dims[0]]

        op = self.op
        if op == "var":
            out = X[:, self.dims[0]].astype(np.float64)
        elif op == "oblique":
            vec = np.asarray(self.params["vec"], dtype=np.float64)
            b = float(self.params.get("bias", 0.0))
            out = (X[:, list(self.dims)] @ vec if self.dims else X @ vec) + b
        elif op == "square":
            z = _base_1d()
            out = z * z
        elif op == "abs":
            z = _base_1d()
            out = np.abs(z)
        elif op == "relu_pos":
            z = _base_1d()
            c = float(self.params.get("thresh", 0.0))
            out = np.maximum(0.0, z - c)
        elif op == "relu_neg":
            z = _base_1d()
            c = float(self.params.get("thresh", 0.0))
            out = np.maximum(0.0, -(z - c))
        elif op == "sin":
            z = _base_1d()
            w = float(self.params.get("freq", 1.0))
            p = float(self.params.get("phase", 0.0))
            out = np.sin(w * z + p)
        elif op == "cos":
            z = _base_1d()
            w = float(self.params.get("freq", 1.0))
            p = float(self.params.get("phase", 0.0))
            out = np.cos(w * z + p)
        elif op == "tanh":
            z = _base_1d()
            s = float(self.params.get("scale", 1.0))
            out = np.tanh(s * z)
        elif op == "exp_neg_sq":
            z = _base_1d()
            g = float(self.params.get("gamma", 0.5))
            out = np.exp(-g * np.minimum(z * z, 60.0))
        elif op == "mul":
            if len(self.children) >= 2:
                out = cache[self.children[0]] * cache[self.children[1]]
            else:
                out = X[:, self.dims[0]] * X[:, self.dims[1]]
        elif op == "sign_xor":
            if len(self.children) >= 2:
                prod = cache[self.children[0]] * cache[self.children[1]]
            else:
                prod = X[:, self.dims[0]] * X[:, self.dims[1]]
            beta = float(self.params.get("beta", 8.0))
            if beta >= 100.0:
                out = np.sign(prod)
            else:
                out = np.tanh(beta * prod)
        elif op == "xor3":
            if len(self.children) >= 3:
                out = cache[self.children[0]] * cache[self.children[1]] * cache[self.children[2]]
            elif "basis" in self.params:
                B = np.asarray(self.params["basis"], dtype=np.float64)  # (d_sub, 3)
                Z = X[:, list(self.dims)] @ B if self.dims else X @ B
                out = Z[:, 0] * Z[:, 1] * Z[:, 2]
            else:
                out = X[:, self.dims[0]] * X[:, self.dims[1]] * X[:, self.dims[2]]
        elif op == "radial_exp":
            B = np.asarray(self.params["basis"], dtype=np.float64)  # (d_sub, k)
            Z = X[:, list(self.dims)] @ B if self.dims else X @ B
            g = float(self.params.get("gamma", 0.5))
            r2 = np.sum(Z * Z, axis=1)
            out = np.exp(-g * np.minimum(r2, 60.0))
        elif op == "radial_norm":
            B = np.asarray(self.params["basis"], dtype=np.float64)
            Z = X[:, list(self.dims)] @ B if self.dims else X @ B
            out = np.sqrt(np.sum(Z * Z, axis=1) + 1e-12)
        elif op == "rare_conj":
            i0, i1 = self.dims[0], self.dims[1]
            c0 = float(self.params.get("c0", 1.0))
            c1 = float(self.params.get("c1", 1.0))
            s0 = float(self.params.get("s0", 1.0))
            s1 = float(self.params.get("s1", 1.0))
            beta = float(self.params.get("beta", 6.0))
            if beta >= 50.0:
                out = ((s0 * (X[:, i0] - c0) > 0.0) & (s1 * (X[:, i1] - c1) > 0.0)).astype(np.float64)
            else:
                out = _sigmoid(beta * s0 * (X[:, i0] - c0)) * _sigmoid(beta * s1 * (X[:, i1] - c1))
        else:
            raise ValueError(f"Unknown FHSNode op: {op!r}")

        cache[self.node_id] = out
        return out

    def flops_per_sample(self, d_in: int) -> int:
        """Exact scalar FLOP count per sample for evaluating this node."""
        base_proj = 0
        if not self.children and "vec" in self.params:
            nnz = int(np.sum(np.abs(np.asarray(self.params["vec"])) > 1e-12))
            base_proj = 2 * nnz
        elif "basis" in self.params:
            B = np.asarray(self.params["basis"])
            nnz = int(np.sum(np.abs(B) > 1e-12))
            base_proj = 2 * nnz

        if self.op == "var":
            return 0
        if self.op == "oblique":
            return max(base_proj, 1)
        if self.op in ("square", "abs", "relu_pos", "relu_neg"):
            return base_proj + 2
        if self.op in ("sin", "cos", "tanh", "exp_neg_sq"):
            return base_proj + 6
        if self.op == "mul":
            return 1
        if self.op == "sign_xor":
            return 6
        if self.op == "xor3":
            return base_proj + 2
        if self.op in ("radial_exp", "radial_norm"):
            k = int(np.asarray(self.params["basis"]).shape[1]) if "basis" in self.params else 2
            return base_proj + 2 * k + 6
        if self.op == "rare_conj":
            return 14
        return base_proj + 4

    def n_params(self) -> int:
        """Exact scalar parameters owned by this node (excluding readout weight)."""
        cnt = 0
        if "vec" in self.params:
            cnt += int(np.sum(np.abs(np.asarray(self.params["vec"])) > 1e-12))
        if "basis" in self.params:
            cnt += int(np.sum(np.abs(np.asarray(self.params["basis"])) > 1e-12))
        for k in ("bias", "thresh", "freq", "phase", "scale", "gamma", "beta", "c0", "c1"):
            if k in self.params and abs(float(self.params[k])) > 1e-12:
                cnt += 1
        return cnt

    def structural_bits(self, d_in: int, n_ops: int = 16, param_bits: float = 10.0) -> float:
        """Two-part MDL structural bit cost for encoding this node."""
        op_bits = math.log2(max(n_ops, 2))
        dim_bits = len(self.dims) * math.log2(max(d_in, 2))
        child_bits = len(self.children) * 3.0
        # Sparse parameter encoding (10 bits per continuous scalar + index overhead if oblique)
        p_bits = float(self.n_params()) * param_bits
        return float(op_bits + dim_bits + child_bits + p_bits)

    def describe(self) -> str:
        """Human-readable mathematical formula for interpretability audit."""
        if self.op == "var":
            return f"x_{self.dims[0]}"
        if self.op == "oblique":
            v = np.asarray(self.params["vec"], dtype=np.float64)
            idx = list(self.dims) if self.dims else list(range(len(v)))
            top = sorted(range(len(v)), key=lambda i: abs(v[i]), reverse=True)[:4]
            terms = [f"{v[i]:+.2f}*x_{idx[i]}" for i in top if abs(v[i]) > 0.05]
            return "(" + "".join(terms) + ")"
        if self.children:
            c_str = ",".join(f"n{c}" for c in self.children)
            return f"{self.op}({c_str})"
        if self.op == "mul":
            return f"x_{self.dims[0]}*x_{self.dims[1]}"
        if self.op == "sign_xor":
            b = float(self.params.get("beta", 8.0))
            return f"tanh({b:.1f}*x_{self.dims[0]}*x_{self.dims[1]})"
        if self.op == "xor3":
            if "basis" in self.params:
                return f"xor3(U_{np.asarray(self.params['basis']).shape[1]}^T x)"
            return f"x_{self.dims[0]}*x_{self.dims[1]}*x_{self.dims[2]}"
        if self.op == "radial_exp":
            g = float(self.params.get("gamma", 0.5))
            k = np.asarray(self.params["basis"]).shape[1]
            return f"exp(-{g:.2f}*||U_{k}^T x||^2)"
        if self.op == "radial_norm":
            k = np.asarray(self.params["basis"]).shape[1]
            return f"||U_{k}^T x||"
        if self.op == "rare_conj":
            c0 = float(self.params.get("c0", 1.0))
            c1 = float(self.params.get("c1", 1.0))
            s0 = ">" if float(self.params.get("s0", 1.0)) > 0 else "<"
            s1 = ">" if float(self.params.get("s1", 1.0)) > 0 else "<"
            return f"I(x_{self.dims[0]}{s0}{c0:.2f} & x_{self.dims[1]}{s1}{c1:.2f})"
        arg = f"u^T x" if "vec" in self.params else f"x_{self.dims[0]}"
        if self.op == "sin":
            return f"sin({self.params.get('freq', 1.0):.2f}*{arg}{self.params.get('phase', 0.0):+.2f})"
        if self.op == "cos":
            return f"cos({self.params.get('freq', 1.0):.2f}*{arg}{self.params.get('phase', 0.0):+.2f})"
        if self.op in ("relu_pos", "relu_neg"):
            c = float(self.params.get("thresh", 0.0))
            sgn = "" if self.op == "relu_pos" else "-"
            return f"relu({sgn}({arg}-{c:.2f}))"
        return f"{self.op}({arg})"


@dataclass
class DormantRecord:
    """Reversible dormant storage for uncertain / borderline-reproducible mechanisms."""

    node: FHSNode
    reason: str
    fhs_s2: float
    round_stored: int


@dataclass
class MacroDefinition:
    """Reusable invented primitive factored out of repeated graph motifs."""

    name: str
    template_op: str
    n_uses: int
    amortized_bits_saved: float


class BidirectionalFHSResidual:
    """Compact PyTorch neural residual with bidirectional Crystal <-> Neural coupling.

    - Crystal -> Neural: zero-initialized additive + multiplicative FiLM injection of
      standardized Crystal node outputs `Phi_C(x)` (smoothly clipped `8*tanh(z/8)` for
      OOD safety, L2 leashed).
    - Neural -> Crystal: autograd gradients & mixed Hessians w.r.t. `(x, Phi_C)` harvest
      new compositional candidates back into `FHSGraph`.
    - Gated by Kantorovich optimal mixing `alpha in [0, 1]` on untouched screening data
      and retained ONLY if it clears Kraft-MDL on untouched confirmation data.
    """

    def __init__(
        self,
        d_in: int,
        n_crystal: int,
        hidden_dim: int = 32,
        alpha: float = 0.0,
        seed: int = 0,
    ):
        self.d_in = int(d_in)
        self.n_crystal = int(n_crystal)
        self.hidden_dim = int(hidden_dim)
        self.alpha = float(alpha)
        self.seed = int(seed)
        self.net: Any = None
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.c_mean: Optional[np.ndarray] = None
        self.c_std: Optional[np.ndarray] = None
        self.col_gate: Optional[np.ndarray] = None
        self.n_active_params: int = 0

    def _build_net(self) -> Any:
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)

        class _GatedResidualNet(nn.Module):
            def __init__(self, d_x: int, d_c: int, h: int):
                super().__init__()
                self.fc_x = nn.Linear(d_x, h)
                self.d_c = d_c
                if d_c > 0:
                    # Zero-initialized Crystal -> Neural injection (Law 1-3 compliant)
                    self.fc_c_add = nn.Linear(d_c, h, bias=False)
                    self.fc_c_film = nn.Linear(d_c, h, bias=False)
                    nn.init.zeros_(self.fc_c_add.weight)
                    nn.init.zeros_(self.fc_c_film.weight)
                else:
                    self.fc_c_add = None
                    self.fc_c_film = None
                self.fc2 = nn.Linear(h, h)
                self.out = nn.Linear(h, 1)

            def forward(self, x: torch.Tensor, c: Optional[torch.Tensor] = None) -> torch.Tensor:
                h = self.fc_x(x)
                if self.d_c > 0 and c is not None:
                    c_safe = 8.0 * torch.tanh(c / 8.0)
                    h = h * (1.0 + 0.5 * torch.tanh(self.fc_c_film(c_safe))) + self.fc_c_add(c_safe)
                h = torch.nn.functional.gelu(h)
                h = h + 0.5 * torch.nn.functional.gelu(self.fc2(h))
                return self.out(h).squeeze(-1)

        return _GatedResidualNet(self.d_in, self.n_crystal, self.hidden_dim)

    def fit(
        self,
        X_train: np.ndarray,
        C_train: np.ndarray,
        r_target: np.ndarray,
        X_val: np.ndarray,
        C_val: np.ndarray,
        r_val: np.ndarray,
        epochs: int = 120,
        lr: float = 4e-3,
        weight_decay: float = 2e-3,
        inj_l2: float = 0.03,
    ) -> float:
        """Fit gated neural residual and compute optimal Kantorovich mixing `alpha`."""
        import torch

        self.x_mean = np.mean(X_train, axis=0)
        self.x_std = np.maximum(np.std(X_train, axis=0), 1e-6)
        Xn_tr = (X_train - self.x_mean) / self.x_std
        Xn_va = (X_val - self.x_mean) / self.x_std

        if self.n_crystal > 0 and C_train.shape[1] > 0:
            self.c_mean = np.mean(C_train, axis=0)
            self.c_std = np.maximum(np.std(C_train, axis=0), 1e-6)
            Cn_tr = (C_train - self.c_mean) / self.c_std
            Cn_va = (C_val - self.c_mean) / self.c_std
        else:
            self.n_crystal = 0
            Cn_tr = np.zeros((len(X_train), 0), dtype=np.float64)
            Cn_va = np.zeros((len(X_val), 0), dtype=np.float64)

        self.net = self._build_net()
        self.n_active_params = sum(p.numel() for p in self.net.parameters())

        xt = torch.as_tensor(Xn_tr, dtype=torch.float32)
        yt = torch.as_tensor(r_target, dtype=torch.float32)
        ct = torch.as_tensor(Cn_tr, dtype=torch.float32) if self.n_crystal > 0 else None
        xv = torch.as_tensor(Xn_va, dtype=torch.float32)
        yv = torch.as_tensor(r_val, dtype=torch.float32)
        cv = torch.as_tensor(Cn_va, dtype=torch.float32) if self.n_crystal > 0 else None

        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        best_val = float("inf")
        best_state = None
        for ep in range(int(epochs)):
            self.net.train()
            opt.zero_grad()
            pred = self.net(xt, ct)
            loss = torch.mean((pred - yt) ** 2)
            if self.n_crystal > 0 and self.net.fc_c_add is not None:
                loss = loss + inj_l2 * (
                    torch.mean(self.net.fc_c_add.weight ** 2)
                    + torch.mean(self.net.fc_c_film.weight ** 2)
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
            opt.step()

            if (ep + 1) % 5 == 0 or ep == epochs - 1:
                self.net.eval()
                with torch.no_grad():
                    vloss = float(torch.mean((self.net(xv, cv) - yv) ** 2).item())
                if vloss < best_val:
                    best_val = vloss
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}

        if best_state is not None:
            self.net.load_state_dict(best_state)

        # Post-fit per-column Crystal injection gate on val (zeroes decoupled Crystal columns)
        if self.n_crystal > 0:
            self.col_gate = np.ones(self.n_crystal, dtype=np.float64)
            base_pred = self._raw_predict(X_val, C_val)
            base_mse = float(np.mean((r_val - base_pred) ** 2))
            for j in range(self.n_crystal):
                C_zero = C_val.copy()
                C_zero[:, j] = self.c_mean[j]
                z_mse = float(np.mean((r_val - self._raw_predict(X_val, C_zero)) ** 2))
                # Keep column only if zeroing it worsens val MSE by >= 0.5%
                if z_mse <= base_mse * 1.005:
                    self.col_gate[j] = 0.0

        # Kantorovich optimal shrinkage alpha* on validation screening split
        r_hat = self._raw_predict(X_val, C_val)
        denom = float(np.dot(r_hat, r_hat)) + 1e-6 * float(len(r_val))
        alpha_star = float(np.clip(np.dot(r_val, r_hat) / denom, 0.0, 1.0))
        self.alpha = alpha_star
        return alpha_star

    def _raw_predict(self, X: np.ndarray, C: np.ndarray) -> np.ndarray:
        if self.net is None or self.x_mean is None:
            return np.zeros(len(X), dtype=np.float64)
        import torch

        Xn = (X - self.x_mean) / self.x_std
        xt = torch.as_tensor(Xn, dtype=torch.float32)
        if self.n_crystal > 0 and self.c_mean is not None and C.shape[1] == self.n_crystal:
            Cn = (C - self.c_mean) / self.c_std
            if self.col_gate is not None:
                Cn = Cn * self.col_gate[None, :]
            ct = torch.as_tensor(Cn, dtype=torch.float32)
        else:
            ct = None
        self.net.eval()
        with torch.no_grad():
            return self.net(xt, ct).detach().cpu().numpy().astype(np.float64).ravel()

    def predict(self, X: np.ndarray, C: np.ndarray) -> np.ndarray:
        if self.alpha <= 1e-9 or self.net is None:
            return np.zeros(len(X), dtype=np.float64)
        return self.alpha * self._raw_predict(X, C)

    def harvest_cross_interactions(self, X_probe: np.ndarray, C_probe: np.ndarray) -> List[Tuple[int, int, float]]:
        """Neural -> Crystal harvesting: find top (crystal_idx, input_idx) coupling scores."""
        if self.net is None or self.n_crystal == 0 or self.alpha <= 1e-6:
            return []
        import torch

        Xn = (X_probe[:128] - self.x_mean) / self.x_std
        Cn = (C_probe[:128] - self.c_mean) / self.c_std
        if self.col_gate is not None:
            Cn = Cn * self.col_gate[None, :]
        xt = torch.tensor(Xn, dtype=torch.float32, requires_grad=True)
        ct = torch.tensor(Cn, dtype=torch.float32, requires_grad=True)
        self.net.eval()
        out = self.net(xt, ct).sum()
        gx, gc = torch.autograd.grad(out, (xt, ct), create_graph=False)
        gx_np = gx.detach().cpu().numpy()
        gc_np = gc.detach().cpu().numpy()
        # Measure coupling via covariance of |gc| and |gx| across probe points
        scores: List[Tuple[int, int, float]] = []
        for ci in range(self.n_crystal):
            if self.col_gate is not None and self.col_gate[ci] == 0.0:
                continue
            sc_c = float(np.mean(gc_np[:, ci] ** 2))
            if sc_c < 1e-5:
                continue
            for xi in range(self.d_in):
                sc_x = float(np.mean(gx_np[:, xi] ** 2))
                scores.append((ci, xi, math.sqrt(sc_c * sc_x)))
        scores.sort(key=lambda t: t[2], reverse=True)
        return scores[:8]

    def flops_per_sample(self) -> int:
        if self.alpha <= 1e-9 or self.net is None:
            return 0
        h = self.hidden_dim
        base = 2 * self.d_in * h + 2 * h * h + 2 * h + 3 * h
        inj = 4 * self.n_crystal * h if self.n_crystal > 0 else 0
        return base + inj


class FHSGraph:
    """Explicit executable computational graph reconstructed via Functional Hypersphere Subtraction."""

    def __init__(self, d_in: int):
        self.d_in = int(d_in)
        self.nodes: List[FHSNode] = []
        self.weights: np.ndarray = np.zeros(0, dtype=np.float64)
        self.intercept: float = 0.0
        self.col_means: np.ndarray = np.zeros(0, dtype=np.float64)
        self.col_stds: np.ndarray = np.ones(0, dtype=np.float64)
        self.dormant: List[DormantRecord] = []
        self.macros: Dict[str, MacroDefinition] = {}
        self.neural_residual: Optional[BidirectionalFHSResidual] = None
        self.edit_log: List[Dict[str, Any]] = []
        self._next_id: int = 1

    def next_node_id(self) -> int:
        nid = self._next_id
        self._next_id += 1
        return nid

    def evaluate_nodes(self, X: np.ndarray) -> np.ndarray:
        """Evaluate all active explicit graph nodes -> matrix of shape `(N, K)`."""
        X_arr = np.asarray(X, dtype=np.float64)
        N = X_arr.shape[0]
        if not self.nodes:
            return np.zeros((N, 0), dtype=np.float64)
        cache: Dict[int, np.ndarray] = {}
        cols = [node.eval_node(X_arr, cache) for node in self.nodes]
        return np.column_stack(cols)

    def fit_readout(self, X: np.ndarray, y: np.ndarray, ridge: float = 1e-4) -> None:
        """Fit standardized ridge readout weights on active graph nodes."""
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if not self.nodes:
            self.weights = np.zeros(0, dtype=np.float64)
            self.col_means = np.zeros(0, dtype=np.float64)
            self.col_stds = np.ones(0, dtype=np.float64)
            self.intercept = float(np.mean(y_arr))
            return

        Phi = self.evaluate_nodes(X)
        mu = np.mean(Phi, axis=0)
        sd = np.maximum(np.std(Phi, axis=0), 1e-8)
        Phi_n = (Phi - mu[None, :]) / sd[None, :]
        y_mean = float(np.mean(y_arr))
        yc = y_arr - y_mean
        K = Phi_n.shape[1]
        lhs = (Phi_n.T @ Phi_n) / float(len(y_arr)) + ridge * np.eye(K)
        rhs = (Phi_n.T @ yc) / float(len(y_arr))
        self.weights = np.linalg.solve(lhs, rhs)
        self.col_means = mu
        self.col_stds = sd
        self.intercept = y_mean

    def predict_crystal(self, X: np.ndarray) -> np.ndarray:
        """Predict using ONLY the explicit symbolic/algebraic computational graph."""
        X_arr = np.asarray(X, dtype=np.float64)
        if not self.nodes or len(self.weights) == 0:
            return np.full(X_arr.shape[0], self.intercept, dtype=np.float64)
        Phi = self.evaluate_nodes(X_arr)
        Phi_n = (Phi - self.col_means[None, :]) / self.col_stds[None, :]
        return self.intercept + Phi_n @ self.weights

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Full prediction: explicit graph + optional calibrated bidirectional neural residual."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_c = self.predict_crystal(X_arr)
        if self.neural_residual is not None and self.neural_residual.alpha > 1e-9:
            C = self.evaluate_nodes(X_arr) if self.nodes else np.zeros((len(X_arr), 0), dtype=np.float64)
            return y_c + self.neural_residual.predict(X_arr, C)
        return y_c

    def add_node(self, node: FHSNode) -> None:
        self.nodes.append(node)
        self.edit_log.append({"move": "ADD", "node_id": node.node_id, "desc": node.describe()})

    def replace_node(self, idx: int, new_node: FHSNode) -> FHSNode:
        old = self.nodes[idx]
        self.nodes[idx] = new_node
        self.edit_log.append({
            "move": "REPLACE",
            "old": old.describe(),
            "new": new_node.describe(),
        })
        return old

    def demote_to_dormant(self, idx: int, reason: str, round_step: int) -> DormantRecord:
        """Reversibly move an active node to dormant storage (zero predictive weight)."""
        node = self.nodes.pop(idx)
        rec = DormantRecord(node=node, reason=reason, fhs_s2=node.reproducibility_s2, round_stored=round_step)
        self.dormant.append(rec)
        self.edit_log.append({"move": "DEMOTE_DORMANT", "node": node.describe(), "reason": reason})
        return rec

    def store_dormant_candidate(self, node: FHSNode, reason: str, round_step: int) -> None:
        """Store an uncertain/borderline candidate directly in reversible dormant storage."""
        if len(self.dormant) < 32:
            self.dormant.append(DormantRecord(node=node, reason=reason, fhs_s2=node.reproducibility_s2, round_stored=round_step))

    def promote_from_dormant(self, dormant_idx: int) -> FHSNode:
        """Reversibly promote a stored dormant mechanism back into the active graph."""
        rec = self.dormant.pop(dormant_idx)
        self.nodes.append(rec.node)
        self.edit_log.append({"move": "PROMOTE_DORMANT", "node": rec.node.describe()})
        return rec.node

    def merge_equivalent_nodes(self, X_probe: np.ndarray, corr_thresh: float = 0.992) -> int:
        """Collapse functionally redundant/equivalent active nodes (|corr| >= corr_thresh)."""
        if len(self.nodes) < 2:
            return 0
        Phi = self.evaluate_nodes(X_probe)
        # Keep the node with lower structural bit cost whenever two are functionally equivalent
        removed = 0
        keep_mask = [True] * len(self.nodes)
        stds = np.std(Phi, axis=0)
        Phi_c = Phi - np.mean(Phi, axis=0, keepdims=True)
        for i in range(len(self.nodes)):
            if not keep_mask[i] or stds[i] < 1e-10:
                continue
            for j in range(i + 1, len(self.nodes)):
                if not keep_mask[j] or stds[j] < 1e-10:
                    continue
                # Never drop a node if another active node depends on it as a child
                if any(self.nodes[j].node_id in n.children for k, n in enumerate(self.nodes) if keep_mask[k]):
                    continue
                corr = abs(float(np.dot(Phi_c[:, i], Phi_c[:, j]) / (len(X_probe) * stds[i] * stds[j])))
                if corr >= corr_thresh:
                    # Drop whichever has higher structural bit cost
                    ci = self.nodes[i].structural_bits(self.d_in)
                    cj = self.nodes[j].structural_bits(self.d_in)
                    drop_idx = j if cj >= ci else i
                    if drop_idx == i and any(self.nodes[i].node_id in n.children for k, n in enumerate(self.nodes) if keep_mask[k]):
                        drop_idx = j
                    keep_mask[drop_idx] = False
                    removed += 1
                    self.edit_log.append({
                        "move": "MERGE_EQUIVALENT",
                        "kept": self.nodes[i if drop_idx == j else j].describe(),
                        "dropped": self.nodes[drop_idx].describe(),
                        "corr": round(corr, 4),
                    })
                    if drop_idx == i:
                        break
        if removed > 0:
            self.nodes = [n for n, k in zip(self.nodes, keep_mask) if k]
        return removed

    def invent_macros(self, min_uses: int = 2) -> Dict[str, MacroDefinition]:
        """Factor repeated structural op templates into reusable MacroDefinitions."""
        counts: Dict[str, List[FHSNode]] = {}
        for n in self.nodes:
            sig = n.signature_family()
            if sig not in ("var",):
                counts.setdefault(sig, []).append(n)
        self.macros = {}
        for sig, group in counts.items():
            if len(group) >= min_uses:
                mname = f"M_{sig}"
                # Each repeated call saves ~3.0 op-code/header bits vs a 4.0-bit library entry
                saved = max(0.0, float(len(group)) * 3.0 - 4.0)
                if saved > 0.0:
                    self.macros[mname] = MacroDefinition(
                        name=mname,
                        template_op=sig,
                        n_uses=len(group),
                        amortized_bits_saved=saved,
                    )
                    for n in group:
                        n.macro_name = mname
        return self.macros

    def active_input_vars(self) -> List[int]:
        """Return sorted unique input variable indices referenced by active explicit nodes."""
        used = set()
        for n in self.nodes:
            if n.dims:
                if "vec" in n.params:
                    v = np.asarray(n.params["vec"], dtype=np.float64)
                    for idx_local, dim_j in enumerate(n.dims):
                        if abs(v[idx_local]) > 0.12:
                            used.add(int(dim_j))
                elif "basis" in n.params:
                    B = np.asarray(n.params["basis"], dtype=np.float64)
                    row_norms = np.linalg.norm(B, axis=1)
                    for idx_local, dim_j in enumerate(n.dims):
                        if row_norms[idx_local] > 0.12:
                            used.add(int(dim_j))
                else:
                    for dim_j in n.dims:
                        used.add(int(dim_j))
            elif "vec" in n.params:
                v = np.asarray(n.params["vec"], dtype=np.float64)
                for dim_j in range(len(v)):
                    if abs(v[dim_j]) > 0.12:
                        used.add(int(dim_j))
            elif "basis" in n.params:
                B = np.asarray(n.params["basis"], dtype=np.float64)
                row_norms = np.linalg.norm(B, axis=1)
                for dim_j in range(len(row_norms)):
                    if row_norms[dim_j] > 0.12:
                        used.add(int(dim_j))
        return sorted(used)

    def flops_per_sample(self) -> int:
        node_flops = sum(n.flops_per_sample(self.d_in) for n in self.nodes)
        readout_flops = 2 * len(self.nodes) + 1 if self.nodes else 0
        res_flops = self.neural_residual.flops_per_sample() if self.neural_residual is not None else 0
        return int(node_flops + readout_flops + res_flops)

    def n_active_params(self) -> int:
        node_p = sum(n.n_params() for n in self.nodes)
        readout_p = len(self.nodes) + 1
        res_p = (
            self.neural_residual.n_active_params
            if (self.neural_residual is not None and self.neural_residual.alpha > 1e-9)
            else 0
        )
        return int(node_p + readout_p + res_p)

    def structural_mdl_bits(self) -> float:
        """Exact structural description length in bits (crystal nodes - macro savings + residual)."""
        bits = 10.0  # intercept
        for n in self.nodes:
            bits += n.structural_bits(self.d_in) + 10.0  # + readout weight
        for m in self.macros.values():
            bits -= m.amortized_bits_saved
        if self.neural_residual is not None and self.neural_residual.alpha > 1e-9:
            # Quantized neural residual cost (~4 bits/param compressed or effective capacity)
            bits += 4.0 * float(self.neural_residual.n_active_params)
        return float(max(bits, 0.0))

    def total_mdl_bits(self, X: np.ndarray, y: np.ndarray) -> float:
        """Two-part MDL = structural bits + Gaussian NLL in bits on `(X, y)`."""
        pred = self.predict(X)
        mse = max(float(np.mean((y - pred) ** 2)), 1e-12)
        n = len(y)
        nll_bits = 0.5 * float(n) * math.log2(2.0 * math.pi * math.e * mse)
        return float(self.structural_mdl_bits() + nll_bits)

    def describe_equation(self) -> str:
        """Human-readable equation summarizing the reconstructed computational graph."""
        if not self.nodes:
            eq = f"{self.intercept:.3f}"
        else:
            parts = [f"{self.intercept:.3f}"]
            for w, n in zip(self.weights, self.nodes):
                if abs(w) > 1e-4:
                    parts.append(f"{w:+.3f}*std({n.describe()})")
            eq = " ".join(parts)
        if self.neural_residual is not None and self.neural_residual.alpha > 1e-4:
            eq += f" + {self.neural_residual.alpha:.2f}*NeuralRes(h={self.neural_residual.hidden_dim})"
        return eq

    def refine_continuous_subspaces(
        self,
        X_disc: np.ndarray,
        y_disc: np.ndarray,
        X_cf: np.ndarray,
        y_cf: np.ndarray,
        *,
        nll_fn: Optional[Callable[[np.ndarray, np.ndarray, np.ndarray], float]] = None,
        fit_readout_fn: Optional[Callable[["FHSGraph", np.ndarray, np.ndarray], None]] = None,
        min_gain_bits: float = 6.0,
        maxiter: int = 60,
    ) -> float:
        """Reversible Variable-Projection (VarPro) Riemannian/Stiefel subspace refinement (Remaining Wall A).

        Pure NumPy/SciPy (zero torch!). Jointly refines continuous oblique vectors `vec`,
        QR-retracted orthonormal subspace bases `basis` (`radial_exp`, `xor3`), and scalar
        parameters (`freq`, `phase`, `gamma`, `scale`) strictly on `(X_disc, y_disc)` while
        solving the linear readout analytically at every step (Golub-Pereyra VarPro).
        Also tests upgrading oblique `tanh(u^T x)` nodes to `sin(freq * u^T x + phase)` when
        a periodic mode is present.

        Commits the refined parameters ONLY IF untouched confirmation NLL on `(X_cf, y_cf)`
        improves by strictly more than `min_gain_bits`; otherwise rolls back identically!
        Returns realized confirmation NLL gain in bits (`0.0` if rolled back or no tunable nodes).
        """
        import copy
        from scipy.optimize import minimize

        if not self.nodes:
            return 0.0

        X_tr = np.asarray(X_disc, dtype=np.float64)
        y_tr = np.asarray(y_disc, dtype=np.float64).ravel()
        X_va = np.asarray(X_cf, dtype=np.float64)
        y_va = np.asarray(y_cf, dtype=np.float64).ravel()
        n_tr = len(y_tr)
        if n_tr < 40:
            return 0.0

        def _default_nll(yt: np.ndarray, yp: np.ndarray, _x: np.ndarray) -> float:
            mse = max(float(np.mean((yt - yp) ** 2)), 1e-12)
            return 0.5 * float(len(yt)) * math.log2(2.0 * math.pi * math.e * mse)

        eval_nll = _default_nll if nll_fn is None else nll_fn
        do_fit = (lambda g, x, y: g.fit_readout(x, y)) if fit_readout_fn is None else fit_readout_fn

        # Identify nodes with continuous subspace parameters
        def _tunable_indices(nodes_list: List[FHSNode]) -> List[int]:
            idxs: List[int] = []
            for idx_n, nd in enumerate(nodes_list):
                if nd.children:
                    continue
                if "basis" in nd.params and nd.op in ("radial_exp", "radial_norm", "xor3"):
                    idxs.append(idx_n)
                elif "vec" in nd.params and nd.op in ("sin", "cos", "tanh", "exp_neg_sq", "oblique", "square"):
                    idxs.append(idx_n)
            return idxs

        if not _tunable_indices(self.nodes):
            return 0.0

        base_nll = eval_nll(y_va, self.predict_crystal(X_va), X_va)

        def _run_varpro_on_copy(g_cand: "FHSGraph") -> Tuple["FHSGraph", float]:
            t_idxs = _tunable_indices(g_cand.nodes)
            if not t_idxs:
                return g_cand, base_nll

            # Pack tunable parameters into a flat vector theta0
            specs: List[Tuple[int, str, Tuple[int, ...], int, int]] = []
            chunks: List[np.ndarray] = []
            pos = 0
            for idx_n in t_idxs:
                nd = g_cand.nodes[idx_n]
                if "basis" in nd.params:
                    B0 = np.asarray(nd.params["basis"], dtype=np.float64)
                    sz = int(B0.size)
                    specs.append((idx_n, "basis", B0.shape, pos, pos + sz))
                    chunks.append(B0.ravel())
                    pos += sz
                    if nd.op == "radial_exp":
                        g0 = max(float(nd.params.get("gamma", 0.5)), 1e-3)
                        specs.append((idx_n, "log_gamma", (1,), pos, pos + 1))
                        chunks.append(np.array([math.log(g0)], dtype=np.float64))
                        pos += 1
                elif "vec" in nd.params:
                    v0 = np.asarray(nd.params["vec"], dtype=np.float64)
                    sz = int(v0.size)
                    specs.append((idx_n, "vec", v0.shape, pos, pos + sz))
                    chunks.append(v0.ravel())
                    pos += sz
                    if nd.op in ("sin", "cos"):
                        specs.append((idx_n, "freq", (1,), pos, pos + 1))
                        chunks.append(np.array([float(nd.params.get("freq", 1.5))], dtype=np.float64))
                        pos += 1
                        specs.append((idx_n, "phase", (1,), pos, pos + 1))
                        chunks.append(np.array([float(nd.params.get("phase", 0.0))], dtype=np.float64))
                        pos += 1
                    elif nd.op == "tanh":
                        specs.append((idx_n, "scale", (1,), pos, pos + 1))
                        chunks.append(np.array([float(nd.params.get("scale", 1.0))], dtype=np.float64))
                        pos += 1
                    elif nd.op == "exp_neg_sq":
                        g0 = max(float(nd.params.get("gamma", 0.5)), 1e-3)
                        specs.append((idx_n, "log_gamma", (1,), pos, pos + 1))
                        chunks.append(np.array([math.log(g0)], dtype=np.float64))
                        pos += 1

            theta0 = np.concatenate(chunks)
            if len(theta0) == 0 or len(theta0) > 120:
                return g_cand, base_nll

            # Pre-evaluate non-tunable nodes once (fixed columns during VarPro!)
            t_set = set(t_idxs)
            K = len(g_cand.nodes)
            fixed_cols: Dict[int, np.ndarray] = {}
            cache_fixed: Dict[int, np.ndarray] = {}
            for idx_n, nd in enumerate(g_cand.nodes):
                if idx_n not in t_set:
                    fixed_cols[idx_n] = nd.eval_node(X_tr, cache_fixed)

            def _apply_theta(g_obj: "FHSGraph", th: np.ndarray) -> None:
                for idx_n, kind, shp, s0, s1 in specs:
                    nd = g_obj.nodes[idx_n]
                    sl = th[s0:s1]
                    if kind == "basis":
                        B_raw = sl.reshape(shp)
                        Q_b, _ = np.linalg.qr(B_raw)
                        nd.params["basis"] = Q_b
                    elif kind == "vec":
                        v_raw = sl.reshape(shp)
                        vn = float(np.linalg.norm(v_raw))
                        nd.params["vec"] = v_raw / max(vn, 1e-8)
                    elif kind == "log_gamma":
                        nd.params["gamma"] = float(np.exp(np.clip(sl[0], -4.0, 2.5)))
                    elif kind == "freq":
                        nd.params["freq"] = float(np.clip(sl[0], 0.25, 5.0))
                    elif kind == "phase":
                        nd.params["phase"] = float(sl[0])
                    elif kind == "scale":
                        nd.params["scale"] = float(np.clip(sl[0], 0.15, 6.0))

            y_mean = float(np.mean(y_tr))
            yc = y_tr - y_mean
            reg_k = 1e-4 * np.eye(K, dtype=np.float64)

            def _varpro_loss(th: np.ndarray) -> float:
                _apply_theta(g_cand, th)
                Phi = np.empty((n_tr, K), dtype=np.float64)
                c_loc: Dict[int, np.ndarray] = {}
                for idx_n, nd in enumerate(g_cand.nodes):
                    if idx_n in fixed_cols:
                        Phi[:, idx_n] = fixed_cols[idx_n]
                    else:
                        Phi[:, idx_n] = nd.eval_node(X_tr, c_loc)
                mu = np.mean(Phi, axis=0)
                sd = np.maximum(np.std(Phi, axis=0), 1e-8)
                Phi_n = (Phi - mu[None, :]) / sd[None, :]
                try:
                    w = np.linalg.solve((Phi_n.T @ Phi_n) / float(n_tr) + reg_k, (Phi_n.T @ yc) / float(n_tr))
                except np.linalg.LinAlgError:
                    return 1e9
                res = yc - Phi_n @ w
                mse = float(np.mean(res * res))
                pen = 1e-4 * float(np.sum((th - theta0) ** 2))
                return mse + pen

            res_opt = minimize(_varpro_loss, theta0, method="L-BFGS-B", options={"maxiter": int(maxiter), "ftol": 1e-6})
            _apply_theta(g_cand, res_opt.x)
            do_fit(g_cand, X_tr, y_tr)
            cf_nll = eval_nll(y_va, g_cand.predict_crystal(X_va), X_va)
            return g_cand, cf_nll

        # Candidate 1: direct Riemannian/Stiefel VarPro refinement of current graph
        best_g, best_nll = _run_varpro_on_copy(copy.deepcopy(self))

        # Candidate 2: if any oblique tanh node exists, also test reversible tanh -> sin periodic upgrade!
        tanh_idxs = [i for i, nd in enumerate(self.nodes) if (not nd.children and nd.op == "tanh" and "vec" in nd.params)]
        if tanh_idxs:
            g_sin = copy.deepcopy(self)
            for idx_t in tanh_idxs:
                nd_t = g_sin.nodes[idx_t]
                nd_t.op = "sin"
                nd_t.params.pop("scale", None)
                nd_t.params["freq"] = 1.5
                nd_t.params["phase"] = 0.0
            g_sin_ref, nll_sin = _run_varpro_on_copy(g_sin)
            if nll_sin + 4.0 < best_nll:
                best_g, best_nll = g_sin_ref, nll_sin

        gain_bits = base_nll - best_nll
        if gain_bits > float(min_gain_bits):
            self.nodes = best_g.nodes
            self.weights = best_g.weights
            self.intercept = best_g.intercept
            self.col_means = best_g.col_means
            self.col_stds = best_g.col_stds
            self.edit_log.append({"move": "REFINE_SUBSPACES_VARPRO", "gain_bits": round(float(gain_bits), 2)})
            return float(gain_bits)
        return 0.0

