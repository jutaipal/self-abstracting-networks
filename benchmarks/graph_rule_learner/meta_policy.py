"""Level-3 Transferable Graph-Writing Meta-Policy (Layer Cake + Red Plenty Kantorovich Mixing).

Learns a sparse, interpretable graph-writing scoring rule from paired cross-problem
edit intervention histories using `autoseed_graph.layer_cake.layer_cake_fit_gaussian`
(exact pinned SAN Layer Cake engine!).

At transfer time on an unfamiliar target problem, combines the transferred Layer Cake
prior with target-local empirical alignment using exact Red Plenty Kantorovich optimal
mixing `alpha* = V / (V + B)` and the Kraft shadow-price acceptance gate (`delta_B > V_est`),
so out-of-family / misspecified priors are automatically attenuated (`alpha* -> 0`)!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


# Import pinned Layer Cake from autoseed_graph (with clean search path resolution)
def _load_layer_cake():
    candidates = [
        Path("/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph"),
        Path(__file__).resolve().parents[3] / "autoseed_graph",
    ]
    for cand in candidates:
        lc_file = cand / "autoseed_graph" / "layer_cake.py"
        if lc_file.exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            from autoseed_graph.layer_cake import layer_cake_fit_gaussian
            sha = hashlib.sha256(lc_file.read_bytes()).hexdigest()
            return layer_cake_fit_gaussian, sha
    raise ImportError("Could not locate autoseed_graph/layer_cake.py")


# Exact Red Plenty Kantorovich optimal mixing (mirrors san/hasa/red_plenty.py Theorems 1-6)
def kantorovich_optimal_alpha(real_var: float, planner_bias_sq: float) -> float:
    v = max(0.0, float(real_var))
    b = max(0.0, float(planner_bias_sq))
    if v + b <= 1e-18:
        return 0.0
    return float(v / (v + b))


def kraft_shadow_price_accept(bias_reduction_sq: float, est_var_cost: float) -> bool:
    return bool(float(bias_reduction_sq) > float(est_var_cost))


DESCRIPTOR_NAMES: Tuple[str, ...] = (
    "abs_corr",
    "corr_sq",
    "frontier_corr",
    "active_support",
    "is_macro_call",
    "is_fixpoint",
    "macro_usage_log",
    "is_repeat_template",
    "hop_depth_norm",
    "is_boundary_shell",
    "is_continuous_prop",
    "has_leashed_param",
    "mdl_bits_norm",
    "is_swap_upgrade",
    "ctx_split_signal",
    "pioneer_op_match",
    "pioneer_depth_match",
    "pioneer_val_r2",
    "corr_sq_over_bits",
    "abs_corr_x_macro",
    "abs_corr_x_fixpoint",
    "frontier_x_repeat",
)


@dataclass
class EditStepLog:
    """One recorded graph-writing decision step (many candidate edits on the same problem state)."""
    task_id: str
    round_idx: int
    X: np.ndarray          # (M, D) descriptor matrix
    val_gains: np.ndarray  # (M,) actual held-out val_screen/val_confirm NLL gains in bits


@dataclass
class GraphWritingPolicy:
    """Sparse learned rule for ranking graph-writing edits, with Red Plenty transfer adaptation."""
    weights: Dict[str, float] = field(default_factory=dict)
    layer_cake_sha256: str = ""
    n_source_steps: int = 0
    n_dev_steps: int = 0
    permuted: bool = False
    meta: Dict[str, Any] = field(default_factory=dict)

    def score_prior(self, X: np.ndarray) -> np.ndarray:
        if not self.weights:
            return np.zeros(X.shape[0], dtype=np.float64)
        w_vec = np.array([float(self.weights.get(nm, 0.0)) for nm in DESCRIPTOR_NAMES], dtype=np.float64)
        return X @ w_vec

    def to_dict(self) -> Dict[str, Any]:
        return {
            "weights": dict(self.weights),
            "layer_cake_sha256": self.layer_cake_sha256,
            "n_source_steps": self.n_source_steps,
            "n_dev_steps": self.n_dev_steps,
            "permuted": self.permuted,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GraphWritingPolicy":
        return cls(
            weights={str(k): float(v) for k, v in d.get("weights", {}).items()},
            layer_cake_sha256=str(d.get("layer_cake_sha256", "")),
            n_source_steps=int(d.get("n_source_steps", 0)),
            n_dev_steps=int(d.get("n_dev_steps", 0)),
            permuted=bool(d.get("permuted", False)),
            meta=dict(d.get("meta", {})),
        )


def _center_step(mat: np.ndarray) -> np.ndarray:
    return mat - np.mean(mat, axis=0, keepdims=True)


def _normalize_step_gains(gains: np.ndarray, floor: float = 4.0) -> np.ndarray:
    g = np.asarray(gains, dtype=np.float64).ravel()
    scale = max(float(floor), float(np.max(np.abs(g))) if g.size else 1.0)
    return (g - float(np.mean(g))) / scale


def fit_meta_policy_layer_cake(
    source_logs: Sequence[EditStepLog],
    dev_logs: Sequence[EditStepLog],
    *,
    permute_tasks: bool = False,
    seed: int = 1230,
) -> GraphWritingPolicy:
    """Learn a sparse transferable graph-writing rule using Layer Cake (`layer_cake_fit_gaussian`).

    If `permute_tasks=True`, performs a dependence-preserving permutation across whole
    source decision steps (breaking link between descriptors and outcomes while keeping
    within-step dependence intact) as an honest null control.
    """
    layer_cake_fit_gaussian, lc_sha = _load_layer_cake()
    if not source_logs or not dev_logs:
        return GraphWritingPolicy(layer_cake_sha256=lc_sha, permuted=permute_tasks)

    src_list = list(source_logs)
    if permute_tasks:
        rng = np.random.default_rng(seed + 556)
        # Strictly destroy descriptor-to-outcome alignment within each decision step while
        # preserving exact per-step gain distribution & feature covariance (true null control!).
        X_tr_blocks = [_center_step(s.X) for s in src_list]
        y_tr_blocks = [_normalize_step_gains(rng.permutation(s.val_gains)) for s in src_list]
    else:
        X_tr_blocks = [_center_step(s.X) for s in src_list]
        y_tr_blocks = [_normalize_step_gains(s.val_gains) for s in src_list]

    X_va_blocks = [_center_step(s.X) for s in dev_logs]
    y_va_blocks = [_normalize_step_gains(s.val_gains) for s in dev_logs]

    X_tr = np.vstack(X_tr_blocks)
    y_tr = np.concatenate(y_tr_blocks)
    X_va = np.vstack(X_va_blocks)
    y_va = np.concatenate(y_va_blocks)

    sd = np.maximum(1e-8, np.std(X_tr, axis=0))
    model = layer_cake_fit_gaussian(
        X_tr / sd, y_tr,
        X_va / sd, y_va,
        max_layers=8,
        per_layer_k=1,
        l2_reg=1.0,
        n_null=39,
        alpha=0.05,
        hypersphere_compress=False,
        max_corr=0.98,
        seed=seed,
    )
    ids = np.asarray(model["active_ids"], dtype=int)
    w_raw = np.asarray(model["weights"], dtype=np.float64)
    weights = {DESCRIPTOR_NAMES[int(i)]: float(w / sd[int(i)]) for i, w in zip(ids, w_raw)}
    return GraphWritingPolicy(
        weights=weights,
        layer_cake_sha256=lc_sha,
        n_source_steps=len(src_list),
        n_dev_steps=len(dev_logs),
        permuted=permute_tasks,
        meta={"n_active_descriptors": len(weights), "val_r2_proxy": float(model.get("val_r2", 0.0)) if isinstance(model, dict) else 0.0},
    )


class RedPlentyTransferMixer:
    """Online Kantorovich-Novozhilov prior mixer for adapting a transferred graph-writing
    policy to an unfamiliar target problem.

    Tracks observed `(prior_score, local_score, actual_val_gain)` tuples on the target
    problem and computes exact Kantorovich `alpha* = V / (V + B)` to decide how much
    trust to place in the transferred policy vs. purely local residual alignment.
    """

    def __init__(self, policy: GraphWritingPolicy, *, initial_alpha: float = 0.75) -> None:
        self.policy = policy
        self.alpha: float = float(initial_alpha) if policy.weights else 0.0
        self.prior_rejected: bool = not bool(policy.weights)
        self._obs_prior: List[float] = []
        self._obs_local: List[float] = []
        self._obs_gain: List[float] = []

    @staticmethod
    def _zscore(v: np.ndarray) -> np.ndarray:
        s = float(np.std(v))
        if s < 1e-10:
            return np.zeros_like(v)
        return (v - float(np.mean(v))) / s

    def score_candidates(self, X: np.ndarray) -> np.ndarray:
        # Local analytical baseline: corr_sq_over_bits + corr_sq (indices 1 and 18)
        idx_csq = DESCRIPTOR_NAMES.index("corr_sq")
        idx_eff = DESCRIPTOR_NAMES.index("corr_sq_over_bits")
        local_s = self._zscore(X[:, idx_csq] + 0.25 * X[:, idx_eff])
        if self.prior_rejected or not self.policy.weights:
            return local_s
        prior_s = self._zscore(self.policy.score_prior(X))
        return (1.0 - self.alpha) * local_s + self.alpha * prior_s

    def update(self, X_tried: np.ndarray, actual_gains: np.ndarray) -> float:
        """Update Kantorovich mixing weight `alpha*` from observed target-problem outcomes."""
        if not self.policy.weights or len(actual_gains) < 3:
            return self.alpha
        idx_csq = DESCRIPTOR_NAMES.index("corr_sq")
        idx_eff = DESCRIPTOR_NAMES.index("corr_sq_over_bits")
        p_z = self._zscore(self.policy.score_prior(X_tried))
        l_z = self._zscore(X_tried[:, idx_csq] + 0.25 * X_tried[:, idx_eff])
        g_z = self._zscore(actual_gains)
        self._obs_prior.extend(p_z.tolist())
        self._obs_local.extend(l_z.tolist())
        self._obs_gain.extend(g_z.tolist())

        if len(self._obs_gain) < 4:
            return self.alpha

        P = np.asarray(self._obs_prior, dtype=np.float64)
        L = np.asarray(self._obs_local, dtype=np.float64)
        G = np.asarray(self._obs_gain, dtype=np.float64)

        # Check sign alignment: reject inverted / anti-correlated prior immediately!
        corr_p = float(np.corrcoef(P, G)[0, 1]) if float(np.std(P)) > 1e-8 and float(np.std(G)) > 1e-8 else 0.0
        if corr_p < 0.05:
            self.alpha = 0.0
            self.prior_rejected = True
            return self.alpha

        # Estimate prior bias squared B and local estimation error variance V
        B = float(np.mean((G - P) ** 2))
        V = float(np.mean((G - L) ** 2))
        alpha_star = kantorovich_optimal_alpha(V, B)
        # Kraft shadow-price acceptance: accept prior mixing iff it lowers MSE vs local alone
        mixed = (1.0 - alpha_star) * L + alpha_star * P
        mse_mix = float(np.mean((G - mixed) ** 2))
        var_cost = 1.0 / max(len(G), 1)
        if kraft_shadow_price_accept(V - mse_mix, 0.25 * var_cost):
            self.alpha = float(np.clip(alpha_star, 0.1, 0.92))
            self.prior_rejected = False
        else:
            self.alpha = float(np.clip(0.5 * alpha_star, 0.0, 0.5))
        return self.alpha
