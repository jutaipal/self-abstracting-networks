"""Opt-in Bidirectional Neural Residual Self-Abstraction for H-ASA (`san.hasa.bidirectional_residual`).

Extends H-ASA so Crystal (explicit, reusable, Kraft-MDL-gated symbolic abstractions) and
Fluid (a predictive neural residual learner) actively support each other in an iterative,
strictly reversible loop without modifying any default H-ASA or `SANSession` behavior:

  1. **Crystal -> Fluid (Calibrated Feature Injection, respecting Laws 1–3):**
     - Additive residual peeling: Fluid fits `r^(t) = y - f_C^(t)(x)` instead of raw `y`.
     - Zero-initialized additive + multiplicative (FiLM) injection of standardized active
       Crystal features `Phi_C^(t)(x)` with an explicit L2 leash (`injection_l2`) and smooth
       OOD saturation (`c * tanh(z / c)`). At initialization, injection weights are exact
       zeros -> zero Data Processing Inequality (DPI) floor and minimal shuffled-prior tax.
  2. **Fluid -> Crystal (Augmented-Space Gradient/Hessian Harvesting):**
     - Computes exact PyTorch autograd 1st-order gradients `(g_x, g_phi)` and 2nd-order mixed
       Hessians `(H_xx, H_phix, H_phiphi)` on `val_screen`.
     - Proposes declarative `FeatureSpec` abstractions to Crystal: 1D raw terms, 2D/3D raw
       interactions, unary warps of existing Crystal features, AND coupled compositions
       `compose(prod, [phi_a, x_j])` / `compose(prod, [phi_a, phi_b])` enabled specifically
       by injecting Crystal into Fluid.
  3. **Deflated-Fluid Joint Confirmation & Kantorovich Rebalancing:**
     - Every Crystal edit is confirmed strictly on untouched `val_confirm` using anytime
       telescoping Kraft-MDL bounds, testing both *economic crystallization* (transferring
       mechanisms from Fluid to Crystal without hurting joint loss) and *joint discovery*
       (discovering weak mechanisms masked by dominant dense neural residuals).
     - After each revision, Fluid's scalar weight `alpha_t in [0, 1]` is rebalanced on
       `val_screen` via finite-sample Kantorovich projection (or group-robust Red Plenty
       continuous mixing when `groups_screen` is provided) and gated by Kraft-MDL on
       untouched `val_confirm`.
  4. **Reversibility & Complexity Tracking:**
     - If Crystal absorbs all explainable structure (or on pure nulls), Fluid is reversibly
       deactivated (`alpha_t = 0`), restoring 100% interpretable coverage and OOD safety.
     - Redundant Crystal features are reversibly pruned by backward MDL elimination on
       `val_confirm`, and any round whose combined Crystal+Fluid degrades `val_confirm` NLL
       rolls back cleanly to the best checkpoint.
     - Logs per-round interpretable coverage, remaining neural complexity (Sobolev H1/H2
       gradient & Hessian energies, Frobenius weight norm, hidden effective rank, residual
       variance ratio), and unexplained-structure opportunity (`r_BB`).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.core.types import Prediction, Rule, UncertaintyEstimate
from san.eval.metrics import evaluate_predictor_f45
from san.guards.kraft import kraft_selection_bits
from san.session.engine import (
    SANSession,
    _feature_depth,
    _gaussian_profile_nll_bits,
    eval_feature_spec,
    make_feature_spec,
)
from san.session.types import FeatureSpec

from .gpu_guard import compute_adaptive_fluid_width, query_live_gpu_memory_mb
from .orchestrator import estimate_nonlinear_residual_rbb
from .red_plenty import fit_kantorovich_continuous_mixer
from .types import PillarProposal


# ==============================================================================
# Configuration & Telemetry Data Contracts
# ==============================================================================
@dataclass(frozen=True)
class BidirectionalConfig:
    """Opt-in configuration for Bidirectional Crystal <-> Fluid Self-Abstraction."""

    max_rounds: int = 4
    crystal_steps_per_round: int = 3
    fluid_hidden_dim: int = 64
    fluid_depth: int = 2
    fluid_epochs_per_round: int = 120
    fluid_min_epochs: int = 40
    fluid_patience: int = 25
    fluid_lr: float = 1e-2
    fluid_weight_decay: float = 1e-3
    injection_l2: float = 3.0e-2
    injection_min_screen_gain: float = 0.005
    injection_clip: float = 8.0
    # "calibrated_gated" | "additive_only" | "wide_uncalibrated" | "none"
    injection_mode: str = "calibrated_gated"
    enable_fluid_to_crystal: bool = True
    enable_rebalance: bool = True
    enable_reversibility: bool = True
    enable_backward_prune: bool = True
    enable_confounder_guard: bool = True
    protected_feature_indices: Optional[Tuple[int, ...]] = None
    kraft_alpha: float = 0.05
    fluid_retention_bits: float = 6.0
    crystal_ridge_alpha: float = 1e-2
    # Adaptive val_screen Crystal shrinkage (Lean 4 Thms 11-12): stays at low-bias `crystal_ridge_alpha`
    # on high-SNR physics laws, only adopting higher shrinkage if val_screen MSE improves by >= 1%.
    adaptive_crystal_ridge: bool = False
    crystal_ridge_grid: Tuple[float, ...] = (1e-2, 1.0, 10.0, 100.0)
    adaptive_ridge_min_rel_gain: float = 0.01
    max_neural_proposals_per_round: int = 10
    max_crystal_accepts_per_round: int = 3
    min_fluid_screen_r2_for_harvest: float = 0.015
    worst_group_weight: float = 0.35
    rich_primitives: bool = True
    # Hierarchical staged neural-residue compression ladder (Lean 4 IterativeNeuralResidueTheory Thms 1-8):
    # climbs primitive complexity stages 0 (linear) -> 1 (unary/pairwise) -> 2 (3-way/composed) -> 3 (rich)
    # gated by the neural-residue oracle, with reversible backward pruning and adaptive GPU width shrinkage.
    progressive_primitive_ladder: bool = False
    adaptive_fluid_width: bool = False
    min_fluid_hidden_dim: int = 16
    cat_threshold: float = 1.5
    device: str = "cpu"
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FluidComplexityMetrics:
    """Quantitative complexity of the remaining neural residual problem at round `t`."""

    residual_var_ratio: float           # Var(y_sc - f_C) / Var(y_sc)
    fluid_screen_r2_on_resid: float     # R^2 of Fluid on Crystal residual (val_screen)
    grad_energy_h1: float               # E[||grad_x (alpha * g_F)||_2^2] on val_screen
    hessian_energy_h2: float            # E[||Hess_xx (alpha * g_F)||_F^2] on val_screen
    phi_grad_energy: float              # E[||grad_phi (alpha * g_F)||_2^2] on val_screen
    phi_x_hessian_energy: float         # E[||Hess_{phi,x} (alpha * g_F)||_F^2] on val_screen
    weight_frobenius_norm: float        # alpha * sqrt(sum ||W||_F^2)
    injection_weight_norm: float        # sqrt(||W_phi||_F^2 + ||V_phi||_F^2)
    hidden_effective_rank: float        # Roy-Vetterli spectral entropy rank of last hidden layer
    combined_rbb_r2: float              # Nonlinear residual r_BB on y_sc - (f_C + alpha * g_F)

    def to_dict(self) -> Dict[str, float]:
        return {k: round(float(v), 6) for k, v in asdict(self).items()}


@dataclass
class RoundTelemetry:
    """Per-round audit record of Crystal, Fluid, rebalancing, reversibility, and complexity."""

    round_idx: int
    n_crystal_features: int
    crystal_feature_ids: List[str]
    accepted_this_round: List[str]
    accepted_origins: List[str]
    pruned_this_round: List[str]
    rolled_back: bool
    fluid_alpha_raw: float
    fluid_alpha_active: float
    fluid_confirm_gain_bits: float
    fluid_retained: bool
    screen_crystal_rmse: float
    screen_joint_rmse: float
    confirm_crystal_rmse: float
    confirm_joint_rmse: float
    confirm_crystal_r2: float
    confirm_joint_r2: float
    interpretable_coverage_var: float
    interpretable_coverage_r2: float
    complexity: FluidComplexityMetrics
    n_neural_proposals: int
    top_neural_proposals: List[str]
    wall_seconds: float
    primitive_stage: int = 3
    fluid_hidden_dim_used: int = 64
    gpu_allocated_mb: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["complexity"] = self.complexity.to_dict()
        return d


@dataclass
class BidirectionalReport:
    """Complete audit report for a `BidirectionalResidualAbstractor` run."""

    config: Dict[str, Any]
    n_rounds_completed: int
    final_crystal_features: List[str]
    final_crystal_origins: Dict[str, str]
    final_fluid_alpha: float
    final_fluid_retained: bool
    final_interpretable_coverage_var: float
    final_interpretable_coverage_r2: float
    final_confirm_rmse: float
    final_confirm_r2: float
    final_confirm_crystal_rmse: float
    final_confirm_crystal_r2: float
    cumulative_candidates_tested: int
    n_neural_discovered_features: int
    n_compositional_features: int
    n_pruned_features: int
    n_rollbacks: int
    confounder_standalone_r2: float
    unexplained_opportunity: Dict[str, Any]
    rounds: List[RoundTelemetry]
    wall_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "config": dict(self.config),
            "n_rounds_completed": int(self.n_rounds_completed),
            "final_crystal_features": list(self.final_crystal_features),
            "final_crystal_origins": dict(self.final_crystal_origins),
            "final_fluid_alpha": round(float(self.final_fluid_alpha), 6),
            "final_fluid_retained": bool(self.final_fluid_retained),
            "final_interpretable_coverage_var": round(float(self.final_interpretable_coverage_var), 6),
            "final_interpretable_coverage_r2": round(float(self.final_interpretable_coverage_r2), 6),
            "final_confirm_rmse": round(float(self.final_confirm_rmse), 6),
            "final_confirm_r2": round(float(self.final_confirm_r2), 6),
            "final_confirm_crystal_rmse": round(float(self.final_confirm_crystal_rmse), 6),
            "final_confirm_crystal_r2": round(float(self.final_confirm_crystal_r2), 6),
            "cumulative_candidates_tested": int(self.cumulative_candidates_tested),
            "n_neural_discovered_features": int(self.n_neural_discovered_features),
            "n_compositional_features": int(self.n_compositional_features),
            "n_pruned_features": int(self.n_pruned_features),
            "n_rollbacks": int(self.n_rollbacks),
            "confounder_standalone_r2": round(float(self.confounder_standalone_r2), 6),
            "unexplained_opportunity": dict(self.unexplained_opportunity),
            "rounds": [r.to_dict() for r in self.rounds],
            "wall_seconds": round(float(self.wall_seconds), 4),
        }


# ==============================================================================
# Finite-Sample Math Helpers (Coverage, Rank, Kantorovich Rebalancing)
# ==============================================================================
def compute_interpretable_coverage(
    y_true: np.ndarray,
    pred_crystal: np.ndarray,
    pred_fluid_scaled: np.ndarray,
) -> Tuple[float, float]:
    """Compute `(var_share, r2_share)` interpretable coverage in `[0, 1]`.

    - `var_share = Var(f_C) / (Var(f_C) + Var(alpha * g_F))` (returns 1.0 if both are constant).
    - `r2_share = clip(max(0, R^2_crystal) / max(1e-8, R^2_total), 0, 1)` (returns 1.0 if
      Fluid is inactive and Crystal matches total, or if no signal is predicted).
    """
    y = np.asarray(y_true, dtype=np.float64).ravel()
    fc = np.asarray(pred_crystal, dtype=np.float64).ravel()
    ff = np.asarray(pred_fluid_scaled, dtype=np.float64).ravel()
    var_c = float(np.var(fc))
    var_f = float(np.var(ff))
    if var_c + var_f <= 1e-12:
        var_share = 1.0
    else:
        var_share = float(np.clip(var_c / (var_c + var_f), 0.0, 1.0))

    y_var = float(np.var(y))
    if y_var <= 1e-12:
        return var_share, 1.0
    r2_c = 1.0 - float(np.mean((y - fc) ** 2)) / y_var
    r2_tot = 1.0 - float(np.mean((y - (fc + ff)) ** 2)) / y_var
    if var_f <= 1e-12:
        r2_share = 1.0
    elif r2_tot <= 1e-8:
        r2_share = 1.0 if r2_c >= r2_tot - 1e-8 else 0.0
    else:
        r2_share = float(np.clip(max(0.0, r2_c) / max(1e-8, r2_tot), 0.0, 1.0))
    return var_share, r2_share


def effective_representation_rank(H: np.ndarray) -> float:
    """Roy–Vetterli (2007) spectral entropy effective rank of a hidden activation matrix."""
    H2 = np.atleast_2d(np.asarray(H, dtype=np.float64))
    if H2.shape[0] < 2 or H2.shape[1] < 1:
        return 0.0
    Hc = H2 - np.mean(H2, axis=0, keepdims=True)
    if float(np.linalg.norm(Hc)) <= 1e-12:
        return 0.0
    s = np.linalg.svd(Hc, compute_uv=False)
    e = s * s
    tot = float(np.sum(e))
    if tot <= 1e-12:
        return 0.0
    p = e / tot
    p = p[p > 1e-12]
    ent = -float(np.sum(p * np.log(p)))
    return float(math.exp(ent))


def fit_kantorovich_fluid_alpha(
    y_screen: np.ndarray,
    pred_crystal_screen: np.ndarray,
    pred_fluid_screen: np.ndarray,
    *,
    groups_screen: Optional[np.ndarray] = None,
    worst_group_weight: float = 0.35,
    reg_eps: float = 1e-6,
) -> float:
    """Exact finite-sample Kantorovich / Red-Plenty rebalancing weight `alpha* in [0, 1]`.

    Minimizes MSE of `f_C + alpha * g_F` on `val_screen` (or worst-group-regularized MSE
    via `fit_kantorovich_continuous_mixer` when `groups_screen` is provided).
    """
    y = np.asarray(y_screen, dtype=np.float64).ravel()
    fc = np.asarray(pred_crystal_screen, dtype=np.float64).ravel()
    gf = np.asarray(pred_fluid_screen, dtype=np.float64).ravel()
    r = y - fc
    if float(np.dot(gf, gf)) <= 1e-12:
        return 0.0
    if groups_screen is not None:
        # Express f_C + alpha * g_F == (1 - alpha) * f_C + alpha * (f_C + g_F)
        kmix = fit_kantorovich_continuous_mixer(
            fc,
            fc + gf,
            y,
            groups=groups_screen,
            worst_group_weight=worst_group_weight,
            reject_alpha_thresh=0.01,
        )
        return 0.0 if kmix.prior_rejected else float(kmix.alpha_star)

    num = float(np.dot(r, gf))
    den = float(np.dot(gf, gf)) + float(reg_eps) * float(len(y))
    if num <= 0.0 or den <= 1e-12:
        return 0.0
    return float(np.clip(num / den, 0.0, 1.0))


# ==============================================================================
# Calibrated Residual Neural Network (PyTorch, Lazy Imported)
# ==============================================================================
def _build_fluid_mlp(
    d_x: int,
    d_phi: int,
    hidden_dim: int,
    depth: int,
    injection_mode: str,
    injection_clip: float,
) -> Any:
    """Construct a PyTorch `CalibratedFluidMLP` obeying Feature-Injection Laws 1–3."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CalibratedFluidMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.d_x = int(d_x)
            self.d_phi = int(d_phi)
            self.hidden_dim = int(hidden_dim)
            self.depth = int(max(1, depth))
            self.injection_mode = str(injection_mode)
            self.injection_clip = float(max(1.0, injection_clip))

            use_phi = (self.d_phi > 0) and (self.injection_mode != "none")
            self.use_phi = use_phi

            if use_phi and self.injection_mode == "wide_uncalibrated":
                # Law-3 ablation: wide uncalibrated concatenation into layer 1
                self.fc_x = nn.Linear(self.d_x + self.d_phi, self.hidden_dim)
                self.phi_add = None
                self.phi_mul = None
                self.phi_skip = None
            else:
                self.fc_x = nn.Linear(self.d_x, self.hidden_dim)
                if use_phi:
                    # Zero-initialized additive injection (exact identity at step 0, nonzero grad!)
                    self.phi_add = nn.Linear(self.d_phi, self.hidden_dim, bias=False)
                    nn.init.zeros_(self.phi_add.weight)
                    if self.injection_mode == "calibrated_gated":
                        # Zero-initialized FiLM multiplicative gate: h * (1 + tanh(V_phi @ phi))
                        self.phi_mul = nn.Linear(self.d_phi, self.hidden_dim, bias=False)
                        nn.init.zeros_(self.phi_mul.weight)
                        # Zero-initialized bilinear coupling at readout head
                        self.phi_skip = nn.Linear(self.d_phi, self.hidden_dim, bias=False)
                        nn.init.zeros_(self.phi_skip.weight)
                    else:
                        self.phi_mul = None
                        self.phi_skip = None
                else:
                    self.phi_add = None
                    self.phi_mul = None
                    self.phi_skip = None

            self.hidden_layers = nn.ModuleList(
                [nn.Linear(self.hidden_dim, self.hidden_dim) for _ in range(max(0, self.depth - 1))]
            )
            self.out_head = nn.Linear(self.hidden_dim, 1)

        def injection_parameters(self) -> List[Any]:
            params: List[Any] = []
            for mod in (self.phi_add, self.phi_mul, self.phi_skip):
                if mod is not None:
                    params.extend(list(mod.parameters()))
            return params

        def trunk_parameters(self) -> List[Any]:
            inj_ids = {id(p) for p in self.injection_parameters()}
            return [p for p in self.parameters() if id(p) not in inj_ids]

        def forward_with_hidden(self, x_std: Any, phi_std: Optional[Any] = None) -> Tuple[Any, Any]:
            c = self.injection_clip
            if self.use_phi and phi_std is not None and self.d_phi > 0:
                if self.injection_mode == "wide_uncalibrated":
                    h = F.silu(self.fc_x(torch.cat([x_std, phi_std], dim=1)))
                else:
                    # BUG-020: Smoothly saturate raw `x_std` with the same C-infinity envelope
                    # `c * tanh(z / c)` already applied to `phi_std`, preventing 30-75 sigma OOD
                    # covariate spikes (e.g. high-z SDSS galaxies) from detonating Fluid residuals
                    # while remaining linear (slope 1) across the in-distribution domain.
                    x_b = c * torch.tanh(x_std / c)
                    phi_b = c * torch.tanh(phi_std / c)
                    pre = self.fc_x(x_b)
                    if self.phi_add is not None:
                        pre = pre + self.phi_add(phi_b)
                    h = F.silu(pre)
                    if self.phi_mul is not None:
                        h = h * (1.0 + torch.tanh(self.phi_mul(phi_b)))
                for lay in self.hidden_layers:
                    h = h + 0.5 * F.silu(lay(h))
                if self.phi_skip is not None:
                    phi_b = c * torch.tanh(phi_std / c)
                    h = h * (1.0 + 0.5 * torch.tanh(self.phi_skip(phi_b)))
            else:
                x_b = x_std if self.injection_mode == "wide_uncalibrated" else (c * torch.tanh(x_std / c))
                h = F.silu(self.fc_x(x_b))
                for lay in self.hidden_layers:
                    h = h + 0.5 * F.silu(lay(h))
            out = self.out_head(h).squeeze(-1)
            return out, h

        def forward(self, x_std: Any, phi_std: Optional[Any] = None) -> Any:
            out, _ = self.forward_with_hidden(x_std, phi_std)
            return out

    return CalibratedFluidMLP()


@dataclass
class _FittedFluidState:
    """Immutable snapshot of a fitted Fluid neural residual predictor."""

    model: Any                              # CalibratedFluidMLP or None
    x_mean: np.ndarray
    x_std: np.ndarray
    phi_specs: List[FeatureSpec]
    phi_mean: np.ndarray
    phi_std: np.ndarray
    target_mean: float
    target_scale: float
    alpha_raw: float
    alpha_active: float
    retained: bool
    confirm_gain_bits: float
    screen_r2_on_resid: float
    protected_mask: np.ndarray
    device: str = "cpu"

    def predict_raw(self, X: np.ndarray, crystal_eval_fn: Callable[[np.ndarray, Sequence[FeatureSpec]], np.ndarray]) -> np.ndarray:
        """Unscaled Fluid prediction `g_F(x, Phi_C(x))`."""
        n = len(X)
        if self.model is None or self.target_scale <= 1e-12:
            return np.zeros(n, dtype=np.float64)
        import torch

        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Xs = (X2 - self.x_mean) / self.x_std
        if np.any(self.protected_mask):
            Xs[:, self.protected_mask] = 0.0
        dev = torch.device(self.device)
        xt = torch.tensor(Xs, dtype=torch.float32, device=dev)
        pt = None
        if self.phi_specs:
            P = crystal_eval_fn(X2, self.phi_specs)
            Ps = (P - self.phi_mean) / self.phi_std
            pt = torch.tensor(Ps, dtype=torch.float32, device=dev)
        self.model.eval()
        with torch.no_grad():
            pred_n = self.model(xt, pt).detach().cpu().numpy().astype(np.float64).ravel()
        return self.target_mean + self.target_scale * pred_n

    def predict_scaled(self, X: np.ndarray, crystal_eval_fn: Callable[[np.ndarray, Sequence[FeatureSpec]], np.ndarray]) -> np.ndarray:
        if (not self.retained) or self.alpha_active <= 0.0 or self.model is None:
            return np.zeros(len(X), dtype=np.float64)
        return float(self.alpha_active) * self.predict_raw(X, crystal_eval_fn)


# ==============================================================================
# Bidirectional Crystal <-> Fluid Self-Abstractor
# ==============================================================================
class BidirectionalResidualAbstractor:
    """Opt-in Bidirectional Neural Residual Self-Abstractor for H-ASA.

    Strict anti-leakage contract:
      - `(X_train, y_train)` : fits Crystal linear weights and Fluid MLP weights.
      - `(X_screen, y_screen)`: Fluid early stopping, Neural Pioneer autograd harvesting,
        candidate ranking, Kantorovich rebalancing `alpha_t`, and residual diagnostics.
      - `(X_confirm, y_confirm)`: strictly untouched confirmation vault for anytime
        telescoping Kraft-MDL Crystal acceptance, backward pruning, Fluid retention,
        and reversibility rollbacks.
    """

    def __init__(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_screen: np.ndarray,
        y_screen: np.ndarray,
        X_confirm: np.ndarray,
        y_confirm: np.ndarray,
        *,
        config: Optional[BidirectionalConfig] = None,
        groups_screen: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        feature_units: Optional[Sequence[Optional[str]]] = None,
    ) -> None:
        self.config = config or BidirectionalConfig()
        self.X_train = np.atleast_2d(np.asarray(X_train, dtype=np.float64))
        self.y_train = np.asarray(y_train, dtype=np.float64).ravel()
        self.X_screen = np.atleast_2d(np.asarray(X_screen, dtype=np.float64))
        self.y_screen = np.asarray(y_screen, dtype=np.float64).ravel()
        self.X_confirm = np.atleast_2d(np.asarray(X_confirm, dtype=np.float64))
        self.y_confirm = np.asarray(y_confirm, dtype=np.float64).ravel()
        self.groups_screen = None if groups_screen is None else np.asarray(groups_screen).ravel()

        self.n_features = int(self.X_train.shape[1])
        self.feature_names = (
            [str(nm) for nm in feature_names]
            if feature_names is not None
            else [f"x{j}" for j in range(self.n_features)]
        )
        self.feature_units = list(feature_units) if feature_units is not None else None

        # Protected / confounder mask (strictly masked from BOTH Crystal and Fluid when enabled)
        self.protected_set = set()
        if self.config.enable_confounder_guard and self.config.protected_feature_indices:
            for idx in self.config.protected_feature_indices:
                ii = int(idx)
                if 0 <= ii < self.n_features:
                    self.protected_set.add(ii)
        self.protected_mask = np.array([j in self.protected_set for j in range(self.n_features)], dtype=bool)

        # Train-only feature statistics (zero val/test leakage!)
        self._x_mean = np.mean(self.X_train, axis=0)
        self._x_std = np.maximum(np.std(self.X_train, axis=0), 1e-6)
        self._train_pos_floors: List[Optional[float]] = []
        self._train_is_cont: List[bool] = []
        self._train_medians = np.median(self.X_train, axis=0)
        for j in range(self.n_features):
            col = self.X_train[:, j]
            mn = float(np.min(col))
            self._train_is_cont.append(len(np.unique(np.round(col, 6))) > 12)
            self._train_pos_floors.append(max(1e-12, 0.01 * mn) if (mn > 0.0 and float(np.std(col)) > 1e-8) else None)

        # Inner SANSession aligned to EXACT caller-provided (val_screen, val_confirm) split!
        X_val_cat = np.vstack([self.X_screen, self.X_confirm])
        y_val_cat = np.concatenate([self.y_screen, self.y_confirm])
        n_sc = len(self.y_screen)
        n_cf = len(self.y_confirm)
        # Mask protected columns inside SANSession's copy of X so autonomous screening never picks them
        X_tr_san = self.X_train.copy()
        X_va_san = X_val_cat.copy()
        if np.any(self.protected_mask):
            X_tr_san[:, self.protected_mask] = 0.0
            X_va_san[:, self.protected_mask] = 0.0

        self._san = SANSession(
            X_tr_san,
            self.y_train,
            X_va_san,
            y_val_cat,
            strategy={
                "interaction_order": 2,
                "ridge_alpha": float(self.config.crystal_ridge_alpha),
                "max_candidates": 28,
                "max_accept_per_round": 1,
                "rich_primitives": bool(self.config.rich_primitives),
                "enable_composition": bool(self.config.rich_primitives),
                "enable_periodic": bool(self.config.rich_primitives),
                "enable_log_lens": bool(self.config.rich_primitives),
                "max_stall_rounds": 99,
            },
            kraft_alpha=float(self.config.kraft_alpha),
            val_confirm_frac=0.35,
            feature_names=self.feature_names,
            feature_units=self.feature_units,
            cat_threshold=float(self.config.cat_threshold),
            task="regression",
            seed=int(self.config.seed),
        )
        # Pin exact screen/confirm split indices (zero cross-split contamination!)
        self._san._val_screen_idx = np.arange(0, n_sc, dtype=np.int64)
        self._san._val_confirm_idx = np.arange(n_sc, n_sc + n_cf, dtype=np.int64)

        # Active Crystal state (list of FeatureSpecs + train-standardized Ridge weights)
        self.active_features: List[FeatureSpec] = []
        self._crystal_col_mean: np.ndarray = np.zeros(0, dtype=np.float64)
        self._crystal_col_std: np.ndarray = np.ones(0, dtype=np.float64)
        self._crystal_weights: np.ndarray = np.zeros(0, dtype=np.float64)
        self._crystal_bias: float = float(np.mean(self.y_train))
        self._crystal_resid_std: float = max(float(np.std(self.y_train)), 1e-4)

        # Active Fluid state
        self._fluid: _FittedFluidState = self._empty_fluid_state()
        self._joint_sigma_cal: float = max(float(np.std(self.y_train)), 1e-4)

        # Cumulative anytime Kraft search accounting & provenance
        self._kraft_step: int = 0
        self.cumulative_candidates_tested: int = 0
        self._rejected_ids: set = set()
        self.round_history: List[RoundTelemetry] = []
        self._n_pruned_total: int = 0
        self._n_rollbacks_total: int = 0
        self._confounder_standalone_r2: float = 0.0
        self._last_report: Optional[BidirectionalReport] = None

    # ------------------------------------------------------------------
    # Crystal Helpers (Pure Train-Only Fitting, Zero Leakage)
    # ------------------------------------------------------------------
    def _empty_fluid_state(self) -> _FittedFluidState:
        return _FittedFluidState(
            model=None,
            x_mean=self._x_mean.copy(),
            x_std=self._x_std.copy(),
            phi_specs=[],
            phi_mean=np.zeros(0, dtype=np.float64),
            phi_std=np.ones(0, dtype=np.float64),
            target_mean=0.0,
            target_scale=0.0,
            alpha_raw=0.0,
            alpha_active=0.0,
            retained=False,
            confirm_gain_bits=0.0,
            screen_r2_on_resid=0.0,
            protected_mask=self.protected_mask.copy(),
            device=self.config.device,
        )

    def _eval_specs_matrix(self, X: np.ndarray, specs: Sequence[FeatureSpec]) -> np.ndarray:
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if not specs:
            return np.zeros((len(X2), 0), dtype=np.float64)
        cols = [eval_feature_spec(sp, X2, train_stats=None) for sp in specs]
        return np.column_stack(cols)

    def _fit_crystal_weights(
        self,
        specs: Sequence[FeatureSpec],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
        """Fit train-standardized Ridge Crystal model strictly on `(X_train, y_train)`."""
        y_tr = self.y_train
        bias = float(np.mean(y_tr))
        if not specs:
            return (
                np.zeros(0, dtype=np.float64),
                np.ones(0, dtype=np.float64),
                np.zeros(0, dtype=np.float64),
                bias,
                max(float(np.std(y_tr - bias)), 1e-4),
            )
        M = self._eval_specs_matrix(self.X_train, specs)
        mu = np.mean(M, axis=0)
        sd = np.maximum(np.std(M, axis=0), 1e-6)
        Z = (M - mu[None, :]) / sd[None, :]
        k = Z.shape[1]
        ZtZ = Z.T @ Z
        Zty = Z.T @ (y_tr - bias)
        base_alpha = float(self.config.crystal_ridge_alpha)
        eye_k = np.eye(k, dtype=np.float64)
        w = np.linalg.solve(ZtZ + base_alpha * eye_k, Zty)
        chosen_alpha = base_alpha

        if self.config.adaptive_crystal_ridge and len(self.y_screen) >= 8:
            M_sc = self._eval_specs_matrix(self.X_screen, specs)
            Z_sc = (M_sc - mu[None, :]) / sd[None, :]
            y_sc = self.y_screen
            base_mse_sc = float(np.mean((y_sc - (bias + Z_sc @ w)) ** 2))
            best_mse_sc = base_mse_sc
            best_w = w
            min_gain = max(0.0, float(self.config.adaptive_ridge_min_rel_gain))
            for cand_a in self.config.crystal_ridge_grid:
                ca = float(cand_a)
                if ca <= base_alpha + 1e-12:
                    continue
                w_cand = np.linalg.solve(ZtZ + ca * eye_k, Zty)
                mse_cand = float(np.mean((y_sc - (bias + Z_sc @ w_cand)) ** 2))
                # Require meaningful relative val_screen MSE reduction over low-bias base_alpha
                # so high-SNR physical laws stay unshrunk (zero Stage-0 echo leakage, Lean Thm 11).
                if mse_cand < best_mse_sc and mse_cand <= base_mse_sc * (1.0 - min_gain):
                    best_mse_sc = mse_cand
                    best_w = w_cand
                    chosen_alpha = ca
            w = best_w

        self._selected_crystal_ridge = float(chosen_alpha)
        pred_tr = bias + Z @ w
        r_std = max(float(np.std(y_tr - pred_tr)), 1e-4)
        return mu, sd, w.astype(np.float64), bias, r_std

    def _predict_crystal_with(
        self,
        X: np.ndarray,
        specs: Sequence[FeatureSpec],
        mu: np.ndarray,
        sd: np.ndarray,
        w: np.ndarray,
        bias: float,
    ) -> np.ndarray:
        n = len(X)
        if not specs or len(w) == 0:
            return np.full(n, float(bias), dtype=np.float64)
        M = self._eval_specs_matrix(X, specs)
        Z = (M - mu[None, :]) / sd[None, :]
        return float(bias) + Z @ w

    def _sync_crystal_state(self, specs: List[FeatureSpec]) -> None:
        self.active_features = list(specs)
        mu, sd, w, bias, r_std = self._fit_crystal_weights(self.active_features)
        self._crystal_col_mean = mu
        self._crystal_col_std = sd
        self._crystal_weights = w
        self._crystal_bias = bias
        self._crystal_resid_std = r_std
        # Keep inner SANSession synchronized with active features for autonomous candidate generation
        self._san.active_features = list(self.active_features)
        self._san._refit_model()

    def _uses_protected(self, spec: FeatureSpec) -> bool:
        if not self.protected_set:
            return False
        if any(int(i) in self.protected_set for i in spec.indices):
            return True
        if spec.kind == "compose":
            for ch in spec.params.get("children", []):
                if self._uses_protected(FeatureSpec.from_dict(ch)):
                    return True
        return False

    # ------------------------------------------------------------------
    # Fluid Fitting & Rebalancing (Strict Train/Screen/Confirm Separation)
    # ------------------------------------------------------------------
    @staticmethod
    def _primitive_complexity_stage(spec: FeatureSpec) -> int:
        """Assign a primitive spec to its hierarchical complexity stage (0..3).

        Stage 0: 1D linear / additive primitives.
        Stage 1: 1D elementary nonlinearities (`square`, `abs`, `hinge_pos`) & 2D pairwise interactions.
        Stage 2: 3-way interactions (`eki_product`, `xor3`) & Crystal-coupled product compositions.
        Stage 3: Rich transcendental / periodic / ratio / unary warps & max/min/l2_norm compositions.
        """
        k = str(spec.kind)
        if k == "linear":
            return 0
        if k in ("square", "abs", "hinge_pos", "pair_prod", "abs_diff", "sq_diff", "xor2", "pair_and"):
            return 1
        if k in ("eki_product", "xor3"):
            return 2
        if k == "compose":
            op = str(spec.params.get("op", ""))
            if op == "prod":
                return 2
            return 3
        return 3

    def _fit_fluid_on_residual(
        self,
        round_idx: int,
        *,
        epochs_override: Optional[int] = None,
        hidden_dim_override: Optional[int] = None,
    ) -> Tuple[_FittedFluidState, FluidComplexityMetrics]:
        """Train CalibratedFluidMLP on `r = y - f_C(x)` with zero-init Crystal injection."""
        import torch
        import torch.nn as nn

        cfg = self.config
        seed_r = int(cfg.seed) + 1009 * int(round_idx)
        torch.manual_seed(seed_r)
        np.random.seed(seed_r)

        fc_tr = self.predict_crystal(self.X_train)
        fc_sc = self.predict_crystal(self.X_screen)
        fc_cf = self.predict_crystal(self.X_confirm)
        r_tr = self.y_train - fc_tr
        r_sc = self.y_screen - fc_sc

        y_sc_var = max(float(np.var(self.y_screen)), 1e-12)
        resid_var_ratio = float(np.var(r_sc) / y_sc_var)

        # Measure standalone confounder R^2 if protected features exist (diagnostic only)
        if self.protected_set and round_idx == 1:
            p_idx = sorted(self.protected_set)
            Xp_tr = self.X_train[:, p_idx]
            Xp_sc = self.X_screen[:, p_idx]
            Xp_tr_c = Xp_tr - np.mean(Xp_tr, axis=0, keepdims=True)
            Xp_sc_c = Xp_sc - np.mean(Xp_tr, axis=0, keepdims=True)
            A = Xp_tr_c.T @ Xp_tr_c + 1e-4 * np.eye(len(p_idx))
            wb = np.linalg.solve(A, Xp_tr_c.T @ (self.y_train - float(np.mean(self.y_train))))
            p_conf = float(np.mean(self.y_train)) + Xp_sc_c @ wb
            self._confounder_standalone_r2 = float(
                max(0.0, 1.0 - float(np.mean((self.y_screen - p_conf) ** 2)) / y_sc_var)
            )

        r_mean = float(np.mean(r_tr))
        r_scale = float(np.std(r_tr))
        if r_scale <= 1e-7:
            empty = self._empty_fluid_state()
            comp = FluidComplexityMetrics(
                residual_var_ratio=resid_var_ratio,
                fluid_screen_r2_on_resid=0.0,
                grad_energy_h1=0.0,
                hessian_energy_h2=0.0,
                phi_grad_energy=0.0,
                phi_x_hessian_energy=0.0,
                weight_frobenius_norm=0.0,
                injection_weight_norm=0.0,
                hidden_effective_rank=0.0,
                combined_rbb_r2=0.0,
            )
            return empty, comp

        # Prepare standardized inputs (train stats only!)
        Xs_tr = (self.X_train - self._x_mean) / self._x_std
        Xs_sc = (self.X_screen - self._x_mean) / self._x_std
        if np.any(self.protected_mask):
            Xs_tr[:, self.protected_mask] = 0.0
            Xs_sc[:, self.protected_mask] = 0.0

        phi_specs = list(self.active_features) if cfg.injection_mode != "none" else []
        if phi_specs:
            P_tr = self._eval_specs_matrix(self.X_train, phi_specs)
            P_sc = self._eval_specs_matrix(self.X_screen, phi_specs)
            phi_mean = np.mean(P_tr, axis=0)
            phi_std = np.maximum(np.std(P_tr, axis=0), 1e-6)
            Ps_tr = (P_tr - phi_mean[None, :]) / phi_std[None, :]
            Ps_sc = (P_sc - phi_mean[None, :]) / phi_std[None, :]
        else:
            phi_mean = np.zeros(0, dtype=np.float64)
            phi_std = np.ones(0, dtype=np.float64)
            Ps_tr = None
            Ps_sc = None

        dev = torch.device(cfg.device)
        xt_tr = torch.tensor(Xs_tr, dtype=torch.float32, device=dev)
        xt_sc = torch.tensor(Xs_sc, dtype=torch.float32, device=dev)
        rt_tr = torch.tensor((r_tr - r_mean) / r_scale, dtype=torch.float32, device=dev)
        rt_sc = torch.tensor((r_sc - r_mean) / r_scale, dtype=torch.float32, device=dev)
        pt_tr = None if Ps_tr is None else torch.tensor(Ps_tr, dtype=torch.float32, device=dev)
        pt_sc = None if Ps_sc is None else torch.tensor(Ps_sc, dtype=torch.float32, device=dev)

        eff_hidden_dim = int(cfg.fluid_hidden_dim if hidden_dim_override is None else hidden_dim_override)
        if hidden_dim_override is None and cfg.adaptive_fluid_width and round_idx > 1:
            eff_hidden_dim = compute_adaptive_fluid_width(
                cfg.fluid_hidden_dim,
                resid_var_ratio,
                min_width=cfg.min_fluid_hidden_dim,
            )
        self._last_fluid_hidden_dim = eff_hidden_dim

        model = _build_fluid_mlp(
            d_x=self.n_features,
            d_phi=len(phi_specs),
            hidden_dim=eff_hidden_dim,
            depth=cfg.fluid_depth,
            injection_mode=cfg.injection_mode,
            injection_clip=cfg.injection_clip,
        ).to(dev)

        inj_params = model.injection_parameters()
        trunk_params = model.trunk_parameters()
        param_groups = [{"params": trunk_params, "weight_decay": float(cfg.fluid_weight_decay)}]
        if inj_params:
            param_groups.append({"params": inj_params, "weight_decay": float(cfg.injection_l2)})
        opt = torch.optim.AdamW(param_groups, lr=float(cfg.fluid_lr))

        n_epochs = int(cfg.fluid_epochs_per_round if epochs_override is None else epochs_override)
        n_tr = len(Xs_tr)
        batch_size = min(256, max(32, n_tr // 4))

        best_val = float("inf")
        best_sd = copy.deepcopy(model.state_dict())
        patience_left = int(cfg.fluid_patience)
        min_ep = min(int(cfg.fluid_min_epochs), max(1, n_epochs // 2))
        rng_np = np.random.default_rng(seed_r + 17)

        for ep in range(n_epochs):
            model.train()
            if n_tr <= batch_size:
                opt.zero_grad()
                pred = model(xt_tr, pt_tr)
                loss = nn.functional.mse_loss(pred, rt_tr)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
            else:
                perm = rng_np.permutation(n_tr)
                for s0 in range(0, n_tr, batch_size):
                    idx = perm[s0 : s0 + batch_size]
                    opt.zero_grad()
                    p_b = None if pt_tr is None else pt_tr[idx]
                    pred = model(xt_tr[idx], p_b)
                    loss = nn.functional.mse_loss(pred, rt_tr[idx])
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()

            model.eval()
            with torch.no_grad():
                v_pred = model(xt_sc, pt_sc)
                v_loss = float(nn.functional.mse_loss(v_pred, rt_sc).item())
            if v_loss < best_val - 1e-6:
                best_val = v_loss
                best_sd = copy.deepcopy(model.state_dict())
                patience_left = int(cfg.fluid_patience)
            elif ep + 1 >= min_ep:
                patience_left -= 1
                if patience_left <= 0:
                    break

        model.load_state_dict(best_sd)
        model.eval()

        # Per-feature val_screen injection gate (Law-3 / OOD safety): for calibrated modes,
        # keep each Crystal feature column `a` active in Fluid ONLY if zeroing column `a`
        # degrades val_screen MSE beyond `injection_min_screen_gain`. Decoupled additive
        # Crystal features (e.g. an extrapolating term independent of the dense residual)
        # get exact zero injection weights -> zero OOD leakage into Fluid!
        if (
            phi_specs
            and pt_sc is not None
            and cfg.injection_mode in ("calibrated_gated", "additive_only")
            and cfg.injection_min_screen_gain > 0.0
        ):
            with torch.no_grad():
                v_base = float(nn.functional.mse_loss(model(xt_sc, pt_sc), rt_sc).item())
                drop_cols: List[int] = []
                for a_col in range(len(phi_specs)):
                    pt_masked = pt_sc.clone()
                    pt_masked[:, a_col] = 0.0
                    v_drop = float(nn.functional.mse_loss(model(xt_sc, pt_masked), rt_sc).item())
                    if v_base >= v_drop * (1.0 - float(cfg.injection_min_screen_gain)):
                        drop_cols.append(a_col)
                if drop_cols:
                    for p_inj in model.injection_parameters():
                        if p_inj.ndim == 2 and p_inj.shape[1] == len(phi_specs):
                            p_inj.data[:, drop_cols] = 0.0

        # Evaluate unscaled Fluid predictions on screen and untouched confirm
        state_tmp = _FittedFluidState(
            model=model,
            x_mean=self._x_mean.copy(),
            x_std=self._x_std.copy(),
            phi_specs=phi_specs,
            phi_mean=phi_mean,
            phi_std=phi_std,
            target_mean=r_mean,
            target_scale=r_scale,
            alpha_raw=1.0,
            alpha_active=1.0,
            retained=True,
            confirm_gain_bits=0.0,
            screen_r2_on_resid=0.0,
            protected_mask=self.protected_mask.copy(),
            device=cfg.device,
        )
        gf_sc = state_tmp.predict_raw(self.X_screen, self._eval_specs_matrix)
        gf_cf = state_tmp.predict_raw(self.X_confirm, self._eval_specs_matrix)

        r_sc_var = max(float(np.var(r_sc)), 1e-12)
        fluid_r2_sc = float(np.clip(1.0 - float(np.mean((r_sc - gf_sc) ** 2)) / r_sc_var, -1.0, 1.0))

        # Finite-sample Kantorovich rebalancing on val_screen
        if cfg.enable_rebalance:
            alpha_raw = fit_kantorovich_fluid_alpha(
                self.y_screen,
                fc_sc,
                gf_sc,
                groups_screen=self.groups_screen,
                worst_group_weight=cfg.worst_group_weight,
            )
        else:
            alpha_raw = 1.0

        # Kraft-MDL Fluid retention gate on untouched val_confirm!
        nll_c_cf = _gaussian_profile_nll_bits(self.y_confirm, fc_cf)
        nll_j_cf = _gaussian_profile_nll_bits(self.y_confirm, fc_cf + alpha_raw * gf_cf)
        gain_bits_cf = float(nll_c_cf - nll_j_cf)
        self._kraft_step += 1
        kraft_pen_fluid = kraft_selection_bits(1, self._kraft_step, alpha=cfg.kraft_alpha) + float(cfg.fluid_retention_bits)

        if cfg.enable_rebalance:
            retained = bool(alpha_raw > 0.02 and gain_bits_cf > kraft_pen_fluid)
            alpha_active = float(alpha_raw) if retained else 0.0
        else:
            retained = True
            alpha_active = 1.0

        fluid_state = _FittedFluidState(
            model=model,
            x_mean=self._x_mean.copy(),
            x_std=self._x_std.copy(),
            phi_specs=phi_specs,
            phi_mean=phi_mean,
            phi_std=phi_std,
            target_mean=r_mean,
            target_scale=r_scale,
            alpha_raw=alpha_raw,
            alpha_active=alpha_active,
            retained=retained,
            confirm_gain_bits=gain_bits_cf,
            screen_r2_on_resid=fluid_r2_sc,
            protected_mask=self.protected_mask.copy(),
            device=cfg.device,
        )

        # Compute exact remaining neural complexity metrics on val_screen
        comp = self._measure_fluid_complexity(
            fluid_state,
            xt_sc,
            pt_sc,
            resid_var_ratio=resid_var_ratio,
            fc_sc=fc_sc,
            gf_sc=gf_sc,
        )
        # If Fluid was not retained by Kraft gating, release GPU tensors immediately so VRAM drops back to ~0!
        if (not retained) and str(cfg.device).startswith("cuda") and torch.cuda.is_available():
            model.to("cpu")
            fluid_state.device = "cpu"
            torch.cuda.empty_cache()
        return fluid_state, comp

    def _measure_fluid_complexity(
        self,
        fluid_state: _FittedFluidState,
        xt_sc: Any,
        pt_sc: Optional[Any],
        *,
        resid_var_ratio: float,
        fc_sc: np.ndarray,
        gf_sc: np.ndarray,
    ) -> FluidComplexityMetrics:
        """Compute Sobolev H1/H2 energies, weight norm, hidden rank, and remaining r_BB."""
        import torch

        model = fluid_state.model
        alpha_eff = float(fluid_state.alpha_active)
        joint_resid_sc = self.y_screen - (fc_sc + alpha_eff * gf_sc)
        X_tr_clean = self.X_train[:, ~self.protected_mask] if np.any(self.protected_mask) else self.X_train
        X_sc_clean = self.X_screen[:, ~self.protected_mask] if np.any(self.protected_mask) else self.X_screen
        fc_tr = self.predict_crystal(self.X_train)
        gf_tr = fluid_state.predict_raw(self.X_train, self._eval_specs_matrix) if model is not None else np.zeros_like(fc_tr)
        joint_resid_tr = self.y_train - (fc_tr + alpha_eff * gf_tr)
        rbb_r2 = float(
            estimate_nonlinear_residual_rbb(
                X_tr_clean,
                joint_resid_tr,
                X_sc_clean,
                joint_resid_sc,
            )
        )

        if model is None or alpha_eff <= 0.0:
            return FluidComplexityMetrics(
                residual_var_ratio=resid_var_ratio,
                fluid_screen_r2_on_resid=fluid_state.screen_r2_on_resid,
                grad_energy_h1=0.0,
                hessian_energy_h2=0.0,
                phi_grad_energy=0.0,
                phi_x_hessian_energy=0.0,
                weight_frobenius_norm=0.0,
                injection_weight_norm=0.0,
                hidden_effective_rank=0.0,
                combined_rbb_r2=rbb_r2,
            )

        scale = alpha_eff * float(fluid_state.target_scale)
        # Weight norms
        w_sq = sum(float(torch.sum(p.detach() ** 2).item()) for p in model.parameters())
        inj_sq = sum(float(torch.sum(p.detach() ** 2).item()) for p in model.injection_parameters())
        w_norm = alpha_eff * math.sqrt(max(w_sq, 0.0))
        inj_norm = math.sqrt(max(inj_sq, 0.0))

        # Hidden representation effective rank on val_screen
        model.eval()
        with torch.no_grad():
            _, h_sc = model.forward_with_hidden(xt_sc, pt_sc)
        h_rank = effective_representation_rank(h_sc.detach().cpu().numpy())

        # Exact Sobolev H1 gradient & H2 Hessian energies on a deterministic subsample of val_screen
        n_sub = min(48, int(xt_sc.shape[0]))
        sub_idx = np.linspace(0, int(xt_sc.shape[0]) - 1, n_sub, dtype=np.int64)
        xs_sub = xt_sc[sub_idx].detach().clone().requires_grad_(True)
        ps_sub = None if pt_sc is None else pt_sc[sub_idx].detach().clone().requires_grad_(True)

        out = model(xs_sub, ps_sub)
        if ps_sub is not None and ps_sub.shape[1] > 0:
            gx, gp = torch.autograd.grad(out.sum(), (xs_sub, ps_sub), create_graph=True)
        else:
            (gx,) = torch.autograd.grad(out.sum(), (xs_sub,), create_graph=True)
            gp = None

        gx_np = gx.detach().cpu().numpy() * scale
        if np.any(self.protected_mask):
            gx_np[:, self.protected_mask] = 0.0
        grad_h1 = float(np.mean(np.sum(gx_np ** 2, axis=1)))
        phi_grad_e = 0.0 if gp is None else float(np.mean(np.sum((gp.detach().cpu().numpy() * scale) ** 2, axis=1)))

        # Compute exact H2 Hessian energy over top-12 gradient coords (fast < 15 ms!)
        col_imp = np.mean(np.abs(gx_np), axis=0)
        d_lim = min(12, self.n_features)
        top_x = np.argsort(col_imp)[::-1][:d_lim].tolist()

        hess_xx_sq = 0.0
        hess_phix_sq = 0.0
        for ci in top_x:
            if ci in self.protected_set:
                continue
            if ps_sub is not None and ps_sub.shape[1] > 0:
                h_x, h_p = torch.autograd.grad(gx[:, ci].sum(), (xs_sub, ps_sub), retain_graph=True)
                hx_np = h_x.detach().cpu().numpy() * scale
                hp_np = h_p.detach().cpu().numpy() * scale
                if np.any(self.protected_mask):
                    hx_np[:, self.protected_mask] = 0.0
                hess_xx_sq += float(np.mean(np.sum(hx_np ** 2, axis=1)))
                hess_phix_sq += float(np.mean(np.sum(hp_np ** 2, axis=1)))
            else:
                (h_x,) = torch.autograd.grad(gx[:, ci].sum(), (xs_sub,), retain_graph=True)
                hx_np = h_x.detach().cpu().numpy() * scale
                if np.any(self.protected_mask):
                    hx_np[:, self.protected_mask] = 0.0
                hess_xx_sq += float(np.mean(np.sum(hx_np ** 2, axis=1)))

        return FluidComplexityMetrics(
            residual_var_ratio=resid_var_ratio,
            fluid_screen_r2_on_resid=fluid_state.screen_r2_on_resid,
            grad_energy_h1=grad_h1,
            hessian_energy_h2=hess_xx_sq,
            phi_grad_energy=phi_grad_e,
            phi_x_hessian_energy=hess_phix_sq,
            weight_frobenius_norm=w_norm,
            injection_weight_norm=inj_norm,
            hidden_effective_rank=h_rank,
            combined_rbb_r2=rbb_r2,
        )

    # ------------------------------------------------------------------
    # Fluid -> Crystal Neural Discovery Harvesting (Raw + Augmented Phi Space!)
    # ------------------------------------------------------------------
    def _harvest_neural_proposals(
        self,
        fluid_state: _FittedFluidState,
    ) -> Tuple[List[FeatureSpec], Dict[str, Any]]:
        """Extract declarative `FeatureSpec` proposals from Fluid's gradients & mixed Hessians."""
        import torch

        if fluid_state.model is None or fluid_state.target_scale <= 1e-12:
            return [], {"reason": "no_fluid_model"}
        if fluid_state.screen_r2_on_resid < float(self.config.min_fluid_screen_r2_for_harvest):
            return [], {"reason": "low_fluid_signal", "screen_r2": fluid_state.screen_r2_on_resid}

        dev = torch.device(self.config.device)
        Xs_sc = (self.X_screen - self._x_mean) / self._x_std
        if np.any(self.protected_mask):
            Xs_sc[:, self.protected_mask] = 0.0
        n_sub = min(96, len(Xs_sc))
        sub_idx = np.linspace(0, len(Xs_sc) - 1, n_sub, dtype=np.int64)
        xs = torch.tensor(Xs_sc[sub_idx], dtype=torch.float32, device=dev, requires_grad=True)

        phi_specs = list(fluid_state.phi_specs)
        ps = None
        if phi_specs:
            P_sc = self._eval_specs_matrix(self.X_screen[sub_idx], phi_specs)
            Ps_sc = (P_sc - fluid_state.phi_mean[None, :]) / fluid_state.phi_std[None, :]
            ps = torch.tensor(Ps_sc, dtype=torch.float32, device=dev, requires_grad=True)

        model = fluid_state.model
        model.eval()
        out = model(xs, ps)
        if ps is not None and ps.shape[1] > 0:
            gx, gp = torch.autograd.grad(out.sum(), (xs, ps), create_graph=True)
            gp_imp = gp.detach().abs().mean(dim=0).cpu().numpy()
        else:
            (gx,) = torch.autograd.grad(out.sum(), (xs,), create_graph=True)
            gp = None
            gp_imp = np.zeros(0, dtype=np.float64)

        gx_imp = gx.detach().abs().mean(dim=0).cpu().numpy()
        if np.any(self.protected_mask):
            gx_imp[self.protected_mask] = 0.0

        d = self.n_features
        k_phi = len(phi_specs)
        top_x = [int(i) for i in np.argsort(gx_imp)[::-1] if int(i) not in self.protected_set][: min(12, d)]
        top_phi = [int(a) for a in np.argsort(gp_imp)[::-1]][: min(6, k_phi)] if k_phi > 0 else []

        # Exact 2nd-order mixed Hessians: H_xx, H_phix, H_phiphi
        H_xx = np.zeros((d, d), dtype=np.float64)
        H_phix = np.zeros((k_phi, d), dtype=np.float64)
        H_phiphi = np.zeros((k_phi, k_phi), dtype=np.float64)

        for ci in top_x:
            if ps is not None and k_phi > 0:
                hx_row, hp_row = torch.autograd.grad(gx[:, ci].sum(), (xs, ps), retain_graph=True)
                H_xx[ci, :] = hx_row.detach().abs().mean(dim=0).cpu().numpy()
                H_phix[:, ci] = hp_row.detach().abs().mean(dim=0).cpu().numpy()
            else:
                (hx_row,) = torch.autograd.grad(gx[:, ci].sum(), (xs,), retain_graph=True)
                H_xx[ci, :] = hx_row.detach().abs().mean(dim=0).cpu().numpy()

        if gp is not None and k_phi > 0:
            for a in top_phi:
                hx_p, hp_p = torch.autograd.grad(gp[:, a].sum(), (xs, ps), retain_graph=True)
                H_phix[a, :] = np.maximum(H_phix[a, :], hx_p.detach().abs().mean(dim=0).cpu().numpy())
                H_phiphi[a, :] = hp_p.detach().abs().mean(dim=0).cpu().numpy()

        H_xx_sym = 0.5 * (H_xx + H_xx.T)
        if np.any(self.protected_mask):
            H_xx_sym[self.protected_mask, :] = 0.0
            H_xx_sym[:, self.protected_mask] = 0.0
            H_phix[:, self.protected_mask] = 0.0

        # Rank off-diagonal pairs
        raw_pairs: List[Tuple[int, int, float]] = []
        for idx_a, ci in enumerate(top_x):
            for cj in top_x[idx_a + 1 :]:
                val = float(H_xx_sym[ci, cj])
                if val > 1e-4:
                    a, b = (ci, cj) if ci < cj else (cj, ci)
                    raw_pairs.append((a, b, val))
        raw_pairs.sort(key=lambda t: t[2], reverse=True)

        phix_pairs: List[Tuple[int, int, float]] = []
        for a in range(k_phi):
            for j in top_x:
                val = float(H_phix[a, j])
                if val > 1e-4:
                    phix_pairs.append((a, j, val))
        phix_pairs.sort(key=lambda t: t[2], reverse=True)

        phiphi_pairs: List[Tuple[int, int, float]] = []
        H_pp_sym = 0.5 * (H_phiphi + H_phiphi.T)
        for a in range(k_phi):
            for b in range(a + 1, k_phi):
                val = float(H_pp_sym[a, b])
                if val > 1e-4:
                    phiphi_pairs.append((a, b, val))
        phiphi_pairs.sort(key=lambda t: t[2], reverse=True)

        # Scoring targets strictly on train (raw Crystal residual + Fluid denoised output)
        # and val_screen joint residual (NEVER touches val_confirm!)
        fc_tr = self.predict_crystal(self.X_train)
        r_tr = self.y_train - fc_tr
        gf_tr = fluid_state.predict_raw(self.X_train, self._eval_specs_matrix)
        r_sc_joint = (
            self.y_screen
            - self.predict_crystal(self.X_screen)
            - fluid_state.predict_scaled(self.X_screen, self._eval_specs_matrix)
        )

        def _norm_centered(v: np.ndarray) -> Tuple[np.ndarray, float]:
            vc = v - float(np.mean(v))
            vn = float(np.linalg.norm(vc))
            return vc, vn

        rtr_c, rtr_n = _norm_centered(r_tr)
        gft_c, gft_n = _norm_centered(gf_tr)
        rjs_c, rjs_n = _norm_centered(r_sc_joint)

        # Orthogonalize candidate vectors against active Crystal basis on X_train for partial correlation!
        if self.active_features:
            M_act = self._eval_specs_matrix(self.X_train, self.active_features)
            Q_act, _ = np.linalg.qr(np.column_stack([np.ones(len(self.X_train)), M_act]))
        else:
            Q_act = np.ones((len(self.X_train), 1)) / math.sqrt(max(1, len(self.X_train)))

        active_ids = {sp.feature_id for sp in self.active_features}
        scored: List[Tuple[float, FeatureSpec]] = []
        seen_ids = set(active_ids)

        def _score_and_add(spec: FeatureSpec, bonus: float = 0.0) -> None:
            if spec.feature_id in seen_ids:
                return
            if self._uses_protected(spec):
                return
            v_tr = eval_feature_spec(spec, self.X_train, train_stats=None)
            if not np.all(np.isfinite(v_tr)):
                return
            # Partial residualized vector on train
            v_perp = v_tr - Q_act @ (Q_act.T @ v_tr)
            vn = float(np.linalg.norm(v_perp))
            if vn <= 1e-8:
                return
            c_rtr = abs(float(np.dot(v_perp, rtr_c) / (vn * max(rtr_n, 1e-8))))
            c_gft = abs(float(np.dot(v_perp, gft_c) / (vn * max(gft_n, 1e-8)))) if gft_n > 1e-8 else 0.0
            # Also check screen joint residual (catches weak signals missed by Fluid!)
            v_sc = eval_feature_spec(spec, self.X_screen, train_stats=None)
            vsc_c, vsc_n = _norm_centered(v_sc)
            c_rjs = abs(float(np.dot(vsc_c, rjs_c) / (max(vsc_n, 1e-8) * max(rjs_n, 1e-8)))) if rjs_n > 1e-8 else 0.0
            # Also check direct correlation with y_train if candidate shares support with an active feature
            # (allows 1-for-1 surrogate replacement, e.g. sin_prod_0_1 -> pair_prod_0_1!)
            c_swap = 0.0
            sp_idx_set = set(spec.indices)
            if any(set(f.indices) == sp_idx_set for f in self.active_features):
                vtr_c, vtr_n = _norm_centered(v_tr)
                ytr_c, ytr_n = _norm_centered(self.y_train)
                if vtr_n > 1e-8 and ytr_n > 1e-8:
                    c_swap = 0.5 * abs(float(np.dot(vtr_c, ytr_c) / (vtr_n * ytr_n)))
            sc = max(c_rtr, 0.95 * c_gft, 0.90 * c_rjs, c_swap) + bonus
            if sc >= 0.055:
                seen_ids.add(spec.feature_id)
                scored.append((sc, spec))

        def _same_unit(i: int, j: int) -> bool:
            if self.feature_units is None:
                return True
            ui, uj = self.feature_units[i], self.feature_units[j]
            return ui is not None and uj is not None and ui == uj

        # 1. 1D raw proposals on top-gradient coordinates AND top joint-residual weak-signal coords!
        joint_coord_scores: List[Tuple[float, int]] = []
        if rjs_n > 1e-8:
            for j in range(d):
                if j in self.protected_set:
                    continue
                xj_c, xj_n = _norm_centered(self.X_screen[:, j])
                if xj_n > 1e-8:
                    joint_coord_scores.append((abs(float(np.dot(xj_c, rjs_c) / (xj_n * rjs_n))), j))
            joint_coord_scores.sort(key=lambda t: t[0], reverse=True)
        cand_1d_coords: List[int] = list(top_x[:8])
        for _, j in joint_coord_scores[:4]:
            if j not in cand_1d_coords:
                cand_1d_coords.append(j)

        for ci in cand_1d_coords:
            _score_and_add(make_feature_spec("linear", [ci], origin="neural_pioneer"))
            _score_and_add(make_feature_spec("square", [ci], origin="neural_pioneer"))
            _score_and_add(make_feature_spec("abs", [ci], origin="neural_pioneer"))
            _score_and_add(
                make_feature_spec("hinge_pos", [ci], params={"knot": round(float(self._train_medians[ci]), 3)}, origin="neural_pioneer")
            )
            if self.config.rich_primitives and self._train_is_cont[ci]:
                _score_and_add(make_feature_spec("sin", [ci], origin="neural_pioneer"))
                _score_and_add(make_feature_spec("cos", [ci], origin="neural_pioneer"))
                fl = self._train_pos_floors[ci]
                if fl is not None:
                    _score_and_add(make_feature_spec("log_pos", [ci], params={"floor": fl}, origin="neural_pioneer"))
                    _score_and_add(make_feature_spec("inv_pos", [ci], params={"floor": fl}, origin="neural_pioneer"))

        # 2. 2D raw proposals from H_xx
        for ci, cj, _hv in raw_pairs[:8]:
            _score_and_add(make_feature_spec("pair_prod", [ci, cj], origin="neural_pioneer"))
            _score_and_add(make_feature_spec("xor2", [ci, cj], origin="neural_pioneer"))
            if _same_unit(ci, cj):
                _score_and_add(make_feature_spec("abs_diff", [ci, cj], origin="neural_pioneer"))
                _score_and_add(make_feature_spec("sq_diff", [ci, cj], origin="neural_pioneer"))
                if self.config.rich_primitives and self._train_is_cont[ci] and self._train_is_cont[cj]:
                    _score_and_add(make_feature_spec("cos_diff", [ci, cj], origin="neural_pioneer"))
                    ch_pair = [
                        make_feature_spec("linear", [ci], origin="neural_pioneer").to_dict(),
                        make_feature_spec("linear", [cj], origin="neural_pioneer").to_dict(),
                    ]
                    for cop in ("l2_norm", "max", "min"):
                        _score_and_add(
                            make_feature_spec("compose", [ci, cj], params={"op": cop, "children": ch_pair}, origin="neural_pioneer")
                        )

        # 3. 3-way interaction proposals conditioned on top Hessian pairs AND top-6 gradient triples
        seen_triples = set()
        for ci, cj, _hv in raw_pairs[:4]:
            for ck in top_x[:8]:
                if ck in (ci, cj) or ck in self.protected_set:
                    continue
                tri = tuple(sorted([ci, cj, ck]))
                if tri not in seen_triples:
                    seen_triples.add(tri)
                    _score_and_add(make_feature_spec("eki_product", tri, origin="neural_pioneer"))
                    _score_and_add(make_feature_spec("xor3", tri, origin="neural_pioneer"))
        top6 = [c for c in top_x[:6] if c not in self.protected_set]
        for ia in range(len(top6)):
            for ib in range(ia + 1, len(top6)):
                for ic in range(ib + 1, len(top6)):
                    tri = tuple(sorted([top6[ia], top6[ib], top6[ic]]))
                    if tri not in seen_triples:
                        seen_triples.add(tri)
                        _score_and_add(make_feature_spec("eki_product", tri, origin="neural_pioneer"))
                        _score_and_add(make_feature_spec("xor3", tri, origin="neural_pioneer"))

        # 4. BIDIRECTIONAL SYNERGY: Crystal x Raw coupled compositions from H_phix!
        for a, j, _hv in phix_pairs[:8]:
            phi_a = phi_specs[a]
            if _feature_depth(phi_a) > 2:
                continue
            lin_j = make_feature_spec("linear", [j], origin="neural_pioneer")
            _score_and_add(
                make_feature_spec(
                    "compose",
                    list(phi_a.indices) + [j],
                    params={"op": "prod", "children": [phi_a.to_dict(), lin_j.to_dict()]},
                    origin="bidirectional_compose",
                ),
                bonus=0.015,
            )
            sq_j = make_feature_spec("square", [j], origin="neural_pioneer")
            _score_and_add(
                make_feature_spec(
                    "compose",
                    list(phi_a.indices) + [j],
                    params={"op": "prod", "children": [phi_a.to_dict(), sq_j.to_dict()]},
                    origin="bidirectional_compose",
                ),
                bonus=0.01,
            )
            for cop in ("max", "min"):
                _score_and_add(
                    make_feature_spec(
                        "compose",
                        list(phi_a.indices) + [j],
                        params={"op": cop, "children": [phi_a.to_dict(), lin_j.to_dict()]},
                        origin="bidirectional_compose",
                    )
                )

        # 5. BIDIRECTIONAL SYNERGY: Crystal x Crystal coupled compositions from H_phiphi!
        for a, b, _hv in phiphi_pairs[:6]:
            phi_a, phi_b = phi_specs[a], phi_specs[b]
            if _feature_depth(phi_a) > 1 or _feature_depth(phi_b) > 1:
                continue
            _score_and_add(
                make_feature_spec(
                    "compose",
                    list(phi_a.indices) + list(phi_b.indices),
                    params={"op": "prod", "children": [phi_a.to_dict(), phi_b.to_dict()]},
                    origin="bidirectional_compose",
                ),
                bonus=0.02,
            )

        # 6. Unary nonlinear warps of existing Crystal features from g_phi
        for a in top_phi[:4]:
            phi_a = phi_specs[a]
            if _feature_depth(phi_a) > 1:
                continue
            for cop in ("square", "sin", "cos"):
                _score_and_add(
                    make_feature_spec(
                        "compose",
                        list(phi_a.indices),
                        params={"op": cop, "children": [phi_a.to_dict()]},
                        origin="bidirectional_compose",
                    ),
                    bonus=0.01,
                )
            v_a = eval_feature_spec(phi_a, self.X_train, train_stats=None)
            mn_a = float(np.min(v_a))
            if mn_a > 0.0:
                fl_a = max(1e-12, 0.01 * mn_a)
                for cop in ("sqrt_pos", "log_pos", "inv_pos"):
                    _score_and_add(
                        make_feature_spec(
                            "compose",
                            list(phi_a.indices),
                            params={"op": cop, "floor": fl_a, "children": [phi_a.to_dict()]},
                            origin="bidirectional_compose",
                        )
                    )

        scored.sort(key=lambda t: t[0], reverse=True)
        chosen = [sp for _, sp in scored[: int(self.config.max_neural_proposals_per_round)]]
        meta = {
            "top_x": top_x[:6],
            "top_raw_pairs": [(a, b, round(v, 4)) for a, b, v in raw_pairs[:5]],
            "top_phix_pairs": [(phi_specs[a].feature_id, j, round(v, 4)) for a, j, v in phix_pairs[:5]],
            "top_phiphi_pairs": [(phi_specs[a].feature_id, phi_specs[b].feature_id, round(v, 4)) for a, b, v in phiphi_pairs[:4]],
        }
        return chosen, meta

    # ------------------------------------------------------------------
    # Deflated-Fluid Joint Confirmation on Strictly Untouched `val_confirm`
    # ------------------------------------------------------------------
    def _gather_autonomous_crystal_candidates(self) -> List[FeatureSpec]:
        """Use inner SANSession's permutation-equivariant candidate generator (strictly train-only)."""
        self._san.active_features = list(self.active_features)
        self._san._rejected_ids = set(self._rejected_ids)
        self._san._refit_model()
        cands = self._san._generate_autonomous_candidates()
        return [sp for sp in cands if not self._uses_protected(sp)]

    def _screen_and_confirm_crystal_candidates(
        self,
        candidates: Sequence[FeatureSpec],
        *,
        max_accepts: int,
    ) -> Tuple[List[FeatureSpec], List[str]]:
        """Rank candidates on `(train, val_screen)` and confirm strictly on untouched `val_confirm`.

        Uses Deflated-Fluid Joint Confirmation:
          - Projects the Crystal shift `df_C` out of current Fluid strictly on `val_screen`
            so migrating a mechanism from Fluid into Crystal never double-counts it.
          - Confirms on untouched `val_confirm` under anytime telescoping Kraft-MDL:
              (a) Joint discovery: improves combined Crystal+Fluid NLL beyond Kraft tax
                  (discovers weak mechanisms masked by dominant dense neural residuals!), OR
              (b) Economic crystallization: improves pure Crystal NLL beyond Kraft tax
                  without degrading combined Crystal+Fluid NLL (migrates mechanisms out of
                  black-box Fluid into explicit reusable Crystal!).
        """
        cfg = self.config
        accepted: List[FeatureSpec] = []
        accepted_origins: List[str] = []

        # Strictly round-local rejection set (never permanently blacklists a masked/weak feature
        # across rounds after dominant signals or Fluid residuals are peeled!).
        round_rejected: set = set()
        pool = [
            sp for sp in candidates
            if sp.feature_id not in {f.feature_id for f in self.active_features}
            and not self._uses_protected(sp)
        ]
        # Deduplicate preserving order
        uniq_pool: List[FeatureSpec] = []
        seen_p = set()
        for sp in pool:
            if sp.feature_id not in seen_p:
                seen_p.add(sp.feature_id)
                uniq_pool.append(sp)

        if not uniq_pool:
            return accepted, accepted_origins

        for _slot in range(max_accepts):
            if not uniq_pool:
                break

            # Baseline predictions on screen & confirm
            fc_sc = self.predict_crystal(self.X_screen)
            fc_cf = self.predict_crystal(self.X_confirm)
            has_fluid = bool(self._fluid.retained and self._fluid.alpha_active > 0.0 and self._fluid.model is not None)
            if has_fluid:
                gf_sc = self._fluid.predict_raw(self.X_screen, self._eval_specs_matrix)
                gf_cf = self._fluid.predict_raw(self.X_confirm, self._eval_specs_matrix)
                alpha_cur = float(self._fluid.alpha_active)
            else:
                gf_sc = np.zeros_like(fc_sc)
                gf_cf = np.zeros_like(fc_cf)
                alpha_cur = 0.0

            base_joint_sc = fc_sc + alpha_cur * gf_sc
            base_joint_cf = fc_cf + alpha_cur * gf_cf
            base_c_nll_sc = _gaussian_profile_nll_bits(self.y_screen, fc_sc)
            base_j_nll_sc = _gaussian_profile_nll_bits(self.y_screen, base_joint_sc)
            base_c_nll_cf = _gaussian_profile_nll_bits(self.y_confirm, fc_cf)
            base_j_nll_cf = _gaussian_profile_nll_bits(self.y_confirm, base_joint_cf)

            # Screen all candidates strictly on (X_train, X_screen), testing BOTH addition AND
            # 1-for-1 surrogate swap (breaks Fluid-shielded surrogate lock-in, e.g. sin_prod -> pair_prod!)
            best_cand: Optional[FeatureSpec] = None
            best_swap_idx: Optional[int] = None
            best_screen_gain = -float("inf")
            best_fit_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]] = None
            n_screened = 0

            def _eval_trial(trial_specs: List[FeatureSpec], delta_struct_bits: float) -> Optional[Tuple[float, Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float, float]]]:
                try:
                    mu, sd, w, bias, r_std = self._fit_crystal_weights(trial_specs)
                except np.linalg.LinAlgError:
                    return None
                fc_sc_new = self._predict_crystal_with(self.X_screen, trial_specs, mu, sd, w, bias)
                df_sc = fc_sc_new - fc_sc
                if has_fluid:
                    denom = float(np.dot(df_sc, df_sc)) + 1e-8
                    beta_ov = float(np.clip(np.dot(gf_sc, df_sc) / denom, 0.0, 1.0))
                    gf_sc_def = gf_sc - beta_ov * df_sc
                    alpha_new = (
                        fit_kantorovich_fluid_alpha(
                            self.y_screen,
                            fc_sc_new,
                            gf_sc_def,
                            groups_screen=self.groups_screen,
                            worst_group_weight=cfg.worst_group_weight,
                        )
                        if cfg.enable_rebalance
                        else 1.0
                    )
                else:
                    beta_ov = 0.0
                    gf_sc_def = gf_sc
                    alpha_new = 0.0
                j_sc_new = fc_sc_new + alpha_new * gf_sc_def
                gain_c_sc = base_c_nll_sc - _gaussian_profile_nll_bits(self.y_screen, fc_sc_new)
                gain_j_sc = base_j_nll_sc - _gaussian_profile_nll_bits(self.y_screen, j_sc_new)
                # BUG-019: When Fluid already fits a low-noise residual (e.g. R^2 > 0.99 at Stage 0
                # of the staged ladder), linear-projection deflation `gf - beta * df` is only an
                # un-refitted proxy whose tiny mismatch can produce fake negative Gaussian NLL bits
                # and veto exact symbolic laws before Step 5 even refits Fluid. Allow economic
                # crystallization if either `gain_j_sc >= -2.0` OR deflated RMSE stays bounded
                # relative to the target scale (Step 5 refits Fluid & Step 6 rolls back on val_confirm).
                base_j_sc_rmse = float(math.sqrt(np.mean((self.y_screen - base_joint_sc) ** 2)))
                new_j_sc_rmse = float(math.sqrt(np.mean((self.y_screen - j_sc_new) ** 2)))
                y_sc_std = max(float(np.std(self.y_screen)), 1e-6)
                cryst_proxy_ok_sc = (
                    (not has_fluid)
                    or (gain_j_sc >= -2.0)
                    or (gain_c_sc > 8.0 and new_j_sc_rmse <= base_j_sc_rmse + 0.10 * y_sc_std)
                )
                sc_val = max(
                    gain_j_sc if gain_c_sc >= -2.0 else -1e9,
                    gain_c_sc if cryst_proxy_ok_sc else -1e9,
                ) - 0.5 * max(0.0, delta_struct_bits)
                return sc_val, (mu, sd, w, bias, r_std, beta_ov, alpha_new)

            for sp in uniq_pool:
                if sp.feature_id in round_rejected:
                    continue
                n_screened += 1
                res_add = _eval_trial(list(self.active_features) + [sp], float(sp.struct_bits))
                if res_add is not None and res_add[0] > best_screen_gain:
                    best_screen_gain = res_add[0]
                    best_cand = sp
                    best_swap_idx = None
                    best_fit_tuple = res_add[1]

                # Check 1-for-1 replacement against any active feature with identical support indices
                if cfg.enable_reversibility and self.active_features:
                    sp_idx_set = set(sp.indices)
                    for old_i, old_sp in enumerate(self.active_features):
                        if set(old_sp.indices) == sp_idx_set and old_sp.feature_id != sp.feature_id:
                            n_screened += 1
                            swap_specs = [sp if k == old_i else f for k, f in enumerate(self.active_features)]
                            delta_b = max(0.0, float(sp.struct_bits) - float(old_sp.struct_bits))
                            res_sw = _eval_trial(swap_specs, delta_b)
                            if res_sw is not None and res_sw[0] > best_screen_gain:
                                best_screen_gain = res_sw[0]
                                best_cand = sp
                                best_swap_idx = old_i
                                best_fit_tuple = res_sw[1]

            self.cumulative_candidates_tested += n_screened
            if best_cand is None or best_fit_tuple is None or best_screen_gain <= 0.0:
                break

            # Independent anytime telescoping Kraft-MDL confirmation on untouched val_confirm!
            self._kraft_step += 1
            mu, sd, w, bias, r_std, beta_ov, alpha_new = best_fit_tuple
            if best_swap_idx is not None:
                old_sp = self.active_features[best_swap_idx]
                trial_specs = [best_cand if k == best_swap_idx else f for k, f in enumerate(self.active_features)]
                struct_tax = 0.5 * max(0.0, float(best_cand.struct_bits) - float(old_sp.struct_bits))
            else:
                trial_specs = list(self.active_features) + [best_cand]
                struct_tax = 0.5 * float(best_cand.struct_bits)

            fc_cf_new = self._predict_crystal_with(self.X_confirm, trial_specs, mu, sd, w, bias)
            df_cf = fc_cf_new - fc_cf
            gf_cf_def = gf_cf - beta_ov * df_cf if has_fluid else gf_cf
            j_cf_new = fc_cf_new + alpha_new * gf_cf_def

            gain_c_cf = float(base_c_nll_cf - _gaussian_profile_nll_bits(self.y_confirm, fc_cf_new))
            gain_j_cf = float(base_j_nll_cf - _gaussian_profile_nll_bits(self.y_confirm, j_cf_new))

            kraft_bits = kraft_selection_bits(max(1, n_screened), self._kraft_step, alpha=cfg.kraft_alpha)
            threshold_bits = kraft_bits + struct_tax

            base_j_cf_rmse = float(math.sqrt(np.mean((self.y_confirm - base_joint_cf) ** 2)))
            new_j_cf_rmse = float(math.sqrt(np.mean((self.y_confirm - j_cf_new) ** 2)))
            y_cf_std = max(float(np.std(self.y_confirm)), 1e-6)
            cryst_proxy_ok_cf = (
                (not has_fluid)
                or (gain_j_cf >= -1.5)
                or (gain_c_cf > max(2.0 * threshold_bits, 15.0) and new_j_cf_rmse <= base_j_cf_rmse + 0.10 * y_cf_std)
            )
            accept_joint = bool(has_fluid and gain_j_cf > threshold_bits and gain_c_cf >= -1.0)
            accept_cryst = bool(gain_c_cf > threshold_bits and cryst_proxy_ok_cf)

            if accept_joint or accept_cryst:
                self._sync_crystal_state(trial_specs)
                accepted.append(best_cand)
                accepted_origins.append(f"{best_cand.origin}:swap" if best_swap_idx is not None else best_cand.origin)
                uniq_pool = [sp for sp in uniq_pool if sp.feature_id != best_cand.feature_id]
            else:
                round_rejected.add(best_cand.feature_id)
                uniq_pool = [sp for sp in uniq_pool if sp.feature_id != best_cand.feature_id]
                # Stop after first rejected top-screen candidate to avoid over-peeking val_confirm
                break

        return accepted, accepted_origins

    # ------------------------------------------------------------------
    # Reversible Backward Crystal Pruning on Untouched `val_confirm`
    # ------------------------------------------------------------------
    def _backward_prune_crystal(self) -> List[str]:
        """Reversibly drop any redundant Crystal feature whose removal improves or preserves MDL."""
        if not self.config.enable_backward_prune or len(self.active_features) < 2:
            return []
        pruned: List[str] = []
        changed = True
        while changed and len(self.active_features) >= 2:
            changed = False
            fc_cf = self.predict_crystal(self.X_confirm)
            base_c_nll = _gaussian_profile_nll_bits(self.y_confirm, fc_cf)
            best_drop_idx = -1
            best_mdl_saving = 0.0

            for idx, sp in enumerate(self.active_features):
                rem_specs = [f for k, f in enumerate(self.active_features) if k != idx]
                mu, sd, w, bias, _ = self._fit_crystal_weights(rem_specs)
                fc_rem = self._predict_crystal_with(self.X_confirm, rem_specs, mu, sd, w, bias)
                drop_nll = _gaussian_profile_nll_bits(self.y_confirm, fc_rem)
                # Remove if NLL loss is strictly smaller than structural description saving
                mdl_saving = (base_c_nll + 0.5 * float(sp.struct_bits)) - drop_nll
                if mdl_saving > best_mdl_saving + 0.25:
                    best_mdl_saving = mdl_saving
                    best_drop_idx = idx

            if best_drop_idx >= 0:
                dropped = self.active_features[best_drop_idx]
                rem_specs = [f for k, f in enumerate(self.active_features) if k != best_drop_idx]
                self._sync_crystal_state(rem_specs)
                pruned.append(dropped.feature_id)
                self._n_pruned_total += 1
                changed = True
        return pruned

    # ------------------------------------------------------------------
    # Main Bidirectional Self-Abstraction Loop
    # ------------------------------------------------------------------
    def fit(self) -> BidirectionalReport:
        """Run the full bidirectional Crystal <-> Fluid self-abstraction loop."""
        t0 = time.perf_counter()
        cfg = self.config
        self.round_history = []
        self._n_pruned_total = 0
        self._n_rollbacks_total = 0

        # Track best confirmed checkpoint for strict reversibility!
        best_confirm_nll = _gaussian_profile_nll_bits(self.y_confirm, self.predict_crystal(self.X_confirm))
        best_snapshot: Tuple[List[FeatureSpec], _FittedFluidState] = (
            list(self.active_features),
            self._fluid,
        )
        last_neural_meta: Dict[str, Any] = {}
        self._last_fluid_hidden_dim = int(cfg.fluid_hidden_dim)
        # Hierarchical staged primitive ladder starts at Stage 0 (linear) and escalates 0 -> 1 -> 2 -> 3
        # ONLY when the neural-residue oracle detects remaining structured signal (Lean 4 Thms 1-8)!
        cur_stage = 0 if cfg.progressive_primitive_ladder else 3
        effective_max_rounds = max(int(cfg.max_rounds), 4) if cfg.progressive_primitive_ladder else int(cfg.max_rounds)

        def _stage_filter(cands: List[FeatureSpec], max_stage: int) -> List[FeatureSpec]:
            if not cfg.progressive_primitive_ladder or max_stage >= 3:
                return cands
            return [sp for sp in cands if self._primitive_complexity_stage(sp) <= max_stage]

        for r_idx in range(1, effective_max_rounds + 1):
            tr0 = time.perf_counter()
            stage_this_round = cur_stage
            pre_round_specs = list(self.active_features)
            pre_round_fluid = self._fluid

            # Step 1: In Round 1, run autonomous symbolic discovery to seed Crystal before Fluid;
            # in Round >= 2, Fluid already exists so we pool Neural Pioneer proposals FIRST alongside
            # autonomous candidates (preventing noisy blind surrogates from preempting neural discoveries!).
            acc_auto: List[FeatureSpec] = []
            orig_auto: List[str] = []
            neural_props: List[FeatureSpec] = []
            acc_neural: List[FeatureSpec] = []
            orig_neural: List[str] = []

            if r_idx == 1:
                auto_cands = _stage_filter(self._gather_autonomous_crystal_candidates(), cur_stage)
                acc_auto, orig_auto = self._screen_and_confirm_crystal_candidates(
                    auto_cands,
                    max_accepts=int(cfg.crystal_steps_per_round),
                )
                fluid_state, comp = self._fit_fluid_on_residual(round_idx=r_idx)
                self._fluid = fluid_state
                if cfg.enable_fluid_to_crystal and fluid_state.model is not None:
                    # If Stage 0 found no linear terms (e.g. pure even/parity law) yet Fluid sees structure,
                    # escalate immediately to Stage 1 so neural focusing isn't stalled!
                    if (
                        cfg.progressive_primitive_ladder
                        and cur_stage == 0
                        and (not acc_auto)
                        and (fluid_state.retained or comp.fluid_screen_r2_on_resid >= cfg.min_fluid_screen_r2_for_harvest)
                    ):
                        cur_stage = 1
                        stage_this_round = cur_stage
                    neural_props_raw, last_neural_meta = self._harvest_neural_proposals(fluid_state)
                    neural_props = _stage_filter(neural_props_raw, cur_stage)
                    if neural_props:
                        acc_neural, orig_neural = self._screen_and_confirm_crystal_candidates(
                            neural_props,
                            max_accepts=int(cfg.max_crystal_accepts_per_round),
                        )
            else:
                if cfg.enable_fluid_to_crystal and self._fluid.model is not None:
                    neural_props_raw, last_neural_meta = self._harvest_neural_proposals(self._fluid)
                    neural_props = _stage_filter(neural_props_raw, cur_stage)
                auto_cands = _stage_filter(self._gather_autonomous_crystal_candidates(), cur_stage)
                pooled_cands = list(neural_props) + list(auto_cands)
                acc_pool, orig_pool = self._screen_and_confirm_crystal_candidates(
                    pooled_cands,
                    max_accepts=int(cfg.max_crystal_accepts_per_round),
                )
                for sp_a, og_a in zip(acc_pool, orig_pool):
                    if og_a in ("neural_pioneer", "bidirectional_compose"):
                        acc_neural.append(sp_a)
                        orig_neural.append(og_a)
                    else:
                        acc_auto.append(sp_a)
                        orig_auto.append(og_a)
                comp = self.round_history[-1].complexity if self.round_history else FluidComplexityMetrics(
                    1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                )

            # Step 4: Reversible backward pruning of superseded Crystal surrogates
            pruned_ids: List[str] = []
            if acc_auto or acc_neural:
                pruned_ids = self._backward_prune_crystal()

            # Step 5: Whenever Crystal was revised (or in Round 2 if Fluid was previously stuck at
            # alpha=0 despite >25% unexplained residual variance, give Fluid one fresh-seed restart
            # within the matched epoch budget!), refit & rebalance Fluid!
            need_fluid_refit = bool(
                (r_idx == 1 and (acc_neural or pruned_ids))
                or (r_idx >= 2 and (acc_auto or acc_neural or pruned_ids))
                or (r_idx == 2 and cfg.enable_fluid_to_crystal and (not self._fluid.retained) and comp.residual_var_ratio > 0.25)
            )
            if need_fluid_refit:
                fluid_state, comp = self._fit_fluid_on_residual(round_idx=r_idx * 10 + 1)
                self._fluid = fluid_state
                if (
                    r_idx == 2
                    and cfg.enable_fluid_to_crystal
                    and (not acc_auto)
                    and (not acc_neural)
                    and fluid_state.retained
                    and fluid_state.model is not None
                ):
                    extra_props, last_neural_meta = self._harvest_neural_proposals(fluid_state)
                    if extra_props:
                        acc_ex, orig_ex = self._screen_and_confirm_crystal_candidates(
                            extra_props, max_accepts=int(cfg.max_crystal_accepts_per_round)
                        )
                        if acc_ex:
                            acc_neural.extend(acc_ex)
                            orig_neural.extend(orig_ex)
                            pruned_ids.extend(self._backward_prune_crystal())
                            fluid_state, comp = self._fit_fluid_on_residual(round_idx=r_idx * 10 + 2)
                            self._fluid = fluid_state

            # Step 6: Reversibility check on untouched val_confirm (roll back if combined NLL degraded!)
            fc_cf = self.predict_crystal(self.X_confirm)
            ff_cf = self._fluid.predict_scaled(self.X_confirm, self._eval_specs_matrix)
            joint_cf = fc_cf + ff_cf
            cur_confirm_nll = _gaussian_profile_nll_bits(self.y_confirm, joint_cf)

            rolled_back = False
            if cfg.enable_reversibility and r_idx > 1 and cur_confirm_nll > best_confirm_nll + 3.0:
                # Roll back to last best checkpoint!
                self._sync_crystal_state(list(best_snapshot[0]))
                self._fluid = best_snapshot[1]
                rolled_back = True
                self._n_rollbacks_total += 1
                fc_cf = self.predict_crystal(self.X_confirm)
                ff_cf = self._fluid.predict_scaled(self.X_confirm, self._eval_specs_matrix)
                joint_cf = fc_cf + ff_cf
            elif cur_confirm_nll <= best_confirm_nll + 0.5:
                # Update best checkpoint (allows neutral-NLL migration that increases interpretable coverage!)
                if cur_confirm_nll < best_confirm_nll or len(self.active_features) > len(best_snapshot[0]):
                    best_confirm_nll = min(best_confirm_nll, cur_confirm_nll)
                    best_snapshot = (list(self.active_features), self._fluid)

            # Calibrate predictive uncertainty strictly on val_screen
            fc_sc = self.predict_crystal(self.X_screen)
            ff_sc = self._fluid.predict_scaled(self.X_screen, self._eval_specs_matrix)
            joint_sc = fc_sc + ff_sc
            self._joint_sigma_cal = max(float(np.std(self.y_screen - joint_sc)), 1e-4)

            y_cf_var = max(float(np.var(self.y_confirm)), 1e-12)
            ic_var, ic_r2 = compute_interpretable_coverage(self.y_confirm, fc_cf, ff_cf)
            tel = RoundTelemetry(
                round_idx=r_idx,
                n_crystal_features=len(self.active_features),
                crystal_feature_ids=[sp.feature_id for sp in self.active_features],
                accepted_this_round=[sp.feature_id for sp in (acc_auto + acc_neural)],
                accepted_origins=list(orig_auto + orig_neural),
                pruned_this_round=list(pruned_ids),
                rolled_back=rolled_back,
                fluid_alpha_raw=float(self._fluid.alpha_raw),
                fluid_alpha_active=float(self._fluid.alpha_active),
                fluid_confirm_gain_bits=float(self._fluid.confirm_gain_bits),
                fluid_retained=bool(self._fluid.retained),
                screen_crystal_rmse=float(math.sqrt(np.mean((self.y_screen - fc_sc) ** 2))),
                screen_joint_rmse=float(math.sqrt(np.mean((self.y_screen - joint_sc) ** 2))),
                confirm_crystal_rmse=float(math.sqrt(np.mean((self.y_confirm - fc_cf) ** 2))),
                confirm_joint_rmse=float(math.sqrt(np.mean((self.y_confirm - joint_cf) ** 2))),
                confirm_crystal_r2=float(1.0 - float(np.mean((self.y_confirm - fc_cf) ** 2)) / y_cf_var),
                confirm_joint_r2=float(1.0 - float(np.mean((self.y_confirm - joint_cf) ** 2)) / y_cf_var),
                interpretable_coverage_var=ic_var,
                interpretable_coverage_r2=ic_r2,
                complexity=comp,
                n_neural_proposals=len(neural_props),
                top_neural_proposals=[sp.feature_id for sp in neural_props[:5]],
                wall_seconds=time.perf_counter() - tr0,
                primitive_stage=int(stage_this_round),
                fluid_hidden_dim_used=int(self._last_fluid_hidden_dim if self._fluid.retained else 0),
                gpu_allocated_mb=query_live_gpu_memory_mb(),
            )
            self.round_history.append(tel)

            # Oracle-gated stage escalation for progressive primitive ladder (Lean 4 Thms 1-8):
            # Escalate to the next complexity tier ONLY if Fluid still sees unexplained structure;
            # halt immediately if Fluid is deactivated (alpha=0) and no new Crystal laws were accepted!
            escalated_stage = False
            if cfg.progressive_primitive_ladder and (not rolled_back):
                oracle_sees_structure = bool(
                    self._fluid.retained
                    or comp.fluid_screen_r2_on_resid >= float(cfg.min_fluid_screen_r2_for_harvest)
                )
                if oracle_sees_structure and cur_stage < 3:
                    # Escalate whenever current stage stalled OR already harvested its tier
                    if (not acc_auto and not acc_neural) or r_idx >= cur_stage + 1:
                        cur_stage += 1
                        escalated_stage = True

            # Early stop if converged (no new Crystal updates AND no stage escalation AND Fluid deactivated or stalled)
            if not acc_auto and not acc_neural and not pruned_ids and not escalated_stage:
                if (not cfg.enable_fluid_to_crystal) or (not self._fluid.retained) or r_idx >= 2:
                    break
            if rolled_back:
                break

        # Final summary
        fc_cf = self.predict_crystal(self.X_confirm)
        ff_cf = self._fluid.predict_scaled(self.X_confirm, self._eval_specs_matrix)
        joint_cf = fc_cf + ff_cf
        y_cf_var = max(float(np.var(self.y_confirm)), 1e-12)
        ic_var, ic_r2 = compute_interpretable_coverage(self.y_confirm, fc_cf, ff_cf)
        last_comp = self.round_history[-1].complexity if self.round_history else FluidComplexityMetrics(
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )

        # Unexplained-structure opportunity report ("treat currently unexplained structure as an opportunity for future abstraction")
        opportunity = {
            "fluid_held_variance_share": round(1.0 - ic_var, 4),
            "fluid_screen_r2_on_resid": round(float(self._fluid.screen_r2_on_resid), 4),
            "combined_residual_rbb_r2": round(float(last_comp.combined_rbb_r2), 4),
            "remaining_hessian_energy_h2": round(float(last_comp.hessian_energy_h2), 4),
            "remaining_hidden_rank": round(float(last_comp.hidden_effective_rank), 4),
            "candidate_frontier_hints": dict(last_neural_meta),
            "recommended_next_action": (
                "fully_crystallized"
                if (not self._fluid.retained and last_comp.combined_rbb_r2 < 0.03)
                else (
                    "expand_symbolic_grammar_or_collect_probes"
                    if self._fluid.retained and last_comp.fluid_screen_r2_on_resid > 0.15
                    else (
                        "collect_new_observables_for_residual_rbb"
                        if last_comp.combined_rbb_r2 >= 0.05
                        else "near_aleatoric_floor"
                    )
                )
            ),
        }

        origins_map = {sp.feature_id: sp.origin for sp in self.active_features}
        n_neural_disc = sum(
            1 for sp in self.active_features if sp.origin in ("neural_pioneer", "bidirectional_compose")
        )
        n_comp = sum(1 for sp in self.active_features if sp.kind == "compose")

        self._last_report = BidirectionalReport(
            config=cfg.to_dict(),
            n_rounds_completed=len(self.round_history),
            final_crystal_features=[sp.feature_id for sp in self.active_features],
            final_crystal_origins=origins_map,
            final_fluid_alpha=float(self._fluid.alpha_active),
            final_fluid_retained=bool(self._fluid.retained),
            final_interpretable_coverage_var=ic_var,
            final_interpretable_coverage_r2=ic_r2,
            final_confirm_rmse=float(math.sqrt(np.mean((self.y_confirm - joint_cf) ** 2))),
            final_confirm_r2=float(1.0 - float(np.mean((self.y_confirm - joint_cf) ** 2)) / y_cf_var),
            final_confirm_crystal_rmse=float(math.sqrt(np.mean((self.y_confirm - fc_cf) ** 2))),
            final_confirm_crystal_r2=float(1.0 - float(np.mean((self.y_confirm - fc_cf) ** 2)) / y_cf_var),
            cumulative_candidates_tested=int(self.cumulative_candidates_tested),
            n_neural_discovered_features=int(n_neural_disc),
            n_compositional_features=int(n_comp),
            n_pruned_features=int(self._n_pruned_total),
            n_rollbacks=int(self._n_rollbacks_total),
            confounder_standalone_r2=float(self._confounder_standalone_r2),
            unexplained_opportunity=opportunity,
            rounds=list(self.round_history),
            wall_seconds=time.perf_counter() - t0,
        )
        return self._last_report

    # ------------------------------------------------------------------
    # Prediction, Uncertainty, Rules, and H-ASA PillarProposal Bridge
    # ------------------------------------------------------------------
    def predict_crystal(self, X: np.ndarray) -> np.ndarray:
        return self._predict_crystal_with(
            X,
            self.active_features,
            self._crystal_col_mean,
            self._crystal_col_std,
            self._crystal_weights,
            self._crystal_bias,
        )

    def predict_components(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(y_total, y_crystal, y_fluid_scaled)`."""
        fc = self.predict_crystal(X)
        ff = self._fluid.predict_scaled(X, self._eval_specs_matrix)
        return fc + ff, fc, ff

    def predict_std(self, X: np.ndarray) -> np.ndarray:
        """Uncertainty estimate combining base residual scale and OOD distance inflation."""
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        Xs = (X2 - self._x_mean) / self._x_std
        if np.any(self.protected_mask):
            Xs[:, self.protected_mask] = 0.0
        # Mahalanobis-like standardized distance proxy (grows smoothly OOD for calibrated cat-detection AUROC)
        z_rms = np.sqrt(np.mean(Xs ** 2, axis=1))
        ood_mult = 1.0 + (0.35 if self._fluid.retained else 0.10) * np.maximum(0.0, z_rms - 1.5)
        return np.maximum(self._joint_sigma_cal * ood_mult, 1e-4)

    def predict(self, X: Any) -> Prediction:
        """Pure `san.core.Predictor` interface."""
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        mu, fc, ff = self.predict_components(X2)
        sig = self.predict_std(X2)
        return Prediction(
            mean=mu,
            uncertainty=UncertaintyEstimate(total_std=sig),
            metadata={
                "n_crystal_features": len(self.active_features),
                "fluid_alpha": float(self._fluid.alpha_active),
                "fluid_retained": bool(self._fluid.retained),
            },
        )

    def get_rules(self) -> List[Rule]:
        """Return human-readable symbolic rules for all active Crystal features."""
        rules: List[Rule] = []
        for idx, sp in enumerate(self.active_features):
            wt = float(self._crystal_weights[idx]) if idx < len(self._crystal_weights) else 0.0
            rules.append(
                Rule(
                    rule_id=sp.feature_id,
                    kind=sp.kind,
                    description=f"{wt:+.4f} * std({sp.feature_id})",
                    spec={"indices": list(sp.indices), "params": dict(sp.params), "origin": sp.origin},
                    polarity=(1 if wt > 0 else (-1 if wt < 0 else 0)),
                    weight=wt,
                )
            )
        return rules

    def evaluate_split(self, X: np.ndarray, y: np.ndarray, *, cat_threshold: Optional[float] = None) -> Dict[str, Any]:
        """Read-only F45 + interpretable coverage evaluation on any held-out split."""
        y1 = np.asarray(y, dtype=np.float64).ravel()
        pred = self.predict(X)
        y_tot, y_c, y_f = self.predict_components(X)
        thr = float(self.config.cat_threshold if cat_threshold is None else cat_threshold)
        f45 = evaluate_predictor_f45(self, X, y1, cat_threshold=thr, task="regression")
        ic_var, ic_r2 = compute_interpretable_coverage(y1, y_c, y_f)
        y_var = max(float(np.var(y1)), 1e-12)
        c_rmse = float(math.sqrt(np.mean((y1 - y_c) ** 2)))
        c_r2 = float(1.0 - float(np.mean((y1 - y_c) ** 2)) / y_var)
        return {
            "rmse": float(f45["rmse"]),
            "mae": float(np.mean(np.abs(y1 - y_tot))),
            "r2": float(f45["r2"]),
            "nll_bits": float(f45["nll_bits"]),
            "cat_rate": float(f45["cat_rate"]),
            "cat_resistance": float(f45["cat_resistance"]),
            "cat_severity": float(f45.get("cat_severity", 0.0)),
            "q99_err": float(f45["q99_err"]),
            "cov90": float(f45.get("cov90", 0.0)),
            "cat_detection_auroc": float(f45.get("cat_detection_auroc", 0.5)),
            "crystal_rmse": c_rmse,
            "crystal_r2": c_r2,
            "interpretable_coverage_var": ic_var,
            "interpretable_coverage_r2": ic_r2,
            "fluid_alpha": float(self._fluid.alpha_active),
            "fluid_retained": bool(self._fluid.retained),
            "n_crystal_features": len(self.active_features),
        }

    def to_pillar_proposal(self, *, name: str = "BidirectionalCrystalFluid", cycle_idx: int = 1) -> PillarProposal:
        """Export fitted bidirectional model as an H-ASA Tier-3 `PillarProposal`."""
        rep = self._last_report or self.fit()
        p_sc, _, _ = self.predict_components(self.X_screen)
        p_cf, _, _ = self.predict_components(self.X_confirm)
        s_sc = self.predict_std(self.X_screen)
        s_cf = self.predict_std(self.X_confirm)
        last_rbb = rep.rounds[-1].complexity.combined_rbb_r2 if rep.rounds else 0.0
        struct_bits = float(sum(sp.struct_bits for sp in self.active_features)) + (
            float(self.config.fluid_retention_bits) if self._fluid.retained else 0.0
        )
        return PillarProposal(
            name=f"{name}_c{cycle_idx}",
            role="3_consolidate",
            pred_screen=p_sc,
            pred_confirm=p_cf,
            sigma_screen=s_sc,
            sigma_confirm=s_cf,
            n_params=len(self.active_features) + (1 if self._fluid.retained else 0),
            struct_bits=struct_bits,
            n_candidates_searched=max(1, self.cumulative_candidates_tested),
            predictor_fn=lambda X_in: self.predict_components(X_in)[0],
            sigma_fn=self.predict_std,
            adversary_rbb_r2=last_rbb,
            provenance={
                "source": "bidirectional_residual_self_abstraction",
                "crystal_features": list(rep.final_crystal_features),
                "fluid_alpha": rep.final_fluid_alpha,
                "fluid_retained": rep.final_fluid_retained,
                "interpretable_coverage_var": rep.final_interpretable_coverage_var,
            },
        )


__all__ = [
    "BidirectionalConfig",
    "BidirectionalReport",
    "BidirectionalResidualAbstractor",
    "FluidComplexityMetrics",
    "RoundTelemetry",
    "compute_interpretable_coverage",
    "effective_representation_rank",
    "fit_kantorovich_fluid_alpha",
]
