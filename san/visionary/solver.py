"""Stall-Triggered Sparse Cone + Warp-11 Escape Solver (`san.visionary.solver`).

Implements ONE unified, stall-triggered escape solver reconciling:
  - Outward bulge as a *directional pointer* (`u_perp`, often vague/noisy),
  - Long jumps strictly **beyond the current search horizon** `R >= R_min > H_curr`
    (necessary to clear barriers/blocks whose width exceeds the primary solver's horizon),
  - Ultra-sparse active subspaces `s in {1, 2, 3} << D` (avoiding the `(L / rho_B)^{s-1}`
    lever-arm blowup and preserving coherence on the remaining `D - s` coordinates),
  - Von Mises-Fisher vague-vision cones with Langevin-optimal concentration hedging
    PLUS a minimax **Warp-11** (`kappa = 0`) sparse road-less-travelled safeguard,
  - Adaptive **Basin-Escape Escalation** (`R <- 2R` if local refinement snaps back inside
    `H_solver`), and
  - **Kraft-Accounted Destructor** (`delta_bits > tau_base + kraft_tax`) conserving
    anytime pure-null FWER when the stall was actually the true noise floor.

Pure stdlib + NumPy (zero Torch / SciPy / Autoseed dependencies).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.core.types import (
    CandidateProposal,
    Provenance,
    ResidualPacket,
    RevisionRecord,
    Rule,
)
from san.guards.kraft import kraft_weight
from .field import PriorEffortField
from .operators import (
    NestedMacroInvariantOperator,
    StereotypicVisionOperator,
    SubtractiveVisionOperator,
    VALID_VISION_MODES,
)


# ---------------------------------------------------------------------------
# Exact von Mises-Fisher & Langevin / Bessel ratio mathematics (pure NumPy)
# ---------------------------------------------------------------------------
def bessel_ratio_vmf(kappa: float, dim: int = 3) -> float:
    """Compute exact vMF mean resultant length `A_s(kappa) = I_{s/2}(kappa) / I_{s/2 - 1}(kappa)`
    for dimension `s = dim >= 2` in pure Python/NumPy.

    For `s = 3`, reduces identically to the Langevin function `L(kappa) = coth(kappa) - 1/kappa`.
    For general `s >= 2`, uses Gauss's rapidly convergent continued fraction for `I_{v+1}/I_v`.
    """
    k = float(kappa)
    s = int(dim)
    if s < 2:
        return math.tanh(k)
    if k <= 0.0:
        return 0.0
    if s == 3:
        if k < 1e-3:
            return (k / 3.0) - (k ** 3) / 45.0
        if k > 50.0:
            return 1.0 - (1.0 / k)
        return (1.0 / math.tanh(k)) - (1.0 / k)

    # Exact continued fraction: I_{v+1}(k) / I_v(k) = 1 / (2(v+1)/k + 1 / (2(v+2)/k + ...))
    v = 0.5 * float(s) - 1.0
    # Backward evaluation from sufficient depth M (converges super-exponentially)
    depth = max(30, int(math.ceil(2.5 * k)) + 30)
    val = 0.0
    for m in range(depth, 0, -1):
        val = 1.0 / ((2.0 * (v + float(m)) / k) + val)
    return float(np.clip(val, 0.0, 1.0))


def optimal_vmf_kappa(cos_theta: float, dim: int = 3, *, max_kappa: float = 200.0) -> float:
    """Exact Langevin/vMF optimal concentration `kappa*` maximizing hit density at angle `theta`:
        `A_dim(kappa*) = cos_theta`.
    Returns `0.0` whenever `cos_theta <= 0.0` (wrong/absent hunch -> pure Warp 11).
    """
    c = float(cos_theta)
    if c <= 0.0:
        return 0.0
    if c >= 0.9995:
        return float(max_kappa)
    lo, hi = 0.0, float(max_kappa)
    for _ in range(56):
        mid = 0.5 * (lo + hi)
        if bessel_ratio_vmf(mid, dim=dim) < c:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def sample_vmf_sphere(
    mu: np.ndarray,
    kappa: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact sampler for the von Mises-Fisher distribution on `S^{s-1}` (Wood 1994 / Ulrich 1984).

    Works for ANY dimension `s >= 1` and ANY concentration `kappa >= 0`:
      - `s == 1`: exact Bernoulli sign on `{-1, +1}` with `P(+1) = sigmoid(2 * kappa * mu_0)`.
      - `kappa <= 1e-10`: exact uniform draw on `S^{s-1}`.
      - `s == 3`: exact closed-form inverse CDF (zero rejection steps).
      - General `s >= 2`: exact Wood (1994) Beta-envelope rejection algorithm.
    """
    mu_arr = np.asarray(mu, dtype=np.float64).ravel()
    s = len(mu_arr)
    if s == 0:
        return np.zeros(0, dtype=np.float64)
    mn = float(np.linalg.norm(mu_arr))
    if mn <= 1e-12:
        mu_u = np.zeros(s, dtype=np.float64)
        mu_u[0] = 1.0
    else:
        mu_u = mu_arr / mn
    k = max(0.0, float(kappa))

    if s == 1:
        if k <= 1e-10:
            return np.array([1.0 if rng.random() < 0.5 else -1.0], dtype=np.float64)
        p_pos = 1.0 / (1.0 + math.exp(-np.clip(2.0 * k * float(mu_u[0]), -40.0, 40.0)))
        return np.array([1.0 if rng.random() < p_pos else -1.0], dtype=np.float64)

    if k <= 1e-10:
        g = rng.standard_normal(s)
        gn = float(np.linalg.norm(g))
        return (g / gn) if gn > 1e-12 else mu_u.copy()

    # Sample cosine component w = <x, mu_u> in [-1, 1]
    if s == 3:
        # Exact closed-form inverse CDF for S^2: w = 1 + (1/k) * log(u + (1-u)*exp(-2k))
        u = float(np.clip(rng.random(), 1e-15, 1.0))
        if 2.0 * k > 40.0:
            w = 1.0 + math.log(u) / k
        else:
            w = 1.0 + math.log(u + (1.0 - u) * math.exp(-2.0 * k)) / k
        w = float(np.clip(w, -1.0, 1.0))
    else:
        # Wood (1994) exact rejection sampler for s >= 2
        dim_m1 = float(s - 1)
        b = (-2.0 * k + math.sqrt(4.0 * k * k + dim_m1 * dim_m1)) / dim_m1
        x0 = (1.0 - b) / (1.0 + b)
        c = k * x0 + dim_m1 * math.log(max(1.0 - x0 * x0, 1e-300))
        half_m1 = 0.5 * dim_m1
        while True:
            z = float(rng.beta(half_m1, half_m1))
            w = (1.0 - (1.0 + b) * z) / (1.0 - (1.0 - b) * z)
            u = float(np.clip(rng.random(), 1e-300, 1.0))
            if k * w + dim_m1 * math.log(max(1.0 - x0 * w, 1e-300)) - c >= math.log(u):
                break
        w = float(np.clip(w, -1.0, 1.0))

    # Sample unit vector v orthogonal to mu_u
    v = rng.standard_normal(s)
    v = v - float(np.dot(v, mu_u)) * mu_u
    vn = float(np.linalg.norm(v))
    while vn <= 1e-12:
        v = rng.standard_normal(s)
        v = v - float(np.dot(v, mu_u)) * mu_u
        vn = float(np.linalg.norm(v))
    v /= vn

    sin_t = math.sqrt(max(0.0, 1.0 - w * w))
    out = w * mu_u + sin_t * v
    on = float(np.linalg.norm(out))
    return (out / on) if on > 1e-12 else mu_u.copy()


def sample_beyond_horizon_radius(
    r_min: float,
    r_max: float,
    rng: np.random.Generator,
    *,
    mode: str = "log_uniform",
) -> float:
    """Sample a long jump radius strictly inside `[r_min, r_max]` (`r_min > H_curr`).

    - `mode='log_uniform'` (default): minimax scale-invariant `p(R) ~ 1 / R`.
    - `mode='uniform'`: uniform on `[r_min, r_max]`.
    """
    lo = max(float(r_min), 1e-6)
    hi = max(float(r_max), lo)
    if hi <= lo + 1e-12:
        return lo
    if mode == "uniform":
        return float(rng.uniform(lo, hi))
    if mode == "log_uniform":
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    raise ValueError(f"Unknown radial mode={mode!r}; expected 'log_uniform' or 'uniform'.")


# ---------------------------------------------------------------------------
# Value types & Kraft-Accounted Destructor
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class VisionaryJump:
    """Record of one sparse beyond-horizon jump, its refinement, and Destructor verdict."""

    jump_id: int
    warp_mode: str                     # "vague_cone" | "forbidden_hole" | "warp11"
    active_dims: Tuple[int, ...]
    kappa: float
    horizon_min: float
    radius_std: float
    escalations: int
    sellout_cos_init: float
    sellout_cos_refined: float
    escaped_basin: bool
    coherence_ok: bool
    sellout_ok: bool
    score_bits: float
    delta_bits: float
    z_landed: np.ndarray
    z_refined: np.ndarray
    reject_reason: Optional[str] = None


@dataclass
class EscapeReport:
    """Structured output of `VisionaryEscapeSolver.escape(...)`."""

    accepted: bool
    z_start: np.ndarray
    z_result: np.ndarray
    base_score_bits: float
    best_score_bits: float
    delta_bits: float
    kraft_tax_bits: float
    required_gain_bits: float
    n_evaluated: int
    n_escaped_basin: int
    n_escalations: int
    best_jump: Optional[VisionaryJump]
    jumps: List[VisionaryJump] = field(default_factory=list)
    revision_record: Optional[RevisionRecord] = None
    provenance: Provenance = field(
        default_factory=lambda: Provenance(
            origin="san.visionary.VisionaryEscapeSolver",
            op="sparse_cone_warp11_escape",
        )
    )


class VisionaryDestructor:
    """Higher-level verification gate for visionary escape proposals.

    Enforces:
      1. Basin escape (`escaped_basin == True`),
      2. Anti-sell-out collinearity bound (`|cos(z_ref - z0, v_sell)| <= max_sellout_cos`),
      3. Optional anti-fog / physical coherence predicate (`coherence_fn(z_ref)`),
      4. Exact Anytime Telescoping Kraft selection tax conserving FWER <= alpha:
           - `kraft_mode='anytime'`: `tau_base + log2(M_eval / (alpha * w_r))` where
             `w_r = 1 / (r * (r + 1))` (exact anytime Bayes-factor / MDL bits bound),
           - `kraft_mode='selection_only'`: `tau_base + log2(M_eval + 1)`.
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        tau_base_bits: float = 0.0,
        max_sellout_cos: float = 0.55,
        kraft_mode: str = "anytime",
        coherence_fn: Optional[Callable[[np.ndarray], bool]] = None,
    ) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if kraft_mode not in ("anytime", "selection_only"):
            raise ValueError(f"Unknown kraft_mode={kraft_mode!r}")
        self.alpha = float(alpha)
        self.tau_base_bits = float(tau_base_bits)
        self.max_sellout_cos = float(max_sellout_cos)
        self.kraft_mode = str(kraft_mode)
        self.coherence_fn = coherence_fn

    def kraft_tax_bits(self, n_evaluated: int, round_idx: int = 1) -> float:
        m = max(1, int(n_evaluated))
        if self.kraft_mode == "selection_only":
            return math.log2(float(m + 1))
        # Anytime telescoping Kraft bound: log2(M / (alpha * w_r))
        return math.log2(float(m) / max(self.alpha * kraft_weight(round_idx), 1e-12))

    def required_gain_bits(self, n_evaluated: int, round_idx: int = 1) -> float:
        return self.tau_base_bits + self.kraft_tax_bits(n_evaluated, round_idx=round_idx)

    def check_coherence(self, z_raw: np.ndarray) -> bool:
        if self.coherence_fn is None:
            return True
        return bool(self.coherence_fn(z_raw))

    def select(
        self,
        jumps: Sequence[VisionaryJump],
        *,
        n_evaluated: int,
        round_idx: int = 1,
    ) -> Tuple[Optional[VisionaryJump], float, float]:
        """Return `(best_accepted_jump_or_None, kraft_tax_bits, required_gain_bits)`."""
        ktax = self.kraft_tax_bits(n_evaluated, round_idx=round_idx)
        req = self.tau_base_bits + ktax
        best: Optional[VisionaryJump] = None
        for jp in jumps:
            if not jp.escaped_basin or not jp.coherence_ok or not jp.sellout_ok:
                continue
            if jp.delta_bits > req:
                if best is None or jp.delta_bits > best.delta_bits:
                    best = jp
        return best, ktax, req


# ---------------------------------------------------------------------------
# Unified Stall-Triggered Sparse Cone + Warp-11 Escape Solver
# ---------------------------------------------------------------------------
class VisionaryEscapeSolver:
    """Single stall-triggered helper solver uniting Visionary Vector, Vague Cone,
    Forbidden-Hole Recombination, and Warp-11 Sparse Nonlocal Teleportation.

    Mathematical invariants:
      - Zero tampering when not stalled (`is_stalled` helper).
      - Hard beyond-horizon exclusion: every jump satisfies `R >= R_min = c_clear * max(H_solver, H_prior)`.
      - Sparse active dimensions `s in k_dims` (`s << D`) to beat the `(L / rho_B)^{s-1}` lever-arm curse
        while keeping `D - s` coordinates anchored/coherent.
      - Minimax hedge: allocates at least `warp11_frac` of jumps to `kappa = 0` Warp 11 so misleading
        or absent directional cues never trap escape probability at zero.
      - Adaptive basin-escape escalation: if local refinement snaps back within `H_solver` of `z0`,
        doubles `R <- min(2R, R_max)` (charging every retry honestly to `n_evaluated`).
      - Kraft-accounted Destructor: preserves anytime pure-null FWER <= alpha with clean rollback.
    """

    def __init__(
        self,
        *,
        k_dims: Sequence[int] = (1, 2, 3),
        n_jumps: int = 16,
        warp11_frac: float = 0.35,
        forbidden_hole_frac: float = 0.15,
        cone_kappas: Sequence[float] = (2.0, 5.0),
        clear_factor: float = 1.25,
        r_max: float = 8.0,
        radial_mode: str = "log_uniform",
        max_escalations: int = 2,
        max_sellout_cos_init: float = 0.35,
        destructor: Optional[VisionaryDestructor] = None,
        vision_mode: str = "expansive",
        keep_k: int = 2,
        sharpen_alpha: float = 1.65,
        macro_dims: Optional[Sequence[int]] = None,
        seed: int = 0,
    ) -> None:
        if vision_mode not in VALID_VISION_MODES:
            raise ValueError(
                f"vision_mode must be one of {VALID_VISION_MODES}, got {vision_mode!r}"
            )
        self.k_dims = tuple(sorted({max(1, int(k)) for k in k_dims}))
        self.n_jumps = max(1, int(n_jumps))
        self.warp11_frac = float(np.clip(warp11_frac, 0.0, 1.0))
        self.forbidden_hole_frac = float(np.clip(forbidden_hole_frac, 0.0, 1.0))
        self.cone_kappas = tuple(max(0.0, float(k)) for k in cone_kappas) or (2.5,)
        self.clear_factor = max(1.01, float(clear_factor))
        self.r_max = max(1.0, float(r_max))
        self.radial_mode = str(radial_mode)
        self.max_escalations = max(0, int(max_escalations))
        self.max_sellout_cos_init = float(np.clip(max_sellout_cos_init, 0.0, 0.99))
        self.destructor = destructor if destructor is not None else VisionaryDestructor()
        self.vision_mode = str(vision_mode)
        self.keep_k = max(1, int(keep_k))
        self.sharpen_alpha = max(1.0, float(sharpen_alpha))
        self.macro_dims = tuple(sorted({int(i) for i in macro_dims})) if macro_dims is not None else None
        self.seed = int(seed)

    @staticmethod
    def is_stalled(
        score_history: Sequence[float],
        *,
        min_gain_bits: float = 0.1,
        patience: int = 2,
    ) -> bool:
        """Return True iff the primary solver's recent progress over `patience` steps is `< min_gain_bits`."""
        p = max(1, int(patience))
        if len(score_history) <= p:
            return False
        recent_gain = float(score_history[-1]) - float(score_history[-1 - p])
        return recent_gain < float(min_gain_bits)

    def _call_refiner(
        self,
        local_refine_fn: Optional[Callable[..., np.ndarray]],
        z_landed: np.ndarray,
        active_dims: Tuple[int, ...],
    ) -> np.ndarray:
        if local_refine_fn is None:
            return z_landed.copy()
        try:
            out = local_refine_fn(z_landed, active_dims)
        except TypeError:
            out = local_refine_fn(z_landed)
        return np.asarray(out, dtype=np.float64).ravel()

    def _pick_sparse_dims(
        self,
        s: int,
        active_indices: np.ndarray,
        probs: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[int, ...]:
        s_eff = min(max(1, int(s)), len(active_indices))
        p = np.asarray(probs, dtype=np.float64)
        p = np.maximum(p, 0.0)
        ps = float(np.sum(p))
        if ps <= 1e-12:
            p = np.full(len(active_indices), 1.0 / float(len(active_indices)), dtype=np.float64)
        else:
            p = p / ps
        chosen = rng.choice(active_indices, size=s_eff, replace=False, p=p)
        return tuple(sorted(int(i) for i in chosen))

    def _escape_operator_mode(
        self,
        vmode: str,
        z0_raw: np.ndarray,
        z0_std: np.ndarray,
        base_score: float,
        score_fn: Callable[[np.ndarray], float],
        pf: PriorEffortField,
        active_indices: np.ndarray,
        *,
        local_refine_fn: Optional[Callable[..., np.ndarray]],
        keep_k: int,
        sharpen_alpha: float,
        macro_dims: Optional[Sequence[int]],
        z_micro_source: Optional[Any],
        Z_clutter: Optional[Any],
        Z_clean: Optional[Any],
        solver_horizon: float,
        round_idx: int,
        rng: np.random.Generator,
    ) -> EscapeReport:
        """Execute Kraft-gated `subtractive`, `stereotypic`, or `nested` operator escape."""
        Z_cloud = pf.Z_std_ * pf.sd_[None, :] + pf.mu_[None, :]
        v_sell = pf.sellout_direction(z0_raw)
        h_solver = max(0.0, float(solver_horizon))
        k_choices = sorted({max(1, min(int(k), len(active_indices))) for k in (keep_k, *self.k_dims)})

        candidates: List[Tuple[str, Tuple[int, ...], np.ndarray, float]] = []

        if vmode == "subtractive":
            # 1. Subspace Bauhaus / Scandi pruning across (k, clutter_shrink)
            for k in k_choices:
                for shrink in (0.0, 0.12, 0.25):
                    op = SubtractiveVisionOperator(keep_k=k, clutter_shrink=shrink).fit(
                        Z_cloud, Z_clutter=Z_clutter, Z_clean=Z_clean,
                    )
                    z_cand, _ = op.transform(z0_raw)
                    z_cand = np.where(pf.active_mask_, z_cand, z0_raw)
                    top_dims = tuple(sorted(
                        int(i) for i in active_indices[np.argsort(-np.abs(z0_std[active_indices]))[:k]]
                    ))
                    candidates.append(("subtractive", top_dims, z_cand, 0.0))
            # 2. Coordinate-sparse pruning (zero out all non-top-k active coordinates to mu)
            for k in k_choices:
                order_z = active_indices[np.argsort(-np.abs(z0_std[active_indices]))]
                keep_set = set(int(i) for i in order_z[:k])
                for shrink in (0.0, 0.15):
                    z_std_c = z0_std.copy()
                    for idx in active_indices:
                        if int(idx) not in keep_set:
                            z_std_c[idx] *= shrink
                    z_cand = pf.from_std(z_std_c, anchor_raw=z0_raw)
                    candidates.append(("subtractive_coord", tuple(sorted(keep_set)), z_cand, 0.0))

        elif vmode == "stereotypic":
            alphas = sorted({
                max(1.05, round(float(sharpen_alpha), 3)),
                max(1.05, round(float(sharpen_alpha) * 0.80, 3)),
                min(2.60, round(float(sharpen_alpha) * 1.25, 3)),
            })
            # 1. Peak-shift PCA essence sharpening (100% secondary clutter omitted)
            for k in k_choices:
                for alpha in alphas:
                    op = StereotypicVisionOperator(main_k=k, sharpen_alpha=alpha).fit(Z_cloud)
                    z_cand, _ = op.transform(z0_raw)
                    z_cand = np.where(pf.active_mask_, z_cand, z0_raw)
                    top_dims = tuple(sorted(
                        int(i) for i in active_indices[np.argsort(-np.abs(z0_std[active_indices]))[:k]]
                    ))
                    candidates.append(("stereotypic", top_dims, z_cand, 0.0))
            # 2. Coordinate-axis peak-shift (sharpen top-k defining coords, zero rest)
            for k in k_choices:
                order_z = active_indices[np.argsort(-np.abs(z0_std[active_indices]))]
                keep_set = set(int(i) for i in order_z[:k])
                for alpha in alphas:
                    z_std_c = z0_std.copy()
                    for idx in active_indices:
                        if int(idx) in keep_set:
                            z_std_c[idx] = alpha * z0_std[idx]
                        else:
                            z_std_c[idx] = 0.0
                    z_cand = pf.from_std(z_std_c, anchor_raw=z0_raw)
                    candidates.append(("stereotypic_coord", tuple(sorted(keep_set)), z_cand, 0.0))

        elif vmode == "nested":
            if macro_dims is not None:
                macro_set = sorted({int(i) for i in macro_dims if 0 <= int(i) < pf.dim_})
            else:
                order_z = active_indices[np.argsort(-np.abs(z0_std[active_indices]))]
                macro_set = sorted(int(i) for i in order_z[: min(keep_k, max(1, len(active_indices) - 1))])
            macro_lookup = set(macro_set)
            open_indices = np.array([int(i) for i in active_indices if int(i) not in macro_lookup], dtype=int)

            if len(open_indices) > 0:
                # 1. Explicit micro-source injection if supplied
                if z_micro_source is not None:
                    for k in k_choices:
                        for sc in (1.0, 1.35, 1.75, 2.2):
                            op = NestedMacroInvariantOperator(
                                macro_dims=macro_set, micro_k=k, inject_scale=sc,
                            )
                            z_cand, info = op.inject(z0_raw, z_micro_source, sd=pf.sd_)
                            z_cand = np.where(pf.active_mask_, z_cand, z0_raw)
                            z_cand[macro_set] = z0_raw[macro_set]
                            inj = tuple(info["injected_dims"])
                            candidates.append(("nested_inject", inj, z_cand, 0.0))

                # 2. Sparse macro-invariant beyond-horizon micro-bursts in open coordinates
                road_open = pf.road_weights_[open_indices]
                while len(candidates) < self.n_jumps:
                    j_idx = len(candidates)
                    s_pick = min(int(self.k_dims[j_idx % len(self.k_dims)]), len(open_indices))
                    dims = self._pick_sparse_dims(s_pick, open_indices, road_open, rng)
                    d_sub = sample_vmf_sphere(np.ones(len(dims)), 0.0, rng)
                    d_full = np.zeros(pf.dim_, dtype=np.float64)
                    d_full[list(dims)] = d_sub
                    d_full = pf.orthogonalize_against_sellout(
                        d_full, v_sell, max_sellout_cos=self.max_sellout_cos_init, active_dims=dims,
                    )
                    dn = float(np.linalg.norm(d_full))
                    if dn <= 1e-12:
                        d_full = np.zeros(pf.dim_, dtype=np.float64)
                        d_full[list(dims)] = d_sub
                        dn = float(np.linalg.norm(d_full))
                    d_full /= dn
                    r_min = max(self.clear_factor * max(h_solver, 0.5), 0.5)
                    r_hi = max(self.r_max, r_min * 1.5)
                    radius = sample_beyond_horizon_radius(r_min, r_hi, rng, mode=self.radial_mode)
                    z_cand = pf.from_std(z0_std + radius * d_full, anchor_raw=z0_raw)
                    z_cand[macro_set] = z0_raw[macro_set]
                    candidates.append(("nested_burst", dims, z_cand, r_min))

        # Trim to n_jumps budget honestly
        candidates = candidates[: self.n_jumps]

        jumps: List[VisionaryJump] = []
        n_evaluated = 0
        n_escaped = 0

        for j_idx, (wmode, dims, z_landed, r_min) in enumerate(candidates):
            z_ref = self._call_refiner(local_refine_fn, z_landed, dims)
            if vmode == "nested":
                # Guarantee Theorem-3 exact macro invariance after any local refiner!
                m_idx = (
                    sorted({int(i) for i in macro_dims if 0 <= int(i) < pf.dim_})
                    if macro_dims is not None
                    else sorted(
                        int(i)
                        for i in active_indices[
                            np.argsort(-np.abs(z0_std[active_indices]))[
                                : min(keep_k, max(1, len(active_indices) - 1))
                            ]
                        ]
                    )
                )
                z_ref[m_idx] = z0_raw[m_idx]

            n_evaluated += 1
            disp_std = pf.to_std(z_ref) - z0_std
            disp_norm = float(np.linalg.norm(disp_std * pf.active_mask_))
            init_disp = pf.to_std(z_landed) - z0_std
            init_norm = float(np.linalg.norm(init_disp * pf.active_mask_))

            sell_cos_init = (
                float(np.dot((init_disp * pf.active_mask_) / init_norm, v_sell))
                if init_norm > 1e-12
                else 0.0
            )
            sell_cos_ref = (
                float(np.dot((disp_std * pf.active_mask_) / disp_norm, v_sell))
                if disp_norm > 1e-12
                else 0.0
            )

            # Subtractive/stereotypic strip clutter inward or sharpen main axes; nested clears macro-fixed open space
            escaped = (disp_norm > 1e-6) if vmode in ("subtractive", "stereotypic") else (disp_norm > max(1e-6, 0.25 * h_solver))
            if escaped:
                n_escaped += 1
            sell_ok = True if vmode in ("subtractive", "stereotypic") else (abs(sell_cos_ref) <= self.destructor.max_sellout_cos)
            coh_ok = self.destructor.check_coherence(z_ref)

            sc = float(score_fn(z_ref)) if (escaped and sell_ok and coh_ok) else base_score
            delta = sc - base_score

            reject_reason: Optional[str] = None
            if not escaped:
                reject_reason = "no_effective_displacement"
            elif not sell_ok:
                reject_reason = "sellout_collinear"
            elif not coh_ok:
                reject_reason = "failed_coherence_antifog"

            jumps.append(
                VisionaryJump(
                    jump_id=j_idx,
                    warp_mode=wmode,
                    active_dims=dims,
                    kappa=0.0,
                    horizon_min=r_min,
                    radius_std=init_norm,
                    escalations=0,
                    sellout_cos_init=sell_cos_init,
                    sellout_cos_refined=sell_cos_ref,
                    escaped_basin=escaped,
                    coherence_ok=coh_ok,
                    sellout_ok=sell_ok,
                    score_bits=sc,
                    delta_bits=delta,
                    z_landed=z_landed,
                    z_refined=z_ref,
                    reject_reason=reject_reason,
                )
            )

        best_jump, ktax, req = self.destructor.select(
            jumps, n_evaluated=max(1, n_evaluated), round_idx=round_idx,
        )
        accepted = best_jump is not None
        z_out = best_jump.z_refined.copy() if accepted and best_jump is not None else z0_raw.copy()
        best_sc = best_jump.score_bits if accepted and best_jump is not None else base_score
        best_delta = best_jump.delta_bits if accepted and best_jump is not None else 0.0

        rec = RevisionRecord(
            step=int(round_idx),
            op=(f"escape_{best_jump.warp_mode}" if accepted and best_jump is not None else f"escape_{vmode}_rollback"),
            accepted=accepted,
            delta_mdl_bits=(-best_delta if accepted else 0.0),
            gate_name="kraft_visionary_destructor",
            reason=(
                f"accepted {best_jump.warp_mode} dims={best_jump.active_dims} "
                f"(+{best_delta:.2f}b > {req:.2f}b Kraft gate)"
                if accepted and best_jump is not None
                else f"no {vmode} candidate beat Kraft gate ({req:.2f}b over {n_evaluated} evals); rolled back"
            ),
            extra={
                "vision_mode": vmode,
                "round_idx": int(round_idx),
                "n_evaluated": int(n_evaluated),
                "n_escaped_basin": int(n_escaped),
                "kraft_tax_bits": round(ktax, 4),
            },
        )
        return EscapeReport(
            accepted=accepted,
            z_start=z0_raw.copy(),
            z_result=z_out,
            base_score_bits=base_score,
            best_score_bits=best_sc,
            delta_bits=best_delta,
            kraft_tax_bits=ktax,
            required_gain_bits=req,
            n_evaluated=n_evaluated,
            n_escaped_basin=n_escaped,
            n_escalations=0,
            best_jump=best_jump,
            jumps=jumps,
            revision_record=rec,
        )

    def escape(
        self,
        z0: Any,
        score_fn: Callable[[np.ndarray], float],
        field: Any,
        *,
        local_refine_fn: Optional[Callable[..., np.ndarray]] = None,
        directional_cue: Optional[Any] = None,
        residual_weights: Optional[Any] = None,
        solver_horizon: float = 1.0,
        round_idx: int = 1,
        confounder_cols: Optional[Sequence[int]] = None,
        salience_weights: Optional[Any] = None,
        group_ids: Optional[Sequence[Any]] = None,
        max_bulge_modes: int = 3,
        vision_mode: Optional[str] = None,
        keep_k: Optional[int] = None,
        sharpen_alpha: Optional[float] = None,
        macro_dims: Optional[Sequence[int]] = None,
        z_micro_source: Optional[Any] = None,
        Z_clutter: Optional[Any] = None,
        Z_clean: Optional[Any] = None,
        seed: Optional[int] = None,
    ) -> EscapeReport:
        """Execute one stall-triggered escape round strictly beyond `H_curr`.

        Parameters
        ----------
        z0 : array-like, shape (D,)
            Current stalled position / parameter / representation vector.
        score_fn : callable `(z: ndarray) -> float`
            Higher-is-better score in **bits** (e.g. `-val_mdl_bits` or validation log2-likelihood).
        field : PriorEffortField or array-like (N, D)
            Fitted `PriorEffortField` (or raw `Z_prior` cloud fitted automatically).
        local_refine_fn : callable, optional
            Fast local optimizer run after landing (`(z, active_dims) -> z_refined` or `(z) -> z_refined`).
        directional_cue : array-like, optional
            Coarse/vague outward direction `u` (in raw delta coordinates or std coordinates).
            If omitted, `field.outward_bulge_cue(z0, residual_weights=...)` is queried automatically.
        solver_horizon : float, default 1.0
            Primary solver's local search horizon `H_solver` in standardized units.
        round_idx : int, default 1
            Escape attempt counter `r >= 1` for anytime telescoping Kraft accounting.
        """
        rng = np.random.default_rng(self.seed if seed is None else int(seed))
        z0_raw = np.asarray(z0, dtype=np.float64).ravel()

        if isinstance(field, PriorEffortField):
            pf = field
            if not pf.is_fitted_:
                raise RuntimeError("Passed PriorEffortField is not fitted.")
        else:
            pf = PriorEffortField().fit(
                field, salience_weights=salience_weights, confounder_cols=confounder_cols,
                group_ids=group_ids,
            )

        if len(z0_raw) != pf.dim_:
            raise ValueError(f"z0 dim {len(z0_raw)} != PriorEffortField dim {pf.dim_}")

        base_score = float(score_fn(z0_raw))
        z0_std = pf.to_std(z0_raw)
        active_indices = np.where(pf.active_mask_)[0]
        if len(active_indices) == 0:
            ktax = self.destructor.kraft_tax_bits(1, round_idx=round_idx)
            req = self.destructor.required_gain_bits(1, round_idx=round_idx)
            return EscapeReport(
                accepted=False, z_start=z0_raw.copy(), z_result=z0_raw.copy(),
                base_score_bits=base_score, best_score_bits=base_score, delta_bits=0.0,
                kraft_tax_bits=ktax, required_gain_bits=req,
                n_evaluated=0, n_escaped_basin=0, n_escalations=0, best_jump=None, jumps=[],
            )

        vmode = self.vision_mode if vision_mode is None else str(vision_mode)
        if vmode not in VALID_VISION_MODES:
            raise ValueError(
                f"vision_mode must be one of {VALID_VISION_MODES}, got {vmode!r}"
            )
        if vmode != "expansive":
            return self._escape_operator_mode(
                vmode,
                z0_raw,
                z0_std,
                base_score,
                score_fn,
                pf,
                active_indices,
                local_refine_fn=local_refine_fn,
                keep_k=(self.keep_k if keep_k is None else max(1, int(keep_k))),
                sharpen_alpha=(self.sharpen_alpha if sharpen_alpha is None else max(1.0, float(sharpen_alpha))),
                macro_dims=(self.macro_dims if macro_dims is None else macro_dims),
                z_micro_source=z_micro_source,
                Z_clutter=Z_clutter,
                Z_clean=Z_clean,
                solver_horizon=solver_horizon,
                round_idx=round_idx,
                rng=rng,
            )

        h_solver = max(0.0, float(solver_horizon))
        v_sell = pf.sellout_direction(z0_raw)

        # Resolve coarse directional cue(s) in std space (supports multiple non-cancelling bulge modes!)
        cue_modes: List[np.ndarray] = []
        if directional_cue is not None:
            cue_raw = np.asarray(directional_cue, dtype=np.float64).ravel()
            if len(cue_raw) != pf.dim_:
                raise ValueError(f"directional_cue dim {len(cue_raw)} != field dim {pf.dim_}")
            cue_std = np.where(pf.active_mask_, cue_raw / pf.sd_, 0.0)
            cn = float(np.linalg.norm(cue_std))
            if cn > 1e-12:
                u_o = pf.orthogonalize_against_sellout(
                    cue_std / cn, v_sell, max_sellout_cos=self.max_sellout_cos_init,
                )
                if float(np.linalg.norm(u_o)) > 1e-9:
                    cue_modes.append(u_o)
        else:
            found_modes = pf.outward_bulge_modes(
                z0_raw, top_m=max(1, int(max_bulge_modes)),
                residual_weights=residual_weights, group_ids=group_ids,
            )
            for u_auto, strength, _info in found_modes:
                if strength > 0.0:
                    u_o = pf.orthogonalize_against_sellout(
                        u_auto, v_sell, max_sellout_cos=self.max_sellout_cos_init,
                    )
                    if float(np.linalg.norm(u_o)) > 1e-9:
                        cue_modes.append(u_o)

        has_cue = len(cue_modes) > 0
        has_holes = len(pf.forbidden_pairs_) > 0 and len(active_indices) >= 2

        # Allocate jump schedule: guaranteed minimax Warp-11 fraction + optional forbidden-hole + vague cone
        n_total = self.n_jumps
        if not has_cue:
            n_hole = min(int(round(n_total * self.forbidden_hole_frac)), len(pf.forbidden_pairs_)) if has_holes else 0
            n_warp = n_total - n_hole
            n_cone = 0
        else:
            n_warp = max(1, int(round(n_total * self.warp11_frac))) if self.warp11_frac > 0.0 else 0
            n_hole = (
                min(int(round(n_total * self.forbidden_hole_frac)), len(pf.forbidden_pairs_))
                if (has_holes and n_total - n_warp >= 2)
                else 0
            )
            n_cone = max(0, n_total - n_warp - n_hole)

        plan: List[str] = (["vague_cone"] * n_cone) + (["forbidden_hole"] * n_hole) + (["warp11"] * n_warp)

        # Axis-selection probabilities per bulge mode on active_indices (dimension-invariant L1 weighting!)
        road_p = pf.road_weights_[active_indices]
        cone_dim_probs_list: List[np.ndarray] = []
        for u_m in cue_modes:
            cue_a = np.abs(u_m[active_indices])
            csum = float(np.sum(cue_a))
            cue_n = (cue_a / csum) if csum > 1e-12 else road_p
            cue_p = cue_n + (0.02 / float(max(1, len(active_indices))))
            cone_dim_probs_list.append(cue_p * (0.40 + 0.60 * (road_p / (np.max(road_p) + 1e-12))))

        jumps: List[VisionaryJump] = []
        n_evaluated = 0
        n_escaped = 0
        n_escalations_total = 0
        hole_cursor = 0
        cone_cursor = 0

        for j_idx, mode in enumerate(plan):
            if mode == "forbidden_hole" and pf.forbidden_pairs_:
                a, b, _ = pf.forbidden_pairs_[hole_cursor % len(pf.forbidden_pairs_)]
                hole_cursor += 1
                dims = tuple(sorted((a, b)))
                kappa = 0.0
                # Random direction in the 2D forbidden-hole subspace
                d_sub = sample_vmf_sphere(np.ones(len(dims)), 0.0, rng)
            else:
                s_pick = int(self.k_dims[j_idx % len(self.k_dims)])
                s_pick = min(s_pick, len(active_indices))
                if mode == "vague_cone" and has_cue:
                    m_idx = cone_cursor % len(cue_modes)
                    cone_cursor += 1
                    u_cur = cue_modes[m_idx]
                    dims = self._pick_sparse_dims(s_pick, active_indices, cone_dim_probs_list[m_idx], rng)
                    kappa = float(self.cone_kappas[j_idx % len(self.cone_kappas)])
                    mu_sub = u_cur[list(dims)]
                    if float(np.linalg.norm(mu_sub)) <= 1e-12:
                        d_sub = sample_vmf_sphere(np.ones(len(dims)), 0.0, rng)
                    else:
                        d_sub = sample_vmf_sphere(mu_sub, kappa, rng)
                else:
                    mode = "warp11"
                    dims = self._pick_sparse_dims(s_pick, active_indices, road_p, rng)
                    kappa = 0.0
                    d_sub = sample_vmf_sphere(np.ones(len(dims)), 0.0, rng)

            # Embed sparse unit direction into full std space and enforce anti-sell-out orthogonalization
            d_full = np.zeros(pf.dim_, dtype=np.float64)
            d_full[list(dims)] = d_sub
            d_full = pf.orthogonalize_against_sellout(
                d_full, v_sell, max_sellout_cos=self.max_sellout_cos_init, active_dims=dims,
            )
            dn = float(np.linalg.norm(d_full))
            if dn <= 1e-12:
                continue
            d_full /= dn
            sell_cos_init = float(np.dot(d_full, v_sell))

            # Strictly beyond-horizon radial lower bound R_min = c_clear * max(H_solver, H_prior(z0, d))
            h_prior_d = pf.prior_horizon(z0_raw, d_full)
            h_curr_d = max(h_solver, h_prior_d)
            r_min = max(self.clear_factor * h_curr_d, 0.5)
            r_hi = max(self.r_max, r_min * 1.5)
            radius = sample_beyond_horizon_radius(r_min, r_hi, rng, mode=self.radial_mode)

            # Adaptive Basin-Escape Check + Escalation (R <- 2R if local refiner snaps back inside H_solver)
            esc = 0
            z_landed = pf.from_std(z0_std + radius * d_full, anchor_raw=z0_raw)
            z_ref = self._call_refiner(local_refine_fn, z_landed, dims)
            n_evaluated += 1
            disp_std = pf.to_std(z_ref) - z0_std
            disp_norm = float(np.linalg.norm(disp_std * pf.active_mask_))
            escaped = disp_norm > h_solver

            while (not escaped) and (esc < self.max_escalations) and (radius < r_hi - 1e-9):
                esc += 1
                n_escalations_total += 1
                radius = min(2.0 * radius, r_hi)
                z_landed = pf.from_std(z0_std + radius * d_full, anchor_raw=z0_raw)
                z_ref = self._call_refiner(local_refine_fn, z_landed, dims)
                n_evaluated += 1
                disp_std = pf.to_std(z_ref) - z0_std
                disp_norm = float(np.linalg.norm(disp_std * pf.active_mask_))
                escaped = disp_norm > h_solver

            if escaped:
                n_escaped += 1

            # Evaluate anti-sell-out & coherence on refined landing
            if disp_norm > 1e-12:
                sell_cos_ref = float(np.dot((disp_std * pf.active_mask_) / disp_norm, v_sell))
            else:
                sell_cos_ref = 0.0
            sell_ok = abs(sell_cos_ref) <= self.destructor.max_sellout_cos
            coh_ok = self.destructor.check_coherence(z_ref)

            sc = float(score_fn(z_ref)) if (escaped and sell_ok and coh_ok) else base_score
            delta = sc - base_score

            reject_reason: Optional[str] = None
            if not escaped:
                reject_reason = "snapped_back_inside_horizon"
            elif not sell_ok:
                reject_reason = "sellout_collinear"
            elif not coh_ok:
                reject_reason = "failed_coherence_antifog"

            jumps.append(
                VisionaryJump(
                    jump_id=j_idx,
                    warp_mode=mode,
                    active_dims=dims,
                    kappa=kappa,
                    horizon_min=r_min,
                    radius_std=radius,
                    escalations=esc,
                    sellout_cos_init=sell_cos_init,
                    sellout_cos_refined=sell_cos_ref,
                    escaped_basin=escaped,
                    coherence_ok=coh_ok,
                    sellout_ok=sell_ok,
                    score_bits=sc,
                    delta_bits=delta,
                    z_landed=z_landed,
                    z_refined=z_ref,
                    reject_reason=reject_reason,
                )
            )

        best_jump, ktax, req = self.destructor.select(
            jumps, n_evaluated=max(1, n_evaluated), round_idx=round_idx,
        )
        accepted = best_jump is not None
        z_out = best_jump.z_refined.copy() if accepted and best_jump is not None else z0_raw.copy()
        best_sc = best_jump.score_bits if accepted and best_jump is not None else base_score
        best_delta = best_jump.delta_bits if accepted and best_jump is not None else 0.0

        rec = RevisionRecord(
            step=int(round_idx),
            op=(f"escape_{best_jump.warp_mode}" if accepted and best_jump is not None else "escape_rollback"),
            accepted=accepted,
            delta_mdl_bits=(-best_delta if accepted else 0.0),
            gate_name="kraft_visionary_destructor",
            reason=(
                f"accepted {best_jump.warp_mode} dims={best_jump.active_dims} R={best_jump.radius_std:.2f} "
                f"(+{best_delta:.2f}b > {req:.2f}b Kraft gate)"
                if accepted and best_jump is not None
                else f"no jump beat Kraft gate ({req:.2f}b over {n_evaluated} evals); rolled back"
            ),
            extra={
                "round_idx": int(round_idx),
                "n_evaluated": int(n_evaluated),
                "n_escaped_basin": int(n_escaped),
                "kraft_tax_bits": round(ktax, 4),
            },
        )
        return EscapeReport(
            accepted=accepted,
            z_start=z0_raw.copy(),
            z_result=z_out,
            base_score_bits=base_score,
            best_score_bits=best_sc,
            delta_bits=best_delta,
            kraft_tax_bits=ktax,
            required_gain_bits=req,
            n_evaluated=n_evaluated,
            n_escaped_basin=n_escaped,
            n_escalations=n_escalations_total,
            best_jump=best_jump,
            jumps=jumps,
            revision_record=rec,
        )


class VisionaryDirectionProposer:
    """Thin `san.core.FeatureProposer` adapter exposing beyond-horizon sparse visionary
    directions (vague cone + forbidden-hole + Warp 11) for composition with `san.asa`."""

    def __init__(
        self,
        *,
        k_dims: Sequence[int] = (1, 2, 3),
        n_proposals: int = 8,
        warp11_frac: float = 0.35,
        clear_factor: float = 1.25,
        r_max: float = 6.0,
        vision_mode: str = "expansive",
        keep_k: int = 2,
        sharpen_alpha: float = 1.65,
        macro_dims: Optional[Sequence[int]] = None,
        seed: int = 0,
    ) -> None:
        self.solver = VisionaryEscapeSolver(
            k_dims=k_dims,
            n_jumps=n_proposals,
            warp11_frac=warp11_frac,
            clear_factor=clear_factor,
            r_max=r_max,
            max_escalations=0,
            vision_mode=vision_mode,
            keep_k=keep_k,
            sharpen_alpha=sharpen_alpha,
            macro_dims=macro_dims,
            seed=seed,
        )

    def propose(
        self,
        data: Any,
        residuals: Optional[ResidualPacket] = None,
        current_rules: Sequence[Rule] = (),
    ) -> List[CandidateProposal]:
        Z = np.asarray(data["Z_prior"] if isinstance(data, dict) else data, dtype=np.float64)
        z0 = (
            np.asarray(data["z0"], dtype=np.float64)
            if isinstance(data, dict) and "z0" in data
            else np.mean(Z, axis=0)
        )
        conf_cols = data.get("confounder_cols") if isinstance(data, dict) else None
        rw = None if residuals is None else (
            residuals.values if residuals.values is not None else residuals.sample_weights
        )
        rep = self.solver.escape(
            z0,
            score_fn=lambda _z: 0.0,
            field=Z,
            residual_weights=rw,
            solver_horizon=float(data.get("solver_horizon", 1.0)) if isinstance(data, dict) else 1.0,
            confounder_cols=conf_cols,
        )
        out: List[CandidateProposal] = []
        for jp in rep.jumps:
            rid = f"visionary:{jp.warp_mode}:dims{'_'.join(map(str, jp.active_dims))}:{jp.jump_id}"
            out.append(
                CandidateProposal(
                    op=f"visionary_{jp.warp_mode}",
                    add_rules=[
                        Rule(
                            rule_id=rid,
                            kind=f"visionary_{jp.warp_mode}",
                            description=(
                                f"Beyond-horizon {jp.warp_mode} jump dims={jp.active_dims} "
                                f"R={jp.radius_std:.2f} (sell_cos={jp.sellout_cos_init:+.2f})"
                            ),
                            spec={
                                "active_dims": list(jp.active_dims),
                                "radius_std": float(jp.radius_std),
                                "horizon_min": float(jp.horizon_min),
                                "kappa": float(jp.kappa),
                                "z_landed": jp.z_landed.tolist(),
                            },
                            provenance=Provenance(
                                origin="san.visionary.VisionaryDirectionProposer",
                                op=jp.warp_mode,
                            ),
                        )
                    ],
                    score=float(jp.radius_std),
                    reason=f"beyond-horizon sparse {jp.warp_mode} proposal",
                )
            )
        return out


__all__ = [
    "EscapeReport",
    "VisionaryDestructor",
    "VisionaryDirectionProposer",
    "VisionaryEscapeSolver",
    "VisionaryJump",
    "bessel_ratio_vmf",
    "optimal_vmf_kappa",
    "sample_beyond_horizon_radius",
    "sample_vmf_sphere",
]
