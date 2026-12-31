"""`ReasoningHelperAdviser` — Operational `jutaipal/reasoning_helper` Adviser (`san.advisers.reasoning_helper`).

Turns the paired heuristics + formal checks of `jutaipal/reasoning_helper` (`CHECKLIST.md`,
`REASONING_LAYERS.md`, `FAILURE_MODES.md` F01–F47, and `THEORY_OF_EXPERIMENTAL_SCIENCE.md`)
into an executable, paradigm-neutral `san.advisers.Adviser` (pure stdlib + NumPy).

Key Capabilities:
  1. **2D Maturity Policy (`assess_maturity_policy`):** adapts light defaults for
     `backtrack`, `visionary_on`, `residual_only`, and `deviation_mode` as a function of
     `(stall_streak, residual_headroom)` rather than raw round count alone:
       - Early / progressing (`bootstrap`): visionary OFF, backtracking OFF (no tampering).
       - Developed & stalled WITH residual headroom: backtracking FIRST, then residual-mode
         visionary escape (`deviation_mode="lazy_on_stall"`).
       - Very developed & AT irreducible noise floor (`saturated_noise_floor`): visionary OFF,
         F42 anti-tampering guard active (diagnostic / rollback on degradation).
  2. **Failure-Mode Audits (F03, F06/F24, F11/F17, F12/F32, F31, F33/F34/F41, F42, F43, F45, F46, F47):**
     Inspects session context & questions and emits strictly `validate_advice_safety`-compliant
     declarative `Advice` (`update_strategy`, `propose_feature`, `suggest_observations`,
     `request_diagnostic`, `rollback`) with full failure-mode provenance.
  3. **Optional Local Repo Lookup (`load_reasoning_helper_docs`):** locates an optional
     `jutaipal/reasoning_helper` checkout via env var (`SAN_REASONING_HELPER_PATH` /
     `REASONING_HELPER_PATH`) or sibling directory with ZERO hardcoded user paths, falling back
     cleanly to the embedded operational rule catalog when absent.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from .protocol import (
    Advice,
    AdviceAction,
    AdviserBudget,
    AdviserCapabilities,
    Question,
    validate_advice_safety,
)

# Compact embedded operational catalog of high-leverage `reasoning_helper` failure modes
FAILURE_MODE_CATALOG: Dict[str, Dict[str, str]] = {
    "F03": {
        "layer": "higher",
        "title": "Artifactual feature / matched-noise failure",
        "rule_of_thumb": "Never trust a pattern until you run the exact same pipeline on matched noise and watch it disappear.",
    },
    "F06": {
        "layer": "lower",
        "title": "Incomplete outcome / hypothesis table (missing both/neither/C)",
        "rule_of_thumb": "What you didn't write down can still be true — whenever it sounds like A or B, check both, neither, and a hidden C.",
    },
    "F11": {
        "layer": "higher",
        "title": "Unaccounted adaptive search multiplicity (garden of forking paths)",
        "rule_of_thumb": "Count every path you looked down; adjust for K_eff or validate on untouched splits.",
    },
    "F12": {
        "layer": "lower",
        "title": "Invisible graveyard / survivor-only reporting",
        "rule_of_thumb": "Never judge a search by its survivors alone; keep rejected/deferred candidates auditable.",
    },
    "F17": {
        "layer": "higher",
        "title": "Split / validation leakage",
        "rule_of_thumb": "Assume a broken shuffle or leaky split will grade its own memory.",
    },
    "F31": {
        "layer": "higher",
        "title": "Correlated reviewer / adviser errors (echo chamber)",
        "rule_of_thumb": "Two agents trained on the same priors agreeing with each other is an echo, not independent proof.",
    },
    "F33": {
        "layer": "lower",
        "title": "Ambient-dimension confusion (ignoring compressibility k < X)",
        "rule_of_thumb": "Count generator bits, not ambient knobs.",
    },
    "F34": {
        "layer": "lower",
        "title": "OFAT interaction blindness",
        "rule_of_thumb": "Moving one knob at a time is blind to interactions.",
    },
    "F41": {
        "layer": "lower",
        "title": "Suboptimal narrow concept wedge (wide -> think -> wide dominates)",
        "rule_of_thumb": "On a compressible system when cycles matter, run wide balanced screens — never crawl through narrow wedges.",
    },
    "F42": {
        "layer": "higher",
        "title": "Unaudited alarm / Deming tampering on a validated system",
        "rule_of_thumb": "Audit the whole process before patching a working system; require a higher bar to modify a validated model.",
    },
    "F43": {
        "layer": "escalation",
        "title": "Misclassified wall (Information vs. Structural vs. Reasoning wall)",
        "rule_of_thumb": "Prepare the terrain for stronger models; never wait on future models for missing data, and don't build fragile crutches.",
    },
    "F44": {
        "layer": "higher",
        "title": "Finite-regime / heavy-tail mismatch (Gaussian L2 assumptions broken by heavy tails)",
        "rule_of_thumb": "Match theory and loss to the actual finite heavy-tail regime — damp extreme excursions and use Student-t/Huber gates when tails exceed Gaussian bounds.",
    },
    "F45": {
        "layer": "higher",
        "title": "1D scalar metric blindness (single R^2 / AUC hiding tail & rare failures)",
        "rule_of_thumb": "Every scalar summary crushes high-D reality into 1D — inspect the orthogonal metric vector.",
    },
    "F46": {
        "layer": "higher",
        "title": "Unremoved background hypersphere before nonlinear transforms",
        "rule_of_thumb": "Subtract the calibrated background noise shell in raw space before nonlinear transforms.",
    },
    "F47": {
        "layer": "lower",
        "title": "Wasted feedback channel bandwidth (saturated p~0 or p~1 tests)",
        "rule_of_thumb": "Calibrate queries toward ~50/50 maximum Shannon entropy to maximize bits/query.",
    },
}


def load_reasoning_helper_docs(
    path: Optional[str] = None,
    *,
    allow_sibling_checkout: bool = True,
) -> Dict[str, str]:
    """Optionally locate and load markdown docs from a local `jutaipal/reasoning_helper` checkout.

    Uses ZERO hardcoded machine/user paths: checks explicit `path`, env vars
    (`SAN_REASONING_HELPER_PATH` / `REASONING_HELPER_PATH`), then optional relative sibling
    checkout (`../reasoning_helper`). Returns `{}` cleanly if unavailable.
    """
    candidates: List[Path] = []
    if path:
        candidates.append(Path(path))
    for key in ("SAN_REASONING_HELPER_PATH", "REASONING_HELPER_PATH"):
        val = os.environ.get(key)
        if val:
            candidates.append(Path(val))
    if allow_sibling_checkout:
        repo_root = Path(__file__).resolve().parents[2]
        candidates.append(repo_root.parent / "reasoning_helper")

    for cand in candidates:
        if cand.is_dir() and (cand / "CHECKLIST.md").is_file():
            out: Dict[str, str] = {}
            for fname in ("CHECKLIST.md", "REASONING_LAYERS.md", "THEORY_OF_EXPERIMENTAL_SCIENCE.md"):
                fp = cand / fname
                if fp.is_file():
                    try:
                        out[fname] = fp.read_text(encoding="utf-8")
                    except OSError:
                        pass
            if out:
                return out
    return {}


@dataclass(frozen=True)
class MaturityPolicy:
    """2D maturity-aware recommendation derived from `(stall_streak, residual_headroom)`.

    Keeps defaults light during bootstrap and near the noise floor, activating backtracking
    first and residual-layer visionary escape only when developed AND stalled with headroom.
    """

    phase: str                  # "bootstrap" | "developed_progressing" | "developed_stalled_with_headroom" | "saturated_noise_floor"
    backtrack_recommended: bool
    visionary_recommended: bool
    residual_only_visionary: bool
    deviation_mode: str         # "lazy_on_stall" | "audit" | "off"
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "phase": self.phase,
            "backtrack_recommended": self.backtrack_recommended,
            "visionary_recommended": self.visionary_recommended,
            "residual_only_visionary": self.residual_only_visionary,
            "deviation_mode": self.deviation_mode,
            "reason": self.reason,
        }


def assess_maturity_policy(
    *,
    stall_streak: int = 0,
    val_r2: Optional[float] = None,
    noise_floor_r2_ceiling: float = 0.96,
    residual_headroom_bits: Optional[float] = None,
    min_headroom_bits: float = 2.0,
    n_active: int = 0,
    adviser_slop_rate: float = 0.0,
) -> MaturityPolicy:
    """Compute the light 2D maturity policy for backtracking, visionary escape, and advice deviation."""
    stall = max(0, int(stall_streak))

    # Determine whether meaningful explainable headroom remains above the irreducible noise floor
    if residual_headroom_bits is not None:
        has_headroom = float(residual_headroom_bits) >= float(min_headroom_bits)
    elif val_r2 is not None:
        has_headroom = float(val_r2) < float(noise_floor_r2_ceiling)
    else:
        has_headroom = True

    is_developed = (int(n_active) >= 2) or (val_r2 is not None and float(val_r2) >= 0.45)

    # Phase 3: Very developed & saturated at the irreducible noise floor -> F42 anti-tampering!
    if is_developed and not has_headroom:
        return MaturityPolicy(
            phase="saturated_noise_floor",
            backtrack_recommended=False,
            visionary_recommended=False,
            residual_only_visionary=True,
            deviation_mode="lazy_on_stall",
            reason="Model is at/near the irreducible noise floor; disable exploratory jumps to prevent F42 tampering.",
        )

    # Phase 1: Progressing cleanly (not stalled) -> keep defaults light, zero interference!
    if stall == 0:
        return MaturityPolicy(
            phase=("developed_progressing" if is_developed else "bootstrap"),
            backtrack_recommended=False,
            visionary_recommended=False,
            residual_only_visionary=is_developed,
            deviation_mode=("audit" if float(adviser_slop_rate) >= 0.50 else "lazy_on_stall"),
            reason="Primary search is progressing; keep backtracking and visionary escape dormant.",
        )

    # Phase 2: Stalled WITH genuine residual headroom -> Backtrack first, then Visionary escape!
    return MaturityPolicy(
        phase=("developed_stalled_with_headroom" if is_developed else "bootstrap"),
        backtrack_recommended=bool(is_developed and stall >= 1),
        visionary_recommended=bool(stall >= 2 or (not is_developed and stall >= 1)),
        residual_only_visionary=is_developed,
        deviation_mode=("audit" if (float(adviser_slop_rate) >= 0.40 or stall >= 2) else "lazy_on_stall"),
        reason=(
            "Developed model stalled with residual headroom: try cheap backtracking first, then "
            "residual-layer beyond-horizon visionary escape."
            if is_developed
            else "Early stall with unexplained headroom: widen search order / allow beyond-horizon escape."
        ),
    )


def detect_heavy_tails(
    values: Any,
    *,
    max_z_threshold: float = 5.5,
    kurtosis_threshold: float = 6.0,
    q99_mad_threshold: float = 6.0,
) -> Dict[str, Any]:
    """Detect heavy-tailed covariates, pillar predictions, or residuals (pure NumPy).

    Flags `heavy_tail=True` if ANY non-degenerate column/array exhibits:
      - `max(|z_rob|) > max_z_threshold` (e.g. AlphaFold pLDDT `Z = -10.74`), OR
      - `excess_kurtosis > kurtosis_threshold`, OR
      - `q99(|x - med|) / (1.4826 * MAD) > q99_mad_threshold`.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 12:
        return {"heavy_tail": False, "max_abs_z_rob": 0.0, "max_excess_kurtosis": 0.0, "max_q99_mad": 0.0}
    mat = arr.reshape(-1, 1) if arr.ndim == 1 else arr.reshape(arr.shape[0], -1)
    max_z = 0.0
    max_kurt = 0.0
    max_q99_mad = 0.0
    for j in range(mat.shape[1]):
        col = mat[:, j]
        col = col[np.isfinite(col)]
        if len(col) < 12:
            continue
        med = float(np.median(col))
        abs_dev = np.abs(col - med)
        mad_sd = 1.4826 * float(np.median(abs_dev))
        sd = float(np.std(col))
        scale = mad_sd if mad_sd > 1e-8 else sd
        if scale <= 1e-8:
            continue
        z_rob = abs_dev / scale
        mz = float(np.max(z_rob))
        q99_m = float(np.quantile(z_rob, 0.99))
        zc = (col - float(np.mean(col))) / max(sd, 1e-8)
        kurt = float(np.mean(zc ** 4)) - 3.0
        if mz > max_z:
            max_z = mz
        if kurt > max_kurt:
            max_kurt = kurt
        if q99_m > max_q99_mad:
            max_q99_mad = q99_m

    heavy = bool((max_z > float(max_z_threshold)) or (max_kurt > float(kurtosis_threshold)) or (max_q99_mad > float(q99_mad_threshold)))
    return {
        "heavy_tail": heavy,
        "max_abs_z_rob": round(max_z, 3),
        "max_excess_kurtosis": round(max_kurt, 3),
        "max_q99_mad": round(max_q99_mad, 3),
    }


def _mp_median_beta(beta: float) -> float:
    """Numerical median of the standard Marchenko-Pastur law for aspect ratio beta in (0, 1]."""
    b = float(np.clip(beta, 1e-4, 1.0))
    lam_minus = (1.0 - math.sqrt(b)) ** 2
    lam_plus = (1.0 + math.sqrt(b)) ** 2
    grid = np.linspace(lam_minus + 1e-9, lam_plus - 1e-9, 1024)
    pdf = np.sqrt(np.maximum((lam_plus - grid) * (grid - lam_minus), 0.0)) / (2.0 * math.pi * b * grid)
    cdf = np.cumsum(pdf)
    cdf /= max(float(cdf[-1]), 1e-12)
    idx = int(np.searchsorted(cdf, 0.5))
    return float(grid[min(idx, len(grid) - 1)])


def detect_background_hypersphere(
    X: Any,
    *,
    min_ambient_dim: int = 16,
    min_samples: int = 24,
    bg_energy_ratio_threshold: float = 1.5,
    compressibility_ratio_threshold: float = 0.35,
) -> Dict[str, Any]:
    """Operational F46 + F33 detector: calibrates the raw-space isotropic background noise
    hypersphere via the Gavish-Donoho / Marchenko-Pastur bulk edge (pure NumPy, zero torch).

    Stays strictly silent on clean low-dimensional inputs (`d < min_ambient_dim`), tiny sample
    sizes (`N < min_samples`), or pure-noise matrices (`est_rank == 0`, preventing F03 false
    triggers). Flags:
      - `f33_triggered`: true effective rank `0 < r_eff <= 0.35 * d` (compressible ambient space),
      - `f46_triggered`: `r_eff >= 1` AND raw background shell energy `d * sigma_hat^2` exceeds
        `bg_energy_ratio_threshold * signal_energy` (raw shell will saturate nonlinear transforms
        unless subtracted in raw space BEFORE nonlinearities!).
    """
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        return {"f46_triggered": False, "f33_triggered": False, "est_rank": 0, "ambient_dim": 0}
    N, d = arr.shape
    if d < int(min_ambient_dim) or N < int(min_samples):
        return {"f46_triggered": False, "f33_triggered": False, "est_rank": 0, "ambient_dim": int(d)}
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    Xc = arr - np.mean(arr, axis=0, keepdims=True)
    # Fast SVD (only singular values needed for detection)
    sv = np.linalg.svd(Xc, compute_uv=False)
    m, n = min(N, d), max(N, d)
    beta = m / float(n)
    mp_med = _mp_median_beta(beta)
    sv_med = float(np.median(sv))
    if sv_med <= 1e-12:
        return {"f46_triggered": False, "f33_triggered": False, "est_rank": 0, "ambient_dim": int(d)}

    sigma_hat = sv_med / max(math.sqrt(n * mp_med), 1e-9)
    mp_edge = sigma_hat * (math.sqrt(N) + math.sqrt(d))
    tw_margin = 1.0 + 0.65 * (m ** (-1.0 / 3.0))
    tau_bulk = mp_edge * tw_margin

    est_rank = int(np.sum(sv > tau_bulk))
    if est_rank == 0:
        return {
            "f46_triggered": False,
            "f33_triggered": False,
            "pure_noise_bulk": True,
            "est_rank": 0,
            "ambient_dim": int(d),
            "sigma_hat": round(float(sigma_hat), 6),
            "tau_bulk": round(float(tau_bulk), 6),
            "bg_shell_energy": round(float(d * sigma_hat * sigma_hat), 6),
            "signal_energy": 0.0,
            "bg_energy_ratio": 0.0,
        }

    # Per-sample signal energy (spiked singular values minus background shell energy)
    sig_sq_sum = sum(max(float(sv[i] ** 2) - (N + d) * (sigma_hat ** 2), 0.0) for i in range(est_rank))
    signal_energy = sig_sq_sum / float(N)
    bg_shell_energy = float(d * (sigma_hat ** 2))
    bg_energy_ratio = bg_shell_energy / max(signal_energy, 1e-9)

    f33_trig = bool((est_rank > 0) and (est_rank <= float(compressibility_ratio_threshold) * d))
    f46_trig = bool((est_rank > 0) and (bg_energy_ratio >= float(bg_energy_ratio_threshold)))
    return {
        "f46_triggered": f46_trig,
        "f33_triggered": f33_trig,
        "pure_noise_bulk": False,
        "est_rank": est_rank,
        "ambient_dim": int(d),
        "sigma_hat": round(float(sigma_hat), 6),
        "tau_bulk": round(float(tau_bulk), 6),
        "bg_shell_energy": round(bg_shell_energy, 6),
        "signal_energy": round(signal_energy, 6),
        "bg_energy_ratio": round(bg_energy_ratio, 4),
    }


def detect_localized_rare_pocket(
    X: Any,
    residuals: Any,
    *,
    mad_z_threshold: float = 4.0,
    min_cat_count: int = 12,
    min_cat_frac: float = 0.02,
    max_cat_frac: float = 0.35,
    min_enrichment_score: float = 0.25,
    max_dims_screen: int = 16,
) -> Dict[str, Any]:
    """Operational F06 + F45 detector: checks whether catastrophic residuals (`|r| > 4*sigma_MAD`)
    concentrate spatially inside a localized 2D hypersphere pocket `B_rare` (indicating a hidden
    piecewise Mechanism C rather than uniform noise). Fast O(N) early exit when residuals are clean.
    """
    r = np.asarray(residuals, dtype=np.float64).ravel()
    X_arr = np.atleast_2d(np.asarray(X, dtype=np.float64))
    if X_arr.ndim != 2 or X_arr.shape[0] != len(r) or len(r) < 50 or X_arr.shape[1] < 2:
        return {"f06_rare_pocket": False, "cat_fraction": 0.0}

    med = float(np.median(r))
    mad = 1.4826 * float(np.median(np.abs(r - med))) + 1e-9
    cat_mask = np.abs(r - med) > float(mad_z_threshold) * mad
    n_cat = int(np.sum(cat_mask))
    cat_frac = float(n_cat) / float(len(r))
    if n_cat < int(min_cat_count) or cat_frac < float(min_cat_frac) or cat_frac > float(max_cat_frac):
        return {"f06_rare_pocket": False, "cat_fraction": round(cat_frac, 4), "n_cat": n_cat}

    # Screen up to `max_dims_screen` highest-variance coordinates for localized 2D ball enrichment
    d = X_arr.shape[1]
    if d > int(max_dims_screen):
        cols = np.argsort(np.var(X_arr, axis=0))[-int(max_dims_screen):]
    else:
        cols = np.arange(d)

    best_score = -1.0
    best_pair: Optional[Tuple[int, int]] = None
    best_center: Optional[List[float]] = None
    best_radius = 0.0
    best_prec = 0.0

    for idx_a in range(len(cols)):
        a = int(cols[idx_a])
        for idx_b in range(idx_a + 1, len(cols)):
            b = int(cols[idx_b])
            pts = X_arr[:, [a, b]]
            pts_cat = pts[cat_mask]
            c_hat = np.median(pts_cat, axis=0)
            d_cat = np.linalg.norm(pts_cat - c_hat[None, :], axis=1)
            r_hat = float(np.percentile(d_cat, 90)) + 1e-6
            in_ball = np.linalg.norm(pts - c_hat[None, :], axis=1) <= r_hat
            n_in = int(np.sum(in_ball))
            if n_in < min_cat_count:
                continue
            tp = int(np.sum(cat_mask & in_ball))
            prec = float(tp) / float(n_in)
            rec = float(tp) / float(n_cat)
            score = prec * rec
            if score > best_score:
                best_score = score
                best_pair = (a, b)
                best_center = [round(float(c_hat[0]), 5), round(float(c_hat[1]), 5)]
                best_radius = float(r_hat)
                best_prec = prec

    triggered = bool(
        best_pair is not None
        and best_score >= float(min_enrichment_score)
        and best_prec >= max(0.35, 2.5 * cat_frac)
    )
    return {
        "f06_rare_pocket": triggered,
        "loc_pair": list(best_pair) if best_pair is not None else None,
        "center": best_center,
        "radius": round(best_radius, 5),
        "cat_fraction": round(cat_frac, 4),
        "n_cat": n_cat,
        "precision": round(best_prec, 4),
        "enrichment_score": round(max(best_score, 0.0), 4),
    }


@dataclass
class ReasoningAudit:
    """Structured diagnostic audit produced by `ReasoningHelperAdviser.audit_context(...)`."""

    layer_priority: str                # "lower_avoid_fn" | "higher_avoid_fp"
    maturity_policy: MaturityPolicy
    f43_wall_class: str                # "none" | "structural_wall" | "information_wall" | "reasoning_wall_or_noise_floor"
    triggered_failure_modes: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    graveyard_summary: Dict[str, int] = field(default_factory=dict)
    heavy_tail_diagnostics: Dict[str, Any] = field(default_factory=dict)
    f46_diagnostics: Dict[str, Any] = field(default_factory=dict)
    f06_pocket_diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layer_priority": self.layer_priority,
            "maturity_policy": self.maturity_policy.to_dict(),
            "f43_wall_class": self.f43_wall_class,
            "triggered_failure_modes": list(self.triggered_failure_modes),
            "notes": list(self.notes),
            "graveyard_summary": dict(self.graveyard_summary),
            "heavy_tail_diagnostics": dict(self.heavy_tail_diagnostics),
            "f46_diagnostics": dict(self.f46_diagnostics),
            "f06_pocket_diagnostics": dict(self.f06_pocket_diagnostics),
        }


class ReasoningHelperAdviser:
    """Operational `jutaipal/reasoning_helper` Adviser implementing `san.advisers.Adviser`.

    Applies dual-layer scientific discipline (`REASONING_LAYERS.md`), optimal active learning
    (`THEORY_OF_EXPERIMENTAL_SCIENCE.md`), and failure-mode checks (F03, F06, F11, F12, F17,
    F31, F33, F34, F41, F42, F43, F45, F46, F47) to emit safe declarative `Advice` for any
    `SANSession` or discovery loop.

    Light default: returns `None` (spending 0 calls) when the session is healthy, progressing,
    and triggers no failure-mode flags — only intervening when a concrete failure mode or
    discovery barrier fires.
    """

    def __init__(
        self,
        *,
        name: str = "reasoning_helper_adviser",
        noise_floor_r2_ceiling: float = 0.96,
        min_headroom_bits: float = 2.0,
        screen_confirm_gap_alert_bits: float = 4.0,
        max_active_queries: int = 4,
        only_on_trigger: bool = True,
        docs_path: Optional[str] = None,
    ) -> None:
        self.name = str(name)
        self.kind = "custom"
        self.noise_floor_r2_ceiling = float(noise_floor_r2_ceiling)
        self.min_headroom_bits = float(min_headroom_bits)
        self.screen_confirm_gap_alert_bits = float(screen_confirm_gap_alert_bits)
        self.max_active_queries = max(1, int(max_active_queries))
        self.only_on_trigger = bool(only_on_trigger)
        self.docs_path = docs_path
        self.capabilities = AdviserCapabilities(
            categories=(
                "adjust_strategy",
                "invent_representation",
                "request_evidence",
                "pause_or_rollback",
            ),
            supports_ask_tell=False,
            is_asynchronous=False,
            uses_external_api=False,
        )

    def audit_context(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question] = (),
    ) -> ReasoningAudit:
        """Run all quantitative `reasoning_helper` checks on `context` & `questions`."""
        stall = int(context.get("stall_streak", 0))
        active_ids = list(context.get("active_feature_ids", []))
        rejected_ids = list(context.get("rejected_feature_ids", []))
        deferred_ids = list(context.get("deferred_feature_ids", []))
        strategy = dict(context.get("strategy", {}))
        val_r2 = context.get("val_r2")
        if val_r2 is None and isinstance(context.get("metrics"), dict):
            val_r2 = context["metrics"].get("val_r2")
        headroom_bits = context.get("residual_headroom_bits")
        slop_rate = float(context.get("adviser_slop_rate", 0.0))

        policy = assess_maturity_policy(
            stall_streak=stall,
            val_r2=(None if val_r2 is None else float(val_r2)),
            noise_floor_r2_ceiling=self.noise_floor_r2_ceiling,
            residual_headroom_bits=(None if headroom_bits is None else float(headroom_bits)),
            min_headroom_bits=self.min_headroom_bits,
            n_active=len(active_ids),
            adviser_slop_rate=slop_rate,
        )

        triggered: List[str] = []
        notes: List[str] = []

        def _flag(code: str, msg: str) -> None:
            if code not in triggered:
                triggered.append(code)
            notes.append(f"[{code}] {msg}")

        # 1. F42: Anti-tampering when saturated at noise floor or validation degraded after an edit
        last_val_delta = context.get("last_val_delta_bits")
        if policy.phase == "saturated_noise_floor" and stall >= 1:
            _flag("F42", "Model is at the noise floor; avoid exploratory tampering and verify on locked test/null.")
        if last_val_delta is not None and float(last_val_delta) < -1.0:
            _flag("F42", f"Last modification degraded validation by {float(last_val_delta):.2f}b; consider rollback to last validated checkpoint.")

        # 2. F11 / F17 / F03: Screen-vs-confirm overfitting gap (adaptive search leakage / multiplicity)
        sc_gap = context.get("screen_confirm_gap_bits")
        if sc_gap is not None and float(sc_gap) > self.screen_confirm_gap_alert_bits:
            _flag("F11", f"val_screen vs val_confirm gap={float(sc_gap):.2f}b indicates adaptive search optimism; tighten Kraft gate.")
            _flag("F03", "Run matched-noise / permuted-label control through the identical pipeline.")

        # 3. F45: 1D scalar metric blindness (good aggregate R^2 hiding catastrophic/rare failures)
        cat_rate = context.get("catastrophic_rate")
        rare_r2 = context.get("rare_stratum_r2")
        if val_r2 is not None and float(val_r2) >= 0.70:
            if (cat_rate is not None and float(cat_rate) > 0.05) or (rare_r2 is not None and float(rare_r2) < 0.30):
                _flag("F45", "High aggregate R^2 masks tail/rare-stratum failures; inspect full F45 orthogonal metric vector.")

        # 4. F31: Correlated adviser / echo-chamber check
        if bool(context.get("adviser_agreement_high", False)) or slop_rate >= 0.40:
            _flag("F31", f"Elevated adviser echo/slop risk (slop_rate={slop_rate:.2f}); apply AdviceDeviationAdviser / independent test.")

        # 5. F33 / F34 / F41: Narrow OFAT wedge while stalled with headroom
        cur_order = int(strategy.get("interaction_order", 1))
        if stall >= 1 and policy.phase != "saturated_noise_floor" and cur_order <= 1:
            _flag("F34", "Stalled at interaction_order=1 (OFAT wedge is blind to interactions); widen to factorial/pairwise screening.")
            _flag("F41", "Optimal active learning: replace narrow 1D wedge with wider balanced exploration.")

        # 6. F06: Missing quadrants ("both / neither / contrast") when correlated pairs exist
        corr_pairs = context.get("correlated_pairs", [])
        if stall >= 1 and corr_pairs and policy.phase != "saturated_noise_floor":
            _flag("F06", "Correlated pairs present under stall; probe missing contrast/parity quadrants (corr_diff / xor2).")

        # 7. F47: Channel width & ~50/50 maximum-entropy active query selection
        pool_probs = context.get("pool_probs")
        pool_unc = context.get("pool_uncertainties")
        if pool_probs is not None or pool_unc is not None:
            _flag("F47", "Active query pool available; select maximum-entropy (~50/50) observations rather than saturated tests.")

        # 7b. F44 Heavy-tail / outlier regime detection -> auto-recommend heavy-tail hardening!
        already_robust = bool(
            str(strategy.get("robust_loss", "")).lower() == "student_t"
            or strategy.get("tail_damp_mad") is not None
        )
        ht_diag: Dict[str, Any] = {"heavy_tail": False}
        if not already_robust:
            for key in ("X_train", "prior_cloud", "residuals", "pillar_preds"):
                if context.get(key) is not None:
                    d_ht = detect_heavy_tails(context[key])
                    if d_ht["heavy_tail"]:
                        ht_diag = {**d_ht, "source": key}
                        break
            if not ht_diag["heavy_tail"]:
                mz_ctx = float(context.get("max_abs_z", 0.0) or 0.0)
                kt_ctx = float(context.get("excess_kurtosis", 0.0) or 0.0)
                qm_ctx = float(context.get("q99_to_mad_ratio", 0.0) or 0.0)
                if mz_ctx > 5.5 or kt_ctx > 6.0 or qm_ctx > 6.0:
                    ht_diag = {
                        "heavy_tail": True,
                        "source": "context_stats",
                        "max_abs_z_rob": mz_ctx,
                        "max_excess_kurtosis": kt_ctx,
                        "max_q99_mad": qm_ctx,
                    }
        if ht_diag.get("heavy_tail"):
            _flag(
                "F44",
                f"Heavy-tail regime detected in {ht_diag.get('source', 'data')} "
                f"(max|z|={ht_diag.get('max_abs_z_rob', 0):.1f}, kurt={ht_diag.get('max_excess_kurtosis', 0):.1f}); "
                "adopt heavy-tail hardening (tail_damp_mad=4.0, robust_delta=1.5, robust_rank=True, student_t_nu=5.0, max_q99_degradation=0.10).",
            )

        # 7c. F46 / F33 Raw-space background hypersphere & ambient compressibility audit
        f46_diag: Dict[str, Any] = {}
        X_raw_ctx = context.get("X_train")
        if X_raw_ctx is None:
            X_raw_ctx = context.get("X_raw")
        if X_raw_ctx is not None:
            f46_diag = detect_background_hypersphere(X_raw_ctx)
            if f46_diag.get("f33_triggered"):
                _flag(
                    "F33",
                    f"Ambient-dimension compressibility detected: est_rank={f46_diag['est_rank']} << d={f46_diag['ambient_dim']}; "
                    "count generator bits rather than ambient knobs.",
                )
            if f46_diag.get("f46_triggered"):
                _flag(
                    "F46",
                    f"Dominant raw background hypersphere detected (bg_energy_ratio={f46_diag['bg_energy_ratio']:.2f}, "
                    f"d={f46_diag['ambient_dim']}, est_rank={f46_diag['est_rank']}, sigma_hat={f46_diag['sigma_hat']:.3f}); "
                    "subtract calibrated background shell in raw space BEFORE nonlinear transforms.",
                )

        # 7d. F06 + F45 Localized rare-pocket residual check (carvable hidden Mechanism C)
        f06_pocket_diag: Dict[str, Any] = {}
        res_ctx = context.get("residuals")
        if X_raw_ctx is not None and res_ctx is not None:
            f06_pocket_diag = detect_localized_rare_pocket(X_raw_ctx, res_ctx)
            if f06_pocket_diag.get("f06_rare_pocket"):
                _flag(
                    "F45",
                    f"Catastrophic residual tail ({f06_pocket_diag['cat_fraction']*100:.1f}%) concentrates spatially; "
                    "inspect F45 orthogonal tail metrics.",
                )
                _flag(
                    "F06",
                    f"Localized rare-regime pocket detected in dims {f06_pocket_diag['loc_pair']} "
                    f"(enrichment={f06_pocket_diag['enrichment_score']:.2f}); carve piecewise pocket B_rare for hidden Mechanism C.",
                )

        # 8. F12: Graveyard visibility summary
        graveyard = {
            "n_active": len(active_ids),
            "n_rejected": len(rejected_ids),
            "n_deferred": len(deferred_ids),
        }

        # 9. F43: Classify the blocker wall when stalled
        has_residual_cands = any(
            bool(q.diagnostics.get("top_residual_pairs")) or bool(q.diagnostics.get("top_residual_triples"))
            for q in questions
        )
        if stall == 0:
            wall_class = "none"
        elif policy.phase == "saturated_noise_floor":
            wall_class = "reasoning_wall_or_noise_floor"
        elif (pool_probs is not None or pool_unc is not None) and not has_residual_cands and not corr_pairs:
            wall_class = "information_wall"
            _flag("F43", "Classified as Information Wall: acquire wide high-entropy observations now rather than fitting brittle crutches.")
        elif has_residual_cands or corr_pairs or cur_order <= 1:
            wall_class = "structural_wall"
            _flag("F43", "Classified as Structural Wall: widen interaction/contrast representation or backtrack shortcuts now.")
        else:
            wall_class = "reasoning_wall_or_noise_floor"
            _flag("F43", "Persistent stall with no local cues: trigger beyond-horizon visionary escape or defer cleanly with locked scoreboard.")

        layer_priority = (
            "higher_avoid_fp"
            if (policy.phase == "saturated_noise_floor" or any(c in triggered for c in ("F42", "F11", "F03", "F44", "F45", "F46", "F31")))
            else "lower_avoid_fn"
        )

        return ReasoningAudit(
            layer_priority=layer_priority,
            maturity_policy=policy,
            f43_wall_class=wall_class,
            triggered_failure_modes=triggered,
            notes=notes,
            graveyard_summary=graveyard,
            heavy_tail_diagnostics=ht_diag,
            f46_diagnostics=f46_diag,
            f06_pocket_diagnostics=f06_pocket_diag,
        )

    def _select_f47_max_entropy_indices(self, context: Dict[str, Any]) -> List[int]:
        """F47: Pick pool indices maximizing binary Shannon entropy H(p) (~50/50) or top uncertainty."""
        pool_probs = context.get("pool_probs")
        if pool_probs is not None:
            p = np.clip(np.asarray(pool_probs, dtype=np.float64).ravel(), 1e-6, 1.0 - 1e-6)
            if len(p) == 0:
                return []
            ent = -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))
            order = np.argsort(-ent)[: self.max_active_queries]
            # Reject saturated queries with < 0.25 bits of entropy (~p < 0.04 or p > 0.96)
            return [int(i) for i in order if float(ent[i]) >= 0.25]
        pool_unc = context.get("pool_uncertainties")
        if pool_unc is not None:
            u = np.asarray(pool_unc, dtype=np.float64).ravel()
            if len(u) == 0:
                return []
            order = np.argsort(-u)[: self.max_active_queries]
            return [int(i) for i in order if float(u[i]) > 0.0]
        return []

    def advise(
        self,
        context: Dict[str, Any],
        questions: Sequence[Question],
        budget: AdviserBudget,
    ) -> Optional[Advice]:
        """Inspect `context` & `questions` through `reasoning_helper` and emit safe declarative `Advice`."""
        ok, _ = budget.can_spend(calls=1)
        if not ok:
            return None
        t0 = time.perf_counter()

        audit = self.audit_context(context, questions)
        if self.only_on_trigger and not audit.triggered_failure_modes:
            # Light default: zero interference and zero call spend when everything is healthy!
            return None

        actions: List[AdviceAction] = []
        category = "request_evidence"
        n_features = context.get("n_features")
        d = int(n_features) if n_features is not None else None
        strategy = dict(context.get("strategy", {}))
        active_ids: Set[str] = set(context.get("active_feature_ids", []))
        rejected_ids: Set[str] = set(context.get("rejected_feature_ids", []))

        # Priority 1 — F42 rollback if a recent edit degraded a validated checkpoint
        last_val_delta = context.get("last_val_delta_bits")
        last_ckpt = context.get("last_validated_checkpoint_id")
        if "F42" in audit.triggered_failure_modes and last_val_delta is not None and float(last_val_delta) < -1.0 and last_ckpt:
            category = "pause_or_rollback"
            actions.append(
                AdviceAction(
                    action_type="rollback",
                    params={"checkpoint_id": str(last_ckpt)},
                    description="F42 anti-tampering rollback after validation degradation.",
                )
            )

        # Priority 2 — F42 saturated noise floor or F11/F03/F45 verification diagnostic
        if not actions and any(c in audit.triggered_failure_modes for c in ("F42", "F11", "F03", "F45")):
            diag_checks = []
            if "F42" in audit.triggered_failure_modes:
                diag_checks.append("locked_test_and_noise_floor_audit")
            if "F11" in audit.triggered_failure_modes or "F03" in audit.triggered_failure_modes:
                diag_checks.append("matched_null_pipeline_control")
                actions.append(
                    AdviceAction(
                        action_type="update_strategy",
                        params={"gate_mode": "kraft"},
                        description="F11/F03: enforce strict Kraft confirmation gate.",
                    )
                )
            if "F45" in audit.triggered_failure_modes:
                diag_checks.append("f45_orthogonal_metric_vector_and_rare_strata")
            actions.append(
                AdviceAction(
                    action_type="request_diagnostic",
                    params={"checks": diag_checks, "failure_modes": list(audit.triggered_failure_modes)},
                    description=f"Higher-layer reasoning_helper audit: {', '.join(diag_checks)}",
                )
            )
            category = "request_evidence"

        # Priority 2b — F44 Heavy-tail auto-hardening strategy recommendation (covers BOTH H-ASA & SANSession!)
        if "F44" in audit.triggered_failure_modes:
            ht_params: Dict[str, Any] = {
                "robust_loss": "student_t",
                "robust_df": 5.0,
                "tail_damp_mad": 4.0,
                "robust_delta": 1.5,
                "robust_rank": True,
                "student_t_nu": 5.0,
                "max_q99_degradation": 0.10,
            }
            actions.append(
                AdviceAction(
                    action_type="update_strategy",
                    params=ht_params,
                    description="F44: heavy-tail regime detected -> enable asinh tail damping, Huber-IRLS, winsorized-rank decoys, Student-t MDL, and q99 veto.",
                )
            )
            if category == "request_evidence" and len(actions) == 1:
                category = "adjust_strategy"

        # Priority 2c — F46 Raw-space background hypersphere subtraction BEFORE nonlinear transforms
        if "F46" in audit.triggered_failure_modes and audit.f46_diagnostics.get("f46_triggered"):
            actions.append(
                AdviceAction(
                    action_type="update_strategy",
                    params={
                        "f46_raw_shell_subtract": True,
                        "f46_est_rank": int(audit.f46_diagnostics["est_rank"]),
                        "f46_sigma_hat": float(audit.f46_diagnostics["sigma_hat"]),
                    },
                    description=(
                        f"F46: subtract calibrated Marchenko-Pastur background hypersphere in raw space "
                        f"(rank={audit.f46_diagnostics['est_rank']}, d={audit.f46_diagnostics['ambient_dim']}) before nonlinear transforms."
                    ),
                )
            )
            if category == "request_evidence" and len(actions) == 1:
                category = "adjust_strategy"

        # Priority 2d — F06 Localized rare-pocket carving for hidden piecewise Mechanism C
        if "F06" in audit.triggered_failure_modes and audit.f06_pocket_diagnostics.get("f06_rare_pocket"):
            actions.append(
                AdviceAction(
                    action_type="update_strategy",
                    params={
                        "f06_rare_pocket_carve": True,
                        "f06_loc_pair": list(audit.f06_pocket_diagnostics["loc_pair"]),
                        "f06_radius": float(audit.f06_pocket_diagnostics["radius"]),
                    },
                    description=(
                        f"F06/F45: localized catastrophic pocket in dims {audit.f06_pocket_diagnostics['loc_pair']}; "
                        "dispatch F06CarvedPocketSpecialist for piecewise interaction discovery."
                    ),
                )
            )
            if category == "request_evidence" and len(actions) == 1:
                category = "adjust_strategy"

        # Priority 3 — F47 Information Wall / maximum-entropy ~50/50 active queries
        if "F47" in audit.triggered_failure_modes and (not actions or audit.f43_wall_class == "information_wall"):
            q_idxs = self._select_f47_max_entropy_indices(context)
            if q_idxs:
                actions.append(
                    AdviceAction(
                        action_type="suggest_observations",
                        params={"pool_indices": q_idxs, "criterion": "f47_max_shannon_entropy"},
                        description=f"F47: query {len(q_idxs)} highest-entropy (~50/50) pool items.",
                    )
                )
                category = "request_evidence"

        # Priority 4 — F34/F41/F06 Lower-layer discovery: break narrow OFAT wedge & probe missing quadrants
        if "F34" in audit.triggered_failure_modes or "F41" in audit.triggered_failure_modes:
            new_order = min(3, max(2, int(strategy.get("interaction_order", 1)) + 1))
            new_warp = max(2, int(strategy.get("warp", 0)) + 2)
            actions.append(
                AdviceAction(
                    action_type="update_strategy",
                    params={"interaction_order": new_order, "warp": new_warp, "stage": "wide_escape"},
                    description=f"F34/F41: widen from narrow wedge to interaction_order={new_order}, warp={new_warp}.",
                )
            )
            if category == "request_evidence" and len(actions) == 1:
                category = "adjust_strategy"

        if "F06" in audit.triggered_failure_modes:
            for pair_info in context.get("correlated_pairs", [])[:2]:
                i, j = int(pair_info["i"]), int(pair_info["j"])
                if d is not None and not (0 <= i < d and 0 <= j < d):
                    continue
                for kind in ("corr_diff", "xor2"):
                    fid = f"{kind}_{min(i, j)}_{max(i, j)}"
                    if fid not in active_ids and fid not in rejected_ids:
                        actions.append(
                            AdviceAction(
                                action_type="propose_feature",
                                params={"kind": kind, "indices": [min(i, j), max(i, j)]},
                                description=f"F06: test missing contrast/parity quadrant {kind}({i}, {j}).",
                            )
                        )
                        category = "invent_representation"
                        break

        # Priority 5 — F31/F43 fallback diagnostic if triggered without concrete action yet
        if not actions and audit.triggered_failure_modes:
            actions.append(
                AdviceAction(
                    action_type="request_diagnostic",
                    params={
                        "checks": ["f31_anti_echo_deviation", "f43_wall_classification"],
                        "failure_modes": list(audit.triggered_failure_modes),
                        "maturity_policy": audit.maturity_policy.to_dict(),
                    },
                    description=f"ReasoningHelper audit ({audit.f43_wall_class}): {', '.join(audit.triggered_failure_modes)}",
                )
            )
            category = "request_evidence"

        if not actions:
            return None

        wall = time.perf_counter() - t0
        budget.record_spend(calls=1, wall_seconds=wall)
        q_id = questions[0].question_id if questions else None
        adv = Advice(
            adviser_name=self.name,
            adviser_kind=self.kind,
            category=category,
            actions=actions,
            rationale=" | ".join(audit.notes[:4]),
            confidence=0.75 if audit.layer_priority == "higher_avoid_fp" else 0.55,
            question_id=q_id,
            wall_seconds=wall,
            metadata={
                "source": "jutaipal/reasoning_helper",
                "audit": audit.to_dict(),
            },
        )
        ok_safe, _ = validate_advice_safety(adv, n_features=d)
        return adv if ok_safe else None


__all__ = [
    "FAILURE_MODE_CATALOG",
    "MaturityPolicy",
    "ReasoningAudit",
    "ReasoningHelperAdviser",
    "assess_maturity_policy",
    "detect_background_hypersphere",
    "detect_heavy_tails",
    "detect_localized_rare_pocket",
    "load_reasoning_helper_docs",
]
