"""Recursive Self-Abstracting Director & Director's Adversarial Critic (`san.hasa.director`).

Operationalizes the central principle of recursive H-ASA:
  **Every level of the hierarchy — including the highest Director level — performs
  Adversarial Self-Abstraction.**

Key Components:
  1. `extract_director_features(...)`: produces a **tool-name-invariant, domain-neutral**
     diagnostic vector `D` from pre-decision observations ONLY (never benchmark IDs, never
     tool names, never test outcomes!).
  2. `MissionExperience`: one logged decision transition `(D_before, action, realized_net_gain,
     paired_counterfactuals, source)` — where **human hints** enter simply as training
     observations (`source="human_hint"`) alongside randomized exploration (`source="random_explore"`).
  3. `SelfAbstractingDirector`: learns an **explicit, compact, Kraft-MDL-gated symbolic rule**
     `G_hat_a(D)` predicting expected net utility (held-out loss reduction minus action cost,
     with `G_stop = 0`) for every feasible action `a`. Supports `freeze()` before final test
     evaluation so zero policy leakage occurs!
  4. `DirectorCritic`: adversarial critic at the Director level that hunts for past missions
     where the Director's rule either **(a) wasted effort** (a cheaper action or `stop` beat it)
     or **(b) overlooked a useful source** (an alternative action achieved higher net utility),
     computes adversarial reweighting `w_adv`, and drives Director re-abstraction!
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from san.guards.kraft import kraft_selection_bits

DIRECTOR_ACTION_SPACE: Tuple[str, ...] = (
    "stop",
    "local_rules",
    "probe_decoy",
    "representation",
    "formulation",
    "consolidate",
)

DIRECTOR_FEATURE_NAMES: Tuple[str, ...] = (
    "cur_r2",
    "unexplained_var",
    "local_rbb_r2",
    "decoy_probe_done",
    "best_decoy_gap",
    "frac_decoy_passing",
    "probe_found_nothing",
    "symmetry_violation",
    "group_bias_ratio",
    "suppression_gap",
    "has_multi_specialists",
    "remaining_budget_frac",
    "local_tried",
    "rep_tried",
    "form_tried",
    "hint_signal",
)


def extract_director_features(
    *,
    cur_r2: float,
    local_rbb_r2: float,
    decoy_probe_done: bool,
    best_decoy_gap: float,
    frac_decoy_passing: float,
    symmetry_violation: float,
    group_bias_ratio: float,
    suppression_gap: float,
    n_accepted_specialists: int,
    remaining_budget_frac: float,
    local_tried: bool,
    rep_tried: bool,
    form_tried: bool,
    hint_signal: float = 0.0,
) -> np.ndarray:
    """Build the 16-dim, tool-name-invariant diagnostic state `D` available BEFORE an action."""
    r2_c = float(np.clip(cur_r2, -0.5, 1.0))
    f_pass = float(np.clip(frac_decoy_passing, 0.0, 1.0))
    probe_empty = 1.0 if (decoy_probe_done and f_pass <= 1e-9) else 0.0
    return np.array(
        [
            r2_c,
            float(np.clip(1.0 - max(0.0, r2_c), 0.0, 1.0)),
            float(np.clip(local_rbb_r2, 0.0, 1.0)),
            1.0 if decoy_probe_done else 0.0,
            float(np.clip(best_decoy_gap, 0.0, 1.0)),
            f_pass,
            probe_empty,
            float(np.clip(symmetry_violation, 0.0, 2.0)),
            float(np.clip(group_bias_ratio, 0.0, 2.0)),
            float(np.clip(suppression_gap, 0.0, 1.0)),
            1.0 if int(n_accepted_specialists) >= 2 else 0.0,
            float(np.clip(remaining_budget_frac, 0.0, 1.0)),
            1.0 if local_tried else 0.0,
            1.0 if rep_tried else 0.0,
            1.0 if form_tried else 0.0,
            float(np.clip(hint_signal, -1.0, 1.0)),
        ],
        dtype=np.float64,
    )


@dataclass
class MissionExperience:
    """Single logged decision step from a past mission (including human-hint episodes)."""

    mission_id: str
    diagnostics: np.ndarray                      # D before choice (15-dim)
    action: str                                  # Action taken (in DIRECTOR_ACTION_SPACE)
    realized_net_gain: float                     # Held-out loss reduction minus action cost (0.0 for stop)
    action_cost: float
    source: str = "explore"                      # "explore" | "human_hint" | "director"
    counterfactual_gains: Dict[str, float] = field(default_factory=dict)  # Optional paired alternatives


@dataclass
class DirectorActionRule:
    """Explicit, Kraft-MDL-distilled symbolic rule predicting net gain `G_hat_a(D)` for one action."""

    action: str
    intercept: float
    terms: List[Tuple[str, Tuple[int, ...], float]] = field(default_factory=list)  # (expr, col_indices, weight)
    train_r2: float = 0.0
    n_samples: int = 0
    struct_bits: float = 2.0

    def predict(self, D: np.ndarray) -> np.ndarray:
        D2 = np.atleast_2d(np.asarray(D, dtype=np.float64))
        out = np.full(D2.shape[0], float(self.intercept), dtype=np.float64)
        for kind, idxs, w in self.terms:
            if len(idxs) == 1:
                col = D2[:, idxs[0]]
            else:
                col = D2[:, idxs[0]] * D2[:, idxs[1]]
            out = out + float(w) * col
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "intercept": round(float(self.intercept), 5),
            "terms": [
                {"expr": expr, "indices": list(idxs), "weight": round(float(w), 5)}
                for expr, idxs, w in self.terms
            ],
            "train_r2": round(float(self.train_r2), 4),
            "n_samples": int(self.n_samples),
            "struct_bits": round(float(self.struct_bits), 2),
        }


@dataclass
class DirectorCriticReport:
    """Adversarial audit of the Director's own rules across training missions."""

    n_audited: int
    wasted_effort_rate: float                    # Fraction where `stop` or cheaper action beat Director
    overlooked_source_rate: float                # Fraction where another feasible action beat Director by > delta
    mean_regret: float
    critic_residual_r2: float                    # How much structure remains in Director's regret!
    high_regret_indices: List[int] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n_audited": int(self.n_audited),
            "wasted_effort_rate": round(float(self.wasted_effort_rate), 4),
            "overlooked_source_rate": round(float(self.overlooked_source_rate), 4),
            "mean_regret": round(float(self.mean_regret), 5),
            "critic_residual_r2": round(float(self.critic_residual_r2), 4),
            "n_high_regret": len(self.high_regret_indices),
            "summary": self.summary,
        }


def _fit_kraft_symbolic_rule(
    D: np.ndarray,
    y: np.ndarray,
    action: str,
    *,
    sample_weights: Optional[np.ndarray] = None,
    max_terms: int = 5,
    kraft_alpha: float = 0.05,
    ridge_alpha: float = 1e-2,
    exclude_cols: Sequence[int] = (),
) -> DirectorActionRule:
    """Fit a compact, Kraft-MDL-gated symbolic rule `G_hat_a(D)` (ASA at the Director level!)."""
    X = np.atleast_2d(np.asarray(D, dtype=np.float64))
    yv = np.asarray(y, dtype=np.float64).ravel()
    n, d = X.shape
    if n < 8:
        return DirectorActionRule(action=action, intercept=float(np.mean(yv)) if n > 0 else 0.0, n_samples=n)

    w_s = np.ones(n, dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64).ravel()
    w_s = np.maximum(w_s, 1e-6)
    w_s = w_s / float(np.mean(w_s))

    # Target-stratified 3-fold CV across all n experiences: 100% invariant to task arrival order
    # and guarantees balanced positive/negative-gain representation in every fold even at small n!
    n_folds = 3 if n >= 9 else 2
    order = np.argsort(yv, kind="mergesort")
    fold_ids = np.empty(n, dtype=int)
    fold_ids[order] = np.arange(n) % n_folds

    # Candidate library: linear diagnostics + pairwise interaction products
    excl = set(int(c) for c in exclude_cols)
    cands: List[Tuple[str, Tuple[int, ...], np.ndarray, float]] = []
    for i in range(d):
        if i in excl:
            continue
        col = X[:, i]
        if float(np.var(col)) <= 1e-12:
            continue
        nm = DIRECTOR_FEATURE_NAMES[i] if i < len(DIRECTOR_FEATURE_NAMES) else f"d{i}"
        cands.append((nm, (i,), col, 2.5))
    for i in range(d):
        if i in excl or float(np.var(X[:, i])) <= 1e-12:
            continue
        for j in range(i + 1, d):
            if j in excl or float(np.var(X[:, j])) <= 1e-12:
                continue
            col = X[:, i] * X[:, j]
            if float(np.var(col)) <= 1e-12:
                continue
            ni = DIRECTOR_FEATURE_NAMES[i] if i < len(DIRECTOR_FEATURE_NAMES) else f"d{i}"
            nj = DIRECTOR_FEATURE_NAMES[j] if j < len(DIRECTOR_FEATURE_NAMES) else f"d{j}"
            cands.append((f"{ni}*{nj}", (i, j), col, 4.0))

    def _cv_mse(sel_idx: List[int]) -> float:
        Phi = np.column_stack([np.ones(n, dtype=np.float64)] + [cands[k][2] for k in sel_idx])
        reg = np.eye(Phi.shape[1], dtype=np.float64) * float(ridge_alpha)
        reg[0, 0] = 0.0
        sq_errs = np.empty(n, dtype=np.float64)
        for f in range(n_folds):
            va = fold_ids == f
            tr = ~va
            P_tr, y_tr, wt_tr = Phi[tr], yv[tr], w_s[tr]
            WP = P_tr * wt_tr[:, None]
            beta = np.linalg.solve(WP.T @ P_tr + reg, WP.T @ y_tr)
            sq_errs[va] = (yv[va] - Phi[va] @ beta) ** 2
        return float(np.mean(sq_errs))

    selected: List[int] = []
    cur_mse = _cv_mse(selected)
    # Effective BIC + light Kraft multiplicity floor scaled appropriately to meta-level sample count
    for step in range(1, max_terms + 1):
        # Screen candidates quickly on current residual correlation
        Phi_cur = np.column_stack([np.ones(n, dtype=np.float64)] + [cands[k][2] for k in selected])
        reg_c = np.eye(Phi_cur.shape[1], dtype=np.float64) * float(ridge_alpha)
        reg_c[0, 0] = 0.0
        WP_c = Phi_cur * w_s[:, None]
        beta_c = np.linalg.solve(WP_c.T @ Phi_cur + reg_c, WP_c.T @ yv)
        resid_c = yv - Phi_cur @ beta_c

        tr_scores: List[Tuple[float, int]] = []
        r0 = resid_c - float(np.mean(resid_c))
        for k in range(len(cands)):
            if k in selected:
                continue
            col = cands[k][2]
            c0 = col - float(np.mean(col))
            sc = float(np.dot(w_s * c0, r0) ** 2 / (float(np.dot(w_s * c0, c0)) + 1e-12))
            tr_scores.append((sc, k))
        tr_scores.sort(reverse=True)

        best_k = None
        best_k_mse = cur_mse
        for _, k in tr_scores[:6]:
            mse_k = _cv_mse(selected + [k])
            if mse_k < best_k_mse:
                best_k_mse = mse_k
                best_k = k

        if best_k is None:
            break
        raw_gain_bits = 0.5 * n * (math.log2(max(cur_mse, 1e-12)) - math.log2(max(best_k_mse, 1e-12)))
        # Two-part MDL gate on CV gain: must beat parameter/structure bits + log2(step*(step+1))
        min_bits = cands[best_k][3] + math.log2(step * (step + 1))
        if raw_gain_bits > min_bits:
            selected.append(best_k)
            cur_mse = best_k_mse
        else:
            break

    # Refit final selected terms on 100% of training experiences for clean weights
    cols_all = [np.ones(n, dtype=np.float64)] + [cands[k][2] for k in selected]
    Phi_all = np.column_stack(cols_all)
    WPhi_all = Phi_all * w_s[:, None]
    reg_all = np.eye(Phi_all.shape[1], dtype=np.float64) * float(ridge_alpha)
    reg_all[0, 0] = 0.0
    beta_final = np.linalg.solve(WPhi_all.T @ Phi_all + reg_all, WPhi_all.T @ yv)
    terms_out: List[Tuple[str, Tuple[int, ...], float]] = []
    for pos, k in enumerate(selected):
        expr, idxs, _, _ = cands[k]
        terms_out.append((expr, idxs, float(beta_final[pos + 1])))

    pred_all = Phi_all @ beta_final
    var_y = float(np.var(yv))
    tr_r2 = float(max(0.0, 1.0 - float(np.mean((yv - pred_all) ** 2)) / max(var_y, 1e-12))) if var_y > 1e-12 else 0.0
    struct_bits = 2.0 + sum(cands[k][3] for k in selected)

    return DirectorActionRule(
        action=action,
        intercept=float(beta_final[0]),
        terms=terms_out,
        train_r2=tr_r2,
        n_samples=n,
        struct_bits=struct_bits,
    )


class DirectorCritic:
    """Adversarial critic at the Director level: hunts for wasted effort & overlooked sources."""

    def __init__(self, *, regret_margin: float = 0.02) -> None:
        self.regret_margin = float(regret_margin)

    def audit(
        self,
        director: "SelfAbstractingDirector",
        experiences: Sequence[MissionExperience],
    ) -> Tuple[DirectorCriticReport, np.ndarray]:
        """Audit Director choices against counterfactuals and return adversarial reweights `w_adv`."""
        n = len(experiences)
        if n == 0:
            return (
                DirectorCriticReport(0, 0.0, 0.0, 0.0, 0.0, [], "No experiences to audit."),
                np.ones(0, dtype=np.float64),
            )

        regrets = np.zeros(n, dtype=np.float64)
        wasted = 0
        overlooked = 0
        high_idxs: List[int] = []

        for i, exp in enumerate(experiences):
            # Evaluate Director's chosen action at state exp.diagnostics
            feasible = list(exp.counterfactual_gains.keys()) if exp.counterfactual_gains else [exp.action, "stop"]
            if "stop" not in feasible:
                feasible.append("stop")
            chosen, _ = director.choose_action(exp.diagnostics, feasible_actions=feasible)
            g_chosen = float(exp.counterfactual_gains.get(chosen, exp.realized_net_gain if chosen == exp.action else 0.0))
            best_g = max([0.0] + [float(v) for v in exp.counterfactual_gains.values()]) if exp.counterfactual_gains else max(0.0, exp.realized_net_gain)
            reg = max(0.0, best_g - g_chosen)
            regrets[i] = reg

            if chosen != "stop" and g_chosen < -self.regret_margin:
                wasted += 1
            if reg > self.regret_margin:
                overlooked += 1
                high_idxs.append(i)

        # Critic R^2: can a simple probe over D predict WHERE the Director makes high regret?
        D_mat = np.vstack([e.diagnostics for e in experiences])
        var_reg = float(np.var(regrets))
        critic_r2 = 0.0
        if var_reg > 1e-10 and n >= 12:
            Phi = np.column_stack([np.ones(n), D_mat])
            reg_m = np.eye(Phi.shape[1]) * 0.5
            reg_m[0, 0] = 0.0
            beta = np.linalg.solve(Phi.T @ Phi + reg_m, Phi.T @ regrets)
            mse = float(np.mean((regrets - Phi @ beta) ** 2))
            critic_r2 = float(max(0.0, 1.0 - mse / var_reg))

        # Continuous adversarial reweighting w_adv = 1 + 3 * softplus(regret / scale)
        scale = max(float(np.std(regrets)), 0.05)
        w_adv = 1.0 + 3.0 * np.log1p(np.exp(np.clip(regrets / scale, -5.0, 5.0)))
        report = DirectorCriticReport(
            n_audited=n,
            wasted_effort_rate=float(wasted / n),
            overlooked_source_rate=float(overlooked / n),
            mean_regret=float(np.mean(regrets)),
            critic_residual_r2=critic_r2,
            high_regret_indices=high_idxs,
            summary=(
                f"Audited {n} decisions: wasted_effort={100*wasted/n:.1f}%, "
                f"overlooked={100*overlooked/n:.1f}%, mean_regret={float(np.mean(regrets)):.4f}, "
                f"critic_R2={critic_r2:.3f}."
            ),
        )
        return report, w_adv


class SelfAbstractingDirector:
    """Highest-level H-ASA Director that learns explicit, transferable decision rules via ASA.

    - Learns `G_hat_a(D)` for each action from past mission experiences (including logged
      human hints treated as training observations + randomized exploration).
    - Uses `DirectorCritic` for adversarial re-abstraction (upweighting wasted-effort and
      overlooked-source counterexamples).
    - Supports `freeze()` before evaluating on fresh unseen test families (with renamed tools
      and zero hints in Arm C!).
    """

    def __init__(
        self,
        *,
        action_space: Sequence[str] = DIRECTOR_ACTION_SPACE,
        kraft_alpha: float = 0.05,
        max_terms_per_rule: int = 5,
        stop_safety_margin: float = 0.005,
        use_hint_feature: bool = False,
        seed: int = 42,
    ) -> None:
        self.action_space: Tuple[str, ...] = tuple(action_space)
        self.kraft_alpha = float(kraft_alpha)
        self.max_terms_per_rule = int(max_terms_per_rule)
        self.stop_safety_margin = float(stop_safety_margin)
        self.use_hint_feature = bool(use_hint_feature)
        self.seed = int(seed)

        self.experiences: List[MissionExperience] = []
        self.rules: Dict[str, DirectorActionRule] = {
            "stop": DirectorActionRule(action="stop", intercept=0.0, struct_bits=0.0)
        }
        self.critic = DirectorCritic()
        self.critic_history: List[DirectorCriticReport] = []
        self.frozen: bool = False

    def log_experience(self, exp: MissionExperience) -> None:
        if self.frozen:
            raise RuntimeError("Cannot log training experience to a frozen SelfAbstractingDirector.")
        self.experiences.append(exp)

    def log_human_hint_episode(
        self,
        *,
        mission_id: str,
        diagnostics_before_hint: np.ndarray,
        hinted_action: str,
        realized_net_gain: float,
        action_cost: float,
        paired_counterfactuals: Optional[Dict[str, float]] = None,
    ) -> None:
        """Record a human hint as a standard training observation for Director self-abstraction."""
        self.log_experience(
            MissionExperience(
                mission_id=mission_id,
                diagnostics=np.asarray(diagnostics_before_hint, dtype=np.float64).ravel(),
                action=hinted_action,
                realized_net_gain=float(realized_net_gain),
                action_cost=float(action_cost),
                source="human_hint",
                counterfactual_gains=dict(paired_counterfactuals or {}),
            )
        )

    def fit_and_self_abstract(self, *, n_adversarial_rounds: int = 2) -> List[DirectorCriticReport]:
        """Distill explicit decision rules `G_hat_a(D)` and refine via Director's adversarial critic."""
        if self.frozen:
            raise RuntimeError("Cannot refit a frozen SelfAbstractingDirector.")
        if not self.experiences:
            return []

        exclude_cols = () if self.use_hint_feature else (DIRECTOR_FEATURE_NAMES.index("hint_signal"),)
        # Flatten paired counterfactuals if available so the Director learns from alternatives too!
        rows_by_action: Dict[str, Tuple[List[np.ndarray], List[float], List[int]]] = {
            a: ([], [], []) for a in self.action_space if a != "stop"
        }
        for exp_idx, exp in enumerate(self.experiences):
            if exp.counterfactual_gains:
                for act, val in exp.counterfactual_gains.items():
                    if act in rows_by_action:
                        rows_by_action[act][0].append(exp.diagnostics)
                        rows_by_action[act][1].append(float(val))
                        rows_by_action[act][2].append(exp_idx)
            elif exp.action in rows_by_action:
                rows_by_action[exp.action][0].append(exp.diagnostics)
                rows_by_action[exp.action][1].append(float(exp.realized_net_gain))
                rows_by_action[exp.action][2].append(exp_idx)

        exp_weights = np.ones(len(self.experiences), dtype=np.float64)
        reports: List[DirectorCriticReport] = []

        for _rd in range(max(1, int(n_adversarial_rounds))):
            for act, (d_list, y_list, idx_list) in rows_by_action.items():
                if not d_list:
                    continue
                D_arr = np.vstack(d_list)
                y_arr = np.asarray(y_list, dtype=np.float64)
                w_arr = np.asarray([exp_weights[i] for i in idx_list], dtype=np.float64)
                self.rules[act] = _fit_kraft_symbolic_rule(
                    D_arr,
                    y_arr,
                    act,
                    sample_weights=w_arr,
                    max_terms=self.max_terms_per_rule,
                    kraft_alpha=self.kraft_alpha,
                    exclude_cols=exclude_cols,
                )
            rep, w_adv = self.critic.audit(self, self.experiences)
            reports.append(rep)
            self.critic_history.append(rep)
            exp_weights = w_adv

        return reports

    def freeze(self) -> None:
        """Freeze learned Director rules permanently before untouched test evaluation."""
        self.frozen = True

    def predict_action_values(
        self,
        diagnostics: np.ndarray,
        *,
        feasible_actions: Optional[Sequence[str]] = None,
    ) -> Dict[str, float]:
        D = np.asarray(diagnostics, dtype=np.float64).ravel()
        acts = list(self.action_space if feasible_actions is None else feasible_actions)
        out: Dict[str, float] = {}
        for a in acts:
            if a == "stop":
                out[a] = 0.0
            elif a in self.rules:
                out[a] = float(self.rules[a].predict(D)[0])
            else:
                out[a] = -1e-6
        return out

    def choose_action(
        self,
        diagnostics: np.ndarray,
        *,
        feasible_actions: Optional[Sequence[str]] = None,
        epsilon_explore: float = 0.0,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[str, Dict[str, float]]:
        """Choose the highest-value feasible action (or `stop` if no action clears safety margin)."""
        vals = self.predict_action_values(diagnostics, feasible_actions=feasible_actions)
        if epsilon_explore > 0.0 and not self.frozen:
            g = rng if rng is not None else np.random.default_rng(self.seed)
            if float(g.random()) < float(epsilon_explore):
                act = str(list(vals.keys())[int(g.integers(0, len(vals)))])
                return act, vals

        best_act = "stop"
        best_val = 0.0
        for a, v in vals.items():
            if a == "stop":
                continue
            if v > best_val + self.stop_safety_margin:
                best_val = v
                best_act = a
        return best_act, vals

    def total_description_bits(self) -> float:
        return float(sum(r.struct_bits for r in self.rules.values()))

    def summary_dict(self) -> Dict[str, Any]:
        return {
            "frozen": bool(self.frozen),
            "n_experiences": len(self.experiences),
            "n_human_hint_experiences": sum(1 for e in self.experiences if e.source == "human_hint"),
            "total_director_bits": round(self.total_description_bits(), 2),
            "rules": {a: r.to_dict() for a, r in self.rules.items()},
            "critic_history": [c.to_dict() for c in self.critic_history],
        }
