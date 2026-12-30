"""Feature lifecycle management and Two-Part MDL selection gate.

Supports all five structural operations requested in the mission:
  1. EMERGE:     Add a newly discovered positive (overrepresented) or negative
                 (underrepresented/forbidden) rule from discriminator residuals.
  2. FRAGMENT:   Split an overly broad rule into context-conditioned sub-rules.
  3. SPECIALISE: Retain a general rule while adding a rare-context exception rule.
  4. MERGE:      Generalise two structurally similar, equal-weight rules into one
                 shorter shared rule when total MDL drops.
  5. DISAPPEAR:  Prune redundant, weak, or subsumed rules when removing them lowers
                 held-out two-part MDL L(M) + L(D_val | M).

Also implements bounded 2-step Expand -> Contract (or Pair-Emerge) moves to escape
1-step greedy reachability traps (THEORY_OPTIMALITY_AND_IRREDUCIBILITY.md).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .interfaces import CandidateProposal, DomainAdapter, GenerativeModel, Rule


def kraft_weight(t: int) -> float:
    """Telescoping Kraft weight w_t = 1 / (t * (t + 1)), summing to 1 over t = 1..inf."""
    t_i = max(1, int(t))
    return 1.0 / float(t_i * (t_i + 1))


def kraft_selection_bits(n_candidates: float, round_step: int, alpha: float = 0.05) -> float:
    """Exact anytime Telescoping Kraft selection surcharge in TOTAL bits:
        s_t = log2(2 * M_t / (alpha * w_t)),  w_t = 1 / (t * (t + 1)).
    Guarantees anytime FWER <= alpha across unbounded adaptive ASE cycles.
    """
    return math.log2(2.0 * max(float(n_candidates), 1.0) / max(float(alpha) * kraft_weight(round_step), 1e-12))


def effective_candidate_rank(score_mat: np.ndarray) -> float:
    """Participation-ratio effective number of independent candidates M_eff in [1, M]:
        M_eff = (tr(G))^2 / ||G||_F^2,
    where G is the normalized Gram/correlation matrix of candidate rule feature columns
    (shape N x M). Collapses correlated/redundant variants to 1.0 while returning M for
    orthogonal candidates (ITSA Wall 5 / Phase 6 Theorem 6.3).
    """
    X = np.asarray(score_mat, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] <= 1 or X.shape[0] <= 1:
        return 1.0
    Xc = X - np.mean(X, axis=0, keepdims=True)
    stds = np.std(Xc, axis=0)
    keep = stds > 1e-10
    if int(np.sum(keep)) <= 1:
        return 1.0
    Xn = Xc[:, keep] / stds[keep][None, :]
    G = (Xn.T @ Xn) / float(Xn.shape[0])
    tr = float(np.trace(G))
    frob2 = float(np.sum(G * G))
    if frob2 <= 1e-15:
        return 1.0
    return float(np.clip((tr * tr) / frob2, 1.0, float(X.shape[1])))


def kraft_residual_selection_bits(
    m_eff: float,
    round_step: int,
    delta_struct_bits: float = 0.0,
    alpha: float = 0.05,
) -> float:
    """Exact non-double-counting Residual Effective-Rank Kraft Surcharge:
        s_t^res = max(0, log2(2 * M_eff / (alpha * w_t)) - max(0, delta_struct_bits)).
    """
    full_bits = kraft_selection_bits(m_eff, round_step, alpha=alpha)
    paid_struct = max(0.0, float(delta_struct_bits))
    return max(0.0, full_bits - paid_struct)


@dataclass
class GateDecision:
    accepted: bool
    op: str
    old_mdl_bits: float
    new_mdl_bits: float
    delta_mdl_bits: float
    old_nll_bits: float
    new_nll_bits: float
    old_model_bits: float
    new_model_bits: float
    description: str
    new_model: Optional[GenerativeModel] = None
    required_margin_bits: float = 0.0


def apply_proposal_to_rules(
    current_rules: Sequence[Rule],
    proposal: CandidateProposal,
) -> List[Rule]:
    """Return a clean updated rule list with removals and additions applied."""
    remove_set = set(proposal.remove_rule_ids)
    kept = [r.clone() for r in current_rules if r.rule_id not in remove_set]
    existing_ids = {r.rule_id for r in kept}
    for r in proposal.add_rules:
        if r.rule_id not in existing_ids:
            kept.append(r.clone())
            existing_ids.add(r.rule_id)
    return kept


def evaluate_proposal_mdl_gate(
    adapter: DomainAdapter,
    current_model: GenerativeModel,
    proposal: CandidateProposal,
    train_samples: Sequence[Any],
    val_samples: Sequence[Any],
    rng: np.random.Generator,
    selection_margin_bits: float = 0.5,
    allow_equal_nll_compression: bool = True,
    gate_mode: str = "fixed",
    n_candidates_screened: float = 1.0,
    round_step: int = 1,
    kraft_alpha: float = 0.05,
) -> GateDecision:
    """Fit the proposed rule set strictly at natural frequencies on train_samples,
    then evaluate held-out Two-Part MDL L(M) + L(D_val | M) on val_samples.

    For compression ops ('disappear', 'merge'), uses margin 0.1 bits. For expansion ops:
      - `gate_mode="fixed"` (default): uses `selection_margin_bits` (bit-for-bit legacy).
      - `gate_mode="kraft"`: enforces anytime Telescoping Kraft `log2(2 * M_t / (alpha * w_t))`.
      - `gate_mode="kraft_meff"`: enforces non-double-counting residual effective-rank Kraft
        `max(0, log2(2 * M_eff / (alpha * w_t)) - max(0, delta_struct_bits))`.
    """
    old_rules = current_model.get_rules()
    new_rules = apply_proposal_to_rules(old_rules, proposal)

    old_model_bits = current_model.model_bits()
    old_val_nll = float(np.sum(current_model.log_prob_bits(val_samples)))
    old_mdl = old_model_bits + old_val_nll

    new_model = adapter.fit_model(new_rules, train_samples, rng=rng, base_model=current_model)
    new_model_bits = new_model.model_bits()
    new_val_nll = float(np.sum(new_model.log_prob_bits(val_samples)))
    new_mdl = new_model_bits + new_val_nll
    delta = new_mdl - old_mdl

    if allow_equal_nll_compression and proposal.op in ("disappear", "merge"):
        margin = 0.1
    elif gate_mode == "kraft":
        margin = max(
            float(selection_margin_bits),
            kraft_selection_bits(n_candidates_screened, round_step, alpha=kraft_alpha),
        )
    elif gate_mode == "kraft_meff":
        delta_struct = new_model_bits - old_model_bits
        margin = max(
            float(selection_margin_bits),
            kraft_residual_selection_bits(
                n_candidates_screened, round_step, delta_struct_bits=delta_struct, alpha=kraft_alpha,
            ),
        )
    else:
        margin = float(selection_margin_bits)
    accepted = bool(delta < -margin)

    desc = proposal.reason or f"{proposal.op}: +{len(proposal.add_rules)} -{len(proposal.remove_rule_ids)}"
    return GateDecision(
        accepted=accepted,
        op=proposal.op,
        old_mdl_bits=float(old_mdl),
        new_mdl_bits=float(new_mdl),
        delta_mdl_bits=float(delta),
        old_nll_bits=float(old_val_nll / max(1, len(val_samples))),
        new_nll_bits=float(new_val_nll / max(1, len(val_samples))),
        old_model_bits=float(old_model_bits),
        new_model_bits=float(new_model_bits),
        description=desc,
        new_model=new_model if accepted else None,
        required_margin_bits=float(margin),
    )


def run_compression_pass(
    adapter: DomainAdapter,
    current_model: GenerativeModel,
    train_samples: Sequence[Any],
    val_samples: Sequence[Any],
    cycle: int,
    rng: np.random.Generator,
    max_merges: int = 4,
    max_prunes: int = 6,
) -> Tuple[GenerativeModel, List[GateDecision]]:
    """Sleep / Refactoring pass: attempt MERGE (generalise) and DISAPPEAR (prune)
    moves strictly minimizing held-out Two-Part MDL."""
    events: List[GateDecision] = []
    model = current_model

    # 1. MERGE structurally compatible rules with similar weights
    merge_proposals = adapter.propose_merge_candidates(model.get_rules(), cycle=cycle)
    for prop in merge_proposals[:max_merges]:
        dec = evaluate_proposal_mdl_gate(
            adapter, model, prop, train_samples, val_samples, rng=rng,
            selection_margin_bits=0.1,
        )
        if dec.accepted and dec.new_model is not None:
            model = dec.new_model
            events.append(dec)

    # 2. DISAPPEAR: test pruning weakest-weight rules first
    pruned = 0
    while pruned < max_prunes:
        rules = model.get_rules()
        if not rules:
            break
        # Order by smallest |weight| / largest code cost first
        ranked = sorted(rules, key=lambda r: abs(r.weight) / max(1.0, r.total_bits()))
        did_prune = False
        for r in ranked[: min(5, len(ranked))]:
            prop = CandidateProposal(
                op="disappear",
                remove_rule_ids=[r.rule_id],
                reason=f"prune redundant/weak rule {r.rule_id} (w={r.weight:+.3f})",
            )
            dec = evaluate_proposal_mdl_gate(
                adapter, model, prop, train_samples, val_samples, rng=rng,
                selection_margin_bits=0.1,
            )
            if dec.accepted and dec.new_model is not None:
                model = dec.new_model
                events.append(dec)
                pruned += 1
                did_prune = True
                break
        if not did_prune:
            break

    return model, events
