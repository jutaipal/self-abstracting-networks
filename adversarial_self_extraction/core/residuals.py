"""Two-sided discriminative residual analysis & candidate rule scoring.

Implements the mathematically grounded bridge from unrestricted neural discriminator
log-odds s_w(x) = log(D_w(x) / (1 - D_w(x))) to generative structure:
  - Bounded two-sided weights (GenerativeResiduals.lean):
      w_pos(x) = softplus(s_w(x)) on real observations (under-generated mechanisms)
      w_neg(x) = softplus(-s_w(x)) on generated observations (hallucinated/forbidden patterns)
  - Localized neural site attributions a_w(x; site)
  - Exponential-family 1st-order Rao score (expected MDL gain in bits)
  - Discriminator-log-odds covariance Cov(s_w, phi_r) (how much of the discriminator's
    decision boundary a candidate interpretable rule explains)
  - Bimodal residual split detector (triggers Feature Fragmentation / Specialisation)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from .interfaces import DomainAdapter, Rule


def softplus_bounded(z: np.ndarray, cap: float = 8.0) -> np.ndarray:
    """Smooth bounded positive weight softplus(clip(z, -cap, cap))."""
    zc = np.clip(np.asarray(z, dtype=np.float64), -cap, cap)
    return np.log1p(np.exp(-np.abs(zc))) + np.maximum(zc, 0.0)


@dataclass
class ResidualBundle:
    """Complete discriminative evidence extracted in one ASE cycle."""
    logits_real: np.ndarray
    logits_gen: np.ndarray
    w_pos: np.ndarray          # shape (N_real,), normalized to mean 1.0
    w_neg: np.ndarray          # shape (N_gen,), normalized to mean 1.0
    site_attr_pos: np.ndarray  # shape (N_real, L) or (N_real, H, W), >= 0
    site_attr_neg: np.ndarray  # shape (N_gen, L) or (N_gen, H, W), >= 0
    mean_pos_margin: float
    mean_neg_margin: float
    tail_real_indices: np.ndarray
    tail_gen_indices: np.ndarray


def build_residual_bundle(
    logits_real: np.ndarray,
    logits_gen: np.ndarray,
    attr_real: np.ndarray,
    attr_gen: np.ndarray,
    use_two_sided: bool = True,
) -> ResidualBundle:
    """Convert raw discriminator logits and attributions into bounded two-sided weights."""
    lr = np.asarray(logits_real, dtype=np.float64)
    lg = np.asarray(logits_gen, dtype=np.float64)

    w_pos_raw = softplus_bounded(lr)
    w_pos = w_pos_raw / max(float(np.mean(w_pos_raw)), 1e-8)

    if use_two_sided:
        w_neg_raw = softplus_bounded(-lg)
        w_neg = w_neg_raw / max(float(np.mean(w_neg_raw)), 1e-8)
    else:
        w_neg = np.ones_like(lg, dtype=np.float64)

    # Positive site attribution on real examples (regions pushing D -> 1)
    ap = np.maximum(0.0, np.asarray(attr_real, dtype=np.float64))
    # Negative site attribution on generated examples (regions pushing D -> 0, i.e., fake artifacts)
    an = np.maximum(0.0, -np.asarray(attr_gen, dtype=np.float64)) if use_two_sided else np.zeros_like(attr_gen, dtype=np.float64)

    # Top-15% high-residual tail indices (for rare mechanism & exception mining)
    k_r = max(5, int(0.15 * len(lr)))
    k_g = max(5, int(0.15 * len(lg)))
    tail_r = np.argsort(lr)[-k_r:]
    tail_g = np.argsort(lg)[:k_g]

    return ResidualBundle(
        logits_real=lr,
        logits_gen=lg,
        w_pos=w_pos,
        w_neg=w_neg,
        site_attr_pos=ap,
        site_attr_neg=an,
        mean_pos_margin=float(np.mean(lr)),
        mean_neg_margin=float(np.mean(-lg)),
        tail_real_indices=tail_r,
        tail_gen_indices=tail_g,
    )


def score_candidate_rule(
    adapter: DomainAdapter,
    rule: Rule,
    real_samples: Sequence[Any],
    gen_samples: Sequence[Any],
    bundle: ResidualBundle,
) -> Dict[str, float]:
    """Score a candidate rule by BOTH exponential-family Rao MDL gain AND
    covariance with discriminator log-odds s_w(x).

    Returns dict with:
      - mu_real, mu_gen, diff, var_gen
      - rao_bits: 1st-order expected KL reduction (in bits) minus rule bit cost
      - disc_cov: standardized correlation with discriminator log-odds
      - tail_enrichment: contrast specifically in high-residual tail
      - combined_score: domain-agnostic ranking priority
      - suggested_polarity: +1 if mu_real > mu_gen else -1
    """
    phi_r = np.asarray(adapter.evaluate_rule(rule, real_samples), dtype=np.float64)
    phi_g = np.asarray(adapter.evaluate_rule(rule, gen_samples), dtype=np.float64)

    mu_r = float(np.mean(phi_r))
    mu_g = float(np.mean(phi_g))
    diff = mu_r - mu_g
    var_g = float(np.var(phi_g))
    var_r = float(np.var(phi_r))
    var_pool = 0.5 * (var_g + var_r) + 1e-4

    # 1st-order exponential-family Rao score (KL gain in bits across N samples)
    n_eff = float(len(real_samples))
    rao_gain_bits = (n_eff / (2.0 * math.log(2.0))) * (diff * diff) / (var_g + 0.25 * var_r + 1e-3)
    rao_net_bits = rao_gain_bits - rule.total_bits()

    # Discriminator-log-odds correlation across combined real + gen
    phi_all = np.concatenate([phi_r, phi_g])
    s_all = np.concatenate([bundle.logits_real, bundle.logits_gen])
    phi_std = float(np.std(phi_all))
    s_std = float(np.std(s_all))
    if phi_std > 1e-8 and s_std > 1e-8:
        disc_corr = float(np.mean((phi_all - np.mean(phi_all)) * (s_all - np.mean(s_all))) / (phi_std * s_std))
    else:
        disc_corr = 0.0

    # Weighted residual contrast (highlights rare mechanisms concentrated in the discriminator tail!)
    w_mu_r = float(np.average(phi_r, weights=bundle.w_pos))
    w_mu_g = float(np.average(phi_g, weights=bundle.w_neg))
    tail_z = (w_mu_r - w_mu_g) / math.sqrt(var_pool)

    # Polarity consistency: positive rules should correlate positively with s_w; negative negatively
    polarity = 1 if diff >= 0.0 else -1
    aligned_corr = disc_corr * polarity

    # Combined priority score: balances exact Rao MDL gain, discriminator alignment, and tail power
    combined = (
        max(0.0, rao_net_bits) * (0.5 + max(0.0, aligned_corr))
        + 15.0 * abs(disc_corr) * math.sqrt(max(0.0, abs(tail_z)))
        + (5.0 * abs(tail_z) if abs(tail_z) > 1.5 else 0.0)
        - 0.25 * rule.total_bits()
    )

    return {
        "mu_real": mu_r,
        "mu_gen": mu_g,
        "diff": diff,
        "var_gen": var_g,
        "rao_gain_bits": float(rao_gain_bits),
        "rao_net_bits": float(rao_net_bits),
        "disc_corr": float(disc_corr),
        "tail_z": float(tail_z),
        "combined_score": float(combined),
        "suggested_polarity": int(polarity),
    }


def detect_bimodal_rules(
    adapter: DomainAdapter,
    current_rules: Sequence[Rule],
    real_samples: Sequence[Any],
    bundle: ResidualBundle,
    min_active: int = 12,
) -> List[Tuple[Rule, float]]:
    """Identify existing rules whose active real instances still exhibit high discriminator
    residual variance — prime targets for Fragmentation or Specialisation."""
    flagged: List[Tuple[Rule, float]] = []
    base_std = float(np.std(bundle.logits_real)) + 1e-6
    for rule in current_rules:
        phi = np.asarray(adapter.evaluate_rule(rule, real_samples), dtype=np.float64)
        active = phi > 0.5
        if int(np.sum(active)) < min_active:
            continue
        s_act = bundle.logits_real[active]
        # High mean positive residual OR elevated spread among active instances
        score = float(np.mean(np.maximum(0.0, s_act)) + 0.5 * (np.std(s_act) / base_std))
        if score > 0.65:
            flagged.append((rule, score))
    flagged.sort(key=lambda x: x[1], reverse=True)
    return flagged
