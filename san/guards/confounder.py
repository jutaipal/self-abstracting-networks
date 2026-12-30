"""Confounder-Channel Shortcut Guard & Trojan-Hijack Attribution Audit (`san.guards.confounder`).

Pure stdlib + NumPy implementation (zero PyTorch/SciPy imports).

Formal Theory vs. Tested Implementation:
  - `bounded_motif_density_bound`:
      Algebraic sensitivity bound `|Delta logit| <= max_weight * (k / L)` for any bounded
      `[0, 1]` distributed motif-density feature under a `k`-position perturbation of a
      length-`L` sequence (`signed-recursive-autoseed`:
      `signed_recursive_autoseed/proofs/MixerKnowledgeInjectionTheory.lean`, Theorems 5-6).
  - `audit_channel_attributions`:
      Attribution-share diagnostic measuring (i) fraction of total `|phi|` landing on
      declared nuisance/context `confounder_channels` (`confounder_attr_share`), and
      (ii) top-20% positional attribution concentration (`top20_attr_concentration`)
      flagging single-locus Trojan / super-enhancer hijack risk (motivated by
      `MixerKnowledgeInjectionTheory.lean`, Theorems 1-2).
  - `mask_confounder_channels`:
      Non-mutating channel stripper zeroing protected nuisance/context channels prior to
      causal motif harvesting or mixing.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Sequence, Tuple
import numpy as np


@dataclass(frozen=True)
class ConfounderAuditResult:
    """Audit summary returned by `audit_channel_attributions`."""

    confounder_attr_share: float
    confounder_warning: bool
    top20_attr_concentration: float
    hijack_warning: bool
    channel_shares: Tuple[float, ...]

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def audit_channel_attributions(
    phi: np.ndarray,
    confounder_channels: Sequence[int] = (),
    *,
    confounder_alert_thresh: float = 0.35,
    hijack_alert_thresh: float = 0.65,
) -> ConfounderAuditResult:
    """Audit attribution tensor `phi` of shape `(B, C, L)` or `(B, C)` for confounder
    channel shortcuts and sparse single-locus (Trojan / super-enhancer) concentration."""
    arr = np.asarray(phi, dtype=np.float64)
    if arr.ndim == 2:
        # Tabular (B, C): expand trivial length-1 axis
        arr = arr[:, :, None]
    if arr.ndim != 3:
        raise ValueError(f"Expected 2D (B, C) or 3D (B, C, L) attributions, got shape {arr.shape}")

    _, C, L = arr.shape
    abs_ch = np.abs(arr).sum(axis=(0, 2))  # (C,)
    tot_ch = float(abs_ch.sum())
    if tot_ch > 1e-12:
        shares = tuple(float(v / tot_ch) for v in abs_ch)
    else:
        shares = tuple(0.0 for _ in range(C))

    conf_set = {int(c) for c in confounder_channels if 0 <= int(c) < C}
    conf_share = float(sum(shares[c] for c in conf_set))
    conf_warn = bool(conf_set and conf_share >= float(confounder_alert_thresh))

    # Positional concentration: share of |sum_c phi| held by top 20% of positions
    if L <= 1:
        top20_conc = 1.0 if tot_ch > 1e-12 else 0.0
    else:
        phi_pos = np.abs(arr.sum(axis=1))  # (B, L)
        k20 = max(1, int(round(0.20 * L)))
        row_shares = [
            float(np.sort(row)[-k20:].sum() / row.sum())
            for row in phi_pos
            if float(row.sum()) > 1e-12
        ]
        top20_conc = float(np.mean(row_shares)) if row_shares else 0.0

    hijack_warn = bool(L > 1 and top20_conc >= float(hijack_alert_thresh))
    return ConfounderAuditResult(
        confounder_attr_share=round(conf_share, 6),
        confounder_warning=conf_warn,
        top20_attr_concentration=round(top20_conc, 6),
        hijack_warning=hijack_warn,
        channel_shares=shares,
    )


def mask_confounder_channels(
    X: np.ndarray,
    confounder_channels: Sequence[int],
    *,
    fill_value: float = 0.0,
) -> np.ndarray:
    """Return a copy of `(N, C, L)` or `(N, C)` array `X` with protected confounder channels masked."""
    arr = np.array(X, copy=True)
    if not confounder_channels:
        return arr
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D (N, C) or 3D (N, C, L) array, got shape {arr.shape}")
    C = arr.shape[1]
    for c in confounder_channels:
        ci = int(c)
        if 0 <= ci < C:
            if arr.ndim == 3:
                arr[:, ci, :] = fill_value
            else:
                arr[:, ci] = fill_value
    return arr


def bounded_motif_density_bound(k: int, L: int, max_weight: float) -> float:
    """Exact algebraic Trojan-hijack sensitivity ceiling `|Delta logit| <= |w_max| * (k / L)`
    for a `[0, 1]`-bounded distributed motif density under a `k`-position splice (`MixerKnowledgeInjectionTheory.lean`, Theorems 5-6)."""
    if L <= 0:
        raise ValueError(f"Sequence length L must be positive, got {L}")
    if k < 0:
        raise ValueError(f"Splice length k must be non-negative, got {k}")
    return abs(float(max_weight)) * min(1.0, float(k) / float(L))


__all__ = [
    "ConfounderAuditResult",
    "audit_channel_attributions",
    "bounded_motif_density_bound",
    "mask_confounder_channels",
]
