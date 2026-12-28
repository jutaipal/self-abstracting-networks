#!/usr/bin/env python3
"""Reusable public primitives for Adversarial Self-Abstraction:

1. Asymmetric Divergence Residual Mining (`compute_ai_advantage_residual`,
   `divergence_quadrant_audit`, `AutonomousDivergenceProposer`):
   Isolates regions where an end-to-end neural predictor M_AI is genuinely closer
   to ground truth Y than an interpretable model G, mines compact candidate
   features strictly against that signed AI-Advantage Residual, and applies a
   reversible validation gate so G absorbs what M_AI gets right without copying
   M_AI's false positives or overfitting.

2. Exact 1D Semi-Markov Boltzmann Transfer Matrix (`SemiMarkov1DStatMech`):
   Generalizes memoryless 1-bp spacer models to an arbitrary spacing/linker
   potential V(l) over non-overlapping variable-width objects, providing:
     - Exact Forward-Backward partition function log Z and marginal occupancies
     - Exact zero-peeking forward Boltzmann sampling (no test-data MAP peeking)
     - Exact Forward-Algorithm marginal log-likelihood log P(y | G)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import RidgeCV


def compute_ai_advantage_residual(
    y_true: np.ndarray,
    y_interp: np.ndarray,
    y_ai: np.ndarray,
) -> np.ndarray:
    """Compute signed AI-Advantage Residual:
        Delta_AI_win(x) = sign(y - y_G) * max(0, |y - y_G| - |y - y_AI|).

    Non-zero ONLY where the end-to-end AI is strictly closer to ground truth
    than the interpretable model G, with the sign of G's error. Prevents G from
    chasing irreducible observation noise or copying AI false positives.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_g = np.asarray(y_interp, dtype=np.float64)
    y_a = np.asarray(y_ai, dtype=np.float64)
    err_g = y_t - y_g
    adv = np.maximum(0.0, np.abs(err_g) - np.abs(y_t - y_a))
    return np.sign(err_g) * adv


def divergence_quadrant_audit(
    y_true: np.ndarray,
    y_interp: np.ndarray,
    y_ai: np.ndarray,
    active_thresh: float = 0.5,
    margin: float = 0.05,
) -> Dict[str, float]:
    """Audit false positives, false negatives, and complementary win fractions
    between an interpretable model G and an end-to-end AI predictor."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_g = np.asarray(y_interp, dtype=np.float64)
    y_a = np.asarray(y_ai, dtype=np.float64)
    yt = y_t >= active_thresh
    yg = y_g >= active_thresh
    ya = y_a >= active_thresh
    eg = np.abs(y_t - y_g)
    ea = np.abs(y_t - y_a)

    def _safe_r(p: np.ndarray) -> float:
        if p.std() < 1e-12 or y_t.std() < 1e-12:
            return 0.0
        return float(np.corrcoef(p, y_t)[0, 1])

    return {
        "G_r": _safe_r(y_g),
        "AI_r": _safe_r(y_a),
        "G_mse": float(np.mean((y_t - y_g) ** 2)),
        "AI_mse": float(np.mean((y_t - y_a) ** 2)),
        "G_fp": float((yg & ~yt).sum() / max((~yt).sum(), 1)),
        "G_fn": float((~yg & yt).sum() / max(yt.sum(), 1)),
        "AI_fp": float((ya & ~yt).sum() / max((~yt).sum(), 1)),
        "AI_fn": float((~ya & yt).sum() / max(yt.sum(), 1)),
        "AI_wins_frac": float(((eg - ea) > margin).mean()),
        "G_wins_frac": float(((ea - eg) > margin).mean()),
    }


@dataclass
class ProposalRound:
    round_idx: int
    feature_idx: int
    feature_name: str
    ai_win_corr: float
    accepted: bool
    val_mse: float
    n_selected: int


@dataclass
class AutonomousDivergenceProposer:
    """Iteratively discovers interpretable features from AI-Advantage Residuals
    on a discovery split, gating every addition reversibly on an independent
    validation split (never touching a locked test split)."""

    min_val_mse_gain: float = 1e-4
    alphas: Sequence[float] = field(default_factory=lambda: tuple(np.logspace(-2, 4, 25)))
    selected_indices: List[int] = field(default_factory=list)
    rejected_indices: set = field(default_factory=set)
    history: List[ProposalRound] = field(default_factory=list)
    _mu: Optional[np.ndarray] = None
    _sd: Optional[np.ndarray] = None
    _model: Optional[RidgeCV] = None
    _mean_y: float = 0.0

    def _standardize(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        if fit:
            self._mu = X.mean(axis=0, keepdims=True)
            self._sd = np.maximum(X.std(axis=0, keepdims=True), 1e-8)
        assert self._mu is not None and self._sd is not None
        return (X - self._mu) / self._sd

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.selected_indices or self._model is None:
            return np.full(len(X), self._mean_y, dtype=np.float64)
        Z = self._standardize(np.asarray(X, dtype=np.float64), fit=False)
        return self._model.predict(Z[:, self.selected_indices])

    def fit_rounds(
        self,
        X_tr: np.ndarray,
        y_tr: np.ndarray,
        y_ai_tr: np.ndarray,
        X_va: np.ndarray,
        y_va: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
        max_rounds: int = 12,
    ) -> "AutonomousDivergenceProposer":
        X_tr = np.asarray(X_tr, dtype=np.float64)
        y_tr = np.asarray(y_tr, dtype=np.float64)
        y_ai_tr = np.asarray(y_ai_tr, dtype=np.float64)
        X_va = np.asarray(X_va, dtype=np.float64)
        y_va = np.asarray(y_va, dtype=np.float64)
        n_feat = X_tr.shape[1]
        names = list(feature_names) if feature_names is not None else [f"f_{i}" for i in range(n_feat)]

        Z_tr = self._standardize(X_tr, fit=True)
        Z_va = self._standardize(X_va, fit=False)
        self._mean_y = float(y_tr.mean())
        self.selected_indices = []
        self.rejected_indices = set()
        self.history = []
        self._model = None

        p_tr = np.full_like(y_tr, self._mean_y)
        p_va = np.full_like(y_va, self._mean_y)
        best_val_mse = float(np.mean((y_va - p_va) ** 2))

        for rnd in range(1, max_rounds + 1):
            ai_win_res = compute_ai_advantage_residual(y_tr, p_tr, y_ai_tr)
            rc = ai_win_res - ai_win_res.mean()
            rnorm = float(np.linalg.norm(rc))
            if rnorm < 1e-12:
                break
            corrs = (Z_tr.T @ rc) / (math.sqrt(len(Z_tr)) * rnorm)
            for idx in self.selected_indices:
                corrs[idx] = 0.0
            for idx in self.rejected_indices:
                corrs[idx] = 0.0
            best_idx = int(np.argmax(np.abs(corrs)))
            best_corr = float(corrs[best_idx])
            if abs(best_corr) < 1e-8:
                break

            cand_idx = self.selected_indices + [best_idx]
            reg = RidgeCV(alphas=np.asarray(self.alphas, dtype=np.float64)).fit(Z_tr[:, cand_idx], y_tr)
            cand_va = reg.predict(Z_va[:, cand_idx])
            cand_mse = float(np.mean((y_va - cand_va) ** 2))

            if cand_mse < best_val_mse - self.min_val_mse_gain:
                self.selected_indices = cand_idx
                self._model = reg
                p_tr = reg.predict(Z_tr[:, cand_idx])
                p_va = cand_va
                best_val_mse = cand_mse
                accepted = True
            else:
                self.rejected_indices.add(best_idx)
                accepted = False

            self.history.append(
                ProposalRound(
                    round_idx=rnd,
                    feature_idx=best_idx,
                    feature_name=names[best_idx],
                    ai_win_corr=best_corr,
                    accepted=accepted,
                    val_mse=best_val_mse,
                    n_selected=len(self.selected_indices),
                )
            )
        return self


def _lse2(a: float, b: float) -> float:
    if a < -1e250:
        return b
    if b < -1e250:
        return a
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


class SemiMarkov1DStatMech:
    """Exact 1D Semi-Markov Boltzmann Transfer Matrix with explicit spacer
    length potential V(l) over non-overlapping variable-width objects.

    Alternates between:
      - Protein/object placements of width w_k with per-start log-weight score_obj[k, s]
      - Open spacer runs of length l in 1..L_max with log-weight V_link[l]
        (and optional geometric tail extension V_tail_step per bp beyond L_max).

    Provides exact partition function log Z, exact zero-peeking forward sampling,
    and exact Forward-DP marginal log-likelihood log P(y | model).
    """

    def __init__(
        self,
        obj_widths: Sequence[int],
        V_link: np.ndarray,
        V_tail_step: float = -0.05,
    ) -> None:
        self.obj_w = [int(w) for w in obj_widths]
        self.K = len(self.obj_w)
        self.V_link = np.asarray(V_link, dtype=np.float64)
        self.L_max = len(self.V_link) - 1
        self.V_tail_step = float(V_tail_step)

    def forward_prior(self, score_obj: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Exact forward log-partition arrays FP[0..L], FO[0..L], and total logZ."""
        K, L = score_obj.shape
        assert K == self.K
        FP = np.full(L + 1, -1e300, dtype=np.float64)
        FO = np.full(L + 1, -1e300, dtype=np.float64)
        FP[0] = 0.0
        FO[0] = 0.0

        for t in range(1, L + 1):
            ap = -1e300
            for k, w in enumerate(self.obj_w):
                if t >= w and FO[t - w] > -1e200 and score_obj[k, t - w] > -1e200:
                    ap = _lse2(ap, FO[t - w] + float(score_obj[k, t - w]))
            FP[t] = ap

            ao = -1e300
            if t > self.L_max and FO[t - 1] > -1e200:
                ao = _lse2(ao, FO[t - 1] + self.V_tail_step)
            lim = min(t, self.L_max)
            for l in range(1, lim + 1):
                if FP[t - l] > -1e200:
                    ao = _lse2(ao, FP[t - l] + float(self.V_link[l]))
            FO[t] = ao

        return FP, FO, _lse2(float(FP[L]), float(FO[L]))

    def sample_configs(
        self,
        score_obj: np.ndarray,
        n_samples: int,
        seed: int = 0,
    ) -> np.ndarray:
        """Draw exact zero-peeking Boltzmann configurations [n_samples, L]
        where -1 = open spacer and k in [0..K-1] = covered by object k."""
        FP, FO, logZ = self.forward_prior(score_obj)
        L = score_obj.shape[1]
        rng = np.random.default_rng(seed)
        out = np.full((n_samples, L), -1, dtype=np.int8)

        for f in range(n_samples):
            t = L
            in_prot = bool(rng.random() < math.exp(FP[L] - logZ))
            while t > 0:
                if in_prot:
                    zt = FP[t]
                    ws = np.zeros(self.K, dtype=np.float64)
                    for k, w in enumerate(self.obj_w):
                        if t >= w and FO[t - w] > -1e200 and score_obj[k, t - w] > -1e200:
                            ws[k] = math.exp(FO[t - w] + float(score_obj[k, t - w]) - zt)
                    s_w = ws.sum()
                    if s_w <= 0.0:
                        t -= 1
                        in_prot = False
                        continue
                    k_ch = int(rng.choice(self.K, p=ws / s_w))
                    w = self.obj_w[k_ch]
                    out[f, t - w : t] = k_ch
                    t -= w
                    in_prot = False
                else:
                    zt = FO[t]
                    p_tail = math.exp(FO[t - 1] + self.V_tail_step - zt) if (t > self.L_max and FO[t - 1] > -1e200) else 0.0
                    lim = min(t, self.L_max)
                    wl = np.zeros(lim, dtype=np.float64)
                    for l in range(1, lim + 1):
                        if FP[t - l] > -1e200:
                            wl[l - 1] = math.exp(FP[t - l] + float(self.V_link[l]) - zt)
                    tot = p_tail + wl.sum()
                    if tot <= 0.0:
                        t -= 1
                        continue
                    u = rng.random() * tot
                    if u < p_tail:
                        t -= 1
                        in_prot = False
                    else:
                        l_ch = int(np.searchsorted(np.cumsum(wl), u - p_tail)) + 1
                        l_ch = min(l_ch, lim)
                        t -= l_ch
                        in_prot = True
        return out

    def exact_marginal_ll(
        self,
        score_obj: np.ndarray,
        y_obs: np.ndarray,
        p_open: np.ndarray,
        p_closed: np.ndarray,
        valid_mask: Optional[np.ndarray] = None,
    ) -> float:
        """Exact Forward-DP marginal log-likelihood log P(y_obs | model) summed
        over all non-overlapping latent configurations (ZERO Viterbi approximation)."""
        _, _, logZ = self.forward_prior(score_obj)
        L = score_obj.shape[1]
        y = np.asarray(y_obs, dtype=np.float64)
        po = np.clip(np.asarray(p_open, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        pc = np.clip(np.asarray(p_closed, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        vm = np.ones(L, dtype=np.float64) if valid_mask is None else np.asarray(valid_mask, dtype=np.float64)

        ll_op = (y * np.log(po) + (1.0 - y) * np.log(1.0 - po)) * vm
        ll_cl = (y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)) * vm
        cs_op = np.concatenate([[0.0], np.cumsum(ll_op)])
        cs_cl = np.concatenate([[0.0], np.cumsum(ll_cl)])

        FP = np.full(L + 1, -1e300, dtype=np.float64)
        FO = np.full(L + 1, -1e300, dtype=np.float64)
        FP[0] = 0.0
        FO[0] = 0.0
        for t in range(1, L + 1):
            ap = -1e300
            for k, w in enumerate(self.obj_w):
                if t >= w and FO[t - w] > -1e200 and score_obj[k, t - w] > -1e200:
                    em = float(cs_cl[t] - cs_cl[t - w])
                    ap = _lse2(ap, FO[t - w] + float(score_obj[k, t - w]) + em)
            FP[t] = ap

            ao = -1e300
            if t > self.L_max and FO[t - 1] > -1e200:
                ao = _lse2(ao, FO[t - 1] + self.V_tail_step + float(ll_op[t - 1]))
            lim = min(t, self.L_max)
            for l in range(1, lim + 1):
                if FP[t - l] > -1e200:
                    em = float(cs_op[t] - cs_op[t - l])
                    ao = _lse2(ao, FP[t - l] + float(self.V_link[l]) + em)
            FO[t] = ao

        return _lse2(float(FP[L]), float(FO[L])) - logZ
