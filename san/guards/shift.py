"""Online Shift Detection, Zero-Backlog Reversion, and Zero-Label Collision Routing Guards.

Pure stdlib + NumPy implementations.

Formal Theory vs. Tested Implementation:
  - `UniversalVilleSwitch` & `UniversalVilleShiftGate`:
      Formally verified anytime Ville mixture-martingale e-process `E_{H_0}[M_t] == 1`
      with `P_{H_0}(exists t >= 1: M_t >= 1/alpha) <= alpha` and zero time union-bound tax
      (`inference-time-self-abstraction`: `proofs/RegimeAndSingularPhaseTheory.lean`, Theorems 1-6).
      Assumes every alternative predictor `P_k(. | F_{t-1})` is strictly causal (F_{t-1}-measurable)
      and normalized over the observation space. `UniversalVilleShiftGate` is a verified `K=2`
      bit-domain specialization of `UniversalVilleSwitch`.
  - `ReversePageCUSUM`:
      Formally verified O(1) constant-time reversion independent of prior useful tenure `T`,
      solving cumulative hysteresis (`inference-time-self-abstraction`:
      `proofs/ReversibleDynamicAbstraction.lean`, Theorems 1-4).
  - `ZeroLabelCollisionRouter`:
      Symmetric clash identity `S_clash(x) = sum |c_j| - |sum c_j| = 2 min(C_+, C_-)`
      (`proofs/WormholeFluidAndRoleTheory.lean`, Law 3) paired with finite-sample conformal
      calibration on unlabeled clean validation inputs (`Wall 4`). Assumes exchangeability
      between clean calibration and clean test inputs for the `<= alpha` null abstention bound.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np


class UniversalVilleSwitch:
    """Exact anytime Ville mixture-martingale e-process for online shift detection (Wall 2).

    Maintains cumulative log-likelihood ratios for `K` strictly causal alternative predictors
    against stationary null `H_0`:
        `M_t = sum_{k=1}^K pi_k * prod_{tau=1}^t [ P_k(y_tau | F_{tau-1}) / P_0(y_tau | F_{tau-1}) ]`.
    """

    def __init__(self, n_alts: int, prior_weights: Optional[Sequence[float]] = None) -> None:
        if n_alts < 1:
            raise ValueError(f"n_alts must be >= 1, got {n_alts}")
        self.n_alts = int(n_alts)
        if prior_weights is None:
            w = np.full(self.n_alts, 1.0 / self.n_alts, dtype=np.float64)
        else:
            w = np.asarray(prior_weights, dtype=np.float64).ravel()
            if len(w) != self.n_alts or np.any(w <= 0.0):
                raise ValueError("prior_weights must have length n_alts and strictly positive entries")
            w = w / float(np.sum(w))
        self.prior_weights = w
        self.log_prior = np.log(w)
        self.cum_log_lr = np.zeros(self.n_alts, dtype=np.float64)
        self.n_steps = 0
        self.max_log_martingale_nats_: float = 0.0
        self.max_log_martingale_step_: int = 0
        self._max_ladder: list = []

    def reset(self) -> None:
        self.cum_log_lr[:] = 0.0
        self.n_steps = 0
        self.max_log_martingale_nats_ = 0.0
        self.max_log_martingale_step_ = 0
        self._max_ladder = []

    def _record_running_max(self) -> float:
        cur = self.log_martingale_nats()
        if cur > self.max_log_martingale_nats_:
            self.max_log_martingale_nats_ = cur
            self.max_log_martingale_step_ = self.n_steps
            self._max_ladder.append((self.n_steps, cur))
        return cur

    def update_log2_lr(self, log2_lrs: Sequence[float]) -> float:
        """Advance one strictly causal step with per-alternative `log2(P_k / P_0)` increments (bits).

        Returns current `log2 M_t` (bits).
        """
        arr = np.asarray(log2_lrs, dtype=np.float64).ravel()
        if len(arr) != self.n_alts:
            raise ValueError(f"Expected {self.n_alts} log2 LRs, got {len(arr)}")
        self.cum_log_lr += arr * math.log(2.0)
        self.n_steps += 1
        return self._record_running_max() / math.log(2.0)

    def update_discrete(self, p0_obs: float, alt_p_obs: Sequence[float]) -> float:
        """Update with observed-event probabilities under H_0 and each causal alternative.

        Returns current `ln M_t` (nats).
        """
        p0 = max(float(p0_obs), 1e-12)
        pa = np.clip(np.asarray(alt_p_obs, dtype=np.float64).ravel(), 1e-12, 1.0)
        if len(pa) != self.n_alts:
            raise ValueError(f"Expected {self.n_alts} alt probs, got {len(pa)}")
        self.cum_log_lr += np.log(pa) - math.log(p0)
        self.n_steps += 1
        return self._record_running_max()

    def update_gaussian(self, y_obs: float, mu0: float, alt_mus: Sequence[float], sigma0: float) -> float:
        """Update with observed scalar `y_obs` under Gaussian H_0(mu0, sigma0^2) and causal alts.

        Returns current `ln M_t` (nats).
        """
        s2 = max(float(sigma0) ** 2, 1e-12)
        ma = np.asarray(alt_mus, dtype=np.float64).ravel()
        if len(ma) != self.n_alts:
            raise ValueError(f"Expected {self.n_alts} alt means, got {len(ma)}")
        ll0 = -((float(y_obs) - float(mu0)) ** 2) / (2.0 * s2)
        lla = -((float(y_obs) - ma) ** 2) / (2.0 * s2)
        self.cum_log_lr += lla - ll0
        self.n_steps += 1
        return self._record_running_max()

    def log_martingale_nats(self) -> float:
        """Current `ln M_t` (nats)."""
        mx = float(np.max(self.cum_log_lr))
        return float(mx + math.log(max(float(np.sum(self.prior_weights * np.exp(self.cum_log_lr - mx))), 1e-300)))

    def log2_martingale_bits(self) -> float:
        """Current `log2 M_t` (bits)."""
        return self.log_martingale_nats() / math.log(2.0)

    def first_crossing_step(self, alpha: float = 0.02) -> Optional[int]:
        """Exact first step `tau` at which `M_tau >= 1 / alpha`, or `None` if never crossed.

        Strictly pure (zero state mutation; querying one `alpha` never affects another `alpha`).
        """
        thresh = math.log(1.0 / max(float(alpha), 1e-12))
        for step, val in self._max_ladder:
            if val >= thresh:
                return int(step)
        return None

    def hard_ville_triggered(self, alpha: float = 0.02) -> bool:
        """True iff `max_{1 <= tau <= t} M_tau >= 1 / alpha` (exact anytime Ville event).

        Strictly pure: querying one `alpha` never mutates internal state or contaminates another `alpha`.
        """
        thresh = math.log(1.0 / max(float(alpha), 1e-12))
        return bool(self.max_log_martingale_nats_ >= thresh)

    def bayes_shift_weight(self, prior_shift: float = 0.02) -> float:
        """Exact causal Bayesian posterior probability of shift `P(H_1 | F_t)`."""
        pi = max(1e-9, min(1.0 - 1e-9, float(prior_shift)))
        log_odds = math.log(pi / (1.0 - pi)) + self.log_martingale_nats()
        return float(1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, log_odds)))))

    def posterior_alt_weights(self) -> np.ndarray:
        """Normalized Bayesian posterior weights across the `K` alternatives inside `H_1`."""
        z = self.log_prior + self.cum_log_lr
        z -= float(np.max(z))
        e = np.exp(z)
        return e / float(np.sum(e))


class UniversalVilleShiftGate:
    """Verified 2-branch (K-regime + causal-TTT) bit-domain convenience wrapper over
    `UniversalVilleSwitch`.

    Mathematically identical to `UniversalVilleSwitch(n_alts=2, prior_weights=[1 - w, w])`
    for `0 < w < 1`, and degenerates cleanly to the single active branch when `w in {0, 1}`.
    """

    def __init__(self, alpha: float = 0.02, mix_weight: float = 0.5) -> None:
        if not (0.0 < float(alpha) < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not (0.0 <= float(mix_weight) <= 1.0):
            raise ValueError(f"mix_weight must be in [0, 1], got {mix_weight}")
        self.alpha = float(alpha)
        self.mix_weight = float(mix_weight)
        self.threshold_bits = float(math.log2(1.0 / self.alpha))
        self._switch: Optional[UniversalVilleSwitch] = (
            UniversalVilleSwitch(n_alts=2, prior_weights=[1.0 - self.mix_weight, self.mix_weight])
            if 0.0 < self.mix_weight < 1.0
            else None
        )
        self.reset()

    def reset(self) -> None:
        self.t: int = 0
        self.log2_m_regime: float = 0.0
        self.log2_m_ttt: float = 0.0
        self.triggered: bool = False
        self.trigger_step: Optional[int] = None
        if self._switch is not None:
            self._switch.reset()

    @property
    def log2_e_value(self) -> float:
        if self._switch is not None:
            return self._switch.log2_martingale_bits()
        return self.log2_m_regime if self.mix_weight <= 0.0 else self.log2_m_ttt

    def update(self, log2_lr_regime: float, log2_lr_ttt: float = 0.0) -> Dict[str, Any]:
        """Advance one strictly causal step with per-step log2 likelihood-ratio increments."""
        self.t += 1
        self.log2_m_regime += float(log2_lr_regime)
        self.log2_m_ttt += float(log2_lr_ttt)
        if self._switch is not None:
            ev_bits = self._switch.update_log2_lr([log2_lr_regime, log2_lr_ttt])
        else:
            ev_bits = self.log2_e_value
        if not self.triggered and ev_bits >= self.threshold_bits:
            self.triggered = True
            self.trigger_step = self.t
        return {
            "t": self.t,
            "log2_e_value": round(ev_bits, 4),
            "threshold_bits": round(self.threshold_bits, 4),
            "triggered": self.triggered,
            "trigger_step": self.trigger_step,
        }


class ReversePageCUSUM:
    """Zero-backlog reflected Page-CUSUM monitor for O(1) mechanism reversion (`DynamicReversibleITSA`).

    Starts at `S_0 = 0.0` upon mechanism activation (zero backlog from prior useful tenure `T`):
        `S_t = max(0, S_{t-1} + llr_bits_t - drift_bits)`.
    Triggers reversion once `S_t >= threshold_bits`.
    """

    def __init__(self, threshold_bits: float = 8.0, drift_bits: float = 0.25) -> None:
        if threshold_bits <= 0.0:
            raise ValueError(f"threshold_bits must be > 0, got {threshold_bits}")
        self.threshold_bits = float(threshold_bits)
        self.drift_bits = float(drift_bits)
        self.stat_bits: float = 0.0
        self.n_steps: int = 0

    def reset(self) -> None:
        self.stat_bits = 0.0
        self.n_steps = 0

    def update(self, llr_bits: float) -> bool:
        """Advance one step with log2 likelihood-ratio evidence (bits) favoring reversion."""
        self.n_steps += 1
        self.stat_bits = max(0.0, self.stat_bits + float(llr_bits) - self.drift_bits)
        return self.stat_bits >= self.threshold_bits


class ZeroLabelCollisionRouter:
    """Domain-agnostic zero-label inference-time collision router (Wall 4 + Law 3).

    Routes inputs between a fast Tier-0 predictor and a heavy Tier-1 solver using ONLY
    label-free geometric collision signals:
      1. Law 3 symmetric feature clash: `sum |c_j| - |sum c_j| = 2 * min(C_+, C_-)`,
      2. Unsupervised forbidden-context n-gram crater surprise,
      3. Tier-0 predictive entropy (bits) or uncertainty proxy.

    Thresholds are calibrated strictly on clean unlabeled validation inputs via a
    finite-sample conformal quantile so null abstention on clean inputs stays `<= alpha`.
    """

    def __init__(self, ngram_n: int = 3, smooth: float = 0.5) -> None:
        self.ngram_n = max(1, int(ngram_n))
        self.smooth = float(smooth)
        self.ngram_counts_: Dict[Tuple[Any, ...], int] = {}
        self.ctx_counts_: Dict[Tuple[Any, ...], int] = {}
        self.vocab_size_: int = 1
        self.signal_stats_: Dict[str, Tuple[float, float]] = {}
        self.signal_weights_: Dict[str, float] = {}
        self.threshold_: Optional[float] = None
        self.alpha_: float = 0.05

    @staticmethod
    def score_clash(feature_contribs: Any) -> np.ndarray:
        """Exact Law 3 symmetric clash score: `sum(|c_j|) - |sum(c_j)| == 2*min(C_+, C_-)`."""
        c = np.asarray(feature_contribs, dtype=np.float64)
        if c.ndim == 1:
            c = c[None, :]
        return np.sum(np.abs(c), axis=-1) - np.abs(np.sum(c, axis=-1))

    @staticmethod
    def score_predictive_entropy(probs: Any) -> np.ndarray:
        """Shannon entropy in bits for binary `(N,)` or multiclass `(N, C)` probabilities."""
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim == 1:
            p1 = np.clip(p, 1e-12, 1.0 - 1e-12)
            p0 = 1.0 - p1
            return -(p1 * np.log2(p1) + p0 * np.log2(p0))
        pc = np.clip(p, 1e-12, 1.0)
        pc = pc / np.maximum(np.sum(pc, axis=-1, keepdims=True), 1e-12)
        return -np.sum(pc * np.log2(pc), axis=-1)

    def fit_ngrams(self, train_sequences: Sequence[Sequence[Any]]) -> "ZeroLabelCollisionRouter":
        """Fit unsupervised n-gram context counts on clean training sequences (zero labels)."""
        n = self.ngram_n
        ng: Dict[Tuple[Any, ...], int] = {}
        cc: Dict[Tuple[Any, ...], int] = {}
        vocab = set()
        for seq in train_sequences:
            s = list(seq)
            vocab.update(s)
            if len(s) < n:
                continue
            for i in range(len(s) - n + 1):
                gram = tuple(s[i : i + n])
                ctx = gram[:-1]
                ng[gram] = ng.get(gram, 0) + 1
                cc[ctx] = cc.get(ctx, 0) + 1
        self.ngram_counts_ = ng
        self.ctx_counts_ = cc
        self.vocab_size_ = max(len(vocab), 2)
        return self

    def score_autoseed_crater(
        self,
        sequences: Sequence[Sequence[Any]],
        agg: str = "max",
    ) -> np.ndarray:
        """Unsupervised negative-shoulder / forbidden-context crater surprise in bits."""
        if not self.ngram_counts_:
            raise RuntimeError("Call fit_ngrams(train_sequences) before score_autoseed_crater().")
        n = self.ngram_n
        v = float(self.vocab_size_)
        sm = self.smooth
        scores = np.zeros(len(sequences), dtype=np.float64)
        for idx, seq in enumerate(sequences):
            s = list(seq)
            if len(s) < n:
                scores[idx] = 0.0
                continue
            surprises = []
            for i in range(len(s) - n + 1):
                gram = tuple(s[i : i + n])
                ctx = gram[:-1]
                c_g = float(self.ngram_counts_.get(gram, 0))
                c_ctx = float(self.ctx_counts_.get(ctx, 0))
                p_hat = (c_g + sm) / (c_ctx + sm * v)
                surprises.append(-math.log2(max(p_hat, 1e-12)))
            if agg == "mean":
                scores[idx] = float(np.mean(surprises))
            elif agg == "sum":
                scores[idx] = float(np.sum(surprises))
            else:
                scores[idx] = float(np.max(surprises))
        return scores

    def combine_signals(
        self,
        signals: Dict[str, Any],
        weights: Optional[Dict[str, float]] = None,
        fit_stats: bool = False,
    ) -> np.ndarray:
        """Standardize and linearly combine zero-label collision signals using calibration stats."""
        if not signals:
            raise ValueError("signals dict must be non-empty")
        keys = list(signals.keys())
        if fit_stats:
            self.signal_stats_ = {}
            self.signal_weights_ = dict(weights) if weights is not None else {k: 1.0 for k in keys}
            for k in keys:
                arr = np.asarray(signals[k], dtype=np.float64).ravel()
                med = float(np.median(arr))
                mad = float(np.median(np.abs(arr - med)))
                scale = 1.4826 * mad if mad > 1e-9 else float(np.std(arr))
                if scale < 1e-9:
                    scale = 1.0
                self.signal_stats_[k] = (med, scale)
        w_map = weights if weights is not None else self.signal_weights_
        out = None
        for k in keys:
            arr = np.asarray(signals[k], dtype=np.float64).ravel()
            med, scale = self.signal_stats_.get(k, (0.0, 1.0))
            z = (arr - med) / scale
            w = float(w_map.get(k, 1.0))
            out = w * z if out is None else out + w * z
        assert out is not None
        return out

    def fit_calibration(self, clean_scores: Any, alpha: float = 0.05) -> float:
        """Set finite-sample conformal abstention threshold on clean calibration scores (zero labels)."""
        s = np.asarray(clean_scores, dtype=np.float64).ravel()
        if len(s) == 0:
            raise ValueError("clean_scores must be non-empty")
        a = float(alpha)
        if not (0.0 < a < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {a}")
        self.alpha_ = a
        n = len(s)
        q = min(1.0, math.ceil((n + 1) * (1.0 - a)) / float(n))
        self.threshold_ = float(np.quantile(s, q, method="higher" if q < 1.0 else "linear"))
        return self.threshold_

    def route(self, scores: Any, budget: Optional[float] = None) -> np.ndarray:
        """Return boolean escalation mask (True => escalate to Tier-1 solver)."""
        s = np.asarray(scores, dtype=np.float64).ravel()
        n = len(s)
        if n == 0:
            return np.zeros(0, dtype=bool)
        if budget is not None:
            b = float(budget)
            if b <= 0.0:
                return np.zeros(n, dtype=bool)
            if b >= 1.0:
                return np.ones(n, dtype=bool)
            k = max(1, min(n, int(round(b * n))))
            idx = np.argsort(s, kind="mergesort")[::-1][:k].copy()
            mask = np.zeros(n, dtype=bool)
            mask[idx] = True
            return mask
        if self.threshold_ is None:
            raise RuntimeError("Call fit_calibration(clean_scores, alpha) or specify budget.")
        return s > self.threshold_


__all__ = [
    "ReversePageCUSUM",
    "UniversalVilleShiftGate",
    "UniversalVilleSwitch",
    "ZeroLabelCollisionRouter",
]
