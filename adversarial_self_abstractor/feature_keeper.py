#!/usr/bin/env python3
"""Feature-Keeper Self-Abstraction Engine for `adversarial_self_abstractor`.

Implements the MaxEnt Feature-Keeper theory formalized in `FEATURE_KEEPER_THEORY.md`
and `particular/music_demo/proofs/WormholeTheory.lean` (Part 7):

1. `MaxEntFeatureKeeper`:
   Exact exponential-family Boltzmann Feature-Keeper Q_l(z) over discrete binary states
   z in {0, 1}^d (exact partition function for d <= 14). Iteratively peels:
     Level 1 (marginals) -> Level 2 (epistatic pairs, automatically cancelling independent pairs!)
     -> Level 3 (higher-order interactions),
   stopping automatically at the exact conformal Feature-Keeper FWER + MDL floor.
   Exposes `.rebuild(n_samples)` (novel typical draws from Q_{L*}) and `.score_individuality(z)`.

2. `CausalFeatureKeeper`:
   Exact O(N) autoregressive MaxEnt Feature-Keeper Q_l(x_t | x_{<t}) for 1D discrete sequences
   (DNA genomes, musical interval/rhythm streams, symbolic events) with Z = 1 per token and
   zero MCMC mixing traps. Peels contiguous & dyadic-gapped causal rules via exact conditional
   Feature-Keeper conformal CMI + Joint Convex Back-Solve + Val-MDL stopping.
   Exposes `.rebuild(n_samples, length)` (brand-new synthetic pieces in the learned style/grammar),
   `.entropy_bits_per_symbol(seqs)`, `.score_individuality(seq)`, and `.two_sample_audit(...)`.

3. `FeatureKeeperProposerBridge`:
   Drop-in supervised integration hook for `proposer_router.py` / `fqw_engine.py` / `minloop_san_solver.py`.
   Wraps ANY current predictor G^(l) as an exact O(N) conditional Feature-Keeper null
   (residual-permutation for regression; exact conditional Bernoulli/Categorical for classification)
   to screen candidate features/proposals before expensive refinement and certify stopping.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize


def _softmax(lg: np.ndarray) -> np.ndarray:
    mx = np.max(lg, axis=-1, keepdims=True)
    ex = np.exp(lg - mx)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def _conformal_quantile(vals: np.ndarray, alpha: float) -> float:
    s = np.sort(np.asarray(vals, dtype=np.float64))
    n = len(s)
    if n == 0:
        return 0.0
    q_idx = min(n - 1, max(0, int(math.ceil((n + 1) * (1.0 - alpha))) - 1))
    return float(s[q_idx])


# =============================================================================
# 1. Exact MaxEnt Feature-Keeper for Discrete / Epistatic Worlds (z in {0,1}^d)
# =============================================================================

class MaxEntFeatureKeeper:
    """Exact Boltzmann Feature-Keeper Q_l(z) = exp(sum_{j in F_l} theta_j phi_j(z)) / Z(theta)
    over z in {0, 1}^d (exact enumeration for d <= 14).

    Automatically cancels affine shadows and independent pairs (Theorem 2 in
    FEATURE_KEEPER_THEORY.md) so Layer 2 isolates ONLY genuine epistasis (both Type-I
    cooperative/antagonistic pairs and Type-II pure XOR dimers).
    """

    def __init__(self, d: int, max_order: int = 2, l2_reg: float = 1e-3):
        if d > 14:
            raise ValueError(f"Exact enumeration supports d <= 14, got d={d}")
        self.d = int(d)
        self.max_order = int(max_order)
        self.l2_reg = float(l2_reg)

        # Enumerate all 2^d binary states
        n_states = 1 << self.d
        idx = np.arange(n_states, dtype=np.int64)
        self.states = ((idx[:, None] >> np.arange(self.d - 1, -1, -1)) & 1).astype(np.float64)

        # Build candidate feature catalog up to max_order (monomers, pairs, triples)
        self.feat_tuples: List[Tuple[int, ...]] = []
        self.feat_names: List[str] = []
        cols = []
        for i in range(self.d):
            self.feat_tuples.append((i,))
            self.feat_names.append(f"x{i}")
            cols.append(self.states[:, i])
        if self.max_order >= 2:
            for i in range(self.d):
                for j in range(i + 1, self.d):
                    self.feat_tuples.append((i, j))
                    self.feat_names.append(f"x{i}*x{j}")
                    cols.append(self.states[:, i] * self.states[:, j])
        if self.max_order >= 3:
            for i in range(self.d):
                for j in range(i + 1, self.d):
                    for k in range(j + 1, self.d):
                        self.feat_tuples.append((i, j, k))
                        self.feat_names.append(f"x{i}*x{j}*x{k}")
                        cols.append(self.states[:, i] * self.states[:, j] * self.states[:, k])
        self.Phi_states = np.stack(cols, axis=1).astype(np.float64)  # (2^d, M)

        self.active_ids: List[int] = []
        self.theta = np.zeros(0, dtype=np.float64)
        self.probs = np.full(n_states, 1.0 / float(n_states), dtype=np.float64)
        self.history: List[Dict[str, object]] = []
        self.stop_reason: str = "unfitted"

    def eval_features(self, Z: np.ndarray) -> np.ndarray:
        Z = np.asarray(Z, dtype=np.float64)
        cols = []
        for tup in self.feat_tuples:
            c = np.ones(len(Z), dtype=np.float64)
            for idx in tup:
                c = c * Z[:, idx]
            cols.append(c)
        return np.stack(cols, axis=1)

    def _fit_theta(self, emp_means: np.ndarray, active_ids: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        if not active_ids:
            n_s = len(self.states)
            return np.zeros(0, dtype=np.float64), np.full(n_s, 1.0 / float(n_s), dtype=np.float64)
        A = self.Phi_states[:, active_ids]  # (2^d, K)
        t_emp = emp_means[list(active_ids)]

        def fg(th):
            lg = A @ th
            mx = float(np.max(lg))
            ex = np.exp(lg - mx)
            z = float(np.sum(ex))
            p = ex / z
            log_z = mx + math.log(z)
            # Negative log-likelihood + L2 regularization: log Z(th) - th . t_emp + 0.5*l2*||th||^2
            loss = log_z - float(np.dot(th, t_emp)) + 0.5 * self.l2_reg * float(np.dot(th, th))
            grad = (p @ A) - t_emp + self.l2_reg * th
            return loss, grad

        opt = minimize(fg, np.zeros(len(active_ids), dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 120})
        th = opt.x
        lg = A @ th
        lg -= np.max(lg)
        ex = np.exp(lg)
        return th, ex / np.sum(ex)

    def entropy_bits(self) -> float:
        p = np.clip(self.probs, 1e-15, 1.0)
        return float(-np.sum(p * np.log2(p)))

    def nll_bits_per_sample(self, Z: np.ndarray) -> float:
        Z_int = np.asarray(Z, dtype=np.int64)
        powers = (1 << np.arange(self.d - 1, -1, -1, dtype=np.int64))
        sids = Z_int @ powers
        p = np.clip(self.probs[sids], 1e-15, 1.0)
        return float(-np.mean(np.log2(p)))

    def rebuild(self, n_samples: int, seed: int = 0) -> np.ndarray:
        """Sample brand-new synthetic instances from the current MaxEnt Feature-Keeper Q_l."""
        rng = np.random.default_rng(seed)
        sids = rng.choice(len(self.states), size=int(n_samples), replace=True, p=self.probs)
        return self.states[sids].copy()

    def score_individuality(self, z: np.ndarray) -> Dict[str, object]:
        """Measure pointwise surprisal above H(Q_l) and per-feature z-scores for a single state z."""
        z_arr = np.asarray(z, dtype=np.float64).reshape(1, self.d)
        nll = self.nll_bits_per_sample(z_arr)
        ent = self.entropy_bits()
        phi_z = self.eval_features(z_arr)[0]
        mu_q = self.probs @ self.Phi_states
        var_q = np.maximum((self.probs @ (self.Phi_states ** 2)) - mu_q ** 2, 1e-8)
        z_scores = (phi_z - mu_q) / np.sqrt(var_q)
        return dict(
            surprisal_bits=round(nll, 4),
            entropy_bits=round(ent, 4),
            individuality_excess_bits=round(nll - ent, 4),
            feature_z_scores={self.feat_names[i]: round(float(z_scores[i]), 3) for i in self.active_ids},
        )

    def fit(
        self,
        Z_tr: np.ndarray,
        Z_va: Optional[np.ndarray] = None,
        max_layers: int = 6,
        per_layer_k: int = 3,
        n_null: int = 39,
        alpha: float = 0.05,
        rule_cost_bits: float = 2.0,
        hierarchical_orders: bool = True,
        seed: int = 0,
    ) -> "MaxEntFeatureKeeper":
        """Iterative MaxEnt Feature-Keeper self-abstraction with conformal FWER + Val-MDL stopping.

        When `hierarchical_orders=True` (default), Layer 1 screens order-1 marginals first so
        Q_1 keeps all main effects before Layer 2+ screens order-2 epistatic pairs (making
        Theorem 2 independent-pair cancellation explicit).
        """
        Z_tr = np.asarray(Z_tr, dtype=np.float64)
        N = len(Z_tr)
        Phi_tr = self.eval_features(Z_tr)
        emp_means = np.mean(Phi_tr, axis=0)
        M = Phi_tr.shape[1]

        self.active_ids = []
        self.theta, self.probs = self._fit_theta(emp_means, [])
        self.history = []
        self.stop_reason = "max_layers_reached"
        best_va_bits = self.nll_bits_per_sample(Z_va) if Z_va is not None else math.inf

        rng = np.random.default_rng(seed)
        cur_max_order = 1 if hierarchical_orders else self.max_order

        for layer in range(1, max_layers + 1):
            q_means = self.probs @ self.Phi_states
            q_vars = np.maximum((self.probs @ (self.Phi_states ** 2)) - q_means ** 2, 1e-8)

            # Restrict candidates to current abstraction order (escalate when current order exhausted)
            def _score_order(ord_cap: int):
                eligible = np.array([len(t) <= ord_cap for t in self.feat_tuples], dtype=bool)
                for idx in self.active_ids:
                    eligible[idx] = False
                exc = emp_means - q_means
                # Exact 1-step Fisher KL gain in bits: N * (E_P[phi] - E_Q[phi])^2 / (2 ln 2 * Var_Q[phi])
                gain_bits = np.where(eligible, (N * exc * exc) / (2.0 * q_vars * math.log(2.0)), 0.0)

                # Conformal Feature-Keeper null: draw n_null synthetic datasets of size N from Q_{l-1}
                null_max = np.zeros(n_null, dtype=np.float64)
                for r in range(n_null):
                    sids = rng.choice(len(self.states), size=N, replace=True, p=self.probs)
                    null_means = np.mean(self.Phi_states[sids], axis=0)
                    ne = null_means - q_means
                    ng = np.where(eligible, (N * ne * ne) / (2.0 * q_vars * math.log(2.0)), 0.0)
                    null_max[r] = float(np.max(ng)) if np.any(eligible) else 0.0
                fl = _conformal_quantile(null_max, alpha)
                rtax = math.log2(layer * (layer + 1))
                net = gain_bits - (fl + rtax + rule_cost_bits)
                net[~eligible] = -1e18
                return gain_bits, net, fl, rtax

            gain_bits, net, fl, rtax = _score_order(cur_max_order)
            picked = [int(i) for i in np.argsort(-net) if net[i] > 0.0][:per_layer_k]

            # If current order hit the Feature-Keeper floor, escalate to next abstraction order!
            while not picked and cur_max_order < self.max_order:
                cur_max_order += 1
                gain_bits, net, fl, rtax = _score_order(cur_max_order)
                picked = [int(i) for i in np.argsort(-net) if net[i] > 0.0][:per_layer_k]

            if not picked:
                self.stop_reason = f"feature_keeper_floor_at_layer_{layer}"
                break

            cand_ids = self.active_ids + picked
            cand_th, cand_p = self._fit_theta(emp_means, cand_ids)

            if Z_va is not None:
                old_p = self.probs
                self.probs = cand_p
                va_bits = self.nll_bits_per_sample(Z_va)
                self.probs = old_p
                if va_bits >= best_va_bits - 1e-4:
                    self.stop_reason = f"val_mdl_floor_at_layer_{layer}"
                    break
                best_va_bits = va_bits
            else:
                va_bits = math.inf

            self.active_ids, self.theta, self.probs = cand_ids, cand_th, cand_p
            self.history.append(dict(
                layer=layer,
                order_cap=cur_max_order,
                added=[self.feat_names[i] for i in picked],
                n_active=len(self.active_ids),
                top_gain_bits=round(float(gain_bits[picked[0]]), 2),
                fk_floor_bits=round(float(fl + rtax + rule_cost_bits), 2),
                entropy_bits=round(self.entropy_bits(), 4),
                tr_nll_bits=round(self.nll_bits_per_sample(Z_tr), 4),
                va_nll_bits=round(va_bits, 4) if math.isfinite(va_bits) else None,
            ))

        return self


# =============================================================================
# 2. Exact O(N) Causal Autoregressive Feature-Keeper for 1D Sequences
# =============================================================================

@dataclass(frozen=True)
class CausalRule:
    """Causal rule firing when every `(lag, val)` in `conds` holds, targeting token `target`."""
    conds: Tuple[Tuple[int, int], ...]  # sorted tuple of (lag >= 1, token_val)
    target: int
    name: str
    cost_bits: float


class CausalFeatureKeeper:
    """Exact O(N) Autoregressive MaxEnt Feature-Keeper Q_l(x_t | x_{<t}) for 1D sequences
    (DNA genomes, musical interval streams, discrete event sequences).

    - Exact partition function Z = 1 per token -> ZERO MCMC mixing traps!
    - Screens contiguous (lags 1..2) + dyadic gapped (lags in `dyadic_lags`) causal rules
      against exact conditional Feature-Keeper draws x_t* ~ Q_{l-1}(. | x_{<t}) with
      conformal finite-sample FWER + telescoping Kraft round tax + Joint L-BFGS Back-Solve.
    - Exposes `.rebuild(n_samples, length)` to generate brand-new pieces from Q_{L*} and
      `.score_individuality(seq)` to isolate what makes a specific held-out sequence special.
    """

    def __init__(
        self,
        vocab_size: int,
        token_names: Optional[Sequence[str]] = None,
        single_lags: Sequence[int] = (1, 2, 3, 4, 6, 8),
        pair_lags: Sequence[Tuple[int, int]] = ((1, 2), (1, 3), (2, 3), (1, 4), (3, 6)),
        l2_reg: float = 1e-4,
    ):
        self.V = int(vocab_size)
        self.token_names = list(token_names) if token_names is not None else [str(i) for i in range(self.V)]
        self.single_lags = tuple(sorted(set(int(d) for d in single_lags)))
        self.pair_lags = tuple((int(a), int(b)) for a, b in pair_lags)
        self.max_lag = max(list(self.single_lags) + [max(p) for p in self.pair_lags] + [1])
        self.l2_reg = float(l2_reg)

        self.bias = np.zeros(self.V, dtype=np.float64)
        self.rules: List[CausalRule] = []
        self.weights = np.zeros(0, dtype=np.float64)
        self.history: List[Dict[str, object]] = []
        self.stop_reason: str = "unfitted"

    def _flatten_contexts(self, seqs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (ctx: (N_pos, max_lag) where ctx[:, d-1] = x_{t-d}, y: (N_pos,) = x_t)."""
        ctxs, ys = [], []
        L0 = self.max_lag
        for s in seqs:
            arr = np.asarray(s, dtype=np.int64)
            if len(arr) <= L0:
                continue
            n = len(arr) - L0
            C = np.empty((n, L0), dtype=np.int64)
            for d in range(1, L0 + 1):
                C[:, d - 1] = arr[L0 - d:len(arr) - d]
            ctxs.append(C)
            ys.append(arr[L0:])
        return np.vstack(ctxs), np.concatenate(ys)

    def _build_candidate_catalog(self, ctx_tr: np.ndarray, min_count: int = 20) -> Tuple[List[CausalRule], np.ndarray]:
        """Build candidate causal rules (order-1 lag rules + order-2 contiguous/dyadic-gapped rules)
        as a compact indicator matrix `H: (N_pos, M_cond)` paired with `(cond_id, target)`."""
        N = len(ctx_tr)
        cond_list: List[Tuple[Tuple[int, int], ...]] = []
        cond_names: List[str] = []
        cond_costs: List[float] = []
        cond_masks: List[np.ndarray] = []

        # Order-1 single-lag conditions (both contiguous d=1 and dyadic gapped d=2,3,4,6,8)
        for d in self.single_lags:
            col = ctx_tr[:, d - 1]
            for v in range(self.V):
                m = (col == v)
                if int(m.sum()) >= min_count:
                    cond_list.append(((d, v),))
                    cond_names.append(f"t-{d}={self.token_names[v]}")
                    cond_costs.append(math.log2(len(self.single_lags) * self.V * self.V) + 5.0)
                    cond_masks.append(m)

        # Order-2 pair-lag conditions (contiguous (1,2) and gapped/periodic (1,3), (2,3), (1,4), (3,6))
        for d1, d2 in self.pair_lags:
            c1, c2 = ctx_tr[:, d1 - 1], ctx_tr[:, d2 - 1]
            codes = c1 * self.V + c2
            counts = np.bincount(codes, minlength=self.V * self.V)
            for code in np.where(counts >= min_count)[0]:
                v1, v2 = divmod(int(code), self.V)
                m = (codes == code)
                cond_list.append(((d1, v1), (d2, v2)))
                cond_names.append(f"(t-{d1}={self.token_names[v1]},t-{d2}={self.token_names[v2]})")
                cond_costs.append(math.log2(len(self.pair_lags) * (self.V ** 3)) + 5.0)
                cond_masks.append(m)

        return (cond_list, cond_names, cond_costs), np.stack(cond_masks, axis=1).astype(np.float64)

    def _eval_rule_masks(self, ctx: np.ndarray, rules: Sequence[CausalRule]) -> np.ndarray:
        N = len(ctx)
        if not rules:
            return np.zeros((N, 0), dtype=np.float64)
        M = np.ones((N, len(rules)), dtype=np.float64)
        for j, r in enumerate(rules):
            for d, v in r.conds:
                M[:, j] *= (ctx[:, d - 1] == v)
        return M

    def _compute_logits(self, ctx: np.ndarray, rules: Sequence[CausalRule], weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
        N = len(ctx)
        lg = np.broadcast_to(bias[None, :], (N, self.V)).copy()
        if len(rules) == 0:
            return lg
        M = self._eval_rule_masks(ctx, rules)
        for j, r in enumerate(rules):
            lg[:, r.target] += weights[j] * M[:, j]
        return lg

    def _joint_back_solve(self, ctx: np.ndarray, y: np.ndarray, rules: Sequence[CausalRule]) -> Tuple[np.ndarray, np.ndarray]:
        N = len(y)
        K = len(rules)
        M = self._eval_rule_masks(ctx, rules)
        targets = np.array([r.target for r in rules], dtype=np.int64)
        ar = np.arange(N)

        # Initialize bias from empirical log-probs
        cnts = np.bincount(y, minlength=self.V).astype(np.float64) + 0.5
        b0 = np.log(cnts / cnts.sum())
        b0 -= b0.mean()
        if K == 0:
            return np.zeros(0, dtype=np.float64), b0

        def fg(params):
            w = params[:K]
            b = params[K:]
            lg = np.broadcast_to(b[None, :], (N, self.V)).copy()
            for j in range(K):
                lg[:, targets[j]] += w[j] * M[:, j]
            mx = np.max(lg, axis=1, keepdims=True)
            ex = np.exp(lg - mx)
            s_ex = np.sum(ex, axis=1, keepdims=True)
            p = ex / s_ex
            lse = mx[:, 0] + np.log(s_ex[:, 0])
            loss = float(np.mean(lse - lg[ar, y])) + 0.5 * self.l2_reg * float(np.dot(w, w))
            diff = p
            diff[ar, y] -= 1.0
            diff /= float(N)
            gw = np.empty(K, dtype=np.float64)
            for j in range(K):
                gw[j] = float(np.dot(M[:, j], diff[:, targets[j]])) + self.l2_reg * w[j]
            gb = np.sum(diff, axis=0)
            return loss, np.concatenate([gw, gb])

        x0 = np.concatenate([np.zeros(K, dtype=np.float64), b0])
        opt = minimize(fg, x0, jac=True, method="L-BFGS-B", options={"maxiter": 80})
        return opt.x[:K], opt.x[K:]

    def nll_bits_per_symbol(self, seqs: Sequence[np.ndarray]) -> float:
        ctx, y = self._flatten_contexts(seqs)
        lg = self._compute_logits(ctx, self.rules, self.weights, self.bias)
        mx = np.max(lg, axis=1, keepdims=True)
        lse = mx[:, 0] + np.log(np.sum(np.exp(lg - mx), axis=1))
        return float(np.mean(lse - lg[np.arange(len(y)), y])) / math.log(2.0)

    def conditional_entropy_bits(self, seqs: Sequence[np.ndarray]) -> float:
        """Mean conditional entropy H(Q_{L*}(x_t | x_{<t})) in bits/symbol on `seqs`."""
        ctx, _ = self._flatten_contexts(seqs)
        lg = self._compute_logits(ctx, self.rules, self.weights, self.bias)
        p = np.clip(_softmax(lg), 1e-15, 1.0)
        return float(-np.mean(np.sum(p * np.log2(p), axis=1)))

    def rebuild(self, n_samples: int, length: int, seed: int = 0) -> List[np.ndarray]:
        """Exact O(N) ancestral sampling from the Feature-Keeper Q_{L*}:
        generates brand-new synthetic sequences obeying all discovered layers!"""
        rng = np.random.default_rng(seed)
        p0 = _softmax(self.bias)
        out = np.zeros((int(n_samples), int(length)), dtype=np.int64)
        # Seed initial max_lag positions from base prior p0
        for t in range(min(self.max_lag, length)):
            out[:, t] = rng.choice(self.V, size=n_samples, p=p0)

        # Pre-index active rules for fast vectorized step-by-step sampling
        for t in range(self.max_lag, length):
            lg = np.broadcast_to(self.bias[None, :], (n_samples, self.V)).copy()
            for w_j, r in zip(self.weights, self.rules):
                m = np.ones(n_samples, dtype=bool)
                for d, v in r.conds:
                    m &= (out[:, t - d] == v)
                if np.any(m):
                    lg[m, r.target] += w_j
            probs = _softmax(lg)
            cdf = np.cumsum(probs, axis=1)
            cdf[:, -1] = 1.0
            u = rng.random((n_samples, 1))
            out[:, t] = np.clip(np.sum(u > cdf, axis=1), 0, self.V - 1)
        return [out[i].copy() for i in range(n_samples)]

    def score_individuality(self, seq: np.ndarray) -> Dict[str, object]:
        """Exact pointwise surprisal and deviation above H(Q_{L*}) for one held-out piece."""
        ctx, y = self._flatten_contexts([seq])
        lg = self._compute_logits(ctx, self.rules, self.weights, self.bias)
        p = np.clip(_softmax(lg), 1e-15, 1.0)
        ar = np.arange(len(y))
        nll = float(-np.mean(np.log2(p[ar, y])))
        ent = float(-np.mean(np.sum(p * np.log2(p), axis=1)))
        # Per-rule excess z-score on this single piece vs Q_{L*}
        M = self._eval_rule_masks(ctx, self.rules)
        rule_z = {}
        for j, r in enumerate(self.rules):
            obs = float(np.sum(M[:, j] * (y == r.target)))
            exp_q = float(np.sum(M[:, j] * p[:, r.target]))
            var_q = float(np.sum(M[:, j] * p[:, r.target] * (1.0 - p[:, r.target]))) + 1e-6
            rule_z[r.name] = round((obs - exp_q) / math.sqrt(var_q), 2)
        return dict(
            n_tokens=int(len(y)),
            nll_bits_per_sym=round(nll, 4),
            expected_entropy_bits=round(ent, 4),
            individuality_surprisal_bits=round(nll - ent, 4),
            top_rule_z=sorted(rule_z.items(), key=lambda kv: -abs(kv[1]))[:5],
        )

    def fit(
        self,
        seqs_tr: Sequence[np.ndarray],
        seqs_va: Optional[Sequence[np.ndarray]] = None,
        max_layers: int = 12,
        per_layer_k: int = 4,
        n_null: int = 39,
        alpha: float = 0.05,
        min_count: int = 20,
        prune_tol: float = 0.02,
        init_confounder: str = "composition",
        seed: int = 0,
    ) -> "CausalFeatureKeeper":
        """Peel causal laws via exact conditional Feature-Keeper conformal CMI + Joint Back-Solve.

        Parameters
        ----------
        init_confounder : {'composition', 'dinucleotide', 'none'}, default 'composition'
            Initial background structure kept in Q_0 before Layer-1 discovery:
            - ``'composition'`` (default): empirical unigram token prior.
            - ``'dinucleotide'``: pre-seeds all observed lag-1 transitions (``t-1=a -> b``)
              into Q_0 (matching `motifscan`'s dinucleotide feature-keeper null) so Layer 1
              screens strictly for excess beyond lag-1 / dinucleotide transitions.
            - ``'none'``: uniform base prior (zero initial bias).
        """
        if init_confounder not in ("composition", "dinucleotide", "none"):
            raise ValueError(
                f"Unknown init_confounder={init_confounder!r}; expected 'composition', 'dinucleotide', or 'none'"
            )
        ctx_tr, y_tr = self._flatten_contexts(seqs_tr)
        N = len(y_tr)
        ar = np.arange(N)
        (cond_list, cond_names, cond_costs), H_cond = self._build_candidate_catalog(ctx_tr, min_count=min_count)
        n_cond = len(cond_list)
        cost_mat = np.broadcast_to(np.asarray(cond_costs, dtype=np.float64)[:, None], (n_cond, self.V))

        # Initialize Q_0 according to `init_confounder`
        self.rules = []
        active_keys: Set[Tuple[int, int]] = set()
        if init_confounder == "none":
            self.weights = np.zeros(0, dtype=np.float64)
            self.bias = np.zeros(self.V, dtype=np.float64)
        elif init_confounder == "dinucleotide":
            for ci, cond in enumerate(cond_list):
                if len(cond) == 1 and cond[0][0] == 1:
                    for tc in range(self.V):
                        self.rules.append(
                            CausalRule(
                                conds=cond,
                                target=tc,
                                name=f"confounder:{cond_names[ci]}->{self.token_names[tc]}",
                                cost_bits=0.0,
                            )
                        )
                        active_keys.add((ci, tc))
            self.weights, self.bias = self._joint_back_solve(ctx_tr, y_tr, self.rules)
        else:
            self.weights, self.bias = self._joint_back_solve(ctx_tr, y_tr, [])

        n_confounder_rules = len(self.rules)
        self.history = []
        self.stop_reason = "max_layers_reached"
        best_va_nll = self.nll_bits_per_symbol(seqs_va) if seqs_va is not None else math.inf

        Y_oh = np.zeros((N, self.V), dtype=np.float64)
        Y_oh[ar, y_tr] = 1.0
        rng = np.random.default_rng(seed)

        for layer in range(1, max_layers + 1):
            lg_tr = self._compute_logits(ctx_tr, self.rules, self.weights, self.bias)
            p_tr = _softmax(lg_tr)
            R = Y_oh - p_tr  # (N, V)
            # Exact vectorized 1-step Fisher CMI across ALL (cond_i, target_c) simultaneously!
            G = H_cond.T @ R                          # (n_cond, V)
            F_info = H_cond.T @ (p_tr * (1.0 - p_tr)) + 1e-8
            cmi_bits = np.where(F_info > 1e-6, (G * G) / (2.0 * F_info * math.log(2.0)), 0.0)

            # Conformal Feature-Keeper null: draw x_t* ~ Q_{l-1}(. | x_{<t}) exactly!
            cdf = np.cumsum(p_tr, axis=1)
            cdf[:, -1] = 1.0
            null_max = np.zeros(n_null, dtype=np.float64)
            for k in range(n_null):
                u = rng.random((N, 1))
                y_star = np.clip(np.sum(u > cdf, axis=1), 0, self.V - 1)
                Ys = np.zeros((N, self.V), dtype=np.float64)
                Ys[ar, y_star] = 1.0
                Gn = H_cond.T @ (Ys - p_tr)
                cn = np.where(F_info > 1e-6, (Gn * Gn) / (2.0 * F_info * math.log(2.0)), 0.0)
                for ci, tc in active_keys:
                    cn[ci, tc] = 0.0
                null_max[k] = float(np.max(cn)) if n_cond > 0 else 0.0

            fl = _conformal_quantile(null_max, alpha)
            rtax = math.log2(layer * (layer + 1))
            net = cmi_bits - (fl + rtax + cost_mat)
            for ci, tc in active_keys:
                net[ci, tc] = -1e18

            # Pick up to per_layer_k distinct conditions clearing the conformal MDL floor
            flat_order = np.argsort(-net.ravel())
            picked_pairs: List[Tuple[int, int]] = []
            used_conds_this_layer: Set[int] = set()
            for flat_i in flat_order:
                ci, tc = divmod(int(flat_i), self.V)
                if net[ci, tc] <= 0.0:
                    break
                if (ci, tc) in active_keys or ci in used_conds_this_layer:
                    continue
                picked_pairs.append((ci, tc))
                used_conds_this_layer.add(ci)
                if len(picked_pairs) >= per_layer_k:
                    break

            if not picked_pairs:
                self.stop_reason = f"feature_keeper_floor_at_layer_{layer}"
                break

            new_rules = [
                CausalRule(
                    conds=cond_list[ci],
                    target=tc,
                    name=f"{cond_names[ci]}->{self.token_names[tc]}",
                    cost_bits=float(cond_costs[ci]),
                )
                for ci, tc in picked_pairs
            ]
            cand_rules = self.rules + new_rules
            cand_w, cand_b = self._joint_back_solve(ctx_tr, y_tr, cand_rules)

            # Explaining-away pruning (never prune protected Q_0 confounder rules)
            n_pruned = 0
            if prune_tol > 0.0 and len(cand_rules) > n_confounder_rules + per_layer_k:
                keep = [
                    j for j in range(len(cand_rules))
                    if j < n_confounder_rules or abs(cand_w[j]) >= prune_tol
                ]
                n_pruned = len(cand_rules) - len(keep)
                if n_pruned > 0 and keep:
                    cand_rules = [cand_rules[j] for j in keep]
                    cand_w, cand_b = self._joint_back_solve(ctx_tr, y_tr, cand_rules)

            va_nll = math.inf
            if seqs_va is not None:
                old_r, old_w, old_b = self.rules, self.weights, self.bias
                self.rules, self.weights, self.bias = cand_rules, cand_w, cand_b
                va_nll = self.nll_bits_per_symbol(seqs_va)
                self.rules, self.weights, self.bias = old_r, old_w, old_b
                if va_nll >= best_va_nll - 1e-4:
                    self.stop_reason = f"val_mdl_floor_at_layer_{layer}"
                    break
                best_va_nll = va_nll

            self.rules, self.weights, self.bias = cand_rules, cand_w, cand_b
            for pair in picked_pairs:
                active_keys.add(pair)
            top_ci, top_tc = picked_pairs[0]
            self.history.append(dict(
                layer=layer,
                n_rules=len(self.rules),
                n_pruned=n_pruned,
                added=[r.name for r in new_rules],
                top_cmi_bits=round(float(cmi_bits[top_ci, top_tc]), 2),
                fk_floor_bits=round(float(fl + rtax), 2),
                tr_nll_bits=round(self.nll_bits_per_symbol(seqs_tr), 4),
                va_nll_bits=round(va_nll, 4) if math.isfinite(va_nll) else None,
                entropy_bits=round(self.conditional_entropy_bits(seqs_tr), 4),
            ))

        return self


# =============================================================================
# 3. Supervised Integration Bridge for `proposer_router.py` / Self-Abstractor
# =============================================================================

class FeatureKeeperProposerBridge:
    """Drop-in Tier-0.5 Feature-Keeper gate for supervised `adversarial_self_abstractor` loops.

    Wraps any current interpretable predictor G^(l) as an exact O(N) conditional Feature-Keeper
    null (`Y* = y_hat + perm(y - y_hat)` for regression; `Y* ~ Bernoulli(p)` for binary) and
    screens a candidate feature bank `Phi_tr: (N, M)` before paying expensive gradient-fitting
    cost in `proposer_router.py` / `fqw_engine.py` / `minloop_san_solver.py`.
    """

    def __init__(self, task: str = "regression", n_null: int = 39, alpha: float = 0.05):
        if task not in ("regression", "binary"):
            raise ValueError(f"Unsupported task={task!r}; expected 'regression' or 'binary'")
        self.task = task
        self.n_null = int(n_null)
        self.alpha = float(alpha)

    def screen_candidates(
        self,
        y_tr: np.ndarray,
        y_pred_tr: np.ndarray,
        Phi_tr: np.ndarray,
        feature_names: Optional[Sequence[str]] = None,
        round_idx: int = 1,
        rule_cost_bits: float = 0.0,
        top_k: int = 8,
        max_corr: float = 0.85,
        seed: int = 0,
    ) -> Dict[str, object]:
        """Screen candidate features against the conditional Feature-Keeper null of G^(l)."""
        y = np.asarray(y_tr, dtype=np.float64)
        Phi = np.asarray(Phi_tr, dtype=np.float64)
        N, M = Phi.shape
        names = list(feature_names) if feature_names is not None else [f"f{i}" for i in range(M)]
        if M == 0:
            return dict(accepted_ids=[], accepted_names=[], floor_bits=0.0, top_cmi_bits=0.0, stopped=True)

        rng = np.random.default_rng(seed + 97 * round_idx)
        rtax = math.log2(max(1, round_idx) * (max(1, round_idx) + 1))

        if self.task == "regression":
            r = y - np.asarray(y_pred_tr, dtype=np.float64)
            r = r - np.mean(r)
            sig2 = float(np.mean(r * r)) + 1e-12
            Phi_c = Phi - np.mean(Phi, axis=0, keepdims=True)
            norms = np.sqrt(np.mean(Phi_c * Phi_c, axis=0)) + 1e-12
            X = Phi_c / norms[None, :]
            g = r @ X
            denom = sig2 * float(N)
            cmi_bits = (g * g) / (2.0 * denom * math.log(2.0))

            null_max = np.zeros(self.n_null, dtype=np.float64)
            for k in range(self.n_null):
                gn = rng.permutation(r) @ X
                null_max[k] = float(np.max((gn * gn) / (2.0 * denom * math.log(2.0))))
        else:
            p = np.clip(np.asarray(y_pred_tr, dtype=np.float64), 1e-6, 1.0 - 1e-6)
            v = p * (1.0 - p)
            f_mean = (v @ Phi) / (float(np.sum(v)) + 1e-12)
            X = Phi - f_mean[None, :]
            fish = (v @ (X * X)) + 1e-8
            g = (y - p) @ X
            cmi_bits = np.where(fish > 1e-6, (g * g) / (2.0 * fish * math.log(2.0)), 0.0)

            p_const = bool(np.ptp(p) < 1e-9)
            null_max = np.zeros(self.n_null, dtype=np.float64)
            for k in range(self.n_null):
                y_star = rng.permutation(y) if p_const else (rng.random(N) < p).astype(np.float64)
                gn = (y_star - p) @ X
                cn = np.where(fish > 1e-6, (gn * gn) / (2.0 * fish * math.log(2.0)), 0.0)
                null_max[k] = float(np.max(cn))

        fl = _conformal_quantile(null_max, self.alpha)
        thr = fl + rtax + float(rule_cost_bits)
        net = cmi_bits - thr

        picked: List[int] = []
        X_norm = X / (np.linalg.norm(X, axis=0, keepdims=True) + 1e-12)
        for idx in np.argsort(-net):
            idx = int(idx)
            if net[idx] <= 0.0:
                break
            if picked and max_corr < 1.0:
                if float(np.max(np.abs(X_norm[:, picked].T @ X_norm[:, idx]))) > max_corr:
                    continue
            picked.append(idx)
            if len(picked) >= top_k:
                break

        return dict(
            accepted_ids=picked,
            accepted_names=[names[i] for i in picked],
            floor_bits=round(float(thr), 3),
            top_cmi_bits=round(float(np.max(cmi_bits)), 3),
            net_bits=net,
            stopped=(len(picked) == 0),
        )


# =============================================================================
# 4. Per-Layer Auto-Abstraction Gate (`Exact` vs `PWM` vs `Dyadic Coupled`)
# =============================================================================

def _pairwise_mi_bits(col_a: np.ndarray, col_b: np.ndarray, V: int) -> float:
    """Exact empirical mutual information I(X_a; X_b) in bits for discrete tokens in 0..V-1."""
    n = len(col_a)
    if n <= 1:
        return 0.0
    joint = np.bincount(col_a * V + col_b, minlength=V * V).reshape(V, V).astype(np.float64) / float(n)
    pa = joint.sum(axis=1, keepdims=True)
    pb = joint.sum(axis=0, keepdims=True)
    prod = pa * pb
    mask = (joint > 0.0) & (prod > 0.0)
    return float(np.sum(joint[mask] * np.log2(joint[mask] / prod[mask])))


def measure_positional_coupling(
    aligned_windows: np.ndarray,
    vocab_size: int,
    n_null: int = 39,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, object]:
    """Column-permutation test of positional independence (validity of product-measure PWM).

    Permuting each column `j = 0..W-1` independently destroys ALL inter-position coupling while
    preserving the exact per-position PWM marginals `p_j(x)`.
    - If `is_coupled == False`: positions factorize -> product-measure PWM is statistically valid.
    - If `is_coupled == True` with `|k - j| == 1`: adjacent coupling -> keep exact/dinuc rule.
    - If `is_coupled == True` with `|k - j| >= 2`: long-range coupling -> promote to dyadic pair!
    """
    W_arr = np.asarray(aligned_windows, dtype=np.int64)
    if W_arr.ndim != 2 or W_arr.shape[0] < 4 or W_arr.shape[1] < 2:
        return dict(
            is_coupled=False, peak_mi_bits=0.0, mi_floor_bits=0.0,
            peak_pair=(0, 0), suggested_family="pwm", n_windows=int(W_arr.shape[0]) if W_arr.ndim == 2 else 0,
        )
    H, W = W_arr.shape
    V = int(vocab_size)

    # Observed pairwise MI across all position pairs j < k
    pairs = [(j, k) for j in range(W) for k in range(j + 1, W)]
    obs_mis = [_pairwise_mi_bits(W_arr[:, j], W_arr[:, k], V) for j, k in pairs]
    best_idx = int(np.argmax(obs_mis))
    peak_mi = float(obs_mis[best_idx])
    peak_pair = pairs[best_idx]

    # Exact column-permutation null (exact PWM marginal preservation, zero inter-column coupling)
    rng = np.random.default_rng(seed)
    null_max = np.zeros(max(1, n_null), dtype=np.float64)
    perm_buf = W_arr.copy()
    for r in range(len(null_max)):
        for j in range(W):
            perm_buf[:, j] = W_arr[rng.permutation(H), j]
        null_max[r] = max(_pairwise_mi_bits(perm_buf[:, j], perm_buf[:, k], V) for j, k in pairs)

    mi_floor = _conformal_quantile(null_max, alpha)
    is_coupled = bool(peak_mi > mi_floor + 1e-6)
    if not is_coupled:
        suggested = "pwm"
    elif abs(peak_pair[1] - peak_pair[0]) == 1:
        suggested = "exact_coupled"
    else:
        suggested = "dyadic_pair"

    return dict(
        is_coupled=is_coupled,
        peak_mi_bits=round(peak_mi, 4),
        mi_floor_bits=round(mi_floor, 4),
        peak_pair=peak_pair,
        suggested_family=suggested,
        n_windows=H,
    )


class PerLayerAutoAbstractionGate:
    """Per-layer MDL + Positional-Coupling abstraction selector (Exact vs. PWM vs. Dyadic).

    Runs AT EVERY LAYER inside a Layer-Cake / Feature-Keeper loop with lossless raw-token
    pass-through so over-abstraction to a product-measure PWM can NEVER kill exact or
    long-range single-token correlations early.

    Each candidate abstraction `name -> (val_nll_bits, extra_model_bits)` competes strictly on
    Two-Part Val MDL (`val_nll_bits + extra_model_bits`), optionally annotated by
    `measure_positional_coupling` so callers can audit *why* a PWM was accepted or rejected.
    """

    def __init__(self, min_abstraction_gain_bits: float = 1.0):
        self.min_abstraction_gain_bits = float(min_abstraction_gain_bits)

    def select(
        self,
        candidates: Dict[str, Tuple[float, float]],
        baseline_val_nll_bits: float,
        coupling_info: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        """Select the strictly MDL-optimal abstraction family for the current layer.

        Parameters
        ----------
        candidates : dict[str, (val_nll_bits, model_cost_bits)]
            e.g. ``{"exact": (va_nll_ex, m_ex), "pwm": (va_nll_pwm, m_pwm), "dyadic": (va_nll_dy, m_dy)}``.
        baseline_val_nll_bits : float
            Validation NLL in bits *before* adding this layer.
        """
        if not candidates:
            return dict(chosen=None, accepted=False, net_mdl_gain_bits=0.0, scores={})

        scores = {}
        best_name, best_mdl = None, math.inf
        for name, (va_nll, m_bits) in candidates.items():
            tot = float(va_nll) + float(m_bits)
            gain = float(baseline_val_nll_bits) - tot
            scores[name] = dict(
                val_nll_bits=round(float(va_nll), 3),
                model_bits=round(float(m_bits), 2),
                total_mdl_bits=round(tot, 3),
                net_gain_bits=round(gain, 3),
            )
            if tot < best_mdl:
                best_mdl = tot
                best_name = name

        net_gain = float(baseline_val_nll_bits) - best_mdl
        accepted = bool(net_gain >= self.min_abstraction_gain_bits)
        # If both 'exact' and 'pwm' exist, record explicit Delta_MDL(PWM over Exact)
        delta_pwm_vs_exact = None
        if "exact" in scores and "pwm" in scores:
            delta_pwm_vs_exact = round(
                scores["exact"]["total_mdl_bits"] - scores["pwm"]["total_mdl_bits"], 3
            )
        return dict(
            chosen=(best_name if accepted else None),
            best_candidate=best_name,
            accepted=accepted,
            net_mdl_gain_bits=round(net_gain, 3),
            delta_pwm_vs_exact_bits=delta_pwm_vs_exact,
            coupling=coupling_info,
            scores=scores,
        )


def hypersphere_denoise_1edit(
    obs_counts: np.ndarray,
    null_counts: np.ndarray,
    is_separate_peak: Optional[np.ndarray] = None,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Conformal soft-thresholded 1-edit hypersphere subtraction ("pushing out noise"):
    ``denoised_m = max(0, (obs_m - bg_m) - tau_m)``, eliminating rectified ``+sqrt(B_1)``
    noise leakage in low dimensions and excluding colliding separate local maxima."""
    obs = np.asarray(obs_counts, dtype=np.float64).ravel()
    nulls = np.asarray(null_counts, dtype=np.float64)
    if nulls.ndim != 2 or nulls.shape[1] != len(obs):
        raise ValueError(f"null_counts must have shape (R, {len(obs)}), got {nulls.shape}")
    R, M = nulls.shape
    if M == 0:
        z = np.zeros(0, dtype=np.float64)
        return dict(denoised_counts=z, surviving_ids=[], tau_shell=z, z_tau=0.0,
                    n_zeroed=0, raw_mean_leaked_mass=0.0, denoised_mass=0.0)
    bg_mean = np.mean(nulls, axis=0)
    bg_sd = np.maximum(np.std(nulls, axis=0), 1e-6)
    excess = obs - bg_mean
    null_max_z = np.max((nulls - bg_mean[None, :]) / bg_sd[None, :], axis=1)
    z_tau = max(0.0, _conformal_quantile(null_max_z, alpha))
    tau_shell = z_tau * bg_sd
    denoised = np.maximum(0.0, excess - tau_shell)
    if is_separate_peak is not None:
        denoised = np.where(np.asarray(is_separate_peak, dtype=bool).ravel(), 0.0, denoised)
    surv = [int(i) for i in np.where(denoised > 0.0)[0]]
    return dict(
        denoised_counts=denoised,
        surviving_ids=surv,
        tau_shell=tau_shell,
        z_tau=round(z_tau, 4),
        n_zeroed=int(M - len(surv)),
        raw_mean_leaked_mass=round(float(np.sum(np.maximum(0.0, excess))), 4),
        denoised_mass=round(float(np.sum(denoised)), 4),
    )


def compress_feature_hypersphere(
    values: np.ndarray,
    null_values: Optional[np.ndarray] = None,
    se: Optional[np.ndarray] = None,
    alpha: float = 0.05,
    mode: str = "l1_soft",
) -> Dict[str, object]:
    """Universal conformal hypersphere noise-push-out compressor for extracted PWMs,
    Layer-Cake weights, or prototype deviations (`mode='l1_soft' | 'l2_ball'`)."""
    arr = np.asarray(values, dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.ravel()
    D = len(flat)
    if D == 0:
        return dict(compressed=arr.copy(), nonzero_mask=np.zeros(orig_shape, dtype=bool),
                    n_zeroed=0, n_nonzero=0, compression_ratio=1.0, tau=0.0)
    if null_values is not None:
        nv = np.asarray(null_values, dtype=np.float64).reshape(-1, D)
        if mode == "l2_ball":
            tau = _conformal_quantile(np.linalg.norm(nv, axis=1), alpha)
            v_norm = float(np.linalg.norm(flat))
            comp = flat * (max(0.0, 1.0 - tau / max(v_norm, 1e-12)) if v_norm > 0 else 0.0)
        elif mode == "l1_soft":
            sd = np.maximum(np.std(nv, axis=0), 1e-8)
            z_tau = _conformal_quantile(np.max(np.abs(nv) / sd[None, :], axis=1), alpha)
            tau_vec = z_tau * sd
            comp = np.sign(flat) * np.maximum(0.0, np.abs(flat) - tau_vec)
            tau = float(np.mean(tau_vec))
        else:
            raise ValueError(f"Unknown mode={mode!r}")
    elif se is not None:
        se_flat = np.asarray(se, dtype=np.float64).ravel()
        if len(se_flat) == 1:
            se_flat = np.full(D, float(se_flat[0]), dtype=np.float64)
        z_univ = math.sqrt(2.0 * math.log(max(2.0, float(D)) / max(alpha, 1e-6)))
        if mode == "l2_ball":
            tau = z_univ * float(np.linalg.norm(se_flat)) / math.sqrt(float(D))
            v_norm = float(np.linalg.norm(flat))
            comp = flat * (max(0.0, 1.0 - tau / max(v_norm, 1e-12)) if v_norm > 0 else 0.0)
        elif mode == "l1_soft":
            tau_vec = z_univ * se_flat
            comp = np.sign(flat) * np.maximum(0.0, np.abs(flat) - tau_vec)
            tau = float(np.mean(tau_vec))
        else:
            raise ValueError(f"Unknown mode={mode!r}")
    else:
        raise ValueError("Provide `null_values` or `se`.")
    comp_arr = comp.reshape(orig_shape)
    nz = np.abs(comp_arr) > 0.0
    return dict(
        compressed=comp_arr,
        nonzero_mask=nz,
        n_zeroed=int(D - np.sum(nz)),
        n_nonzero=int(np.sum(nz)),
        compression_ratio=round(float(np.sum(nz)) / float(D), 4),
        tau=round(float(tau), 4),
    )

