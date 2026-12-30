"""Domain-Agnostic 1-Bit MDL-Gated Crystal + Fluid Hybrid Model, Two-Way Fluid->Crystal
Crystallization, and Zero-Label Selective Fluid Inference (ITSA Wall 4 & Wall 6).

Unifies:
  1. Problem-2 Non-Isotropic Fluid-vs-Crystal MDL Phase Crossover:
       L_F(lam) = b_sw + b_lam + 0.5 * (V - 1) * sum_j log2(1 + eig_j / lam)
  2. Two-Way Fluid-to-Crystal Crystallization:
       Extracts the highest-energy concentrated weights from `W_fluid` (lag-1, lag-2,
       `ema_regime`, `phase_token`, `run_cap`), promotes them into explicit interpretable
       Crystal rules, refits Crystal via exact L-BFGS-B MLE, and re-gates the joint
       Crystal + Fluid model strictly on held-out Two-Part MDL!
  3. Zero-Label Selective Fluid Routing (ITSA Wall 4):
       Activates the Fluid Residual Layer ONLY on the top-rho fraction of highest-entropy /
       collided tokens (using strictly causal Crystal entropy H(P_C(. | x_<t)) before seeing x_t!).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize

from .interfaces import GenerativeModel, Rule
from .rule_ebm import (
    CausalRuleGenerativeModel,
    _eval_rule_delta_on_seq,
    _eval_rule_delta_step,
    fit_causal_rule_model,
)


def build_fluid_features_seq(seq: np.ndarray, vocab_size: int) -> np.ndarray:
    """Strictly causal continuous Fluid state h_t of dim D = 3*V + 4 at every position t:
      - [0 : V]       one-hot(x_{t-1})            (lag-1 residual)
      - [V : 2*V]     one-hot(x_{t-2})            (skip-2 / voice-aligned lag-2 residual)
      - [2*V : 3*V]   EMA(0.75) of past tokens    (diffuse tonal/phrase regime residual)
      - [3*V : 3*V+4] [t/(L-1), t%2==0, t%4==0, prev_repeat_flag]
    """
    L = len(seq)
    V = vocab_size
    D = 3 * V + 4
    H = np.zeros((L, D), dtype=np.float32)
    ema = np.zeros(V, dtype=np.float32)
    denom = float(max(1, L - 1))
    for t in range(L):
        if t >= 1:
            H[t, int(seq[t - 1])] = 1.0
        if t >= 2:
            H[t, V + int(seq[t - 2])] = 1.0
        H[t, 2 * V: 3 * V] = ema
        H[t, 3 * V + 0] = float(t) / denom
        H[t, 3 * V + 1] = 1.0 if (t % 2 == 0) else 0.0
        H[t, 3 * V + 2] = 1.0 if (t % 4 == 0) else 0.0
        H[t, 3 * V + 3] = 1.0 if (t >= 2 and seq[t - 1] == seq[t - 2]) else 0.0
        ema = 0.75 * ema
        ema[int(seq[t])] += 0.25
    return H


def crystal_logits_seq(crystal: CausalRuleGenerativeModel, seq: np.ndarray) -> np.ndarray:
    L = len(seq)
    V = crystal.vocab_size
    lg = np.broadcast_to(crystal.base_logits[None, :], (L, V)).astype(np.float64).copy()
    for r, w in zip(crystal.rules, crystal.weights):
        if abs(w) > 1e-10:
            lg += float(w) * _eval_rule_delta_on_seq(r.spec, seq, V, crystal.grid_shape, crystal.n_agents)
    return lg


class CrystalFluidHybridModel(GenerativeModel):
    """Exact normalized causal Hybrid combining a Crystal ASE model with a 1-bit MDL-gated
    Ridge Fluid Residual Layer + optional Zero-Label Entropy-Collision Selective Routing."""

    def __init__(
        self,
        crystal: CausalRuleGenerativeModel,
        W_fluid: np.ndarray,
        b_fluid: np.ndarray,
        fluid_bits: float,
        ridge_lambda: float,
        d_eff: float,
        fluid_active: bool = True,
        col_second_moments: Optional[np.ndarray] = None,
        entropy_threshold: Optional[float] = None,
    ):
        self.crystal = crystal
        self.W_fluid = np.asarray(W_fluid, dtype=np.float64)
        self.b_fluid = np.asarray(b_fluid, dtype=np.float64)
        self.fluid_bits = float(fluid_bits)
        self.ridge_lambda = float(ridge_lambda)
        self.d_eff = float(d_eff)
        self.fluid_active = bool(fluid_active)
        self.col_second_moments = col_second_moments
        self.entropy_threshold = entropy_threshold  # None => always active (rho=1.0); float => zero-label selective!

    def get_rules(self) -> List[Rule]:
        rules = self.crystal.get_rules()
        if self.fluid_active:
            rules.append(Rule(
                rule_id="fluid_residual_ridge",
                kind="fluid_residual",
                description=f"FLUID RIDGE RESIDUAL (lam={self.ridge_lambda:.0f}, d_eff={self.d_eff:.1f}, +{self.fluid_bits:.0f}b)",
                spec={"type": "fluid_residual", "ridge_lambda": self.ridge_lambda, "d_eff": self.d_eff},
                polarity=1, code_bits=self.fluid_bits, param_bits=0.0, lifecycle_op="fluid_switch",
            ))
        return rules

    def model_bits(self) -> float:
        return float(self.crystal.model_bits() + 1.0 + (self.fluid_bits if self.fluid_active else 0.0))

    def _crystal_entropy_bits(self, lg: np.ndarray) -> np.ndarray:
        """Strictly causal per-position Crystal predictive entropy H(P_C(. | x_<t)) in bits."""
        m = lg.max(axis=-1, keepdims=True)
        e = np.exp(lg - m)
        p = e / np.sum(e, axis=-1, keepdims=True)
        return -np.sum(p * np.log2(np.clip(p, 1e-12, 1.0)), axis=-1)

    def log_prob_bits(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        if not self.fluid_active:
            return self.crystal.log_prob_bits(samples)
        V = self.crystal.vocab_size
        out = np.zeros(len(samples), dtype=np.float64)
        ln2 = math.log(2.0)
        for i, seq in enumerate(samples):
            lg_c = crystal_logits_seq(self.crystal, seq)
            H = build_fluid_features_seq(seq, V)
            lg_f = H @ self.W_fluid + self.b_fluid[None, :]
            if self.entropy_threshold is not None:
                ent = self._crystal_entropy_bits(lg_c)
                mask = (ent >= self.entropy_threshold).astype(np.float64)[:, None]
                lg = lg_c + mask * lg_f
            else:
                lg = lg_c + lg_f
            mx = lg.max(axis=1, keepdims=True)
            lse = mx[:, 0] + np.log(np.exp(lg - mx).sum(axis=1))
            out[i] = float(np.sum(lse - lg[np.arange(len(seq)), seq])) / ln2
        return out

    def evaluate_selective_routing(
        self,
        val_samples: Sequence[np.ndarray],
        test_samples: Sequence[np.ndarray],
        budgets: Sequence[float] = (0.0, 0.15, 0.30, 0.50, 1.0),
    ) -> Dict[str, Any]:
        """ITSA Wall 4 Zero-Label Selective Fluid Routing benchmark:
        Calibrates Crystal predictive-entropy threshold tau_rho on `val_samples` (zero labels!)
        and measures test NLL & fraction of full Fluid gain captured at each compute budget rho."""
        if not self.fluid_active:
            c_nll = self.crystal.mean_nll_bits(test_samples)
            return {"crystal_nll": c_nll, "full_fluid_nll": c_nll, "curve": []}

        # Calibrate entropy quantiles strictly on val_samples
        val_ents = np.concatenate([self._crystal_entropy_bits(crystal_logits_seq(self.crystal, s)) for s in val_samples])
        c_nll = self.crystal.mean_nll_bits(test_samples)
        f_nll = CrystalFluidHybridModel(
            self.crystal, self.W_fluid, self.b_fluid, self.fluid_bits, self.ridge_lambda, self.d_eff,
            fluid_active=True, entropy_threshold=None,
        ).mean_nll_bits(test_samples)
        total_gain = max(1e-6, c_nll - f_nll)

        curve = []
        for rho in budgets:
            if rho <= 0.0:
                nll, frac_act = c_nll, 0.0
            elif rho >= 1.0:
                nll, frac_act = f_nll, 1.0
            else:
                tau = float(np.quantile(val_ents, 1.0 - rho))
                # Measure actual test activation rate & NLL
                test_ents = np.concatenate([self._crystal_entropy_bits(crystal_logits_seq(self.crystal, s)) for s in test_samples])
                frac_act = float(np.mean(test_ents >= tau))
                sub = CrystalFluidHybridModel(
                    self.crystal, self.W_fluid, self.b_fluid, self.fluid_bits, self.ridge_lambda, self.d_eff,
                    fluid_active=True, entropy_threshold=tau,
                )
                nll = sub.mean_nll_bits(test_samples)
            gain_frac = float((c_nll - nll) / total_gain)
            curve.append({"budget_rho": float(rho), "actual_activation": frac_act, "test_nll": float(nll), "gain_captured_frac": gain_frac})
        return {"crystal_nll": float(c_nll), "full_fluid_nll": float(f_nll), "total_fluid_gain_bits": float(c_nll - f_nll), "curve": curve}

    def sample(self, n: int, rng: np.random.Generator) -> List[np.ndarray]:
        if not self.fluid_active:
            return self.crystal.sample(n, rng)
        V = self.crystal.vocab_size
        L = self.crystal.seq_len
        D = 3 * V + 4
        denom = float(max(1, L - 1))
        out: List[np.ndarray] = []
        for _ in range(n):
            seq = np.zeros(L, dtype=np.int64)
            ema = np.zeros(V, dtype=np.float64)
            for t in range(L):
                lg_c = self.crystal.base_logits.copy()
                for r, w in zip(self.crystal.rules, self.crystal.weights):
                    if abs(w) > 1e-10:
                        lg_c += float(w) * _eval_rule_delta_step(
                            r.spec, seq[:t], t, L, V, self.crystal.grid_shape, self.crystal.n_agents
                        )
                use_fluid = True
                if self.entropy_threshold is not None:
                    ent = float(self._crystal_entropy_bits(lg_c))
                    use_fluid = (ent >= self.entropy_threshold)
                if use_fluid:
                    h = np.zeros(D, dtype=np.float64)
                    if t >= 1:
                        h[int(seq[t - 1])] = 1.0
                    if t >= 2:
                        h[V + int(seq[t - 2])] = 1.0
                    h[2 * V: 3 * V] = ema
                    h[3 * V + 0] = float(t) / denom
                    h[3 * V + 1] = 1.0 if (t % 2 == 0) else 0.0
                    h[3 * V + 2] = 1.0 if (t % 4 == 0) else 0.0
                    h[3 * V + 3] = 1.0 if (t >= 2 and seq[t - 1] == seq[t - 2]) else 0.0
                    lg = lg_c + h @ self.W_fluid + self.b_fluid
                else:
                    lg = lg_c
                lg -= np.max(lg)
                p = np.exp(lg)
                p /= np.sum(p)
                tok = int(rng.choice(V, p=p))
                seq[t] = tok
                ema = 0.75 * ema
                ema[tok] += 0.25
            out.append(seq)
        return out


def fit_1bit_crystal_fluid_hybrid(
    crystal: CausalRuleGenerativeModel,
    train_samples: Sequence[np.ndarray],
    val_samples: Sequence[np.ndarray],
    ridge_grid: Sequence[float] = (25.0, 60.0, 120.0, 240.0, 500.0, 1000.0),
) -> Tuple[CrystalFluidHybridModel, Dict[str, Any]]:
    """Fit an exact causal Ridge Fluid Residual Layer on top of frozen `crystal`, price exact
    non-isotropic Rissanen/GP complexity, and apply the 1-bit MDL switch."""
    V = crystal.vocab_size
    L = crystal.seq_len
    D = 3 * V + 4
    N = len(train_samples)
    M = N * L

    base_lg = np.vstack([crystal_logits_seq(crystal, s) for s in train_samples])
    H_all = np.vstack([build_fluid_features_seq(s, V) for s in train_samples]).astype(np.float64)
    Y_all = np.concatenate([np.asarray(s, dtype=np.int64) for s in train_samples])
    r_idx = np.arange(M)

    gram = (H_all.T @ H_all) / float(max(2, V))
    eigs = np.maximum(0.0, np.linalg.eigvalsh(gram))
    col_g = np.diag(gram).copy()

    crystal_val_mdl = crystal.total_mdl_bits(val_samples)
    best_model = CrystalFluidHybridModel(
        crystal, np.zeros((D, V)), np.zeros(V), 0.0, 0.0, 0.0, fluid_active=False, col_second_moments=col_g
    )
    best_val_mdl = crystal_val_mdl
    grid_log = []

    for lam in ridge_grid:
        d_eff_per_class = float(np.sum(eigs / (eigs + lam)))
        fluid_bits = 4.0 + 0.5 * float(V - 1) * float(np.sum(np.log2(1.0 + eigs / lam)))

        def loss_grad(params):
            W = params[:D * V].reshape(D, V)
            b = params[D * V:]
            lg = base_lg + H_all @ W + b[None, :]
            mx = lg.max(axis=1, keepdims=True)
            ex = np.exp(lg - mx)
            se = ex.sum(axis=1, keepdims=True)
            pr = ex / se
            nll = float(np.sum(mx[:, 0] + np.log(se[:, 0]) - lg[r_idx, Y_all]))
            reg = 0.5 * lam * float(np.sum(W * W)) + 0.5 * (0.1 * lam) * float(np.sum(b * b))
            diff = pr
            diff[r_idx, Y_all] -= 1.0
            gW = H_all.T @ diff + lam * W
            gb = diff.sum(axis=0) + 0.1 * lam * b
            return nll + reg, np.concatenate([gW.ravel(), gb])

        res = minimize(loss_grad, np.zeros(D * V + V, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 65})
        Wf = res.x[:D * V].reshape(D, V)
        bf = res.x[D * V:]
        cand = CrystalFluidHybridModel(
            crystal, Wf, bf, fluid_bits, lam, d_eff_per_class, fluid_active=True, col_second_moments=col_g
        )
        cand_val_mdl = cand.total_mdl_bits(val_samples)
        grid_log.append({
            "lam": float(lam), "d_eff": d_eff_per_class, "fluid_bits": float(fluid_bits),
            "val_mdl": float(cand_val_mdl), "delta_mdl": float(cand_val_mdl - crystal_val_mdl),
        })
        if cand_val_mdl < best_val_mdl:
            best_val_mdl = cand_val_mdl
            best_model = cand

    return best_model, {
        "crystal_val_mdl": float(crystal_val_mdl),
        "selected_val_mdl": float(best_val_mdl),
        "fluid_activated": bool(best_model.fluid_active),
        "selected_lambda": float(best_model.ridge_lambda),
        "selected_fluid_bits": float(best_model.fluid_bits),
        "grid": grid_log,
    }


def extract_crystallization_candidates_from_fluid(
    hybrid: CrystalFluidHybridModel,
    vocab_names: Optional[Sequence[str]] = None,
    max_candidates: int = 12,
    cycle: int = 1,
) -> List[Rule]:
    """Two-Way Fluid -> Crystal Crystallization:
    Ranks entries (k, v) of `W_fluid` by Wald/Rao energy `((g_k + lam)/(2 ln 2)) * W_{k,v}^2`
    and converts the sharpest concentrated Fluid directions into explicit causal Crystal rules
    (`ngram`, `lag_pair` lag-2, `ema_regime`, `phase_token`, `run_cap`)!"""
    if not hybrid.fluid_active:
        return []
    V = hybrid.crystal.vocab_size
    W = hybrid.W_fluid
    lam = hybrid.ridge_lambda
    col_g = hybrid.col_second_moments if hybrid.col_second_moments is not None else np.ones(W.shape[0])
    existing = {r.rule_id for r in hybrid.crystal.get_rules()}
    vname = (lambda v: vocab_names[v] if vocab_names and 0 <= v < len(vocab_names) else str(v))

    scored: List[Tuple[float, int, int, float]] = []
    for k in range(W.shape[0]):
        gk = float(col_g[k])
        for v in range(V):
            wkv = float(W[k, v])
            if abs(wkv) < 0.08:
                continue
            energy = ((gk + lam) / (2.0 * math.log(2.0))) * (wkv * wkv)
            scored.append((energy, k, v, wkv))
    scored.sort(key=lambda t: t[0], reverse=True)

    cands: List[Rule] = []
    seen = set(existing)
    for energy, k, v, wkv in scored:
        if len(cands) >= max_candidates:
            break
        pol = 1 if wkv >= 0 else -1
        sign_s = "+" if pol > 0 else "-"
        r: Optional[Rule] = None
        if 0 <= k < V:
            rid = f"ng_{k}_to_{v}"
            r = Rule(rid, "ngram", f"CRYS-FROM-FLUID [{vname(k)}] => {vname(v)} ({sign_s})",
                     {"type": "ngram", "ctx": [int(k)], "nxt": int(v)},
                     polarity=pol, code_bits=6.0 + 2.0 * math.log2(V), birth_cycle=cycle, lifecycle_op="crystallize")
        elif V <= k < 2 * V:
            src = k - V
            rid = f"lag2_{src}_to_{v}"
            r = Rule(rid, "lag_pair", f"CRYS-FROM-FLUID LAG-2 [{vname(src)}] => {vname(v)} ({sign_s})",
                     {"type": "lag_pair", "lag": 2, "src": int(src), "dst": int(v)},
                     polarity=pol, code_bits=6.0 + math.log2(16) + 2.0 * math.log2(V), birth_cycle=cycle, lifecycle_op="crystallize")
        elif 2 * V <= k < 3 * V:
            src = k - 2 * V
            rid = f"ema_reg_{src}_to_{v}"
            r = Rule(rid, "ema_regime", f"CRYS-FROM-FLUID EMA-REGIME [{vname(src)}>=0.18] => {vname(v)} ({sign_s})",
                     {"type": "ema_regime", "src": int(src), "nxt": int(v), "thresh": 0.18, "decay": 0.75},
                     polarity=pol, code_bits=6.0 + 2.0 * math.log2(V) + 2.0, birth_cycle=cycle, lifecycle_op="crystallize")
        elif k == 3 * V + 1:
            rid = f"phase_p2_ph0_t{v}"
            r = Rule(rid, "phase_token", f"CRYS-FROM-FLUID PHASE [t%2==0] => {vname(v)} ({sign_s})",
                     {"type": "phase_token", "period": 2, "phase": 0, "nxt": int(v)},
                     polarity=pol, code_bits=6.0 + 1.0 + math.log2(V), birth_cycle=cycle, lifecycle_op="crystallize")
        elif k == 3 * V + 2:
            rid = f"phase_p4_ph0_t{v}"
            r = Rule(rid, "phase_token", f"CRYS-FROM-FLUID PHASE [t%4==0] => {vname(v)} ({sign_s})",
                     {"type": "phase_token", "period": 4, "phase": 0, "nxt": int(v)},
                     polarity=pol, code_bits=6.0 + 2.0 + math.log2(V), birth_cycle=cycle, lifecycle_op="crystallize")
        if r is not None and r.rule_id not in seen:
            cands.append(r)
            seen.add(r.rule_id)
    return cands


def crystallize_fluid_to_crystal(
    crystal: CausalRuleGenerativeModel,
    train_samples: Sequence[np.ndarray],
    val_samples: Sequence[np.ndarray],
    vocab_names: Optional[Sequence[str]] = None,
    max_rounds: int = 2,
    max_rules_per_round: int = 4,
    extra_candidates: Optional[Sequence[Rule]] = None,
    ridge_grid: Sequence[float] = (25.0, 60.0, 120.0, 240.0, 500.0, 1000.0),
) -> Tuple[CrystalFluidHybridModel, Dict[str, Any]]:
    """Run closed-loop Fluid -> Crystal Crystallization:
      1. Fit 1-bit Fluid residual on current Crystal.
      2. Extract highest-energy Fluid directions (+ optional shifted-return candidates) as Crystal rules.
      3. Greedily crystallize any rule that strictly improves PURE Crystal held-out MDL!
      4. Re-fit 1-bit Fluid residual on the stronger Crystal (typically selecting larger lambda -> lower Fluid bits!)
         and accept the crystallized hybrid iff joint held-out Two-Part MDL strictly decreases!"""
    cur_crys = crystal
    cur_hyb, init_info = fit_1bit_crystal_fluid_hybrid(cur_crys, train_samples, val_samples, ridge_grid=ridge_grid)
    best_joint_mdl = cur_hyb.total_mdl_bits(val_samples)
    crystallized_rules: List[Dict[str, Any]] = []

    for rd in range(1, max_rounds + 1):
        cands = extract_crystallization_candidates_from_fluid(cur_hyb, vocab_names=vocab_names, max_candidates=10, cycle=rd)
        if rd == 1 and extra_candidates:
            seen = {r.rule_id for r in cur_crys.get_rules()} | {r.rule_id for r in cands}
            for er in extra_candidates:
                if er.rule_id not in seen:
                    cands.append(er)
                    seen.add(er.rule_id)

        added_this_rd = 0
        crys_rules = cur_crys.get_rules()
        crys_val_mdl = cur_crys.total_mdl_bits(val_samples)
        for cand in cands:
            if added_this_rd >= max_rules_per_round:
                break
            trial_crys = fit_causal_rule_model(
                vocab_size=cur_crys.vocab_size, seq_len=cur_crys.seq_len,
                rules=crys_rules + [cand], train_samples=train_samples,
                grid_shape=cur_crys.grid_shape, n_agents=cur_crys.n_agents,
            )
            trial_mdl = trial_crys.total_mdl_bits(val_samples)
            if trial_mdl < crys_val_mdl - 1.0:
                cur_crys = trial_crys
                crys_rules = cur_crys.get_rules()
                crys_val_mdl = trial_mdl
                added_this_rd += 1
                crystallized_rules.append({
                    "round": rd, "rule_id": cand.rule_id, "kind": cand.kind,
                    "description": cand.description, "new_crystal_val_mdl": float(crys_val_mdl),
                })

        if added_this_rd == 0:
            break

        # Re-fit 1-bit Fluid residual on the crystallized Crystal and enforce strict joint Two-Part MDL descent!
        new_hyb, _new_info = fit_1bit_crystal_fluid_hybrid(cur_crys, train_samples, val_samples, ridge_grid=ridge_grid)
        new_joint_mdl = new_hyb.total_mdl_bits(val_samples)
        if new_joint_mdl < best_joint_mdl - 0.5:
            cur_hyb = new_hyb
            best_joint_mdl = new_joint_mdl
        else:
            break

    return cur_hyb, {
        "init_crystal_val_mdl": float(crystal.total_mdl_bits(val_samples)),
        "best_pure_crystal_val_mdl": float(cur_crys.total_mdl_bits(val_samples)),
        "final_crystal_val_mdl": float(cur_hyb.crystal.total_mdl_bits(val_samples)),
        "init_joint_val_mdl": float(init_info["selected_val_mdl"]),
        "final_joint_val_mdl": float(best_joint_mdl),
        "n_crystallized": len(crystallized_rules),
        "crystallized_rules": crystallized_rules,
        "best_pure_crystal_model": cur_crys,
        "final_fluid_active": bool(cur_hyb.fluid_active),
        "final_fluid_bits": float(cur_hyb.fluid_bits),
        "final_ridge_lambda": float(cur_hyb.ridge_lambda),
    }
