"""Exact Causal Exponential-Family Rule Generative Model (Autoregressive Product-of-Rules).

Provides a fast, mathematically exact, domain-agnostic interpretable generative model:
    P_M(x_t = v | x_{<t}) = softmax_v( b_v + sum_{k=1}^K theta_k * delta_phi_k(x_{<t}, v) )

Properties:
  - 100% exact normalized log-likelihood in bits (no intractable Z(theta) approximation).
  - 100% exact ancestral forward sampling (no MCMC mixing failures, zero data copying).
  - Globally convex L2-regularized MLE fitting via SciPy L-BFGS-B strictly at natural
    frequencies on train_samples.
  - Supports ALL universal rule families (positive/enriched AND negative/forbidden):
      * 'ngram':           local causal suffix -> next token (k = 2, 3, 4)
      * 'lag_pair':        distal token x[t - lag] == a -> x[t] == b
      * 'grid_ca':         2D spacetime/grid parent stencil (prev row left/mid/right) -> v
      * 'period_copy':     recurrence x[t] == x[t - period] (thematic/periodic return)
      * 'phase_token':     periodic position (t % period == phase) -> v
      * 'balance_match':   recursive open/close stack matching (open_tok, close_tok)
      * 'balance_forbid':  forbid closing token when stack depth == 0 (or unclosed at end)
      * 'coupled_agent':   multi-agent lattice coupling (agent j at t-1 -> agent i at t)
      * 'context_exc':     conditional exception override: base_context & rare_guard -> v
      * 'merged_ngram':    generalised wildcard / class rule merging two n-grams
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize

from .interfaces import CandidateProposal, GenerativeModel, Rule


def _eval_rule_delta_on_seq(
    spec: Dict[str, Any],
    seq: np.ndarray,
    vocab_size: int,
    grid_shape: Optional[Tuple[int, int]] = None,
    n_agents: Optional[int] = None,
) -> np.ndarray:
    """Compute exact incremental feature tensor delta_phi[t, v] of shape (L, V)
    for one sequence `seq` of length L.

    Each entry (t, v) equals delta_phi(seq[:t], v) — strictly causal!
    """
    L = len(seq)
    V = vocab_size
    out = np.zeros((L, V), dtype=np.float32)
    rtype = spec["type"]

    if rtype == "ngram":
        ctx = spec["ctx"]  # tuple of ints of length m >= 1
        nxt = int(spec["nxt"])
        m = len(ctx)
        if L > m:
            # Vectorized match along positions t = m..L-1
            mask = np.ones(L - m, dtype=bool)
            for j, tok in enumerate(ctx):
                if tok >= 0:  # -1 acts as wildcard (from MERGE!)
                    mask &= (seq[j: L - m + j] == tok)
            idx = np.nonzero(mask)[0] + m
            out[idx, nxt] = 1.0

    elif rtype == "merged_ngram":
        # Merged rule: any context in ctx_list -> nxt_set
        ctx_list = spec["ctx_list"]
        nxt_list = spec["nxt_list"]
        for ctx in ctx_list:
            m = len(ctx)
            if L <= m:
                continue
            mask = np.ones(L - m, dtype=bool)
            for j, tok in enumerate(ctx):
                if tok >= 0:
                    mask &= (seq[j: L - m + j] == tok)
            idx = np.nonzero(mask)[0] + m
            for nxt in nxt_list:
                out[idx, int(nxt)] = 1.0

    elif rtype == "lag_pair":
        lag = int(spec["lag"])
        src = int(spec["src"])
        dst = int(spec["dst"])
        if L > lag:
            idx = np.nonzero(seq[: L - lag] == src)[0] + lag
            out[idx, dst] = 1.0

    elif rtype == "grid_ca":
        # 2D spacetime grid (T, W) flattened row-major: pos = row*W + col
        assert grid_shape is not None
        T, W = grid_shape
        pat = spec["stencil"]  # tuple (left, center, right) from previous row (periodic wrap)
        nxt = int(spec["nxt"])
        grid = seq.reshape(T, W)
        prev = grid[:-1]  # (T-1, W)
        left = np.roll(prev, 1, axis=1)
        right = np.roll(prev, -1, axis=1)
        m = np.ones_like(prev, dtype=bool)
        if pat[0] >= 0:
            m &= (left == pat[0])
        if pat[1] >= 0:
            m &= (prev == pat[1])
        if pat[2] >= 0:
            m &= (right == pat[2])
        rows, cols = np.nonzero(m)
        pos = (rows + 1) * W + cols
        out[pos, nxt] = 1.0

    elif rtype == "grid_ca_exc":
        # CA stencil + rare extra guard (e.g., 2 rows back center or col-2 neighbor)
        assert grid_shape is not None
        T, W = grid_shape
        pat = spec["stencil"]
        guard_dt = int(spec["guard_dt"])   # 1 or 2 rows back
        guard_dc = int(spec["guard_dc"])   # column offset
        guard_val = int(spec["guard_val"])
        nxt = int(spec["nxt"])
        grid = seq.reshape(T, W)
        if T > guard_dt:
            start_r = max(1, guard_dt)
            prev = grid[start_r - 1: T - 1]
            left = np.roll(prev, 1, axis=1)
            right = np.roll(prev, -1, axis=1)
            g_row = np.roll(grid[start_r - guard_dt: T - guard_dt], -guard_dc, axis=1)
            m = (g_row == guard_val)
            if pat[0] >= 0:
                m &= (left == pat[0])
            if pat[1] >= 0:
                m &= (prev == pat[1])
            if pat[2] >= 0:
                m &= (right == pat[2])
            rows, cols = np.nonzero(m)
            pos = (rows + start_r) * W + cols
            out[pos, nxt] = 1.0

    elif rtype == "coupled_agent":
        # Flattened (T, M) multi-agent dynamical system
        assert n_agents is not None
        M = n_agents
        T = L // M
        grid = seq[: T * M].reshape(T, M)
        tgt_agent = int(spec["tgt_agent"])  # -1 for translation-invariant (all agents)
        src_offset = int(spec["src_offset"])  # relative agent index or absolute if tgt_agent >= 0
        src_val = int(spec["src_val"])
        self_val = int(spec.get("self_val", -1))
        nxt = int(spec["nxt"])
        if tgt_agent >= 0:
            src_ag = (tgt_agent + src_offset) % M
            m = (grid[:-1, src_ag] == src_val)
            if self_val >= 0:
                m &= (grid[:-1, tgt_agent] == self_val)
            ts = np.nonzero(m)[0] + 1
            out[ts * M + tgt_agent, nxt] = 1.0
        else:
            src_g = np.roll(grid[:-1], -src_offset, axis=1)
            m = (src_g == src_val)
            if self_val >= 0:
                m &= (grid[:-1] == self_val)
            ts, ags = np.nonzero(m)
            out[(ts + 1) * M + ags, nxt] = 1.0

    elif rtype == "motif_copy":
        # Level-2 hierarchical phrase return (exact when shift=0; transformation-preserving when shift!=0).
        # Optional block_size > 0 wraps shifts strictly within each voice/block (e.g., 8 tokens per voice).
        period = int(spec["period"])
        shift = int(spec.get("shift", 0))
        block_size = int(spec.get("block_size", 0))
        if L > period + 1:
            ts = np.arange(period + 1, L)
            if shift == 0:
                prev_match = (seq[ts - 1] == seq[ts - 1 - period])
                idx = ts[prev_match]
                out[idx, seq[idx - period]] = 1.0
            elif block_size > 0:
                prev_src = seq[ts - 1 - period]
                prev_exp = (prev_src // block_size) * block_size + ((prev_src % block_size + shift) % block_size)
                prev_match = (seq[ts - 1] == prev_exp)
                idx = ts[prev_match]
                cur_src = seq[idx - period]
                tgt = (cur_src // block_size) * block_size + ((cur_src % block_size + shift) % block_size)
                valid = (tgt >= 0) & (tgt < V)
                out[idx[valid], tgt[valid]] = 1.0
            else:
                prev_exp = (seq[ts - 1 - period] + shift) % V
                prev_match = (seq[ts - 1] == prev_exp)
                idx = ts[prev_match]
                tgt = (seq[idx - period] + shift) % V
                out[idx, tgt] = 1.0

    elif rtype == "ema_regime":
        # Strictly causal crystallized tonal/phrase regime indicator:
        # fires on `nxt` whenever causal EMA(decay) of `src` over prefix[:t] >= thresh.
        src = int(spec["src"])
        nxt = int(spec["nxt"])
        thresh = float(spec.get("thresh", 0.18))
        decay = float(spec.get("decay", 0.75))
        ema = 0.0
        one_m = 1.0 - decay
        for t in range(L):
            if ema >= thresh:
                out[t, nxt] = 1.0
            ema = decay * ema + (one_m if int(seq[t]) == src else 0.0)

    elif rtype == "graph_triad":
        # Causal 3-node multi-scale graph motif mined by `autoseed_graph.fastmotifs`:
        la, lb = int(spec["lag_a"]), int(spec["lag_b"])
        ta, tb, nxt = int(spec["tok_a"]), int(spec["tok_b"]), int(spec["nxt"])
        start = max(la, lb)
        if L > start:
            ts = np.arange(start, L)
            m = (seq[ts - la] == ta) & (seq[ts - lb] == tb)
            out[ts[m], nxt] = 1.0

    elif rtype == "period_copy":
        period = int(spec["period"])
        shift = int(spec.get("shift", 0))
        if L > period:
            ts = np.arange(period, L)
            target_toks = (seq[: L - period] + shift) % V
            out[ts, target_toks] = 1.0

    elif rtype == "phase_token":
        period = int(spec["period"])
        phase = int(spec["phase"])
        nxt = int(spec["nxt"])
        ts = np.arange(phase, L, period)
        out[ts, nxt] = 1.0

    elif rtype == "pos_token":
        pos = int(spec["pos"])
        nxt = int(spec["nxt"])
        if 0 <= pos < L:
            out[pos, nxt] = 1.0

    elif rtype == "balance_match":
        # Stack-matching rule for open_tok -> close_tok (supports nested recursive grammars!)
        pairs = spec["pairs"]  # list of [open_tok, close_tok]
        open_map = {int(o): int(c) for o, c in pairs}
        close_set = {int(c) for _, c in pairs}
        mode = spec.get("mode", "match_top")
        stack: List[int] = []
        for t in range(L):
            rem = L - t
            if mode == "match_top":
                if stack:
                    out[t, stack[-1]] = 1.0
            elif mode == "forbid_unmatched_close":
                top = stack[-1] if stack else -1
                for c in close_set:
                    if c != top:
                        out[t, c] = 1.0
            elif mode == "force_close_near_end":
                if stack and len(stack) >= rem:
                    out[t, stack[-1]] = 1.0
            elif mode == "forbid_open_near_end":
                if len(stack) + 1 >= rem:
                    for o in open_map:
                        out[t, o] = 1.0
            tok = int(seq[t])
            if tok in open_map:
                stack.append(open_map[tok])
            elif stack and tok == stack[-1]:
                stack.pop()

    elif rtype == "xor_lag":
        lag1 = int(spec["lag1"])
        lag2 = int(spec["lag2"])
        start = max(lag1, lag2)
        if L > start:
            ts = np.arange(start, L)
            tgt = (seq[ts - lag1] ^ seq[ts - lag2]) % V
            out[ts, tgt] = 1.0

    elif rtype == "context_exc":
        # General rule + rare/specific extra lag guard:
        # ctx matches suffix AND seq[t - guard_lag] == guard_val -> nxt
        ctx = spec["ctx"]
        guard_lag = int(spec["guard_lag"])
        guard_val = int(spec["guard_val"])
        nxt = int(spec["nxt"])
        m = len(ctx)
        start = max(m, guard_lag)
        if L > start:
            mask = (seq[start - guard_lag: L - guard_lag] == guard_val)
            for j, tok in enumerate(ctx):
                if tok >= 0:
                    mask &= (seq[start - m + j: L - m + j] == tok)
            idx = np.nonzero(mask)[0] + start
            out[idx, nxt] = 1.0

    elif rtype == "run_cap":
        # Self-abstracted persistence/run-length regulation:
        # If tok == -1 (universal): fires on v = seq[t-1] whenever last `min_run` tokens are equal!
        # If tok >= 0: fires on v = tok whenever last `min_run` tokens all equal `tok`.
        tok = int(spec.get("tok", -1))
        min_run = max(1, int(spec["min_run"]))
        if L > min_run:
            if tok >= 0:
                mask = np.ones(L - min_run, dtype=bool)
                for j in range(min_run):
                    mask &= (seq[j: L - min_run + j] == tok)
                out[np.nonzero(mask)[0] + min_run, tok] = 1.0
            else:
                ref = seq[min_run - 1: L - 1]
                mask = np.ones(L - min_run, dtype=bool)
                for j in range(min_run - 1):
                    mask &= (seq[j: L - min_run + j] == ref)
                idx = np.nonzero(mask)[0] + min_run
                out[idx, seq[idx - 1]] = 1.0

    elif rtype == "macro_chain":
        # Level-2 self-abstracted macro-motif transition:
        # If discovered Level-1 motif `macro_ctx` (len m) ended at `t - gap` (gap >= 0), boost/inhibit `nxt` at `t`!
        mctx = spec["macro_ctx"]
        gap = max(0, int(spec["gap"]))
        nxt = int(spec["nxt"])
        m = len(mctx)
        start = m + gap
        if L > start:
            mask = np.ones(L - start, dtype=bool)
            for j, tk in enumerate(mctx):
                if tk >= 0:
                    mask &= (seq[j: L - start + j] == tk)
            out[np.nonzero(mask)[0] + start, nxt] = 1.0

    elif rtype == "token_set_prev":
        # Self-abstracted functional equivalence class transition: seq[t-lag] in prev_set => nxt in nxt_set
        lag = max(1, int(spec.get("lag", 1)))
        prev_set = set(int(x) for x in spec["prev_set"])
        nxt_list = [int(x) for x in spec["nxt_list"]]
        if L > lag:
            mask = np.isin(seq[: L - lag], list(prev_set))
            idx = np.nonzero(mask)[0] + lag
            for nxt in nxt_list:
                out[idx, nxt] = 1.0

    return out


def _eval_rule_delta_step(
    spec: Dict[str, Any],
    prefix: np.ndarray,
    t: int,
    L: int,
    vocab_size: int,
    grid_shape: Optional[Tuple[int, int]] = None,
    n_agents: Optional[int] = None,
    stack_cache: Optional[List[int]] = None,
) -> np.ndarray:
    """Fast single-step incremental feature delta_phi(prefix[:t], v) for ancestral sampling."""
    V = vocab_size
    out = np.zeros(V, dtype=np.float64)
    rtype = spec["type"]

    if rtype == "ngram":
        ctx = spec["ctx"]
        m = len(ctx)
        if t >= m:
            ok = True
            for j, tok in enumerate(ctx):
                if tok >= 0 and int(prefix[t - m + j]) != tok:
                    ok = False
                    break
            if ok:
                out[int(spec["nxt"])] = 1.0

    elif rtype == "merged_ngram":
        for ctx in spec["ctx_list"]:
            m = len(ctx)
            if t < m:
                continue
            ok = True
            for j, tok in enumerate(ctx):
                if tok >= 0 and int(prefix[t - m + j]) != tok:
                    ok = False
                    break
            if ok:
                for nxt in spec["nxt_list"]:
                    out[int(nxt)] = 1.0
                break

    elif rtype == "lag_pair":
        lag = int(spec["lag"])
        if t >= lag and int(prefix[t - lag]) == int(spec["src"]):
            out[int(spec["dst"])] = 1.0

    elif rtype == "grid_ca":
        assert grid_shape is not None
        _T, W = grid_shape
        r, c = divmod(t, W)
        if r >= 1:
            pat = spec["stencil"]
            base = (r - 1) * W
            lval = int(prefix[base + ((c - 1) % W)])
            cval = int(prefix[base + c])
            rval = int(prefix[base + ((c + 1) % W)])
            if ((pat[0] < 0 or lval == pat[0])
                    and (pat[1] < 0 or cval == pat[1])
                    and (pat[2] < 0 or rval == pat[2])):
                out[int(spec["nxt"])] = 1.0

    elif rtype == "grid_ca_exc":
        assert grid_shape is not None
        _T, W = grid_shape
        r, c = divmod(t, W)
        gdt = int(spec["guard_dt"])
        gdc = int(spec["guard_dc"])
        if r >= max(1, gdt):
            pat = spec["stencil"]
            base = (r - 1) * W
            lval = int(prefix[base + ((c - 1) % W)])
            cval = int(prefix[base + c])
            rval = int(prefix[base + ((c + 1) % W)])
            gval = int(prefix[(r - gdt) * W + ((c + gdc) % W)])
            if (gval == int(spec["guard_val"])
                    and (pat[0] < 0 or lval == pat[0])
                    and (pat[1] < 0 or cval == pat[1])
                    and (pat[2] < 0 or rval == pat[2])):
                out[int(spec["nxt"])] = 1.0

    elif rtype == "coupled_agent":
        assert n_agents is not None
        M = n_agents
        row, ag = divmod(t, M)
        tgt = int(spec["tgt_agent"])
        if row >= 1 and (tgt < 0 or ag == tgt):
            src_ag = (ag + int(spec["src_offset"])) % M
            sval = int(prefix[(row - 1) * M + src_ag])
            self_req = int(spec.get("self_val", -1))
            if sval == int(spec["src_val"]) and (self_req < 0 or int(prefix[(row - 1) * M + ag]) == self_req):
                out[int(spec["nxt"])] = 1.0

    elif rtype == "motif_copy":
        p = int(spec["period"])
        shift = int(spec.get("shift", 0))
        block_size = int(spec.get("block_size", 0))
        if t >= p + 1:
            if shift == 0:
                if int(prefix[t - 1]) == int(prefix[t - 1 - p]):
                    out[int(prefix[t - p])] = 1.0
            elif block_size > 0:
                ps = int(prefix[t - 1 - p])
                pexp = (ps // block_size) * block_size + ((ps % block_size + shift) % block_size)
                if int(prefix[t - 1]) == pexp:
                    cs = int(prefix[t - p])
                    tgt = (cs // block_size) * block_size + ((cs % block_size + shift) % block_size)
                    if 0 <= tgt < V:
                        out[tgt] = 1.0
            else:
                if int(prefix[t - 1]) == (int(prefix[t - 1 - p]) + shift) % V:
                    out[(int(prefix[t - p]) + shift) % V] = 1.0

    elif rtype == "ema_regime":
        src = int(spec["src"])
        nxt = int(spec["nxt"])
        thresh = float(spec.get("thresh", 0.18))
        decay = float(spec.get("decay", 0.75))
        ema = 0.0
        one_m = 1.0 - decay
        for i in range(t):
            ema = decay * ema + (one_m if int(prefix[i]) == src else 0.0)
        if ema >= thresh:
            out[nxt] = 1.0

    elif rtype == "graph_triad":
        la, lb = int(spec["lag_a"]), int(spec["lag_b"])
        if t >= max(la, lb) and int(prefix[t - la]) == int(spec["tok_a"]) and int(prefix[t - lb]) == int(spec["tok_b"]):
            out[int(spec["nxt"])] = 1.0

    elif rtype == "period_copy":
        p = int(spec["period"])
        if t >= p:
            out[(int(prefix[t - p]) + int(spec.get("shift", 0))) % V] = 1.0

    elif rtype == "phase_token":
        if t % int(spec["period"]) == int(spec["phase"]):
            out[int(spec["nxt"])] = 1.0

    elif rtype == "pos_token":
        if t == int(spec["pos"]):
            out[int(spec["nxt"])] = 1.0

    elif rtype == "balance_match":
        pairs = spec["pairs"]
        open_map = {int(o): int(c) for o, c in pairs}
        close_set = {int(c) for _, c in pairs}
        mode = spec.get("mode", "match_top")
        stack = stack_cache
        if stack is None:
            stack = []
            for i in range(t):
                tk = int(prefix[i])
                if tk in open_map:
                    stack.append(open_map[tk])
                elif stack and tk == stack[-1]:
                    stack.pop()
        rem = L - t
        if mode == "match_top":
            if stack:
                out[stack[-1]] = 1.0
        elif mode == "forbid_unmatched_close":
            top = stack[-1] if stack else -1
            for c in close_set:
                if c != top:
                    out[c] = 1.0
        elif mode == "force_close_near_end":
            if stack and len(stack) >= rem:
                out[stack[-1]] = 1.0
        elif mode == "forbid_open_near_end":
            if len(stack) + 1 >= rem:
                for o in open_map:
                    out[o] = 1.0

    elif rtype == "xor_lag":
        lag1 = int(spec["lag1"])
        lag2 = int(spec["lag2"])
        if t >= max(lag1, lag2):
            tgt = (int(prefix[t - lag1]) ^ int(prefix[t - lag2])) % V
            out[tgt] = 1.0

    elif rtype == "context_exc":
        ctx = spec["ctx"]
        glag = int(spec["guard_lag"])
        gval = int(spec["guard_val"])
        m = len(ctx)
        if t >= max(m, glag) and int(prefix[t - glag]) == gval:
            ok = True
            for j, tok in enumerate(ctx):
                if tok >= 0 and int(prefix[t - m + j]) != tok:
                    ok = False
                    break
            if ok:
                out[int(spec["nxt"])] = 1.0

    elif rtype == "run_cap":
        tok = int(spec.get("tok", -1))
        min_run = max(1, int(spec["min_run"]))
        if t >= min_run:
            if tok >= 0:
                if all(int(prefix[t - 1 - j]) == tok for j in range(min_run)):
                    out[tok] = 1.0
            else:
                ref = int(prefix[t - 1])
                if all(int(prefix[t - 1 - j]) == ref for j in range(1, min_run)):
                    out[ref] = 1.0

    elif rtype == "macro_chain":
        mctx = spec["macro_ctx"]
        gap = max(0, int(spec["gap"]))
        m = len(mctx)
        if t >= m + gap:
            ok = True
            base_i = t - m - gap
            for j, tk in enumerate(mctx):
                if tk >= 0 and int(prefix[base_i + j]) != tk:
                    ok = False
                    break
            if ok:
                out[int(spec["nxt"])] = 1.0

    elif rtype == "token_set_prev":
        lag = max(1, int(spec.get("lag", 1)))
        if t >= lag and int(prefix[t - lag]) in spec["prev_set"]:
            for nxt in spec["nxt_list"]:
                out[int(nxt)] = 1.0

    return out


class CausalRuleGenerativeModel(GenerativeModel):
    """Exact causal exponential-family interpretable generative model over discrete sequences/grids."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        base_logits: np.ndarray,
        rules: Sequence[Rule],
        weights: np.ndarray,
        grid_shape: Optional[Tuple[int, int]] = None,
        n_agents: Optional[int] = None,
        l2_reg: float = 0.25,
        init_row_probs: Optional[np.ndarray] = None,
    ):
        self.vocab_size = int(vocab_size)
        self.seq_len = int(seq_len)
        self.base_logits = np.asarray(base_logits, dtype=np.float64)
        self.rules = [r.clone(weight=float(w)) for r, w in zip(rules, weights)]
        self.weights = np.asarray(weights, dtype=np.float64)
        self.grid_shape = grid_shape
        self.n_agents = n_agents
        self.l2_reg = float(l2_reg)
        self.init_row_probs = init_row_probs  # optional marginal for row 0 in CA/dynamical grids

    def get_rules(self) -> List[Rule]:
        return [r.clone() for r in self.rules]

    def model_bits(self) -> float:
        # Prefix-free header (vocab & length) + unigram base logits + sum of rule costs
        header = 16.0 + (self.vocab_size - 1) * 5.0
        rule_bits = sum(r.total_bits() for r in self.rules)
        return float(header + rule_bits)

    def _seq_logits(self, seq: np.ndarray) -> np.ndarray:
        """Compute exact causal logits of shape (L, V) for one sequence."""
        L = len(seq)
        logits = np.broadcast_to(self.base_logits, (L, self.vocab_size)).copy()
        for r, w in zip(self.rules, self.weights):
            if abs(w) < 1e-9:
                continue
            dphi = _eval_rule_delta_on_seq(
                r.spec, seq, self.vocab_size,
                grid_shape=self.grid_shape, n_agents=self.n_agents,
            )
            logits += w * dphi
        return logits

    def log_prob_bits(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        inv_ln2 = 1.0 / math.log(2.0)
        nlls = np.zeros(len(samples), dtype=np.float64)
        for i, seq in enumerate(samples):
            seq_a = np.asarray(seq, dtype=np.int64)
            logits = self._seq_logits(seq_a)
            # Log-softmax
            m = np.max(logits, axis=1, keepdims=True)
            lse = m[:, 0] + np.log(np.sum(np.exp(logits - m), axis=1))
            chosen = logits[np.arange(len(seq_a)), seq_a]
            nlls[i] = float(np.sum(lse - chosen) * inv_ln2)
        return nlls

    def sample(self, n: int, rng: np.random.Generator) -> List[np.ndarray]:
        """Exact ancestral forward sampling."""
        L = self.seq_len
        V = self.vocab_size
        out: List[np.ndarray] = []

        # Pre-check if any balance_match rules exist to maintain live stack incrementally
        bal_specs = [(idx, r.spec) for idx, r in enumerate(self.rules) if r.spec["type"] == "balance_match"]

        for _ in range(n):
            seq = np.zeros(L, dtype=np.int64)
            stacks = {idx: [] for idx, _ in bal_specs}
            open_maps = {
                idx: {int(o): int(c) for o, c in sp["pairs"]}
                for idx, sp in bal_specs
            }
            for t in range(L):
                logits = self.base_logits.copy()
                for idx, (r, w) in enumerate(zip(self.rules, self.weights)):
                    if abs(w) < 1e-9:
                        continue
                    sc = stacks.get(idx, None)
                    d = _eval_rule_delta_step(
                        r.spec, seq, t, L, V,
                        grid_shape=self.grid_shape, n_agents=self.n_agents,
                        stack_cache=sc,
                    )
                    logits += w * d
                logits -= np.max(logits)
                probs = np.exp(logits)
                probs /= np.sum(probs)
                tok = int(rng.choice(V, p=probs))
                seq[t] = tok
                for idx, om in open_maps.items():
                    st = stacks[idx]
                    if tok in om:
                        st.append(om[tok])
                    elif st and tok == st[-1]:
                        st.pop()
            out.append(seq)
        return out


def fit_causal_rule_model(
    vocab_size: int,
    seq_len: int,
    rules: Sequence[Rule],
    train_samples: Sequence[np.ndarray],
    grid_shape: Optional[Tuple[int, int]] = None,
    n_agents: Optional[int] = None,
    l2_reg: float = 0.5,
    max_iter: int = 80,
) -> CausalRuleGenerativeModel:
    """Fit exact convex L2-regularized MLE of base_logits + rule weights strictly at
    natural frequencies on train_samples using L-BFGS-B."""
    N = len(train_samples)
    V = int(vocab_size)
    K = len(rules)
    seqs = [np.asarray(s, dtype=np.int64) for s in train_samples]
    L = int(seq_len)

    # Precompute unigram counts for base initialization
    counts = np.ones(V, dtype=np.float64) * 0.5
    for s in seqs:
        counts += np.bincount(s, minlength=V)
    base_init = np.log(counts / np.sum(counts))
    base_init -= np.mean(base_init)

    if K == 0:
        return CausalRuleGenerativeModel(
            vocab_size=V, seq_len=L, base_logits=base_init,
            rules=[], weights=np.zeros(0),
            grid_shape=grid_shape, n_agents=n_agents, l2_reg=l2_reg,
        )

    # Precompute sparse feature tensors for fast vectorized L-BFGS!
    # Flatten all (N * L) positions -> targets Y of shape (M,), feature tensor Phi of shape (M, V, K)
    M = N * L
    Y = np.concatenate(seqs, axis=0)  # (M,)
    Phi = np.zeros((M, V, K), dtype=np.float32)
    for k, r in enumerate(rules):
        chunks = [
            _eval_rule_delta_on_seq(r.spec, s, V, grid_shape=grid_shape, n_agents=n_agents)
            for s in seqs
        ]
        Phi[:, :, k] = np.concatenate(chunks, axis=0)

    # Active positions mask for faster inner product if sparse
    row_idx = np.arange(M)
    Phi_chosen = Phi[row_idx, Y, :]  # (M, K)
    Y_counts = np.bincount(Y, minlength=V).astype(np.float64)

    def loss_and_grad(params: np.ndarray) -> Tuple[float, np.ndarray]:
        b = params[:V]
        w = params[V:]
        # logits: (M, V) = b[None, :] + einsum('mvk,k->mv', Phi, w)
        logits = b[None, :] + np.tensordot(Phi, w, axes=([2], [0]))
        m = np.max(logits, axis=1, keepdims=True)
        exp_l = np.exp(logits - m)
        sum_exp = np.sum(exp_l, axis=1, keepdims=True)
        probs = exp_l / sum_exp  # (M, V)
        lse = m[:, 0] + np.log(sum_exp[:, 0])
        chosen = logits[row_idx, Y]
        nll = float(np.sum(lse - chosen))
        reg = 0.5 * l2_reg * float(np.sum(w * w)) + 0.01 * float(np.sum(b * b))

        grad_b = np.sum(probs, axis=0) - Y_counts + 0.02 * b
        # expected Phi under probs: sum_{m,v} probs[m,v] * Phi[m,v,k]
        exp_phi = np.tensordot(probs, Phi, axes=([0, 1], [0, 1]))
        obs_phi = np.sum(Phi_chosen, axis=0)
        grad_w = exp_phi - obs_phi + l2_reg * w
        return nll + reg, np.concatenate([grad_b, grad_w])

    x0 = np.concatenate([base_init, np.zeros(K, dtype=np.float64)])
    bounds = [(-12.0, 12.0)] * V + [(-8.0, 8.0)] * K
    res = minimize(
        loss_and_grad, x0, jac=True, method="L-BFGS-B",
        bounds=bounds, options={"maxiter": max_iter, "ftol": 1e-7},
    )
    b_fit = res.x[:V]
    b_fit -= np.mean(b_fit)
    w_fit = res.x[V:]

    fitted_rules = [
        r.clone(weight=float(w), polarity=(1 if w >= 0 else -1))
        for r, w in zip(rules, w_fit)
    ]
    return CausalRuleGenerativeModel(
        vocab_size=V, seq_len=L, base_logits=b_fit,
        rules=fitted_rules, weights=w_fit,
        grid_shape=grid_shape, n_agents=n_agents, l2_reg=l2_reg,
    )


def evaluate_rule_on_sequences(
    rule: Rule,
    samples: Sequence[np.ndarray],
    vocab_size: int,
    grid_shape: Optional[Tuple[int, int]] = None,
    n_agents: Optional[int] = None,
) -> np.ndarray:
    """Count total realized activations of a causal rule on each sequence x:
        phi_r(x) = sum_{t=0}^{L-1} delta_phi_r(x_{<t}, x_t)."""
    out = np.zeros(len(samples), dtype=np.float64)
    for i, s in enumerate(samples):
        sa = np.asarray(s, dtype=np.int64)
        d = _eval_rule_delta_on_seq(rule.spec, sa, vocab_size, grid_shape=grid_shape, n_agents=n_agents)
        out[i] = float(np.sum(d[np.arange(len(sa)), sa]))
    return out


# ==============================================================================
# UNIVERSAL DISCRIMINATIVE-RESIDUAL RULE MINER (NO DOMAIN-SPECIFIC HINTS!)
# ==============================================================================
def mine_sequence_and_grid_candidates(
    real_samples: Sequence[np.ndarray],
    gen_samples: Sequence[np.ndarray],
    w_pos: np.ndarray,
    w_neg: np.ndarray,
    site_attr_pos: np.ndarray,
    site_attr_neg: np.ndarray,
    vocab_size: int,
    current_rules: Sequence[Rule],
    cycle: int,
    grid_shape: Optional[Tuple[int, int]] = None,
    n_agents: Optional[int] = None,
    max_ngram: int = 4,
    max_lag: int = 12,
    enable_balance_rules: bool = True,
    enable_period_rules: bool = True,
) -> List[Rule]:
    """Domain-agnostic automatic rule proposer converting discriminator residual weights
    (w_pos, w_neg) and per-site neural attributions (site_attr_pos, site_attr_neg) into
    explicit positive & negative candidate rules with Huddinge-1 local-maxima filtering!"""
    V = int(vocab_size)
    L = len(real_samples[0])
    existing = {r.rule_id for r in current_rules}
    candidates: List[Rule] = []
    bits_v = math.log2(max(2, V))
    bits_l = math.log2(max(2, L))

    # Flatten site attributions to (N, L)
    ap = site_attr_pos.reshape(len(real_samples), L)
    an = site_attr_neg.reshape(len(gen_samples), L)

    # Normalize site weights per sample: 0.35 uniform + 0.65 attribution-focused
    def _site_weights(w_samp: np.ndarray, attr: np.ndarray) -> np.ndarray:
        a_mean = np.mean(attr, axis=1, keepdims=True) + 1e-8
        return w_samp[:, None] * (0.35 + 0.65 * (attr / a_mean))

    sw_pos = _site_weights(w_pos, ap)
    sw_neg = _site_weights(w_neg, an)

    # ------------------------------------------------------------------
    # 1. Local n-grams (k=2..max_ngram) with Huddinge-1 Local Maxima + Shoulders
    # ------------------------------------------------------------------
    for k in range(2, min(max_ngram, L) + 1):
        m = k - 1
        real_w_cnt: Dict[Tuple[int, ...], float] = defaultdict(float)
        gen_w_cnt: Dict[Tuple[int, ...], float] = defaultdict(float)
        real_raw: Counter = Counter()
        gen_raw: Counter = Counter()

        for i, s in enumerate(real_samples):
            sa = np.asarray(s, dtype=np.int64)
            sw = sw_pos[i]
            for t in range(m, L):
                key = tuple(int(x) for x in sa[t - m: t + 1])
                real_w_cnt[key] += float(sw[t])
                real_raw[key] += 1
        for i, s in enumerate(gen_samples):
            sa = np.asarray(s, dtype=np.int64)
            sw = sw_neg[i]
            for t in range(m, L):
                key = tuple(int(x) for x in sa[t - m: t + 1])
                gen_w_cnt[key] += float(sw[t])
                gen_raw[key] += 1

        # Scale normalization
        scale_r = max(1.0, float(len(real_samples)))
        scale_g = max(1.0, float(len(gen_samples)))
        all_keys = set(real_raw.keys()) | set(gen_raw.keys())
        pos_excess: Dict[Tuple[int, ...], float] = {}
        neg_excess: Dict[Tuple[int, ...], float] = {}
        for key in all_keys:
            rr = real_raw[key] / scale_r
            gr = gen_raw[key] / scale_g
            # Weighted z-contrast
            diff_pos = (real_w_cnt[key] / scale_r) - gr
            diff_neg = (gen_w_cnt[key] / scale_g) - rr
            if diff_pos > 0 and real_raw[key] >= 5:
                pos_excess[key] = diff_pos / math.sqrt(gr + 0.02)
            if diff_neg > 0 and gen_raw[key] >= 5:
                neg_excess[key] = diff_neg / math.sqrt(rr + 0.02)

        def _huddinge1_peaks_and_shoulders(scores: Dict[Tuple[int, ...], float], top_n: int = 8) -> List[Tuple[Tuple[int, ...], float]]:
            ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            selected: List[Tuple[Tuple[int, ...], float]] = []
            for key, sc in ranked[:60]:
                # Check if local maximum among 1-substitution neighbors
                is_peak = True
                max_nbr = 0.0
                for j in range(len(key)):
                    for alt in range(V):
                        if alt == key[j]:
                            continue
                        nk = key[:j] + (alt,) + key[j + 1:]
                        nsc = scores.get(nk, 0.0)
                        if nsc > max_nbr:
                            max_nbr = nsc
                        if nsc > sc:
                            is_peak = False
                # Keep exact Huddinge-1 peaks AND strong calibrated shoulders (sc > 0.65 * max_nbr and high z)
                if is_peak or (sc > 2.5 and sc > 0.65 * max_nbr):
                    selected.append((key, sc))
                if len(selected) >= top_n:
                    break
            return selected

        for key, _sc in _huddinge1_peaks_and_shoulders(pos_excess, top_n=6):
            ctx, nxt = key[:-1], key[-1]
            rid = f"ngram_{'_'.join(map(str, ctx))}_to_{nxt}"
            if rid not in existing:
                candidates.append(Rule(
                    rule_id=rid, kind="ngram",
                    description=f"IF prev={ctx} THEN next={nxt} (+)",
                    spec={"type": "ngram", "ctx": list(ctx), "nxt": int(nxt)},
                    polarity=+1,
                    code_bits=4.0 + k * bits_v,
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))
        for key, _sc in _huddinge1_peaks_and_shoulders(neg_excess, top_n=5):
            ctx, nxt = key[:-1], key[-1]
            rid = f"ngram_{'_'.join(map(str, ctx))}_to_{nxt}"
            if rid not in existing:
                candidates.append(Rule(
                    rule_id=rid, kind="ngram",
                    description=f"FORBID prev={ctx} -> next={nxt} (-)",
                    spec={"type": "ngram", "ctx": list(ctx), "nxt": int(nxt)},
                    polarity=-1,
                    code_bits=4.0 + k * bits_v,
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))

    # ------------------------------------------------------------------
    # 2. Distal Lag-Pair Couplings (lag = 2..max_lag)
    # ------------------------------------------------------------------
    lag_scores = []
    for lag in range(2, min(max_lag, L - 1) + 1):
        c_r = np.zeros((V, V), dtype=np.float64)
        c_g = np.zeros((V, V), dtype=np.float64)
        for i, s in enumerate(real_samples):
            sa = np.asarray(s, dtype=np.int64)
            np.add.at(c_r, (sa[: L - lag], sa[lag:]), sw_pos[i, lag:])
        for i, s in enumerate(gen_samples):
            sa = np.asarray(s, dtype=np.int64)
            np.add.at(c_g, (sa[: L - lag], sa[lag:]), sw_neg[i, lag:])
        c_r /= max(1.0, float(len(real_samples)))
        c_g /= max(1.0, float(len(gen_samples)))
        z_mat = (c_r - c_g) / np.sqrt(c_g + c_r + 0.05)
        for a in range(V):
            for b in range(V):
                zv = float(z_mat[a, b])
                if abs(zv) > 0.35:
                    lag_scores.append((abs(zv), lag, a, b, 1 if zv > 0 else -1))
    lag_scores.sort(reverse=True)
    for _, lag, a, b, pol in lag_scores[:8]:
        rid = f"lag{lag}_{a}_to_{b}"
        if rid not in existing:
            candidates.append(Rule(
                rule_id=rid, kind="lag_pair",
                description=f"IF x[t-{lag}]={a} THEN x[t]={b} ({'+' if pol > 0 else '-'})",
                spec={"type": "lag_pair", "lag": int(lag), "src": int(a), "dst": int(b)},
                polarity=pol,
                code_bits=5.0 + bits_l + 2.0 * bits_v,
                birth_cycle=cycle, lifecycle_op="emerge",
            ))

    # ------------------------------------------------------------------
    # 3. 2D Spacetime / Cellular Automaton Stencil Rules (if grid_shape given)
    # ------------------------------------------------------------------
    if grid_shape is not None:
        T, W = grid_shape
        st_r: Dict[Tuple[int, int, int, int], float] = defaultdict(float)
        st_g: Dict[Tuple[int, int, int, int], float] = defaultdict(float)
        for i, s in enumerate(real_samples):
            g = np.asarray(s, dtype=np.int64).reshape(T, W)
            sw = sw_pos[i].reshape(T, W)
            prev = g[:-1]
            left = np.roll(prev, 1, axis=1)
            right = np.roll(prev, -1, axis=1)
            nxt_g = g[1:]
            for r_i in range(T - 1):
                for c_i in range(W):
                    key = (int(left[r_i, c_i]), int(prev[r_i, c_i]), int(right[r_i, c_i]), int(nxt_g[r_i, c_i]))
                    st_r[key] += float(sw[r_i + 1, c_i])
        for i, s in enumerate(gen_samples):
            g = np.asarray(s, dtype=np.int64).reshape(T, W)
            sw = sw_neg[i].reshape(T, W)
            prev = g[:-1]
            left = np.roll(prev, 1, axis=1)
            right = np.roll(prev, -1, axis=1)
            nxt_g = g[1:]
            for r_i in range(T - 1):
                for c_i in range(W):
                    key = (int(left[r_i, c_i]), int(prev[r_i, c_i]), int(right[r_i, c_i]), int(nxt_g[r_i, c_i]))
                    st_g[key] += float(sw[r_i + 1, c_i])
        sr = max(1.0, float(len(real_samples)))
        sg = max(1.0, float(len(gen_samples)))
        ca_cands = []
        for key in set(st_r.keys()) | set(st_g.keys()):
            vr = st_r[key] / sr
            vg = st_g[key] / sg
            z = (vr - vg) / math.sqrt(vg + vr + 0.05)
            ca_cands.append((abs(z), key, 1 if z > 0 else -1))
        ca_cands.sort(reverse=True)
        for _, (l, c, r, nxt), pol in ca_cands[:12]:
            rid = f"ca_{l}{c}{r}_to_{nxt}"
            if rid not in existing:
                candidates.append(Rule(
                    rule_id=rid, kind="grid_ca",
                    description=f"CA stencil ({l},{c},{r}) -> {nxt} ({'+' if pol > 0 else '-'})",
                    spec={"type": "grid_ca", "stencil": [l, c, r], "nxt": nxt},
                    polarity=pol,
                    code_bits=5.0 + 4.0 * bits_v,
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))

    # ------------------------------------------------------------------
    # 4. Multi-Agent Dynamical Couplings (if n_agents given)
    # ------------------------------------------------------------------
    if n_agents is not None:
        M = int(n_agents)
        T = L // M
        ag_cands = []
        for off in range(M):
            for self_mode in [False, True]:
                cnt_r: Dict[Tuple[int, int, int], float] = defaultdict(float)
                cnt_g: Dict[Tuple[int, int, int], float] = defaultdict(float)
                for i, s in enumerate(real_samples):
                    g = np.asarray(s[: T * M], dtype=np.int64).reshape(T, M)
                    sw = sw_pos[i, : T * M].reshape(T, M)
                    src_g = np.roll(g[:-1], -off, axis=1)
                    for t_i in range(T - 1):
                        for a_i in range(M):
                            sv = int(g[t_i, a_i]) if self_mode else -1
                            key = (int(src_g[t_i, a_i]), sv, int(g[t_i + 1, a_i]))
                            cnt_r[key] += float(sw[t_i + 1, a_i])
                for i, s in enumerate(gen_samples):
                    g = np.asarray(s[: T * M], dtype=np.int64).reshape(T, M)
                    sw = sw_neg[i, : T * M].reshape(T, M)
                    src_g = np.roll(g[:-1], -off, axis=1)
                    for t_i in range(T - 1):
                        for a_i in range(M):
                            sv = int(g[t_i, a_i]) if self_mode else -1
                            key = (int(src_g[t_i, a_i]), sv, int(g[t_i + 1, a_i]))
                            cnt_g[key] += float(sw[t_i + 1, a_i])
                sr = max(1.0, float(len(real_samples)))
                sg = max(1.0, float(len(gen_samples)))
                for key in set(cnt_r.keys()) | set(cnt_g.keys()):
                    vr, vg = cnt_r[key] / sr, cnt_g[key] / sg
                    z = (vr - vg) / math.sqrt(vr + vg + 0.05)
                    if abs(z) > 0.35:
                        ag_cands.append((abs(z), off, key, 1 if z > 0 else -1))
        ag_cands.sort(reverse=True)
        for _, off, (src_v, self_v, nxt), pol in ag_cands[:12]:
            rid = f"agent_off{off}_s{src_v}_self{self_v}_to_{nxt}"
            if rid not in existing:
                desc = (
                    f"IF nbr(+{off})={src_v} & self={self_v} -> {nxt}"
                    if self_v >= 0 else f"IF nbr(+{off})={src_v} -> {nxt}"
                )
                candidates.append(Rule(
                    rule_id=rid, kind="coupled_agent",
                    description=f"{desc} ({'+' if pol > 0 else '-'})",
                    spec={"type": "coupled_agent", "tgt_agent": -1, "src_offset": off,
                          "src_val": src_v, "self_val": self_v, "nxt": nxt},
                    polarity=pol,
                    code_bits=6.0 + math.log2(max(2, M)) + (3.0 if self_v >= 0 else 2.0) * bits_v,
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))

    # ------------------------------------------------------------------
    # 5. Periodic / Thematic Recurrence & Positional Phase Rules
    # ------------------------------------------------------------------
    if enable_period_rules:
        per_cands = []
        for p in [2, 3, 4, 6, 8, 12, 16]:
            if p >= L:
                continue
            r_match = np.mean([np.mean(np.asarray(s[p:]) == np.asarray(s[:-p])) for s in real_samples])
            g_match = np.mean([np.mean(np.asarray(s[p:]) == np.asarray(s[:-p])) for s in gen_samples])
            diff = float(r_match - g_match)
            if abs(diff) > 0.04:
                per_cands.append((abs(diff), p, 1 if diff > 0 else -1))
        per_cands.sort(reverse=True)
        for _, p, pol in per_cands[:4]:
            rid = f"period_copy_{p}"
            if rid not in existing:
                candidates.append(Rule(
                    rule_id=rid, kind="period_copy",
                    description=f"RECURRENCE x[t] == x[t-{p}] ({'+' if pol > 0 else '-'})",
                    spec={"type": "period_copy", "period": int(p), "shift": 0},
                    polarity=pol,
                    code_bits=5.0 + bits_l,
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))

        # Positional / boundary / periodic phase tokens (e.g. phrase start/cadence)
        phase_cands = []
        for p in [4, 8, L]:
            if p > L:
                continue
            for ph in ([0, p - 1] if p == L else range(p)):
                ts = np.arange(ph, L, p)
                cr = np.zeros(V)
                cg = np.zeros(V)
                for i, s in enumerate(real_samples):
                    for t in ts:
                        cr[int(s[t])] += sw_pos[i, t]
                for i, s in enumerate(gen_samples):
                    for t in ts:
                        cg[int(s[t])] += sw_neg[i, t]
                cr /= max(1.0, len(real_samples) * len(ts))
                cg /= max(1.0, len(gen_samples) * len(ts))
                z = (cr - cg) / np.sqrt(cr + cg + 0.05)
                v_best = int(np.argmax(np.abs(z)))
                if abs(z[v_best]) > 0.4:
                    phase_cands.append((abs(z[v_best]), p, ph, v_best, 1 if z[v_best] > 0 else -1))
        phase_cands.sort(reverse=True)
        for _, p, ph, v_b, pol in phase_cands[:5]:
            rid = f"phase_p{p}_at{ph}_tok{v_b}" if p < L else f"pos{ph}_tok{v_b}"
            if rid not in existing:
                spec = (
                    {"type": "phase_token", "period": int(p), "phase": int(ph), "nxt": int(v_b)}
                    if p < L else {"type": "pos_token", "pos": int(ph), "nxt": int(v_b)}
                )
                candidates.append(Rule(
                    rule_id=rid, kind=spec["type"],
                    description=f"AT t%{p}=={ph} -> tok={v_b} ({'+' if pol > 0 else '-'})",
                    spec=spec, polarity=pol,
                    code_bits=5.0 + bits_l + bits_v,
                    birth_cycle=cycle, lifecycle_op="emerge",
                ))

    # ------------------------------------------------------------------
    # 6. Recursive / Matched-Pair Stack Closure Discovery (Zero Hint of Pair Identity!)
    # ------------------------------------------------------------------
    if enable_balance_rules and V <= 12:
        # Automatically discover matched (open, close) token pairs from count equality + prefix dominance!
        # In real sequences, a matched pair (a, b) satisfies: count(a) == count(b) almost everywhere
        # AND prefix_count(a) >= prefix_count(b) everywhere!
        cnt_real = np.zeros((len(real_samples), V), dtype=np.int32)
        for i, s in enumerate(real_samples):
            cnt_real[i] = np.bincount(np.asarray(s, dtype=np.int64), minlength=V)
        discovered_pairs: List[List[int]] = []
        for a in range(V):
            if np.mean(cnt_real[:, a]) < 0.3:
                continue
            for b in range(V):
                if a == b or np.mean(cnt_real[:, b]) < 0.3:
                    continue
                eq_rate = float(np.mean(cnt_real[:, a] == cnt_real[:, b]))
                if eq_rate < 0.70:
                    continue
                # Check prefix dominance: a precedes b
                dom_ok = 0
                for s in real_samples[:200]:
                    sa = np.asarray(s, dtype=np.int64)
                    bal = np.cumsum((sa == a).astype(np.int32) - (sa == b).astype(np.int32))
                    if np.min(bal) >= 0:
                        dom_ok += 1
                if dom_ok / max(1, min(200, len(real_samples))) >= 0.75:
                    discovered_pairs.append([a, b])

        if discovered_pairs:
            # Propose both individual pair rules AND joint multi-pair stack rules!
            pair_groups = [discovered_pairs] + [[p] for p in discovered_pairs[:3]]
            for pg in pair_groups:
                ptag = "_".join(f"{o}x{c}" for o, c in pg)
                for mode, pol, desc_tag in [
                    ("forbid_unmatched_close", -1, "FORBID unmatched close"),
                    ("match_top", +1, "MATCH top-of-stack close"),
                    ("force_close_near_end", +1, "FORCE close open stack at end"),
                    ("forbid_open_near_end", -1, "FORBID open when remaining < depth"),
                ]:
                    rid = f"bal_{mode}_{ptag}"
                    if rid not in existing:
                        candidates.append(Rule(
                            rule_id=rid, kind="balance_match",
                            description=f"STACK {desc_tag} pairs={pg}",
                            spec={"type": "balance_match", "pairs": pg, "mode": mode},
                            polarity=pol,
                            code_bits=7.0 + 2.0 * len(pg) * bits_v,
                            birth_cycle=cycle, lifecycle_op="emerge",
                        ))

    return candidates


def propose_sequence_fragment_and_specialise(
    rule: Rule,
    real_samples: Sequence[np.ndarray],
    logits_real: np.ndarray,
    vocab_size: int,
    cycle: int,
    grid_shape: Optional[Tuple[int, int]] = None,
) -> List[CandidateProposal]:
    """Automatic FRAGMENT / SPECIALISE proposer:
    Given an existing rule whose active instances show high/bimodal discriminator residuals,
    search for a secondary context guard (extra lag token or extra CA neighbor) that
    separates high-residual (rare exception!) instances from normal instances!"""
    V = int(vocab_size)
    L = len(real_samples[0])
    bits_v = math.log2(max(2, V))
    bits_l = math.log2(max(2, L))
    props: List[CandidateProposal] = []
    rtype = rule.spec["type"]

    # High-residual real samples (top 20% discriminator log-odds)
    thresh = float(np.percentile(logits_real, 80))

    if rtype == "ngram":
        ctx = rule.spec["ctx"]
        m = len(ctx)
        # Find positions where `ctx` matches in high-residual vs normal real sequences
        # and see if a guard token at lag g in {m+1..min(m+6, L-1)} predicts a DIFFERENT next token!
        cand_exc = []
        for glag in range(m + 1, min(m + 6, L)):
            hi_counts: Dict[Tuple[int, int], int] = Counter()
            tot_guard: Counter = Counter()
            for i, s in enumerate(real_samples):
                sa = np.asarray(s, dtype=np.int64)
                is_hi = logits_real[i] >= thresh
                for t in range(glag, L):
                    ok = True
                    for j, tok in enumerate(ctx):
                        if tok >= 0 and int(sa[t - m + j]) != tok:
                            ok = False
                            break
                    if ok:
                        gv = int(sa[t - glag])
                        nv = int(sa[t])
                        tot_guard[gv] += 1
                        if is_hi or nv != int(rule.spec["nxt"]):
                            hi_counts[(gv, nv)] += 1
            for (gv, nv), cnt in hi_counts.items():
                if cnt >= 5 and nv != int(rule.spec["nxt"]):
                    rate = cnt / max(1, tot_guard[gv])
                    if rate >= 0.35:
                        cand_exc.append((rate * math.sqrt(cnt), glag, gv, nv))
        cand_exc.sort(reverse=True)
        for sc, glag, gv, nv in cand_exc[:3]:
            exc_id = f"exc_{rule.rule_id}_lag{glag}_{gv}_to_{nv}"
            exc_rule = Rule(
                rule_id=exc_id, kind="context_exc",
                description=f"EXCEPTION to {rule.rule_id}: IF x[t-{glag}]=={gv} THEN x[t]={nv}",
                spec={"type": "context_exc", "ctx": list(ctx), "guard_lag": glag, "guard_val": gv, "nxt": nv},
                polarity=+1,
                code_bits=rule.code_bits + bits_l + bits_v,
                parent_ids=(rule.rule_id,),
                birth_cycle=cycle, lifecycle_op="specialise",
            )
            props.append(CandidateProposal(
                op="specialise",
                add_rules=[exc_rule],
                score=sc,
                reason=f"specialise {rule.rule_id} with rare guard x[t-{glag}]={gv} -> {nv}",
            ))

    elif rtype == "grid_ca" and grid_shape is not None:
        T, W = grid_shape
        pat = rule.spec["stencil"]
        base_nxt = int(rule.spec["nxt"])
        cand_exc = []
        for gdt, gdc in [(2, 0), (1, -2), (1, 2), (2, -1), (2, 1)]:
            hi_counts = Counter()
            tot_guard = Counter()
            for i, s in enumerate(real_samples):
                g = np.asarray(s, dtype=np.int64).reshape(T, W)
                for r in range(max(1, gdt), T):
                    for c in range(W):
                        if ((pat[0] < 0 or g[r - 1, (c - 1) % W] == pat[0])
                                and (pat[1] < 0 or g[r - 1, c] == pat[1])
                                and (pat[2] < 0 or g[r - 1, (c + 1) % W] == pat[2])):
                            gv = int(g[r - gdt, (c + gdc) % W])
                            nv = int(g[r, c])
                            tot_guard[gv] += 1
                            if nv != base_nxt:
                                hi_counts[(gv, nv)] += 1
            for (gv, nv), cnt in hi_counts.items():
                if cnt >= 6:
                    rate = cnt / max(1, tot_guard[gv])
                    if rate >= 0.30:
                        cand_exc.append((rate * math.sqrt(cnt), gdt, gdc, gv, nv))
        cand_exc.sort(reverse=True)
        for sc, gdt, gdc, gv, nv in cand_exc[:3]:
            exc_id = f"caexc_{rule.rule_id}_dt{gdt}_dc{gdc}_v{gv}_to_{nv}"
            exc_rule = Rule(
                rule_id=exc_id, kind="grid_ca_exc",
                description=f"CA EXCEPTION to {rule.rule_id}: IF cell(t-{gdt},c{gdc:+d})=={gv} -> {nv}",
                spec={"type": "grid_ca_exc", "stencil": list(pat), "guard_dt": gdt,
                      "guard_dc": gdc, "guard_val": gv, "nxt": nv},
                polarity=+1,
                code_bits=rule.code_bits + 3.0 + bits_v,
                parent_ids=(rule.rule_id,),
                birth_cycle=cycle, lifecycle_op="specialise",
            )
            props.append(CandidateProposal(
                op="specialise",
                add_rules=[exc_rule],
                score=sc,
                reason=f"specialise CA {rule.rule_id} with guard (dt={gdt},dc={gdc},v={gv})->{nv}",
            ))

    return props


def propose_sequence_merges(
    current_rules: Sequence[Rule],
    vocab_size: int,
    cycle: int,
) -> List[CandidateProposal]:
    """Automatic MERGE proposer: combine two ngram rules with same length, same target,
    1-symbol context difference (Huddinge-1), and compatible weights into a single wildcard rule!"""
    bits_v = math.log2(max(2, vocab_size))
    ngrams = [r for r in current_rules if r.spec["type"] == "ngram"]
    props: List[CandidateProposal] = []
    for i in range(len(ngrams)):
        for j in range(i + 1, len(ngrams)):
            ra, rb = ngrams[i], ngrams[j]
            ca, cb = ra.spec["ctx"], rb.spec["ctx"]
            if len(ca) != len(cb) or ra.spec["nxt"] != rb.spec["nxt"]:
                continue
            if ra.weight * rb.weight <= 0 or abs(ra.weight - rb.weight) > 1.2:
                continue
            diffs = [k for k in range(len(ca)) if ca[k] != cb[k]]
            if len(diffs) == 1:
                # Merge via wildcard (-1) if vocab_size==2 else explicit 2-context merged_ngram
                if vocab_size == 2:
                    wctx = list(ca)
                    wctx[diffs[0]] = -1
                    mid = f"ngram_{'_'.join(map(str, wctx))}_to_{ra.spec['nxt']}"
                    mrule = Rule(
                        rule_id=mid, kind="ngram",
                        description=f"MERGED prev={tuple(wctx)} -> {ra.spec['nxt']}",
                        spec={"type": "ngram", "ctx": wctx, "nxt": int(ra.spec["nxt"])},
                        polarity=ra.polarity,
                        code_bits=4.0 + len(wctx) * bits_v,
                        parent_ids=(ra.rule_id, rb.rule_id),
                        birth_cycle=cycle, lifecycle_op="merge",
                    )
                else:
                    mid = f"merged_{ra.rule_id}__{rb.rule_id}"
                    mrule = Rule(
                        rule_id=mid, kind="merged_ngram",
                        description=f"MERGED {tuple(ca)}|{tuple(cb)} -> {ra.spec['nxt']}",
                        spec={"type": "merged_ngram", "ctx_list": [list(ca), list(cb)], "nxt_list": [int(ra.spec["nxt"])]},
                        polarity=ra.polarity,
                        code_bits=min(ra.code_bits, rb.code_bits) + bits_v,
                        parent_ids=(ra.rule_id, rb.rule_id),
                        birth_cycle=cycle, lifecycle_op="merge",
                    )
                props.append(CandidateProposal(
                    op="merge",
                    add_rules=[mrule],
                    remove_rule_ids=[ra.rule_id, rb.rule_id],
                    reason=f"merge {ra.rule_id} + {rb.rule_id} -> {mid}",
                ))
    return props
