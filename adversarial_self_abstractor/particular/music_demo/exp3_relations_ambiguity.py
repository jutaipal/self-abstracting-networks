"""Experiment 3: Two-Level Musical Transformation & Correspondence Ambiguity (Astra relations/NEXT.md).

Directly tests Astra's `particular/relations/` theory on verified PD Mozart & Haydn string quartets:
  1. Discovers recurring 4-note melodic motifs causally WITHOUT fixed bar lags.
  2. Retains top-K (K <= 4) ambiguous earlier parent occurrences with strictly context-derived
     calibrated prior weights w_a (contour + rhythm + metric phase + recency — NEVER using
     the target pitch/transposition offset to set w_a!).
  3. Compares 5 strictly normalized causal coders for target pitch class pc_i in bits
     (with explicit quantized rule code bits subtracted!):
       - M0_identity_only    : motif identity only, discards parent links & transposition
       - M1_best1_greedy     : "choose one first" (commits to argmax_a w_a)
       - M2_marginalized     : "average likelihoods" over all K plausible parents using w_a
       - M3_topdown_revised  : upper-level transformation relation revises posterior over
                               previous ambiguous parent links & propagates to next return!
       - M4_wrong_prior      : Astra's reversed-prior negative control (1/w_a)
  4. Runs on untouched Test works + matched Bar-Shuffled & Transposition-Shuffled Nulls +
     Oracle-Link Synthetic Control (measuring true hidden parent recovery!).
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import minimize

from common import (
    N_PC,
    MovementScore,
    causal_beat_and_bar,
    load_curated_pd_corpus,
)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT_DIR, exist_ok=True)

PHRASE_LEN = 4  # 4-note melodic motif span
MAX_K = 4       # top-K plausible earlier parent occurrences retained
LOOKBACK = 64   # causal lookback window in phrases


def extract_phrases(mv: MovementScore) -> List[dict]:
    """Segments a movement causally into non-overlapping 4-note melodic motifs (zero lookahead)."""
    L = len(mv.iv)
    beat_q, bar_idx = causal_beat_and_bar(mv.dur_q, mv.meter_beats)
    # Causal pitch class
    pc = np.zeros(L, dtype=np.int32)
    pc[0] = int(mv.pc[0]) % 12
    for t in range(1, L):
        pc[t] = (pc[t - 1] + int(mv.iv[t])) % 12

    phrases = []
    for s in range(0, L - PHRASE_LEN + 1, PHRASE_LEN):
        # Invariant motif shape: the 3 internal intervals inside the 4-note phrase
        shape = tuple(int(mv.iv[s + j]) for j in range(1, PHRASE_LEN))
        # Coarse contour sign (-1, 0, +1) for fuzzy/ambiguous candidate matching
        contour = tuple(0 if v == 0 else (1 if v > 0 else -1) for v in shape)
        durs = tuple(int(mv.dur_q[s + j]) for j in range(PHRASE_LEN))
        phrases.append(dict(
            idx=len(phrases),
            start_note=s,
            bar=int(bar_idx[s]),
            beat_q=int(beat_q[s]),
            pc=int(pc[s]),
            shape=shape,
            contour=contour,
            durs=durs,
        ))
    return phrases


def find_candidate_parents(phrases: List[dict], max_k: int = MAX_K) -> List[List[dict]]:
    """For each phrase i, causally finds up to max_k plausible earlier occurrences (j < i).

    Candidate features use ONLY shape/contour, rhythm, metric phase, and lag (NEVER target pc_i!).
    """
    all_cands: List[List[dict]] = []
    for i, pi in enumerate(phrases):
        cands = []
        lo = max(0, i - LOOKBACK)
        for j in range(lo, i):
            pj = phrases[j]
            exact_shape = 1.0 if pi["shape"] == pj["shape"] else 0.0
            l1_shape = sum(abs(a - b) for a, b in zip(pi["shape"], pj["shape"]))
            same_contour = 1.0 if pi["contour"] == pj["contour"] else 0.0
            # Candidate eligibility: exact shape, or same contour with small interval diff <= 3
            if not (exact_shape > 0.5 or (same_contour > 0.5 and l1_shape <= 3)):
                continue
            rhythm_match = sum(1 for a, b in zip(pi["durs"], pj["durs"]) if a == b) / float(PHRASE_LEN)
            beat_match = 1.0 if pi["beat_q"] == pj["beat_q"] else 0.0
            lag = i - j
            recency = -math.log(float(lag))
            # Pre-ranking heuristic strictly from context features (no pc!)
            pre_score = 3.0 * exact_shape - 0.5 * l1_shape + 1.5 * rhythm_match + 0.5 * beat_match + 0.4 * recency
            cands.append(dict(
                parent_idx=j,
                parent_pc=pj["pc"],
                exact_shape=exact_shape,
                l1_shape=float(l1_shape),
                rhythm_match=rhythm_match,
                beat_match=beat_match,
                recency=recency,
                lag=lag,
                pre_score=pre_score,
            ))
        cands.sort(key=lambda x: -x["pre_score"])
        all_cands.append(cands[:max_k])
    return all_cands


def make_transp_null_phrases(phrases: List[dict], rng: np.random.Generator) -> List[dict]:
    """Permutes phrase starting pitch classes within a movement while preserving ALL motif shapes,
    rhythms, metric phases, and marginal pitch-class counts — disrupting transposition relations!"""
    pcs = [p["pc"] for p in phrases]
    perm = rng.permutation(len(pcs))
    out = []
    for i, p in enumerate(phrases):
        q = dict(p)
        q["pc"] = pcs[int(perm[i])]
        out.append(q)
    return out


def make_bar_null_phrases(phrases: List[dict], rng: np.random.Generator) -> List[dict]:
    """Permutes phrase blocks by bar, preserving intra-bar phrases while disrupting inter-bar sequence."""
    by_bar = defaultdict(list)
    for p in phrases:
        by_bar[p["bar"]].append(p)
    bars = list(by_bar.keys())
    rng.shuffle(bars)
    out = []
    for b in bars:
        for p in by_bar[b]:
            q = dict(p)
            q["idx"] = len(out)
            out.append(q)
    return out


class TwoLevelRelationModel:
    """Fits strictly normalized two-level transformation models on Train works.

    Lower level: calibrated prior weights w_a = softmax(theta . feat_a) over candidate parents a.
    Upper level:
      - First-order transposition law P_1(d) where d = (pc_i - pc_parent) mod 12
      - Second-order sequential relation P_2(d_i | d_{prev}) capturing sequential transposition
        conservation (d_i - d_{prev} mod 12) and tonal-answer returns!
    """

    def __init__(self):
        self.p_pc = np.ones(N_PC) / N_PC
        self.p_d1 = np.ones(N_PC) / N_PC
        self.p_dd = np.ones(N_PC) / N_PC
        self.mix_dd = 0.5  # blend between P_1(d) and P_2(d_i - d_{prev})
        self.prior_w = np.array([2.0, -0.4, 1.0, 0.4, 0.3], dtype=np.float64)
        self.model_bits_m0 = 0.0
        self.model_bits_rel = 0.0

    def _feat(self, c: dict) -> np.ndarray:
        return np.array([
            c["exact_shape"],
            c["l1_shape"],
            c["rhythm_match"],
            c["beat_match"],
            c["recency"],
        ], dtype=np.float64)

    def _cand_weights(self, cands: List[dict], wrong_prior: bool = False) -> np.ndarray:
        if len(cands) == 1:
            return np.array([1.0], dtype=np.float64)
        logits = np.array([float(np.dot(self.prior_w, self._feat(c))) for c in cands], dtype=np.float64)
        if wrong_prior:
            logits = -logits
        logits -= np.max(logits)
        w = np.exp(logits)
        return w / np.sum(w)

    def fit(self, train_mvs: List[MovementScore]):
        # Collect phrases & candidate parents across Train movements
        all_ph = []
        all_ca = []
        for mv in train_mvs:
            ph = extract_phrases(mv)
            ca = find_candidate_parents(ph)
            all_ph.append(ph)
            all_ca.append(ca)

        # 1. Fit marginal pc distribution P_0(pc) (identity-only baseline)
        c_pc = np.ones(N_PC, dtype=np.float64)
        for ph, ca in zip(all_ph, all_ca):
            for p, cands in zip(ph, ca):
                if cands:
                    c_pc[p["pc"]] += 1.0
        p_pc = c_pc / c_pc.sum()
        # Quantize to 8-bit fixed precision
        q_pc = np.maximum(1, np.round(p_pc * 256.0))
        self.p_pc = q_pc / q_pc.sum()
        self.model_bits_m0 = 8.0 * (N_PC - 1)

        # 2. Fit first-order transposition P_1(d) & second-order step P_dd(d_i - d_prev)
        #    Strictly on Train, using unambiguous (K=1) or top-1 matches for initial estimate,
        #    then jointly optimizing prior weights + blend on Train marginalized NLL!
        c_d1 = np.ones(N_PC, dtype=np.float64)
        c_dd = np.ones(N_PC, dtype=np.float64)
        for ph, ca in zip(all_ph, all_ca):
            prev_d: Optional[int] = None
            for p, cands in zip(ph, ca):
                if not cands:
                    prev_d = None
                    continue
                d_top = (p["pc"] - cands[0]["parent_pc"]) % N_PC
                c_d1[d_top] += 1.0
                if prev_d is not None:
                    c_dd[(d_top - prev_d) % N_PC] += 1.0
                prev_d = d_top

        p_d1 = c_d1 / c_d1.sum()
        p_dd = c_dd / c_dd.sum()
        q_d1 = np.maximum(1, np.round(p_d1 * 256.0))
        q_dd = np.maximum(1, np.round(p_dd * 256.0))
        self.p_d1 = q_d1 / q_d1.sum()
        self.p_dd = q_dd / q_dd.sum()

        # Precompute circulant matrices for O(1) vectorized transition lookups
        P_d1_shift = np.array([np.roll(self.p_d1, s) for s in range(N_PC)], dtype=np.float64)
        P_dd_circ = np.array([np.roll(self.p_dd, dp) for dp in range(N_PC)], dtype=np.float64)
        # Pre-pack train phrase items for fast calibration
        packed_mvs = []
        for ph, ca in zip(all_ph, all_ca):
            seq_items = []
            for p, cands in zip(ph, ca):
                if not cands:
                    seq_items.append(None)
                else:
                    feats = np.array([self._feat(c) for c in cands], dtype=np.float64)
                    ppcs = np.array([c["parent_pc"] for c in cands], dtype=np.int32)
                    p1_rows = P_d1_shift[ppcs]  # (K, 12)
                    d_cs = (p["pc"] - ppcs) % N_PC
                    seq_items.append((p["pc"], feats, ppcs, p1_rows, d_cs))
            packed_mvs.append(seq_items)

        # 3. Calibrate lower-level candidate prior weights theta and blend alpha on Train ONLY
        #    (explicitly quantized to 1/8 resolution -> 6 bits per weight!)
        def train_nll(params: np.ndarray) -> float:
            th = params[:5]
            alpha = 1.0 / (1.0 + math.exp(-float(params[5])))
            nll = 0.0
            for seq_items in packed_mvs:
                prev_d_dist = None
                for item in seq_items:
                    if item is None:
                        prev_d_dist = None
                        continue
                    pc_t, feats, ppcs, p1_rows, d_cs = item
                    logits = feats @ th
                    logits -= np.max(logits)
                    w = np.exp(logits)
                    w /= np.sum(w)
                    if prev_d_dist is not None:
                        p2_d = prev_d_dist @ P_dd_circ  # (12,)
                        # Shift by each parent_pc: P_2(pc | parent_pc) = p2_d[(pc - parent_pc) % 12]
                        p_mix = (1.0 - alpha) * p1_rows[:, pc_t] + alpha * p2_d[d_cs]
                    else:
                        p_mix = p1_rows[:, pc_t]
                    prob = float(np.dot(w, p_mix))
                    nll -= math.log(max(prob, 1e-12))
                    post_w = w * self.p_d1[d_cs]
                    s_pd = float(np.sum(post_w))
                    if s_pd > 0:
                        prev_d_dist = np.zeros(N_PC, dtype=np.float64)
                        np.add.at(prev_d_dist, d_cs, post_w / s_pd)
                    else:
                        prev_d_dist = None
            return nll + 0.1 * float(np.sum(th * th))

        x0 = np.array([1.5, -0.3, 1.0, 0.3, 0.3, 0.0], dtype=np.float64)
        opt = minimize(train_nll, x0, method="Nelder-Mead", options={"maxiter": 100})
        self.prior_w = np.round(opt.x[:5] * 8.0) / 8.0
        alpha_raw = 1.0 / (1.0 + math.exp(-float(opt.x[5])))
        self.mix_dd = float(np.round(alpha_raw * 32.0) / 32.0)
        # Explicit model bit cost for relation tables + 5 prior weights + 1 blend weight
        self.model_bits_rel = 8.0 * (N_PC - 1) + 8.0 * (N_PC - 1) + 6.0 * 5 + 5.0

    def _p_pc_given_parent(self, parent_pc: int, prev_d_dist: Optional[np.ndarray]) -> np.ndarray:
        p1 = np.roll(self.p_d1, parent_pc)
        if prev_d_dist is None:
            return p1
        p2_d = np.zeros(N_PC, dtype=np.float64)
        for dp in range(N_PC):
            if prev_d_dist[dp] > 0:
                p2_d += prev_d_dist[dp] * np.roll(self.p_dd, dp)
        p2 = np.roll(p2_d, parent_pc)
        out = (1.0 - self.mix_dd) * p1 + self.mix_dd * p2
        return out / np.sum(out)

    def evaluate_phrases(self, phrases_list: List[List[dict]]) -> dict:
        """Scores all 5 causal coders strictly in bits across a list of movements (all normalized!)."""
        bits = {
            "M0_identity_only": 0.0,
            "M1_best1_greedy": 0.0,
            "M2_marginalized": 0.0,
            "M3_topdown_revised": 0.0,
            "M4_wrong_prior": 0.0,
        }
        # Also track specifically on AMBIGUOUS returns (K >= 2 candidates!)
        ambig_bits = {k: 0.0 for k in bits}
        n_total = 0
        n_ambig = 0
        n_k_hist = defaultdict(int)
        # Track how often top-down posterior disagrees with greedy prior argmax
        n_topdown_flips = 0

        for ph in phrases_list:
            ca = find_candidate_parents(ph)
            prev_d_greedy: Optional[np.ndarray] = None
            prev_d_marg_prior: Optional[np.ndarray] = None
            prev_d_topdown: Optional[np.ndarray] = None
            prev_d_wrong: Optional[np.ndarray] = None

            for p, cands in zip(ph, ca):
                if not cands:
                    prev_d_greedy = None
                    prev_d_marg_prior = None
                    prev_d_topdown = None
                    prev_d_wrong = None
                    continue

                K = len(cands)
                n_total += 1
                n_k_hist[K] += 1
                is_ambig = (K >= 2)
                if is_ambig:
                    n_ambig += 1

                pc_true = p["pc"]
                w = self._cand_weights(cands, wrong_prior=False)
                w_wrong = self._cand_weights(cands, wrong_prior=True)
                best_a = int(np.argmax(w))

                # M0: Identity only
                b0 = -math.log2(max(float(self.p_pc[pc_true]), 1e-12))

                # M1: Best-1 greedy ("choose one first")
                p_m1 = self._p_pc_given_parent(cands[best_a]["parent_pc"], prev_d_greedy)
                assert abs(float(p_m1.sum()) - 1.0) < 1e-9
                b1 = -math.log2(max(float(p_m1[pc_true]), 1e-12))
                d_g = (pc_true - cands[best_a]["parent_pc"]) % N_PC
                prev_d_greedy = np.zeros(N_PC, dtype=np.float64)
                prev_d_greedy[d_g] = 1.0

                # M2: Marginalized alternative links (uses prior weights w_a ONLY, no top-down revision!)
                p_m2 = np.zeros(N_PC, dtype=np.float64)
                for wi, c in zip(w, cands):
                    p_m2 += wi * self._p_pc_given_parent(c["parent_pc"], prev_d_marg_prior)
                assert abs(float(p_m2.sum()) - 1.0) < 1e-9
                b2 = -math.log2(max(float(p_m2[pc_true]), 1e-12))
                # Update prev_d purely by prior weights (without top-down likelihood revision)
                next_dm = np.zeros(N_PC, dtype=np.float64)
                for wi, c in zip(w, cands):
                    next_dm[(pc_true - c["parent_pc"]) % N_PC] += wi
                prev_d_marg_prior = next_dm / next_dm.sum()

                # M3: Top-down posterior revision (upper relation updates posterior over parent a!)
                p_m3 = np.zeros(N_PC, dtype=np.float64)
                post_a = np.zeros(K, dtype=np.float64)
                for ai, (wi, c) in enumerate(zip(w, cands)):
                    p_c = self._p_pc_given_parent(c["parent_pc"], prev_d_topdown)
                    p_m3 += wi * p_c
                    post_a[ai] = wi * float(p_c[pc_true])
                assert abs(float(p_m3.sum()) - 1.0) < 1e-9
                b3 = -math.log2(max(float(p_m3[pc_true]), 1e-12))
                if float(post_a.sum()) > 0:
                    post_a /= float(post_a.sum())
                    if is_ambig and int(np.argmax(post_a)) != best_a:
                        n_topdown_flips += 1
                    next_dt = np.zeros(N_PC, dtype=np.float64)
                    for pa, c in zip(post_a, cands):
                        next_dt[(pc_true - c["parent_pc"]) % N_PC] += pa
                    prev_d_topdown = next_dt / next_dt.sum()
                else:
                    prev_d_topdown = None

                # M4: Wrong-prior control
                p_m4 = np.zeros(N_PC, dtype=np.float64)
                for wi, c in zip(w_wrong, cands):
                    p_m4 += wi * self._p_pc_given_parent(c["parent_pc"], prev_d_wrong)
                assert abs(float(p_m4.sum()) - 1.0) < 1e-9
                b4 = -math.log2(max(float(p_m4[pc_true]), 1e-12))
                next_dw = np.zeros(N_PC, dtype=np.float64)
                for wi, c in zip(w_wrong, cands):
                    next_dw[(pc_true - c["parent_pc"]) % N_PC] += wi
                prev_d_wrong = next_dw / next_dw.sum()

                for k_name, val in (
                    ("M0_identity_only", b0),
                    ("M1_best1_greedy", b1),
                    ("M2_marginalized", b2),
                    ("M3_topdown_revised", b3),
                    ("M4_wrong_prior", b4),
                ):
                    bits[k_name] += val
                    if is_ambig:
                        ambig_bits[k_name] += val

        # Net total MDL = residual bits + model bits
        m_costs = {
            "M0_identity_only": self.model_bits_m0,
            "M1_best1_greedy": self.model_bits_rel,
            "M2_marginalized": self.model_bits_rel,
            "M3_topdown_revised": self.model_bits_rel,
            "M4_wrong_prior": self.model_bits_rel,
        }
        return dict(
            n_returns=n_total,
            n_ambiguous_returns=n_ambig,
            frac_ambiguous=round(n_ambig / max(1, n_total), 4),
            k_histogram={str(k): int(v) for k, v in sorted(n_k_hist.items())},
            topdown_parent_flip_rate=round(n_topdown_flips / max(1, n_ambig), 4),
            model_bits=m_costs,
            resid_bits={k: round(v, 2) for k, v in bits.items()},
            total_mdl_bits={k: round(bits[k] + m_costs[k], 2) for k in bits},
            bits_per_return={k: round(bits[k] / max(1, n_total), 4) for k in bits},
            ambig_bits_per_return={k: round(ambig_bits[k] / max(1, n_ambig), 4) for k in bits},
            net_saved_vs_identity_bits={
                k: round((bits["M0_identity_only"] + m_costs["M0_identity_only"]) - (bits[k] + m_costs[k]), 2)
                for k in bits
            },
            marg_gain_over_best1_bits=round(bits["M1_best1_greedy"] - bits["M2_marginalized"], 2),
            topdown_gain_over_best1_bits=round(bits["M1_best1_greedy"] - bits["M3_topdown_revised"], 2),
            topdown_gain_over_marg_bits=round(bits["M2_marginalized"] - bits["M3_topdown_revised"], 2),
            wrong_prior_loss_vs_marg_bits=round(bits["M4_wrong_prior"] - bits["M2_marginalized"], 2),
        )


def run_oracle_synthetic_control(seed: int = 32100) -> dict:
    """Oracle-link synthetic two-level control (Astra relations/NEXT.md criterion 1).

    Generates recurring phrases with K=2 plausible earlier parents (true prior 75/25), where the
    hidden true parent obeys a musical sequential transposition law d_i - d_{i-1} = +2 (mod 12)
    with probability rho = 0.85, while the distractor parent has uniform random pc!
    Measures BOTH bits saved AND true hidden parent recovery (prior-only vs top-down posterior)!
    """
    rng = np.random.default_rng(seed)
    n_seq = 40
    seq_len = 30
    q = 12
    rho = 0.85
    p_step = np.full(q, (1.0 - rho) / (q - 1))
    p_step[2] = rho  # +2 semitone ascending sequence

    b_id, b_best1, b_marg, b_td, b_wrong = 0.0, 0.0, 0.0, 0.0, 0.0
    prior_acc_hits, td_acc_hits, tot = 0, 0, 0

    for _ in range(n_seq):
        d_true_prev = int(rng.integers(0, q))
        prev_d_g = np.eye(q)[d_true_prev]
        prev_d_m = np.eye(q)[d_true_prev]
        prev_d_td = np.eye(q)[d_true_prev]
        prev_d_w = np.eye(q)[d_true_prev]

        for _ in range(seq_len):
            # True parent is candidate 0 with prob 0.75, candidate 1 with prob 0.25
            true_a = 0 if rng.random() < 0.75 else 1
            w = np.array([0.75, 0.25])
            w_wrong = np.array([0.25, 0.75])
            parent_pcs = [int(rng.integers(0, q)), int(rng.integers(0, q))]
            # Draw true transposition step from p_step
            step = 2 if rng.random() < rho else int(rng.choice([x for x in range(q) if x != 2]))
            d_true = (d_true_prev + step) % q
            pc_obs = (parent_pcs[true_a] + d_true) % q

            def p_given(ppc, prev_d_dist):
                p2 = np.zeros(q)
                for dp in range(q):
                    if prev_d_dist[dp] > 0:
                        p2 += prev_d_dist[dp] * np.roll(p_step, (ppc + dp) % q)
                return p2 / p2.sum()

            b_id += math.log2(q)
            p1 = p_given(parent_pcs[0], prev_d_g)
            b_best1 += -math.log2(max(float(p1[pc_obs]), 1e-12))
            prev_d_g = np.eye(q)[(pc_obs - parent_pcs[0]) % q]

            pm = w[0] * p_given(parent_pcs[0], prev_d_m) + w[1] * p_given(parent_pcs[1], prev_d_m)
            b_marg += -math.log2(max(float(pm[pc_obs]), 1e-12))
            ndm = np.zeros(q)
            for a in (0, 1):
                ndm[(pc_obs - parent_pcs[a]) % q] += w[a]
            prev_d_m = ndm

            p_c0 = p_given(parent_pcs[0], prev_d_td)
            p_c1 = p_given(parent_pcs[1], prev_d_td)
            ptd = w[0] * p_c0 + w[1] * p_c1
            b_td += -math.log2(max(float(ptd[pc_obs]), 1e-12))
            post = np.array([w[0] * p_c0[pc_obs], w[1] * p_c1[pc_obs]])
            post /= post.sum()
            if 0 == true_a:
                prior_acc_hits += 1
            if int(np.argmax(post)) == true_a:
                td_acc_hits += 1
            ndtd = np.zeros(q)
            for a in (0, 1):
                ndtd[(pc_obs - parent_pcs[a]) % q] += post[a]
            prev_d_td = ndtd

            pw = w_wrong[0] * p_given(parent_pcs[0], prev_d_w) + w_wrong[1] * p_given(parent_pcs[1], prev_d_w)
            b_wrong += -math.log2(max(float(pw[pc_obs]), 1e-12))
            ndw = np.zeros(q)
            for a in (0, 1):
                ndw[(pc_obs - parent_pcs[a]) % q] += w_wrong[a]
            prev_d_w = ndw

            d_true_prev = d_true
            tot += 1

    return dict(
        n_returns=tot,
        bits_per_return=dict(
            M0_identity=round(b_id / tot, 4),
            M1_best1_greedy=round(b_best1 / tot, 4),
            M2_marginalized=round(b_marg / tot, 4),
            M3_topdown_revised=round(b_td / tot, 4),
            M4_wrong_prior=round(b_wrong / tot, 4),
        ),
        true_parent_recovery_prior_only=round(prior_acc_hits / tot, 4),
        true_parent_recovery_topdown=round(td_acc_hits / tot, 4),
    )


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261229)
    out = {}

    print("\n================ EXPERIMENT 3: Oracle Synthetic Control ================")
    syn = run_oracle_synthetic_control()
    out["oracle_synthetic_control"] = syn
    print(f"  Bits/ret: {syn['bits_per_return']}")
    print(f"  True parent recovery: prior_only={syn['true_parent_recovery_prior_only']*100:.1f}% -> "
          f"topdown={syn['true_parent_recovery_topdown']*100:.1f}%")

    for comp in ("Mozart", "Haydn"):
        print(f"\n================ EXPERIMENT 3: {comp} ================")
        splits, _ = load_curated_pd_corpus(comp)
        model = TwoLevelRelationModel()
        model.fit(splits["train"])
        print(f"  Fitted prior weights (quantized): {model.prior_w.tolist()} | mix_dd={model.mix_dd:.3f}")
        print(f"  Top-3 P_1(d) semitones: {[(int(i), round(float(model.p_d1[i]), 3)) for i in np.argsort(-model.p_d1)[:4]]}")
        print(f"  Top-3 P_dd(step) semis: {[(int(i), round(float(model.p_dd[i]), 3)) for i in np.argsort(-model.p_dd)[:4]]}")

        test_ph = [extract_phrases(m) for m in splits["test"]]
        val_ph = [extract_phrases(m) for m in splits["val"]]
        bar_null_ph = [make_bar_null_phrases(ph, rng) for ph in test_ph]
        tr_null_ph = [make_transp_null_phrases(ph, rng) for ph in test_ph]

        res_val = model.evaluate_phrases(val_ph)
        res_test = model.evaluate_phrases(test_ph)
        res_bar = model.evaluate_phrases(bar_null_ph)
        res_tr = model.evaluate_phrases(tr_null_ph)

        for name, r in (("val", res_val), ("test", res_test), ("bar_null", res_bar), ("transp_null", res_tr)):
            print(
                f"  [{name:11s}] ret={r['n_returns']:4d} (ambig={r['frac_ambiguous']*100:4.1f}%) | "
                f"M0={r['bits_per_return']['M0_identity_only']:.4f} "
                f"M1(best1)={r['bits_per_return']['M1_best1_greedy']:.4f} "
                f"M2(marg)={r['bits_per_return']['M2_marginalized']:.4f} "
                f"M3(topdn)={r['bits_per_return']['M3_topdown_revised']:.4f} "
                f"M4(wrong)={r['bits_per_return']['M4_wrong_prior']:.4f} | "
                f"NetSaved(M3 vs M0)={r['net_saved_vs_identity_bits']['M3_topdown_revised']:+.1f}b | "
                f"M3 vs M1={r['topdown_gain_over_best1_bits']:+.1f}b | "
                f"flips={r['topdown_parent_flip_rate']*100:.1f}%"
            )

        out[comp] = dict(
            prior_weights=model.prior_w.tolist(),
            mix_dd=model.mix_dd,
            p_d1=[round(float(x), 4) for x in model.p_d1],
            p_dd=[round(float(x), 4) for x in model.p_dd],
            val=res_val,
            test=res_test,
            bar_shuffle_null=res_bar,
            transp_shuffle_null=res_tr,
        )

    out["runtime_sec"] = round(time.time() - t0, 2)
    path = os.path.join(OUT_DIR, "exp3_relations_ambiguity_results.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved Experiment 3 results to {path} in {out['runtime_sec']}s")


if __name__ == "__main__":
    main()
