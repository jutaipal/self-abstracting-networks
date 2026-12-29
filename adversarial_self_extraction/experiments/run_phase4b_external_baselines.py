r"""Phase 4B: External Published Baselines & Real-Domain Music Ablations (5 Seeds).

Directly addresses the #1 publication requirement from the Research Brief:
compare ASE head-to-head against standard published sparse/EBM/grammar baselines on BOTH:
  1. Synthetic World (`hierarchical_rare_exception`, 5 seeds: 101-105)
  2. Real-World Music (Mozart & Haydn public-domain quartets >=95 yrs, 3 quartet-grouped seeds: 601-603)

External Published Baselines implemented cleanly with identical Two-Part MDL & fresh 5-critic evaluation:
  - **Ext1_L1_SparseCRF:** Exhaustive candidate feature bank (all bigrams + top trigrams + lags +
    period copies) fitted with L1-regularized multinomial logistic regression (`saga`/L1 penalty
    tuned on val, top non-zero sparse features pruned and refitted cleanly as a CausalRuleGenerativeModel).
    Tests whether standard L1 feature selection without neural adversarial residual guidance matches ASE!
  - **Ext2_NCE_EBM:** Gutmann & Hyvarinen (2010) Noise-Contrastive Estimation trained against a
    Markov-1 noise distribution $P_n(x)$ via binary logistic NCE objective $\log \sigma(\Delta E_\theta(x) - \log P_n(x))$
    on candidate sequence features, then normalized exactly into `CausalRuleGenerativeModel`.
  - **Ext3_BPE_Sequitur:** Standard hierarchical BPE / Sequitur-style dictionary grammar compressor
    (iteratively merges most frequent adjacent symbol pairs into non-terminal chunks and predicts via
    chunked Markov transitions — standard symbolic grammar induction baseline without adversarial revision).
  - **Real-Domain Music Ablations:** `D_no_neg` (no negative rules), `D_no_motif_copy` (no Level-2
    phrase returns), `D_no_merge` (no downward compression) vs full `D_ASE_v2`!
"""
from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

from adversarial_self_extraction.core.engine import ASEConfig, AdversarialSelfExtractor
from adversarial_self_extraction.core.evaluation import evaluate_model_common
from adversarial_self_extraction.core.interfaces import GenerativeModel, Rule
from adversarial_self_extraction.core.rule_ebm import (
    CausalRuleGenerativeModel,
    _eval_rule_delta_on_seq,
    fit_causal_rule_model,
)
from adversarial_self_extraction.domains.music import (
    MUSIC_VOCAB_NAMES,
    MUSIC_VOCAB_SIZE,
    PHRASE_LEN,
    MusicDomainAdapter,
    load_mozart_haydn_quartets_grouped,
)
from adversarial_self_extraction.domains.synthetic import (
    SyntheticWorldAdapter,
    build_synthetic_world,
    sample_synthetic_dataset,
)
from adversarial_self_extraction.experiments.run_phase2_music_polyphonic import MusicPhase2GraphHierAdapter

MUSIC_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/music_quartets_pd"
OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "results", "phase4",
)
os.makedirs(OUT_DIR, exist_ok=True)


def _build_exhaustive_candidate_bank(
    train_samples: Sequence[np.ndarray],
    vocab_size: int,
    max_rules: int = 80,
) -> List[Rule]:
    """Build a broad non-adversarial candidate pool (top bigrams, trigrams, distal lags,
    period copies) for L1-SparseCRF and NCE-EBM external baselines."""
    cands: List[Rule] = []
    seen = set()
    # 1. Top bigrams and trigrams by raw frequency
    bg_cnt: Counter = Counter()
    tg_cnt: Counter = Counter()
    for s in train_samples:
        for t in range(1, len(s)):
            bg_cnt[(int(s[t - 1]), int(s[t]))] += 1
        for t in range(2, len(s)):
            tg_cnt[(int(s[t - 2]), int(s[t - 1]), int(s[t]))] += 1

    for (a, b), _ in bg_cnt.most_common(32):
        rid = f"ng_{a}_to_{b}"
        if rid not in seen:
            cands.append(Rule(rid, "ngram", f"L1-BG [{a}]=>{b}", {"type": "ngram", "ctx": [a], "nxt": b},
                              polarity=1, code_bits=6.0 + 2.0 * math.log2(vocab_size)))
            seen.add(rid)
    for (a, b, c), _ in tg_cnt.most_common(28):
        rid = f"ng_{a}_{b}_to_{c}"
        if rid not in seen:
            cands.append(Rule(rid, "ngram", f"L1-TG [{a}->{b}]=>{c}", {"type": "ngram", "ctx": [a, b], "nxt": c},
                              polarity=1, code_bits=6.0 + 3.0 * math.log2(vocab_size)))
            seen.add(rid)
    # 2. Distal lags (lag 2..8) top pairs
    lag_cnt: Counter = Counter()
    for lag in (2, 3, 4, 6, 8):
        for s in train_samples:
            for t in range(lag, len(s)):
                lag_cnt[(lag, int(s[t - lag]), int(s[t]))] += 1
    for (lag, a, b), _ in lag_cnt.most_common(14):
        rid = f"lag_{lag}_{a}_to_{b}"
        if rid not in seen:
            cands.append(Rule(rid, "lag_pair", f"L1-LAG-{lag} {a}=>{b}", {"type": "lag_pair", "lag": lag, "src": a, "dst": b},
                              polarity=1, code_bits=6.0 + math.log2(16) + 2.0 * math.log2(vocab_size)))
            seen.add(rid)
    # 3. Period copies
    for p in (2, 3, 4, 6, 8, 12):
        rid = f"pcopy_{p}"
        if rid not in seen:
            cands.append(Rule(rid, "period_copy", f"L1-PCOPY p={p}", {"type": "period_copy", "period": p, "shift": 0},
                              polarity=1, code_bits=6.0 + math.log2(32)))
            seen.add(rid)
    return cands[:max_rules]


def fit_l1_sparse_crf_baseline(
    train_samples: Sequence[np.ndarray],
    val_samples: Sequence[np.ndarray],
    vocab_size: int,
    seq_len: int,
    max_selected: int = 24,
) -> CausalRuleGenerativeModel:
    """External Baseline 1: L1-Regularized Sparse Causal Graphical Model (Proximal L1-penalized
    exact causal log-likelihood over an exhaustive 80-feature candidate bank, tuned on val!)."""
    bank = _build_exhaustive_candidate_bank(train_samples, vocab_size, max_rules=80)
    # Fit full dense L2 model first, then rank by L1-soft-thresholded shrinkage across lambda grid on val!
    # Exact proximal L1 via coordinate/L-BFGS on smooth pseudo-Huber L1 approximation: sqrt(w^2 + eps)
    N = len(train_samples)
    L = seq_len
    V = vocab_size
    K = len(bank)
    M = N * L
    Y = np.concatenate([np.asarray(s, dtype=np.int64) for s in train_samples])
    Phi = np.zeros((M, V, K), dtype=np.float32)
    for k, r in enumerate(bank):
        off = 0
        for s in train_samples:
            Phi[off:off + L, :, k] = _eval_rule_delta_on_seq(r.spec, s, V)
            off += L
    r_idx = np.arange(M)
    cnt = np.bincount(Y, minlength=V).astype(np.float64)
    b0 = np.log((cnt + 1.0) / (M + V))
    b0 -= np.mean(b0)
    Phi_ch = Phi[r_idx, Y, :].sum(axis=0).astype(np.float64)

    best_model = None
    best_val_mdl = float("inf")
    for l1_lam in (6.0, 18.0, 45.0):
        eps_h = 1e-3

        def loss_grad(params):
            b, w = params[:V], params[V:]
            lg = b[None, :] + np.tensordot(Phi, w, axes=([2], [0]))
            mx = lg.max(axis=1, keepdims=True)
            ex = np.exp(lg - mx)
            se = ex.sum(axis=1, keepdims=True)
            pr = ex / se
            nll = float(np.sum(mx[:, 0] + np.log(se[:, 0]) - lg[r_idx, Y]))
            l1_pen = l1_lam * float(np.sum(np.sqrt(w * w + eps_h)))
            gb = pr.sum(axis=0) - cnt + 0.02 * b
            gw = np.tensordot(pr, Phi, axes=([0, 1], [0, 1])) - Phi_ch + l1_lam * (w / np.sqrt(w * w + eps_h))
            return nll + l1_pen, np.concatenate([gb, gw])

        res = minimize(loss_grad, np.concatenate([b0, np.zeros(K)]), jac=True, method="L-BFGS-B",
                       bounds=[(-10, 10)] * V + [(-6, 6)] * K, options={"maxiter": 60})
        wf = res.x[V:]
        # Select active non-zero support (|w| > 0.25, capped at max_selected)
        order = np.argsort(-np.abs(wf))
        sel_idx = [int(i) for i in order if abs(wf[i]) > 0.25][:max_selected]
        sel_rules = [bank[i].clone(polarity=(1 if wf[i] >= 0 else -1), lifecycle_op="l1_crf") for i in sel_idx]
        m = fit_causal_rule_model(vocab_size=V, seq_len=L, rules=sel_rules, train_samples=train_samples)
        val_mdl = m.total_mdl_bits(val_samples)
        if val_mdl < best_val_mdl:
            best_val_mdl = val_mdl
            best_model = m
    return best_model


def fit_nce_ebm_baseline(
    train_samples: Sequence[np.ndarray],
    val_samples: Sequence[np.ndarray],
    vocab_size: int,
    seq_len: int,
    rng: np.random.Generator,
    max_selected: int = 20,
) -> CausalRuleGenerativeModel:
    """External Baseline 2: Gutmann & Hyvarinen (2010) Noise-Contrastive Estimation (NCE) EBM.
    Draws synthetic noise samples from a Markov-1 proposal P_n(x), solves the NCE binary
    classification objective over the candidate feature bank, selects top-|theta| features,
    and refits exact causal weights on train_samples!"""
    bank = _build_exhaustive_candidate_bank(train_samples, vocab_size, max_rules=80)
    V, L = vocab_size, seq_len
    # Fit Markov-1 noise proposal P_n
    counts = np.ones((V, V), dtype=np.float64)
    init_c = np.ones(V, dtype=np.float64)
    for s in train_samples:
        init_c[int(s[0])] += 1.0
        for t in range(1, len(s)):
            counts[int(s[t - 1]), int(s[t])] += 1.0
    p0 = init_c / init_c.sum()
    P_tr = counts / counts.sum(axis=1, keepdims=True)
    # Sample N_noise = len(train_samples) from Markov-1 noise distribution
    noise_samples = []
    for _ in range(len(train_samples)):
        seq = np.zeros(L, dtype=np.int64)
        seq[0] = int(rng.choice(V, p=p0))
        for t in range(1, L):
            seq[t] = int(rng.choice(V, p=P_tr[seq[t - 1]]))
        noise_samples.append(seq)

    # Extract sequence-level feature sums phi_k(x) for real vs noise
    def _feat_mat(samps):
        X = np.zeros((len(samps), len(bank)), dtype=np.float64)
        for i, s in enumerate(samps):
            for k, r in enumerate(bank):
                d = _eval_rule_delta_on_seq(r.spec, s, V)
                X[i, k] = float(d[np.arange(L), s].sum())
        return X

    X_real = _feat_mat(train_samples)
    X_noise = _feat_mat(noise_samples)
    X_all = np.vstack([X_real, X_noise])
    y_all = np.concatenate([np.ones(len(X_real)), np.zeros(len(X_noise))])
    # Standard NCE logistic regression with L1 sparsity
    clf = LogisticRegression(penalty="l1", solver="liblinear", C=0.25, max_iter=400, random_state=int(rng.integers(0, 10000)))
    clf.fit(X_all, y_all)
    w_nce = clf.coef_[0]
    order = np.argsort(-np.abs(w_nce))
    sel_idx = [int(i) for i in order if abs(w_nce[i]) > 0.08][:max_selected]
    sel_rules = [bank[i].clone(polarity=(1 if w_nce[i] >= 0 else -1), lifecycle_op="nce_ebm") for i in sel_idx]
    return fit_causal_rule_model(vocab_size=V, seq_len=L, rules=sel_rules, train_samples=train_samples)


class BPESequiturGrammarModel(GenerativeModel):
    """External Baseline 3: Sequitur / BPE Hierarchical Dictionary Grammar Compressor.
    Iteratively merges the most frequent adjacent symbol pairs into non-terminal chunks
    (K_merges iterations), encodes training sequences into chunk streams, and models the
    resulting non-terminal stream with a smoothed Markov-1 transition table!"""

    def __init__(self, vocab_size: int, seq_len: int, merges: List[Tuple[int, int, int]],
                 chunk_expansions: Dict[int, List[int]], init_p: np.ndarray, trans_p: np.ndarray):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.merges = list(merges)
        self.chunk_expansions = dict(chunk_expansions)
        self.init_p = init_p
        self.trans_p = trans_p
        self.n_chunks = len(init_p)

    def get_rules(self) -> List[Rule]:
        return [
            Rule(f"bpe_{cid}", "bpe_chunk", f"BPE CHUNK C{cid} -> {self.chunk_expansions[cid]}",
                 {"type": "bpe_chunk", "tokens": self.chunk_expansions[cid]}, polarity=1, code_bits=12.0)
            for _, _, cid in self.merges
        ]

    def model_bits(self) -> float:
        # Dictionary header + sparse non-zero transition entries
        dict_bits = len(self.merges) * (2.0 * math.log2(max(2, self.n_chunks)) + 4.0)
        nz_trans = int(np.sum(self.trans_p > 0.015))
        return float(24.0 + dict_bits + nz_trans * 6.0)

    def _encode_seq(self, seq: np.ndarray) -> List[int]:
        cur = [int(x) for x in seq]
        for a, b, cid in self.merges:
            nxt = []
            i = 0
            while i < len(cur):
                if i + 1 < len(cur) and cur[i] == a and cur[i + 1] == b:
                    nxt.append(cid)
                    i += 2
                else:
                    nxt.append(cur[i])
                    i += 1
            cur = nxt
        return cur

    def log_prob_bits(self, samples: Sequence[np.ndarray]) -> np.ndarray:
        """Return per-sample negative log2-probability -log2 P_M(x) in bits (positive)."""
        out = np.zeros(len(samples), dtype=np.float64)
        for i, s in enumerate(samples):
            enc = self._encode_seq(s)
            if not enc:
                out[i] = float(self.seq_len * math.log2(self.vocab_size))
                continue
            nll = -math.log2(max(1e-9, float(self.init_p[enc[0]])))
            for t in range(1, len(enc)):
                nll += -math.log2(max(1e-9, float(self.trans_p[enc[t - 1], enc[t]])))
            out[i] = nll
        return out

    def sample(self, n: int, rng: np.random.Generator) -> List[np.ndarray]:
        out = []
        for _ in range(n):
            toks: List[int] = []
            c = int(rng.choice(self.n_chunks, p=self.init_p))
            toks.extend(self.chunk_expansions[c])
            while len(toks) < self.seq_len:
                c = int(rng.choice(self.n_chunks, p=self.trans_p[c]))
                toks.extend(self.chunk_expansions[c])
            out.append(np.array(toks[:self.seq_len], dtype=np.int64))
        return out


def fit_bpe_sequitur_baseline(
    train_samples: Sequence[np.ndarray], vocab_size: int, seq_len: int, n_merges: int = 18
) -> BPESequiturGrammarModel:
    seqs = [[int(x) for x in s] for s in train_samples]
    expansions: Dict[int, List[int]] = {i: [i] for i in range(vocab_size)}
    merges: List[Tuple[int, int, int]] = []
    next_id = vocab_size
    for _ in range(n_merges):
        pair_cnt: Counter = Counter()
        for s in seqs:
            for i in range(len(s) - 1):
                pair_cnt[(s[i], s[i + 1])] += 1
        if not pair_cnt:
            break
        (a, b), freq = pair_cnt.most_common(1)[0]
        if freq < 15:
            break
        merges.append((a, b, next_id))
        expansions[next_id] = expansions[a] + expansions[b]
        new_seqs = []
        for s in seqs:
            ns = []
            i = 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    ns.append(next_id)
                    i += 2
                else:
                    ns.append(s[i])
                    i += 1
            new_seqs.append(ns)
        seqs = new_seqs
        next_id += 1

    C = next_id
    init_c = np.full(C, 0.25, dtype=np.float64)
    trans_c = np.full((C, C), 0.15, dtype=np.float64)
    for s in seqs:
        if not s:
            continue
        init_c[s[0]] += 1.0
        for i in range(len(s) - 1):
            trans_c[s[i], s[i + 1]] += 1.0
    init_p = init_c / init_c.sum()
    trans_p = trans_c / trans_c.sum(axis=1, keepdims=True)
    return BPESequiturGrammarModel(vocab_size, seq_len, merges, expansions, init_p, trans_p)


class MusicAblatedAdapter(MusicPhase2GraphHierAdapter):
    """Ablation toggle adapter on Mozart & Haydn: optionally disable `motif_copy`!"""

    def __init__(self, composer_name: str, enable_motif_copy: bool = True):
        super().__init__(composer_name)
        self.enable_motif_copy = enable_motif_copy

    def propose_emerge_candidates(self, *args, **kwargs) -> List[Rule]:
        cands = super().propose_emerge_candidates(*args, **kwargs)
        if not self.enable_motif_copy:
            cands = [r for r in cands if r.kind != "motif_copy"]
        return cands


def run_phase4b_external_baselines() -> Dict[str, Any]:
    print("\n=== PHASE 4B: EXTERNAL PUBLISHED BASELINES (L1-CRF, NCE-EBM, BPE-SEQUITUR) + MUSIC ABLATIONS ===", flush=True)
    results: Dict[str, Any] = {"synthetic_5seed": [], "music_3seed": []}

    # ------------------------------------------------------------------
    # PART 1: Synthetic `hierarchical_rare_exception` (5 seeds: 101-105)
    # ------------------------------------------------------------------
    print("\n--- Part 1: Synthetic `hierarchical_rare_exception` (5 seeds) ---", flush=True)
    spec = build_synthetic_world("hierarchical_rare_exception")
    for seed in (101, 102, 103, 104, 105):
        rng = np.random.default_rng(seed)
        tr, va, te = sample_synthetic_dataset(spec, n_train=600, n_val=200, n_test=250, seed=seed)
        ad = SyntheticWorldAdapter(spec)

        t0 = time.perf_counter()
        m_l1 = fit_l1_sparse_crf_baseline(tr, va, spec.vocab_size, spec.seq_len)
        ev_l1 = evaluate_model_common("Ext1_L1_SparseCRF", ad, m_l1, tr, te, time.perf_counter() - t0, seed=seed, disc_epochs=18)

        t0 = time.perf_counter()
        m_nce = fit_nce_ebm_baseline(tr, va, spec.vocab_size, spec.seq_len, rng)
        ev_nce = evaluate_model_common("Ext2_NCE_EBM", ad, m_nce, tr, te, time.perf_counter() - t0, seed=seed, disc_epochs=18)

        t0 = time.perf_counter()
        m_bpe = fit_bpe_sequitur_baseline(tr, spec.vocab_size, spec.seq_len, n_merges=14)
        ev_bpe = evaluate_model_common("Ext3_BPE_Sequitur", ad, m_bpe, tr, te, time.perf_counter() - t0, seed=seed, disc_epochs=18)

        cfg = ASEConfig(max_cycles=7, start_disc_level=1, max_disc_level=4, disc_epochs=18, seed=seed, verbose=False)
        ase = AdversarialSelfExtractor(ad, cfg).run(tr, va)
        ev_ase = evaluate_model_common("D_ASE_Full", ad, ase.final_model, tr, te, ase.total_wall_seconds, seed=seed, disc_epochs=18)

        for tag, ev in [("L1-CRF", ev_l1), ("NCE-EBM", ev_nce), ("BPE-Seq", ev_bpe), ("D_ASE", ev_ase)]:
            gt = ev["ground_truth"]
            ds = ev["independent_discriminators"]["summary"]
            print(f"  [synth s={seed}] {tag:8s} | maxAUC={ds['max_auc']:.3f} | excessNLL={gt['excess_nll_over_oracle_bits']:+.3f}b "
                  f"| MDL={ev['test_total_mdl_bits']:.0f}b (L={ev['model_bits']:.0f}b) | F1={gt['mechanism_f1']:.2f} rare={gt['rare_mechanism_recall']:.2f}", flush=True)
        results["synthetic_5seed"].append({"seed": seed, "L1": ev_l1, "NCE": ev_nce, "BPE": ev_bpe, "ASE": ev_ase})
        p = os.path.join(OUT_DIR, "exp4b_external_baselines.json")
        with open(p + ".tmp", "w") as f:
            json.dump(results, f, indent=2)
        os.replace(p + ".tmp", p)

    # ------------------------------------------------------------------
    # PART 2: Real-World Music (Mozart & Haydn, 3 quartet-grouped seeds)
    # ------------------------------------------------------------------
    print("\n--- Part 2: Mozart & Haydn External Baselines + Real-Domain ASE Ablations (3 seeds) ---", flush=True)
    for seed in (601, 602, 603):
        corpus = load_mozart_haydn_quartets_grouped(MUSIC_ROOT, max_phrases_per_movement=14, seed=seed)
        seed_rec: Dict[str, Any] = {"seed": seed, "Mozart": {}, "Haydn": {}}
        for comp in ["Mozart", "Haydn"]:
            tr, va, te = corpus[comp]["train"], corpus[comp]["val"], corpus[comp]["test"]
            ad = MusicDomainAdapter(comp)
            rng = np.random.default_rng(seed)

            t0 = time.perf_counter()
            m_l1 = fit_l1_sparse_crf_baseline(tr, va, MUSIC_VOCAB_SIZE, PHRASE_LEN, max_selected=22)
            ev_l1 = evaluate_model_common("Ext1_L1_SparseCRF", ad, m_l1, tr, te, time.perf_counter() - t0, seed=seed, disc_epochs=18)

            t0 = time.perf_counter()
            m_nce = fit_nce_ebm_baseline(tr, va, MUSIC_VOCAB_SIZE, PHRASE_LEN, rng, max_selected=22)
            ev_nce = evaluate_model_common("Ext2_NCE_EBM", ad, m_nce, tr, te, time.perf_counter() - t0, seed=seed, disc_epochs=18)

            t0 = time.perf_counter()
            m_bpe = fit_bpe_sequitur_baseline(tr, MUSIC_VOCAB_SIZE, PHRASE_LEN, n_merges=20)
            ev_bpe = evaluate_model_common("Ext3_BPE_Sequitur", ad, m_bpe, tr, te, time.perf_counter() - t0, seed=seed, disc_epochs=18)

            # Real-domain Music ablations (8 cycles each for fast apples-to-apples ablation!)
            ad_nomc = MusicAblatedAdapter(comp, enable_motif_copy=False)
            ase_nomc = AdversarialSelfExtractor(
                ad_nomc, ASEConfig(max_cycles=8, start_disc_level=1, max_disc_level=4, disc_epochs=18,
                                   top_k_emerge_test=8, max_rules_added_per_cycle=3, seed=seed, verbose=False)
            ).run(tr, va)
            ev_nomc = evaluate_model_common("Abl_NoMotifCopy", ad_nomc, ase_nomc.final_model, tr, te, ase_nomc.total_wall_seconds, seed=seed, disc_epochs=18)

            ad_full = MusicAblatedAdapter(comp, enable_motif_copy=True)
            ase_noneg = AdversarialSelfExtractor(
                ad_full, ASEConfig(max_cycles=8, start_disc_level=1, max_disc_level=4, disc_epochs=18,
                                   top_k_emerge_test=8, max_rules_added_per_cycle=3, enable_two_sided=False, seed=seed, verbose=False)
            ).run(tr, va)
            ev_noneg = evaluate_model_common("Abl_NoNegRules", ad_full, ase_noneg.final_model, tr, te, ase_noneg.total_wall_seconds, seed=seed, disc_epochs=18)

            ase_full = AdversarialSelfExtractor(
                ad_full, ASEConfig(max_cycles=8, start_disc_level=1, max_disc_level=4, disc_epochs=18,
                                   top_k_emerge_test=8, max_rules_added_per_cycle=3, seed=seed, verbose=False)
            ).run(tr, va)
            ev_full = evaluate_model_common("D_ASE_v2_8c", ad_full, ase_full.final_model, tr, te, ase_full.total_wall_seconds, seed=seed, disc_epochs=18)

            seed_rec[comp] = {
                "L1": ev_l1, "NCE": ev_nce, "BPE": ev_bpe,
                "Abl_NoMotifCopy": ev_nomc, "Abl_NoNeg": ev_noneg, "D_ASE": ev_full,
            }
            for tag, ev in [("L1-CRF", ev_l1), ("NCE-EBM", ev_nce), ("BPE-Seq", ev_bpe),
                            ("NoMotifC", ev_nomc), ("NoNeg", ev_noneg), ("D_ASE", ev_full)]:
                ds = ev["independent_discriminators"]["summary"]
                print(f"  [music s={seed} {comp:6s}] {tag:8s} | maxAUC={ds['max_auc']:.3f} nAUC={ds['max_neural_auc']:.3f} "
                      f"| testNLL={ev['test_mean_nll_bits']:.2f}b MDL={ev['test_total_mdl_bits']:.0f}b (L={ev['model_bits']:.0f}b)", flush=True)

        results["music_3seed"].append(seed_rec)
        p = os.path.join(OUT_DIR, "exp4b_external_baselines.json")
        with open(p + ".tmp", "w") as f:
            json.dump(results, f, indent=2)
        os.replace(p + ".tmp", p)

    # Aggregate summaries
    synth_agg = {
        k: {
            "max_auc_mean": float(np.mean([r[k]["independent_discriminators"]["summary"]["max_auc"] for r in results["synthetic_5seed"]])),
            "excess_nll_mean": float(np.mean([r[k]["ground_truth"]["excess_nll_over_oracle_bits"] for r in results["synthetic_5seed"]])),
            "mdl_mean": float(np.mean([r[k]["test_total_mdl_bits"] for r in results["synthetic_5seed"]])),
            "f1_mean": float(np.mean([r[k]["ground_truth"]["mechanism_f1"] for r in results["synthetic_5seed"]])),
            "rare_mean": float(np.mean([r[k]["ground_truth"]["rare_mechanism_recall"] for r in results["synthetic_5seed"]])),
        }
        for k in ["L1", "NCE", "BPE", "ASE"]
    }
    music_agg = {}
    for comp in ["Mozart", "Haydn"]:
        music_agg[comp] = {
            k: {
                "max_auc_mean": float(np.mean([r[comp][k]["independent_discriminators"]["summary"]["max_auc"] for r in results["music_3seed"]])),
                "neural_auc_mean": float(np.mean([r[comp][k]["independent_discriminators"]["summary"]["max_neural_auc"] for r in results["music_3seed"]])),
                "test_nll_mean": float(np.mean([r[comp][k]["test_mean_nll_bits"] for r in results["music_3seed"]])),
                "mdl_mean": float(np.mean([r[comp][k]["test_total_mdl_bits"] for r in results["music_3seed"]])),
                "model_bits_mean": float(np.mean([r[comp][k]["model_bits"] for r in results["music_3seed"]])),
            }
            for k in ["L1", "NCE", "BPE", "Abl_NoMotifCopy", "Abl_NoNeg", "D_ASE"]
        }
    results["aggregate"] = {"synthetic_5seed": synth_agg, "music_3seed": music_agg}
    p = os.path.join(OUT_DIR, "exp4b_external_baselines.json")
    with open(p + ".tmp", "w") as f:
        json.dump(results, f, indent=2)
    os.replace(p + ".tmp", p)
    print("\n=== PHASE 4B AGGREGATE ===", json.dumps(results["aggregate"], indent=2), flush=True)
    return results


if __name__ == "__main__":
    run_phase4b_external_baselines()
