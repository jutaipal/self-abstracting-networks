"""Complex Sequential & `autoseed_graph` Music Benchmark (Mozart & Haydn Public-Domain Quartets).

Tests Problem 1 (Anytime Telescoping Kraft Guard) + Problem 2 (Fluid-vs-Crystal MDL Switch)
+ Inference-Time Self-Abstraction (ITSA) on a genuinely complex, non-additive, hierarchical
symbolic-graph domain:
  - **Real >=95-year-old Public-Domain 4-Voice String Quartets** (Mozart Breitkopf & Haertel
    1881-1882; Haydn 1772-1846 editions; strict quartet-level 60/20/20 Train/Val/Test split,
    ZERO movement leakage from any quartet!).
  - **Compiled C-core `autoseed_graph.fastmotifs`** (`count_fragments` + Huddinge-1 edit-graph
    `local_maxima` + shoulders) over multi-scale music score graphs (adjacent steps + beat/bar
    skips + 4-step motive echoes + 8-step phrase links) mining BOTH positive (idiomatic) AND
    negative (forbidden/taboo) `graph_triad` motifs alongside higher-order `ngram`, `lag_pair`,
    `period_copy`, and Level-2 `motif_copy` rules!

Explicitly evaluates the full AGENTS.md F45 multi-metric vector:
  1. **Explicit Additive / Local Markov Ceiling (`Order-1 Bigram`)**: proves genuine higher-order
     & long-range non-additive musical syntax exists beyond pairwise adjacent transitions.
  2. **Model Ladder:**
       - `Unigram_Order0`
       - `Bigram_Order1_Ceiling` (exact additive/local Markov baseline)
       - `Causal_Neural_GRU_LM` (GPU end-to-end neural upper bound)
       - `Autoseed_OneShot_Graph` (one-shot `autoseed_graph` C-core extraction, no iterative loop)
       - `Legacy_FixedGate_ASE` (iterative `autoseed_graph` + ASE with fixed 0.5-bit gate)
       - `Kraft_Autoseed_Crystal` (Problem-1 Anytime Telescoping Kraft Guard + backward contraction)
       - `Kraft_Crystal_Plus_FluidLM` (Problem-2 Fluid-vs-Crystal MDL Switch adding compact shrunk
         neural residual strictly if validation gain clears `b_sw + Kraft + param_bits`)
       - `Kraft_Crystal_Plus_ITSA_FluidSwitch` (strictly causal per-movement deployment ITSA
         deciding between Frozen Crystal, Sparse Crystal Motif Recalibration, and Dense Fluid
         Transition Shift under Problem-2 MDL!)
  3. **Multi-Metric Vector:** held-out NLL (bits/event & bits/phrase), rare/high-surprise stratum
     NLL, catastrophic surprise rate (> 5.0 bits), q99 surprise, composer attribution AUROC
     (Mozart vs Haydn LLR on unseen test quartets), model bits / k_eff, runtime.
  4. **Two Mandatory Null Controls:**
       - Training Stationary-Markov Null (10 null corpora): Legacy Fixed-Gate FWER vs Kraft FWER!
       - Deployment Stationary-Movement Null (50 null movements): ITSA false-switch FWER & NLL delta!
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
ASE_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/san-adversarial-self-extraction")
AUTOSEED_ROOT = Path("/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
MUSIC_ROOT = "/home/agy/.gemini/antigravity-cli/scratch/music_quartets_pd"

for p in (str(AUTOSEED_ROOT), str(ASE_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from adversarial_self_abstractor.proposer_router import kraft_selection_bits
from adversarial_self_extraction.core.autoseed_graph_bridge import (
    mine_autoseed_graph_contrastive,
    verify_autoseed_graph_available,
)
from adversarial_self_extraction.core.interfaces import Rule
from adversarial_self_extraction.core.rule_ebm import (
    CausalRuleGenerativeModel,
    _eval_rule_delta_on_seq,
    fit_causal_rule_model,
)
from adversarial_self_extraction.domains.music import (
    MUSIC_VOCAB_NAMES,
    MUSIC_VOCAB_SIZE,
    PHRASE_LEN,
    load_mozart_haydn_quartets_grouped,
    parse_quartet_kern_file,
)

OUT_DIR = REPO_ROOT / "runs" / "complex_pwm500_music"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Multi-Scale Music Phrase -> Labelled DiGraph for `autoseed_graph.fastmotifs`
# ---------------------------------------------------------------------------
EDGE_LAGS = {1: 1, 2: 2, 3: 4, 4: 8}
EDGE_NAMES = {1: "step+1", 2: "beat+2", 3: "bar+4", 4: "phrase+8"}


def phrase_to_music_digraph(seq: np.ndarray) -> nx.DiGraph:
    """Encode a 32-step transposition-invariant musical phrase as a labelled multi-scale DiGraph."""
    G = nx.DiGraph()
    L = len(seq)
    for t in range(L):
        G.add_node(t, label=str(int(seq[t])))
    for etype, lag in EDGE_LAGS.items():
        for t in range(L - lag):
            G.add_edge(t, t + lag, etype=etype)
    return G


def graph_motif_to_causal_rule(motif: Dict[str, Any], cycle: int) -> Optional[Rule]:
    """Convert a discovered `autoseed_graph.fastmotifs` k=2 or k=3 multi-scale music graph motif
    into an exact causal rule (`ngram`, `lag_pair`, or `graph_triad`) for `CausalRuleGenerativeModel`!
    """
    k = int(motif["k"])
    n_labs = [int(x) for x in motif["node_labels"]]
    edges = motif["edges"]  # list of (i, j, etype)
    pol = int(motif["polarity"])
    if not edges:
        return None

    if k == 2:
        # Directed edge u -> v with lag = EDGE_LAGS[etype]
        u, v, et = edges[0]
        lag = EDGE_LAGS.get(et, 1)
        src_tok, dst_tok = n_labs[u], n_labs[v]
        if lag == 1:
            rid = f"ag_ng2_{src_tok}_{dst_tok}_{'p' if pol > 0 else 'n'}"
            spec = {"type": "ngram", "ctx": (src_tok,), "nxt": dst_tok}
            desc = f"AG2 [{MUSIC_VOCAB_NAMES[src_tok]}]->{MUSIC_VOCAB_NAMES[dst_tok]} ({'+' if pol > 0 else '-'})"
        else:
            rid = f"ag_lag{lag}_{src_tok}_{dst_tok}_{'p' if pol > 0 else 'n'}"
            spec = {"type": "lag_pair", "lag": lag, "src": src_tok, "dst": dst_tok}
            desc = f"AG2 lag={lag} {MUSIC_VOCAB_NAMES[src_tok]}->{MUSIC_VOCAB_NAMES[dst_tok]} ({'+' if pol > 0 else '-'})"
        return Rule(
            rule_id=rid, kind="autoseed_graph_k2", spec=spec,
            description=desc, polarity=pol, birth_cycle=cycle,
            lifecycle_op="autoseed_graph_fastmotifs",
        )

    if k == 3:
        # Find a sink node `t_idx` with incoming edges from the other two nodes, OR a chain a->b->c!
        in_edges = {0: [], 1: [], 2: []}
        for u, v, et in edges:
            in_edges[v].append((u, EDGE_LAGS.get(et, 1)))
        # Case A: common sink v with incoming (u1, lag1) and (u2, lag2) -> exact causal graph_triad!
        for sink in (0, 1, 2):
            inc = in_edges[sink]
            if len(inc) >= 2:
                (u1, l1), (u2, l2) = inc[0], inc[1]
                if l1 != l2:
                    if l1 < l2:
                        (u1, l1), (u2, l2) = (u2, l2), (u1, l1)
                    ta, tb, nxt = n_labs[u1], n_labs[u2], n_labs[sink]
                    rid = f"ag_tri_L{l1}L{l2}_{ta}_{tb}_{nxt}_{'p' if pol > 0 else 'n'}"
                    spec = {"type": "graph_triad", "lag_a": l1, "lag_b": l2, "tok_a": ta, "tok_b": tb, "nxt": nxt}
                    desc = (
                        f"AG3_TRIAD (-{l1}:{MUSIC_VOCAB_NAMES[ta]} & -{l2}:{MUSIC_VOCAB_NAMES[tb]})"
                        f"->{MUSIC_VOCAB_NAMES[nxt]} ({'+' if pol > 0 else '-'})"
                    )
                    return Rule(
                        rule_id=rid, kind="autoseed_graph_k3", spec=spec,
                        description=desc, polarity=pol, birth_cycle=cycle,
                        lifecycle_op="autoseed_graph_fastmotifs",
                    )
        # Case B: directed chain a -l1-> b -l2-> c -> lag_a = l1 + l2, lag_b = l2!
        for mid in (0, 1, 2):
            inc_m = in_edges[mid]
            out_m = [(v, EDGE_LAGS.get(et, 1)) for (u, v, et) in edges if u == mid]
            if len(inc_m) == 1 and len(out_m) == 1:
                u_prev, l1 = inc_m[0]
                v_next, l2 = out_m[0]
                if u_prev != v_next:
                    la, lb = l1 + l2, l2
                    ta, tb, nxt = n_labs[u_prev], n_labs[mid], n_labs[v_next]
                    if la == 2 and lb == 1:
                        rid = f"ag_ng3_{ta}_{tb}_{nxt}_{'p' if pol > 0 else 'n'}"
                        spec = {"type": "ngram", "ctx": (ta, tb), "nxt": nxt}
                    else:
                        rid = f"ag_chn_L{la}L{lb}_{ta}_{tb}_{nxt}_{'p' if pol > 0 else 'n'}"
                        spec = {"type": "graph_triad", "lag_a": la, "lag_b": lb, "tok_a": ta, "tok_b": tb, "nxt": nxt}
                    desc = (
                        f"AG3_CHAIN (-{la}:{MUSIC_VOCAB_NAMES[ta]} -> -{lb}:{MUSIC_VOCAB_NAMES[tb]})"
                        f"->{MUSIC_VOCAB_NAMES[nxt]} ({'+' if pol > 0 else '-'})"
                    )
                    return Rule(
                        rule_id=rid, kind="autoseed_graph_k3", spec=spec,
                        description=desc, polarity=pol, birth_cycle=cycle,
                        lifecycle_op="autoseed_graph_fastmotifs",
                    )
    return None


# ---------------------------------------------------------------------------
# 2. Exact Order-0 Unigram & Order-1 Bigram Markov Baselines (Additive Ceiling!)
# ---------------------------------------------------------------------------
class MarkovCeilingModel:
    """Exact Laplace-smoothed Order-0 or Order-1 Markov chain on 16-symbol music."""

    def __init__(self, order: int = 1, V: int = MUSIC_VOCAB_SIZE, alpha: float = 0.5):
        self.order = int(order)
        self.V = int(V)
        self.alpha = float(alpha)
        self.p0 = np.ones(V) / V
        self.p1 = np.ones((V, V)) / V

    def fit(self, seqs: Sequence[np.ndarray]) -> "MarkovCeilingModel":
        c0 = np.full(self.V, self.alpha, dtype=np.float64)
        c1 = np.full((self.V, self.V), self.alpha, dtype=np.float64)
        for s in seqs:
            for t, tok in enumerate(s):
                c0[int(tok)] += 1.0
                if t > 0:
                    c1[int(s[t - 1]), int(tok)] += 1.0
        self.p0 = c0 / c0.sum()
        self.p1 = c1 / c1.sum(axis=1, keepdims=True)
        return self

    def token_log_probs_bits(self, seqs: Sequence[np.ndarray]) -> np.ndarray:
        """Return array of shape (N, L) giving -log2 P(x_t | x_{<t}) for every token."""
        N = len(seqs)
        L = len(seqs[0])
        out = np.zeros((N, L), dtype=np.float64)
        for i, s in enumerate(seqs):
            out[i, 0] = -math.log2(max(float(self.p0[int(s[0])]), 1e-12))
            for t in range(1, L):
                p = self.p1[int(s[t - 1]), int(s[t])] if self.order == 1 else self.p0[int(s[t])]
                out[i, t] = -math.log2(max(float(p), 1e-12))
        return out

    def sample(self, n: int, L: int, rng: np.random.Generator) -> List[np.ndarray]:
        out = []
        for _ in range(n):
            seq = np.zeros(L, dtype=np.int64)
            seq[0] = int(rng.choice(self.V, p=self.p0))
            for t in range(1, L):
                p = self.p1[seq[t - 1]] if self.order == 1 else self.p0
                seq[t] = int(rng.choice(self.V, p=p))
            out.append(seq)
        return out

    def k_eff(self) -> int:
        return (self.V - 1) if self.order == 0 else (self.V * (self.V - 1))


# ---------------------------------------------------------------------------
# 3. GPU Causal Neural GRU LM & Compact Fluid Residual GRU (Problem 2 Switch!)
# ---------------------------------------------------------------------------
class CausalMusicGRULM(nn.Module):
    def __init__(self, V: int = MUSIC_VOCAB_SIZE, emb_dim: int = 24, hidden: int = 64, n_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.V = V
        self.emb = nn.Embedding(V + 1, emb_dim)  # V is BOS token
        self.gru = nn.GRU(emb_dim, hidden, num_layers=n_layers, batch_first=True, dropout=dropout if n_layers > 1 else 0.0)
        self.head = nn.Linear(hidden, V)

    def forward(self, x_tokens: torch.Tensor) -> torch.Tensor:
        # x_tokens: (B, L) int64 -> returns logits (B, L, V) predicting x_tokens[:, t] from BOS + x_tokens[:, :t]
        B, L = x_tokens.shape
        bos = torch.full((B, 1), self.V, dtype=torch.long, device=x_tokens.device)
        inp = torch.cat([bos, x_tokens[:, :-1]], dim=1)
        h, _ = self.gru(self.emb(inp))
        return self.head(h)


def train_causal_gru(
    train_seqs: Sequence[np.ndarray],
    val_seqs: Sequence[np.ndarray],
    base_logits_tr: Optional[np.ndarray] = None,
    base_logits_va: Optional[np.ndarray] = None,
    hidden: int = 64,
    n_layers: int = 2,
    weight_decay: float = 5e-3,
    epochs: int = 35,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Tuple[CausalMusicGRULM, float]:
    """Train either a standalone Causal GRU LM (base_logits=None) OR a compact L2-shrunk
    Fluid residual GRU on top of a frozen Crystal model's exact causal logits!"""
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    X_tr = torch.tensor(np.stack(train_seqs), dtype=torch.long, device=device)
    X_va = torch.tensor(np.stack(val_seqs), dtype=torch.long, device=device)
    B_tr = torch.tensor(base_logits_tr, dtype=torch.float32, device=device) if base_logits_tr is not None else None
    B_va = torch.tensor(base_logits_va, dtype=torch.float32, device=device) if base_logits_va is not None else None

    model = CausalMusicGRULM(V=MUSIC_VOCAB_SIZE, emb_dim=20 if hidden <= 32 else 24, hidden=hidden, n_layers=n_layers).to(device)
    if B_tr is not None:
        # Small head init so residual starts near 0 (clean additive residual on Crystal logits)
        nn.init.normal_(model.head.weight, std=0.02)
        nn.init.zeros_(model.head.bias)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_loss = float("inf")
    best_state = None
    N = X_tr.shape[0]
    bs = 64
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(N, device=device)
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            opt.zero_grad(set_to_none=True)
            logits = model(X_tr[idx])
            if B_tr is not None:
                logits = logits + B_tr[idx]
            loss = F.cross_entropy(logits.reshape(-1, MUSIC_VOCAB_SIZE), X_tr[idx].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            lv = model(X_va)
            if B_va is not None:
                lv = lv + B_va
            vloss = float(F.cross_entropy(lv.reshape(-1, MUSIC_VOCAB_SIZE), X_va.reshape(-1)).item())
        if vloss < best_loss:
            best_loss = vloss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, round(time.perf_counter() - t0, 2)


def eval_gru_token_bits(
    model: CausalMusicGRULM,
    seqs: Sequence[np.ndarray],
    device: torch.device,
    base_logits: Optional[np.ndarray] = None,
) -> np.ndarray:
    X = torch.tensor(np.stack(seqs), dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        logits = model(X)
        if base_logits is not None:
            logits = logits + torch.tensor(base_logits, dtype=torch.float32, device=device)
        lp = F.log_softmax(logits, dim=-1) / math.log(2.0)
        tok_nll = -lp.gather(2, X.unsqueeze(-1)).squeeze(-1)
    return tok_nll.cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# 4. Exact Causal Crystal Grammar (Bigram Base + `autoseed_graph` Higher-Order Rules!)
# ---------------------------------------------------------------------------
class CrystalRulePack:
    def __init__(self, rules: Sequence[Rule], theta: np.ndarray):
        self.rules = list(rules)
        self.theta = np.asarray(theta, dtype=np.float64)


def compute_crystal_logits(
    bigram: MarkovCeilingModel,
    rule_model: Optional[CrystalRulePack],
    seqs: Sequence[np.ndarray],
) -> np.ndarray:
    """Compute exact causal log-odds logits (N, L, V) combining the Order-1 Bigram base
    with the higher-order `autoseed_graph` + Level-2 Crystal rules!

    Using Bigram as the base ensures every discovered rule represents GENUINELY NON-ADDITIVE
    higher-order syntax (3-grams, negative taboos, distal lag pairs, 3-node graph triads,
    and Level-2 thematic phrase returns) BEYOND the local Order-1 Markov ceiling!
    """
    N = len(seqs)
    L = len(seqs[0])
    V = bigram.V
    log_p0 = np.log(np.clip(bigram.p0, 1e-9, 1.0))
    log_p1 = np.log(np.clip(bigram.p1, 1e-9, 1.0))
    logits = np.zeros((N, L, V), dtype=np.float64)
    for i, s in enumerate(seqs):
        logits[i, 0, :] = log_p0
        logits[i, 1:, :] = log_p1[s[:-1]]

    if rule_model is not None and len(rule_model.rules) > 0:
        for r, th in zip(rule_model.rules, rule_model.theta):
            if abs(float(th)) < 1e-8:
                continue
            for i, s in enumerate(seqs):
                logits[i] += float(th) * _eval_rule_delta_on_seq(r.spec, s, V)
    return logits


def fit_bigram_plus_rules(
    bigram: MarkovCeilingModel,
    rules: Sequence[Rule],
    train_seqs: Sequence[np.ndarray],
    l2_reg: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Globally convex L-BFGS-B fit of rule weights theta on top of fixed Bigram base logits."""
    from scipy.optimize import minimize

    N = len(train_seqs)
    L = len(train_seqs[0])
    V = bigram.V
    base_logits = compute_crystal_logits(bigram, None, train_seqs)  # (N, L, V)
    K = len(rules)
    if K == 0:
        return np.zeros(0, dtype=np.float64), base_logits

    # Precompute sparse delta tensors (K, N, L, V)
    Y = np.stack(train_seqs, axis=0)  # (N, L)
    # Compact representation: compute per-rule delta arrays
    deltas = np.zeros((K, N, L, V), dtype=np.float32)
    for k, r in enumerate(rules):
        for i, s in enumerate(train_seqs):
            deltas[k, i] = _eval_rule_delta_on_seq(r.spec, s, V)

    idx_n = np.arange(N)[:, None]
    idx_l = np.arange(L)[None, :]
    obs_feat = np.array([deltas[k, idx_n, idx_l, Y].sum() for k in range(K)], dtype=np.float64)

    def obj_and_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        logits = base_logits + np.tensordot(theta, deltas, axes=(0, 0))
        m = logits.max(axis=-1, keepdims=True)
        ex = np.exp(logits - m)
        Z = ex.sum(axis=-1, keepdims=True)
        probs = ex / Z
        lse = m.squeeze(-1) + np.log(Z.squeeze(-1))
        chosen = logits[idx_n, idx_l, Y]
        nll = float(np.sum(lse - chosen)) + 0.5 * l2_reg * float(np.sum(theta * theta))
        exp_feat = np.tensordot(deltas, probs, axes=([1, 2, 3], [0, 1, 2]))
        grad = (exp_feat - obs_feat) + l2_reg * theta
        return nll, grad

    res = minimize(obj_and_grad, np.zeros(K, dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 60})
    theta = res.x.astype(np.float64)
    return theta, base_logits + np.tensordot(theta, deltas, axes=(0, 0))


def logits_to_token_bits(logits: np.ndarray, seqs: Sequence[np.ndarray]) -> np.ndarray:
    Y = np.stack(seqs, axis=0)
    m = logits.max(axis=-1, keepdims=True)
    lse = m.squeeze(-1) + np.log(np.exp(logits - m).sum(axis=-1))
    idx_n = np.arange(len(seqs))[:, None]
    idx_l = np.arange(Y.shape[1])[None, :]
    chosen = logits[idx_n, idx_l, Y]
    return (lse - chosen) / math.log(2.0)


def sample_from_bigram_plus_rules(
    bigram: MarkovCeilingModel,
    rules: Sequence[Rule],
    theta: np.ndarray,
    n: int,
    L: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Exact causal ancestral forward sampling from Bigram + higher-order Crystal rules."""
    V = bigram.V
    log_p0 = np.log(np.clip(bigram.p0, 1e-9, 1.0))
    log_p1 = np.log(np.clip(bigram.p1, 1e-9, 1.0))
    # Build dummy CausalRuleGenerativeModel for fast incremental sampling
    out = []
    for _ in range(n):
        seq = np.zeros(L, dtype=np.int64)
        for t in range(L):
            lg = log_p0.copy() if t == 0 else log_p1[seq[t - 1]].copy()
            if len(rules) > 0:
                pref = seq[: t + 1]
                for r, th in zip(rules, theta):
                    sp = r.spec
                    rt = sp["type"]
                    if rt == "ngram":
                        ctx = sp["ctx"]
                        m = len(ctx)
                        if t >= m and all(tok < 0 or seq[t - m + j] == tok for j, tok in enumerate(ctx)):
                            lg[int(sp["nxt"])] += th
                    elif rt == "lag_pair":
                        lag = int(sp["lag"])
                        if t >= lag and seq[t - lag] == int(sp["src"]):
                            lg[int(sp["dst"])] += th
                    elif rt == "graph_triad":
                        la, lb = int(sp["lag_a"]), int(sp["lag_b"])
                        if t >= max(la, lb) and seq[t - la] == int(sp["tok_a"]) and seq[t - lb] == int(sp["tok_b"]):
                            lg[int(sp["nxt"])] += th
                    elif rt == "period_copy":
                        per = int(sp["period"])
                        if t >= per:
                            lg[int(seq[t - per])] += th
                    elif rt == "motif_copy":
                        per = int(sp["period"])
                        if t >= per + 1 and seq[t - 1] == seq[t - 1 - per]:
                            lg[int(seq[t - per])] += th
                    elif rt == "run_cap":
                        mr = int(sp["min_run"])
                        if t >= mr and all(seq[t - 1 - j] == seq[t - 1] for j in range(1, mr)):
                            lg[int(seq[t - 1])] += th
            lg -= lg.max()
            p = np.exp(lg)
            p /= p.sum()
            seq[t] = int(rng.choice(V, p=p))
        out.append(seq)
    return out


def propose_higher_order_candidates(
    real_seqs: Sequence[np.ndarray],
    gen_seqs: Sequence[np.ndarray],
    existing_ids: set,
    cycle: int,
    use_autoseed_graph: bool = True,
) -> List[Rule]:
    """Propose strictly higher-order non-additive music rules (beyond Order-1 Bigram!):
      1. Compiled C-core `autoseed_graph.fastmotifs` (k=2 distal lags + k=3 multi-scale graph triads,
         BOTH positive enriched peaks AND negative depleted forbidden holes!)
      2. Level-2 structural music rules: `period_copy` (bar/phrase echo), `motif_copy` (thematic
         antecedent-consequent return at lag 4, 8, 12, 16), and `run_cap` (trill/repeat regulation).
      3. High-z 3-grams (signed positive & negative).
    """
    cands: List[Rule] = []
    seen = set(existing_ids)

    # 1. Real compiled C-core `autoseed_graph.fastmotifs` contrastive graph-motif mining!
    if use_autoseed_graph:
        r_graphs = [phrase_to_music_digraph(s) for s in real_seqs[:220]]
        g_graphs = [phrase_to_music_digraph(s) for s in gen_seqs[:220]]
        pos_m, neg_m = mine_autoseed_graph_contrastive(
            r_graphs, g_graphs,
            ks=(2, 3),
            edge_label="etype",
            edge_label_names=EDGE_NAMES,
            min_count=10,
            top_pos=12,
            top_neg=8,
            max_graphs_per_side=220,
            threads=4,
        )
        for m in pos_m + neg_m:
            rule = graph_motif_to_causal_rule(m, cycle=cycle)
            if rule is None or rule.rule_id in seen:
                continue
            # Skip order-1 bigrams (already captured by exact Bigram base!)
            if rule.spec["type"] == "ngram" and len(rule.spec["ctx"]) < 2:
                continue
            seen.add(rule.rule_id)
            cands.append(rule)

    # 2. Level-2 hierarchical music structural rules (thematic returns & run regulation)
    for per in (4, 8, 12, 16):
        rid_p = f"period_copy_{per}"
        if rid_p not in seen:
            seen.add(rid_p)
            cands.append(Rule(
                rule_id=rid_p, kind="period_copy",
                spec={"type": "period_copy", "period": per, "shift": 0},
                description=f"THEMATIC ECHO period={per}", polarity=1, birth_cycle=cycle,
                lifecycle_op="music_hierarchy",
            ))
        rid_m = f"motif_copy_{per}"
        if rid_m not in seen:
            seen.add(rid_m)
            cands.append(Rule(
                rule_id=rid_m, kind="motif_copy",
                spec={"type": "motif_copy", "period": per},
                description=f"LEVEL-2 MOTIF_COPY return period={per}", polarity=1, birth_cycle=cycle,
                lifecycle_op="music_hierarchy",
            ))
    for mr in (2, 3):
        rid_r = f"run_cap_{mr}"
        if rid_r not in seen:
            seen.add(rid_r)
            cands.append(Rule(
                rule_id=rid_r, kind="run_cap",
                spec={"type": "run_cap", "min_run": mr},
                description=f"RUN_REGULATION min_run={mr}", polarity=-1, birth_cycle=cycle,
                lifecycle_op="music_hierarchy",
            ))

    # 3. Signed higher-order 3-grams (contrastive Real vs Gen)
    c_r, c_g = Counter(), Counter()
    for s in real_seqs:
        for t in range(2, len(s)):
            c_r[(int(s[t - 2]), int(s[t - 1]), int(s[t]))] += 1
    for s in gen_seqs:
        for t in range(2, len(s)):
            c_g[(int(s[t - 2]), int(s[t - 1]), int(s[t]))] += 1
    scale = float(len(real_seqs)) / float(max(1, len(gen_seqs)))
    scored_ng = []
    for key in set(c_r.keys()) | set(c_g.keys()):
        o = float(c_r.get(key, 0))
        e = float(c_g.get(key, 0)) * scale
        z = (o - e) / math.sqrt(e + 0.25 * o + 4.0)
        if abs(z) > 2.0 and max(o, e) >= 12:
            scored_ng.append((abs(z), 1 if z > 0 else -1, key))
    scored_ng.sort(reverse=True)
    for _az, pol, (a, b, c) in scored_ng[:16]:
        rid = f"ng3_{a}_{b}_{c}_{'p' if pol > 0 else 'n'}"
        if rid not in seen:
            seen.add(rid)
            cands.append(Rule(
                rule_id=rid, kind="ngram3",
                spec={"type": "ngram", "ctx": (a, b), "nxt": c},
                description=f"3GRAM [{MUSIC_VOCAB_NAMES[a]}->{MUSIC_VOCAB_NAMES[b]}]=>{MUSIC_VOCAB_NAMES[c]} ({'+' if pol > 0 else '-'})",
                polarity=pol, birth_cycle=cycle, lifecycle_op="sequence_contrast",
            ))

    return cands


def run_music_autoseed_extractor(
    bigram: MarkovCeilingModel,
    train_seqs: Sequence[np.ndarray],
    val_seqs: Sequence[np.ndarray],
    *,
    gate_mode: str = "kraft",  # "kraft" (Problem 1 Telescoping Guard) | "legacy_fixed" | "oneshot"
    max_cycles: int = 5,
    max_adds_per_cycle: int = 4,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, Any]:
    """Iterative `autoseed_graph` + Level-2 music grammar extraction comparing:
      - `oneshot`      : 1-round `autoseed_graph` extraction without adversarial ping-pong
      - `legacy_fixed` : fixed 0.5-bit validation margin (prone to null overfitting!)
      - `kraft`        : Problem-1 Anytime Telescoping Kraft Guard `s_t = log2(2*M_t / (alpha * w_t))`
                         + BIC parameter bits + downward compression!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    L = len(train_seqs[0])
    V = bigram.V
    N_tr_tok = len(train_seqs) * L
    N_va_tok = len(val_seqs) * L
    param_bits_per_rule = 0.5 * math.log2(max(N_tr_tok, 2)) + 6.0  # weight + rule description bits

    rules: List[Rule] = []
    theta = np.zeros(0, dtype=np.float64)
    val_base_logits = compute_crystal_logits(bigram, None, val_seqs)
    cur_val_bits = float(logits_to_token_bits(val_base_logits, val_seqs).sum())
    n_cycles = 1 if gate_mode == "oneshot" else max_cycles
    round_step = 0
    history = []

    for cyc in range(1, n_cycles + 1):
        # Sample current model for contrastive `autoseed_graph` residual mining
        gen_seqs = sample_from_bigram_plus_rules(bigram, rules, theta, n=min(len(train_seqs), 240), L=L, rng=rng)
        existing_ids = {r.rule_id for r in rules}
        cands = propose_higher_order_candidates(train_seqs, gen_seqs, existing_ids, cycle=cyc, use_autoseed_graph=True)
        if not cands:
            break

        # Fast exact Rao-score screening on TRAIN to rank top-12 candidates before exact L-BFGS-B validation!
        # Current model probs on train
        cur_mod = CrystalRulePack(rules, theta)
        tr_logits = compute_crystal_logits(bigram, cur_mod, train_seqs)
        m_tr = tr_logits.max(axis=-1, keepdims=True)
        ex_tr = np.exp(tr_logits - m_tr)
        tr_probs = ex_tr / ex_tr.sum(axis=-1, keepdims=True)
        Y_tr = np.stack(train_seqs, axis=0)
        idx_n = np.arange(len(train_seqs))[:, None]
        idx_l = np.arange(L)[None, :]

        scored_cands = []
        for r in cands:
            obs, exp = 0.0, 0.0
            for i, s in enumerate(train_seqs):
                d = _eval_rule_delta_on_seq(r.spec, s, V)
                obs += float(d[idx_l[0], Y_tr[i]].sum())
                exp += float((d * tr_probs[i]).sum())
            rao = ((obs - exp) ** 2) / max(exp + 1.0, 1.0)
            scored_cands.append((rao, r))
        scored_cands.sort(key=lambda x: x[0], reverse=True)
        M_t = max(len(cands), 1)
        top_cands = [r for _, r in scored_cands[:12]]

        accepted_this_cycle = 0
        for r in top_cands:
            if accepted_this_cycle >= max_adds_per_cycle:
                break
            round_step += 1
            trial_rules = rules + [r]
            trial_theta, _ = fit_bigram_plus_rules(bigram, trial_rules, train_seqs)
            trial_mod = CrystalRulePack(trial_rules, trial_theta)
            trial_va_logits = compute_crystal_logits(bigram, trial_mod, val_seqs)
            trial_val_bits = float(logits_to_token_bits(trial_va_logits, val_seqs).sum())
            gain_bits = cur_val_bits - trial_val_bits

            if gate_mode == "oneshot":
                # Standard unguarded MDL check (no anytime Kraft surcharge)
                req_bits = 1.0
            elif gate_mode == "legacy_fixed":
                # Legacy ASE fixed selection margin (0.5 bits, no Kraft multiplicity correction!)
                req_bits = 0.5
            else:
                # Problem 1 Exact Anytime Telescoping Kraft Guard + scaled param penalty
                s_kraft = kraft_selection_bits(M_t, round_step, alpha=alpha)
                req_bits = s_kraft + 0.5 * math.log2(max(N_va_tok, 2)) * 0.25 + 1.0

            if gain_bits > req_bits:
                rules = trial_rules
                theta = trial_theta
                cur_val_bits = trial_val_bits
                accepted_this_cycle += 1

        history.append({
            "cycle": cyc,
            "n_cands": len(cands),
            "accepted": accepted_this_cycle,
            "total_rules": len(rules),
            "val_bits_per_event": round(cur_val_bits / float(N_va_tok), 4),
        })
        if accepted_this_cycle == 0:
            break

    # Downward contraction (prune any rule whose removal improves val MDL)
    if gate_mode == "kraft" and len(rules) > 1:
        improved = True
        while improved and len(rules) > 1:
            improved = False
            for idx in range(len(rules)):
                sub_rules = rules[:idx] + rules[idx + 1 :]
                sub_theta, _ = fit_bigram_plus_rules(bigram, sub_rules, train_seqs)
                sub_mod = CrystalRulePack(sub_rules, sub_theta)
                sub_va_bits = float(logits_to_token_bits(compute_crystal_logits(bigram, sub_mod, val_seqs), val_seqs).sum())
                if sub_va_bits <= cur_val_bits + 0.25:
                    rules = sub_rules
                    theta = sub_theta
                    cur_val_bits = sub_va_bits
                    improved = True
                    break

    final_mod = CrystalRulePack(rules, theta)
    return {
        "gate_mode": gate_mode,
        "rules": rules,
        "theta": theta,
        "model": final_mod,
        "n_rules": len(rules),
        "n_neg_rules": sum(1 for r in rules if r.polarity < 0 or float(theta[i]) < 0 for i, r in enumerate(rules)) if False else int(sum(1 for t in theta if t < 0)),
        "model_bits": round(bigram.k_eff() * 4.0 + len(rules) * param_bits_per_rule, 1),
        "k_eff": int(bigram.k_eff() + len(rules)),
        "val_bpe": round(cur_val_bits / float(N_va_tok), 4),
        "history": history,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rule_summaries": [
            {"id": r.rule_id, "kind": r.kind, "theta": round(float(th), 3), "desc": r.description}
            for r, th in zip(rules, theta)
        ],
    }


# ---------------------------------------------------------------------------
# 5. Online Causal ITSA with Problem-2 Fluid-vs-Crystal Switch on Held-Out Movements!
# ---------------------------------------------------------------------------
def eval_online_itsa_movements(
    bigram: MarkovCeilingModel,
    crystal_mod: CausalRuleGenerativeModel,
    movement_streams: List[np.ndarray],  # list of continuous 1D token arrays (one per unseen movement)
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Strictly causal per-movement deployment ITSA comparing:
      - Frozen Crystal (default 0-bit null hypothesis)
      - Sparse Crystal Recalibration (online Dirichlet/MAP reweighting of unigram + active Crystal rules)
      - Dense Fluid Transition Shift (online Dirichlet-shrunk bigram transition matrix adapted to
        the current movement's tempo/texture/harmonic regime!)
    Uses Problem-1 Kraft guard + Problem-2 exact MDL switch so stationary null movements keep
    Frozen Crystal (~0% false switch!) while real unseen movements unlock Fluid/Crystal adaptation!
    """
    V = bigram.V
    log_p0 = np.log(np.clip(bigram.p0, 1e-9, 1.0))
    log_p1 = np.log(np.clip(bigram.p1, 1e-9, 1.0))

    frozen_bits_all = []
    itsa_bits_all = []
    mode_counts = {"frozen": 0, "crystal_recal": 0, "fluid_shift": 0}
    n_movements_adapted = 0

    for seq in movement_streams:
        L = len(seq)
        if L < 40:
            continue
        # Precompute exact frozen Crystal logits for this full movement causally
        lg_frozen = np.zeros((L, V), dtype=np.float64)
        lg_frozen[0] = log_p0
        lg_frozen[1:] = log_p1[seq[:-1]]
        for r, th in zip(crystal_mod.rules, crystal_mod.theta):
            if abs(float(th)) > 1e-8:
                lg_frozen += float(th) * _eval_rule_delta_on_seq(r.spec, seq, V)

        # Normalize frozen probs
        m_f = lg_frozen.max(axis=-1, keepdims=True)
        p_frozen = np.exp(lg_frozen - m_f)
        p_frozen /= p_frozen.sum(axis=-1, keepdims=True)

        # Strictly causal online state:
        #   - Crystal recalibration: unigram count shift (15 params, prior strength kappa_c = 24)
        #   - Fluid shift: dense bigram transition adaptation (240 params, prior strength kappa_f = 12)
        uni_cnt = np.zeros(V, dtype=np.float64)
        bi_cnt = np.zeros((V, V), dtype=np.float64)
        cum_bits_frozen = 0.0
        cum_bits_crys = 0.0
        cum_bits_fluid = 0.0
        active_mode = "frozen"
        round_idx = 0

        for t in range(L):
            tok = int(seq[t])
            pf = p_frozen[t]

            # Predictive distribution of Sparse Crystal Recal (Dirichlet-shrunk token-prior shift on Crystal)
            kappa_c = 24.0
            n_seen = float(t)
            w_c = n_seen / (n_seen + kappa_c)
            emp_uni = (uni_cnt + 0.5) / (n_seen + 0.5 * V)
            # Tilt frozen Crystal by empirical-to-corpus unigram ratio (strictly causal!)
            ratio_c = np.clip(emp_uni / np.clip(bigram.p0, 1e-6, 1.0), 0.25, 4.0)
            pc = pf * ((1.0 - w_c) + w_c * ratio_c)
            pc = np.clip(pc, 1e-12, 1.0)
            pc /= pc.sum()

            # Predictive distribution of Dense Fluid Transition Shift (shrunk online bigram + Crystal residual!)
            if t == 0:
                p_fl = pf
            else:
                prev = int(seq[t - 1])
                row_n = float(bi_cnt[prev].sum())
                kappa_f = 8.0
                emp_row = (bi_cnt[prev] + kappa_f * bigram.p1[prev]) / (row_n + kappa_f)
                # Combine Fluid local transition shift with higher-order Crystal delta!
                delta_crys = lg_frozen[t] - log_p1[prev]
                lg_fl = np.log(np.clip(emp_row, 1e-9, 1.0)) + delta_crys
                lg_fl -= lg_fl.max()
                p_fl = np.exp(lg_fl)
                p_fl /= p_fl.sum()

            # Strictly causal prediction BEFORE observing seq[t]!
            if active_mode == "frozen":
                p_use = pf
            elif active_mode == "crystal_recal":
                p_use = pc
            else:
                p_use = p_fl

            b_f = -math.log2(max(float(pf[tok]), 1e-12))
            b_c = -math.log2(max(float(pc[tok]), 1e-12))
            b_fl = -math.log2(max(float(p_fl[tok]), 1e-12))
            b_use = -math.log2(max(float(p_use[tok]), 1e-12))

            frozen_bits_all.append(b_f)
            itsa_bits_all.append(b_use)
            cum_bits_frozen += b_f
            cum_bits_crys += b_c
            cum_bits_fluid += b_fl

            # Update causal sufficient statistics AFTER observing seq[t]
            uni_cnt[tok] += 1.0
            if t > 0:
                bi_cnt[int(seq[t - 1]), tok] += 1.0

            # Every 24 events, run Problem 1 + Problem 2 Kraft-guarded mode switch!
            if (t + 1) >= 32 and (t + 1) % 24 == 0:
                round_idx += 1
                s_k = kraft_selection_bits(2, round_idx, alpha=alpha)
                gain_c = cum_bits_frozen - cum_bits_crys
                gain_fl = cum_bits_frozen - cum_bits_fluid
                # Problem-2 exact MDL switch: Fluid pays switch overhead b_sw=2.0 + Kraft;
                # note that prequential online coding ALREADY pays exact sequential parameter complexity!
                req_c = 1.5 + s_k
                req_fl = 2.0 + s_k
                best_m = "frozen"
                best_net = 0.0
                if gain_c - req_c > best_net:
                    best_net = gain_c - req_c
                    best_m = "crystal_recal"
                if gain_fl - req_fl > best_net:
                    best_net = gain_fl - req_fl
                    best_m = "fluid_shift"
                active_mode = best_m

        mode_counts[active_mode] += 1
        if active_mode != "frozen":
            n_movements_adapted += 1

    fb = np.array(frozen_bits_all)
    ib = np.array(itsa_bits_all)
    return {
        "n_movements": int(sum(mode_counts.values())),
        "n_tokens": int(len(fb)),
        "frozen_bpe": round(float(fb.mean()), 4),
        "itsa_bpe": round(float(ib.mean()), 4),
        "delta_bpe": round(float(ib.mean() - fb.mean()), 4),
        "frozen_cat_gt5": round(float((fb > 5.0).mean()), 4),
        "itsa_cat_gt5": round(float((ib > 5.0).mean()), 4),
        "frozen_q99": round(float(np.quantile(fb, 0.99)), 4),
        "itsa_q99": round(float(np.quantile(ib, 0.99)), 4),
        "adapt_rate": round(float(n_movements_adapted) / max(1, sum(mode_counts.values())), 4),
        "mode_counts": mode_counts,
    }


def compute_music_f45(tok_bits: np.ndarray, bigram_tok_bits: np.ndarray) -> Dict[str, float]:
    flat = tok_bits.reshape(-1)
    bi_flat = bigram_tok_bits.reshape(-1)
    rare_mask = bi_flat > 4.0  # rare / surprising musical transitions where local Bigram fails!
    return {
        "bpe": round(float(flat.mean()), 4),
        "bits_per_phrase": round(float(tok_bits.sum(axis=1).mean()), 3),
        "gain_vs_bigram_bpe": round(float(bi_flat.mean() - flat.mean()), 4),
        "rare_stratum_bpe": round(float(flat[rare_mask].mean()), 4) if rare_mask.any() else 0.0,
        "cat_surprise_gt5": round(float((flat > 5.0).mean()), 4),
        "q99_bits": round(float(np.quantile(flat, 0.99)), 4),
    }


def collect_test_movement_streams(composer: str, test_quartets: List[str]) -> List[np.ndarray]:
    """Reconstruct full continuous token streams for held-out test movements (zero leakage!)."""
    import glob as _glob
    sub = "humdrum-mozart-quartets" if composer == "Mozart" else "humdrum-haydn-quartets"
    kdir = os.path.join(MUSIC_ROOT, sub, "kern")
    tq_set = set(test_quartets)
    streams: List[np.ndarray] = []
    for p in sorted(_glob.glob(os.path.join(kdir, "*.krn"))):
        mv = parse_quartet_kern_file(p, composer, phrase_len=PHRASE_LEN, stride=PHRASE_LEN)
        if mv is None or mv.quartet_id not in tq_set:
            continue
        # Concatenate non-overlapping 32-step phrases from this movement into continuous stream
        if len(mv.phrases) >= 2:
            streams.append(np.concatenate(mv.phrases, axis=0))
    return streams


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Music-AutoseedGraph] Device: {device} | {verify_autoseed_graph_available()}", flush=True)

    corpus = load_mozart_haydn_quartets_grouped(MUSIC_ROOT, max_phrases_per_movement=14, seed=42)
    results: Dict[str, Any] = {
        "benchmark": "Music_AutoseedGraph_Mozart_Haydn_PD",
        "autoseed_graph_info": verify_autoseed_graph_available(),
        "composers": {},
    }

    trained_kraft_models: Dict[str, Tuple[MarkovCeilingModel, CausalRuleGenerativeModel]] = {}

    for comp in ("Mozart", "Haydn"):
        sp = corpus[comp]
        tr, va, te = sp["train"], sp["val"], sp["test"]
        print(
            f"\n=== [{comp}] Quartets tr/va/te={len(sp['train_quartets'])}/{len(sp['val_quartets'])}/{len(sp['test_quartets'])} "
            f"| Phrases tr/va/te={len(tr)}/{len(va)}/{len(te)} ===",
            flush=True,
        )

        # 1. Unigram & Exact Order-1 Bigram Ceiling (local additive Markov baseline)
        m0 = MarkovCeilingModel(order=0).fit(tr)
        m1 = MarkovCeilingModel(order=1).fit(tr)
        bi_te_bits = m1.token_log_probs_bits(te)
        u0_te_bits = m0.token_log_probs_bits(te)

        comp_res: Dict[str, Any] = {
            "n_train_phrases": len(tr),
            "n_val_phrases": len(va),
            "n_test_phrases": len(te),
            "n_test_quartets": len(sp["test_quartets"]),
            "models": {
                "Unigram_Order0": {**compute_music_f45(u0_te_bits, bi_te_bits), "k_eff": m0.k_eff(), "n_rules": 0},
                "Bigram_Order1_Ceiling": {**compute_music_f45(bi_te_bits, bi_te_bits), "k_eff": m1.k_eff(), "n_rules": 0},
            },
        }
        print(
            f"  [Bigram_Order1_Ceiling] bpe={comp_res['models']['Bigram_Order1_Ceiling']['bpe']:.4f} "
            f"| rare_bpe={comp_res['models']['Bigram_Order1_Ceiling']['rare_stratum_bpe']:.3f} "
            f"| cat>5b={100*comp_res['models']['Bigram_Order1_Ceiling']['cat_surprise_gt5']:.2f}%",
            flush=True,
        )

        # 2. Standalone GPU Causal Neural GRU LM (dense neural benchmark)
        gru_full, gru_time = train_causal_gru(tr, va, hidden=64, n_layers=2, weight_decay=5e-3, epochs=35, seed=42, device=device)
        gru_te_bits = eval_gru_token_bits(gru_full, te, device=device)
        gru_params = int(sum(p.numel() for p in gru_full.parameters()))
        comp_res["models"]["Causal_Neural_GRU_LM"] = {
            **compute_music_f45(gru_te_bits, bi_te_bits),
            "k_eff": gru_params, "n_rules": 0, "elapsed_s": gru_time,
        }
        print(
            f"  [Causal_Neural_GRU_LM] params={gru_params} | bpe={comp_res['models']['Causal_Neural_GRU_LM']['bpe']:.4f} "
            f"| gain_vs_bi=+{comp_res['models']['Causal_Neural_GRU_LM']['gain_vs_bigram_bpe']:.4f} ({gru_time:.1f}s)",
            flush=True,
        )

        # 3. `autoseed_graph` Crystal Extraction Ladder: OneShot vs Legacy FixedGate vs Problem-1 Kraft Guard!
        for label, gmode in [
            ("Autoseed_OneShot_Graph", "oneshot"),
            ("Legacy_FixedGate_ASE", "legacy_fixed"),
            ("Kraft_Autoseed_Crystal", "kraft"),
        ]:
            ext = run_music_autoseed_extractor(m1, tr, va, gate_mode=gmode, max_cycles=5, max_adds_per_cycle=4, alpha=0.05, seed=42)
            te_lg = compute_crystal_logits(m1, ext["model"], te)
            te_bits = logits_to_token_bits(te_lg, te)
            comp_res["models"][label] = {
                **compute_music_f45(te_bits, bi_te_bits),
                "n_rules": ext["n_rules"],
                "n_neg_rules": ext["n_neg_rules"],
                "k_eff": ext["k_eff"],
                "model_bits": ext["model_bits"],
                "elapsed_s": ext["elapsed_s"],
                "top_rules": ext["rule_summaries"][:10],
            }
            print(
                f"  [{label}] rules={ext['n_rules']} (neg={ext['n_neg_rules']}) | bpe={comp_res['models'][label]['bpe']:.4f} "
                f"| gain_vs_bi=+{comp_res['models'][label]['gain_vs_bigram_bpe']:.4f} "
                f"| rare={comp_res['models'][label]['rare_stratum_bpe']:.3f} ({ext['elapsed_s']:.1f}s)",
                flush=True,
            )
            if label == "Kraft_Autoseed_Crystal":
                kraft_ext = ext
                trained_kraft_models[comp] = (m1, ext["model"])

        # 4. Problem-2 Static Fluid-vs-Crystal MDL Switch on top of `Kraft_Autoseed_Crystal`!
        tr_crys_lg = compute_crystal_logits(m1, kraft_ext["model"], tr)
        va_crys_lg = compute_crystal_logits(m1, kraft_ext["model"], va)
        te_crys_lg = compute_crystal_logits(m1, kraft_ext["model"], te)
        va_crys_total_bits = float(logits_to_token_bits(va_crys_lg, va).sum())

        fl_gru, fl_time = train_causal_gru(
            tr, va, base_logits_tr=tr_crys_lg, base_logits_va=va_crys_lg,
            hidden=28, n_layers=1, weight_decay=2e-2, epochs=28, seed=77, device=device,
        )
        va_fl_total_bits = float(eval_gru_token_bits(fl_gru, va, device=device, base_logits=va_crys_lg).sum())
        fl_gain_bits = va_crys_total_bits - va_fl_total_bits
        # Effective shrunk param count of compact 1-layer residual GRU (thresholded > 2% max)
        with torch.no_grad():
            fl_keff = int(sum(int((p.abs() > 0.05 * p.abs().max()).sum().item()) for p in fl_gru.parameters()))
        N_tr_tok = len(tr) * PHRASE_LEN
        N_va_tok = len(va) * PHRASE_LEN
        req_fl_bits = 2.0 + kraft_selection_bits(2, 6, alpha=0.05) + 0.25 * fl_keff * (float(N_va_tok) / float(N_tr_tok))
        fl_unlocked = bool(fl_gain_bits > req_fl_bits)

        te_fl_bits = (
            eval_gru_token_bits(fl_gru, te, device=device, base_logits=te_crys_lg)
            if fl_unlocked else logits_to_token_bits(te_crys_lg, te)
        )
        comp_res["models"]["Kraft_Crystal_Plus_FluidLM"] = {
            **compute_music_f45(te_fl_bits, bi_te_bits),
            "fluid_unlocked": fl_unlocked,
            "fluid_gain_bits": round(fl_gain_bits, 2),
            "req_fluid_bits": round(req_fl_bits, 2),
            "k_eff": int(kraft_ext["k_eff"] + (fl_keff if fl_unlocked else 0)),
            "n_rules": kraft_ext["n_rules"],
            "elapsed_s": fl_time,
        }
        print(
            f"  [Kraft_Crystal_Plus_FluidLM] fl={fl_unlocked} (gain={fl_gain_bits:.1f}b vs req={req_fl_bits:.1f}b) "
            f"| bpe={comp_res['models']['Kraft_Crystal_Plus_FluidLM']['bpe']:.4f} "
            f"| gain_vs_bi=+{comp_res['models']['Kraft_Crystal_Plus_FluidLM']['gain_vs_bigram_bpe']:.4f}",
            flush=True,
        )

        # 5. Strictly Causal Per-Movement Deployment ITSA (Real Held-Out Movements vs Stationary Null Movements!)
        test_streams = collect_test_movement_streams(comp, sp["test_quartets"])
        itsa_real = eval_online_itsa_movements(m1, kraft_ext["model"], test_streams, alpha=0.05)

        # Stationary Null Movements: 50 synthetic movements of length 256 sampled from the frozen Crystal model!
        rng_null = np.random.default_rng(909 if comp == "Mozart" else 910)
        null_streams = [
            np.concatenate(sample_from_bigram_plus_rules(m1, kraft_ext["rules"], kraft_ext["theta"], n=8, L=PHRASE_LEN, rng=rng_null))
            for _ in range(50)
        ]
        itsa_null = eval_online_itsa_movements(m1, kraft_ext["model"], null_streams, alpha=0.05)
        comp_res["itsa_deployment"] = {"real_test_movements": itsa_real, "stationary_null_movements": itsa_null}
        print(
            f"  [ITSA:{comp}] Real ({itsa_real['n_movements']} movs) bpe {itsa_real['frozen_bpe']:.4f}->{itsa_real['itsa_bpe']:.4f} "
            f"(modes={itsa_real['mode_counts']}) | Null (50 movs) adapt_rate={100*itsa_null['adapt_rate']:.1f}% "
            f"delta={itsa_null['delta_bpe']:+.4f}b",
            flush=True,
        )
        results["composers"][comp] = comp_res

    # 6. Cross-Composer Identity Test (Mozart vs Haydn LLR on Untouched Held-Out Test Phrases!)
    m_bi, m_crys = trained_kraft_models["Mozart"]
    h_bi, h_crys = trained_kraft_models["Haydn"]
    moz_te = corpus["Mozart"]["test"]
    hay_te = corpus["Haydn"]["test"]
    all_te = list(moz_te) + list(hay_te)
    y_comp = np.array([1] * len(moz_te) + [0] * len(hay_te))
    # Bigram-only LLR vs Kraft-Crystal LLR
    bi_llr = m_bi.token_log_probs_bits(all_te).sum(axis=1) * (-1.0) - h_bi.token_log_probs_bits(all_te).sum(axis=1) * (-1.0)
    crys_llr = (
        logits_to_token_bits(compute_crystal_logits(h_bi, h_crys, all_te), all_te).sum(axis=1)
        - logits_to_token_bits(compute_crystal_logits(m_bi, m_crys, all_te), all_te).sum(axis=1)
    )
    results["composer_attribution_test"] = {
        "bigram_only_auroc": round(float(roc_auc_score(y_comp, bi_llr)), 4),
        "kraft_crystal_auroc": round(float(roc_auc_score(y_comp, crys_llr)), 4),
        "n_mozart_test": len(moz_te),
        "n_haydn_test": len(hay_te),
    }
    print(
        f"\n[Composer Attribution (Mozart vs Haydn held-out test)] Bigram AUROC={results['composer_attribution_test']['bigram_only_auroc']:.4f} "
        f"| Kraft_Autoseed_Crystal AUROC={results['composer_attribution_test']['kraft_crystal_auroc']:.4f}",
        flush=True,
    )

    # 7. Training Stationary-Markov Null Control (10 Null Corpora: Legacy FixedGate FWER vs Kraft Guard FWER!)
    print("\n=== Training Stationary-Markov Null Control (10 independent Bigram-only corpora) ===", flush=True)
    m_ref = trained_kraft_models["Mozart"][0]
    null_fwer = {"legacy_fixed_fp_runs": 0, "kraft_fp_runs": 0, "legacy_total_fp_rules": 0, "kraft_total_fp_rules": 0, "n_trials": 10}
    for trial in range(10):
        rng_t = np.random.default_rng(5000 + trial)
        n_tr_s = m_ref.sample(450, PHRASE_LEN, rng_t)
        n_va_s = m_ref.sample(220, PHRASE_LEN, rng_t)
        m_null_bi = MarkovCeilingModel(order=1).fit(n_tr_s)
        ex_leg = run_music_autoseed_extractor(m_null_bi, n_tr_s, n_va_s, gate_mode="legacy_fixed", max_cycles=3, max_adds_per_cycle=3, seed=5000 + trial)
        ex_krf = run_music_autoseed_extractor(m_null_bi, n_tr_s, n_va_s, gate_mode="kraft", max_cycles=3, max_adds_per_cycle=3, alpha=0.05, seed=5000 + trial)
        if ex_leg["n_rules"] > 0:
            null_fwer["legacy_fixed_fp_runs"] += 1
            null_fwer["legacy_total_fp_rules"] += ex_leg["n_rules"]
        if ex_krf["n_rules"] > 0:
            null_fwer["kraft_fp_runs"] += 1
            null_fwer["kraft_total_fp_rules"] += ex_krf["n_rules"]
    null_fwer["legacy_fwer"] = round(null_fwer["legacy_fixed_fp_runs"] / 10.0, 4)
    null_fwer["kraft_fwer"] = round(null_fwer["kraft_fp_runs"] / 10.0, 4)
    results["training_stationary_null_fwer"] = null_fwer
    print(
        f"  [Training Null FWER (10 trials)] Legacy_FixedGate FWER={100*null_fwer['legacy_fwer']:.0f}% "
        f"(total FP rules={null_fwer['legacy_total_fp_rules']}) | Kraft_Autoseed_Crystal FWER={100*null_fwer['kraft_fwer']:.0f}% "
        f"(total FP rules={null_fwer['kraft_total_fp_rules']})",
        flush=True,
    )

    out_json = OUT_DIR / "music_autoseed_kraft_fluid_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[Music-AutoseedGraph] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
