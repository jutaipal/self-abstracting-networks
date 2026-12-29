"""Visionary OOD Proposer Tier (`tier="visionary_ood"`) for `adversarial_self_abstractor`.

Plugs directly into `adversarial_self_abstractor/proposer_router.py` as a first-class,
MDL-gated discovery tier alongside `simple`, `fqw_jth`, `hierarchical_fqw`, `minloop_san`,
and `eki`.

Mechanism:
  1. Mines discrete/quantized sequence motifs strictly from `X_tr` via real
     `autoseed_graph.kmer_nd.local_maxima` (zero prior motif knowledge!).
  2. Identifies **PMI-negative / depleted combinatorial pairs** (forbidden holes where
     two discovered motifs rarely co-occur in training) AND **orthogonal residual motifs**
     that `fqw_jth` missed because their training frequency was tiny (< 2%).
  3. Fits a compact, interpretable, differentiable `VisionaryPMIBilinearModule` on the
     CURRENT residual `y_tr - composed(X_tr)` using **inverse-rarity weighting** blended
     with ASA's continuous AI-advantage weights, so rare epistatic rules survive L2 shrinkage!
  4. Returns the best candidate to `proposer_router.py`'s exact shared reversible validation
     MDL gate (zero-discovery safe: rejected cleanly whenever unsupported on validation!).
  5. Also exports `propose_visionary_ood_probes(...)` so `adversarial_self_abstractor` can
     actively propose out-of-corpus PMI-negative & confounder-breaking probe sequences!
"""
from __future__ import annotations

import math
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/agy/.gemini/antigravity-cli/scratch/autoseed_graph")
from autoseed_graph import kmer_nd


def _extract_kmer_motifs_from_onehot(X_tr: torch.Tensor, k: int = 6, max_motifs: int = 10) -> list[np.ndarray]:
    """Blindly discover enriched k-bp local-maximum motifs from one-hot tensor X_tr (N, C, L)."""
    arr = X_tr.detach().cpu().numpy()  # (N, C, L)
    N, C, L = arr.shape
    if L < k or C < 2:
        return []
    ints = np.argmax(arr, axis=1).astype(np.uint8)  # (N, L)
    counts = kmer_nd.count_patches([ints[i] for i in range(N)], shape=(k,))
    total_w = N * (L - k + 1)
    exp = total_w / float(C ** k)
    scores = {}
    for key, c in counts.items():
        if c >= max(6, int(0.008 * N)):
            z = (c - exp) / math.sqrt(exp + 1.0)
            if z >= 3.0:
                scores[key] = float(z)
    if not scores:
        return []
    maxima = kmer_nd.local_maxima(scores, shape=(k,), min_score=3.0)
    return [p.astype(np.uint8) for p, _ in maxima[:max_motifs]]


def _motif_indicators(ints: np.ndarray, motifs: list[np.ndarray]) -> np.ndarray:
    N, L = ints.shape
    K = len(motifs)
    M = np.zeros((N, K), dtype=np.float32)
    for j, m in enumerate(motifs):
        W = len(m)
        hits = np.zeros(N, dtype=bool)
        for pos in range(L - W + 1):
            hits |= np.all(ints[:, pos:pos + W] == m[None, :], axis=1)
        M[:, j] = hits.astype(np.float32)
    return M


class VisionaryPMIBilinearModule(nn.Module):
    """Compact interpretable neural-algebraic module for ONE visionary PMI-negative
    combinatorial interaction (or orthogonal decoupled motif) discovered by Signed Autoseed.

    Uses fixed/softly-anchored one-hot motif kernels (low MDL parameter count: only the
    2-to-4 scalar interaction weights + soft threshold!) pooled via sharp logsumexp so it
    stays 100% differentiable inside `ComposedAbstractionModel`.
    """

    def __init__(self, C: int, motif_a: np.ndarray, motif_b: np.ndarray | None = None):
        super().__init__()
        def _to_kernel(m: np.ndarray) -> torch.Tensor:
            W = len(m)
            ker = torch.zeros((1, C, W), dtype=torch.float32)
            for pos, sym in enumerate(m):
                ker[0, int(sym), pos] = 1.0
            # Center & scale so exact match scores +W, 1-mismatch scores +(W-1.33)
            ker = ker - (1.0 / float(C))
            return ker

        self.register_buffer("ker_a", _to_kernel(motif_a))
        self.W_a = len(motif_a)
        self.has_b = motif_b is not None
        if motif_b is not None:
            self.register_buffer("ker_b", _to_kernel(motif_b))
            self.W_b = len(motif_b)
        else:
            self.register_buffer("ker_b", torch.zeros((1, C, 1), dtype=torch.float32))
            self.W_b = 1

        # Compact learnable scalar weights (only 2-4 effective parameters!)
        self.w_inter = nn.Parameter(torch.tensor([0.5], dtype=torch.float32))
        self.w_a = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
        self.w_b = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor([0.0], dtype=torch.float32))

    def _detect(self, X: torch.Tensor, ker: torch.Tensor, W: int) -> torch.Tensor:
        # Exact match gives score = W * (1 - 1/C); 1 mismatch drops by 1.0
        s = F.conv1d(X, ker).squeeze(1)  # (N, L - W + 1)
        m_max = s.max(dim=-1).values
        C = float(ker.shape[1])
        thresh = W * (1.0 - 1.0 / C) - 0.55
        return torch.sigmoid(10.0 * (m_max - thresh))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        a = self._detect(X, self.ker_a, self.W_a)
        if self.has_b:
            b = self._detect(X, self.ker_b, self.W_b)
            return self.w_inter * (a * b) + self.w_a * a + self.w_b * b + self.bias
        return self.w_inter * a + self.bias


def run_visionary_ood_round(
    composed: nn.Module,
    blackbox_fn,
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_va: torch.Tensor,
    y_va: torch.Tensor,
    weights_tr: torch.Tensor | None = None,
    local_w: int = 6,
    seed: int = 0,
) -> dict | None:
    """ASA Proposer Tier `visionary_ood`:
      - Mines Autoseed motifs from X_tr
      - Ranks PMI-negative / depleted combinatorial pairs (forbidden holes!) AND
        orthogonal singletons against the CURRENT residual `y_tr - composed(X_tr)`
      - Fits top candidates with inverse-frequency rarity weighting so rare (<2%)
        epistatic interactions are cleanly recovered
      - Returns the validation-best candidate to ASA's shared reversible MDL gate.
    """
    dev = X_tr.device
    N_tr, C, L = X_tr.shape
    k_use = min(max(4, int(local_w)), 6)

    with torch.no_grad():
        res_tr = (y_tr - composed(X_tr)).detach().cpu().numpy().astype(np.float64)
        res_va = (y_va - composed(X_va)).detach().cpu().numpy().astype(np.float64)

    motifs = _extract_kmer_motifs_from_onehot(X_tr, k=k_use, max_motifs=10)
    if not motifs:
        return None

    ints_tr = np.argmax(X_tr.detach().cpu().numpy(), axis=1).astype(np.uint8)
    M_tr = _motif_indicators(ints_tr, motifs)
    K = len(motifs)
    w_base = (
        np.ones(N_tr, dtype=np.float64)
        if weights_tr is None
        else weights_tr.detach().cpu().numpy().astype(np.float64)
    )

    # Rank candidate PMI-negative pairs + decoupled singletons by RARITY-WEIGHTED residual score!
    cand_specs = []
    for a in range(K):
        pa = float(M_tr[:, a].mean())
        if pa < 0.02:
            continue
        # Singleton orthogonal residual check (catches de-confounded M1 masked by M0!)
        act_a = M_tr[:, a] > 0.5
        if act_a.sum() >= 4 and (~act_a).sum() >= 4:
            diff_a = abs(float(res_tr[act_a].mean() - res_tr[~act_a].mean()))
            score_a = diff_a * math.sqrt(min(int(act_a.sum()), 40))
            cand_specs.append((score_a, "singleton", a, None, 0.0))

        for b in range(a + 1, K):
            pb = float(M_tr[:, b].mean())
            if pb < 0.02:
                continue
            ab = (M_tr[:, a] > 0.5) & (M_tr[:, b] > 0.5)
            cnt_ab = int(ab.sum())
            if cnt_ab < 3:
                continue
            pab = cnt_ab / float(N_tr)
            pmi = math.log2((pab + 1e-5) / (pa * pb + 1e-5))
            # Visionary residual contrast: compare residual inside (a & b) vs outside!
            diff_ab = abs(float(res_tr[ab].mean() - res_tr[~ab].mean()))
            # Rarity bonus for PMI-negative / depleted holes so rare epistasis rises to the top!
            pmi_bonus = 1.0 + max(0.0, -pmi) * 0.65
            score_ab = diff_ab * math.sqrt(min(cnt_ab, 35)) * pmi_bonus
            cand_specs.append((score_ab, "pmi_pair", a, b, pmi))

    if not cand_specs:
        return None
    cand_specs.sort(key=lambda x: -x[0])

    # Fit top-6 highest-scoring visionary candidates on Train with inverse-rarity weighting, pick best Val MSE!
    best_pack = None
    best_val_mse = float("inf")
    res_tr_t = torch.from_numpy(res_tr.astype(np.float32)).to(dev)
    res_va_t = torch.from_numpy(res_va.astype(np.float32)).to(dev)

    for rank_i, (_, kind, ia, ib, pmi) in enumerate(cand_specs[:6]):
        torch.manual_seed(seed + 17 * rank_i)
        mod = VisionaryPMIBilinearModule(
            C=C,
            motif_a=motifs[ia],
            motif_b=(motifs[ib] if ib is not None else None),
        ).to(dev)

        # Build inverse-rarity sample weights for this candidate (so rare 1.5% epistasis isn't ignored!)
        sw = w_base.copy()
        if ib is not None:
            act = (M_tr[:, ia] > 0.5) & (M_tr[:, ib] > 0.5)
            cnt = int(act.sum())
            if 0 < cnt < 0.10 * N_tr:
                sw[act] = np.maximum(sw[act], min(10.0, (0.10 * N_tr) / cnt))
        sw_t = torch.from_numpy((sw / max(sw.sum(), 1e-9)).astype(np.float32)).to(dev)

        opt = torch.optim.Adam(mod.parameters(), lr=0.08)
        for _ in range(160):
            opt.zero_grad(set_to_none=True)
            pred = mod(X_tr)
            loss = (sw_t * ((pred - res_tr_t) ** 2)).sum() + 1e-4 * (mod.w_a ** 2 + mod.w_b ** 2).sum()
            loss.backward()
            opt.step()

        mod.eval()
        with torch.no_grad():
            va_mse = float(F.mse_loss(mod(X_va), res_va_t).item())

        if va_mse < best_val_mse:
            best_val_mse = va_mse
            if ib is not None:
                m_str_a = "".join("ACGT"[int(x)] for x in motifs[ia]) if C == 4 else str(motifs[ia].tolist())
                m_str_b = "".join("ACGT"[int(x)] for x in motifs[ib]) if C == 4 else str(motifs[ib].tolist())
                cname = f"VisionaryPMI[{m_str_a}&{m_str_b}|pmi={pmi:+.2f}]"
                k_eff = 4
            else:
                m_str_a = "".join("ACGT"[int(x)] for x in motifs[ia]) if C == 4 else str(motifs[ia].tolist())
                cname = f"VisionaryOrtho[{m_str_a}]"
                k_eff = 2
            best_pack = {
                "model": mod,
                "k_eff": k_eff,
                "name": cname,
                "source": "visionary_ood",
                "visionary_meta": {
                    "kind": kind,
                    "pmi": round(float(pmi), 3),
                    "val_res_mse": round(va_mse, 5),
                },
            }

    return best_pack


def propose_visionary_ood_probes(X_tr: torch.Tensor, n_probes: int = 60, k: int = 6, seed: int = 42) -> np.ndarray:
    """Propose out-of-corpus probe sequences directly from X_tr via Signed Autoseed:
      - 1/3 Confounder-Breaking singletons (for highly correlated PMI > 0.8 pairs)
      - 2/3 Forbidden-Hole / PMI-Negative motif bridges (combining familiar motifs with 0 or depleted co-occurrence!).
    Returns integer sequence array (n_probes, L).
    """
    rng = np.random.default_rng(seed)
    N, C, L = X_tr.shape
    motifs = _extract_kmer_motifs_from_onehot(X_tr, k=k, max_motifs=10)
    out = rng.integers(0, C, size=(n_probes, L), dtype=np.uint8)
    if not motifs:
        return out

    ints_tr = np.argmax(X_tr.detach().cpu().numpy(), axis=1).astype(np.uint8)
    M = _motif_indicators(ints_tr, motifs)
    K = len(motifs)

    pairs_neg, pairs_conf = [], []
    for a in range(K):
        pa = float(M[:, a].mean())
        for b in range(a + 1, K):
            pb = float(M[:, b].mean())
            cnt_ab = int(((M[:, a] > 0.5) & (M[:, b] > 0.5)).sum())
            pmi = math.log2((cnt_ab / float(N) + 1e-4) / (pa * pb + 1e-4))
            if cnt_ab < 25:
                pairs_neg.append((cnt_ab, pmi, a, b))
            if pmi > 0.8:
                c_a = int(((M[:, a] > 0.5) & (M[:, b] < 0.5)).sum())
                c_b = int(((M[:, b] > 0.5) & (M[:, a] < 0.5)).sum())
                pairs_conf.append((min(c_a, c_b), a, b))
    pairs_neg.sort(key=lambda x: (x[0], x[1]))
    pairs_conf.sort(key=lambda x: x[0])

    n_slots = max(2, L // max(k + 2, 8))
    def _plant(seq, m, slot):
        p = (slot % n_slots) * (L // n_slots) + int(rng.integers(0, max(1, (L // n_slots) - len(m))))
        p = min(p, L - len(m))
        seq[p:p + len(m)] = m

    idx = 0
    n_conf = min(n_probes // 3, len(pairs_conf) * 8) if pairs_conf else 0
    for j in range(n_conf):
        _, a, b = pairs_conf[j % len(pairs_conf)]
        pick = a if (j % 2 == 0) else b
        _plant(out[idx], motifs[pick], pick)
        idx += 1
    while idx < n_probes and pairs_neg:
        _, _, a, b = pairs_neg[(idx - n_conf) % min(len(pairs_neg), 6)]
        _plant(out[idx], motifs[a], a)
        _plant(out[idx], motifs[b], b if b != a else (a + 1))
        idx += 1
    return out
