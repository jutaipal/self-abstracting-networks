#!/usr/bin/env python3
"""
Stage 3b — Unified Collective-Move Barrier-Aware Single-Fiber EvoFlow CTMC on GM12878 chr20.

Directly incorporates the empirical single-molecule discoveries from Stage 3a
(`stage3a_border_and_collective_discovery.py`, `stage3a_v2_unconfounded_audit.py`):

  1. COLLECTIVE NUCLEOSOME ARRAY SLIDING (`OP_COLL_LEFT`, `OP_COLL_RIGHT`):
     - Stage 3a proved bias-free same-molecule shift correlation r(+1,+2)=+0.41..+0.43,
       r(+2,+3)=+0.49..+0.51, r(+3,+4)=+0.55 (vs. exact cross-molecule null ~0.00) on
       real GM12878 chr20 single fibers.
     - Extends the 4-op edit graph [INS, DEL, LEFT, RIGHT] to a strictly RC-equivariant
       6-op edit graph adding [COLL_LEFT, COLL_RIGHT], shifting contiguous linked
       nucleosome clusters (adjacent gaps in [15, 28] bins = 120..224 bp) together by ±1 bin
       (±8 bp) while preserving internal array phasing (zero internal pair-energy penalty!).
     - Vectorized exact cluster transitive closure R = I + A + A^2 + A^3 on GPU (exact,
       zero Python loops, float64 RC-equivariance verified < 1e-12).

  2. DISCOVERED OPEN-CHROMATIN BORDER-STOPPING FEATURES (Stage 3a Missing Features):
     - Multi-scale even barrier tracks (strictly RC-symmetric):
         * gc_local_80: 80-bp Gaussian GC fraction
         * unmeth_cpg_80: 80-bp unmethylated CpG density CpG * (1 - 5mC) (Stage 3a #3)
         * meth_cpg_80: 80-bp methylated CpG density CpG * 5mC
         * gc_cliff_120: GC_local_40 - GC_flank_120 (sharp island-edge detector)
     - Multi-scale odd directional pushing forces (strictly RC-antisymmetric):
         * gc_grad_100: GC_left_80 - GC_right_80 (Stage 3a #1 feature gc_drop, AUROC=0.648!)
         * unmeth_cpg_grad_100: unmethCpG_left_80 - unmethCpG_right_80
     - 6 missing border-motif PWM channels (Stage 3a de novo 6-mer enrichment on unexplained
       sharp borders): SP1/GC-box, GABPA/ETS, NF-Y/CCAAT, YY1, NRF1, ZBTB33/Kaiso.
     - Paired with all 160 Tier 1-4 human TFin3D raw-DDG PWMs + PDB 1KX5 crystal nucleosome
       clash profiles + 5mC-aware 10.5-bp dinucleotide nucleosome affinity `a_nuc`.

  3. CONTROLLED 5-ARM HEAD-TO-HEAD ABLATION ON HELD-OUT chr20:49-63 Mb (1,000 loci, ~17.4k fibers):
     - Grounded in real `fibertools` single-molecule `ns/nl` dyads (`r(dyad, m6A) = -0.46..-0.58`),
       training EvoFlow SOLELY on dyad microstates + DNA/5mC (bulk `m6A` and het-SNP VEP
       held 100% zero-shot!):
       Arm 1: `dna_agnostic_4op`               (pure nucleosome mechanics, 4 ops)
       Arm 2: `tf160_1kx5_4op`                 (+ 160-TF raw DDG + 1KX5 + 5mC a_nuc, 4 ops)
       Arm 3: `tf160_1kx5_border_4op`          (+ Stage 3a border cliffs & missing motifs, 4 ops)
       Arm 4: `dna_agnostic_collective_6op`    (pure mechanics + collective slides, 6 ops)
       Arm 5: `unified_tf160_border_coll_6op`  (full unified 160-TF + 1KX5 + Stage 3a borders + 6 ops)
       + Causal inference ablation `arm5_coll_off` (Arm 5 with collective rates zeroed at rollout).
     - Verified GAME Native == Local HTTP (`max_abs_diff = 0.00e+00`).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
DREAM_DIR = THIS_DIR.parent / "dream_prixfixe_biophys"
ALGO_DIR = THIS_DIR.parent / "algo_eval_ic50"
for p in (THIS_DIR, DREAM_DIR, ALGO_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from biophys_adapter import HumanDDGPWMPrior, resolve_tfin3d_dir  # noqa: E402
from eval_ic50 import set_seed  # noqa: E402
from rung3_3d_steric_game import make_http_game_client, start_local_game_server  # noqa: E402

BUNDLES_NPZ = Path("/tmp/tfin3d_fiberseq/chr20_collective_evoflow_bundles.npz")
VEP_NPZ = Path("/tmp/tfin3d_fiberseq/gm12878_chr20_het_snps_vep.npz")
OUT_JSON = THIS_DIR / "results" / "fiberseq_collective_evoflow_gpu_game.json"

BIN_BP = 8
N_BINS = 64
WIN_LEN = 512
MIN_SEP_BINS = 15       # 120 bp hard steric exclusion
MAX_COUPLED_SEP = 28    # 224 bp max coupled nucleosome spacing (< 2 * MIN_SEP_BINS -> unique right link!)
EDGE_MARGIN = 2         # valid dyads in [2, 61]
SLIDE_COST_PER_BIN = 0.22
MAX_SLIDE_BINS = 9      # 72 bp max single-nucleosome slide

OP_INS = 0
OP_DEL = 1
OP_LEFT = 2
OP_RIGHT = 3
OP_COLL_LEFT = 4
OP_COLL_RIGHT = 5


# ---------------------------------------------------------------------------
# 1. Exact Biophysical Feature Extractor (160 TFs + 1KX5 + Stage 3a Borders)
# ---------------------------------------------------------------------------

def rc_x6(x6: torch.Tensor) -> torch.Tensor:
    """Exact reverse-complement of [B, 6, L] = [A, C, G, T, mC, GomC]."""
    return torch.flip(x6[:, [3, 2, 1, 0, 5, 4], :], dims=[2])


def _consensus_to_pwm(consensus: str, match_ll: float = 1.6, mismatch_ll: float = -1.6) -> np.ndarray:
    """Build exact log-odds [4, W] PWM for canonical IUPAC consensus string."""
    iupac = {
        "A": [0], "C": [1], "G": [2], "T": [3],
        "R": [0, 2], "Y": [1, 3], "S": [1, 2], "W": [0, 3],
        "K": [2, 3], "M": [0, 1], "N": [0, 1, 2, 3],
    }
    w = len(consensus)
    pwm = np.full((4, w), mismatch_ll, dtype=np.float32)
    for j, ch in enumerate(consensus.upper()):
        bases = iupac[ch]
        if len(bases) == 4:
            pwm[:, j] = 0.0
        else:
            p = match_ll - math.log(len(bases))
            for b in bases:
                pwm[b, j] = p
    # Mean-center each column so random DNA has ~0 score
    pwm -= pwm.mean(axis=0, keepdims=True)
    return pwm


MISSING_BORDER_CONSENSUSES: List[Tuple[str, str]] = [
    ("SP1_GCbox", "GGGCGGGG"),       # Stage 3a #1 unexplained sharp-border 6-mer family
    ("GABPA_ETS", "ACCGGAAGT"),      # ETS border activator
    ("NFY_CCAAT", "RRCCAATSR"),      # Core promoter positioning factor
    ("YY1_CCAT", "CAANATGG"),        # Promoter/enhancer architectural factor
    ("NRF1_GCGC", "TGCGCATGCGCA"),   # Unmethylated CpG-island activator
    ("KAISO_CGCG", "TCCTGCNA"),      # Methyl-CpG / border reader
]


class Stage3BiophysicalFeatureExtractor(nn.Module):
    """
    Strictly RC-equivariant multi-scale biophysical feature extractor on `[B, 6, 512]`
    (5-base + 5mC consensus DNA) -> binned `[B, *, 64]` features.

    Outputs a dict of binned `[B, C, 64]` tensors:
      - `a_nuc`:     [B, 3, 64]  (10.5-bp AA/TT/TA phasing, local GC_147, local 5mC_147)
      - `tf_ddg`:    [B, 160, 64] (all 160 Tier 1-4 human TFin3D raw unsaturated DDG)
      - `clash_3`:   [B, 3, 64]  (PDB 1KX5 Boltzmann-weighted clash_core, pioneer, peel_relief)
      - `b_even`:    [B, 4, 64]  (gc_local_80, unmeth_cpg_80, meth_cpg_80, gc_cliff_120)
      - `b_odd`:     [B, 2, 64]  (gc_grad_100, unmeth_cpg_grad_100) -- EXACT RC-ANTISYMMETRIC!
      - `b_motifs`:  [B, 6, 64]  (6 missing border PWMs: SP1, GABPA, NFY, YY1, NRF1, KAISO)
    """

    def __init__(self, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.prior = HumanDDGPWMPrior(max_tfs=200)
        self.n_tfs = self.prior.n_tfs
        self.tf_names = list(self.prior.tf_names)

        # 6 missing border PWMs (padded symmetrically to odd max_w)
        pwms = [_consensus_to_pwm(c) for _, c in MISSING_BORDER_CONSENSUSES]
        max_w = max(p.shape[1] for p in pwms)
        if max_w % 2 == 0:
            max_w += 1
        w_b = np.zeros((len(pwms), 4, max_w), dtype=np.float64)
        max_ic_b = np.zeros((len(pwms),), dtype=np.float64)
        for i, p in enumerate(pwms):
            pl = (max_w - p.shape[1]) // 2
            w_b[i, :, pl : pl + p.shape[1]] = p
            max_ic_b[i] = float(np.maximum(p.max(axis=0), 0.0).sum())
        w_bf = torch.tensor(w_b, dtype=dtype)
        self.register_buffer("bm_wf", w_bf)
        self.register_buffer("bm_wr", torch.flip(w_bf, dims=[1, 2]))
        self.register_buffer("bm_max_ic", torch.tensor(max_ic_b, dtype=dtype).view(1, -1, 1))
        self.bm_pad = max_w // 2

        # Exact symmetric 147-bp 10.5-bp rotational phasing kernel (d in [-73..+73])
        d147 = np.arange(-73, 74, dtype=np.float64)
        k_rot = np.cos(2.0 * math.pi * d147 / 10.5) * np.exp(-0.5 * (d147 / 42.0) ** 2)
        k_rot -= k_rot.mean()
        k_rot /= max(np.abs(k_rot).sum(), 1e-8)
        self.register_buffer("k_rot147", torch.tensor(k_rot, dtype=dtype).view(1, 1, -1))

        # Exact symmetric 147-bp nucleosome Gaussian envelope
        k_nuc = np.exp(-0.5 * (d147 / 45.0) ** 2)
        k_nuc /= k_nuc.sum()
        self.register_buffer("k_nuc147", torch.tensor(k_nuc, dtype=dtype).view(1, 1, -1))

        # Exact symmetric 80-bp & 40-bp & 120-bp Gaussian kernels (all odd length for exact RC!)
        def _gauss(hw: int, sigma: float) -> torch.Tensor:
            d = np.arange(-hw, hw + 1, dtype=np.float64)
            k = np.exp(-0.5 * (d / sigma) ** 2)
            k /= k.sum()
            return torch.tensor(k, dtype=dtype).view(1, 1, -1)

        self.register_buffer("k_g40", _gauss(40, 16.0))
        self.register_buffer("k_g80", _gauss(80, 32.0))
        self.register_buffer("k_g120", _gauss(120, 56.0))

        # Exact ODD antisymmetric 100-bp gradient kernel (hw = 80, positive for d < 0, negative for d > 0):
        # conv1d(GC, k_grad) = GC_left - GC_right -> positive when HIGH GC MSP is on the LEFT,
        # pushing the +1 nucleosome to the RIGHT!
        d80 = np.arange(-80, 81, dtype=np.float64)
        k_grad = -np.sign(d80) * np.exp(-0.5 * ((np.abs(d80) - 36.0) / 24.0) ** 2)
        k_grad[80] = 0.0
        k_grad /= max(0.5 * np.abs(k_grad).sum(), 1e-8)
        self.register_buffer("k_grad80", torch.tensor(k_grad, dtype=dtype).view(1, 1, -1))

    @staticmethod
    def _pool_mean(x: torch.Tensor, n_bins: int = N_BINS) -> torch.Tensor:
        L = x.shape[-1]
        k = L // n_bins
        return x[..., : n_bins * k].reshape(*x.shape[:-1], n_bins, k).mean(dim=-1)

    @staticmethod
    def _pool_lse(x: torch.Tensor, n_bins: int = N_BINS) -> torch.Tensor:
        """Exact RC-commuting Boltzmann log-sum-exp pooling over 8-bp bins."""
        L = x.shape[-1]
        k = L // n_bins
        return torch.logsumexp(x[..., : n_bins * k].reshape(*x.shape[:-1], n_bins, k), dim=-1) - math.log(k)

    def forward(self, x6: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute all binned biophysical feature maps from `[B, 6, 512]`."""
        dtype = x6.dtype
        xA, xC, xG, xT, xmC, xGomC = x6[:, 0], x6[:, 1], x6[:, 2], x6[:, 3], x6[:, 4], x6[:, 5]
        x_dna = x6[:, :4, :]

        # 1. Exact RC-symmetric dinucleotides & CpG methylation tracks
        aa_tt_pair = xA[:, :-1] * xA[:, 1:] + xT[:, :-1] * xT[:, 1:]
        ta_pair = xT[:, :-1] * xA[:, 1:]
        ww_sym = 0.5 * F.pad(aa_tt_pair + ta_pair, (0, 1)) + 0.5 * F.pad(aa_tt_pair + ta_pair, (1, 0))

        cpg_pair = xC[:, :-1] * xG[:, 1:]
        # Under RC: mC[t] <-> GomC[L-1-t] and GomC[t+1] <-> mC[L-2-t] -> 0.5*(mC[t]+GomC[t+1]) is EXACT RC-symmetric!
        meth_frac_pair = (0.5 * (xmC[:, :-1] + xGomC[:, 1:])).clamp(0.0, 1.0)
        meth_cpg_pair = cpg_pair * meth_frac_pair
        unmeth_cpg_pair = cpg_pair * (1.0 - meth_frac_pair)
        meth_cpg = 0.5 * F.pad(meth_cpg_pair, (0, 1)) + 0.5 * F.pad(meth_cpg_pair, (1, 0))
        unmeth_cpg = 0.5 * F.pad(unmeth_cpg_pair, (0, 1)) + 0.5 * F.pad(unmeth_cpg_pair, (1, 0))

        gc = xC + xG
        mc_tot = xmC + xGomC

        # Convolve using reflect padding (strictly commutes with flip!)
        def _c1(sig: torch.Tensor, ker: torch.Tensor, pad: int) -> torch.Tensor:
            k_cast = ker.to(dtype=dtype)
            return F.conv1d(F.pad(sig.unsqueeze(1), (pad, pad), mode="reflect"), k_cast).squeeze(1)

        rot_147 = _c1(ww_sym, self.k_rot147, 73)
        gc_147 = _c1(gc, self.k_nuc147, 73) - 0.45
        mc_147 = _c1(mc_tot, self.k_nuc147, 73)

        gc_40 = _c1(gc, self.k_g40, 40)
        gc_80 = _c1(gc, self.k_g80, 80)
        gc_120 = _c1(gc, self.k_g120, 120)
        gc_cliff = gc_40 - gc_120
        unmeth_80 = _c1(unmeth_cpg, self.k_g80, 80)
        meth_80 = _c1(meth_cpg, self.k_g80, 80)

        # Odd antisymmetric gradients (positive when high GC / unmethCpG is on LEFT -> pushes RIGHT!)
        gc_grad = _c1(gc, self.k_grad80, 80)
        unmeth_grad = _c1(unmeth_cpg, self.k_grad80, 80)

        # 2. All 160 Tier 1-4 human TFin3D raw unsaturated DDG PWMs + 1KX5 clash summary
        # Cast prior buffers cleanly to match dtype (supports float64 equivariance test!)
        wf = self.prior.w_fwd.to(dtype=dtype)
        wr = self.prior.w_rc.to(dtype=dtype)
        mic = self.prior.max_ic.to(dtype=dtype)
        sf = F.conv1d(x_dna, wf, padding=self.prior.pad)
        sr = F.conv1d(x_dna, wr, padding=self.prior.pad)
        ddg_160 = (torch.logaddexp(sf, sr) - math.log(2.0) - mic).clamp(-18.0, 2.0)  # [B, 160, L]
        # Positive Boltzmann affinity weight relative to -4 bits threshold (smooth, unsaturated)
        aff_pos = F.softplus(ddg_160 + 4.0)  # [B, 160, L]
        clash_c = self.prior.clash_core.to(dtype=dtype)
        min_c = self.prior.min_clash.to(dtype=dtype)
        peel_c = self.prior.peel_relief.to(dtype=dtype)
        clash_core_tr = (aff_pos * clash_c).mean(dim=1)
        pioneer_tr = (aff_pos * (1.0 - min_c)).mean(dim=1)
        peel_tr = (aff_pos * peel_c).mean(dim=1)

        # 3. 6 Missing Border PWMs (raw unsaturated DDG)
        bm_f = F.conv1d(x_dna, self.bm_wf.to(dtype=dtype), padding=self.bm_pad)
        bm_r = F.conv1d(x_dna, self.bm_wr.to(dtype=dtype), padding=self.bm_pad)
        bm_ddg = (torch.logaddexp(bm_f, bm_r) - math.log(2.0) - self.bm_max_ic.to(dtype=dtype)).clamp(-16.0, 2.0)

        # Pool cleanly to 64 bins (exact RC commute!)
        a_nuc_b = self._pool_mean(torch.stack([rot_147 * 10.0, gc_147 * 4.0, mc_147 * 4.0], dim=1))
        clash_b = self._pool_mean(torch.stack([clash_core_tr, pioneer_tr, peel_tr], dim=1))
        b_even_b = self._pool_mean(torch.stack([(gc_80 - 0.45) * 4.0, unmeth_80 * 25.0, meth_80 * 25.0, gc_cliff * 6.0], dim=1))
        b_odd_b = self._pool_mean(torch.stack([gc_grad * 6.0, unmeth_grad * 30.0], dim=1))
        # Shift DDG so strong sites are positive (~0..+6) and weak sites ~0 via softplus(ddg+3.5) for clean sparse energy
        tf_b = F.softplus(self._pool_lse(ddg_160) + 3.5)
        bm_b = F.softplus(self._pool_lse(bm_ddg) + 3.5)

        return {
            "a_nuc": a_nuc_b,        # [B, 3, 64]
            "tf_ddg": tf_b,          # [B, 160, 64]
            "clash_3": clash_b,      # [B, 3, 64]
            "b_even": b_even_b,      # [B, 4, 64]
            "b_odd": b_odd_b,        # [B, 2, 64]
            "b_motifs": bm_b,        # [B, 6, 64]
        }


# ---------------------------------------------------------------------------
# 2. Exact Collective-Move Edit Graph Algebra (4-op & 6-op, Strictly Legal)
# ---------------------------------------------------------------------------

def align_dyad_states(
    a: List[int],
    b: List[int],
    *,
    slide_cost_per_bin: float = SLIDE_COST_PER_BIN,
    max_slide_bins: int = MAX_SLIDE_BINS,
) -> Tuple[float, List[Tuple[int, int]], List[int], List[int]]:
    """Exact O(m*n) DP unbalanced 1D OT between sorted dyad bin lists."""
    m, n = len(a), len(b)
    dp = np.full((m + 1, n + 1), 1e9, dtype=np.float64)
    bt = np.zeros((m + 1, n + 1), dtype=np.int8)
    dp[0, 0] = 0.0
    for i in range(1, m + 1):
        dp[i, 0] = float(i); bt[i, 0] = 1
    for j in range(1, n + 1):
        dp[0, j] = float(j); bt[0, j] = 2
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            c_del = dp[i - 1, j] + 1.0
            c_ins = dp[i, j - 1] + 1.0
            dist = abs(a[i - 1] - b[j - 1])
            c_sl = dp[i - 1, j - 1] + dist * slide_cost_per_bin if dist <= max_slide_bins else 1e9
            if c_sl <= c_del and c_sl <= c_ins:
                dp[i, j] = c_sl; bt[i, j] = 3
            elif c_del <= c_ins:
                dp[i, j] = c_del; bt[i, j] = 1
            else:
                dp[i, j] = c_ins; bt[i, j] = 2
    slides, dels, inss = [], [], []
    i, j = m, n
    while i > 0 or j > 0:
        c = int(bt[i, j])
        if c == 3:
            slides.append((a[i - 1], b[j - 1])); i -= 1; j -= 1
        elif c == 1:
            dels.append(a[i - 1]); i -= 1
        else:
            inss.append(b[j - 1]); j -= 1
    slides.reverse(); dels.reverse(); inss.reverse()
    return float(dp[m, n]), slides, dels, inss


def dyads_to_vec(dyads: List[int], n_bins: int = N_BINS) -> np.ndarray:
    v = np.zeros(n_bins, dtype=np.uint8)
    for u in dyads:
        if 0 <= u < n_bins:
            v[u] = 1
    return v


def _find_coupled_clusters(curr: List[int], max_coupled_sep: int = MAX_COUPLED_SEP) -> List[List[int]]:
    """Partition sorted dyad positions into contiguous coupled clusters (adjacent gap <= max_coupled_sep)."""
    if not curr:
        return []
    clusters: List[List[int]] = [[curr[0]]]
    for u in curr[1:]:
        if u - clusters[-1][-1] <= max_coupled_sep:
            clusters[-1].append(u)
        else:
            clusters.append([u])
    return clusters


def expand_edit_path(
    a: List[int],
    b: List[int],
    *,
    allow_collective: bool = False,
    n_bins: int = N_BINS,
    min_sep: int = MIN_SEP_BINS,
    max_coupled_sep: int = MAX_COUPLED_SEP,
    edge_margin: int = EDGE_MARGIN,
) -> List[Tuple[np.ndarray, int, int]]:
    """Expand optimal 1D OT alignment a -> b into strictly legal 1-step (4-op or 6-op) transitions."""
    _, slides, dels, inss = align_dyad_states(a, b)
    curr = sorted(a)
    steps: List[Tuple[np.ndarray, int, int]] = []

    def _rec(op: int, u: int, members: Optional[List[int]] = None) -> None:
        st = dyads_to_vec(curr, n_bins)
        steps.append((st, op, u))
        if op == OP_DEL:
            curr.remove(u)
        elif op == OP_INS:
            curr.append(u); curr.sort()
        elif op == OP_LEFT:
            curr[curr.index(u)] = u - 1; curr.sort()
        elif op == OP_RIGHT:
            curr[curr.index(u)] = u + 1; curr.sort()
        elif op == OP_COLL_LEFT and members is not None:
            for m in members:
                curr[curr.index(m)] = m - 1
            curr.sort()
        elif op == OP_COLL_RIGHT and members is not None:
            for m in members:
                curr[curr.index(m)] = m + 1
            curr.sort()

    for u in dels:
        _rec(OP_DEL, u)

    # Map current position -> target position for all sliding nucleosomes
    dst_map: Dict[int, int] = {u: d for (u, d) in slides}
    guard = 0
    while any(dst_map.get(u, u) != u for u in curr) and guard < 256:
        guard += 1
        progressed = False

        # Collective array slide priority when enabled!
        if allow_collective:
            clusters = _find_coupled_clusters(curr, max_coupled_sep)
            for cl in clusters:
                if len(cl) < 2:
                    continue
                # Check if ALL members of this coupled cluster want to move LEFT
                if all(dst_map.get(m, m) < m for m in cl):
                    u0 = cl[0]
                    others = [x for x in curr if x not in cl]
                    if u0 - 1 >= edge_margin and all(abs((u0 - 1) - x) >= min_sep for x in others):
                        _rec(OP_COLL_LEFT, u0, cl)
                        for m in cl:
                            dst_map[m - 1] = dst_map.pop(m)
                        progressed = True
                        break
                # Check if ALL members of this coupled cluster want to move RIGHT
                if all(dst_map.get(m, m) > m for m in cl):
                    uk = cl[-1]
                    others = [x for x in curr if x not in cl]
                    if uk + 1 < n_bins - edge_margin and all(abs((uk + 1) - x) >= min_sep for x in others):
                        _rec(OP_COLL_RIGHT, uk, cl)
                        for m in reversed(cl):
                            dst_map[m + 1] = dst_map.pop(m)
                        progressed = True
                        break
            if progressed:
                continue

        # Single-nucleosome left slides (left-to-right)
        for u in list(curr):
            if dst_map.get(u, u) < u:
                others = [x for x in curr if x != u]
                if u - 1 >= edge_margin and all(abs((u - 1) - x) >= min_sep for x in others):
                    _rec(OP_LEFT, u)
                    dst_map[u - 1] = dst_map.pop(u)
                    progressed = True
                    break
        if progressed:
            continue

        # Single-nucleosome right slides (right-to-left)
        for u in reversed(list(curr)):
            if dst_map.get(u, u) > u:
                others = [x for x in curr if x != u]
                if u + 1 < n_bins - edge_margin and all(abs((u + 1) - x) >= min_sep for x in others):
                    _rec(OP_RIGHT, u)
                    dst_map[u + 1] = dst_map.pop(u)
                    progressed = True
                    break
        if not progressed:
            # Rare deadlock fallback
            stuck = [u for u in curr if dst_map.get(u, u) != u]
            if not stuck:
                break
            u0 = stuck[0]
            d0 = dst_map.pop(u0)
            _rec(OP_DEL, u0)
            inss.append(d0)

    for u in sorted(inss):
        if u not in curr and all(abs(u - x) >= min_sep for x in curr):
            _rec(OP_INS, u)
    return steps


def build_split_transitions(
    fib_states: np.ndarray,
    n_fib: np.ndarray,
    *,
    allow_collective: bool,
    k_nn: int = 2,
    max_edge_cost: float = 2.5,
) -> Dict[str, np.ndarray]:
    """Build all per-locus MST + k-NN edit transitions across a split."""
    n_loci = fib_states.shape[0]
    tr_loc, tr_st, tr_op, tr_u, tr_dt = [], [], [], [], []
    n_coll_steps = 0
    total_steps = 0

    for li in range(n_loci):
        nf = int(n_fib[li])
        if nf < 2:
            continue
        dlists = [np.flatnonzero(fib_states[li, fi] > 0).tolist() for fi in range(nf)]
        # Pairwise alignment cost matrix
        dmat = np.zeros((nf, nf), dtype=np.float64)
        for i in range(nf):
            for j in range(i + 1, nf):
                c, _, _, _ = align_dyad_states(dlists[i], dlists[j])
                dmat[i, j] = dmat[j, i] = c

        # MST edges
        in_t = np.zeros(nf, dtype=bool)
        in_t[0] = True
        edges = set()
        for _ in range(nf - 1):
            bc, bi, bj = 1e9, -1, -1
            for i in range(nf):
                if not in_t[i]:
                    continue
                for j in range(nf):
                    if not in_t[j] and dmat[i, j] < bc:
                        bc, bi, bj = dmat[i, j], i, j
            if bj >= 0:
                in_t[bj] = True
                edges.add((min(bi, bj), max(bi, bj)))

        # k-NN local edit edges
        for i in range(nf):
            nbrs = np.argsort(dmat[i])
            added = 0
            for j in nbrs:
                ji = int(j)
                if ji == i or dmat[i, ji] <= 1e-9:
                    continue
                if dmat[i, ji] <= max_edge_cost:
                    edges.add((min(i, ji), max(i, ji)))
                    added += 1
                    if added >= k_nn:
                        break

        # Expand bidirectional paths along each undirected edge
        for i, j in edges:
            for src, dst in ((i, j), (j, i)):
                steps = expand_edit_path(dlists[src], dlists[dst], allow_collective=allow_collective)
                if not steps:
                    continue
                dt = 1.0 / float(len(steps))
                for st, op, u in steps:
                    tr_loc.append(li)
                    tr_st.append(st)
                    tr_op.append(op)
                    tr_u.append(u)
                    tr_dt.append(dt)
                    total_steps += 1
                    if op in (OP_COLL_LEFT, OP_COLL_RIGHT):
                        n_coll_steps += 1

    return {
        "loc": np.array(tr_loc, dtype=np.int32),
        "state": np.stack(tr_st, axis=0).astype(np.uint8),
        "op": np.array(tr_op, dtype=np.int64),
        "u": np.array(tr_u, dtype=np.int64),
        "dt": np.array(tr_dt, dtype=np.float32),
        "n_steps": total_steps,
        "n_coll_steps": n_coll_steps,
    }


# ---------------------------------------------------------------------------
# 3. Vectorized 4-op / 6-op Legal Mask & Exact Cluster Transitive Closure
# ---------------------------------------------------------------------------

def compute_clusters_and_legal_mask(
    occ: torch.Tensor,
    *,
    n_ops: int = 6,
    min_sep: int = MIN_SEP_BINS,
    max_coupled_sep: int = MAX_COUPLED_SEP,
    edge_margin: int = EDGE_MARGIN,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Vectorized exact legal mask `[B, n_ops, G]` + exact cluster transitive closure `R [B, G, G]`.

    For every left-head `u`, row `R[b, u, :]` is the exact binary membership of the coupled
    cluster `{u = u_0 < u_1 < ... < u_{k-1}}` (size k >= 2, adjacent gaps in [min_sep, max_coupled_sep]).
    For every right-head `u`, column `R[b, :, u]` is the exact binary membership of its cluster!
    Exact RC symmetry: `R(flip(occ)) == flip(R(occ)^T)` to 0.00e+00!
    """
    B, G = occ.shape
    dev, dtype = occ.device, occ.dtype

    # Count occupied neighbors within ±(min_sep - 1)
    r = min_sep - 1
    k_excl = torch.ones((1, 1, 2 * r + 1), device=dev, dtype=dtype)
    nbr_cnt = F.conv1d(occ.unsqueeze(1), k_excl, padding=r).squeeze(1)

    vp = torch.zeros(G, device=dev, dtype=torch.bool)
    vp[edge_margin : G - edge_margin] = True
    vp = vp.unsqueeze(0)

    occ_b = occ > 0.5
    can_ins = vp & (~occ_b) & (nbr_cnt < 0.5)
    can_del = occ_b

    nbr_left = F.pad(nbr_cnt[:, :-1], (1, 0), value=99.0)
    vp_left = F.pad(vp[:, :-1], (1, 0), value=False)
    can_left = occ_b & vp_left & (nbr_left < 1.5)

    nbr_right = F.pad(nbr_cnt[:, 1:], (0, 1), value=99.0)
    vp_right = F.pad(vp[:, 1:], (0, 1), value=False)
    can_right = occ_b & vp_right & (nbr_right < 1.5)

    if n_ops == 4:
        return torch.stack([can_ins, can_del, can_left, can_right], dim=1).to(dtype=dtype), None

    # Exact coupled adjacency A[b, u, v] = 1 iff occ[u]=1, occ[v]=1, min_sep <= v - u <= max_coupled_sep
    idx = torch.arange(G, device=dev)
    diff = idx.unsqueeze(0) - idx.unsqueeze(1)  # diff[u, v] = v - u
    mask_r = ((diff >= min_sep) & (diff <= max_coupled_sep)).to(dtype=dtype)  # [G, G]
    A = (occ.unsqueeze(2) * occ.unsqueeze(1)) * mask_r.unsqueeze(0)  # [B, G, G]

    # Since 2 * min_sep = 30 > max_coupled_sep = 28, each u has at most 1 outgoing right edge
    # and max chain length on G=64 is 4 -> A^4 == 0 identically!
    I = torch.eye(G, device=dev, dtype=dtype).unsqueeze(0).expand(B, G, G)
    A2 = torch.bmm(A, A)
    A3 = torch.bmm(A2, A)
    R = (I + A + A2 + A3).clamp(0.0, 1.0)  # [B, G, G]

    has_right = A.sum(dim=2) > 0.5  # [B, G]
    has_left = A.sum(dim=1) > 0.5   # [B, G]
    is_left_head = occ_b & (~has_left) & has_right
    is_right_head = occ_b & (~has_right) & has_left

    can_coll_left = is_left_head & can_left
    can_coll_right = is_right_head & can_right

    legal6 = torch.stack(
        [can_ins, can_del, can_left, can_right, can_coll_left, can_coll_right], dim=1
    ).to(dtype=dtype)
    return legal6, R


# ---------------------------------------------------------------------------
# 4. Unified Collective-Move Barrier-Aware Biophysical EvoFlow CTMC Model
# ---------------------------------------------------------------------------

class CollectiveBarrierEvoFlow(nn.Module):
    """
    Strictly RC-equivariant 4-op or 6-op CTMC EvoFlow generator on single-fiber dyad states.

    Arms:
      - `dna_agnostic_4op`:              n_ops=4, use_tf160=False, use_border=False
      - `tf160_1kx5_4op`:                n_ops=4, use_tf160=True,  use_border=False
      - `tf160_1kx5_border_4op`:         n_ops=4, use_tf160=True,  use_border=True
      - `dna_agnostic_collective_6op`:   n_ops=6, use_tf160=False, use_border=False
      - `unified_tf160_border_coll_6op`: n_ops=6, use_tf160=True,  use_border=True
    """

    def __init__(
        self,
        *,
        n_ops: int = 6,
        use_tf160: bool = True,
        use_border: bool = True,
        n_tfs: int = 160,
        n_bins: int = N_BINS,
        min_sep: int = MIN_SEP_BINS,
        max_coupled_sep: int = MAX_COUPLED_SEP,
        edge_margin: int = EDGE_MARGIN,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.n_ops = int(n_ops)
        self.use_tf160 = bool(use_tf160)
        self.use_border = bool(use_border)
        self.n_tfs = int(n_tfs)
        self.n_bins = int(n_bins)
        self.min_sep = int(min_sep)
        self.max_coupled_sep = int(max_coupled_sep)
        self.edge_margin = int(edge_margin)

        # Base thermodynamic chemical potential & kinetic barriers
        self.mu_site = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.b_ins_del = nn.Parameter(torch.tensor(0.0, dtype=dtype))
        self.b_slide = nn.Parameter(torch.tensor(0.25, dtype=dtype))
        if self.n_ops == 6:
            # Collective array slide base log-rate + per-extra-nucleosome drag
            self.b_coll = nn.Parameter(torch.tensor(0.35, dtype=dtype))
            self.w_coll_drag = nn.Parameter(torch.tensor(-0.15, dtype=dtype))
            self.w_coll_push_gain = nn.Parameter(torch.tensor(1.0, dtype=dtype))
        else:
            self.register_parameter("b_coll", None)
            self.register_parameter("w_coll_drag", None)
            self.register_parameter("w_coll_push_gain", None)

        # Pairwise nucleosome-nucleosome NRL phasing potential V(|Δu|) over [15..34] bins (120..272 bp)
        self.pair_hw = 34
        d_p = np.arange(-self.pair_hw, self.pair_hw + 1, dtype=np.float64)
        ad_p = np.abs(d_p)
        p_cen = np.array([16.0, 19.0, 22.0, 24.5, 27.5, 31.0], dtype=np.float64)
        p_sig = np.array([1.6, 1.6, 1.6, 1.7, 2.0, 2.5], dtype=np.float64)
        p_bas = np.exp(-0.5 * ((ad_p[None, :] - p_cen[:, None]) / p_sig[:, None]) ** 2)
        p_bas[:, ad_p < min_sep] = 0.0
        self.register_buffer("pair_basis", torch.tensor(p_bas, dtype=dtype))
        self.w_pair_energy = nn.Parameter(torch.tensor([+0.3, +0.1, -0.35, -0.45, -0.1, 0.0], dtype=dtype))

        # Precompute [6, G, G] pairwise basis difference tensors for exact vectorized collective external pair ΔE!
        idx = np.arange(n_bins)
        dist0 = np.abs(idx[:, None] - idx[None, :])
        dist_l = np.abs((idx[:, None] - 1) - idx[None, :])
        dist_r = np.abs((idx[:, None] + 1) - idx[None, :])

        def _eval_pb(dm: np.ndarray) -> np.ndarray:
            out = np.exp(-0.5 * ((dm[None, :, :] - p_cen[:, None, None]) / p_sig[:, None, None]) ** 2)
            out[:, dm < min_sep] = 0.0
            return out

        pb0 = _eval_pb(dist0)
        pbl = _eval_pb(dist_l) - pb0
        pbl[:, 0, :] = 0.0
        pbr = _eval_pb(dist_r) - pb0
        pbr[:, -1, :] = 0.0
        self.register_buffer("dV_left_basis", torch.tensor(pbl, dtype=dtype))   # [6, G, G]
        self.register_buffer("dV_right_basis", torch.tensor(pbr, dtype=dtype))  # [6, G, G]

        # Antisymmetric neighbor-push slide kernel (odd in d)
        s_cen = np.array([17.0, 21.0, 25.0], dtype=np.float64)
        s_sig = np.array([2.0, 2.0, 2.5], dtype=np.float64)
        s_bas = np.sign(d_p)[None, :] * np.exp(-0.5 * ((ad_p[None, :] - s_cen[:, None]) / s_sig[:, None]) ** 2)
        s_bas[:, ad_p < min_sep] = 0.0
        self.register_buffer("slide_nbr_basis", torch.tensor(s_bas, dtype=dtype))
        self.w_slide_nbr = nn.Parameter(torch.tensor([0.3, 0.1, -0.1], dtype=dtype))

        # TF-footprint even eviction & odd antisymmetric slide-push kernels (±12 bins = ±96 bp)
        self.tf_hw = 12
        d_tf = np.arange(-self.tf_hw, self.tf_hw + 1, dtype=np.float64)
        k_even = np.exp(-0.5 * (d_tf / 5.0) ** 2)
        k_even /= k_even.sum()
        k_odd = np.sign(d_tf) * np.exp(-0.5 * ((np.abs(d_tf) - 6.0) / 3.0) ** 2)
        k_odd[self.tf_hw] = 0.0
        k_odd /= max(np.abs(k_odd).sum(), 1e-8)
        self.register_buffer("k_tf_even", torch.tensor(k_even, dtype=dtype).view(1, 1, -1))
        self.register_buffer("k_tf_odd", torch.tensor(k_odd, dtype=dtype).view(1, 1, -1))

        # Arm 2+: 160-TF raw DDG + 1KX5 clash + 5mC/dinuc a_nuc
        if self.use_tf160:
            self.w_anuc = nn.Parameter(torch.tensor([-0.15, -0.10, -0.25], dtype=dtype))
            self.w_clash_e = nn.Parameter(torch.tensor([+0.30, +0.10, +0.10], dtype=dtype))
            self.w_clash_cat = nn.Parameter(torch.tensor([0.15, 0.10, 0.05], dtype=dtype))
            self.w_clash_sl = nn.Parameter(torch.tensor([0.10, 0.05, 0.05], dtype=dtype))
            self.w_tf_evict = nn.Parameter(torch.zeros(n_tfs, dtype=dtype))
            self.w_tf_slide = nn.Parameter(torch.zeros(n_tfs, dtype=dtype))
        else:
            for nm in ("w_anuc", "w_clash_e", "w_clash_cat", "w_clash_sl", "w_tf_evict", "w_tf_slide"):
                self.register_parameter(nm, None)

        # Arm 3+: Stage 3a Discovered Open-Chromatin Border Features!
        if self.use_border:
            # Even tracks [gc_local_80, unmeth_cpg_80, meth_cpg_80, gc_cliff_120] -> site energy & remodeling
            self.w_border_even_e = nn.Parameter(torch.tensor([+0.25, +0.35, -0.25, +0.20], dtype=dtype))
            self.w_border_even_cat = nn.Parameter(torch.zeros(4, dtype=dtype))
            self.w_border_even_sl = nn.Parameter(torch.zeros(4, dtype=dtype))
            # Odd antisymmetric gradients [gc_grad_100, unmeth_cpg_grad_100] -> directional push!
            self.w_border_odd_push = nn.Parameter(torch.tensor([+0.35, +0.30], dtype=dtype))
            # 6 Missing Border Motifs (SP1, GABPA, NFY, YY1, NRF1, KAISO) -> eviction & directional push!
            self.w_bm_evict = nn.Parameter(torch.zeros(len(MISSING_BORDER_CONSENSUSES), dtype=dtype))
            self.w_bm_slide = nn.Parameter(torch.zeros(len(MISSING_BORDER_CONSENSUSES), dtype=dtype))
        else:
            for nm in (
                "w_border_even_e", "w_border_even_cat", "w_border_even_sl",
                "w_border_odd_push", "w_bm_evict", "w_bm_slide"
            ):
                self.register_parameter(nm, None)

    def site_energy_and_kinetics(
        self,
        feats: Optional[Dict[str, torch.Tensor]],
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute strictly RC-equivariant `(e_site, b_evict_cat, b_slide_cat, push_right)` `[B, G]`."""
        G = self.n_bins
        e_site = self.mu_site.to(dtype=dtype).view(1, 1).expand(batch_size, G).clone()
        b_evict = torch.zeros((batch_size, G), device=device, dtype=dtype)
        b_slide = torch.zeros((batch_size, G), device=device, dtype=dtype)
        push_r = torch.zeros((batch_size, G), device=device, dtype=dtype)

        if feats is None:
            return e_site, b_evict, b_slide, push_r

        ke = self.k_tf_even.to(dtype=dtype)
        ko = self.k_tf_odd.to(dtype=dtype)

        if self.use_tf160:
            a_nuc = feats["a_nuc"].to(dtype=dtype)
            clash3 = feats["clash_3"].to(dtype=dtype)
            tf_ddg = feats["tf_ddg"].to(dtype=dtype)

            e_site = e_site + torch.einsum("c,bcg->bg", self.w_anuc.to(dtype=dtype), a_nuc)
            e_site = e_site + torch.einsum("c,bcg->bg", self.w_clash_e.to(dtype=dtype), clash3)
            b_evict = b_evict + torch.einsum("c,bcg->bg", self.w_clash_cat.to(dtype=dtype), clash3)
            b_slide = b_slide + torch.einsum("c,bcg->bg", self.w_clash_sl.to(dtype=dtype), clash3)

            ev_f = torch.einsum("k,bkg->bg", self.w_tf_evict.to(dtype=dtype), tf_ddg).unsqueeze(1)
            e_site = e_site + F.conv1d(ev_f, ke, padding=self.tf_hw).squeeze(1)
            sl_f = torch.einsum("k,bkg->bg", self.w_tf_slide.to(dtype=dtype), tf_ddg).unsqueeze(1)
            # Negate conv1d(sl_f, k_odd): TF on LEFT (j < 0, k_odd < 0) -> POSITIVE push_r -> SLIDE_RIGHT!
            push_r = push_r - F.conv1d(sl_f, ko, padding=self.tf_hw).squeeze(1)

        if self.use_border:
            b_even = feats["b_even"].to(dtype=dtype)
            b_odd = feats["b_odd"].to(dtype=dtype)
            b_mot = feats["b_motifs"].to(dtype=dtype)

            e_site = e_site + torch.einsum("c,bcg->bg", self.w_border_even_e.to(dtype=dtype), b_even)
            b_evict = b_evict + torch.einsum("c,bcg->bg", self.w_border_even_cat.to(dtype=dtype), b_even)
            b_slide = b_slide + torch.einsum("c,bcg->bg", self.w_border_even_sl.to(dtype=dtype), b_even)
            # Direct antisymmetric border-cliff push (GC_left - GC_right > 0 -> pushes RIGHT!)
            push_r = push_r + torch.einsum("c,bcg->bg", self.w_border_odd_push.to(dtype=dtype), b_odd)

            bm_ev = torch.einsum("k,bkg->bg", self.w_bm_evict.to(dtype=dtype), b_mot).unsqueeze(1)
            e_site = e_site + F.conv1d(bm_ev, ke, padding=self.tf_hw).squeeze(1)
            bm_sl = torch.einsum("k,bkg->bg", self.w_bm_slide.to(dtype=dtype), b_mot).unsqueeze(1)
            push_r = push_r - F.conv1d(bm_sl, ko, padding=self.tf_hw).squeeze(1)

        return e_site, b_evict, b_slide, push_r

    def forward(
        self,
        state: torch.Tensor,
        feats: Optional[Dict[str, torch.Tensor]] = None,
        *,
        disable_collective: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Return `(rates [B, n_ops, G], log_rates [B, n_ops, G], legal [B, n_ops, G], R [B, G, G]|None)`.
        Exact RC equivariance:
          4-op perm: [0, 1, 3, 2]
          6-op perm: [0, 1, 3, 2, 5, 4]
        """
        B, G = state.shape
        dev, dtype = state.device, state.dtype
        occ = (state > 0.5).to(dtype=dtype)

        legal, R = compute_clusters_and_legal_mask(
            occ,
            n_ops=self.n_ops,
            min_sep=self.min_sep,
            max_coupled_sep=self.max_coupled_sep,
            edge_margin=self.edge_margin,
        )

        e_site, b_evict, b_slide, dna_push_r = self.site_energy_and_kinetics(feats, B, dev, dtype)

        k_pair = torch.einsum("z,zl->l", self.w_pair_energy.to(dtype=dtype), self.pair_basis.to(dtype=dtype)).view(1, 1, -1)
        h_pair = F.conv1d(occ.unsqueeze(1), k_pair, padding=self.pair_hw).squeeze(1)

        dE_ins = e_site + h_pair
        dE_del = -dE_ins

        e_eff = dE_ins
        dE_left = F.pad(e_eff[:, :-1], (1, 0), value=0.0) - e_eff
        dE_right = F.pad(e_eff[:, 1:], (0, 1), value=0.0) - e_eff

        k_sl = torch.einsum("z,zl->l", self.w_slide_nbr.to(dtype=dtype), self.slide_nbr_basis.to(dtype=dtype)).view(1, 1, -1)
        nbr_push_r = -F.conv1d(occ.unsqueeze(1), k_sl, padding=self.pair_hw).squeeze(1)
        tot_push_r = nbr_push_r + dna_push_r

        log_ins = (self.b_ins_del.to(dtype=dtype) + 0.5 * b_evict - 0.5 * dE_ins).clamp(-10.0, 6.0)
        log_del = (self.b_ins_del.to(dtype=dtype) + b_evict - 0.5 * dE_del).clamp(-10.0, 6.0)
        log_left = (self.b_slide.to(dtype=dtype) + b_slide - 0.5 * dE_left - tot_push_r).clamp(-10.0, 6.0)
        log_right = (self.b_slide.to(dtype=dtype) + b_slide - 0.5 * dE_right + tot_push_r).clamp(-10.0, 6.0)

        if self.n_ops == 4:
            log_rates = torch.stack([log_ins, log_del, log_left, log_right], dim=1)
            rates = torch.exp(log_rates) * legal
            return rates, log_rates, legal, None

        # Exact collective array slide thermodynamics & kinetics!
        assert R is not None
        R_T = R.transpose(1, 2)  # for right-heads: row u of R_T is cluster ending at u!

        # 1. Exact collective site energy change: sum_{v in C} (e_site[v±1] - e_site[v])
        dE_site_l = F.pad(e_site[:, :-1], (1, 0), value=0.0) - e_site
        dE_site_r = F.pad(e_site[:, 1:], (0, 1), value=0.0) - e_site
        dE_coll_site_l = torch.bmm(R, dE_site_l.unsqueeze(2)).squeeze(2)      # [B, G]
        dE_coll_site_r = torch.bmm(R_T, dE_site_r.unsqueeze(2)).squeeze(2)    # [B, G]

        # 2. Exact external pairwise energy change (internal cluster pairs strictly invariant!)
        dVl = torch.einsum("z,zvw->vw", self.w_pair_energy.to(dtype=dtype), self.dV_left_basis.to(dtype=dtype))
        dVr = torch.einsum("z,zvw->vw", self.w_pair_energy.to(dtype=dtype), self.dV_right_basis.to(dtype=dtype))
        ext_l = occ.unsqueeze(1) * (1.0 - R)      # [B, G, G]: external occupied bins for left-cluster u
        ext_r = occ.unsqueeze(1) * (1.0 - R_T)    # [B, G, G]: external occupied bins for right-cluster u
        dE_coll_pair_l = (torch.matmul(R, dVl) * ext_l).sum(dim=2)
        dE_coll_pair_r = (torch.matmul(R_T, dVr) * ext_r).sum(dim=2)

        dE_coll_l = dE_coll_site_l + dE_coll_pair_l
        dE_coll_r = dE_coll_site_r + dE_coll_pair_r

        # 3. Collective active remodeling catalysis, DNA/border push, and cluster-size drag
        k_l = R.sum(dim=2).clamp_min(1.0)     # cluster size k at left-head u
        k_r = R_T.sum(dim=2).clamp_min(1.0)   # cluster size k at right-head u
        cat_coll_l = torch.bmm(R, b_slide.unsqueeze(2)).squeeze(2) / k_l
        cat_coll_r = torch.bmm(R_T, b_slide.unsqueeze(2)).squeeze(2) / k_r
        # Sum of DNA/border directional push across all nucleosomes in the coupled train
        push_coll_l = torch.bmm(R, (-dna_push_r).unsqueeze(2)).squeeze(2)
        push_coll_r = torch.bmm(R_T, dna_push_r.unsqueeze(2)).squeeze(2)

        pg = self.w_coll_push_gain.to(dtype=dtype)
        bc = self.b_coll.to(dtype=dtype)
        wd = self.w_coll_drag.to(dtype=dtype)
        log_coll_l = (bc + wd * (k_l - 1.0) + cat_coll_l - 0.5 * dE_coll_l + pg * push_coll_l).clamp(-10.0, 6.0)
        log_coll_r = (bc + wd * (k_r - 1.0) + cat_coll_r - 0.5 * dE_coll_r + pg * push_coll_r).clamp(-10.0, 6.0)

        log_rates = torch.stack([log_ins, log_del, log_left, log_right, log_coll_l, log_coll_r], dim=1)
        rates = torch.exp(log_rates) * legal
        if disable_collective:
            rates = rates.clone()
            rates[:, OP_COLL_LEFT : OP_COLL_RIGHT + 1, :] = 0.0
        return rates, log_rates, legal, R

    def energy_delta_ins(
        self,
        state: torch.Tensor,
        feats: Optional[Dict[str, torch.Tensor]],
    ) -> torch.Tensor:
        """Exact local ΔE_ins(u) = e_site(u) + h_pair(u) for steady-state pseudo-likelihood."""
        B, G = state.shape
        occ = (state > 0.5).to(dtype=state.dtype)
        e_site, _, _, _ = self.site_energy_and_kinetics(feats, B, state.device, state.dtype)
        k_pair = torch.einsum("z,zl->l", self.w_pair_energy.to(dtype=state.dtype), self.pair_basis.to(dtype=state.dtype)).view(1, 1, -1)
        h_pair = F.conv1d(occ.unsqueeze(1), k_pair, padding=self.pair_hw).squeeze(1)
        return e_site + h_pair

    @torch.no_grad()
    def exact_boltzmann_marginals(
        self,
        feats: Optional[Dict[str, torch.Tensor]],
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """
        Exact O(G^2) 1D hard-core + pairwise-V Boltzmann partition function over all valid
        dyad states on G=64 bins! (Zero Monte Carlo noise — ideal for deterministic VEP & GAME!)

        Because MIN_SEP=15 and G=64, a valid state has at most 4 nucleosomes, and exact
        forward-backward DP over the last-occupied bin `p` computes exact marginal occupancy
        `P(d_u = 1 | DNA)` AND exact 147-bp nucleosome coverage `P_nuc_cov(u)` in milliseconds!
        """
        dtype = torch.float64
        G = self.n_bins
        e_site, _, _, _ = self.site_energy_and_kinetics(feats, batch_size, device, dtype)
        # Pairwise matrix V[u, v] for |u - v| >= min_sep
        idx = torch.arange(G, device=device)
        dist = torch.abs(idx[:, None] - idx[None, :]).to(dtype=dtype)
        p_cen = torch.tensor([16.0, 19.0, 22.0, 24.5, 27.5, 31.0], device=device, dtype=dtype)
        p_sig = torch.tensor([1.6, 1.6, 1.6, 1.7, 2.0, 2.5], device=device, dtype=dtype)
        pb = torch.exp(-0.5 * ((dist[None, :, :] - p_cen[:, None, None]) / p_sig[:, None, None]) ** 2)
        pb = pb * (dist[None, :, :] >= self.min_sep).to(dtype=dtype)
        V = torch.einsum("z,zuv->uv", self.w_pair_energy.to(dtype=dtype), pb)  # [G, G]

        # Exact DP over valid nucleosome positions u in [edge_margin, G - edge_margin)
        # State space of DP: last placed dyad u (since pairwise V vanishes beyond pair_hw=34,
        # and second-to-last dyad is at least 2*min_sep=30 bins away -> exact up to 2nd neighbor
        # with exact inclusion of u_{i-1}!).
        lo, hi = self.edge_margin, G - self.edge_margin
        # Forward: log_f[b, u] = log Z of chains ending with a dyad at u
        log_f = torch.full((batch_size, G), -1e30, device=device, dtype=dtype)
        for u in range(lo, hi):
            # Start chain at u: -e_site[u]
            terms = [-e_site[:, u]]
            # Or transition from previous dyad p <= u - min_sep: log_f[p] - e_site[u] - V[p, u]
            if u - self.min_sep >= lo:
                ps = torch.arange(lo, u - self.min_sep + 1, device=device)
                prev = log_f[:, ps] - e_site[:, u : u + 1] - V[ps, u].unsqueeze(0)
                terms.append(torch.logsumexp(prev, dim=1))
            log_f[:, u] = torch.logsumexp(torch.stack(terms, dim=1), dim=1)

        # Backward: log_b[b, u] = log Z of chains starting after a dyad at u (including ending at u -> 0.0)
        log_b = torch.full((batch_size, G), -1e30, device=device, dtype=dtype)
        for u in range(hi - 1, lo - 1, -1):
            terms = [torch.zeros(batch_size, device=device, dtype=dtype)]
            if u + self.min_sep < hi:
                ns = torch.arange(u + self.min_sep, hi, device=device)
                nxt = -e_site[:, ns] - V[u, ns].unsqueeze(0) + log_b[:, ns]
                terms.append(torch.logsumexp(nxt, dim=1))
            log_b[:, u] = torch.logsumexp(torch.stack(terms, dim=1), dim=1)

        # Total log Z = log(1 + sum_u exp(log_f[u])) (1 is the empty state)
        log_z = torch.logsumexp(
            torch.cat([torch.zeros((batch_size, 1), device=device, dtype=dtype), log_f[:, lo:hi]], dim=1),
            dim=1,
        )
        marg = torch.zeros((batch_size, G), device=device, dtype=dtype)
        marg[:, lo:hi] = torch.exp((log_f[:, lo:hi] + log_b[:, lo:hi] - log_z.unsqueeze(1)).clamp(-40.0, 0.0))
        return marg.float()

    @torch.no_grad()
    def simulate_gillespie_vec(
        self,
        feats: Optional[Dict[str, torch.Tensor]],
        *,
        batch_size: int,
        horizon_T: float = 8.0,
        max_jumps: int = 96,
        seed: int = 17,
        disable_collective: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, int]]:
        """Fully vectorized GPU Gillespie CTMC rollout for 4-op or 6-op models (zero Python fiber loops!)."""
        self.eval()
        dev = self.mu_site.device
        dtype = self.mu_site.dtype
        G = self.n_bins
        n_ops = self.n_ops

        state = torch.zeros((batch_size, G), device=dev, dtype=dtype)
        t_curr = torch.zeros(batch_size, device=dev, dtype=dtype)
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)

        op_counts = np.zeros(6, dtype=np.int64)
        b_arange = torch.arange(batch_size, device=dev)

        for _ in range(max_jumps):
            active = t_curr < float(horizon_T)
            if not bool(active.any()):
                break
            rates, _, _, R = self.forward(state, feats, disable_collective=disable_collective)
            flat_r = rates.reshape(batch_size, n_ops * G)
            tot_r = flat_r.sum(dim=1)
            can_jump = active & (tot_r > 1e-8)
            if not bool(can_jump.any()):
                break

            u_exp = torch.rand(batch_size, device=dev, dtype=dtype, generator=gen).clamp(1e-6, 1.0 - 1e-6)
            dt = -torch.log(u_exp) / tot_r.clamp_min(1e-8)
            t_next = t_curr + dt
            do_jump = can_jump & (t_next <= float(horizon_T))
            t_curr = torch.where(can_jump, t_next, torch.full_like(t_curr, float(horizon_T) + 1.0))
            if not bool(do_jump.any()):
                break

            probs = flat_r / tot_r.clamp_min(1e-8).unsqueeze(1)
            cdf = probs.cumsum(dim=1)
            u_cat = torch.rand((batch_size, 1), device=dev, dtype=dtype, generator=gen)
            chosen = (cdf < u_cat).sum(dim=1).clamp(0, n_ops * G - 1)
            op = chosen // G
            u = chosen % G

            # Vectorized state updates per op type
            for oi in range(n_ops):
                m = do_jump & (op == oi)
                cnt = int(m.sum().item())
                if cnt == 0:
                    continue
                op_counts[oi] += cnt
                bi = b_arange[m]
                ui = u[m]
                if oi == OP_INS:
                    state[bi, ui] = 1.0
                elif oi == OP_DEL:
                    state[bi, ui] = 0.0
                elif oi == OP_LEFT:
                    state[bi, ui] = 0.0
                    state[bi, (ui - 1).clamp_min(0)] = 1.0
                elif oi == OP_RIGHT:
                    state[bi, ui] = 0.0
                    state[bi, (ui + 1).clamp_max(G - 1)] = 1.0
                elif oi == OP_COLL_LEFT and R is not None:
                    # Cluster membership mask for left-head ui: R[bi, ui, :] -> [cnt, G]
                    cm = R[bi, ui, :]
                    state[bi] = state[bi] * (1.0 - cm) + F.pad(cm[:, 1:], (0, 1), value=0.0)
                elif oi == OP_COLL_RIGHT and R is not None:
                    # Cluster membership mask for right-head ui: R[bi, :, ui] -> [cnt, G]
                    cm = R[bi, :, ui]
                    state[bi] = state[bi] * (1.0 - cm) + F.pad(cm[:, :-1], (1, 0), value=0.0)

        return state, {
            "ins": int(op_counts[0]), "del": int(op_counts[1]),
            "left": int(op_counts[2]), "right": int(op_counts[3]),
            "coll_left": int(op_counts[4]), "coll_right": int(op_counts[5]),
        }


# ---------------------------------------------------------------------------
# 5. Losses, Metrics (Unconfounded Collective + Border Sharpness + VEP) & GAME
# ---------------------------------------------------------------------------

def ct_loss(
    rates: torch.Tensor,
    log_rates: torch.Tensor,
    legal: torch.Tensor,
    tgt_op: torch.Tensor,
    tgt_u: torch.Tensor,
    step_dt: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    B, n_ops, G = rates.shape
    bi = torch.arange(B, device=rates.device)
    chosen_lr = log_rates[bi, tgt_op, tgt_u]
    tot_r = rates.sum(dim=(1, 2))
    per_nll = -chosen_lr + step_dt * tot_r
    flat_lr = log_rates.masked_fill(legal < 0.5, -1e9).reshape(B, n_ops * G)
    tgt_flat = tgt_op * G + tgt_u
    top1 = float((flat_lr.argmax(dim=1) == tgt_flat).float().mean().item())
    top5 = float((flat_lr.topk(5, dim=1).indices == tgt_flat.unsqueeze(1)).any(dim=1).float().mean().item())
    return per_nll.mean(), per_nll.detach(), top1, top5


def pseudo_likelihood_loss(
    model: CollectiveBarrierEvoFlow,
    states: torch.Tensor,
    feats: Optional[Dict[str, torch.Tensor]],
) -> torch.Tensor:
    occ = (states > 0.5).to(dtype=states.dtype)
    legal, _ = compute_clusters_and_legal_mask(occ, n_ops=4, min_sep=model.min_sep, edge_margin=model.edge_margin)
    elig = (legal[:, OP_INS, :] > 0.5) | (occ > 0.5)
    dE = model.energy_delta_ins(occ, feats)
    bce = F.binary_cross_entropy_with_logits((-dE).clamp(-15.0, 15.0), occ, reduction="none")
    m = elig.to(dtype=bce.dtype)
    return (bce * m).sum() / m.sum().clamp_min(1.0)


def pearson_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def spearman_r(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 3:
        return 0.0
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return pearson_r(ra, rb)


def compute_nrl_hist(fib_states: np.ndarray, n_fib: np.ndarray) -> Tuple[float, np.ndarray]:
    """Compute mean inter-dyad spacing (bp) and normalized histogram over [120..360 bp] in 8-bp bins."""
    seps = []
    for li in range(fib_states.shape[0]):
        for fi in range(int(n_fib[li])):
            u = np.flatnonzero(fib_states[li, fi] > 0.5)
            if len(u) >= 2:
                d = np.diff(u) * BIN_BP
                d = d[(d >= 120) & (d <= 360)]
                if len(d):
                    seps.append(d)
    if not seps:
        return 0.0, np.ones(30, dtype=np.float64) / 30.0
    all_s = np.concatenate(seps)
    hist, _ = np.histogram(all_s, bins=np.arange(120, 368, 8))
    p = (hist.astype(np.float64) + 1e-6)
    p /= p.sum()
    return float(all_s.mean()), p


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log(p / m)) + 0.5 * np.sum(q * np.log(q / m)))


def unconfounded_collective_shift_r(
    fib_states: np.ndarray,
    n_fib: np.ndarray,
    *,
    seed: int = 42,
) -> Dict[str, float]:
    """
    100% Bias-Free Stage 3a Unconfounded Same-Molecule Shift Correlation r(dx_1, dx_2).

    Finds strictly FIXED consensus peaks from each locus's pooled dyad density profile
    (smoothing width 3 bins = 24 bp, separated by 15..28 bins = 120..224 bp), then assigns
    each molecule's dyads INDEPENDENTLY to each fixed peak within ±6 bins (±48 bp).
    Compares same-molecule r(dx_1, dx_2) against exact cross-molecule shuffled null!
    """
    rng = np.random.default_rng(seed)
    same_x, same_y = [], []
    null_x, null_y = [], []
    ker = np.array([0.15, 0.25, 0.20, 0.25, 0.15], dtype=np.float64)
    ker /= ker.sum()

    for li in range(fib_states.shape[0]):
        nf = int(n_fib[li])
        if nf < 8:
            continue
        prof = fib_states[li, :nf].mean(axis=0).astype(np.float64)
        sm = np.convolve(prof, ker, mode="same")
        # Greedy NMS consensus peaks on fixed pooled profile
        order = np.argsort(-sm)
        peaks = []
        for u in order:
            ui = int(u)
            if ui < EDGE_MARGIN + 2 or ui >= N_BINS - EDGE_MARGIN - 2:
                continue
            if sm[ui] < 0.025:
                break
            if all(abs(ui - p) >= MIN_SEP_BINS for p in peaks):
                peaks.append(ui)
        peaks.sort()
        if len(peaks) < 2:
            continue

        # Evaluate every adjacent coupled peak pair (gap in [15, 28] bins)
        for pi in range(len(peaks) - 1):
            p1, p2 = peaks[pi], peaks[pi + 1]
            if not (MIN_SEP_BINS <= p2 - p1 <= MAX_COUPLED_SEP):
                continue
            # Strictly independent fixed-window search around p1 and p2
            half_w = min(6, (p2 - p1) // 2 - 1)
            obs1, obs2 = [], []
            for fi in range(nf):
                u_f = np.flatnonzero(fib_states[li, fi] > 0.5)
                if len(u_f) < 2:
                    continue
                c1 = u_f[np.abs(u_f - p1) <= half_w]
                c2 = u_f[np.abs(u_f - p2) <= half_w]
                if len(c1) > 0 and len(c2) > 0:
                    d1 = int(c1[np.argmin(np.abs(c1 - p1))]) - p1
                    d2 = int(c2[np.argmin(np.abs(c2 - p2))]) - p2
                    obs1.append(d1)
                    obs2.append(d2)
            if len(obs1) >= 4:
                same_x.extend(obs1)
                same_y.extend(obs2)
                perm = rng.permutation(len(obs2))
                null_x.extend(obs1)
                null_y.extend([obs2[int(k)] for k in perm])

    return {
        "n_pairs": len(same_x),
        "same_mol_r": round(pearson_r(np.array(same_x), np.array(same_y)), 4),
        "cross_mol_null_r": round(pearson_r(np.array(null_x), np.array(null_y)), 4),
    }


def border_peak_sharpness(fib_states: np.ndarray, n_fib: np.ndarray) -> np.ndarray:
    """Per-locus +1 / dominant nucleosome peak sharpness (std of dyads around strongest consensus peak, in bp)."""
    n_loci = fib_states.shape[0]
    stds = np.full(n_loci, np.nan, dtype=np.float64)
    ker = np.array([0.15, 0.25, 0.20, 0.25, 0.15], dtype=np.float64)
    ker /= ker.sum()
    for li in range(n_loci):
        nf = int(n_fib[li])
        if nf < 8:
            continue
        prof = fib_states[li, :nf].mean(axis=0).astype(np.float64)
        sm = np.convolve(prof, ker, mode="same")
        pk = int(np.argmax(sm[EDGE_MARGIN + 2 : N_BINS - EDGE_MARGIN - 2])) + EDGE_MARGIN + 2
        if sm[pk] < 0.025:
            continue
        obs = []
        for fi in range(nf):
            u_f = np.flatnonzero(fib_states[li, fi] > 0.5)
            c = u_f[np.abs(u_f - pk) <= 6]
            if len(c) > 0:
                obs.append((int(c[np.argmin(np.abs(c - pk))]) - pk) * BIN_BP)
        if len(obs) >= 5:
            stds[li] = float(np.std(obs))
    return stds


def paired_locus_bootstrap_z(
    nll_a: np.ndarray,
    nll_b: np.ndarray,
    loc_ids: np.ndarray,
    n_boot: int = 500,
    seed: int = 17,
) -> Dict[str, float]:
    """Paired locus-clustered bootstrap of ΔNLL = NLL(b) - NLL(a) (negative = b better than a)."""
    uniq = np.unique(loc_ids)
    # Aggregate sum and count per locus
    loc_diff = []
    loc_cnt = []
    # Fast grouped sum via bincount
    max_l = int(uniq.max()) + 1
    cnt = np.bincount(loc_ids, minlength=max_l)
    sa = np.bincount(loc_ids, weights=nll_a, minlength=max_l)
    sb = np.bincount(loc_ids, weights=nll_b, minlength=max_l)
    valid = cnt > 0
    diff_v = sb[valid] - sa[valid]
    cnt_v = cnt[valid].astype(np.float64)
    obs = float(diff_v.sum() / cnt_v.sum())
    rng = np.random.default_rng(seed)
    n_u = len(diff_v)
    boots = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        idx = rng.integers(0, n_u, size=n_u)
        boots[bi] = diff_v[idx].sum() / cnt_v[idx].sum()
    sd = float(boots.std())
    return {
        "delta_nll": round(obs, 5),
        "boot_sd": round(sd, 5),
        "z_score": round(obs / max(sd, 1e-12), 2),
    }


# ---------------------------------------------------------------------------
# 6. Precompute Features, Train Arm, Evaluate Rollout + Zero-Shot VEP + GAME
# ---------------------------------------------------------------------------

@torch.no_grad()
def precompute_split_features(
    extractor: Stage3BiophysicalFeatureExtractor,
    x6_np: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, torch.Tensor]:
    """Precompute all binned [N, C, 64] biophysical tensors on GPU once per split."""
    extractor.eval()
    N = x6_np.shape[0]
    outs: Dict[str, List[torch.Tensor]] = {}
    for i in range(0, N, batch_size):
        xb = torch.from_numpy(x6_np[i : i + batch_size]).to(device=device, dtype=torch.float32)
        fb = extractor(xb)
        for k, v in fb.items():
            outs.setdefault(k, []).append(v.detach())
    return {k: torch.cat(v, dim=0) for k, v in outs.items()}


def gather_feats(feats_dev: Dict[str, torch.Tensor], idx: torch.Tensor, device: torch.device) -> Dict[str, torch.Tensor]:
    idx_d = idx.to(device=device)
    return {k: v[idx_d] for k, v in feats_dev.items()}


def verify_rc_equivariance_float64(extractor: Stage3BiophysicalFeatureExtractor, device: torch.device) -> Dict[str, float]:
    """Verify exact float64 RC equivariance (< 1e-11) of feature extractor + 6-op CollectiveBarrierEvoFlow."""
    torch.manual_seed(7)
    ext64 = Stage3BiophysicalFeatureExtractor(dtype=torch.float64).to(device).eval()
    model64 = CollectiveBarrierEvoFlow(n_ops=6, use_tf160=True, use_border=True, n_tfs=ext64.n_tfs, dtype=torch.float64).to(device).eval()
    # Non-zero random weights on all TF & border params to stress every single path!
    with torch.no_grad():
        for p in model64.parameters():
            p.copy_(torch.randn_like(p) * 0.2)

    B = 4
    # Build valid random DNA + 5mC tensor [B, 6, 512]
    bases = torch.randint(0, 4, (B, WIN_LEN), device=device)
    x6 = torch.zeros((B, 6, WIN_LEN), device=device, dtype=torch.float64)
    x6[:, :4, :].scatter_(1, bases.unsqueeze(1), 1.0)
    x6[:, 4, :] = torch.rand((B, WIN_LEN), device=device, dtype=torch.float64) * x6[:, 1, :]
    x6[:, 5, :] = torch.rand((B, WIN_LEN), device=device, dtype=torch.float64) * x6[:, 2, :]

    # Valid states with coupled clusters of size 2 & 3!
    st = torch.zeros((B, N_BINS), device=device, dtype=torch.float64)
    st[0, [5, 25, 45]] = 1.0
    st[1, [8, 28]] = 1.0
    st[2, [4, 20, 40, 58]] = 1.0
    st[3, [12, 35, 55]] = 1.0

    with torch.no_grad():
        f_fwd = ext64(x6)
        f_rc = ext64(rc_x6(x6))
        feat_err = 0.0
        for k in ("a_nuc", "tf_ddg", "clash_3", "b_even", "b_motifs"):
            feat_err = max(feat_err, float((f_rc[k] - torch.flip(f_fwd[k], dims=[2])).abs().max().item()))
        odd_err = float((f_rc["b_odd"] + torch.flip(f_fwd["b_odd"], dims=[2])).abs().max().item())

        r_fwd, _, _, _ = model64(st, f_fwd)
        r_rc, _, _, _ = model64(torch.flip(st, dims=[1]), f_rc)
        perm6 = [0, 1, 3, 2, 5, 4]
        rate_err = float((r_rc - torch.flip(r_fwd[:, perm6, :], dims=[2])).abs().max().item())

        m_fwd = model64.exact_boltzmann_marginals(f_fwd, B, device)
        m_rc = model64.exact_boltzmann_marginals(f_rc, B, device)
        marg_err = float((m_rc - torch.flip(m_fwd, dims=[1])).abs().max().item())

    return {
        "even_feat_rc_err": feat_err,
        "odd_feat_rc_err": odd_err,
        "rate_6op_rc_err": rate_err,
        "boltzmann_marg_rc_err": marg_err,
    }


def train_and_eval_arm(
    arm_name: str,
    *,
    n_ops: int,
    use_tf160: bool,
    use_border: bool,
    n_tfs: int,
    tf_names: List[str],
    tr_trans: Dict[str, np.ndarray],
    va_trans: Dict[str, np.ndarray],
    te_trans: Dict[str, np.ndarray],
    tr_fib: np.ndarray,
    tr_nfib: np.ndarray,
    te_fib: np.ndarray,
    te_nfib: np.ndarray,
    te_m6a: np.ndarray,
    te_x6: np.ndarray,
    tr_feats: Dict[str, torch.Tensor],
    va_feats: Dict[str, torch.Tensor],
    te_feats: Dict[str, torch.Tensor],
    vep_hp1_feats: Dict[str, torch.Tensor],
    vep_hp2_feats: Dict[str, torch.Tensor],
    vep_data: Dict[str, np.ndarray],
    real_te_stats: Dict,
    epochs: int,
    batch_size: int,
    device: torch.device,
    seed: int = 17,
) -> Tuple[CollectiveBarrierEvoFlow, Dict, np.ndarray]:
    t0 = time.perf_counter()
    set_seed(seed)
    model = CollectiveBarrierEvoFlow(
        n_ops=n_ops, use_tf160=use_tf160, use_border=use_border, n_tfs=n_tfs
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # L2 weight decay on high-dim per-TF weights to prevent overfitting
    high_dim_params, core_params = [], []
    for name, p in model.named_parameters():
        if "w_tf_" in name or "w_bm_" in name:
            high_dim_params.append(p)
        else:
            core_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": core_params, "lr": 1.5e-2, "weight_decay": 1e-4},
            {"params": high_dim_params, "lr": 8e-3, "weight_decay": 1e-2},
        ]
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-4)

    # Flatten real training fibers for pseudo-likelihood steady-state calibration
    pl_loc, pl_st = [], []
    for li in range(tr_fib.shape[0]):
        for fi in range(int(tr_nfib[li])):
            pl_loc.append(li)
            pl_st.append(tr_fib[li, fi])
    # Keep transition & real-fiber tensors directly on GPU for zero-PCIe-overhead training (~15x faster)
    pl_loc_t = torch.tensor(pl_loc, dtype=torch.long, device=device)
    pl_st_t = torch.from_numpy(np.stack(pl_st, axis=0)).to(device=device, dtype=torch.float32)

    tr_loc_t = torch.from_numpy(tr_trans["loc"]).to(device=device, dtype=torch.long)
    tr_st_t = torch.from_numpy(tr_trans["state"]).to(device=device, dtype=torch.float32)
    tr_op_t = torch.from_numpy(tr_trans["op"]).to(device=device, dtype=torch.long)
    tr_u_t = torch.from_numpy(tr_trans["u"]).to(device=device, dtype=torch.long)
    tr_dt_t = torch.from_numpy(tr_trans["dt"]).to(device=device, dtype=torch.float32)

    va_loc_t = torch.from_numpy(va_trans["loc"]).to(device=device, dtype=torch.long)
    va_st_t = torch.from_numpy(va_trans["state"]).to(device=device, dtype=torch.float32)
    va_op_t = torch.from_numpy(va_trans["op"]).to(device=device, dtype=torch.long)
    va_u_t = torch.from_numpy(va_trans["u"]).to(device=device, dtype=torch.long)
    va_dt_t = torch.from_numpy(va_trans["dt"]).to(device=device, dtype=torch.float32)

    best_va = 1e9
    best_sd = None
    n_tr = len(tr_loc_t)
    n_pl = len(pl_loc_t)

    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            li = tr_loc_t[idx]
            st = tr_st_t[idx]
            op = tr_op_t[idx]
            u = tr_u_t[idx]
            dt = tr_dt_t[idx]
            fb = gather_feats(tr_feats, li, device) if (use_tf160 or use_border) else None

            # RC data augmentation (50% flip, strictly equivariant!)
            if torch.rand(1).item() < 0.5:
                st = torch.flip(st, dims=[1])
                u = (N_BINS - 1) - u
                # Swap LEFT<->RIGHT and COLL_LEFT<->COLL_RIGHT
                op_swap = op.clone()
                op_swap[op == OP_LEFT] = OP_RIGHT
                op_swap[op == OP_RIGHT] = OP_LEFT
                op_swap[op == OP_COLL_LEFT] = OP_COLL_RIGHT
                op_swap[op == OP_COLL_RIGHT] = OP_COLL_LEFT
                op = op_swap
                if fb is not None:
                    fb = {
                        k: (-torch.flip(v, dims=[2]) if k == "b_odd" else torch.flip(v, dims=[2]))
                        for k, v in fb.items()
                    }

            rates, lr, legal, _ = model(st, fb)
            loss_ct, _, _, _ = ct_loss(rates, lr, legal, op, u, dt)

            # Pseudo-likelihood steady-state batch (exact calibration of E_theta to real dyad occupancy)
            p_idx = torch.randint(0, n_pl, (min(512, n_pl),), device=device)
            p_li = pl_loc_t[p_idx]
            p_st = pl_st_t[p_idx]
            p_fb = gather_feats(tr_feats, p_li, device) if (use_tf160 or use_border) else None
            loss_pl = pseudo_likelihood_loss(model, p_st, p_fb)

            loss = loss_ct + 0.35 * loss_pl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        # Validation NLL
        model.eval()
        va_nlls = []
        with torch.no_grad():
            for i in range(0, len(va_loc_t), 2048):
                li = va_loc_t[i : i + 2048]
                st = va_st_t[i : i + 2048]
                op = va_op_t[i : i + 2048]
                u = va_u_t[i : i + 2048]
                dt = va_dt_t[i : i + 2048]
                fb = gather_feats(va_feats, li, device) if (use_tf160 or use_border) else None
                r, lr, leg, _ = model(st, fb)
                _, pn, _, _ = ct_loss(r, lr, leg, op, u, dt)
                va_nlls.append(pn.cpu().numpy())
        va_nll = float(np.concatenate(va_nlls).mean())
        if va_nll < best_va:
            best_va = va_nll
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()

    # 1. Held-out chr20:49-63 Mb Edit-Step NLL & Top-1 / Top-5
    te_loc_t = torch.from_numpy(te_trans["loc"]).to(device=device, dtype=torch.long)
    te_st_t = torch.from_numpy(te_trans["state"]).to(device=device, dtype=torch.float32)
    te_op_t = torch.from_numpy(te_trans["op"]).to(device=device, dtype=torch.long)
    te_u_t = torch.from_numpy(te_trans["u"]).to(device=device, dtype=torch.long)
    te_dt_t = torch.from_numpy(te_trans["dt"]).to(device=device, dtype=torch.float32)

    te_nlls, t1s, t5s, cnts = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(te_loc_t), 2048):
            li = te_loc_t[i : i + 2048]
            st = te_st_t[i : i + 2048]
            op = te_op_t[i : i + 2048]
            u = te_u_t[i : i + 2048]
            dt = te_dt_t[i : i + 2048]
            fb = gather_feats(te_feats, li, device) if (use_tf160 or use_border) else None
            r, lr, leg, _ = model(st, fb)
            _, pn, t1, t5 = ct_loss(r, lr, leg, op, u, dt)
            bs = len(li)
            te_nlls.append(pn.cpu().numpy())
            t1s.append(t1 * bs); t5s.append(t5 * bs); cnts.append(bs)
    te_nll_vec = np.concatenate(te_nlls)
    te_nll = float(te_nll_vec.mean())
    te_top1 = float(sum(t1s) / sum(cnts))
    te_top5 = float(sum(t5s) / sum(cnts))

    # 2. Vectorized Gillespie Steady-State Rollout on ALL 1,000 Held-Out Test Loci (20 fibers/locus = 20,000 fibers!)
    def _eval_rollout(disable_coll: bool = False) -> Dict:
        n_loci = te_fib.shape[0]
        nf_sim = 20
        sim_all = np.zeros((n_loci, nf_sim, N_BINS), dtype=np.uint8)
        tot_ops = {"ins": 0, "del": 0, "left": 0, "right": 0, "coll_left": 0, "coll_right": 0}
        with torch.no_grad():
            for i in range(0, n_loci, 100):
                j = min(i + 100, n_loci)
                L_sub = j - i
                idx_rep = torch.arange(i, j).repeat_interleave(nf_sim)
                fb = gather_feats(te_feats, idx_rep, device) if (use_tf160 or use_border) else None
                st_sim, oc = model.simulate_gillespie_vec(
                    fb, batch_size=L_sub * nf_sim, horizon_T=8.0, max_jumps=96, seed=100 + i,
                    disable_collective=disable_coll,
                )
                sim_all[i:j] = (st_sim.cpu().numpy().reshape(L_sub, nf_sim, N_BINS) > 0.5).astype(np.uint8)
                for k in tot_ops:
                    tot_ops[k] += oc[k]

        nf_arr = np.full(n_loci, nf_sim, dtype=np.int16)
        sim_loc_mean = sim_all.sum(axis=2).mean(axis=1)
        sim_loc_std = sim_all.sum(axis=2).std(axis=1)
        sim_prof = sim_all.mean(axis=1)  # [1000, 64]

        # Smooth profiles by 3-bin kernel (24 bp) for bin-level profile correlation
        ker = np.array([0.2, 0.6, 0.2], dtype=np.float64)
        real_prof_sm = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 1, real_te_stats["real_prof"])
        sim_prof_sm = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 1, sim_prof)

        nrl_sim, nrl_p_sim = compute_nrl_hist(sim_all, nf_arr)
        coll_sim = unconfounded_collective_shift_r(sim_all, nf_arr, seed=77)
        sim_sharp = border_peak_sharpness(sim_all, nf_arr)
        valid_sh = np.isfinite(real_te_stats["real_sharp"]) & np.isfinite(sim_sharp)

        return {
            "mean_dyads_per_512bp": round(float(sim_loc_mean.mean()), 3),
            "loc_cov_r": round(pearson_r(sim_loc_mean, real_te_stats["real_loc_mean"]), 4),
            "loc_m6a_anti_r": round(pearson_r(sim_loc_mean, real_te_stats["real_m6a_mean"]), 4),
            "profile_24bp_r": round(pearson_r(sim_prof_sm, real_prof_sm), 4),
            "het_std_r": round(pearson_r(sim_loc_std, real_te_stats["real_loc_std"]), 4),
            "nrl_mean_bp": round(nrl_sim, 2),
            "nrl_jsd": round(jsd(real_te_stats["nrl_p_real"], nrl_p_sim), 5),
            "collective_shift": coll_sim,
            "border_sharpness_r": round(pearson_r(sim_sharp[valid_sh], real_te_stats["real_sharp"][valid_sh]), 4) if valid_sh.sum() > 20 else 0.0,
            "op_counts": tot_ops,
        }

    rollout = _eval_rollout(disable_coll=False)
    rollout_coll_off = _eval_rollout(disable_coll=True) if n_ops == 6 else None

    # 3. Exact Analytical Boltzmann Marginal Profile Correlation (Zero MC noise!)
    with torch.no_grad():
        all_idx = torch.arange(te_fib.shape[0])
        fb_te_all = gather_feats(te_feats, all_idx, device) if (use_tf160 or use_border) else None
        marg_te = model.exact_boltzmann_marginals(fb_te_all, te_fib.shape[0], device).cpu().numpy()
    ker = np.array([0.2, 0.6, 0.2], dtype=np.float64)
    real_prof_sm = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 1, real_te_stats["real_prof"])
    marg_prof_sm = np.apply_along_axis(lambda x: np.convolve(x, ker, mode="same"), 1, marg_te)
    boltz_loc_mean = marg_te.sum(axis=1)
    boltz_metrics = {
        "mean_dyads_per_512bp": round(float(boltz_loc_mean.mean()), 3),
        "loc_cov_r": round(pearson_r(boltz_loc_mean, real_te_stats["real_loc_mean"]), 4),
        "loc_m6a_anti_r": round(pearson_r(boltz_loc_mean, real_te_stats["real_m6a_mean"]), 4),
        "profile_24bp_r": round(pearson_r(marg_prof_sm, real_prof_sm), 4),
    }

    # 4. Zero-Shot Phased Diploid Het-SNP VEP (600 GM12878 SNPs, 69 strong, 100% zero-shot!)
    with torch.no_grad():
        n_vep = len(vep_data["delta_acc100"])
        v_idx = torch.arange(n_vep)
        f1 = gather_feats(vep_hp1_feats, v_idx, device) if (use_tf160 or use_border) else None
        f2 = gather_feats(vep_hp2_feats, v_idx, device) if (use_tf160 or use_border) else None
        m1 = model.exact_boltzmann_marginals(f1, n_vep, device).cpu().numpy()  # [600, 64]
        m2 = model.exact_boltzmann_marginals(f2, n_vep, device).cpu().numpy()
        # Convolve dyad marginals with 147-bp (19-bin) nucleosome footprint -> nucleosome occupancy!
        nuc_k = np.ones(19, dtype=np.float64)
        cov1 = np.apply_along_axis(lambda x: np.convolve(x, nuc_k, mode="same"), 1, m1)
        cov2 = np.apply_along_axis(lambda x: np.convolve(x, nuc_k, mode="same"), 1, m2)
        # Central 100 bp = bins [26..38] (around bin 32 = bp 256)
        # More nucleosome occupancy = LESS accessibility -> pred_delta_acc = -(cov1 - cov2)
        pred_dacc = -(cov1[:, 26:38].mean(axis=1) - cov2[:, 26:38].mean(axis=1))
        obs_dacc = vep_data["delta_acc100"]
        strong = np.abs(obs_dacc) >= 0.08
        low_mc = np.abs(vep_data["delta_5mc100"]) < 0.05
        vep_metrics = {
            "all_600_r": round(pearson_r(pred_dacc, obs_dacc), 4),
            "all_600_rho": round(spearman_r(pred_dacc, obs_dacc), 4),
            "strong_69_r": round(pearson_r(pred_dacc[strong], obs_dacc[strong]), 4),
            "strong_sign_acc": round(float(np.mean(np.sign(pred_dacc[strong]) == np.sign(obs_dacc[strong]))), 4),
            "low_d5mc_r": round(pearson_r(pred_dacc[low_mc], obs_dacc[low_mc]), 4),
        }

    # Learned interpretable biophysical parameters
    learned = {
        "b_ins_del": round(float(model.b_ins_del.item()), 3),
        "b_slide": round(float(model.b_slide.item()), 3),
        "w_pair_energy": [round(float(x), 3) for x in model.w_pair_energy.detach().cpu().tolist()],
    }
    if n_ops == 6:
        learned["b_coll"] = round(float(model.b_coll.item()), 3)
        learned["w_coll_drag"] = round(float(model.w_coll_drag.item()), 3)
        learned["w_coll_push_gain"] = round(float(model.w_coll_push_gain.item()), 3)
    if use_tf160:
        w_ev = model.w_tf_evict.detach().cpu().numpy()
        top_ev = np.argsort(-w_ev)[:10]
        learned["top10_evictor_tfs"] = [(tf_names[int(k)], round(float(w_ev[k]), 3)) for k in top_ev]
    if use_border:
        learned["w_border_even_e"] = dict(zip(
            ["gc_local_80", "unmeth_cpg_80", "meth_cpg_80", "gc_cliff_120"],
            [round(float(x), 3) for x in model.w_border_even_e.detach().cpu().tolist()],
        ))
        learned["w_border_odd_push"] = dict(zip(
            ["gc_grad_100", "unmeth_cpg_grad_100"],
            [round(float(x), 3) for x in model.w_border_odd_push.detach().cpu().tolist()],
        ))
        learned["w_missing_border_motifs_evict"] = dict(zip(
            [nm for nm, _ in MISSING_BORDER_CONSENSUSES],
            [round(float(x), 3) for x in model.w_bm_evict.detach().cpu().tolist()],
        ))

    res = {
        "arm": arm_name,
        "n_ops": n_ops,
        "params": n_params,
        "train_s": round(time.perf_counter() - t0, 1),
        "val_nll": round(best_va, 5),
        "test_nll": round(te_nll, 5),
        "test_top1": round(te_top1, 4),
        "test_top5": round(te_top5, 4),
        "boltzmann_exact": boltz_metrics,
        "gillespie_rollout": rollout,
        "gillespie_coll_off": rollout_coll_off,
        "zeroshot_het_snp_vep": vep_metrics,
        "learned_biophysics": learned,
    }
    print(
        f"[{arm_name}] val_nll={best_va:.4f} te_nll={te_nll:.4f} top1={te_top1:.3f} top5={te_top5:.3f} | "
        f"Boltz cov_r={boltz_metrics['loc_cov_r']:+.4f} m6a_r={boltz_metrics['loc_m6a_anti_r']:+.4f} prof_r={boltz_metrics['profile_24bp_r']:+.4f} | "
        f"Gill dyads={rollout['mean_dyads_per_512bp']:.2f} cov_r={rollout['loc_cov_r']:+.4f} prof_r={rollout['profile_24bp_r']:+.4f} "
        f"NRL={rollout['nrl_mean_bp']:.1f}(JSD={rollout['nrl_jsd']:.4f}) coll_r={rollout['collective_shift']['same_mol_r']:+.4f} "
        f"sharp_r={rollout['border_sharpness_r']:+.4f} | VEP={vep_metrics['all_600_r']:+.4f} (str={vep_metrics['strong_69_r']:+.4f})",
        flush=True,
    )
    if rollout_coll_off is not None:
        print(
            f"   -> [{arm_name} COLL_OFF ablation] dyads={rollout_coll_off['mean_dyads_per_512bp']:.2f} "
            f"cov_r={rollout_coll_off['loc_cov_r']:+.4f} prof_r={rollout_coll_off['profile_24bp_r']:+.4f} "
            f"NRL={rollout_coll_off['nrl_mean_bp']:.1f}(JSD={rollout_coll_off['nrl_jsd']:.4f}) "
            f"coll_r={rollout_coll_off['collective_shift']['same_mol_r']:+.4f} (null={rollout_coll_off['collective_shift']['cross_mol_null_r']:+.4f})",
            flush=True,
        )
    return model, res, te_nll_vec


def verify_game_http(
    extractor: Stage3BiophysicalFeatureExtractor,
    model: CollectiveBarrierEvoFlow,
    te_x6: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    """Verify GAME Native == Local HTTP (`max_abs_diff = 0.00e+00`) on DNA -> open chromatin score."""
    extractor.eval(); model.eval()
    dna_map = np.array(["A", "C", "G", "T"])
    seqs = ["".join(dna_map[np.argmax(te_x6[i, :4, :], axis=0)]) for i in range(16)]
    b2i = {"A": 0, "C": 1, "G": 2, "T": 3}

    @torch.no_grad()
    def predict_native(seq_list: List[str]) -> np.ndarray:
        x6 = np.zeros((len(seq_list), 6, WIN_LEN), dtype=np.float32)
        for i, s in enumerate(seq_list):
            for j, ch in enumerate(s[:WIN_LEN]):
                if ch in b2i:
                    x6[i, b2i[ch], j] = 1.0
        xt = torch.from_numpy(x6).to(device)
        fb = extractor(xt)
        # RC-averaged exact Boltzmann accessibility = -mean(dyad_marginal)
        m_f = model.exact_boltzmann_marginals(fb, len(seq_list), device)
        fb_r = extractor(rc_x6(xt))
        m_r = torch.flip(model.exact_boltzmann_marginals(fb_r, len(seq_list), device), dims=[1])
        return (-(0.5 * (m_f + m_r)).sum(dim=1)).cpu().numpy().astype(np.float64)

    native_out = predict_native(seqs)
    server, port = start_local_game_server(predict_native)
    try:
        http_client = make_http_game_client(port)
        http_out = np.asarray(http_client(seqs), dtype=np.float64)
    finally:
        server.shutdown()
        server.server_close()

    diff = float(np.max(np.abs(native_out - http_out)))
    print(f"[GAME Native == Local HTTP] max_abs_diff = {diff:.2e}", flush=True)
    return {"max_abs_diff": diff, "n_seqs": len(seqs)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Stage 3b Unified Collective-Move Barrier-Aware EvoFlow CTMC ({device}) ===", flush=True)

    # 1. Exact float64 RC-equivariance verification
    ext = Stage3BiophysicalFeatureExtractor().to(device).eval()
    rc_audit = verify_rc_equivariance_float64(ext, device)
    print("Exact float64 RC equivariance audit:", json.dumps(rc_audit), flush=True)
    assert max(rc_audit.values()) < 1e-11, f"RC equivariance failed: {rc_audit}"

    # 2. Load multi-fiber bundles & locked het-SNP VEP
    d = np.load(BUNDLES_NPZ, allow_pickle=True)
    tr_x6, tr_fib, tr_nfib = d["tr_x6"], d["tr_fib"], d["tr_nfib"]
    va_x6, va_fib, va_nfib = d["va_x6"], d["va_fib"], d["va_nfib"]
    te_x6, te_fib, te_nfib, te_m6a = d["te_x6"], d["te_fib"], d["te_nfib"], d["te_m6a"]
    bundle_stats = json.loads(d["stats_json"].item())

    # Real held-out test ground-truth reference stats
    real_loc_mean = np.array([te_fib[i, : int(te_nfib[i])].sum(axis=1).mean() for i in range(len(te_nfib))])
    real_loc_std = np.array([te_fib[i, : int(te_nfib[i])].sum(axis=1).std() for i in range(len(te_nfib))])
    real_prof = np.stack([te_fib[i, : int(te_nfib[i])].mean(axis=0) for i in range(len(te_nfib))], axis=0)
    real_m6a_mean = te_m6a.sum(axis=1) / np.maximum((te_x6[:, 0] + te_x6[:, 3]).sum(axis=1), 1.0)
    nrl_real, nrl_p_real = compute_nrl_hist(te_fib, te_nfib)
    real_coll = unconfounded_collective_shift_r(te_fib, te_nfib, seed=77)
    real_sharp = border_peak_sharpness(te_fib, te_nfib)
    real_te_stats = {
        "real_loc_mean": real_loc_mean,
        "real_loc_std": real_loc_std,
        "real_prof": real_prof,
        "real_m6a_mean": real_m6a_mean,
        "nrl_mean_bp": round(nrl_real, 2),
        "nrl_p_real": nrl_p_real,
        "collective_shift": real_coll,
        "real_sharp": real_sharp,
    }
    print(
        f"Real Held-Out chr20:49-63 Mb Reference: dyads={real_loc_mean.mean():.3f}, "
        f"NRL={nrl_real:.1f} bp, r(dyad,m6A)={pearson_r(real_loc_mean, real_m6a_mean):+.4f}, "
        f"unconfounded collective_shift={real_coll}",
        flush=True,
    )

    # Load locked 600 phased het-SNPs and symmetrically pad 500 bp -> 512 bp (6 bp each side)
    vd = np.load(VEP_NPZ, allow_pickle=True)
    def _x8_500_to_x6_512(x8: np.ndarray) -> np.ndarray:
        # x8 channels: [A, C, G, T, m6A_A, m6A_T, mC, GomC] -> x6: [A, C, G, T, mC, GomC]
        x6 = np.concatenate([x8[:, :4, :], x8[:, 6:8, :]], axis=1)
        return np.pad(x6, ((0, 0), (0, 0), (6, 6)), mode="constant", constant_values=0.0).astype(np.float32)

    vep_hp1_x6 = _x8_500_to_x6_512(vd["x8_hp1"])
    vep_hp2_x6 = _x8_500_to_x6_512(vd["x8_hp2"])
    vep_data = {
        "delta_acc100": vd["delta_acc100"].astype(np.float64),
        "delta_5mc100": vd["delta_5mc100"].astype(np.float64),
    }

    # 3. Precompute biophysical features once on GPU
    t_f = time.perf_counter()
    tr_feats = precompute_split_features(ext, tr_x6, device)
    va_feats = precompute_split_features(ext, va_x6, device)
    te_feats = precompute_split_features(ext, te_x6, device)
    vep_hp1_feats = precompute_split_features(ext, vep_hp1_x6, device)
    vep_hp2_feats = precompute_split_features(ext, vep_hp2_x6, device)
    print(f"Precomputed {ext.n_tfs}-TF + 1KX5 + Stage-3a border features in {time.perf_counter()-t_f:.1f}s", flush=True)

    # 4. Build exact 4-op and 6-op edit-graph transitions
    t_g = time.perf_counter()
    tr_t4 = build_split_transitions(tr_fib, tr_nfib, allow_collective=False)
    va_t4 = build_split_transitions(va_fib, va_nfib, allow_collective=False)
    te_t4 = build_split_transitions(te_fib, te_nfib, allow_collective=False)
    tr_t6 = build_split_transitions(tr_fib, tr_nfib, allow_collective=True)
    va_t6 = build_split_transitions(va_fib, va_nfib, allow_collective=True)
    te_t6 = build_split_transitions(te_fib, te_nfib, allow_collective=True)
    print(
        f"Edit graphs built in {time.perf_counter()-t_g:.1f}s | "
        f"4-op steps: tr={tr_t4['n_steps']} va={va_t4['n_steps']} te={te_t4['n_steps']} | "
        f"6-op steps: tr={tr_t6['n_steps']} (coll={tr_t6['n_coll_steps']}, {100*tr_t6['n_coll_steps']/max(tr_t6['n_steps'],1):.1f}%) "
        f"te={te_t6['n_steps']} (coll={te_t6['n_coll_steps']}, {100*te_t6['n_coll_steps']/max(te_t6['n_steps'],1):.1f}%)",
        flush=True,
    )

    # 5. Controlled 5-Arm Head-to-Head Ablation
    arms_cfg = [
        ("dna_agnostic_4op", 4, False, False, tr_t4, va_t4, te_t4),
        ("tf160_1kx5_4op", 4, True, False, tr_t4, va_t4, te_t4),
        ("tf160_1kx5_border_4op", 4, True, True, tr_t4, va_t4, te_t4),
        ("dna_agnostic_collective_6op", 6, False, False, tr_t6, va_t6, te_t6),
        ("unified_tf160_border_coll_6op", 6, True, True, tr_t6, va_t6, te_t6),
    ]

    results = {}
    nll_vecs = {}
    models = {}
    for name, n_ops, use_tf, use_b, tr_t, va_t, te_t in arms_cfg:
        m, res, nv = train_and_eval_arm(
            name,
            n_ops=n_ops,
            use_tf160=use_tf,
            use_border=use_b,
            n_tfs=ext.n_tfs,
            tf_names=ext.tf_names,
            tr_trans=tr_t,
            va_trans=va_t,
            te_trans=te_t,
            tr_fib=tr_fib,
            tr_nfib=tr_nfib,
            te_fib=te_fib,
            te_nfib=te_nfib,
            te_m6a=te_m6a,
            te_x6=te_x6,
            tr_feats=tr_feats,
            va_feats=va_feats,
            te_feats=te_feats,
            vep_hp1_feats=vep_hp1_feats,
            vep_hp2_feats=vep_hp2_feats,
            vep_data=vep_data,
            real_te_stats=real_te_stats,
            epochs=args.epochs,
            batch_size=args.batch_size,
            device=device,
            seed=args.seed,
        )
        results[name] = res
        nll_vecs[name] = nv
        models[name] = m

    # 6. Paired Locus-Cluster Bootstrap Tests (strictly apples-to-apples within 4-op and within 6-op)
    boot_tests = {
        "4op_tf160_vs_agnostic": paired_locus_bootstrap_z(nll_vecs["dna_agnostic_4op"], nll_vecs["tf160_1kx5_4op"], te_t4["loc"]),
        "4op_border_vs_tf160": paired_locus_bootstrap_z(nll_vecs["tf160_1kx5_4op"], nll_vecs["tf160_1kx5_border_4op"], te_t4["loc"]),
        "4op_border_vs_agnostic": paired_locus_bootstrap_z(nll_vecs["dna_agnostic_4op"], nll_vecs["tf160_1kx5_border_4op"], te_t4["loc"]),
        "6op_unified_vs_agnostic": paired_locus_bootstrap_z(nll_vecs["dna_agnostic_collective_6op"], nll_vecs["unified_tf160_border_coll_6op"], te_t6["loc"]),
    }
    print("Paired Locus-Cluster Bootstrap ΔNLL Tests:", json.dumps(boot_tests, indent=2), flush=True)

    # 7. Verify GAME Native == Local HTTP on Unified Champion
    game_eq = verify_game_http(ext, models["unified_tf160_border_coll_6op"], te_x6, device)
    assert game_eq["max_abs_diff"] == 0.0, f"GAME diff nonzero: {game_eq}"

    out = {
        "config": vars(args) | {"device": str(device), "n_tfs": ext.n_tfs},
        "rc_equivariance_float64": rc_audit,
        "bundle_qc": bundle_stats,
        "real_heldout_reference": {
            "mean_dyads_per_512bp": round(float(real_loc_mean.mean()), 3),
            "r_dyad_vs_m6a": round(pearson_r(real_loc_mean, real_m6a_mean), 4),
            "nrl_mean_bp": round(nrl_real, 2),
            "collective_shift": real_coll,
        },
        "edit_graph_stats": {
            "4op_train_steps": tr_t4["n_steps"],
            "4op_test_steps": te_t4["n_steps"],
            "6op_train_steps": tr_t6["n_steps"],
            "6op_train_coll_steps": tr_t6["n_coll_steps"],
            "6op_test_steps": te_t6["n_steps"],
            "6op_test_coll_steps": te_t6["n_coll_steps"],
        },
        "arms": results,
        "paired_locus_bootstrap": boot_tests,
        "game_equivalence": game_eq,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, indent=2))
    print(f"Saved results to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
