"""Track 1 builder: PFMC2-3D-VEP benchmark built directly from jutaipal/TFin3D clean PFMC2 atlas.

Tests the 3D steric filter-overlap & flanking weak-site clutter hypothesis on real human HT-SELEX
PFMs paired with their PDB/DNAproDB 3D cylindrical binding coordinates (pfm_position, phi_deg, r_A)
and major/minor groove direct base H-bonds.

Ground truth:
  - 24 distinct human PFMC2 motifs (16 active across rare/common x strong/weak + 8 null decoys),
    centered to uniform width W=14 with exact B-DNA coordinate transform.
  - 3D steric competitive occupancy p = competitive_occupancy(E, C_3D) over B-DNA:
      * shifted self-flanks & same-face/same-groove collisions are mutually exclusive;
      * opposite-face / opposite-groove 1D-overlapping pairs can co-bind simultaneously;
      * grazing-distance spacing/orientation dimers generate motif-width cooperative activations.
  - Neutral SNVs are strictly chance-gain-filtered (|delta_true| < 0.03) and stratified into:
      * flank_clash      (weak flanking sites in the 3D-clashing shadow of an occupied site),
      * flank_compatible (non-clashing opposite-face flanking positions),
      * distant          (> W bp away from any inserted site).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
STERIC_DIR = VEP_DIR / 'steric'
for d in (str(VEP_DIR), str(STERIC_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from pfmc2_geometry import (  # noqa: E402
    B_TWIST,
    Pfmc2Motif,
    build_3d_clash_kernel,
    competitive_occupancy_torch,
    default_tfin3d_repo,
    load_tfin3d_clean_atlas,
    pad_pfm_to_width,
)
from schema import (  # noqa: E402
    canon,
    dinucleotide_shuffle,
    dinucleotide_shuffle_keeping_mask,
    write_tsv,
)

ALPHABET = np.array(list('ACGT'))
LUT = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
W_PAD = 14
SEQ_LEN = 160
N_CTX = 4


def _pwm_max_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Max normalized cosine similarity between two padded PWMs across shifts and RC."""
    best = -1.0
    for bb in (b, b[::-1, ::-1]):
        na = np.linalg.norm(a) + 1e-9
        nb = np.linalg.norm(bb) + 1e-9
        for shift in range(-4, 5):
            if shift >= 0:
                sa, sb = a[:, shift:], bb[:, :W_PAD - shift]
            else:
                sa, sb = a[:, :W_PAD + shift], bb[:, -shift:]
            val = float(np.sum(sa * sb) / (na * nb))
            if val > best:
                best = val
    return best


def _pad_motif(m: Pfmc2Motif) -> tuple[Pfmc2Motif, np.ndarray, np.ndarray]:
    """Center-pad a Pfmc2Motif to W_PAD with exact B-DNA (pfm_position, phi_deg) adjustment."""
    pwm_p, left = pad_pfm_to_width(m.pwm, W_PAD)
    # Build padded probability matrix for realistic site sampling (uniform 0.25 outside original width).
    p_orig = (m.counts + 0.5) / (m.counts + 0.5).sum(axis=0, keepdims=True)
    probs = np.full((4, W_PAD), 0.25, dtype=np.float64)
    maj = np.zeros(W_PAD, dtype=np.float64)
    min_hb = np.zeros(W_PAD, dtype=np.float64)
    if m.width <= W_PAD:
        probs[:, left:left + m.width] = p_orig
        maj[left:left + m.width] = m.major_base_hb
        min_hb[left:left + m.width] = m.minor_base_hb
    else:
        s0 = -left
        probs[:, :] = p_orig[:, s0:s0 + W_PAD]
        maj[:] = m.major_base_hb[s0:s0 + W_PAD]
        min_hb[:] = m.minor_base_hb[s0:s0 + W_PAD]

    new_pos = m.pfm_position + left
    new_phi = (m.phi_deg + left * B_TWIST) % 360.0
    padded = Pfmc2Motif(
        tf=m.tf,
        motif_id=m.motif_id,
        family=m.family,
        tier_category=m.tier_category,
        evidence_flag=m.evidence_flag,
        source_path=m.source_path,
        counts=probs * 100.0,
        pwm=pwm_p,
        width=W_PAD,
        ic_bits=m.ic_bits,
        pfm_position=new_pos,
        phi_deg=new_phi,
        r_A=m.r_A,
        z_A=(new_pos - 1.0) * 3.4,
        major_base_hb=maj,
        minor_base_hb=min_hb,
        radius_A=m.radius_A,
    )
    return padded, pwm_p, probs


def select_diverse_panel(all_motifs: list[Pfmc2Motif], n_motifs: int = 24) -> tuple[list[Pfmc2Motif], np.ndarray, np.ndarray]:
    """Select n_motifs distinct clean PFMC2 motifs across families (including minor-groove HMG)."""
    # Filter to well-behaved widths 8..16 and high IC >= 8 bits; prioritize Tier 1 > Tier 2 > Tier 3.
    elig = [m for m in all_motifs if 8 <= m.width <= 16 and m.ic_bits >= 8.0 and 4.0 <= m.r_A <= 24.0]
    elig.sort(key=lambda m: (m.evidence_flag, -m.ic_bits, m.tf, m.motif_id))

    selected: list[Pfmc2Motif] = []
    pwms: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    fam_counts: dict[str, int] = {}

    # Pass 0: guarantee up to 2 minor-groove HMG/SOX motifs (Tier 2/3) so major+minor groove co-binding is tested.
    for m in elig:
        if fam_counts.get('HMG', 0) >= 2:
            break
        if m.family != 'HMG':
            continue
        pm, pwm_p, prob_p = _pad_motif(m)
        if any(_pwm_max_cosine(pwm_p, prev) > 0.68 for prev in pwms):
            continue
        selected.append(pm)
        pwms.append(pwm_p)
        probs_list.append(prob_p)
        fam_counts['HMG'] = fam_counts.get('HMG', 0) + 1

    # Pass 1: up to 2 per family across remaining families.
    for max_per_fam in (2, 4, 8):
        for m in elig:
            if len(selected) >= n_motifs:
                break
            if any(x.motif_id == m.motif_id for x in selected):
                continue
            if fam_counts.get(m.family, 0) >= max_per_fam:
                continue
            pm, pwm_p, prob_p = _pad_motif(m)
            if any(_pwm_max_cosine(pwm_p, prev) > 0.68 for prev in pwms):
                continue
            selected.append(pm)
            pwms.append(pwm_p)
            probs_list.append(prob_p)
            fam_counts[m.family] = fam_counts.get(m.family, 0) + 1
        if len(selected) >= n_motifs:
            break

    if len(selected) < n_motifs:
        raise RuntimeError(f'Only selected {len(selected)}/{n_motifs} distinct PFMC2 motifs')
    return selected, np.stack(pwms, axis=0), np.stack(probs_list, axis=0)


def _onehot_batch(seqs_arr: np.ndarray) -> torch.Tensor:
    t = torch.as_tensor(seqs_arr, dtype=torch.long)
    return F.one_hot(t, num_classes=4).permute(0, 2, 1).to(torch.float32)


class Pfmc2StericTruth:
    """Exact sequence-defined 3D-steric Boltzmann ground truth evaluator."""

    def __init__(
        self,
        motifs: list[Pfmc2Motif],
        pwms: np.ndarray,
        probs: np.ndarray,
        clash_kernel: np.ndarray,
        dist_tensor: np.ndarray,
        weights: np.ndarray,
        dimers: list[dict],
        strata: list[str],
        alpha: float = 0.85,
        thr_frac: float = 0.62,
        n_iters: int = 6,
    ):
        self.motifs = motifs
        self.M = len(motifs)
        self.pwms = pwms.astype(np.float32)  # (M, 4, W)
        self.probs = probs.astype(np.float64)
        self.clash_kernel = torch.as_tensor(clash_kernel, dtype=torch.float32)
        self.dist_tensor = dist_tensor
        self.weights = weights.astype(np.float64)  # (M, C)
        self.dimers = dimers
        self.strata = strata
        self.alpha = float(alpha)
        self.n_iters = int(n_iters)

        # Max possible score per motif for calibrated chemical potential threshold tau_m.
        max_scores = self.pwms.max(axis=1).sum(axis=1)  # (M,)
        self.tau = (thr_frac * max_scores).astype(np.float32)  # (M,)
        # Stack forward & reverse-complement PWM filters: shape (2M, 4, W).
        w_t = torch.as_tensor(self.pwms, dtype=torch.float32)
        self.filters = torch.cat([w_t, w_t.flip((1, 2))], dim=0)
        self.tau_2m = torch.cat([torch.as_tensor(self.tau), torch.as_tensor(self.tau)], dim=0)

    @torch.no_grad()
    def occupancy(self, seqs_arr: np.ndarray, batch: int = 256) -> np.ndarray:
        """Compute 3D-steric occupancy tensor p in R^{N x 2M x P}."""
        parts = []
        for i in range(0, len(seqs_arr), batch):
            x = _onehot_batch(seqs_arr[i:i + batch])
            scores = F.conv1d(x, self.filters)  # (B, 2M, P)
            energy = self.alpha * (scores - self.tau_2m[None, :, None])
            p = competitive_occupancy_torch(energy, self.clash_kernel, n_iters=self.n_iters)
            parts.append(p.numpy())
        return np.concatenate(parts, axis=0)

    @torch.no_grad()
    def clean_expression(self, seqs_arr: np.ndarray, batch: int = 256) -> np.ndarray:
        """Compute exact clean expression y_clean(x) in R^{N x C}."""
        M = self.M
        C = self.weights.shape[1]
        out = np.zeros((len(seqs_arr), C), dtype=np.float64)
        for i in range(0, len(seqs_arr), batch):
            x = _onehot_batch(seqs_arr[i:i + batch])
            scores = F.conv1d(x, self.filters)
            energy = self.alpha * (scores - self.tau_2m[None, :, None])
            p = competitive_occupancy_torch(energy, self.clash_kernel, n_iters=self.n_iters).numpy()  # (B, 2M, P)
            # Sum occupancy over positions and both strands per motif.
            occ_m = p[:, :M, :].sum(axis=2) + p[:, M:, :].sum(axis=2)  # (B, M)
            y = occ_m @ self.weights  # (B, C)
            # Add specific grazing-distance spacing/orientation cooperative dimer activations.
            P = p.shape[2]
            for d in self.dimers:
                c1 = d['s1'] * M + d['m1']
                c2 = d['s2'] * M + d['m2']
                dp = int(d['dp'])
                if dp >= 0:
                    coop = (p[:, c1, :P - dp] * p[:, c2, dp:]).sum(axis=1)
                else:
                    coop = (p[:, c1, -dp:] * p[:, c2, :P + dp]).sum(axis=1)
                y = y + coop[:, None] * np.asarray(d['weights'], dtype=np.float64)[None, :]
            out[i:i + len(y)] = y
        return out


def _sample_motif_word(probs: np.ndarray, strand: int, rng: np.random.Generator, weaken_muts: int = 0) -> np.ndarray:
    """Sample a W_PAD-bp word from motif probs; optionally apply weaken_muts mutations in high-IC cols."""
    cdf = np.cumsum(probs, axis=0)
    cdf[-1, :] = 1.0
    u = rng.random((1, probs.shape[1]))
    bases = (u > cdf).sum(axis=0).astype(np.uint8)
    if weaken_muts > 0:
        # Mutate moderate/high-IC positions to create a realistic sub-optimal weak flank site.
        ic = 2.0 + np.sum(probs * np.log2(np.clip(probs, 1e-8, 1.0)), axis=0)
        cand_cols = np.argsort(-ic)[:max(4, weaken_muts + 2)]
        chosen = rng.choice(cand_cols, size=min(weaken_muts, len(cand_cols)), replace=False)
        for col in chosen:
            bases[col] = np.uint8((int(bases[col]) + 1 + int(rng.integers(3))) % 4)
    if strand == 1:
        bases = (3 - bases[::-1]).astype(np.uint8)
    return bases


def _best_ic_col(probs: np.ndarray, strand: int) -> int:
    ic = 2.0 + np.sum(probs * np.log2(np.clip(probs, 1e-8, 1.0)), axis=0)
    col = int(np.argmax(ic))
    return (W_PAD - 1 - col) if strand == 1 else col


def _arr_to_str(row: np.ndarray) -> str:
    return ''.join(ALPHABET[row])


def _select_special_pairs(
    motifs: list[Pfmc2Motif],
    clash_kernel: np.ndarray,
    dist_tensor: np.ndarray,
    active_ids: list[int],
    max_dp: int = 12,
    rng: np.random.Generator | None = None,
) -> tuple[list[dict], list[tuple[int, int, int, int, int]]]:
    """Identify (a) 4 grazing-distance cooperative dimers and (b) 3D-compatible 1D-overlapping pairs."""
    M = len(motifs)
    rng = rng or np.random.default_rng(7)
    dimers: list[dict] = []
    compat_pairs: list[tuple[int, int, int, int, int]] = []
    used_dimer_motifs: set[int] = set()

    # Find genuine grazing-distance non-clashing 3D pairs (dist in [d_cut + 0.5, d_cut + 5.5] A, |dp| in 4..10).
    dimer_cands = []
    for m1 in active_ids:
        for m2 in active_ids:
            if m1 >= m2:
                continue
            d_cut = 0.85 * (motifs[m1].radius_A + motifs[m2].radius_A)
            for s1 in (0, 1):
                for s2 in (0, 1):
                    c1 = s1 * M + m1
                    c2 = s2 * M + m2
                    for dp in range(3, 11):
                        dist = float(dist_tensor[c1, c2, max_dp + dp])
                        cl = float(clash_kernel[c1, c2, max_dp + dp])
                        if cl < 0.15 and (d_cut + 0.5 <= dist <= d_cut + 6.5):
                            dimer_cands.append((abs(dist - (d_cut + 2.5)), m1, s1, m2, s2, dp, dist))
                        if cl < 0.10 and 2 <= dp <= 6:
                            compat_pairs.append((m1, s1, m2, s2, dp))

    dimer_cands.sort(key=lambda t: t[0])
    for _, m1, s1, m2, s2, dp, dist in dimer_cands:
        if len(dimers) >= 4:
            break
        if m1 in used_dimer_motifs or m2 in used_dimer_motifs:
            continue
        used_dimer_motifs.add(m1)
        used_dimer_motifs.add(m2)
        w_vec = rng.choice([-1.0, 1.0], size=N_CTX) * rng.uniform(1.6, 2.4, size=N_CTX)
        dimers.append(dict(
            name=f'dimer_{motifs[m1].tf}_{motifs[m2].tf}_s{s1}{s2}_dp{dp}',
            m1=m1, s1=s1, m2=m2, s2=s2, dp=dp,
            dist_A=round(dist, 2),
            weights=[round(float(v), 4) for v in w_vec],
        ))
    return dimers, compat_pairs


def build_pfmc2_3d_vep(
    out_dir: Path,
    tfin3d_repo: Path | None = None,
    git_ref: str = 'origin/pfmc2-homology-transfer',
    seed: int = 71001,
    n_train: int = 2048,
    n_val: int = 512,
    n_test: int = 512,
    n_redraw_loci: int = 96,
    n_train_snv_loci: int = 64,
    n_test_snv_loci: int = 128,
    noise_sd: float = 0.5,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    all_motifs, tfin3d_sha = load_tfin3d_clean_atlas(default_tfin3d_repo() if tfin3d_repo is None else tfin3d_repo, git_ref)
    motifs, pwms, probs = select_diverse_panel(all_motifs, n_motifs=24)
    M = len(motifs)
    max_dp = 12
    clash_kernel, dist_tensor = build_3d_clash_kernel(
        motifs, max_dp=max_dp, radius_scale=0.85, soft_temp_A=1.5, use_groove_hb=True
    )

    # Assign 16 active motifs (4 per stratum) + 8 null decoys with power-law frequencies & amplitudes.
    strata = (
        ['rare_strong'] * 4
        + ['common_strong'] * 4
        + ['rare_weak'] * 4
        + ['common_weak'] * 4
        + ['null'] * 8
    )
    rates = np.zeros(M, dtype=np.float64)
    weights = np.zeros((M, N_CTX), dtype=np.float64)
    for m_idx, st in enumerate(strata):
        if st == 'rare_strong':
            rates[m_idx] = 0.020
            amp = 2.4
        elif st == 'common_strong':
            rates[m_idx] = 0.085
            amp = 2.2
        elif st == 'rare_weak':
            rates[m_idx] = 0.025
            amp = 0.85
        elif st == 'common_weak':
            rates[m_idx] = 0.085
            amp = 0.80
        else:
            rates[m_idx] = 0.045
            amp = 0.0
        if amp > 0:
            signs = rng.choice([-1.0, 1.0], size=N_CTX)
            # Context-specific sparsity: 2-4 active contexts per motif.
            ctx_mask = np.ones(N_CTX, dtype=np.float64)
            if rng.random() < 0.5:
                ctx_mask[int(rng.integers(N_CTX))] = 0.0
            weights[m_idx] = signs * amp * rng.uniform(0.85, 1.15, size=N_CTX) * ctx_mask
    rates /= rates.sum()

    active_ids = [i for i, st in enumerate(strata) if st != 'null']
    dimers, compat_pairs = _select_special_pairs(motifs, clash_kernel, dist_tensor, active_ids, max_dp=max_dp, rng=rng)
    truth = Pfmc2StericTruth(motifs, pwms, probs, clash_kernel, dist_tensor, weights, dimers, strata)

    # Precompute 3D-clashing flank offsets (|dp| in 1..6 with C > 0.75) and compatible flank offsets (C < 0.10).
    clash_offsets: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for m1 in active_ids:
        for s1 in (0, 1):
            c1 = s1 * M + m1
            offs = []
            for m2 in active_ids:
                for s2 in (0, 1):
                    c2 = s2 * M + m2
                    for dp in (-4, -3, -2, 2, 3, 4):
                        if float(clash_kernel[c1, c2, max_dp + dp]) > 0.75:
                            offs.append((m2, s2, dp))
            clash_offsets[(m1, s1)] = offs

    def sample_sequences(n: int, rng_loc: np.random.Generator):
        gc = rng_loc.uniform(0.35, 0.65, size=(n, 1))
        u = rng_loc.random((n, SEQ_LEN))
        x = ((u > (1.0 - gc) / 2.0).astype(np.uint8) + (u > 0.5) + (u > (1.0 + gc) / 2.0)).astype(np.uint8)
        meta_sites: list[dict] = []

        for i in range(n):
            used_regions: list[tuple[int, int]] = []
            primary_sites: list[dict] = []
            weak_flank_sites: list[dict] = []
            compat_sites: list[dict] = []
            dimer_sites: list[dict] = []

            def can_place(p0: int, p1: int, pad: int = 6) -> bool:
                if p0 < 2 or p1 > SEQ_LEN - 2:
                    return False
                for a, b in used_regions:
                    if not (p1 + pad <= a or p0 >= b + pad):
                        return False
                return True

            # 1. Optionally place 1 cooperative grazing-distance dimer (~25% of sequences).
            if dimers and rng_loc.random() < 0.25:
                d = dimers[int(rng_loc.integers(len(dimers)))]
                dp = int(d['dp'])
                p1 = int(rng_loc.integers(8, SEQ_LEN - W_PAD - dp - 8))
                p2 = p1 + dp
                if can_place(p1, p2 + W_PAD, pad=6):
                    w1 = _sample_motif_word(probs[d['m1']], d['s1'], rng_loc, weaken_muts=0)
                    w2 = _sample_motif_word(probs[d['m2']], d['s2'], rng_loc, weaken_muts=0)
                    # Write both; where 1D windows overlap, keep higher-IC base at each column.
                    ic1 = 2.0 + np.sum(probs[d['m1']] * np.log2(np.clip(probs[d['m1']], 1e-8, 1.0)), axis=0)
                    ic2 = 2.0 + np.sum(probs[d['m2']] * np.log2(np.clip(probs[d['m2']], 1e-8, 1.0)), axis=0)
                    if d['s1'] == 1:
                        ic1 = ic1[::-1]
                    if d['s2'] == 1:
                        ic2 = ic2[::-1]
                    x[i, p1:p1 + W_PAD] = w1
                    for k in range(W_PAD):
                        pos = p2 + k
                        if p1 <= pos < p1 + W_PAD:
                            if ic2[k] > ic1[pos - p1]:
                                x[i, pos] = w2[k]
                        else:
                            x[i, pos] = w2[k]
                    used_regions.append((p1, p2 + W_PAD))
                    dimer_sites.append(dict(dimer=d['name'], m1=d['m1'], s1=d['s1'], p1=p1, m2=d['m2'], s2=d['s2'], p2=p2))

            # 2. Optionally place 1 3D-compatible 1D-overlapping pair (~30% of sequences).
            if compat_pairs and rng_loc.random() < 0.30:
                m1, s1, m2, s2, dp = compat_pairs[int(rng_loc.integers(len(compat_pairs)))]
                p1 = int(rng_loc.integers(8, SEQ_LEN - W_PAD - dp - 8))
                p2 = p1 + dp
                if can_place(p1, p2 + W_PAD, pad=6):
                    w1 = _sample_motif_word(probs[m1], s1, rng_loc, weaken_muts=0)
                    w2 = _sample_motif_word(probs[m2], s2, rng_loc, weaken_muts=0)
                    ic1 = 2.0 + np.sum(probs[m1] * np.log2(np.clip(probs[m1], 1e-8, 1.0)), axis=0)
                    ic2 = 2.0 + np.sum(probs[m2] * np.log2(np.clip(probs[m2], 1e-8, 1.0)), axis=0)
                    if s1 == 1:
                        ic1 = ic1[::-1]
                    if s2 == 1:
                        ic2 = ic2[::-1]
                    x[i, p1:p1 + W_PAD] = w1
                    for k in range(W_PAD):
                        pos = p2 + k
                        if p1 <= pos < p1 + W_PAD:
                            if ic2[k] > ic1[pos - p1]:
                                x[i, pos] = w2[k]
                        else:
                            x[i, pos] = w2[k]
                    used_regions.append((p1, p2 + W_PAD))
                    compat_sites.append(dict(m1=m1, s1=s1, p1=p1, m2=m2, s2=s2, p2=p2))

            # 3. Place 2-4 monomeric sites (active or null); attach a weak 3D-clashing flank to ~50% of active sites.
            n_mono = int(rng_loc.integers(2, 5))
            for _ in range(n_mono * 3):
                if len(primary_sites) >= n_mono:
                    break
                mid = int(rng_loc.choice(M, p=rates))
                st = int(rng_loc.integers(2))
                p0 = int(rng_loc.integers(8, SEQ_LEN - W_PAD - 8))
                if not can_place(p0, p0 + W_PAD, pad=6):
                    continue
                word = _sample_motif_word(probs[mid], st, rng_loc, weaken_muts=0)
                # Optionally plant a weak 3D-clashing flanking site BEFORE writing primary word
                # so the primary strong site stays intact while its flanking edge hosts a weak sub-site.
                flank_rec = None
                if strata[mid] != 'null' and rng_loc.random() < 0.60:
                    offs = clash_offsets.get((mid, st), [])
                    if offs:
                        m_fl, s_fl, dp = offs[int(rng_loc.integers(len(offs)))]
                        p_fl = p0 + dp
                        if 2 <= p_fl <= SEQ_LEN - W_PAD - 2:
                            w_fl = _sample_motif_word(probs[m_fl], s_fl, rng_loc, weaken_muts=2)
                            x[i, p_fl:p_fl + W_PAD] = w_fl
                            flank_rec = dict(parent_m=mid, parent_p=p0, m=m_fl, s=s_fl, p=p_fl, dp=dp)
                x[i, p0:p0 + W_PAD] = word
                lo_u = min(p0, flank_rec['p']) if flank_rec else p0
                hi_u = max(p0 + W_PAD, flank_rec['p'] + W_PAD) if flank_rec else (p0 + W_PAD)
                used_regions.append((lo_u, hi_u))
                primary_sites.append(dict(m=mid, s=st, p=p0))
                if flank_rec is not None:
                    weak_flank_sites.append(flank_rec)

            meta_sites.append(dict(
                primary=primary_sites,
                weak_flanks=weak_flank_sites,
                compat=compat_sites,
                dimers=dimer_sites,
                regions=used_regions,
            ))
        return x, meta_sites

    # Sample train, val, test and enforce strict canonical exact/RC isolation.
    x_tr, meta_tr = sample_sequences(n_train, np.random.default_rng(seed + 11))
    x_va, meta_va = sample_sequences(n_val, np.random.default_rng(seed + 12))
    x_te, meta_te = sample_sequences(n_test, np.random.default_rng(seed + 13))

    seen_canon: set[str] = set()
    def dedup_split(x_arr, meta_list):
        keep = []
        for i in range(len(x_arr)):
            ck = canon(_arr_to_str(x_arr[i]))
            if ck not in seen_canon:
                seen_canon.add(ck)
                keep.append(i)
        return x_arr[keep], [meta_list[i] for i in keep]

    x_tr, meta_tr = dedup_split(x_tr, meta_tr)
    x_va, meta_va = dedup_split(x_va, meta_va)
    x_te, meta_te = dedup_split(x_te, meta_te)

    clean_tr = truth.clean_expression(x_tr)
    clean_va = truth.clean_expression(x_va)
    clean_te = truth.clean_expression(x_te)

    noise_rng = np.random.default_rng(seed + 20)
    y_tr = clean_tr + noise_rng.normal(0.0, noise_sd, size=clean_tr.shape)
    y_va = clean_va + noise_rng.normal(0.0, noise_sd, size=clean_va.shape)
    y_te = clean_te + noise_rng.normal(0.0, noise_sd, size=clean_te.shape)

    # 1. sequences.tsv
    seq_rows = []
    for sp, x_arr, meta_list, y_arr, c_arr in [
        ('train', x_tr, meta_tr, y_tr, clean_tr),
        ('val', x_va, meta_va, y_va, clean_va),
        ('test', x_te, meta_te, y_te, clean_te),
    ]:
        for i in range(len(x_arr)):
            m_info = meta_list[i]
            st_set = {strata[s['m']] for s in m_info['primary']}
            if m_info['dimers']:
                cg = 'has_dimer'
            elif m_info['compat']:
                cg = 'has_compat_overlap'
            elif 'rare_strong' in st_set:
                cg = 'has_rare_strong'
            elif 'common_strong' in st_set:
                cg = 'has_common_strong'
            else:
                cg = 'weak_or_null_only'
            row = dict(id=f'{sp}_{i:05d}', sequence=_arr_to_str(x_arr[i]), split=sp, carrier_group=cg)
            for c in range(N_CTX):
                row[f'label_{c}'] = f'{y_arr[i, c]:.6f}'
                row[f'clean_{c}'] = f'{c_arr[i, c]:.6f}'
            seq_rows.append(row)
    write_tsv(out_dir / 'sequences.tsv', seq_rows)

    # 2. redraws.tsv (preserve planted regions, redraw background)
    rd_rng = np.random.default_rng(seed + 30)
    redraw_rows = []
    bg_lengths = []
    for i in range(min(n_redraw_loci, len(x_te))):
        orig_arr = x_te[i]
        orig_seq = _arr_to_str(orig_arr)
        keep_mask = np.zeros(SEQ_LEN, dtype=bool)
        for a, b in meta_te[i]['regions']:
            keep_mask[a:b] = True
        bg_lengths.append(int((~keep_mask).sum()))
        uni_arr = orig_arr.copy()
        uni_arr[~keep_mask] = rd_rng.integers(4, size=int((~keep_mask).sum()), dtype=np.uint8)
        uni_seq = _arr_to_str(uni_arr)
        dinuc_kept = dinucleotide_shuffle_keeping_mask(orig_seq, keep_mask, rd_rng)
        dinuc_full = dinucleotide_shuffle(orig_seq, rd_rng)
        pid = f'test_{i:05d}'
        for kind, dna in [('uniform_keep_sites', uni_seq),
                          ('dinuc_keep_sites', dinuc_kept),
                          ('dinuc_full', dinuc_full)]:
            redraw_rows.append(dict(id=f'rd_{kind}_{i:05d}', parent_id=pid, redraw_kind=kind, sequence=dna, split='test'))
    write_tsv(out_dir / 'redraws.tsv', redraw_rows)

    # 3. variants.tsv (causal monomers, dimers, opposite-face co-binders + 3-stratum neutral SNVs)
    snv_rng = np.random.default_rng(seed + 40)
    cand_ref: list[np.ndarray] = []
    cand_alt: list[np.ndarray] = []
    cand_meta: list[dict] = []

    def add_locus_snvs(split_tag: str, x_arr: np.ndarray, meta_list: list[dict], n_loci: int, add_neutral: bool):
        for i in range(min(n_loci, len(x_arr))):
            ref_arr = x_arr[i]
            m_info = meta_list[i]
            locus_id = f'{split_tag}_{i:05d}'
            used_pos: set[int] = set()

            def emit_cand(vid: str, kind: str, stratum: str, fid: str, pos: int, max_keep: int = 999, bucket: str = ''):
                if pos in used_pos or not (0 <= pos < SEQ_LEN):
                    return
                used_pos.add(pos)
                rb = int(ref_arr[pos])
                ab = int((rb + 1 + int(snv_rng.integers(3))) % 4)
                alt_arr = ref_arr.copy()
                alt_arr[pos] = ab
                cand_ref.append(ref_arr)
                cand_alt.append(alt_arr)
                cand_meta.append(dict(
                    variant_id=vid,
                    locus_id=locus_id,
                    split=f'{split_tag}_locus',
                    kind=kind,
                    stratum=stratum,
                    feature_id=fid,
                    pos=pos,
                    ref_base=str(ALPHABET[rb]),
                    alt_base=str(ALPHABET[ab]),
                    chance_gain_checked='1',
                    _max_keep=max_keep,
                    _bucket=bucket,
                ))

            # Causal monomer SNVs
            active_prim = [s for s in m_info['primary'] if strata[s['m']] != 'null']
            for j, s in enumerate(active_prim[:3]):
                m = s['m']
                pos = s['p'] + _best_ic_col(probs[m], s['s'])
                emit_cand(f'{split_tag}_causal_{i:05d}_m{j}', 'causal_disrupt', strata[m], motifs[m].tf, pos)

            # Causal opposite-face 3D-compatible pair SNVs
            for j, cp in enumerate(m_info['compat'][:1]):
                for tag_k, mk, sk, pk in (('a', cp['m1'], cp['s1'], cp['p1']), ('b', cp['m2'], cp['s2'], cp['p2'])):
                    pos = pk + _best_ic_col(probs[mk], sk)
                    emit_cand(f'{split_tag}_compat_{i:05d}_{j}{tag_k}', 'causal_compat_3d', 'compat_3d', motifs[mk].tf, pos)

            # Causal cooperative dimer SNVs
            for j, dm in enumerate(m_info['dimers'][:1]):
                for tag_k, mk, sk, pk in (('a', dm['m1'], dm['s1'], dm['p1']), ('b', dm['m2'], dm['s2'], dm['p2'])):
                    pos = pk + _best_ic_col(probs[mk], sk)
                    emit_cand(f'{split_tag}_dimer_{i:05d}_{j}{tag_k}', 'causal_dimer', 'dimer_coop', dm['dimer'], pos)

            if add_neutral:
                # Neutral stratum A: flank_clash (exposed bases of planted 3D-clashing weak flank sites
                # or within 1..4 bp outside an active primary site edge).
                primary_cov = np.zeros(SEQ_LEN, dtype=bool)
                for s in m_info['primary']:
                    primary_cov[s['p']:s['p'] + W_PAD] = True
                for cp in m_info['compat']:
                    primary_cov[cp['p1']:cp['p1'] + W_PAD] = True
                    primary_cov[cp['p2']:cp['p2'] + W_PAD] = True
                for dm in m_info['dimers']:
                    primary_cov[dm['p1']:dm['p1'] + W_PAD] = True
                    primary_cov[dm['p2']:dm['p2'] + W_PAD] = True

                flank_clash_pos = []
                for fl in m_info['weak_flanks']:
                    for p in range(fl['p'], fl['p'] + W_PAD):
                        if not primary_cov[p]:
                            flank_clash_pos.append(p)
                for s in active_prim:
                    for p in list(range(max(0, s['p'] - 4), s['p'])) + list(range(s['p'] + W_PAD, min(SEQ_LEN, s['p'] + W_PAD + 4))):
                        if not primary_cov[p]:
                            flank_clash_pos.append(p)
                flank_clash_pos = sorted(set(flank_clash_pos))
                snv_rng.shuffle(flank_clash_pos)
                for k_idx, pos in enumerate(flank_clash_pos[:8]):
                    emit_cand(f'{split_tag}_nclash_{i:05d}_{k_idx}', 'neutral_bg', 'flank_clash', 'none', pos,
                              max_keep=2, bucket=f'{locus_id}:flank_clash')

                # Neutral stratum B: flank_compatible (5..10 bp outside active site edge = ~half-turn opposite face).
                flank_comp_pos = []
                for s in active_prim:
                    for p in list(range(max(0, s['p'] - 10), max(0, s['p'] - 4))) + list(range(min(SEQ_LEN, s['p'] + W_PAD + 4), min(SEQ_LEN, s['p'] + W_PAD + 10))):
                        if not primary_cov[p]:
                            flank_comp_pos.append(p)
                flank_comp_pos = sorted(set(flank_comp_pos))
                snv_rng.shuffle(flank_comp_pos)
                for k_idx, pos in enumerate(flank_comp_pos[:8]):
                    emit_cand(f'{split_tag}_ncomp_{i:05d}_{k_idx}', 'neutral_bg', 'flank_compatible', 'none', pos,
                              max_keep=2, bucket=f'{locus_id}:flank_compatible')

                # Neutral stratum C: distant (> W_PAD bp away from all planted regions).
                near_mask = np.zeros(SEQ_LEN, dtype=bool)
                for a, b in m_info['regions']:
                    near_mask[max(0, a - W_PAD):min(SEQ_LEN, b + W_PAD)] = True
                dist_pos = np.flatnonzero(~near_mask).tolist()
                snv_rng.shuffle(dist_pos)
                for k_idx, pos in enumerate(dist_pos[:8]):
                    emit_cand(f'{split_tag}_ndist_{i:05d}_{k_idx}', 'neutral_bg', 'distant', 'none', pos,
                              max_keep=2, bucket=f'{locus_id}:distant')

    add_locus_snvs('train', x_tr, meta_tr, n_train_snv_loci, add_neutral=False)
    add_locus_snvs('test', x_te, meta_te, n_test_snv_loci, add_neutral=True)

    # Batch-evaluate exact 3D-steric delta_true and strictly filter neutral chance gains (< 0.03).
    ref_stack = np.vstack(cand_ref)
    alt_stack = np.vstack(cand_alt)
    delta_all = truth.clean_expression(alt_stack) - truth.clean_expression(ref_stack)

    neutral_tol = 0.03
    kept_bucket: dict[str, int] = {}
    var_rows = []
    for idx, meta in enumerate(cand_meta):
        dvec = delta_all[idx]
        if meta['kind'] == 'neutral_bg':
            if float(np.max(np.abs(dvec))) >= neutral_tol:
                continue
            bk = meta['_bucket']
            if kept_bucket.get(bk, 0) >= meta['_max_keep']:
                continue
            kept_bucket[bk] = kept_bucket.get(bk, 0) + 1
            dvec = np.zeros(N_CTX, dtype=np.float64)
        else:
            # Skip rare degenerate causal sites where another overlapping motif prevented clean disruption.
            if float(np.max(np.abs(dvec))) < 0.05:
                continue
        row = {k: v for k, v in meta.items() if not k.startswith('_')}
        row['ref_seq'] = _arr_to_str(cand_ref[idx])
        row['alt_seq'] = _arr_to_str(cand_alt[idx])
        for c in range(N_CTX):
            row[f'delta_true_{c}'] = f'{dvec[c]:.6f}'
        var_rows.append(row)
    write_tsv(out_dir / 'variants.tsv', var_rows)

    # 4. insertions.tsv: equal-weight full-motif probes for all 24 motifs (4 background reps each).
    ins_rng = np.random.default_rng(seed + 50)
    ins_rows = []
    pre_list, post_list, ins_meta = [], [], []
    p_mid = (SEQ_LEN - W_PAD) // 2
    for m_idx in range(M):
        for rep in range(4):
            bg = ins_rng.integers(4, size=SEQ_LEN, dtype=np.uint8)
            post = bg.copy()
            post[p_mid:p_mid + W_PAD] = _sample_motif_word(probs[m_idx], 0, ins_rng, weaken_muts=0)
            pre_list.append(bg)
            post_list.append(post)
            ins_meta.append(dict(probe_id=f'ins_{m_idx:02d}_r{rep}', feature_id=motifs[m_idx].tf, stratum=strata[m_idx]))
    d_ins = truth.clean_expression(np.vstack(post_list)) - truth.clean_expression(np.vstack(pre_list))
    for idx, meta in enumerate(ins_meta):
        row = dict(meta, pre_seq=_arr_to_str(pre_list[idx]), post_seq=_arr_to_str(post_list[idx]))
        for c in range(N_CTX):
            row[f'delta_true_{c}'] = f'{d_ins[idx, c]:.6f}'
        ins_rows.append(row)
    write_tsv(out_dir / 'insertions.tsv', ins_rows)

    # 5. Save exact PFMC2 panel metadata (for structural-prior models & full reproducibility).
    panel_meta = dict(
        tfin3d_commit=tfin3d_sha,
        tfin3d_ref=git_ref,
        width=W_PAD,
        seq_len=SEQ_LEN,
        n_contexts=N_CTX,
        max_dp=max_dp,
        radius_scale=0.85,
        soft_temp_A=1.5,
        alpha=truth.alpha,
        tau=[round(float(v), 4) for v in truth.tau],
        motifs=[
            dict(
                idx=i,
                tf=m.tf,
                motif_id=m.motif_id,
                family=m.family,
                tier_category=m.tier_category,
                evidence_flag=m.evidence_flag,
                source_path=m.source_path,
                stratum=strata[i],
                ic_bits=round(m.ic_bits, 3),
                pfm_position=round(m.pfm_position, 4),
                phi_deg=round(m.phi_deg, 4),
                r_A=round(m.r_A, 4),
                radius_A=round(m.radius_A, 3),
                weights=[round(float(w), 4) for w in weights[i]],
                pwm=np.round(pwms[i], 5).tolist(),
                major_base_hb=m.major_base_hb.tolist(),
                minor_base_hb=m.minor_base_hb.tolist(),
            )
            for i, m in enumerate(motifs)
        ],
        dimers=dimers,
    )
    (out_dir / 'pfmc2_panel.json').write_text(json.dumps(panel_meta, indent=2))

    # 6. manifest.json
    neutral_counts = {}
    for r in var_rows:
        if r['kind'] == 'neutral_bg':
            neutral_counts[r['stratum']] = neutral_counts.get(r['stratum'], 0) + 1

    manifest = dict(
        task_name='pfmc2_3d_steric_vep',
        tier='synthetic_3d_steric',
        prediction_type='regression',
        species='homo_sapiens',
        cell_type='pfmc2_3d_steric_4ctx',
        output_dim=N_CTX,
        output_names=[f'ctx_{c}' for c in range(N_CTX)],
        has_mechanistic_truth=True,
        has_variants=True,
        has_redraws=True,
        has_insertions=True,
        approx_bg_length=round(float(np.mean(bg_lengths)) if bg_lengths else float(SEQ_LEN), 1),
        seed=seed,
        noise_sd=noise_sd,
        ground_truth_definition=(
            '3D-steric Boltzmann competitive occupancy over 24 real human TFin3D PFMC2 motifs '
            '(16 active + 8 null, 4 grazing-distance cooperative dimers, opposite-face co-binders, '
            'and 3D-clashing weak flanking sub-sites) on 160-bp DNA.'
        ),
        source_provenance=dict(tfin3d_commit=tfin3d_sha, tfin3d_ref=git_ref),
        split_counts=dict(
            train=len(x_tr),
            val=len(x_va),
            test=len(x_te),
            redraws=len(redraw_rows),
            variants=len(var_rows),
            neutral_by_stratum=neutral_counts,
            insertions=len(ins_rows),
        ),
    )
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description='Build Track 1 PFMC2-3D-VEP benchmark bundle')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tfin3d', type=Path, default=None)
    p.add_argument('--seed', type=int, default=71001)
    p.add_argument('--n-train', type=int, default=2048)
    p.add_argument('--n-val', type=int, default=512)
    p.add_argument('--n-test', type=int, default=512)
    args = p.parse_args()
    dest = build_pfmc2_3d_vep(args.out, tfin3d_repo=args.tfin3d, seed=args.seed,
                              n_train=args.n_train, n_val=args.n_val, n_test=args.n_test)
    m = json.loads((dest / 'manifest.json').read_text())
    print(json.dumps(m['split_counts'], indent=2))


if __name__ == '__main__':
    main()
