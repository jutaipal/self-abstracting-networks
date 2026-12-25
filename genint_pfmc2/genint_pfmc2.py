"""genint-PFMC2: 3D structure-aware generative DNA sequence & occupancy model extending genint-PWM to PFMC2.

Inspired by jutaipal/genint (genint-PWM), this simulator:
  1. Loads real human Tier-1 crystal `.pfmc2` motifs from jutaipal/TFin3D (via pure-NumPy `steric_kernel.py`).
  2. Calibrates per-motif binding thresholds / odds-scale factors on random background DNA (like genint's
     adaptive scaling rounds) so each motif has matched background occupancy rate.
  3. Generates DNA sequences by sampling motif instances directly from PFMC2 Rows 1-4 multinomial column
     distributions (Bayesian product-of-PWMs at overlapping bases) across single-site, close-spacing
     all-orientation pairs (++, +-, -+, --), far pairs, multi-TF enhancers, and pure background controls.
  4. Computes ground-truth regulatory activity y(S) via an exact statistical-mechanics (Boltzmann) grand-canonical
     partition function over active binding sites using the 3D B-DNA steric clash kernel C[c1, c2, dp] and
     grazing-contact cooperativity kernel G[c1, c2, dp] from TFin3D's `steric_kernel.py`.
  5. Supports an `additive` negative-control mode (C = 0, G = 0) with identical sequence distribution and
     single-site affinities so inverse-geometry recovery can verify zero false-positive 3D angle hallucination.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TFIN3D_PFMC2_DIR = Path('/home/antigravity/jutaipal/TFin3D/pfmc2')
if str(TFIN3D_PFMC2_DIR) not in sys.path:
    sys.path.insert(0, str(TFIN3D_PFMC2_DIR))

from steric_envelope import B_RISE, B_TWIST  # noqa: E402
from steric_kernel import (  # noqa: E402
    DEFAULT_FAMILY_RG_A,
    DEFAULT_RG_A,
    Pfmc2Record,
    build_steric_kernels,
    parse_pfmc2_file,
)

BASES = 'ACGT'
COMP = np.array([3, 2, 1, 0], dtype=np.int64)

# Curated 8-TF non-palindromic, zero-cross-reactivity Tier-1 human crystal panel from TFin3D catalogue_v4.
# Spans 8 structural families, full 0-360 deg azimuth circle, asymmetric pfm_position (1.59..9.13), r_A (8.9..18.7 A).
DEFAULT_PANEL: list[dict[str, str]] = [
    dict(tf='ZBTB20', motif_id='ID-3922', family='C2H2 ZF',          rel='ZBTB20_ID-3922/ZBTB20_9JZT.pfmc2', role='anchor'),
    dict(tf='GATA3',  motif_id='ID-3823', family='Znf GATA',         rel='GATA3_ID-3823/GATA3_4HCA.pfmc2',   role='hidden'),
    dict(tf='FOXC2',  motif_id='ID-0407', family='Forkhead',         rel='FOXC2_ID-0407/FOXC2_6AKO.pfmc2',   role='anchor'),
    dict(tf='PBX1',   motif_id='ID-3090', family='Homeodomain',      rel='PBX1_ID-3090/PBX1_1B72.pfmc2',     role='hidden'),
    dict(tf='RARA',   motif_id='ID-3538', family='Nuclear receptor', rel='RARA_ID-3538/RARA_6XWG.pfmc2',     role='anchor'),
    dict(tf='BARHL2', motif_id='ID-2788', family='Homeodomain',      rel='BARHL2_ID-2788/BARHL2_8PM5.pfmc2', role='hidden'),
    dict(tf='MAFG',   motif_id='ID-3266', family='bZIP',             rel='MAFG_ID-3266/MAFG_7X5E.pfmc2',     role='hidden'),
    dict(tf='SPI1',   motif_id='ID-0123', family='Ets',              rel='SPI1_ID-0123/SPI1_8E3K.pfmc2',     role='anchor'),
]


@dataclass
class MotifModel:
    record: Pfmc2Record
    role: str
    path: str
    probs: np.ndarray        # (4, W) normalized column probabilities (with pseudocount)
    log_odds: np.ndarray     # (4, W) log2(probs / 0.25)
    rc_log_odds: np.ndarray  # (4, W) reverse-complement log-odds
    max_score: float
    threshold: float         # calibrated threshold (genint-style background calibration)
    rg_A: float


def load_panel(
    panel_spec: list[dict[str, str]] | None = None,
    catalogue_dir: Path | str | None = None,
    pseudocount: float = 0.25,
) -> list[MotifModel]:
    spec = panel_spec or DEFAULT_PANEL
    cat = Path(catalogue_dir) if catalogue_dir is not None else (TFIN3D_PFMC2_DIR / 'catalogue_v4' / 'run')
    models: list[MotifModel] = []
    for item in spec:
        p = cat / item['rel']
        rec = parse_pfmc2_file(p, name=f"{item['tf']}_{item['motif_id']}", family=item['family'])
        probs = (rec.counts + pseudocount) / (rec.counts.sum(axis=0, keepdims=True) + 4.0 * pseudocount)
        lo = np.log2(probs / 0.25)
        rc_lo = lo[::-1, ::-1].copy()
        max_sc = float(np.sum(np.max(lo, axis=0)))
        rg = rec.envelope.rg_A if rec.envelope is not None else DEFAULT_FAMILY_RG_A.get(rec.family, DEFAULT_RG_A)
        models.append(
            MotifModel(
                record=rec,
                role=item.get('role', 'anchor'),
                path=str(p),
                probs=probs,
                log_odds=lo,
                rc_log_odds=rc_lo,
                max_score=max_sc,
                threshold=0.58 * max_sc,
                rg_A=float(rg),
            )
        )
    return models


def calibrate_thresholds(
    models: list[MotifModel],
    seq_len: int = 80,
    target_bg_hit_rate: float = 0.015,
    n_bg: int = 4000,
    seed: int = 12345,
) -> None:
    """Genint-style adaptive calibration on random background sequences so each motif has matched background rate."""
    rng = np.random.default_rng(seed)
    bg = rng.integers(0, 4, size=(n_bg, seq_len), dtype=np.int64)
    oh = np.eye(4, dtype=np.float32)[bg]  # (N, L, 4)
    oh = np.transpose(oh, (0, 2, 1))      # (N, 4, L)
    q = 100.0 * (1.0 - target_bg_hit_rate)
    for m in models:
        w = m.record.width
        win = np.lib.stride_tricks.sliding_window_view(oh, w, axis=2)  # (N, 4, L_out, w)
        sc_f = np.tensordot(win, m.log_odds.astype(np.float32), axes=([1, 3], [0, 1]))
        sc_r = np.tensordot(win, m.rc_log_odds.astype(np.float32), axes=([1, 3], [0, 1]))
        seq_max = np.maximum(sc_f.max(axis=1), sc_r.max(axis=1))
        bg_q = float(np.percentile(seq_max, q))
        # Ensure at least ~22% dynamic range below consensus while keeping background hits low.
        m.threshold = float(min(max(bg_q, 0.50 * m.max_score), 0.78 * m.max_score))


def build_clean_3d_kernels(
    models: list[MotifModel],
    max_dp: int = 24,
    use_groove_hbond: bool = False,
    rg_scale: float = 1.50,
) -> dict[str, np.ndarray]:
    """Build exact 3D B-DNA steric clash & grazing kernels using TFin3D's `steric_kernel.py`.

    Uses `rg_scale=1.50` (~16-18 A effective full-domain / r90 steric radius, matching measured PDB r90_A
    envelopes in TFin3D) so non-overlapping adjacent TF pairs (edge gap -2..+12 bp) exhibit both 3D steric
    exclusion on the same helical face and independent/grazing co-binding on opposite faces.
    """
    if use_groove_hbond:
        return build_steric_kernels([m.record for m in models], max_dp=max_dp, mode='v02_sphere', rg_scale=rg_scale)

    # Zero H-bond copies so steric_kernel.py uses pure smooth 3D Row 17 geometry.
    clean_recs = [
        Pfmc2Record(
            name=m.record.name,
            counts=m.record.counts,
            width=m.record.width,
            pfm_position=m.record.pfm_position,
            phi_deg=m.record.phi_deg,
            r_A=m.record.r_A,
            z_A=m.record.z_A,
            major_base_hb=np.zeros(m.record.width, dtype=np.float64),
            minor_base_hb=np.zeros(m.record.width, dtype=np.float64),
            format_version=m.record.format_version,
            envelope=None,
            occlusion=None,
            family=m.record.family,
        )
        for m in models
    ]
    return build_steric_kernels(clean_recs, max_dp=max_dp, mode='v02_sphere', rg_scale=rg_scale)


def _scan_affinities(
    seqs_idx: np.ndarray,
    models: list[MotifModel],
    beta_aff: float = 1.25,
    min_aff: float = 0.03,
) -> list[list[tuple[int, int, float]]]:
    """Scan all 2*M motif*strand channels across a batch of sequences, returning active sites (chan, pos, affinity)."""
    N, L = seqs_idx.shape
    M = len(models)
    oh = np.transpose(np.eye(4, dtype=np.float32)[seqs_idx], (0, 2, 1))  # (N, 4, L)
    # Pre-allocate per-sequence active site lists
    active: list[list[tuple[int, int, float]]] = [[] for _ in range(N)]

    for m_idx, m in enumerate(models):
        w = m.record.width
        win = np.lib.stride_tricks.sliding_window_view(oh, w, axis=2)  # (N, 4, L-w+1, w)
        # Scale affinity so a consensus hit (~max_score) has strong affinity a >> 1 (~25-80)
        # and random background hits below threshold have a < min_aff.
        scale = 4.5 / max(1.0, (m.max_score - m.threshold))
        for strand, filt in ((0, m.log_odds), (1, m.rc_log_odds)):
            sc = np.tensordot(win, filt.astype(np.float32), axes=([1, 3], [0, 1]))  # (N, L_out)
            # Energy relative to threshold: background (<thr) has aff << 0.05; strong planted sites have aff >> 10
            z = beta_aff * scale * (sc - m.threshold) - 1.5
            aff = np.exp(np.clip(z, -12.0, 6.0))
            c = strand * M + m_idx
            rows, cols = np.where(aff >= min_aff)
            for n_i, p_i in zip(rows.tolist(), cols.tolist()):
                active[n_i].append((c, p_i, float(aff[n_i, p_i])))
    return active


def score_sequences_boltzmann(
    seqs_idx: np.ndarray,
    models: list[MotifModel],
    clash_kernel: np.ndarray,
    grazing_kernel: np.ndarray,
    mode: str = '3d_steric',
    j_clash: float = 12.0,
    j_coop: float = 1.6,
    coop_readout: float = 0.55,
    beta_aff: float = 1.25,
    max_exact_sites: int = 10,
) -> np.ndarray:
    """Compute exact Boltzmann statistical-mechanics regulatory activity y(S) for a batch of sequences.

    Modes:
      - '3d_steric': exact 2^K microstate partition function with 3D steric clash penalty `j_clash * C`
                     and 3D grazing-contact cooperativity `j_coop * G` (+ cooperative readout `coop_readout`).
      - 'additive':  negative control with zero inter-site 3D interaction (C=0, G=0 except same-motif
                     exact-overlap deduplication |dp| <= 2 on the same motif so single sites aren't double-counted).
    """
    N = seqs_idx.shape[0]
    M = len(models)
    max_dp = (clash_kernel.shape[2] - 1) // 2
    active = _scan_affinities(seqs_idx, models, beta_aff=beta_aff)
    y = np.zeros(N, dtype=np.float32)

    # Precompute bitmasks for k = 1..max_exact_sites
    bit_tables: dict[int, np.ndarray] = {}
    for k in range(1, max_exact_sites + 1):
        states = np.arange(1 << k, dtype=np.int32)[:, None]
        bits = ((states >> np.arange(k, dtype=np.int32)[None, :]) & 1).astype(np.float64)  # (2^k, k)
        bit_tables[k] = bits

    for i in range(N):
        sites = active[i]
        if not sites:
            y[i] = 0.0
            continue
        # Keep top-K highest-affinity sites for exact 2^K partition function enumeration
        if len(sites) > max_exact_sites:
            sites = sorted(sites, key=lambda t: t[2], reverse=True)[:max_exact_sites]
        K = len(sites)
        chans = [s[0] for s in sites]
        poss = [s[1] for s in sites]
        ln_a = np.array([math.log(max(s[2], 1e-12)) for s in sites], dtype=np.float64)

        C_mat = np.zeros((K, K), dtype=np.float64)
        G_mat = np.zeros((K, K), dtype=np.float64)
        for u in range(K):
            for v in range(u + 1, K):
                dp = poss[v] - poss[u]
                if mode == '3d_steric':
                    if -max_dp <= dp <= max_dp:
                        c_val = float(clash_kernel[chans[u], chans[v], dp + max_dp])
                        g_val = float(grazing_kernel[chans[u], chans[v], dp + max_dp])
                        C_mat[u, v] = c_val
                        G_mat[u, v] = g_val
                else:
                    # Additive negative control: zero cross-TF or 3D steric interaction;
                    # only prevent double-counting the exact same motif hit shifted by <= 2 bp.
                    if (chans[u] % M) == (chans[v] % M) and abs(dp) <= 2:
                        C_mat[u, v] = 1.0

        bits = bit_tables[K]  # (2^K, K)
        # Microstate log-Boltzmann weight: sum_u sigma_u ln(a_u) - sum_{u<v} sigma_u sigma_v (j_clash*C - j_coop*G)
        pair_J = -j_clash * C_mat + j_coop * G_mat  # upper triangular
        single_e = bits @ ln_a                      # (2^K,)
        pair_e = np.sum((bits @ pair_J) * bits, axis=1)
        log_w = single_e + pair_e
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        Z = np.sum(w)
        probs_state = w / Z

        # Expected single-site occupancy <sigma_u>
        occ = probs_state @ bits  # (K,)
        val = float(np.sum(occ))
        if mode == '3d_steric' and coop_readout != 0.0 and np.any(G_mat > 0.0):
            # Expected cooperative grazing pair activity
            pair_g = np.sum((bits @ G_mat) * bits, axis=1)
            val += coop_readout * float(np.dot(probs_state, pair_g))
        y[i] = float(val)
    return y


def _plant_motifs_bayesian(
    seq: np.ndarray,
    placements: list[tuple[MotifModel, int, int]],
    rng: np.random.Generator,
    sharpen: float = 2.0,
) -> np.ndarray:
    """Genint-style probabilistic motif planting with Bayesian product-of-PWMs at overlapping bases."""
    L = len(seq)
    log_p = np.zeros((4, L), dtype=np.float64)
    touched = np.zeros(L, dtype=bool)
    for m, pos, strand in placements:
        w = m.record.width
        p = m.probs if strand == 0 else m.probs[::-1, ::-1]
        # Slightly sharpen so planted instances reliably exceed calibrated affinity threshold
        lp = sharpen * np.log(np.maximum(p, 1e-6))
        log_p[:, pos:pos + w] += lp
        touched[pos:pos + w] = True
    out = seq.copy()
    idx_t = np.where(touched)[0]
    if len(idx_t) > 0:
        sub = log_p[:, idx_t]
        sub -= sub.max(axis=0, keepdims=True)
        probs = np.exp(sub)
        probs /= probs.sum(axis=0, keepdims=True)
        cdf = np.cumsum(probs, axis=0)
        u = rng.random(len(idx_t))
        bases = np.sum(u[None, :] > cdf, axis=0).clip(0, 3)
        out[idx_t] = bases
    return out


def generate_dataset(
    models: list[MotifModel],
    clash_kernel: np.ndarray,
    grazing_kernel: np.ndarray,
    n_seqs: int = 12000,
    seq_len: int = 80,
    mode: str = '3d_steric',
    noise_std: float = 0.02,
    seed: int = 42,
    max_close_dp: int = 14,
) -> dict[str, np.ndarray | list]:
    """Generate a genint-PFMC2 dataset of DNA sequences, exact 3D Boltzmann activities, and planted annotations.

    Sequence mixture:
      - 10% pure random background (0 planted motifs)
      - 20% single-motif sequences (sharp single-site main effects & 1st-order PFM signal)
      - 55% pairwise sequences (45% close spacing dp in [-max_close_dp, +max_close_dp] across all 4 orientations;
            10% far spacing |dp| in [18, 34] bp)
      - 15% 3-motif regulatory sequences (multi-body generalization)
    """
    rng = np.random.default_rng(seed)
    M = len(models)
    seqs = rng.integers(0, 4, size=(n_seqs, seq_len), dtype=np.int64)
    annotations: list[list[tuple[int, int, int]]] = []

    for i in range(n_seqs):
        r = rng.random()
        placements: list[tuple[MotifModel, int, int]] = []
        ann: list[tuple[int, int, int]] = []

        if r < 0.10:
            pass  # pure random background
        elif r < 0.30:
            m1 = int(rng.integers(0, M))
            s1 = int(rng.integers(0, 2))
            w1 = models[m1].record.width
            p1 = int(rng.integers(4, seq_len - w1 - 4))
            placements.append((models[m1], p1, s1))
            ann.append((m1, p1, s1))
        elif r < 0.85:
            m1 = int(rng.integers(0, M))
            m2 = int(rng.integers(0, M))
            s1 = int(rng.integers(0, 2))
            s2 = int(rng.integers(0, 2))
            w1, w2 = models[m1].record.width, models[m2].record.width
            if r < 0.76:
                # Close edge-to-edge gap in [-2, +11] bp (either m2 downstream or upstream of m1):
                # both motifs coexist cleanly in DNA while densely scanning 3D clash, grazing, and opposite-face windows.
                gap = int(rng.integers(-2, 12))
                if rng.random() < 0.5:
                    dp = w1 + gap
                else:
                    dp = -(w2 + gap)
            else:
                # Far independent pair (edge gap 16..28 bp)
                gap = int(rng.integers(16, 29))
                dp = (w1 + gap) if (rng.random() < 0.5) else -(w2 + gap)
            p1_lo = max(3, 3 - dp)
            p1_hi = min(seq_len - w1 - 3, seq_len - w2 - 3 - dp)
            if p1_hi <= p1_lo:
                p1 = max(3, min(seq_len - w1 - 3, seq_len // 2 - w1 // 2))
                p2 = max(3, min(seq_len - w2 - 3, p1 + dp))
            else:
                p1 = int(rng.integers(p1_lo, p1_hi + 1))
                p2 = p1 + dp
            placements.append((models[m1], p1, s1))
            placements.append((models[m2], p2, s2))
            ann.append((m1, p1, s1))
            ann.append((m2, p2, s2))
        else:
            # 3-motif sequence (2 close + 1 far or 3 random)
            ms = [int(rng.integers(0, M)) for _ in range(3)]
            ss = [int(rng.integers(0, 2)) for _ in range(3)]
            w0, w1, w2 = [models[m].record.width for m in ms]
            p0 = int(rng.integers(6, 26))
            dp1 = int(rng.integers(-10, 12))
            p1 = max(2, min(seq_len - w1 - 2, p0 + dp1))
            p2 = int(rng.integers(seq_len - w2 - 22, seq_len - w2 - 3))
            for m_i, p_i, s_i in zip(ms, (p0, p1, p2), ss):
                placements.append((models[m_i], p_i, s_i))
                ann.append((m_i, p_i, s_i))

        if placements:
            seqs[i] = _plant_motifs_bayesian(seqs[i], placements, rng)
        annotations.append(ann)

    y_clean = score_sequences_boltzmann(
        seqs, models, clash_kernel, grazing_kernel, mode=mode
    )
    if noise_std > 0.0:
        y = (y_clean + rng.normal(0.0, noise_std, size=n_seqs)).astype(np.float32)
    else:
        y = y_clean.copy()
    return dict(seqs=seqs, y=y, y_clean=y_clean, annotations=annotations)


def export_genint_tsv(
    out_path: Path | str,
    seqs: np.ndarray,
    y: np.ndarray,
    annotations: list[list[tuple[int, int, int]]],
    models: list[MotifModel],
) -> None:
    """Export sequences in genint-style tab-separated format (sequence, activity, planted features)."""
    lines = []
    for i in range(len(seqs)):
        s_str = ''.join(BASES[b] for b in seqs[i])
        if not annotations[i]:
            feat = 'No features'
        else:
            feat = '\t'.join(
                f"{models[m].record.name}\t{pos}{'FR'[st]}" for m, pos, st in annotations[i]
            )
        lines.append(f"{s_str}\t{float(y[i]):.5f}\t{feat}")
    Path(out_path).write_text('\n'.join(lines) + '\n')


def save_panel_metadata(out_path: Path | str, models: list[MotifModel]) -> None:
    meta = []
    for idx, m in enumerate(models):
        r = m.record
        meta.append(
            dict(
                idx=idx,
                name=r.name,
                family=r.family,
                role=m.role,
                path=m.path,
                width=r.width,
                pfm_position=r.pfm_position,
                phi_deg=r.phi_deg,
                r_A=r.r_A,
                z_A=r.z_A,
                rg_A=m.rg_A,
                max_score=m.max_score,
                threshold=m.threshold,
                consensus=''.join(BASES[b] for b in np.argmax(m.probs, axis=0)),
            )
        )
    Path(out_path).write_text(json.dumps(meta, indent=2) + '\n')
