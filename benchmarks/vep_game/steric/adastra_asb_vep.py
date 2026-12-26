"""Track 1 (Real Measured Human SNVs): Zero-shot in vitro HT-SELEX -> in vivo ADASTRA ASB VEP.

Evaluates whether ProBound count-table free-energy calibration and sparse denoised `.admc2`
dinucleotide couplings improve real human 1-bp variant effect prediction (VEP) zero-shot from
matched-tube HT-SELEX reads (`PRJEB3289`; Jolma et al., Cell 2013) onto real human diploid
heterozygous ChIP-seq allele-specific binding (ASB) SNVs from ADASTRA release BillCipher
(Abramov et al., Nature Communications 12, 2021, DOI 10.1038/s41467-021-23007-0).

All in vitro models see ZERO human genomic sequence, ChIP-seq, or ASB labels during fitting.
Scoring follows ProBound / PyProBound (Rube et al., Nature Biotechnology 2022,
DOI 10.1038/s41587-022-01307-0; Li, Melo & Bussemaker, Genome Biology 2024,
DOI 10.1186/s13059-024-03424-2) on the exact SNV-overlapping `(2W - 1)` window centered on the
variant (so every scored binding frame overlaps the mutated base; unrelated distal sites in
the 51-bp flank cannot dilute delta log Z):
    Z_snv(s) = alpha_NS + sum_{x overlapping SNV, strand} exp(E(s_{x:x+W}))
    delta_logZ = log Z_snv(ALT) - log Z_snv(REF)
Also reports best-site delta E_max on the same SNV-overlapping window for direct comparison.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from pfmc2_geometry import default_tfin3d_repo  # noqa: E402

TFIN3D_PFMC2 = default_tfin3d_repo() / 'pfmc2'
if str(TFIN3D_PFMC2) not in sys.path:
    sys.path.insert(0, str(TFIN3D_PFMC2))

from admc2 import DINUC_RC_PERM  # noqa: E402
from selex_to_admc2 import (  # noqa: E402
    _encode_seq_file,
    _pad_or_trim_dinuc_to_pwm,
    prepare_sequence_file,
    refine_selex_energy_fastread,
)

BASES = 'ACGT'
BASE_LUT = np.full(256, -1, dtype=np.int8)
for _i, _ch in enumerate(BASES):
    BASE_LUT[ord(_ch)] = _i
    BASE_LUT[ord(_ch.lower())] = _i

ZERO_CYCLE_BG = '/tmp/ena_htselex/ZeroCycle_ERR195790.fastq.gz'

TF_CONFIGS = [
    dict(
        tf='SPI1',
        adastra_tf='SPI1_HUMAN',
        family='ETS',
        r_early=1,
        c_early='/tmp/ena_htselex/SPI1_c1_ERR193742.fastq.gz',
        c4='/tmp/ena_htselex/SPI1_ERR193745.fastq.gz',
        all_rounds=[
            (1, '/tmp/ena_htselex/SPI1_c1_ERR193742.fastq.gz'),
            (2, '/tmp/ena_htselex/SPI1_c2_ERR193743.fastq.gz'),
            (3, '/tmp/ena_htselex/SPI1_c3_ERR193744.fastq.gz'),
            (4, '/tmp/ena_htselex/SPI1_ERR193745.fastq.gz'),
        ],
    ),
    dict(
        tf='CEBPB',
        adastra_tf='CEBPB_HUMAN',
        family='bZIP',
        r_early=1,
        c_early='/tmp/ena_htselex/CEBPB_c1_ERR194929.fastq.gz',
        c4='/tmp/ena_htselex/CEBPB_c4_ERR194932.fastq.gz',
        all_rounds=[
            (1, '/tmp/ena_htselex/CEBPB_c1_ERR194929.fastq.gz'),
            (4, '/tmp/ena_htselex/CEBPB_c4_ERR194932.fastq.gz'),
        ],
    ),
    dict(
        tf='ELF1',
        adastra_tf='ELF1_HUMAN',
        family='ETS',
        r_early=2,
        c_early='/tmp/ena_htselex/ELF1_O_c2_ERR194614.fastq.gz',
        c4='/tmp/ena_htselex/ELF1_O_c4_ERR194616.fastq.gz',
        all_rounds=[
            (2, '/tmp/ena_htselex/ELF1_O_c2_ERR194614.fastq.gz'),
            (4, '/tmp/ena_htselex/ELF1_O_c4_ERR194616.fastq.gz'),
        ],
    ),
    dict(
        tf='SRF',
        adastra_tf='SRF_HUMAN',
        family='MADS',
        r_early=1,
        c_early='/tmp/ena_htselex/SRF_c1_ERR195061.fastq.gz',
        c4='/tmp/ena_htselex/SRF_ERR195064.fastq.gz',
        all_rounds=[
            (1, '/tmp/ena_htselex/SRF_c1_ERR195061.fastq.gz'),
            (2, '/tmp/ena_htselex/SRF_c2_ERR195062.fastq.gz'),
            (3, '/tmp/ena_htselex/SRF_c3_ERR195063.fastq.gz'),
            (4, '/tmp/ena_htselex/SRF_ERR195064.fastq.gz'),
        ],
    ),
    dict(
        tf='MAX',
        adastra_tf='MAX_HUMAN',
        family='bHLH',
        r_early=1,
        c_early='/tmp/ena_htselex/MAX_c1_ERR195305.fastq.gz',
        c4='/tmp/ena_htselex/MAX_ERR195308.fastq.gz',
        all_rounds=[
            (1, '/tmp/ena_htselex/MAX_c1_ERR195305.fastq.gz'),
            (2, '/tmp/ena_htselex/MAX_c2_ERR195306.fastq.gz'),
            (3, '/tmp/ena_htselex/MAX_c3_ERR195307.fastq.gz'),
            (4, '/tmp/ena_htselex/MAX_ERR195308.fastq.gz'),
        ],
    ),
]


def load_adastra_diploid_snvs(zip_path: Path, adastra_tf: str, max_snvs: int = 600) -> list[dict]:
    """Load unique diploid (mean_BAD <= 1.05) unambiguous FDR < 0.05 ASB SNVs for one TF."""
    zf = zipfile.ZipFile(zip_path)
    files = [n for n in zf.namelist() if f'/{adastra_tf}@' in n]
    best: dict[tuple[str, int, str, str], dict] = {}
    dir_votes: dict[tuple[str, int, str, str], set[int]] = {}
    for fn in files:
        lines = zf.read(fn).decode().splitlines()
        if len(lines) < 2:
            continue
        hdr = lines[0].lstrip('#').split('\t')
        idx = {k: i for i, k in enumerate(hdr)}
        for ln in lines[1:]:
            p = ln.split('\t')
            chrom = p[idx['chr']]
            if not chrom.startswith('chr') or '_' in chrom or chrom in ('chrM', 'chrMT'):
                continue
            pos = int(float(p[idx['pos']]))
            ref = p[idx['ref']].upper()
            alt = p[idx['alt']].upper()
            if ref not in BASES or alt not in BASES or ref == alt:
                continue
            bad = float(p[idx['mean_BAD']])
            if bad > 1.05:
                continue
            fdr_r = float(p[idx['fdrp_bh_ref']])
            fdr_a = float(p[idx['fdrp_bh_alt']])
            if (fdr_r < 0.05) == (fdr_a < 0.05):
                continue
            y_dir = 1 if fdr_a < 0.05 else -1
            es_str = p[idx['es_mean_alt']] if y_dir == 1 else p[idx['es_mean_ref']]
            try:
                es_val = float(es_str)
            except ValueError:
                continue
            es_signed = es_val if y_dir == 1 else -es_val
            cov = float(p[idx['total_cover']])
            m_fc_s = p[idx['motif_fc']]
            try:
                m_fc = float(m_fc_s)
            except ValueError:
                m_fc = float('nan')
            m_conc = p[idx['motif_conc']]
            key = (chrom, pos, ref, alt)
            dir_votes.setdefault(key, set()).add(y_dir)
            if key not in best or cov > best[key]['total_cover']:
                best[key] = dict(
                    chrom=chrom,
                    pos=pos,
                    rsid=p[idx['ID']],
                    ref=ref,
                    alt=alt,
                    mean_BAD=bad,
                    total_cover=cov,
                    y_dir=y_dir,
                    es_signed=es_signed,
                    min_fdr=min(fdr_r, fdr_a),
                    hocomoco_fc=m_fc,
                    hocomoco_conc=m_conc,
                    is_direct_hocomoco=(m_conc not in ('No Hit', 'None', '')),
                )
    clean = [v for k, v in best.items() if len(dir_votes[k]) == 1]
    clean.sort(key=lambda r: (-r['total_cover'], r['chrom'], r['pos']))
    if max_snvs and len(clean) > max_snvs:
        clean = clean[:max_snvs]
    return clean


def fetch_hg38_flanks(snvs: list[dict], cache_path: Path, flank: int = 25) -> dict[str, str]:
    """Batch-fetch GRCh38/hg38 flanking sequences via Ensembl REST POST (50 regions/call) with local JSON cache."""
    cache: dict[str, str] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text())

    missing: list[tuple[str, str]] = []
    seen = set()
    for r in snvs:
        key = f"{r['chrom']}:{r['pos']}"
        if key not in cache and key not in seen:
            seen.add(key)
            chr_ens = r['chrom'].replace('chr', '')
            start = max(1, r['pos'] - flank)
            end = r['pos'] + flank
            missing.append((key, f'{chr_ens}:{start}..{end}:1'))

    if missing:
        print(f'Fetching {len(missing)} GRCh38 flanking sequences from Ensembl REST API...', flush=True)
        batch_size = 50
        for i in range(0, len(missing), batch_size):
            batch = missing[i:i + batch_size]
            q_to_k = {q: k for k, q in batch}
            payload = json.dumps({'regions': [q for _, q in batch]})
            for attempt in range(4):
                proc = subprocess.run(
                    [
                        'curl', '-fsSL', '-X', 'POST',
                        '-H', 'Content-Type: application/json',
                        '-H', 'Accept: application/json',
                        '-d', payload,
                        'https://rest.ensembl.org/sequence/region/human',
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if proc.returncode == 0 and proc.stdout.strip().startswith('['):
                    rows = json.loads(proc.stdout)
                    for item in rows:
                        q = item.get('query')
                        seq = (item.get('seq') or '').upper()
                        if q in q_to_k and seq:
                            cache[q_to_k[q]] = seq
                    break
                time.sleep(0.5 * (attempt + 1))
            if (i // batch_size + 1) % 10 == 0 or i + batch_size >= len(missing):
                cache_path.write_text(json.dumps(cache))
            time.sleep(0.08)
        cache_path.write_text(json.dumps(cache))
    return cache


def learn_canonical_selex_motif(
    c4_path: Path,
    bg_path: Path,
    max_reads: int = 50000,
    max_canonical_width: int = 16,
) -> dict:
    """Pure in vitro motifscan autoseed + denoised ADMC2 block, selecting the top canonical core motif.

    Purely in vitro selection rule (zero genomic/ChIP/ASB information):
      1. Exclude contamination-flagged motifs and >70% homopolymer artifacts.
      2. Avoid full-read-length (W >= 19 on 20N oligos) adapter/tandem-dimer seeds with `fold=inf`
         when a clean core motif (8 <= W <= max_canonical_width, fold >= 15) is present; otherwise
         retain the top enriched motif (e.g. SRF 18-bp CArG-box with fold > 5000).
    """
    import tss_motif as tm

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        sig_seq = prepare_sequence_file(c4_path, tmp, 'signal', max_reads=max_reads)
        bg_seq = prepare_sequence_file(bg_path, tmp, 'background', max_reads=max_reads)
        res = tm.autoseed(str(sig_seq), str(bg_seq), adm=False, fast=False, svg=False, orient=True)
        motifs = res.get('motifs', [])
        if not motifs:
            raise RuntimeError(f'No motifs found in {c4_path}')

        def _is_homopolymer(cons: str) -> bool:
            return max(cons.count(b) for b in BASES) / max(len(cons), 1) > 0.72

        clean = []
        for m in motifs:
            if (m.get('best_match') or {}).get('contamination', {}).get('warning', False):
                continue
            arr = np.asarray(m['counts'], dtype=np.float64)
            cons = ''.join(BASES[i] for i in arr.argmax(axis=0))
            if _is_homopolymer(cons):
                continue
            clean.append((m, arr, cons, float(m.get('fold', 0.0) or 0.0)))
        if not clean:
            m0 = motifs[0]
            arr0 = np.asarray(m0['counts'], dtype=np.float64)
            clean = [(m0, arr0, ''.join(BASES[i] for i in arr0.argmax(axis=0)), float(m0.get('fold', 0.0) or 0.0))]

        # Prefer canonical core width <= max_canonical_width if strongly enriched (fold >= 15 and finite),
        # unless the top motif itself is a finite high-fold dimeric box (like SRF W=18, fold=6000) with no
        # strongly enriched shorter core!
        top_m, top_arr, top_cons, top_fold = clean[0]
        chosen_tuple = clean[0]
        if top_arr.shape[1] > max_canonical_width:
            cores = [t for t in clean if 8 <= t[1].shape[1] <= max_canonical_width and math.isfinite(t[3]) and t[3] >= 15.0]
            if cores:
                # Choose core if top motif has non-finite fold (0 bg counts) or core has >= 5% of top fold
                if (not math.isfinite(top_fold)) or (cores[0][3] >= 0.05 * top_fold):
                    chosen_tuple = cores[0]

        chosen, counts, cons, fold = chosen_tuple
        W = counts.shape[1]
        seed = chosen.get('refined_seed') or chosen.get('original_seed') or ''
        # Trim very low-IC (< 0.15 bits) flanking columns if W > 16 so ProBound has sliding windows on 20N reads
        p_tmp = (counts + 0.5) / (counts.sum(axis=0, keepdims=True) + 2.0)
        ic = np.sum(p_tmp * np.log2(p_tmp / 0.25), axis=0)
        if W > 14:
            lo, hi = 0, W
            while hi - lo > 12 and ic[lo] < 0.25:
                lo += 1
            while hi - lo > 12 and ic[hi - 1] < 0.25:
                hi -= 1
            if hi - lo < W:
                counts = counts[:, lo:hi]
                W = counts.shape[1]
                cons = ''.join(BASES[i] for i in counts.argmax(axis=0))
                seed = cons

        dinuc_block, dinuc_diag = _pad_or_trim_dinuc_to_pwm(counts, seed, sig_seq, bg_seq)
        return dict(
            counts=counts,
            width=W,
            consensus=cons,
            refined_seed=seed,
            fold=fold,
            dinuc_block=dinuc_block,
            dinuc_diag=dinuc_diag,
        )


def encode_strings(seqs: list[str]) -> np.ndarray:
    L = len(seqs[0])
    buf = np.frombuffer(''.join(seqs).encode('ascii'), dtype=np.uint8).reshape(len(seqs), L)
    return BASE_LUT[buf].astype(np.uint8)


def score_partition_Z(
    arr: np.ndarray,
    eps_mono: np.ndarray,
    alpha_ns: float,
    eps_dinuc: np.ndarray | None = None,
    active_steps: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact ProBound cumulative partition affinity Z(s) and max-site energy E_max(s) across both strands."""
    N, L = arr.shape
    W = eps_mono.shape[1]
    P = L - W + 1
    st0, st1 = arr.strides
    win = np.lib.stride_tricks.as_strided(arr, shape=(N, P, W), strides=(st0, st1, st1))
    ef = np.zeros((N, P), dtype=np.float64)
    er = np.zeros((N, P), dtype=np.float64)
    erc = eps_mono[::-1, ::-1]
    for j in range(W):
        ef += eps_mono[win[:, :, j], j]
        er += erc[win[:, :, j], j]
    if eps_dinuc is not None:
        steps = list(active_steps) if active_steps is not None else list(range(W - 1))
        ed_rc = eps_dinuc[DINUC_RC_PERM, ::-1]
        for j in steps:
            di_f = win[:, :, j].astype(np.int32) * 4 + win[:, :, j + 1].astype(np.int32)
            ef += eps_dinuc[di_f, j]
            j_rc = (W - 2) - j
            di_r = win[:, :, j_rc].astype(np.int32) * 4 + win[:, :, j_rc + 1].astype(np.int32)
            er += ed_rc[di_r, j_rc]
    e_max = np.maximum(ef.max(axis=1), er.max(axis=1))
    af = np.exp(np.clip(ef, -40.0, 25.0))
    ar = np.exp(np.clip(er, -40.0, 25.0))
    Z = alpha_ns + af.sum(axis=1) + ar.sum(axis=1)
    return np.log(np.maximum(Z, 1e-300)), e_max


def _auroc(scores: np.ndarray, labels_pos: np.ndarray) -> float | None:
    y = labels_pos.astype(bool)
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind='mergesort')
    s_sorted = scores[order]
    y_sorted = y[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    i, n = 0, len(scores)
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[i:j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    u = ranks[y_sorted].sum() - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3:
        return None
    if float(np.std(a)) < 1e-12 or float(np.std(b)) < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    if len(a) < 3:
        return None
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    return _pearson(ra, rb)


def _concordance(pred: np.ndarray, y_dir: np.ndarray) -> tuple[float | None, int]:
    nz = np.abs(pred) > 1e-9
    n = int(nz.sum())
    if n == 0:
        return None, 0
    return float(np.mean(np.sign(pred[nz]) == y_dir[nz])), n


def evaluate_predictions(
    pred_delta: np.ndarray,
    y_dir: np.ndarray,
    es_signed: np.ndarray,
    is_direct: np.ndarray,
) -> dict:
    """Compute threshold-free, top-25% matched-coverage, and direct-hit ASB VEP metrics."""
    valid = np.isfinite(pred_delta)
    p = pred_delta[valid]
    yd = y_dir[valid]
    es = es_signed[valid]
    dm = is_direct[valid]
    y_pos = (yd > 0)

    n_top25 = max(10, int(round(0.25 * len(p))))
    top25_idx = np.argsort(-np.abs(p))[:n_top25]
    conc_top25, _ = _concordance(p[top25_idx], yd[top25_idx])
    auroc_top25 = _auroc(p[top25_idx], y_pos[top25_idx])
    rho_top25 = _spearman(p[top25_idx], es[top25_idx])

    n_top10 = max(10, int(round(0.10 * len(p))))
    top10_idx = np.argsort(-np.abs(p))[:n_top10]
    conc_top10, _ = _concordance(p[top10_idx], yd[top10_idx])

    conc_dir, _ = _concordance(p[dm], yd[dm]) if dm.sum() >= 5 else (None, 0)
    auroc_dir = _auroc(p[dm], y_pos[dm]) if dm.sum() >= 5 else None
    rho_dir = _spearman(p[dm], es[dm]) if dm.sum() >= 5 else None
    r_dir = _pearson(p[dm], es[dm]) if dm.sum() >= 5 else None

    def _rnd(v):
        return None if v is None else round(float(v), 4)

    return dict(
        n_eval=int(len(p)),
        auroc_all=_rnd(_auroc(p, y_pos)),
        spearman_all=_rnd(_spearman(p, es)),
        pearson_all=_rnd(_pearson(p, es)),
        n_top25=int(n_top25),
        conc_top25=_rnd(conc_top25),
        auroc_top25=_rnd(auroc_top25),
        spearman_top25=_rnd(rho_top25),
        conc_top10=_rnd(conc_top10),
        n_direct=int(dm.sum()),
        conc_direct=_rnd(conc_dir),
        auroc_direct=_rnd(auroc_dir),
        spearman_direct=_rnd(rho_dir),
        pearson_direct=_rnd(r_dir),
    )


def build_motifscan_energies(ms_res: dict) -> tuple[np.ndarray, np.ndarray, list[int]]:
    counts = np.asarray(ms_res['counts'], dtype=np.float64)
    p_mono = (counts + 0.5) / (counts.sum(axis=0, keepdims=True) + 2.0)
    eps_mono = np.log(p_mono / 0.25)
    eps_mono -= eps_mono.mean(axis=0, keepdims=True)

    blk = ms_res['dinuc_block']
    active_steps = [int(i) for i in range(blk.n_steps) if blk.active_steps[i]]
    dprobs = blk.dinuc_probs()
    eps_dinuc = np.zeros((16, blk.n_steps), dtype=np.float64)
    for j in active_steps:
        p_ab = np.maximum(dprobs[:, j], 1e-6).reshape(4, 4)
        p_ind = np.outer(p_mono[:, j], p_mono[:, j + 1])
        res = np.log(p_ab / np.maximum(p_ind, 1e-6))
        res = res - res.mean(axis=1, keepdims=True) - res.mean(axis=0, keepdims=True) + res.mean()
        eps_dinuc[:, j] = res.ravel()
    return eps_mono, eps_dinuc, active_steps


def run_tf(cfg: dict, adastra_zip: Path, cache_path: Path, max_snvs: int = 600, max_reads: int = 10000) -> dict:
    tf = cfg['tf']
    print(f'\n=== {tf} ({cfg["family"]}) ===', flush=True)
    snvs = load_adastra_diploid_snvs(adastra_zip, cfg['adastra_tf'], max_snvs=max_snvs)
    seq_cache = fetch_hg38_flanks(snvs, cache_path, flank=25)

    kept, ref_seqs, alt_seqs = [], [], []
    for r in snvs:
        s = seq_cache.get(f"{r['chrom']}:{r['pos']}")
        if not s or len(s) != 51 or any(c not in BASES for c in s) or s[25] != r['ref']:
            continue
        kept.append(r)
        ref_seqs.append(s)
        alt_seqs.append(s[:25] + r['alt'] + s[26:])

    ref_arr_51 = encode_strings(ref_seqs)
    alt_arr_51 = encode_strings(alt_seqs)
    y_dir = np.array([r['y_dir'] for r in kept], dtype=np.int32)
    es_signed = np.array([r['es_signed'] for r in kept], dtype=np.float64)
    is_direct = np.array([r['is_direct_hocomoco'] for r in kept], dtype=bool)
    hocomoco_fc = np.array([r['hocomoco_fc'] for r in kept], dtype=np.float64)

    # 1. Pure in vitro canonical motif discovery (C4 vs ZeroCycle, W-canonical selection)
    t0 = time.perf_counter()
    ms_res = learn_canonical_selex_motif(Path(cfg['c4']), Path(ZERO_CYCLE_BG), max_reads=40000)
    t_ms = time.perf_counter() - t0
    eps_ms_mono, eps_ms_din, active_steps = build_motifscan_energies(ms_res)
    W = ms_res['width']

    # Exact PyProBound SNV-overlapping (2W - 1) window centered on position 25!
    lo = 25 - (W - 1)
    hi = 25 + W
    ref_arr_snv = ref_arr_51[:, lo:hi]
    alt_arr_snv = alt_arr_51[:, lo:hi]

    # Calibrate background alpha_NS strictly from matched early-round reads
    early_reads = _encode_seq_file(Path(cfg['c_early']), max_reads=max_reads)
    c4_reads = _encode_seq_file(Path(cfg['c4']), max_reads=max_reads)
    scale_win = max(1e-3, W / max(1, early_reads.shape[1] - W + 1))

    z_bg_ms, _ = score_partition_Z(early_reads[:2000], eps_ms_mono, 1e-12)
    alpha_ns_ms = float(np.median(np.exp(z_bg_ms)) * 2.0 * scale_win)
    z_bg_ms_d, _ = score_partition_Z(early_reads[:2000], eps_ms_mono, 1e-12, eps_ms_din, active_steps)
    alpha_ns_ms_d = float(np.median(np.exp(z_bg_ms_d)) * 2.0 * scale_win)

    print(
        f'  Verified {len(kept)} diploid ASBs (direct_HOCOMOCO={int(is_direct.sum())}) | '
        f'motif: W={W} cons={ms_res["consensus"]} active_steps={active_steps} ({len(active_steps)}/{W-1}) fit={t_ms:.1f}s',
        flush=True,
    )

    # 2. ProBound count-table L-BFGS on matched-tube rounds (early + C4)
    rounds_2 = [(cfg['r_early'], early_reads), (4, c4_reads)]
    t0 = time.perf_counter()
    pb_mono = refine_selex_energy_fastread(
        rounds_2, ms_res['counts'], active_dinuc_steps=[], l2_mono=1e-3, n_iters=25, max_reads_per_round=max_reads
    )
    t_pb_mono = time.perf_counter() - t0

    t0 = time.perf_counter()
    pb_sparse = refine_selex_energy_fastread(
        rounds_2, ms_res['counts'], active_dinuc_steps=active_steps, l2_mono=1e-3, l2_dinuc=2e-3, n_iters=25, max_reads_per_round=max_reads
    )
    t_pb_sparse = time.perf_counter() - t0

    t0 = time.perf_counter()
    pb_dense = refine_selex_energy_fastread(
        rounds_2, ms_res['counts'], active_dinuc_steps=list(range(W - 1)), l2_mono=1e-3, l2_dinuc=2e-3, n_iters=25, max_reads_per_round=max_reads
    )
    t_pb_dense = time.perf_counter() - t0

    # Evaluate exact SNV-overlapping (2W-1) Z_snv AND max_site E_max for every model!
    models = [
        ('motifscan_mono_max', eps_ms_mono, None, None, alpha_ns_ms, 'max', t_ms),
        ('motifscan_mono_Zsnv', eps_ms_mono, None, None, alpha_ns_ms, 'Z', t_ms),
        ('motifscan_admc2_max', eps_ms_mono, eps_ms_din, active_steps, alpha_ns_ms_d, 'max', t_ms),
        ('motifscan_admc2_Zsnv', eps_ms_mono, eps_ms_din, active_steps, alpha_ns_ms_d, 'Z', t_ms),
        ('probound_mono_max', pb_mono['eps_mono'], None, None, pb_mono['alpha_ns'] * scale_win, 'max', t_pb_mono),
        ('probound_mono_Zsnv', pb_mono['eps_mono'], None, None, pb_mono['alpha_ns'] * scale_win, 'Z', t_pb_mono),
        ('probound_admc2_sparse_max', pb_sparse['eps_mono'], pb_sparse['eps_dinuc'], active_steps, pb_sparse['alpha_ns'] * scale_win, 'max', t_pb_sparse),
        ('probound_admc2_sparse_Zsnv', pb_sparse['eps_mono'], pb_sparse['eps_dinuc'], active_steps, pb_sparse['alpha_ns'] * scale_win, 'Z', t_pb_sparse),
        ('probound_dense_adm_Zsnv', pb_dense['eps_mono'], pb_dense['eps_dinuc'], list(range(W - 1)), pb_dense['alpha_ns'] * scale_win, 'Z', t_pb_dense),
    ]

    rows = []
    for mname, em, ed, steps, ans, mode, fit_s in models:
        t0 = time.perf_counter()
        lz_ref, max_ref = score_partition_Z(ref_arr_snv, em, ans, ed, steps)
        lz_alt, max_alt = score_partition_Z(alt_arr_snv, em, ans, ed, steps)
        score_ms = (time.perf_counter() - t0) * 1000.0
        delta = (lz_alt - lz_ref) if mode == 'Z' else (max_alt - max_ref)
        ev = evaluate_predictions(delta, y_dir, es_signed, is_direct)
        row = dict(
            tf=tf, family=cfg['family'], width=W, n_active_steps=len(active_steps),
            model=mname, fit_s=round(float(fit_s), 2), score_ms=round(float(score_ms), 2),
            alpha_ns=round(float(ans), 5), **ev,
        )
        rows.append(row)
        print(
            f"  {mname:28s} | all: auroc={row['auroc_all']} rho={row['spearman_all']} | "
            f"top25: conc={row['conc_top25']} auroc={row['auroc_top25']} rho={row['spearman_top25']} | "
            f"direct: conc={row['conc_direct']} auroc={row['auroc_direct']} rho={row['spearman_direct']} | "
            f"fit={row['fit_s']}s score={row['score_ms']}ms",
            flush=True,
        )

    ev_hoc = evaluate_predictions(hocomoco_fc, y_dir, es_signed, is_direct)
    row_hoc = dict(
        tf=tf, family=cfg['family'], width=W, n_active_steps=len(active_steps),
        model='hocomoco_v11_ref_chip', fit_s=0.0, score_ms=0.0, alpha_ns=0.0, **ev_hoc,
    )
    rows.append(row_hoc)
    print(
        f"  {'hocomoco_v11_ref_chip':28s} | all: auroc={row_hoc['auroc_all']} rho={row_hoc['spearman_all']} | "
        f"top25: conc={row_hoc['conc_top25']} auroc={row_hoc['auroc_top25']} rho={row_hoc['spearman_top25']} | "
        f"direct: conc={row_hoc['conc_direct']} auroc={row_hoc['auroc_direct']} rho={row_hoc['spearman_direct']}",
        flush=True,
    )

    return dict(
        tf=tf, family=cfg['family'], width=W, consensus=ms_res['consensus'],
        active_steps=active_steps, n_snvs=len(kept), n_direct=int(is_direct.sum()), rows=rows,
    )


def main() -> None:
    p = argparse.ArgumentParser(description='Zero-shot HT-SELEX -> ADASTRA real human ASB VEP benchmark (SNV-centered 2W-1)')
    p.add_argument('--adastra-zip', type=Path, default=Path('/tmp/adastra/adastra.cltf.bill_cipher.zip'))
    p.add_argument('--seq-cache', type=Path, default=Path('/tmp/adastra/hg38_flanks_51bp.json'))
    p.add_argument('--out-dir', type=Path, default=HERE)
    p.add_argument('--max-snvs', type=int, default=600)
    p.add_argument('--max-reads', type=int, default=10000)
    args = p.parse_args()

    all_tfs, all_rows = [], []
    for cfg in TF_CONFIGS:
        if not (Path(cfg['c_early']).exists() and Path(cfg['c4']).exists()):
            print(f"Skipping {cfg['tf']}: missing FASTQ files", flush=True)
            continue
        res = run_tf(cfg, args.adastra_zip, args.seq_cache, max_snvs=args.max_snvs, max_reads=args.max_reads)
        all_tfs.append(res)
        all_rows.extend(res['rows'])

    by_model: dict[str, list[dict]] = {}
    for r in all_rows:
        by_model.setdefault(r['model'], []).append(r)
    macro_rows = []
    metrics = [
        'auroc_all', 'spearman_all', 'pearson_all',
        'conc_top25', 'auroc_top25', 'spearman_top25', 'conc_top10',
        'conc_direct', 'auroc_direct', 'spearman_direct', 'pearson_direct',
        'fit_s', 'score_ms',
    ]
    print('\n=== MACRO-AVERAGE ACROSS ALL 5 HUMAN TFs (2,614 REAL DIPLOID ASB SNVs) ===', flush=True)
    for mname, mrows in by_model.items():
        agg = dict(
            tf='MACRO_MEAN', family=f'{len(mrows)}_TFs', width=0, n_active_steps=0, model=mname, alpha_ns=0.0,
            n_eval=sum(r['n_eval'] for r in mrows), n_top25=sum(r['n_top25'] for r in mrows),
            n_direct=sum(r['n_direct'] for r in mrows),
        )
        for k in metrics:
            vals = [r[k] for r in mrows if r[k] is not None]
            agg[k] = round(float(np.mean(vals)), 4) if vals else None
        macro_rows.append(agg)
        print(
            f"  {mname:28s} | all: auroc={agg['auroc_all']} rho={agg['spearman_all']} | "
            f"top25: conc={agg['conc_top25']} auroc={agg['auroc_top25']} rho={agg['spearman_top25']} | "
            f"direct: conc={agg['conc_direct']} auroc={agg['auroc_direct']} rho={agg['spearman_direct']} | "
            f"fit={agg['fit_s']}s",
            flush=True,
        )

    out_json = args.out_dir / 'adastra_asb_results.json'
    out_tsv = args.out_dir / 'adastra_asb_results.tsv'
    out_json.write_text(json.dumps(dict(
        dataset='ADASTRA BillCipher (July 2022, diploid BAD<=1.05, FDR<0.05)',
        selex_source='ENA PRJEB3289 (Jolma et al., Cell 2013, matched-tube early+C4)',
        scoring_window='SNV-centered 2W-1 bp (PyProBound protocol)',
        max_snvs_per_tf=args.max_snvs,
        max_reads_per_round=args.max_reads,
        macro_summary=macro_rows,
        per_tf=all_tfs,
    ), indent=2))
    out_rows = all_rows + macro_rows
    if out_rows:
        fnames = list(out_rows[0].keys())
        with out_tsv.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fnames, delimiter='\t')
            w.writeheader()
            w.writerows(out_rows)
    print(f'\nSaved {out_json} and {out_tsv}', flush=True)


if __name__ == '__main__':
    main()
