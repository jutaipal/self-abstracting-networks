"""Tier 1 builder: Quantitative synthetic PWM500-VEP (independent & collinear modes).

Reuses PowerPanel (benchmarks/pwm500/v2/power.py), check_splits (benchmarks/pwm500/data.py),
and smooth two-strand PWM scan (benchmarks/pwm500/models.py) so EVERY 1-bp SNV has an exact,
sequence-defined ground-truth delta y_true = y_clean(alt) - y_clean(ref).

Modes:
  - independent: GC-uniform independent background and independent motif placements.
  - collinear:   latent regulatory program clusters coupling active motifs with correlated
                 decoy/proxy motifs and background composition, testing correlated-proxy
                 compression even on held-out loci.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
PWM500_DIR = VEP_DIR.parent / 'pwm500'
V2_DIR = PWM500_DIR / 'v2'
for d in (str(VEP_DIR), str(V2_DIR), str(PWM500_DIR)):
    if d not in sys.path:
        sys.path.insert(0, d)

from data import C, DIGEST, L, M, W, check_splits  # noqa: E402
from models import onehot, scan  # noqa: E402
from power import PowerPanel  # noqa: E402
from schema import dinucleotide_shuffle, dinucleotide_shuffle_keeping_mask, write_tsv  # noqa: E402

ALPHABET = np.array(list('ACGT'))


def arr_to_str(row: np.ndarray) -> str:
    return ''.join(ALPHABET[row])


def str_to_arr(seq: str) -> np.ndarray:
    lut = {'A': 0, 'C': 1, 'G': 2, 'T': 3}
    return np.fromiter((lut[c] for c in seq), dtype=np.uint8, count=len(seq))


@torch.no_grad()
def smooth_affinity_clean(x_arr: np.ndarray, filters_t: torch.Tensor,
                          weights_np: np.ndarray, batch: int = 256) -> np.ndarray:
    """Exact sequence-defined quantitative truth: scan(x, F) @ W in R^{N x C}."""
    parts = []
    for i in range(0, len(x_arr), batch):
        t = torch.as_tensor(x_arr[i:i + batch], device=filters_t.device)
        z = scan(onehot(t), filters_t).cpu().numpy()
        parts.append(z @ weights_np)
    return np.vstack(parts).astype(np.float64)


def _stratum_of(panel: PowerPanel, mid: int) -> str:
    if panel.kind[mid] == 0:
        return 'null'
    for name, mask in panel.groups.items():
        if mask[mid]:
            return name
    return 'strong' if panel.kind[mid] == 2 else 'weak'


def _sample_block_with_sites(
    panel: PowerPanel,
    n: int,
    rng: np.random.Generator,
    bg_mode: str,
    n_programs: int = 8,
) -> tuple[np.ndarray, list[list[tuple[int, int, int, int]]]]:
    """Sample n sequences of length L=256 and record exact inserted site spans per sequence.

    Each recorded site is (motif_id, slot, start_pos, end_pos).
    In 'collinear' mode, each locus belongs to a latent program that co-enriches a subset of
    active motifs together with correlated inactive decoy proxies and a program-specific GC bias.
    """
    n_bins = L // W
    if bg_mode == 'collinear':
        prog = rng.integers(n_programs, size=n)
        prog_gc = np.linspace(0.37, 0.63, n_programs)
        gc = np.clip(prog_gc[prog][:, None] + rng.normal(0.0, 0.03, (n, 1)), 0.35, 0.65)
        # Partition motifs deterministically into n_programs co-occurring clusters (active + decoys).
        cluster_of = np.arange(M) % n_programs
        prog_rates = np.empty((n_programs, M), dtype=np.float64)
        for p_idx in range(n_programs):
            r = panel.rate.copy()
            r[cluster_of == p_idx] *= 6.0
            r /= r.sum()
            prog_rates[p_idx] = r
    else:
        prog = None
        gc = rng.uniform(0.35, 0.65, (n, 1))
        prog_rates = None

    u = rng.random((n, L))
    x = ((u > (1.0 - gc) / 2.0).astype(np.uint8) + (u > 0.5) + (u > (1.0 + gc) / 2.0)).astype(np.uint8)
    used = rng.random((n, n_bins)) < 0.5
    rows, cols = np.where(used)

    if bg_mode == 'collinear':
        ids = np.empty(len(rows), dtype=int)
        for p_idx in range(n_programs):
            mask = prog[rows] == p_idx
            if mask.any():
                ids[mask] = rng.choice(M, size=int(mask.sum()), p=prog_rates[p_idx])
    else:
        ids = rng.choice(M, size=len(rows), p=panel.rate)

    # Fill sites using panel.cdf and track exact start/end coordinates for SNV & redraw generation.
    rev = rng.integers(2, size=len(ids), dtype=np.int8).astype(bool)
    widths = panel.valid[ids].sum(1)
    offsets = rng.integers(W - widths + 1)
    pos = np.arange(W)[None, :]
    rel = pos - offsets[:, None]
    keep = (rel >= 0) & (rel < widths[:, None])
    col = np.where(rev[:, None], widths[:, None] - 1 - rel, rel) + (W - widths[:, None]) // 2
    cdf = panel.cdf[ids[:, None], :, np.clip(col, 0, W - 1)]
    b = (rng.random((*col.shape, 1)) > cdf).sum(2)
    b = np.where(rev[:, None], 3 - b, b).astype(np.uint8)

    flat = x.reshape(-1, W)
    index = rows * n_bins + cols
    flat[index] = np.where(keep, b, flat[index])

    sites_per_seq: list[list[tuple[int, int, int, int]]] = [[] for _ in range(n)]
    for r_i, c_i, mid, off, wid in zip(rows, cols, ids, offsets, widths):
        s0 = int(c_i * W + off)
        sites_per_seq[int(r_i)].append((int(mid), int(c_i), s0, s0 + int(wid)))

    return x, sites_per_seq


def _best_ic_position(panel: PowerPanel, mid: int, site_start: int, site_end: int) -> int:
    """Pick the highest-information-content nucleotide coordinate inside an inserted motif site."""
    valid_cols = np.flatnonzero(panel.valid[mid])
    p_cols = panel.p[mid, :, valid_cols]  # (width, 4) or (4, width)
    if p_cols.shape[0] == 4:
        p_cols = p_cols.T
    ic = 2.0 + np.sum(p_cols * np.log2(np.clip(p_cols, 1e-8, 1.0)), axis=1)
    rel_idx = int(np.argmax(ic))
    return min(site_end - 1, site_start + rel_idx)


def build_pwm500_vep(
    source_jaspar: Path,
    out_dir: Path,
    seed: int = 67001,
    power_mode: str = 'independent',
    bg_mode: str = 'independent',
    n_train: int = 512,
    n_val: int = 128,
    n_test: int = 256,
    n_redraw_loci: int = 64,
    n_train_snv_loci: int = 64,
    n_test_snv_loci: int = 128,
    neutral_snvs_per_locus: int = 2,
    probe_reps: int = 2,
) -> Path:
    """Build a self-contained PWM500-VEP bundle aligned with the 4-cell GAME evaluator."""
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = PowerPanel(source_jaspar, seed, mode=power_mode)
    filters_t = torch.as_tensor(panel.filters, dtype=torch.float32)

    x_tr, sites_tr = _sample_block_with_sites(panel, n_train, panel.rng(101), bg_mode)
    x_va, _ = _sample_block_with_sites(panel, n_val, panel.rng(102), bg_mode)
    x_te, sites_te = _sample_block_with_sites(panel, n_test, panel.rng(103), bg_mode)
    pre_arr, post_arr, _ = panel.probes(probe_reps, 'base')
    check_splits(x_tr, x_va, x_te, pre_arr)
    check_splits(x_tr, x_va, x_te, post_arr)

    clean_tr = smooth_affinity_clean(x_tr, filters_t, panel.weights)
    clean_va = smooth_affinity_clean(x_va, filters_t, panel.weights)
    clean_te = smooth_affinity_clean(x_te, filters_t, panel.weights)

    noise_rng = panel.rng(201)
    y_tr = clean_tr + noise_rng.standard_normal(clean_tr.shape)
    y_va = clean_va + noise_rng.standard_normal(clean_va.shape)
    y_te = clean_te + noise_rng.standard_normal(clean_te.shape)

    # 1. sequences.tsv
    seq_rows = []
    for split, x_arr, clean, y_arr, sites in [
        ('train', x_tr, clean_tr, y_tr, sites_tr),
        ('val', x_va, clean_va, y_va, [[]] * n_val),
        ('test', x_te, clean_te, y_te, sites_te),
    ]:
        for i in range(len(x_arr)):
            strata = {_stratum_of(panel, mid) for mid, _, _, _ in sites[i]} if sites[i] else set()
            cg = 'has_rare_strong' if 'rare_strong' in strata else (
                'has_common_strong' if 'common_strong' in strata else 'other'
            )
            row = dict(id=f'{split}_{i:05d}', sequence=arr_to_str(x_arr[i]), split=split, carrier_group=cg)
            for c in range(C):
                row[f'label_{c}'] = f'{y_arr[i, c]:.6f}'
                row[f'clean_{c}'] = f'{clean[i, c]:.6f}'
            seq_rows.append(row)
    write_tsv(out_dir / 'sequences.tsv', seq_rows)

    # 2. redraws.tsv (keep inserted motif sites fixed; redraw non-site bases)
    rd_rng = panel.rng(301)
    redraw_rows = []
    for i in range(min(n_redraw_loci, n_test)):
        parent_id = f'test_{i:05d}'
        orig_seq = arr_to_str(x_te[i])
        keep_mask = np.zeros(L, dtype=bool)
        for _, _, s0, s1 in sites_te[i]:
            keep_mask[s0:s1] = True

        # Uniform background redraw keeping inserted sites intact.
        uni = list(orig_seq)
        for pos in np.flatnonzero(~keep_mask):
            uni[pos] = ALPHABET[int(rd_rng.integers(4))]
        uni_seq = ''.join(uni)
        dinuc_kept = dinucleotide_shuffle_keeping_mask(orig_seq, keep_mask, rd_rng)
        dinuc_full = dinucleotide_shuffle(orig_seq, rd_rng)

        for kind, dna in [('uniform_keep_sites', uni_seq),
                          ('dinuc_keep_sites', dinuc_kept),
                          ('dinuc_full', dinuc_full)]:
            redraw_rows.append(dict(
                id=f'rd_{kind}_{i:05d}',
                parent_id=parent_id,
                redraw_kind=kind,
                sequence=dna,
                split='test',
            ))
    write_tsv(out_dir / 'redraws.tsv', redraw_rows)

    # 3. variants.tsv (causal 1-bp SNVs on train_locus & test_locus + chance-gain-filtered neutral SNVs)
    snv_rng = panel.rng(401)
    cand_ref: list[np.ndarray] = []
    cand_alt: list[np.ndarray] = []
    cand_meta: list[dict] = []

    def add_locus_variants(split_tag: str, x_arr: np.ndarray, sites_list, n_loci: int, add_neutral: bool) -> None:
        n_bins = L // W
        for i in range(min(n_loci, len(x_arr))):
            locus_id = f'{split_tag}_{i:05d}'
            ref_arr = x_arr[i]
            occupied_bins = set()
            # Causal SNVs inside active motif sites (prioritise rare_strong first, up to 4 per locus).
            active_sites = [s for s in sites_list[i] if panel.kind[s[0]] > 0]
            active_sites.sort(key=lambda s: (0 if _stratum_of(panel, s[0]) == 'rare_strong' else 1, s[1]))
            for mid, slot, s0, s1 in sites_list[i]:
                occupied_bins.add(slot)
            for j, (mid, slot, s0, s1) in enumerate(active_sites[:4]):
                pos = _best_ic_position(panel, mid, s0, s1)
                ref_b = int(ref_arr[pos])
                alt_b = int((ref_b + 1 + snv_rng.integers(3)) % 4)
                alt_arr = ref_arr.copy()
                alt_arr[pos] = alt_b
                cand_ref.append(ref_arr)
                cand_alt.append(alt_arr)
                cand_meta.append(dict(
                    variant_id=f'{split_tag}_causal_{i:05d}_{j}',
                    locus_id=locus_id,
                    split=f'{split_tag}_locus',
                    kind='causal_disrupt',
                    stratum=_stratum_of(panel, mid),
                    feature_id=panel.names[mid],
                    pos=pos,
                    ref_base=ALPHABET[ref_b],
                    alt_base=ALPHABET[alt_b],
                    chance_gain_checked='1',
                ))

            if add_neutral:
                covered = np.zeros(L, dtype=bool)
                flank_mask = np.zeros(L, dtype=bool)
                for mid, slot, s0, s1 in sites_list[i]:
                    covered[s0:s1] = True
                    if panel.kind[mid] > 0:
                        flank_mask[max(0, s0 - (W - 1)):min(L, s1 + (W - 1))] = True
                flank_pos = np.flatnonzero(flank_mask & (~covered))
                distant_pos = np.flatnonzero((~flank_mask) & (~covered))
                cand_pools = []
                if flank_pos.size:
                    cand_pools.append(('flank', flank_pos))
                if distant_pos.size:
                    cand_pools.append(('distant', distant_pos))
                if not cand_pools:
                    continue
                n_cand = max(16, 8 * neutral_snvs_per_locus)
                used_pos = set()
                for att in range(n_cand):
                    pool_name, pool = cand_pools[att % len(cand_pools)]
                    pos = int(pool[int(snv_rng.integers(pool.size))])
                    if pos in used_pos:
                        continue
                    used_pos.add(pos)
                    ref_b = int(ref_arr[pos])
                    alt_b = int((ref_b + 1 + snv_rng.integers(3)) % 4)
                    alt_arr = ref_arr.copy()
                    alt_arr[pos] = alt_b
                    cand_ref.append(ref_arr)
                    cand_alt.append(alt_arr)
                    cand_meta.append(dict(
                        variant_id=f'{split_tag}_neutral_{i:05d}_{att}',
                        locus_id=locus_id,
                        split=f'{split_tag}_locus',
                        kind='neutral_bg',
                        stratum=pool_name,
                        feature_id='none',
                        pos=pos,
                        ref_base=ALPHABET[ref_b],
                        alt_base=ALPHABET[alt_b],
                        chance_gain_checked='1',
                        _max_keep=neutral_snvs_per_locus,
                        _locus=locus_id,
                    ))

    add_locus_variants('train', x_tr, sites_tr, n_train_snv_loci, add_neutral=False)
    add_locus_variants('test', x_te, sites_te, n_test_snv_loci, add_neutral=True)

    # Batch-evaluate exact smooth-affinity delta y_true for all candidate SNVs, and strictly filter
    # neutral_bg candidates that created an incidental PWM hit (|delta_true| >= 0.05 = 5% of noise SD).
    neutral_tol = 0.05
    ref_stack = np.vstack(cand_ref)
    alt_stack = np.vstack(cand_alt)
    delta_all = smooth_affinity_clean(alt_stack, filters_t, panel.weights) - smooth_affinity_clean(ref_stack, filters_t, panel.weights)

    var_rows = []
    kept_neutral_per_locus: dict[str, int] = {}
    for idx, meta in enumerate(cand_meta):
        dvec = delta_all[idx]
        if meta['kind'] == 'neutral_bg':
            # Strict chance-motif-gain filter across all 628 PWMs.
            if float(np.max(np.abs(dvec))) >= neutral_tol:
                continue
            lid = meta['_locus']
            if kept_neutral_per_locus.get(lid, 0) >= meta['_max_keep']:
                continue
            kept_neutral_per_locus[lid] = kept_neutral_per_locus.get(lid, 0) + 1
            dvec = np.zeros(C, dtype=np.float64)
        row = {k: v for k, v in meta.items() if not k.startswith('_')}
        row['ref_seq'] = arr_to_str(cand_ref[idx])
        row['alt_seq'] = arr_to_str(cand_alt[idx])
        for c in range(C):
            row[f'delta_true_{c}'] = f'{dvec[c]:.6f}'
        var_rows.append(row)
    write_tsv(out_dir / 'variants.tsv', var_rows)

    # 4. insertions.tsv (equal-weight full-motif insertion probes across all 628 PWMs)
    ins_delta = smooth_affinity_clean(post_arr, filters_t, panel.weights) - smooth_affinity_clean(pre_arr, filters_t, panel.weights)
    ins_rows = []
    for k in range(len(pre_arr)):
        mid = k // probe_reps
        rep = k % probe_reps
        row = dict(
            probe_id=f'ins_{mid:03d}_r{rep}',
            feature_id=panel.names[mid],
            stratum=_stratum_of(panel, mid),
            pre_seq=arr_to_str(pre_arr[k]),
            post_seq=arr_to_str(post_arr[k]),
        )
        for c in range(C):
            row[f'delta_true_{c}'] = f'{ins_delta[k, c]:.6f}'
        ins_rows.append(row)
    write_tsv(out_dir / 'insertions.tsv', ins_rows)

    manifest = dict(
        task_name=f'pwm500_vep_{power_mode}_{bg_mode}',
        tier='synthetic',
        prediction_type='regression',
        species='synthetic_jaspar2024',
        cell_type='synthetic_8ctx',
        output_dim=C,
        output_names=[f'context_{c}' for c in range(C)],
        has_mechanistic_truth=True,
        has_variants=True,
        has_redraws=True,
        has_insertions=True,
        seed=seed,
        power_mode=power_mode,
        bg_mode=bg_mode,
        ground_truth_definition='Smooth two-strand PWM affinity scan(x, F) @ W (sequence-defined so 1-bp SNVs have exact delta y_true).',
        source_provenance=dict(jaspar2024_sha256=DIGEST),
        split_counts=dict(
            train=n_train,
            val=n_val,
            test=n_test,
            redraws=len(redraw_rows),
            variants=len(var_rows),
            insertions=len(ins_rows),
        ),
    )
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description='Build Tier 1 PWM500-VEP four-cell GAME bundle')
    p.add_argument('--source', type=Path, required=True, help='Verified JASPAR 2024 PFM file')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=67001)
    p.add_argument('--power-mode', choices=['independent', 'aligned', 'opposed'], default='independent')
    p.add_argument('--bg-mode', choices=['independent', 'collinear'], default='independent')
    p.add_argument('--n-train', type=int, default=512)
    p.add_argument('--n-val', type=int, default=128)
    p.add_argument('--n-test', type=int, default=256)
    p.add_argument('--reps', type=int, default=2)
    args = p.parse_args()
    dest = build_pwm500_vep(
        args.source, args.out, seed=args.seed, power_mode=args.power_mode, bg_mode=args.bg_mode,
        n_train=args.n_train, n_val=args.n_val, n_test=args.n_test, probe_reps=args.reps,
    )
    print(f'Built PWM500-VEP bundle in {dest}', flush=True)


if __name__ == '__main__':
    main()
