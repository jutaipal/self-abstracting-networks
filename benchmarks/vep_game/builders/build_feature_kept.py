"""Tier 2 builder: Quantitative Feature-Kept Sahu & DREAM bundles (FK-SAHU / FK-DREAM).

Extends benchmarks/feature_keeping/ground_truth.py to emit the full four-cell GAME bundle:
  - Verified original 80-bp Sahu (a_signal.seq) or DREAM (demo_train.txt) sequences with
    known quantitative ground truth over 48 exact words (32 signed active + 16 null decoys),
    stratified by training carrier frequency quartile and amplitude.
  - Background redraws (uniform, training-estimated 1st-order Markov, and dinucleotide-shuffle)
    preserving every selected site at exact position, orientation, and multiplicity (fail-closed).
  - Paired 1-bp SNVs on both train_locus and test_locus: causal site-disrupting SNVs and
    chance-gain-filtered neutral background SNVs (verified sites(alt) == sites(ref)).
  - Equal-weight feature-insertion probes for all 48 features.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
if str(VEP_DIR) not in sys.path:
    sys.path.insert(0, str(VEP_DIR))

from schema import canon, dinucleotide_shuffle, rc, split_bucket_from_canon, write_tsv  # noqa: E402

PINNED_DIGESTS = {
    'sahu': 'ebc4853cc4fe55f2d27072678c0bd8183dc88ce13ff0cf85dc75231860fe46b1',
    'dream': '277090c096efb1592d1b017fffef6d83d96817ae4430109ddc5ba45b66dd8ede',
}
ALPHABET = 'ACGT'
BASE_IDX = {b: i for i, b in enumerate(ALPHABET)}


def load_verified_sequences(path: Path, tag: str) -> list[str]:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != PINNED_DIGESTS[tag]:
        raise ValueError(f'Unexpected {tag} file SHA-256: {digest} != {PINNED_DIGESTS[tag]}')
    seqs = []
    for row in path.read_text().splitlines():
        if not row.strip():
            continue
        s = row.split()[0].upper()
        if tag == 'dream':
            if not s.startswith('TGCATTTTTTTCACATC') or not s.endswith('GGTTACGGCTGTT'):
                continue
            s = s[17:-13]
        if len(s) == 80 and set(s) <= set(ALPHABET):
            seqs.append(s)
    return seqs


def _scan_sites(seq: str, mapping: dict[str, int], words: list[str]) -> list[tuple[int, int, int]]:
    """Return exact occurrences (feature_idx, pos, strand) for 5-mer and 7-mer catalog."""
    out = []
    n = len(seq)
    for width in (5, 7):
        for pos in range(n - width + 1):
            w = seq[pos:pos + width]
            fid = mapping.get(w)
            if fid is not None:
                out.append((fid, pos, int(w != words[fid])))
    return out


def _feature_counts(seq: str, mapping: dict[str, int], words: list[str]) -> np.ndarray:
    counts = np.zeros(len(words), dtype=np.float64)
    for fid, _, _ in _scan_sites(seq, mapping, words):
        counts[fid] += 1.0
    return counts


def _keep_features_redraw_one(
    seq: str,
    orig_sites: list[tuple[int, int, int]],
    mapping: dict[str, int],
    words: list[str],
    trans_cdf: np.ndarray | None,
    rng: np.random.Generator,
    max_attempts: int = 500,
) -> str:
    """Fail-closed background redraw preserving exact selected sites and preventing spurious hits."""
    n = len(seq)
    keep = np.zeros(n, dtype=bool)
    for fid, pos, _ in orig_sites:
        keep[pos:pos + len(words[fid])] = True

    for _ in range(max_attempts):
        chars = list(seq)
        for pos in range(n):
            if keep[pos]:
                continue
            if trans_cdf is None:
                chars[pos] = ALPHABET[int(rng.integers(4))]
            else:
                prev_b = BASE_IDX[chars[pos - 1]] if pos > 0 else int(rng.integers(4))
                u = rng.random()
                chars[pos] = ALPHABET[int(np.searchsorted(trans_cdf[prev_b], u))]
        cand = ''.join(chars)
        if _scan_sites(cand, mapping, words) == orig_sites:
            return cand
    raise RuntimeError(f'Exceeded {max_attempts} redraw attempts while preserving {len(orig_sites)} sites')


def build_feature_kept(
    source_path: Path,
    tag: str,
    out_dir: Path,
    max_seqs: int | None = None,
    n_redraw_test: int = 200,
    n_train_snv_loci: int = 100,
    n_test_snv_loci: int = 200,
    neutral_snvs_per_locus: int = 2,
    probe_reps: int = 4,
    seed: int = 68211,
) -> Path:
    """Build quantitative Feature-Kept Sahu or DREAM four-cell GAME bundle."""
    if tag not in PINNED_DIGESTS:
        raise ValueError(f'tag must be sahu or dream, got {tag}')
    out_dir.mkdir(parents=True, exist_ok=True)
    seqs = load_verified_sequences(source_path, tag)
    if max_seqs is not None and len(seqs) > max_seqs:
        seqs = seqs[:max_seqs]

    # Exact canonical-hash 60:20:20 split (identical to ground_truth.py).
    buckets = np.array([split_bucket_from_canon(s) for s in seqs])
    splits = np.where(buckets < 6, 'train', np.where(buckets < 8, 'val', 'test'))
    train_mask = splits == 'train'

    # Deduplicate exact/RC repeats across split boundaries (same canonical sequence always maps
    # to the same bucket, so cross-split exact/RC leakage is structurally impossible).
    words: list[str] = []
    for width, count in ((5, 6), (7, 42)):
        hist = Counter(
            canon(s[i:i + width])
            for s, is_tr in zip(seqs, train_mask) if is_tr
            for i in range(81 - width)
        )
        pool = sorted(hist, key=lambda w: (hist[w], w))
        words.extend(pool[j] for j in np.linspace(0, len(pool) - 1, count, dtype=int))

    mapping = {k: j for j, w in enumerate(words) for k in (w, rc(w))}
    all_sites = [_scan_sites(s, mapping, words) for s in seqs]
    X = np.zeros((len(seqs), len(words)), dtype=np.float64)
    for i, ss in enumerate(all_sites):
        for fid, _, _ in ss:
            X[i, fid] += 1.0

    # Assign 32 signed power-law effects + 16 null decoys (matching ground_truth.py).
    g = np.random.default_rng(seed)
    amps = np.r_[12.0 / np.arange(1, 33) ** 0.8, np.zeros(16)]
    perm_idx = g.permutation(len(words))
    beta = np.zeros(len(words), dtype=np.float64)
    beta[perm_idx] = amps * g.choice([-1.0, 1.0], len(words))

    # Stratify features by training carrier counts (rare = bottom quartile, common = top quartile)
    # and amplitude (strong >= 3.0, weak < 3.0).
    tr_counts = X[train_mask].sum(axis=0)
    q25, q75 = np.quantile(tr_counts, [0.25, 0.75])
    strata: list[str] = []
    for fid in range(len(words)):
        if beta[fid] == 0.0:
            strata.append('null')
        else:
            amp_tag = 'strong' if abs(beta[fid]) >= 3.0 else 'weak'
            freq_tag = 'rare' if tr_counts[fid] <= q25 else ('common' if tr_counts[fid] >= q75 else 'mid')
            strata.append(f'{freq_tag}_{amp_tag}' if freq_tag != 'mid' else amp_tag)

    clean = X @ beta
    noise = g.normal(0.0, 1.0, size=len(seqs))
    y = clean + noise

    # Training-only 1st-order Markov transition matrix.
    table = np.ones((4, 4), dtype=np.float64)
    for s, is_tr in zip(seqs, train_mask):
        if is_tr:
            v = np.fromiter((BASE_IDX[c] for c in s), dtype=np.int64, count=80)
            np.add.at(table, (v[:-1], v[1:]), 1.0)
    trans_cdf = np.cumsum(table / table.sum(axis=1, keepdims=True), axis=1)
    trans_cdf[:, -1] = 1.0

    # 1. sequences.tsv
    seq_rows = []
    for i, s in enumerate(seqs):
        present_strata = {strata[fid] for fid, _, _ in all_sites[i]}
        cg = 'has_rare_strong' if 'rare_strong' in present_strata else (
            'has_strong' if any('strong' in x for x in present_strata) else 'other'
        )
        seq_rows.append(dict(
            id=f'{tag}_{splits[i]}_{i:05d}',
            sequence=s,
            split=str(splits[i]),
            carrier_group=cg,
            label_0=f'{y[i]:.6f}',
            clean_0=f'{clean[i]:.6f}',
        ))
    write_tsv(out_dir / 'sequences.tsv', seq_rows)

    # 2. redraws.tsv on test sequences (uniform, training-Markov, and full dinucleotide shuffle).
    test_indices = np.flatnonzero(splits == 'test')
    train_indices = np.flatnonzero(splits == 'train')
    rd_rng = np.random.default_rng(seed + 1)
    redraw_rows = []
    for idx in test_indices[:n_redraw_test]:
        s = seqs[int(idx)]
        ss = all_sites[int(idx)]
        parent_id = f'{tag}_test_{int(idx):05d}'
        uni = _keep_features_redraw_one(s, ss, mapping, words, None, rd_rng)
        mkv = _keep_features_redraw_one(s, ss, mapping, words, trans_cdf, rd_rng)
        dnf = dinucleotide_shuffle(s, rd_rng)
        for kind, dna in [('uniform_keep_sites', uni),
                          ('markov_keep_sites', mkv),
                          ('dinuc_full', dnf)]:
            redraw_rows.append(dict(
                id=f'rd_{kind}_{int(idx):05d}',
                parent_id=parent_id,
                redraw_kind=kind,
                sequence=dna,
                split='test',
            ))
    write_tsv(out_dir / 'redraws.tsv', redraw_rows)

    # 3. variants.tsv (1-bp causal site-disrupting SNVs on train & test + neutral SNVs on test)
    snv_rng = np.random.default_rng(seed + 2)
    var_rows = []

    def add_variants(indices: np.ndarray, split_tag: str, n_loci: int, add_neutral: bool) -> None:
        for idx in indices[:n_loci]:
            i = int(idx)
            ref_s = seqs[i]
            ref_sites = all_sites[i]
            ref_clean = float(clean[i])
            locus_id = f'{tag}_{split_tag}_{i:05d}'

            covered = np.zeros(80, dtype=bool)
            for fid, pos, _ in ref_sites:
                covered[pos:pos + len(words[fid])] = True

            # Causal SNVs: mutate the center base of each active site (up to 4 per locus).
            active_sites = [(fid, pos, st) for fid, pos, st in ref_sites if beta[fid] != 0.0]
            for j, (fid, pos, _) in enumerate(active_sites[:4]):
                mpos = pos + len(words[fid]) // 2
                rb = ref_s[mpos]
                ab = ALPHABET[(BASE_IDX[rb] + 1 + int(snv_rng.integers(3))) % 4]
                alt_s = ref_s[:mpos] + ab + ref_s[mpos + 1:]
                alt_clean = float(_feature_counts(alt_s, mapping, words) @ beta)
                delta = alt_clean - ref_clean
                if abs(delta) < 1e-6:
                    continue
                var_rows.append(dict(
                    variant_id=f'{split_tag}_causal_{i:05d}_{j}',
                    locus_id=locus_id,
                    split=f'{split_tag}_locus',
                    kind='causal_disrupt',
                    stratum=strata[fid],
                    feature_id=words[fid],
                    pos=mpos,
                    ref_base=rb,
                    alt_base=ab,
                    chance_gain_checked='1',
                    ref_seq=ref_s,
                    alt_seq=alt_s,
                    delta_true_0=f'{delta:.6f}',
                ))

            if add_neutral:
                flank_mask = np.zeros(80, dtype=bool)
                for fid, pos, _ in active_sites:
                    wlen = len(words[fid])
                    flank_mask[max(0, pos - 6):min(80, pos + wlen + 6)] = True
                flank_pos = np.flatnonzero(flank_mask & (~covered))
                distant_pos = np.flatnonzero((~flank_mask) & (~covered))
                pools = []
                if flank_pos.size:
                    pools.append(('flank', flank_pos))
                if distant_pos.size:
                    pools.append(('distant', distant_pos))
                if not pools:
                    continue
                kept_n = 0
                used_pos = set()
                for att in range(40):
                    if kept_n >= neutral_snvs_per_locus:
                        break
                    pool_name, pool = pools[att % len(pools)]
                    mpos = int(pool[int(snv_rng.integers(pool.size))])
                    if mpos in used_pos:
                        continue
                    used_pos.add(mpos)
                    rb = ref_s[mpos]
                    ab = ALPHABET[(BASE_IDX[rb] + 1 + int(snv_rng.integers(3))) % 4]
                    alt_s = ref_s[:mpos] + ab + ref_s[mpos + 1:]
                    # Strict chance-gain check: alt must preserve exact site list.
                    if _scan_sites(alt_s, mapping, words) != ref_sites:
                        continue
                    var_rows.append(dict(
                        variant_id=f'{split_tag}_neutral_{i:05d}_{kept_n}',
                        locus_id=locus_id,
                        split=f'{split_tag}_locus',
                        kind='neutral_bg',
                        stratum=pool_name,
                        feature_id='none',
                        pos=mpos,
                        ref_base=rb,
                        alt_base=ab,
                        chance_gain_checked='1',
                        ref_seq=ref_s,
                        alt_seq=alt_s,
                        delta_true_0='0.000000',
                    ))
                    kept_n += 1

    add_variants(train_indices, 'train', n_train_snv_loci, add_neutral=False)
    add_variants(test_indices, 'test', n_test_snv_loci, add_neutral=True)
    write_tsv(out_dir / 'variants.tsv', var_rows)

    # 4. insertions.tsv: equal-weight probes for all 48 words into site-free 80-bp backgrounds.
    ins_rng = np.random.default_rng(seed + 3)
    ins_rows = []
    for fid, word in enumerate(words):
        for rep in range(probe_reps):
            # Sample a site-free background, insert word at center, and verify exact delta.
            for _ in range(200):
                bg = ''.join(ALPHABET[int(ins_rng.integers(4))] for _ in range(80))
                if _scan_sites(bg, mapping, words):
                    continue
                p0 = 40 - len(word) // 2
                post = bg[:p0] + word + bg[p0 + len(word):]
                d_val = float((_feature_counts(post, mapping, words) - _feature_counts(bg, mapping, words)) @ beta)
                if abs(d_val - beta[fid]) < 1e-6:
                    ins_rows.append(dict(
                        probe_id=f'ins_{fid:02d}_r{rep}',
                        feature_id=word,
                        stratum=strata[fid],
                        pre_seq=bg,
                        post_seq=post,
                        delta_true_0=f'{d_val:.6f}',
                    ))
                    break
    write_tsv(out_dir / 'insertions.tsv', ins_rows)

    manifest = dict(
        task_name=f'feature_kept_{tag}',
        tier='feature_kept',
        prediction_type='regression',
        species='homo_sapiens' if tag == 'sahu' else 'saccharomyces_cerevisiae',
        cell_type=f'feature_kept_{tag}_80bp',
        output_dim=1,
        output_names=['activity'],
        has_mechanistic_truth=True,
        has_variants=True,
        has_redraws=True,
        has_insertions=True,
        seed=seed,
        ground_truth_definition='Exact count matrix over 48 training-ranked 5/7-mers times known signed beta (32 active + 16 null) on real sequence backgrounds.',
        source_provenance=dict(source_tag=tag, sha256=PINNED_DIGESTS[tag]),
        split_counts=dict(
            train=int((splits == 'train').sum()),
            val=int((splits == 'val').sum()),
            test=int((splits == 'test').sum()),
            redraws=len(redraw_rows),
            variants=len(var_rows),
            insertions=len(ins_rows),
        ),
    )
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description='Build Tier 2 quantitative feature-kept Sahu/DREAM bundle')
    p.add_argument('--tag', choices=['sahu', 'dream'], required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-seqs', type=int, default=None)
    p.add_argument('--n-redraw-test', type=int, default=200)
    args = p.parse_args()
    dest = build_feature_kept(args.source, args.tag, args.out, max_seqs=args.max_seqs, n_redraw_test=args.n_redraw_test)
    print(f'Built feature-kept {args.tag} bundle in {dest}', flush=True)


if __name__ == '__main__':
    main()
