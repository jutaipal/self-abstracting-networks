"""Tier 3 builder: Raw Experimental Sahu (EXP-SAHU) and Raw Experimental DREAM (EXP-DREAM).

Strictly separates:
  1. dream_demo             - Verified DREAM 2022 demo_train.txt (real measured yeast expression;
                              5,197 intact 80-bp variable regions; canonical-hash 60:20:20 split;
                              never uses byte-identical demo_val.txt).
  2. dream_official         - Full DREAM 2022 training + official designed test TSVs, separating
                              total-sequence scoring (random & native promoters) from paired
                              measured SNV delta-expression scoring in variants.tsv.
  3. sahu_signal_vs_shuffle - Verified Sahu a_signal.seq vs 80bpshuffled.seq (explicitly labeled
                              as binary signal-vs-shuffled control, NOT measured inactive promoters).
  4. sahu_quantitative      - Quantitative Sahu et al. 2022 (Zenodo 5101420 / GEO GSE180158) TSV
                              ingestor preserving assay/cell_type/group split isolation and optional
                              measured variant pairs.

No mechanistic ground truth is invented for raw experimental tasks (has_mechanistic_truth=False).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
VEP_DIR = HERE.parent
if str(VEP_DIR) not in sys.path:
    sys.path.insert(0, str(VEP_DIR))

from schema import canon, dinucleotide_shuffle, sha256_file, split_bucket_from_canon, write_tsv  # noqa: E402

DREAM_DEMO_SHA256 = '277090c096efb1592d1b017fffef6d83d96817ae4430109ddc5ba45b66dd8ede'
SAHU_SIGNAL_SHA256 = 'ebc4853cc4fe55f2d27072678c0bd8183dc88ce13ff0cf85dc75231860fe46b1'
DREAM_LEFT_FLANK = 'TGCATTTTTTTCACATC'
DREAM_RIGHT_FLANK = 'GGTTACGGCTGTT'
ACGT = set('ACGT')


def _gc_stratum(seq: str) -> str:
    gc = (seq.count('G') + seq.count('C')) / max(1, len(seq))
    return 'gc_low' if gc < 0.42 else ('gc_high' if gc > 0.58 else 'gc_mid')


def build_dream_demo(
    demo_train_path: Path,
    out_dir: Path,
    n_redraw_test: int = 200,
    seed: int = 68221,
) -> Path:
    """Build EXP-DREAM demo bundle from verified demo_train.txt (real measured expression)."""
    digest = sha256_file(demo_train_path)
    if digest != DREAM_DEMO_SHA256:
        raise ValueError(f'Unexpected demo_train.txt SHA-256: {digest} != {DREAM_DEMO_SHA256}')
    out_dir.mkdir(parents=True, exist_ok=True)

    # Filter intact 110-nt constructs with exact fixed flanks and average any exact/RC duplicates.
    by_canon: dict[str, tuple[str, list[float]]] = {}
    for line in demo_train_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        raw_s = parts[0].upper()
        if not raw_s.startswith(DREAM_LEFT_FLANK) or not raw_s.endswith(DREAM_RIGHT_FLANK):
            continue
        var_s = raw_s[len(DREAM_LEFT_FLANK):-len(DREAM_RIGHT_FLANK)]
        if len(var_s) != 80 or not (set(var_s) <= ACGT):
            continue
        val = float(parts[1])
        key = canon(var_s)
        if key not in by_canon:
            by_canon[key] = (var_s, [val])
        else:
            by_canon[key][1].append(val)

    seq_rows = []
    test_rows_for_rd = []
    counts = dict(train=0, val=0, test=0)
    for i, (key, (seq, vals)) in enumerate(sorted(by_canon.items())):
        b = split_bucket_from_canon(seq)
        sp = 'train' if b < 6 else ('val' if b < 8 else 'test')
        counts[sp] += 1
        y_mean = float(np.mean(vals))
        sid = f'dream_demo_{sp}_{i:05d}'
        row = dict(
            id=sid,
            sequence=seq,
            split=sp,
            carrier_group=_gc_stratum(seq),
            label_0=f'{y_mean:.6f}',
        )
        seq_rows.append(row)
        if sp == 'test':
            test_rows_for_rd.append((sid, seq))
    write_tsv(out_dir / 'sequences.tsv', seq_rows)

    rng = np.random.default_rng(seed)
    redraw_rows = []
    for sid, seq in test_rows_for_rd[:n_redraw_test]:
        redraw_rows.append(dict(
            id=f'rd_dinuc_full_{sid}',
            parent_id=sid,
            redraw_kind='dinuc_full',
            sequence=dinucleotide_shuffle(seq, rng),
            split='test',
        ))
    write_tsv(out_dir / 'redraws.tsv', redraw_rows)

    manifest = dict(
        task_name='exp_dream_demo',
        tier='experimental',
        prediction_type='regression',
        species='saccharomyces_cerevisiae',
        cell_type='yeast_promoter_ypd',
        output_dim=1,
        output_names=['expression'],
        has_mechanistic_truth=False,
        has_variants=False,
        has_redraws=True,
        has_insertions=False,
        notes='Real measured yeast expression from DREAM 2022 demo_train.txt (demo_val.txt excluded as byte-identical). Predictive GC strata only; no mechanistic ground truth.',
        source_provenance=dict(
            doi='10.1038/s41587-024-02414-w',
            repo='https://github.com/de-Boer-Lab/random-promoter-dream-challenge-2022',
            commit='f7b2e197f673319aaae3ef460b7f9980f74304af',
            demo_train_sha256=digest,
        ),
        split_counts=dict(**counts, redraws=len(redraw_rows)),
    )
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return out_dir


def build_dream_official(
    train_tsv: Path,
    test_seq_tsv: Path,
    out_dir: Path,
    snv_tsv: Path | None = None,
    n_redraw_test: int = 200,
    seed: int = 68222,
) -> Path:
    """Ingest full DREAM 2022 training + designed test sets (+ measured SNV pairs if supplied).

    Expected TSV columns:
      train_tsv:    sequence, expression  (tab-separated, header optional if 2 cols)
      test_seq_tsv: id, sequence, expression, subset  (e.g. random, native, high, low)
      snv_tsv:      variant_id, locus_id, ref_seq, alt_seq, delta_expression, [pos, ref_base, alt_base, stratum]
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_rows = []
    test_for_rd = []
    counts = dict(train=0, val=0, test=0)
    seen_test_canon: set[str] = set()

    with test_seq_tsv.open('r', newline='') as f:
        for i, r in enumerate(csv.DictReader(f, delimiter='\t')):
            s = r['sequence'].strip().upper()
            if not s or not (set(s) <= ACGT):
                continue
            seen_test_canon.add(canon(s))
            sid = r.get('id') or f'dream_test_{i:06d}'
            subset = r.get('subset') or 'designed_test'
            seq_rows.append(dict(
                id=sid,
                sequence=s,
                split='test',
                carrier_group=subset,
                label_0=f'{float(r["expression"]):.6f}',
            ))
            counts['test'] += 1
            if len(test_for_rd) < n_redraw_test:
                test_for_rd.append((sid, s))

    with train_tsv.open('r', newline='') as f:
        reader = csv.reader(f, delimiter='\t')
        for i, parts in enumerate(reader):
            if len(parts) < 2:
                continue
            s = parts[0].strip().upper()
            if i == 0 and not (set(s) <= ACGT):
                continue
            if not s or not (set(s) <= ACGT):
                continue
            if canon(s) in seen_test_canon:
                raise ValueError(f'Exact/RC overlap between train and official test at row {i}')
            b = split_bucket_from_canon(s)
            sp = 'train' if b < 9 else 'val'
            counts[sp] += 1
            seq_rows.append(dict(
                id=f'dream_{sp}_{i:07d}',
                sequence=s,
                split=sp,
                carrier_group='random_train',
                label_0=f'{float(parts[1]):.6f}',
            ))
    write_tsv(out_dir / 'sequences.tsv', seq_rows)

    rng = np.random.default_rng(seed)
    redraw_rows = [
        dict(id=f'rd_dinuc_full_{sid}', parent_id=sid, redraw_kind='dinuc_full',
             sequence=dinucleotide_shuffle(s, rng), split='test')
        for sid, s in test_for_rd
    ]
    write_tsv(out_dir / 'redraws.tsv', redraw_rows)

    var_rows = []
    if snv_tsv is not None:
        with snv_tsv.open('r', newline='') as f:
            for i, r in enumerate(csv.DictReader(f, delimiter='\t')):
                var_rows.append(dict(
                    variant_id=r.get('variant_id') or f'dream_snv_{i:06d}',
                    locus_id=r.get('locus_id') or f'locus_{i:06d}',
                    split='test_locus',
                    kind='experimental_snv',
                    stratum=r.get('stratum') or 'all',
                    feature_id=r.get('feature_id') or 'measured',
                    pos=r.get('pos', ''),
                    ref_base=r.get('ref_base', ''),
                    alt_base=r.get('alt_base', ''),
                    chance_gain_checked='0',
                    ref_seq=r['ref_seq'].strip().upper(),
                    alt_seq=r['alt_seq'].strip().upper(),
                    delta_true_0=f'{float(r["delta_expression"]):.6f}',
                ))
        write_tsv(out_dir / 'variants.tsv', var_rows)

    manifest = dict(
        task_name='exp_dream_official',
        tier='experimental',
        prediction_type='regression',
        species='saccharomyces_cerevisiae',
        cell_type='yeast_promoter_ypd',
        output_dim=1,
        output_names=['expression'],
        has_mechanistic_truth=False,
        has_variants=bool(var_rows),
        has_redraws=bool(redraw_rows),
        has_insertions=False,
        source_provenance=dict(
            doi='10.1038/s41587-024-02414-w',
            train_sha256=sha256_file(train_tsv),
            test_sha256=sha256_file(test_seq_tsv),
            snv_sha256=sha256_file(snv_tsv) if snv_tsv is not None else None,
        ),
        split_counts=dict(**counts, redraws=len(redraw_rows), variants=len(var_rows)),
    )
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return out_dir


def _read_80bp_seq_file(path: Path) -> list[str]:
    """Read 80-bp ACGT sequences, skipping log headers (such as 80bpshuffled.seq)."""
    out = []
    for line in path.read_text().splitlines():
        tok = line.strip().split()
        if not tok:
            continue
        s = tok[0].upper()
        if len(s) == 80 and set(s) <= ACGT:
            out.append(s)
    return out


def build_sahu_signal_vs_shuffle(
    signal_path: Path,
    shuffled_path: Path,
    out_dir: Path,
    max_per_class: int | None = None,
    n_redraw_test: int = 200,
    seed: int = 68223,
) -> Path:
    """Build EXP-SAHU binary signal-vs-shuffled control bundle (NOT measured inactive promoters)."""
    sig_digest = sha256_file(signal_path)
    shuf_digest = sha256_file(shuffled_path)
    if sig_digest != SAHU_SIGNAL_SHA256:
        raise ValueError(f'Unexpected Sahu signal SHA-256: {sig_digest} != {SAHU_SIGNAL_SHA256}')
    out_dir.mkdir(parents=True, exist_ok=True)

    sig_raw = _read_80bp_seq_file(signal_path)
    shuf_raw = _read_80bp_seq_file(shuffled_path)

    # Deduplicate by canonical (exact/RC) sequence and verify no cross-class collisions.
    sig_map: dict[str, str] = {}
    for s in sig_raw:
        sig_map.setdefault(canon(s), s)
    shuf_map: dict[str, str] = {}
    for s in shuf_raw:
        k = canon(s)
        if k in sig_map:
            continue
        shuf_map.setdefault(k, s)

    rng = np.random.default_rng(seed)
    sig_list = list(sig_map.values())
    shuf_list = list(shuf_map.values())
    n_take = min(len(sig_list), len(shuf_list))
    if max_per_class is not None:
        n_take = min(n_take, max_per_class)
    sig_idx = rng.choice(len(sig_list), size=n_take, replace=False) if n_take < len(sig_list) else np.arange(len(sig_list))
    shuf_idx = rng.choice(len(shuf_list), size=n_take, replace=False) if n_take < len(shuf_list) else np.arange(len(shuf_list))

    seq_rows = []
    test_sig_for_rd = []
    test_shuf_for_rd = []
    counts = dict(train=0, val=0, test=0)
    idx_counter = 0
    for label, pool, chosen in ((1, sig_list, sig_idx), (0, shuf_list, shuf_idx)):
        for j in chosen:
            s = pool[int(j)]
            b = split_bucket_from_canon(s)
            sp = 'train' if b < 6 else ('val' if b < 8 else 'test')
            counts[sp] += 1
            sid = f'sahu_ctrl_{sp}_{idx_counter:06d}'
            idx_counter += 1
            seq_rows.append(dict(
                id=sid,
                sequence=s,
                split=sp,
                carrier_group=_gc_stratum(s),
                label_0=str(label),
            ))
            if sp == 'test':
                if label == 1 and len(test_sig_for_rd) < n_redraw_test // 2:
                    test_sig_for_rd.append((sid, s))
                elif label == 0 and len(test_shuf_for_rd) < (n_redraw_test - n_redraw_test // 2):
                    test_shuf_for_rd.append((sid, s))
    test_for_rd = test_sig_for_rd + test_shuf_for_rd
    write_tsv(out_dir / 'sequences.tsv', seq_rows)

    redraw_rows = [
        dict(id=f'rd_dinuc_full_{sid}', parent_id=sid, redraw_kind='dinuc_full',
             sequence=dinucleotide_shuffle(s, rng), split='test')
        for sid, s in test_for_rd
    ]
    write_tsv(out_dir / 'redraws.tsv', redraw_rows)

    manifest = dict(
        task_name='exp_sahu_signal_vs_shuffle',
        tier='experimental',
        prediction_type='classification',
        species='homo_sapiens',
        cell_type='sahu2022_starrseq_promoter_signal_vs_shuffle',
        output_dim=1,
        output_names=['activity'],
        has_mechanistic_truth=False,
        has_variants=False,
        has_redraws=True,
        has_insertions=False,
        notes='Signal vs shuffled-control classification from Sahu et al. 2022 autoseed inputs. Shuffled controls are NOT measured inactive promoters; use sahu_quantitative for original measured quantitative activity.',
        source_provenance=dict(
            doi='10.1038/s41588-021-01009-4',
            signal_sha256=sig_digest,
            shuffled_sha256=shuf_digest,
        ),
        split_counts=dict(**counts, redraws=len(redraw_rows)),
    )
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return out_dir


def build_sahu_quantitative(
    quant_tsv: Path,
    out_dir: Path,
    cell_type: str,
    variants_tsv: Path | None = None,
    n_redraw_test: int = 200,
    seed: int = 68224,
) -> Path:
    """Ingest original quantitative Sahu et al. 2022 (Zenodo 5101420 / GEO GSE180158) activity TSV.

    Expected columns in quant_tsv: sequence, activity, [id, group_id, carrier_group].
    Group-aware canonical hashing prevents related replicate/library items from crossing splits.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_rows = []
    test_for_rd = []
    counts = dict(train=0, val=0, test=0)
    seen_split: dict[str, str] = {}

    with quant_tsv.open('r', newline='') as f:
        for i, r in enumerate(csv.DictReader(f, delimiter='\t')):
            s = r['sequence'].strip().upper()
            if not s or not (set(s) <= ACGT):
                continue
            grp_key = r.get('group_id') or canon(s)
            b = int(hashlib.sha256(grp_key.encode('ascii')).hexdigest(), 16) % 10
            sp = 'train' if b < 6 else ('val' if b < 8 else 'test')
            ck = canon(s)
            prev = seen_split.get(ck)
            if prev is not None and prev != sp:
                raise ValueError(f'Exact/RC sequence collision across group splits at row {i}')
            seen_split[ck] = sp
            counts[sp] += 1
            sid = r.get('id') or f'sahu_q_{sp}_{i:06d}'
            seq_rows.append(dict(
                id=sid,
                sequence=s,
                split=sp,
                carrier_group=r.get('carrier_group') or _gc_stratum(s),
                label_0=f'{float(r["activity"]):.6f}',
            ))
            if sp == 'test' and len(test_for_rd) < n_redraw_test:
                test_for_rd.append((sid, s))
    write_tsv(out_dir / 'sequences.tsv', seq_rows)

    rng = np.random.default_rng(seed)
    redraw_rows = [
        dict(id=f'rd_dinuc_full_{sid}', parent_id=sid, redraw_kind='dinuc_full',
             sequence=dinucleotide_shuffle(s, rng), split='test')
        for sid, s in test_for_rd
    ]
    write_tsv(out_dir / 'redraws.tsv', redraw_rows)

    var_rows = []
    if variants_tsv is not None:
        with variants_tsv.open('r', newline='') as f:
            for i, r in enumerate(csv.DictReader(f, delimiter='\t')):
                var_rows.append(dict(
                    variant_id=r.get('variant_id') or f'sahu_snv_{i:06d}',
                    locus_id=r.get('locus_id') or f'locus_{i:06d}',
                    split='test_locus',
                    kind='experimental_snv',
                    stratum=r.get('stratum') or 'all',
                    feature_id=r.get('feature_id') or 'measured',
                    pos=r.get('pos', ''),
                    ref_base=r.get('ref_base', ''),
                    alt_base=r.get('alt_base', ''),
                    chance_gain_checked='0',
                    ref_seq=r['ref_seq'].strip().upper(),
                    alt_seq=r['alt_seq'].strip().upper(),
                    delta_true_0=f'{float(r["delta_activity"]):.6f}',
                ))
        write_tsv(out_dir / 'variants.tsv', var_rows)

    manifest = dict(
        task_name=f'exp_sahu_quantitative_{cell_type}',
        tier='experimental',
        prediction_type='regression',
        species='homo_sapiens',
        cell_type=cell_type,
        output_dim=1,
        output_names=['activity'],
        has_mechanistic_truth=False,
        has_variants=bool(var_rows),
        has_redraws=bool(redraw_rows),
        has_insertions=False,
        source_provenance=dict(
            doi='10.1038/s41588-021-01009-4',
            archive='https://doi.org/10.5281/zenodo.5101420',
            geo='GSE180158',
            quant_sha256=sha256_file(quant_tsv),
            variants_sha256=sha256_file(variants_tsv) if variants_tsv is not None else None,
        ),
        split_counts=dict(**counts, redraws=len(redraw_rows), variants=len(var_rows)),
    )
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    return out_dir


def main() -> None:
    p = argparse.ArgumentParser(description='Build Tier 3 raw experimental Sahu / DREAM GAME bundles')
    p.add_argument('--mode', choices=['dream_demo', 'dream_official', 'sahu_signal_vs_shuffle', 'sahu_quantitative'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True, help='Primary input file (demo_train.txt, train_tsv, a_signal.seq, or quant_tsv)')
    p.add_argument('--secondary', type=Path, default=None, help='Secondary file (80bpshuffled.seq or DREAM test_seq_tsv)')
    p.add_argument('--variants', type=Path, default=None, help='Optional measured paired SNV TSV')
    p.add_argument('--cell-type', default='verified_cell_type')
    p.add_argument('--max-per-class', type=int, default=None)
    args = p.parse_args()

    if args.mode == 'dream_demo':
        dest = build_dream_demo(args.input, args.out)
    elif args.mode == 'dream_official':
        if args.secondary is None:
            raise SystemExit('--secondary (official test_seq_tsv) required for dream_official')
        dest = build_dream_official(args.input, args.secondary, args.out, snv_tsv=args.variants)
    elif args.mode == 'sahu_signal_vs_shuffle':
        if args.secondary is None:
            raise SystemExit('--secondary (80bpshuffled.seq) required for sahu_signal_vs_shuffle')
        dest = build_sahu_signal_vs_shuffle(args.input, args.secondary, args.out, max_per_class=args.max_per_class)
    else:
        dest = build_sahu_quantitative(args.input, args.out, cell_type=args.cell_type, variants_tsv=args.variants)
    print(f'Built experimental bundle ({args.mode}) in {dest}', flush=True)


if __name__ == '__main__':
    main()
