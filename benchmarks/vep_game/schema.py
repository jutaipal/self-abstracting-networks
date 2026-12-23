"""Shared bundle schema, DNA utilities, dinucleotide shuffling, and leakage checks.

Every benchmark tier (synthetic PWM500-VEP, feature-kept Sahu/DREAM, and raw experimental
Sahu/DREAM) writes the same canonical bundle directory:

  manifest.json    - provenance, tier, output dim C, prediction_type, split counts, digests
  sequences.tsv    - total-sequence scoring table (train/val/test)
  redraws.tsv      - optional background-redraw sequences (uniform, markov, dinuc_*)
  variants.tsv     - optional paired (ref_seq, alt_seq) 1-bp SNV table (train_locus & test_locus)
  insertions.tsv   - optional full-motif insertion probes (pre_seq, post_seq)

Predictors never see labels, pairing, strata, or split tags during evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RC_TABLE = str.maketrans('ACGT', 'TGCA')


def rc(seq: str) -> str:
    return seq.translate(RC_TABLE)[::-1]


def canon(seq: str) -> str:
    rev = rc(seq)
    return seq if seq <= rev else rev


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_bucket_from_canon(seq: str) -> int:
    """Deterministic 0..9 bucket on canonical (exact/RC-invariant) sequence."""
    return int(hashlib.sha256(canon(seq).encode('ascii')).hexdigest(), 16) % 10


def dinucleotide_shuffle(seq: str, rng: np.random.Generator) -> str:
    """Exact dinucleotide-preserving shuffle via random Eulerian trail (Altschul-Erickson)."""
    if len(seq) <= 2:
        return seq
    bases = 'ACGT'
    last_char = seq[-1]
    adj: dict[str, list[str]] = {b: [] for b in bases}
    for a, b in zip(seq[:-1], seq[1:]):
        adj[a].append(b)
    # Find a random spanning arborescence rooted at last_char so Eulerian traversal uses all edges.
    present = {b for b in bases if adj[b] or b == last_char}
    while True:
        last_edge: dict[str, str] = {}
        for b in present:
            if b == last_char or not adj[b]:
                continue
            last_edge[b] = adj[b][int(rng.integers(len(adj[b])))]
        # Verify every present node with outgoing edges reaches last_char via last_edge.
        ok = True
        for b in present:
            if b == last_char or not adj[b]:
                continue
            cur = b
            seen = set()
            while cur != last_char:
                if cur in seen or cur not in last_edge:
                    ok = False
                    break
                seen.add(cur)
                cur = last_edge[cur]
            if not ok:
                break
        if ok:
            break

    ordered: dict[str, list[str]] = {}
    for b in bases:
        edges = list(adj[b])
        if b in last_edge:
            edges.remove(last_edge[b])
            perm = rng.permutation(len(edges))
            ordered[b] = [edges[i] for i in perm] + [last_edge[b]]
        else:
            perm = rng.permutation(len(edges))
            ordered[b] = [edges[i] for i in perm]

    idx = {b: 0 for b in bases}
    out = [seq[0]]
    cur = seq[0]
    for _ in range(len(seq) - 1):
        nxt = ordered[cur][idx[cur]]
        idx[cur] += 1
        out.append(nxt)
        cur = nxt
    res = ''.join(out)
    assert len(res) == len(seq)
    return res


def dinucleotide_shuffle_keeping_mask(seq: str, keep_mask: np.ndarray,
                                      rng: np.random.Generator) -> str:
    """Dinucleotide-shuffle every contiguous unmasked span independently while keeping masked bases."""
    chars = list(seq)
    n = len(chars)
    i = 0
    while i < n:
        if keep_mask[i]:
            i += 1
            continue
        j = i
        while j < n and not keep_mask[j]:
            j += 1
        span = ''.join(chars[i:j])
        if len(span) >= 3:
            chars[i:j] = list(dinucleotide_shuffle(span, rng))
        elif len(span) == 2 and rng.random() < 0.5:
            chars[i:j] = [span[1], span[0]]
        i = j
    return ''.join(chars)


@dataclass
class Bundle:
    root: Path
    manifest: dict
    sequences: list[dict]
    redraws: list[dict]
    variants: list[dict]
    insertions: list[dict]

    @property
    def output_dim(self) -> int:
        return int(self.manifest['output_dim'])

    @property
    def output_names(self) -> list[str]:
        return list(self.manifest['output_names'])

    @property
    def prediction_type(self) -> str:
        return str(self.manifest['prediction_type'])


def _read_tsv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open('r', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    if not rows:
        return
    cols = fieldnames or list(rows[0].keys())
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def load_bundle(root: Path | str) -> Bundle:
    root_p = Path(root)
    manifest = json.loads((root_p / 'manifest.json').read_text())
    return Bundle(
        root=root_p,
        manifest=manifest,
        sequences=_read_tsv(root_p / 'sequences.tsv'),
        redraws=_read_tsv(root_p / 'redraws.tsv'),
        variants=_read_tsv(root_p / 'variants.tsv'),
        insertions=_read_tsv(root_p / 'insertions.tsv'),
    )


def parse_vector(row: dict, prefix: str, dim: int) -> np.ndarray | None:
    """Parse prefix_0..prefix_{dim-1} float vector; returns None if missing/empty."""
    vals = []
    for c in range(dim):
        key = f'{prefix}_{c}'
        raw = row.get(key, '')
        if raw is None or raw == '':
            return None
        vals.append(float(raw))
    return np.asarray(vals, dtype=np.float64)


def verify_bundle_integrity(bundle: Bundle) -> dict[str, object]:
    """Check canonical exact/RC split isolation, variant 1-bp consistency, and manifest schema."""
    required = ('task_name', 'tier', 'prediction_type', 'species', 'cell_type',
                'output_dim', 'output_names', 'has_mechanistic_truth')
    for k in required:
        if k not in bundle.manifest:
            raise ValueError(f'Manifest missing required field: {k}')
    if len(bundle.output_names) != bundle.output_dim:
        raise ValueError('output_names length does not match output_dim')

    # Verify zero exact/RC leakage across train / val / test in sequences.tsv.
    seen_split: dict[str, str] = {}
    seq_ids: set[str] = set()
    for r in bundle.sequences:
        sid = r['id']
        if sid in seq_ids:
            raise ValueError(f'Duplicate sequence id: {sid}')
        seq_ids.add(sid)
        sp = r['split']
        key = canon(r['sequence'])
        prev = seen_split.get(key)
        if prev is not None and prev != sp:
            raise ValueError(f'Exact/RC sequence leak between splits {prev} and {sp} ({sid})')
        seen_split[key] = sp

    # Verify every variant pair has identical length and matches ref/alt base at pos when given.
    var_ids: set[str] = set()
    neutral_checked = 0
    neutral_total = 0
    for r in bundle.variants:
        vid = r['variant_id']
        if vid in var_ids:
            raise ValueError(f'Duplicate variant id: {vid}')
        var_ids.add(vid)
        ref_s, alt_s = r['ref_seq'], r['alt_seq']
        if len(ref_s) != len(alt_s):
            raise ValueError(f'Variant length mismatch: {vid}')
        diffs = [i for i, (a, b) in enumerate(zip(ref_s, alt_s)) if a != b]
        if r.get('pos', '') != '':
            pos = int(r['pos'])
            if diffs != [pos] or ref_s[pos] != r['ref_base'] or alt_s[pos] != r['alt_base']:
                raise ValueError(f'Variant base mismatch at pos {pos}: {vid}')
        if r.get('kind') == 'neutral_bg':
            neutral_total += 1
            if r.get('chance_gain_checked') == '1':
                neutral_checked += 1

    if neutral_total > 0 and neutral_checked != neutral_total:
        raise ValueError(f'Unchecked neutral background variants: {neutral_checked}/{neutral_total}')

    return dict(
        task_name=bundle.manifest['task_name'],
        tier=bundle.manifest['tier'],
        n_sequences=len(bundle.sequences),
        n_redraws=len(bundle.redraws),
        n_variants=len(bundle.variants),
        n_insertions=len(bundle.insertions),
        neutral_variants_checked=neutral_checked,
    )
