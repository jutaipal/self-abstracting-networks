"""Verify paired splits, block permutations, matched truth, raw metrics, feedback bounds, and archives."""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np


def audit(root: Path) -> None:
    manifest = json.loads((root / 'config.json').read_text())
    grid = [tuple(j) for j in manifest['grid']]
    lam = float(manifest['hyperparams']['lam'])
    pairs: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    row_count = 0
    primary_count = 0

    for seed, n, perm, arm in grid:
        path = root / f'{seed}_{n}_{perm}_{arm}'
        group = (seed, n)
        with np.load(path / 'truth.npz') as f:
            y = f['y']
            truth = f['delta']
            clean = f['clean']
            if group not in pairs:
                assert perm == 0, f'Expected perm=0 reference first for {group}'
                pairs[group] = (y, truth, clean)
            ref_y, ref_truth, ref_clean = pairs[group]
            np.testing.assert_array_equal(truth, ref_truth)
            np.testing.assert_array_equal(clean, ref_clean)

            # Check both 4-quarter and 3-block (v2/audit.py) permutation invariants.
            q = n // 4
            for subset in np.split(np.arange(n), [q, 2 * q, 3 * q]):
                if perm:
                    assert sorted(map(bytes, y[subset])) == sorted(map(bytes, ref_y[subset]))
                else:
                    np.testing.assert_array_equal(y[subset], ref_y[subset])

        rows = json.loads((path / 'rows.json').read_text())
        primaries = [r for r in rows if r.get('is_primary')]
        assert len(primaries) == 1, f'Expected 1 primary row for {path.name}, got {len(primaries)}'
        primary_count += 1

        fb_trace = json.loads((path / 'feedback_trace.json').read_text())
        assert len(fb_trace) == manifest['cfg']['epochs']
        for entry in fb_trace:
            assert 0.0 <= entry['q_max_eig'] < 1.0, f'Invalid Q eig bound in {path.name}: {entry}'
            assert 0.0 <= entry['max_alpha'] <= lam + 1e-6, f'Invalid alpha bound in {path.name}: {entry}'
            if arm in ('baseline', 'two_hit', 'memory_two_hit'):
                assert entry['q_trace'] == 0.0 and entry['max_alpha'] == 0.0
                assert entry['mean_suppressed_frac'] == 0.0

        for r in rows:
            with np.load(path / f'raw_{r["epoch"]}_{r["readout"]}.npz') as f:
                err = f['test'].astype(float) - clean
                assert np.isclose(r['mse'], float(np.mean(err * err)), rtol=1e-5)
                assert np.isfinite(f['diff']).all()
            if 'true_prior' in r:
                assert r['true_prior'] == r['true_kept'] + r['true_lost']
                assert r['weak_found'] + r['strong_found'] == r['true_kept'] + r['true_gained']
            assert 0.0 <= r['held_spec95'] <= 1.0
            assert 0.0 <= r['rare_strong_rate_spec95'] <= 1.0
            row_count += 1

    for tsv_name in ('summary.tsv', 'primary.tsv', 'comparison.tsv'):
        assert (root / tsv_name).exists(), f'Missing {tsv_name}'

    for zname in ('compact', 'raw'):
        zpath = root / f'{zname}.zip'
        with zipfile.ZipFile(zpath) as z:
            assert z.testzip() is None, f'Corrupt zip archive: {zpath}'
            assert sum(k.endswith('/rows.json') for k in z.namelist()) == len(grid)

    print(
        f'VERIFIED {len(grid)} fits ({primary_count} primary rows, {row_count} total rows), '
        f'paired splits, dependence-preserving block permutations, feedback bounds, retention, '
        f'and both archives in {root}',
        flush=True,
    )


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
