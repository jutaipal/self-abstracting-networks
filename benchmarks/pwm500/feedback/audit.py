"""Verify archives, paired panels, label blocks, matched endpoint and arm contrast.

Checks that every arm within a seed and size saw the same panel, truth and label
blocks, that the baseline carries no suppression artifact and the feedback arms do,
and that the reported matched specificity is reproducible from the saved effects.
"""
import sys
import json
import zipfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.append(str(HERE.parent))


def check(root):
    from data import M as data_M
    manifest = json.loads((root / 'config.json').read_text())
    arms = manifest['arms']
    target = manifest['cfg']['target']
    pairs = {}
    count = 0
    suppression = {}
    for seed, n, perm, arm in manifest['grid']:
        path = root / f'{seed}_{n}_{perm}_{arm}'
        group = (seed, n)
        with np.load(path / 'truth.npz') as f:
            y = f['y']
            truth = f['delta']
            clean = f['clean']
            if group not in pairs:
                pairs[group] = (y, truth, clean)
            ref, baseline, expected = pairs[group]
            np.testing.assert_array_equal(truth, baseline)
            np.testing.assert_array_equal(clean, expected)
            # Permutation must rearrange each block, never cross block boundaries.
            for subset in np.split(np.arange(n), [n // 2, 3 * n // 4]):
                if perm:
                    assert sorted(map(bytes, y[subset])) == sorted(map(bytes, ref[subset]))
                else:
                    np.testing.assert_array_equal(y[subset], ref[subset])
        # Decoys are the motifs with no assigned effect, as matched() defines them.
        with np.load(path / 'panel.npz') as f:
            decoy = f['kind'] == 0
        with np.load(path / 'feedback.npz') as f:
            held = float(np.abs(f['held']).max())
            memory = float(np.abs(f['memory']).max())
        enabled = arms[arm]['lam'] > 0
        suppression[(seed, n, perm, arm)] = held
        assert (held > 0) == enabled, f'{path.name} withheld {held} with lam {arms[arm]["lam"]}'
        assert (memory > 0) == enabled, f'{path.name} memory {memory} without feedback'
        info = json.loads((path / 'training.json').read_text())['info']
        assert info['feedback']['enabled'] == enabled
        assert info['arm'] == arm
        rows = json.loads((path / 'rows.json').read_text())
        assert len(rows) == 10, f'{path.name} produced {len(rows)} rows'
        for r in rows:
            assert r['arm'] == arm and r['seed'] == seed and r['n'] == n and r['perm'] == perm
            with np.load(path / ('raw_%s_%s.npz' % (r['epoch'], r['head']))) as f:
                e = f['test'].astype(float) - clean
                assert np.isclose(r['mse'], np.mean(e * e), rtol=1e-5)
                assert np.isfinite(f['diff']).all()
                response = f['diff'].astype(float).mean(1)
                peak = abs(response).max(1)
                tau = float(np.quantile(peak[decoy], target))
                assert np.isclose(r['matched_threshold'], tau, rtol=1e-5), r['head']
                assert np.isclose(r['matched_specificity'], float((peak < tau)[decoy].mean()),
                                  atol=1e-9)
                if r['head'] == 'pooled':
                    np.testing.assert_allclose(np.ptp(f['diff'], axis=-1), 0, atol=1e-4)
                if 'true_prior' in r:
                    assert r['true_prior'] == r['true_kept'] + r['true_lost']
            count += 1
        # Specificity of confirmation, prespecified before any run: on permuted labels
        # at realistic sizes no more than 2% of detectors may be confirmed. This is
        # what exposed confirmation on fitting rows, so it is checked, not assumed.
        if perm and n >= 4096:
            worst = max(r['confirmed_count'] for r in rows)
            assert worst <= .02 * data_M, f'{path.name} confirmed {worst} on permuted labels'
    # Within a cell the arms must differ only as specified: identical panels above,
    # and withheld gradient only where feedback is on.
    for (seed, n, perm, arm), held in suppression.items():
        if arms[arm]['source'] == 'none':
            assert held == 0.
    for name in ('compact', 'raw'):
        with zipfile.ZipFile(root / (name + '.zip')) as z:
            assert z.testzip() is None
            assert sum(k.endswith('/rows.json') for k in z.namelist()) == len(manifest['grid'])
    print('Verified', count, 'rows, paired panels, label blocks, matched specificity,',
          'arm contrast and archives')


if __name__ == '__main__':
    check(Path(sys.argv[1]))
