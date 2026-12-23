"""Runner plumbing check on a synthetic motif panel. CPU only.

The real benchmark needs the pinned JASPAR release, which this sandbox cannot
reach. To exercise the job path anyway, a synthetic motif file in JASPAR format is
built and data.DIGEST is pointed at it, so Panel, PowerPanel, the sampler, the
probes and the v2 metrics all run as written rather than through a stub. The
numbers it produces are meaningless; only shapes, schema and bookkeeping matter.
"""
import sys
import json
import shutil
import hashlib
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# This directory first: v2 has modules of the same name (audit) and they must not
# shadow the ones here. The shared PWM500 modules are appended, not prepended.
sys.path.insert(0, str(HERE))
sys.path += [str(HERE.parent / 'v2'), str(HERE.parent)]

import numpy as np
import torch
import data
from sequence import heads


def motif_file(path, count=700, seed=0):
    g = np.random.default_rng(seed)
    with path.open('w') as f:
        for i in range(count):
            width = int(g.integers(6, 17))
            block = np.round(g.dirichlet([.35] * 4, width) * 100).astype(int).T
            f.write(f'>SYN{i:04d}.1 syn{i}\n')
            for row, base in zip(block, 'ACGT'):
                f.write(f'{base} [ ' + ' '.join(str(v) for v in row) + ' ]\n')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_gated_matches_v2_heads():
    """The permission head must reduce to v2's own heads at both extremes."""
    rng = np.random.default_rng(7)
    n, rest, m = 64, 40, 25
    z = rng.standard_normal((n + rest, m)).astype('f')
    y = rng.standard_normal((n, data.C)).astype('f')
    from run_feedback import gated
    ref = {name: pred for name, pred, _ in heads(z, y, 3)}
    for name, h in [('joint', np.ones(m)), ('pooled', np.zeros(m))]:
        got = gated(z, y, h, n)
        err = float(np.abs(got - ref[name]).max())
        assert err < 1e-4, f'{name} mismatch {err}'
    print('permission head reproduces v2 joint and pooled exactly: ok')


def test_matched_specificity():
    """At a 0.99 target, decoy specificity must come out at 0.99 by construction."""
    from run_feedback import matched

    class P:
        kind = np.r_[np.zeros(300, int), np.ones(80, int) * 2]
        groups = {'rare_strong': np.r_[np.zeros(300, bool), np.ones(80, bool)]}
    rng = np.random.default_rng(1)
    truth = np.zeros((380, data.C))
    truth[300:, 0] = 6.
    response = rng.standard_normal((380, data.C)) * .2
    response[300:, 0] = 6.
    out = matched(P, truth, response, .99)
    assert abs(out['matched_specificity'] - .99) < .02, out['matched_specificity']
    assert out['matched_rare_strong_found'] == 80, out
    weak = matched(P, truth, response * .01, .99)
    assert weak['matched_rare_strong_found'] == 0, weak
    print(f"matched specificity {out['matched_specificity']:.3f} at target 0.99, "
          f"{out['matched_rare_strong_found']}/80 recovered: ok")


def test_job(work):
    """One short job per arm, checking schema, permission and feedback artifacts."""
    source = work / 'motifs.txt'
    data.DIGEST = motif_file(source)
    import run_feedback
    from power import PowerPanel
    from feedback import ARMS
    cfg = dict(batch=8, epochs=2, val=32, test=64, reps=1, target=.99)
    root = work / 'out'
    root.mkdir()
    panel = PowerPanel(source, 67001, 'independent')
    device = torch.device('cpu')
    for arm in ('base', 'comb'):
        run_feedback.run_job(root, panel, cfg, 64, 0, arm, device, 'A')
        path = root / f'67001_64_0_{arm}'
        rows = json.loads((path / 'rows.json').read_text())
        assert len(rows) == 2 * 5, f'{arm} produced {len(rows)} rows'
        heads_seen = {r['head'] for r in rows}
        assert heads_seen == {'native', 'gated', 'pooled', 'joint', 'shuffle'}, heads_seen
        for r in rows:
            assert np.isfinite(r['mse'])
            assert 0. <= r['matched_specificity'] <= 1.
            assert 'matched_rare_strong_found' in r and 'rare_strong_total' in r
            with np.load(path / f"raw_{r['epoch']}_{r['head']}.npz") as f:
                assert np.isfinite(f['diff']).all()
        with np.load(path / 'feedback.npz') as f:
            assert f['memory'].shape == (data.M, data.M)
            assert f['held'].shape == (data.M, 4 * data.W)
            if arm == 'base':
                assert float(np.abs(f['memory']).max()) == 0., 'baseline built a memory'
                assert float(np.abs(f['held']).max()) == 0., 'baseline withheld gradient'
            else:
                assert float(np.abs(f['memory']).max()) > 0., 'combined arm has no memory'
        info = json.loads((path / 'training.json').read_text())['info']
        assert info['feedback']['enabled'] == (ARMS[arm]['lam'] > 0)
        gate = {r['head']: r['permission_mass'] for r in rows}
        assert gate['joint'] is not None
        print(f"  {arm}: 10 rows, matched endpoint present, feedback "
              f"{'on' if info['feedback']['enabled'] else 'off'} as specified")
    print('job path, row schema and feedback artifacts: ok')


def test_stage_and_audit(work):
    """Whole smoke stage through main(), then resume, then the audit."""
    import run_feedback
    import audit
    source = work / 'motifs.txt'
    out = work / 'stage'
    argv = ['run_feedback.py', 'smoke', '--source', str(source), '--out', str(out),
            '--device', 'cpu']
    saved = sys.argv
    try:
        sys.argv = argv
        run_feedback.main()
        # Repeating the command must find nothing left to do and must not object
        # to the manifest it wrote the first time.
        sys.argv = argv
        run_feedback.main()
    finally:
        sys.argv = saved
    root = out / 'independent' / 'smoke'
    grid = json.loads((root / 'config.json').read_text())['grid']
    assert len(grid) == 12, len(grid)
    audit.check(root)
    print('smoke stage of 12 jobs, idempotent resume and audit: ok')


def main():
    torch.use_deterministic_algorithms(True)
    test_gated_matches_v2_heads()
    test_matched_specificity()
    work = Path(tempfile.mkdtemp())
    try:
        test_job(work)
        test_stage_and_audit(work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print('All runner checks passed')


if __name__ == '__main__':
    main()
