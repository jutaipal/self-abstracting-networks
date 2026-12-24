"""Leave-one-seed-out check on the calibrated recovery endpoint.

calibrated_endpoint.py sets the detection bar at the 95th percentile of the
permuted-label fits, pooled over all eight seeds.  In sample that gives 5% false
positives by construction, which proves nothing.  This script calibrates the bar
on seven seeds and applies it to the held-out eighth, so the false-positive rate
is measured out of sample, and rechecks the arm contrasts under those bars.

Reads only the full trial's saved raw_32_two_hit.npz; trains nothing.
"""
import glob
import itertools
import os

import numpy as np

ROOT = os.path.expanduser('~/pwm500-v2-feedback/independent/full')
SEEDS = list(range(67001, 67009))
SIZES = (4096, 16384)
ARMS = ['baseline', 'two_hit', 'memory_two_hit', 'direct_feedback_two_hit',
        'memory_feedback_two_hit', 'combined_feedback']


def collect():
    recs = {}
    for arm in ARMS:
        for d in sorted(glob.glob(os.path.join(ROOT, f'*_{arm}'))):
            seed, n, perm = os.path.basename(d).split('_')[:3]
            with np.load(os.path.join(d, 'raw_32_two_hit.npz')) as z:
                diff = z['diff'].mean(1)
            with np.load(os.path.join(d, 'panel.npz')) as p:
                w = p['weights']
            recs[(arm, int(seed), int(n), int(perm))] = (diff * np.sign(w), w != 0)
    return recs


def rate(r, active, bar):
    v = ((r >= bar) & active).sum(1) / np.clip(active.sum(1), 1, None)
    return float(v[active.any(1)].mean())


def sign_flip(d):
    obs = d.mean()
    hits = sum(1 for sg in itertools.product([1, -1], repeat=len(d))
               if abs((d * np.array(sg)).mean()) >= abs(obs) - 1e-15)
    return obs, hits / 2 ** len(d)


def main():
    recs = collect()
    fpr_rows, con_rows, loso = [], [], {}
    print('held-out false-positive rate and detection, bar from 7 seeds')
    for n in SIZES:
        for arm in ARMS:
            in_sample = float(np.quantile(np.concatenate(
                [recs[(arm, s, n, 1)][0][recs[(arm, s, n, 1)][1]] for s in SEEDS]), 0.95))
            fpr, det_loso, det_in = [], [], []
            for held in SEEDS:
                pool = np.concatenate([recs[(arm, s, n, 1)][0][recs[(arm, s, n, 1)][1]]
                                       for s in SEEDS if s != held])
                bar = float(np.quantile(pool, 0.95))
                rp, ap = recs[(arm, held, n, 1)]
                rg, ag = recs[(arm, held, n, 0)]
                fpr.append(rate(rp, ap, bar))
                det_loso.append(rate(rg, ag, bar))
                det_in.append(rate(rg, ag, in_sample))
                loso[(arm, held, n)] = rate(rg, ag, bar)
            fpr_rows.append((n, arm, np.mean(fpr), np.mean(det_loso), np.mean(det_in)))
            print(f'  n={n:5d} {arm:26s} FPR {np.mean(fpr):.4f}  '
                  f'detect {np.mean(det_loso):.4f} (in-sample {np.mean(det_in):.4f})')
    print('\ncontrasts under leave-one-seed-out bars')
    for n in SIZES:
        base = np.array([loso[('baseline', s, n)] for s in SEEDS])
        print(f'  n={n}:  baseline {base.mean():.4f}')
        for arm in ARMS[1:]:
            a = np.array([loso[(arm, s, n)] for s in SEEDS])
            d = a - base
            obs, pv = sign_flip(d)
            con_rows.append((n, arm, obs, pv, int((d > 0).sum())))
            print(f'    {arm:26s} delta {obs:+.4f}  {int((d > 0).sum())}/8  p={pv:.4f}')
    for path, header, rows in [
            ('calibration_fpr.tsv',
             'n\tarm\theld_out_fpr\tdetection_loso\tdetection_in_sample', fpr_rows),
            ('calibration_contrasts.tsv',
             'n\tarm\tdelta_vs_baseline\tp\twins', con_rows)]:
        with open(path, 'w') as fh:
            fh.write(header + '\n')
            for r in rows:
                fh.write('\t'.join(str(x) for x in r) + '\n')
        print(f'wrote {path}')


if __name__ == '__main__':
    main()
