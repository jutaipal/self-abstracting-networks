"""Recalibrate the PWM500 v2 recovery endpoint and retest every arm.

The shipped endpoint counts a motif recovered when the readout's mean response
reaches half its true weight (v2/sequence.py: signed >= .5*abs(weights)).  That
bar scales with effect size, and the measured recovery does not keep pace, so
the endpoint reads zero for every motif, arm and seed in the full trial.

This script (a) shows the bar is unreachable, (b) replaces it with an absolute
bar calibrated on the permuted-label fits so the false-positive rate is 5% by
construction, and (c) retests the arms under it, with the readout held fixed so
a readout change cannot masquerade as a mechanism.

Reads only the full trial's saved raw_32_*.npz; trains nothing.
"""
import glob
import itertools
import os

import numpy as np

ROOT = os.path.expanduser('~/pwm500-v2-feedback/independent/full')
SEEDS = range(67001, 67009)
SIZES = (4096, 16384)
ARMS = ['baseline', 'two_hit', 'memory_two_hit', 'direct_feedback_two_hit',
        'memory_feedback_two_hit', 'combined_feedback']
# each arm's own primary readout, from runner.py ARM_SPECS
PRIMARY = {'baseline': 'joint', 'two_hit': 'two_hit',
           'memory_two_hit': 'memory_two_hit',
           'direct_feedback_two_hit': 'two_hit',
           'memory_feedback_two_hit': 'two_hit',
           'combined_feedback': 'memory_two_hit'}


def load(path, readout):
    """Per-motif recovered signal in the true direction, and the active mask."""
    with np.load(os.path.join(path, f'raw_32_{readout}.npz')) as z:
        diff = z['diff'].mean(1)
    with np.load(os.path.join(path, 'panel.npz')) as p:
        weights = p['weights']
    active = weights != 0
    return diff * np.sign(weights), active, np.abs(weights).max(1)


def collect(readout_of):
    out = {}
    for arm in ARMS:
        for d in sorted(glob.glob(os.path.join(ROOT, f'*_{arm}'))):
            seed, n, perm = os.path.basename(d).split('_')[:3]
            out[(arm, int(seed), int(n), int(perm))] = load(d, readout_of(arm))
    return out


def shipped_bar_is_unreachable(recs):
    """Recovered signal as a fraction of the bar the shipped endpoint demands."""
    print('Recovered signal / shipped bar, motifs with >=100 insertions')
    rec, act, amp = [], [], []
    for (arm, s, n, perm), (r, a, m) in recs.items():
        if arm == 'baseline' and perm == 0:
            with np.load(os.path.join(ROOT, f'{s}_{n}_{perm}_baseline',
                                      'exposure.npz')) as e:
                keep = e['counts'] >= 100
            rec.append(np.nanmean(np.where(a, r, np.nan), axis=1)[keep & (m > 0)])
            amp.append(m[keep & (m > 0)])
    rec, amp = np.concatenate(rec), np.concatenate(amp)
    for lo, hi, label in [(0, 2, '1-2'), (2, 4, '2-4'), (4, 8, '4-8'),
                          (8, 16, '8-16'), (16, 32, '16-32'), (32, 1e9, '32+')]:
        i = (amp >= lo) & (amp < hi)
        if i.sum() >= 5:
            print(f'  effect {label:6s} n={i.sum():4d}  median recovered '
                  f'{np.median(rec[i]):7.3f}  bar {0.5*np.median(amp[i]):7.3f}  '
                  f'ratio {np.median(rec[i])/(0.5*np.median(amp[i])):.3f}')


def calibrate(recs):
    """Absolute bar per arm and size: 95th percentile of the permuted fits."""
    bar = {}
    for arm in ARMS:
        for n in SIZES:
            pool = np.concatenate([r[a] for (a2, s, n2, p), (r, a, m)
                                   in recs.items() if a2 == arm and n2 == n and p == 1])
            bar[(arm, n)] = float(np.quantile(pool, 0.95))
    return bar


def detection(recs, bar):
    return {k: float((((r >= bar[(k[0], k[2])]) & a).sum(1)
                      / np.clip(a.sum(1), 1, None))[a.any(1)].mean())
            for k, (r, a, m) in recs.items()}


def sign_flip(diff):
    """Exact paired sign-flip test; 2**n enumerations."""
    obs = diff.mean()
    hits = sum(1 for sg in itertools.product([1, -1], repeat=len(diff))
               if abs((diff * np.array(sg)).mean()) >= abs(obs) - 1e-15)
    return obs, hits / 2 ** len(diff)


def contrasts(det, title):
    print(f'\n{title}')
    rows = []
    for n in SIZES:
        base = np.array([det[('baseline', s, n, 0)] for s in SEEDS])
        print(f'  n={n}:  baseline {base.mean():.4f}')
        for arm in ARMS[1:]:
            arr = np.array([det[(arm, s, n, 0)] for s in SEEDS])
            d = arr - base
            obs, pv = sign_flip(d)
            rows.append((n, arm, arr.mean(), obs, pv, int((d > 0).sum()),
                         float(np.abs(d).max())))
            print(f'    {arm:26s} {arr.mean():.4f}  delta {obs:+.4f}  '
                  f'{int((d > 0).sum())}/8  p={pv:.4f}  '
                  f'max|seed diff|={np.abs(d).max():.2e}')
    return rows


def write(rows, path):
    with open(path, 'w') as fh:
        fh.write('n\tarm\tdetection\tdelta\tp\twins\tmax_abs_seed_diff\n')
        for r in rows:
            fh.write('\t'.join(str(x) for x in r) + '\n')
    print(f'wrote {path}')


if __name__ == '__main__':
    own = collect(lambda arm: PRIMARY[arm])
    shipped_bar_is_unreachable(own)
    write(contrasts(detection(own, calibrate(own)),
                    'Calibrated detection, each arm at its OWN primary readout '
                    '(confounded: only baseline uses joint)'),
          'calibrated_contrasts.tsv')
    fixed = collect(lambda arm: 'two_hit')
    write(contrasts(detection(fixed, calibrate(fixed)),
                    'Calibrated detection, two_hit readout held fixed for every arm'),
          'fixed_readout_contrasts.tsv')
