"""The permuted-label null is the wrong null; zero-weight decoys are the right one.

calibrated_endpoint.py set the detection bar at the 95th percentile of responses
in permuted-label fits.  A permuted fit has learned nothing, so its responses are
small, and the bar it yields is far too lenient: in a genuine fit, inserting a
motif that carries *exactly zero* weight still moves the prediction, because the
model has learned real structure and the insertion displaces whatever else that
slot held.  Those decoys clear the permuted bar 4-6x over.

The permuted null answers "did the model learn anything".  The question the
endpoint has to answer is "is this motif's response its own", and the control for
that is the zero-weight decoys of the same genuine fit.

This script reports both nulls side by side, for the power-law panel and for the
factorial grid, and retests the arms under the decoy bar.  Trains nothing.
"""
import glob
import itertools
import os

import numpy as np

POWER = os.path.expanduser('~/pwm500-v2-feedback/independent/full')
GRID = os.path.expanduser('~/pwm500-grid/independent/full')
SEEDS = list(range(67001, 67009))
ARMS = ['baseline', 'two_hit', 'memory_two_hit', 'direct_feedback_two_hit',
        'memory_feedback_two_hit', 'combined_feedback']
BINS = [(3, 10), (10, 30), (30, 100), (100, 300), (300, 1000), (1000, 10 ** 9)]
LABELS = ['3-9', '10-29', '30-99', '100-299', '300-999', '1000+']
AMPLITUDES = (1.0, 2.0, 4.0, 8.0, 16.0)
TARGETS = (3, 10, 30, 100, 300)
CELL = {3: (0, 6), 10: (6, 20), 30: (20, 60), 100: (60, 200), 300: (200, 10 ** 9)}


def load(root, arm, epoch, readout):
    out = {}
    for d in sorted(glob.glob(os.path.join(root, f'*_{arm}'))):
        seed, n, perm = os.path.basename(d).split('_')[:3]
        with np.load(os.path.join(d, f'raw_{epoch}_{readout}.npz')) as z:
            raw = z['diff'].mean(1)
        with np.load(os.path.join(d, 'panel.npz')) as p:
            w, kind = p['weights'], p['kind']
        with np.load(os.path.join(d, 'exposure.npz')) as e:
            counts = e['counts']
        out[(int(seed), int(n), int(perm))] = dict(
            raw=raw, w=w, act=w != 0, kind=kind, counts=counts,
            amp=np.abs(w).max(1))
    return out


def decoy_bar(fits, keys, lo=None, hi=None):
    """95th percentile of |response| among zero-weight motifs in genuine fits.

    Taken on the raw response, not the sign-corrected one: a decoy's weights are
    all zero, so multiplying by np.sign(weights) would zero the very quantity
    being measured.
    """
    pool = []
    for k in keys:
        f = fits[k]
        sel = f['kind'] == 0
        if lo is not None:
            sel &= (f['counts'] >= lo) & (f['counts'] < hi)
        if sel.any():
            pool.append(np.abs(f['raw'][sel]).ravel())
    pool = np.concatenate(pool)
    return float(np.quantile(pool, 0.95)) if pool.size > 30 else float('nan')


def detection(f, bar, sel):
    signed = f['raw'] * np.sign(f['w'])
    per_motif = ((signed >= bar) & f['act']).sum(1) / np.clip(f['act'].sum(1), 1, None)
    return per_motif[sel]


def sign_flip(d):
    obs = d.mean()
    hits = sum(1 for sg in itertools.product([1, -1], repeat=len(d))
               if abs((d * np.array(sg)).mean()) >= abs(obs) - 1e-15)
    return obs, hits / 2 ** len(d)


def power_panel():
    print('=' * 72)
    print('POWER-LAW PANEL, n=16384, 32 epochs, two_hit readout')
    fits = {arm: load(POWER, arm, 32, 'two_hit') for arm in ARMS}
    bars = {}
    print('\n  exposure-matched decoy bars (genuine baseline fits):')
    for (lo, hi), lab in zip(BINS, LABELS):
        bars[lab] = decoy_bar(fits['baseline'], [(s, 16384, 0) for s in SEEDS], lo, hi)
        print(f'    {lab:>9}  {bars[lab]:.4f}')
    print('    the permuted-active bar used in calibrated_endpoint.py: 0.1961')

    def det(arm, seed, perm):
        f = fits[arm][(seed, 16384, perm)]
        parts = []
        for (lo, hi), lab in zip(BINS, LABELS):
            if not np.isfinite(bars[lab]):
                continue
            sel = ((f['kind'] > 0) & (f['counts'] >= lo) & (f['counts'] < hi)
                   & f['act'].any(1))
            if sel.any():
                parts.append(detection(f, bars[lab], sel))
        return float(np.concatenate(parts).mean())

    base = np.array([det('baseline', s, 0) for s in SEEDS])
    perm = np.array([det('baseline', s, 1) for s in SEEDS])
    print(f'\n  baseline genuine {base.mean():.4f}   permuted {perm.mean():.4f}')
    rows = []
    for arm in ARMS[1:]:
        a = np.array([det(arm, s, 0) for s in SEEDS])
        d = a - base
        obs, pv = sign_flip(d)
        rows.append((16384, arm, a.mean(), obs, pv, int((d > 0).sum())))
        print(f'  {arm:26s} {a.mean():.4f}  delta {obs:+.4f}  '
              f'{int((d > 0).sum())}/8  p={pv:.4f}')
    return base.mean(), perm.mean(), rows


def grid_panel():
    print('=' * 72)
    print('FACTORIAL GRID, n=16384, 8 epochs, baseline arm')
    fits = load(GRID, 'baseline', 8, 'joint')
    seeds = sorted({k[0] for k in fits})
    bar = decoy_bar(fits, [(s, 16384, 0) for s in seeds])
    print(f'\n  decoy bar {bar:.4f}   (permuted-active bar would be 0.1396)')
    rows = []
    for perm in (0, 1):
        print(f'\n  {"genuine" if perm == 0 else "permuted"} detection'
              f'  (rows amplitude, cols target insertions)')
        print('          ' + ''.join(f'{c:>9}' for c in TARGETS))
        for a in AMPLITUDES:
            line = []
            for c in TARGETS:
                lo, hi = CELL[c]
                v = []
                for s in seeds:
                    f = fits[(s, 16384, perm)]
                    sel = ((np.abs(f['amp'] - a) < 1e-6) & (f['kind'] > 0)
                           & (f['counts'] >= lo) & (f['counts'] < hi))
                    if sel.any():
                        v.append(detection(f, bar, sel).mean())
                cell = float(np.mean(v)) if v else float('nan')
                line.append(cell)
                rows.append((perm, a, c, cell))
            print(f'  amp{a:5.0f} ' + ''.join(f'{x:9.3f}' for x in line))
    return bar, rows


if __name__ == '__main__':
    base, perm, arm_rows = power_panel()
    print()
    bar, grid_rows = grid_panel()
    with open('decoy_null_power.tsv', 'w') as fh:
        fh.write('n\tarm\tdetection\tdelta_vs_baseline\tp\twins\n')
        fh.write(f'16384\tbaseline\t{base}\t\t\t\n')
        for r in arm_rows:
            fh.write('\t'.join(str(x) for x in r) + '\n')
    with open('decoy_null_grid.tsv', 'w') as fh:
        fh.write('perm\tamplitude\ttarget_count\tdetection\n')
        for r in grid_rows:
            fh.write('\t'.join(str(x) for x in r) + '\n')
    print('\nwrote decoy_null_power.tsv decoy_null_grid.tsv')
