"""Score a GridPanel run: detection per cell against an exposure-matched null.

Each cell is scored against the zero-weight decoys that sit at the same
insertion rung, because a motif's insertion moves the prediction even with no
effect of its own and that artefact grows with exposure.  A pooled null cannot
separate the two.

Cells are recovered from the saved files alone - amplitude from panel.npz
weights, exposure from exposure.npz counts - so a run scores correctly whatever
grid constants produced it.

Usage: grid_frontier.py <run root> [epoch]   (default epoch 8)
Trains nothing.
"""
import glob
import os
import sys

import numpy as np

# The low rung starts at 1, not 0: motifs the grid leaves out get no insertions
# at all, and an untrained motif is a different population from a decoy that was
# inserted as often as the cell it scores.
RUNGS = [(10, 1, 20), (30, 20, 60), (100, 60, 200), (300, 200, 600),
         (1000, 600, 10 ** 9)]


def load(root, epoch, readout='joint'):
    fits = {}
    for d in sorted(glob.glob(os.path.join(root, '*_baseline'))):
        seed, n, perm = os.path.basename(d).split('_')[:3]
        with np.load(os.path.join(d, f'raw_{epoch}_{readout}.npz')) as z:
            raw = z['diff'].mean(1)
        with np.load(os.path.join(d, 'panel.npz')) as p:
            w, kind = p['weights'], p['kind']
        with np.load(os.path.join(d, 'exposure.npz')) as e:
            counts = e['counts']
        fits[(int(seed), int(perm))] = dict(
            raw=raw, w=w, act=w != 0, kind=kind, counts=counts,
            amp=np.abs(w).max(1))
    return fits


def bars(fits, seeds):
    """95th percentile of |response| among zero-weight motifs at each rung.

    On the raw response, not the sign-corrected one: a decoy's weights are all
    zero, so np.sign would zero the quantity being measured.
    """
    out = {}
    for target, lo, hi in RUNGS:
        pool = []
        for s in seeds:
            f = fits[(s, 0)]
            sel = (f['kind'] == 0) & (f['counts'] >= lo) & (f['counts'] < hi)
            if sel.any():
                pool.append(np.abs(f['raw'][sel]).ravel())
        if pool:
            v = np.concatenate(pool)
            out[target] = (float(np.quantile(v, 0.95)), int(v.size))
    return out


def surface(fits, seeds, bar, amplitudes, perm):
    grid = {}
    for a in amplitudes:
        for target, lo, hi in RUNGS:
            if target not in bar:
                continue
            vals = []
            for s in seeds:
                f = fits[(s, perm)]
                sel = ((np.abs(f['amp'] - a) < 1e-6) & (f['kind'] > 0)
                       & (f['counts'] >= lo) & (f['counts'] < hi))
                if sel.any():
                    per = (((f['raw'] * np.sign(f['w']) >= bar[target][0]) & f['act'])
                           .sum(1) / np.clip(f['act'].sum(1), 1, None))
                    vals.append(per[sel].mean())
            grid[(a, target)] = (float(np.mean(vals)) if vals else float('nan'),
                                 len(vals))
    return grid


def main(root, epoch):
    fits = load(root, epoch)
    if not fits:
        raise SystemExit(f'no baseline fits under {root}')
    seeds = sorted({k[0] for k in fits})
    amplitudes = sorted({float(a) for s in seeds
                         for a in fits[(s, 0)]['amp'][fits[(s, 0)]['kind'] > 0]})
    print(f'{root}\n  seeds {len(seeds)}  fits {len(fits)}  '
          f'amplitudes {[f"{a:g}" for a in amplitudes]}')
    bar = bars(fits, seeds)
    print('\n  exposure-matched decoy bars:')
    for target, (b, size) in bar.items():
        print(f'    ~{target:5d} insertions   bar {b:9.4f}   from {size:6d} decoy-contexts')
    rows = []
    for perm in (0, 1):
        g = surface(fits, seeds, bar, amplitudes, perm)
        print(f'\n  {"genuine" if perm == 0 else "permuted"} detection')
        print('            ' + ''.join(f'{t:>9}' for t, _, _ in RUNGS if t in bar))
        for a in amplitudes:
            line = ''.join(f'{g[(a, t)][0]:9.3f}' for t, _, _ in RUNGS if t in bar)
            print(f'    amp{a:7g} ' + line)
        for (a, t), (v, k) in g.items():
            rows.append((perm, a, t, v, k, bar[t][0]))
    gen = [v for (p, a, t, v, k, b) in rows if p == 0 and np.isfinite(v)]
    per = [v for (p, a, t, v, k, b) in rows if p == 1 and np.isfinite(v)]
    print(f'\n  cells >0.05: {sum(v > 0.05 for v in gen)}/{len(gen)}   '
          f'>0.20: {sum(v > 0.20 for v in gen)}   >0.50: {sum(v > 0.50 for v in gen)}')
    print(f'  max permuted cell: {max(per):.3f}')
    parts = os.path.abspath(root).rstrip('/').split(os.sep)
    tag = next((p for p in reversed(parts) if p.startswith('pwm500')), parts[-1])
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       f'frontier_{tag}.tsv')
    with open(out, 'w') as fh:
        fh.write('perm\tamplitude\trung\tdetection\tseeds\tbar\n')
        for r in rows:
            fh.write('\t'.join(str(x) for x in r) + '\n')
    print(f'  wrote {os.path.basename(out)}')


if __name__ == '__main__':
    main(os.path.expanduser(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else '8')
