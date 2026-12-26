"""Compare arms on a GridPanel at one fixed readout, each against its own decoy null.

Every arm is read through the same readout (two_hit) so the comparison is not
confounded by the baseline arm's different primary readout. Each arm is scored
against the exposure-matched zero-weight decoys of its OWN fits (grid_frontier.bars);
a secondary pass uses the baseline's bars for every arm.

Primary region, fixed before looking: amplitude >= 32 and >= 300 insertions
(the range where the grid pilots detected anything). Primary statistic: per-seed
mean detection over those cells. Test: exact paired sign-flip over seeds
(2^8 enumerations, floor p = 2/256), Holm across the two feedback contrasts.

Usage: grid_arm_compare.py <baseline root> <feedback root> [epoch]   (default 8)
Trains nothing.
"""
import glob
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grid_frontier import RUNGS, bars, surface  # noqa: E402

READOUT = 'two_hit'


def load_arm(root, arm, epoch):
    fits = {}
    for d in sorted(glob.glob(os.path.join(root, '*_' + arm))):
        seed, n, perm = os.path.basename(d).split('_')[:3]
        with np.load(os.path.join(d, f'raw_{epoch}_{READOUT}.npz')) as z:
            raw = z['diff'].mean(1)
        with np.load(os.path.join(d, 'panel.npz')) as p:
            w, kind = p['weights'], p['kind']
        with np.load(os.path.join(d, 'exposure.npz')) as e:
            counts = e['counts']
        fits[(int(seed), int(perm))] = dict(
            raw=raw, w=w, act=w != 0, kind=kind, counts=counts, amp=np.abs(w).max(1))
    return fits


def seed_scores(fits, seeds, bar, amps, perm, prim_amps, prim_rungs):
    out = []
    for s in seeds:
        g = surface(fits, [s], bar, amps, perm)
        v = [g[(a, t)][0] for a in prim_amps for t in prim_rungs
             if (a, t) in g and np.isfinite(g[(a, t)][0])]
        out.append(float(np.mean(v)) if v else float('nan'))
    return np.array(out)


def signflip_p(d):
    d = np.asarray(d, float)
    signs = np.array(list(itertools.product((-1, 1), repeat=len(d))))
    return float((np.abs((signs * d).sum(1)) >= abs(d.sum()) - 1e-12).mean())


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main(base_root, fb_root, epoch):
    arms = {'two_hit': (base_root, 'baseline'),
            'direct_feedback_two_hit': (fb_root, 'direct_feedback_two_hit'),
            'combined_feedback': (fb_root, 'combined_feedback')}
    fits = {a: load_arm(r, d, epoch) for a, (r, d) in arms.items()}
    seeds = sorted(set.intersection(*[{k[0] for k in f if (k[0], 0) in f and (k[0], 1) in f}
                                      for f in fits.values()]))
    print(f'seeds in common: {len(seeds)}  {seeds[0]}..{seeds[-1]}')
    amps = sorted({float(a) for s in seeds for a in fits['two_hit'][(s, 0)]['amp']
                   [fits['two_hit'][(s, 0)]['kind'] > 0]})
    prim_amps = [a for a in amps if a >= 32 - 1e-9]
    prim_rungs = [t for t, _, _ in RUNGS if t >= 300]
    print(f'primary cells: amplitudes {prim_amps} x rungs {prim_rungs}')
    own = {a: bars(f, seeds) for a, f in fits.items()}
    rows, res = [], {}
    for kind, bar_of in (('own', lambda a: own[a]), ('common', lambda a: own['two_hit'])):
        print(f'\n== bars: {kind} ==')
        for a, f in fits.items():
            for perm in (0, 1):
                sc = seed_scores(f, seeds, bar_of(a), amps, perm, prim_amps, prim_rungs)
                res[(kind, a, perm)] = sc
                rows += [(a, kind, perm, s, v) for s, v in zip(seeds, sc)]
            print(f'  {a:26s} genuine {np.nanmean(res[(kind, a, 0)]):.4f}   '
                  f'permuted {np.nanmean(res[(kind, a, 1)]):.4f}')
        ps, info = [], []
        for a in ('direct_feedback_two_hit', 'combined_feedback'):
            d = res[(kind, a, 0)] - res[(kind, 'two_hit', 0)]
            ps.append(signflip_p(d))
            info.append((a, float(np.mean(d)), int((d > 0).sum()), int((d < 0).sum())))
        adj = holm(np.array(ps))
        for (a, md, w, l), p, q in zip(info, ps, adj):
            print(f'  {a:26s} vs two_hit: mean diff {md:+.4f}  better in {w}/{len(seeds)}, '
                  f'worse in {l}  p={p:.4f}  Holm={q:.4f}')
    print('\nown-bar decoy sizes (decoy-contexts per rung):')
    for a in fits:
        print(f'  {a:26s} ' + '  '.join(f'{t}:{own[a][t][1]}' for t in own[a]))
    tag = next((p for p in reversed(os.path.abspath(fb_root).split(os.sep))
                if p.startswith('pwm500')), 'fb')
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'grid_arm_compare_{tag}.tsv')
    with open(out, 'w') as fh:
        fh.write('arm\tbar\tperm\tseed\tdetection\n')
        for r in rows:
            fh.write('\t'.join(str(x) for x in r) + '\n')
    print(f'\nwrote {os.path.basename(out)}')


if __name__ == '__main__':
    main(os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2]),
         sys.argv[3] if len(sys.argv) > 3 else '8')
