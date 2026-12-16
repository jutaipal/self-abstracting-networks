"""Reuse of abstracted building blocks between related modular tasks.

Phase 1: learn (a+b) mod p from FRAC1 of all pairs with an abstraction method
  wd (AdamW wd 3), sleep (grokking_wake_sleep rewrite, lam .6, wd 1) or
  nuc (nuclear-norm decay mu 3, wd 1), stopping once validation and test
  accuracy have stayed >= .99 for --patience evaluations.
Phase 2: learn a second operation from less data (--frac2) with plain AdamW
  (wd 1), starting from
  scratch     fresh initialisation (the same draw as phase 1 for that seed),
  emb         phase-1 token embedding E with a fresh MLP,
  emb_frozen  phase-1 E kept fixed (reuse of the building block as it is),
  emb_perm    phase-1 E with its token rows permuted: the same vectors and
              spectrum, but no arithmetic structure (control).
sub (a-b) mod p shares the additive Fourier basis with add; mul (a*b) mod p does
not (its structure lives on discrete logarithms) and is the negative control.
Phase-2 training pairs are a subset of the phase-1 ones (nested split); the
validation and test pairs are unseen in both phases.
Phase-1 networks are cached (--cache) and reused by later invocations.
Runs behind results/grokking_transfer_*.tsv (budget 10k steps per phase):
  export OPENBLAS_NUM_THREADS=1
  python experiments/grokking_transfer.py --ops sub --frac2 .3 --seeds 10 --steps 10000 --tag grokking_transfer_sub30 --jobs 2
  python experiments/grokking_transfer.py --ops sub --frac2 .2 --seeds 10 --steps 10000 --tag grokking_transfer_sub20 --jobs 2
  python experiments/grokking_transfer.py --ops sub --frac2 .1 --seeds 5 --steps 10000 --tag grokking_transfer_sub10 --jobs 2
  python experiments/grokking_transfer.py --ops mul --frac2 .3 --seeds 5 --steps 10000 --tag grokking_transfer_mul30 --jobs 2
"""
import argparse, csv
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from grokking_wake_sleep import init, forward, adamw, sleep, split, loss_grad, fourier_top, eff_rank, LR

OPS = {'add': lambda a, b, p: (a + b) % p, 'sub': lambda a, b, p: (a - b) % p, 'mul': lambda a, b, p: (a * b) % p}
SOURCES = {'wd': (3., None, None), 'sleep': (1., .6, None), 'nuc': (1., None, 3.)}   # (wd, sleep lam, nuc mu)
INITS = ('emb', 'emb_frozen', 'emb_perm')
FRAC1, WD2 = .5, 1.


def data(p, seed, frac, op):
    rng, S = split(p, seed, frac)
    return rng, {k: (a, b, OPS[op](a, b, p)) for k, (a, b, _) in S.items()}


def train(c, P, S, wd, lam=None, mu=None, frozen=False):
    a, b, y = S['train']; I = np.eye(c['p'], dtype=np.float32); Oa, Ob = I[a], I[b]
    M = {k: np.zeros_like(v) for k, v in P.items()}; V = {k: np.zeros_like(v) for k, v in P.items()}
    first = {'train': None, 'val': None, 'test': None}; streak = 0
    for t in range(1, c['steps'] + 1):
        if lam is not None and t % c['sleep'] == 0: sleep(P, a, b, Oa, Ob, lam, 'sleep')
        loss, g = loss_grad(P, a, b, y, Oa, Ob)
        E0 = P['E'].copy() if frozen else None
        adamw(P, g, M, V, t, wd)
        if frozen: P['E'] = E0                                   # no update and no decay of E
        if mu is not None:                                        # proximal nuclear-norm step
            for k in ('E', 'W1', 'W2'):
                u, s, vt = np.linalg.svd(P[k], full_matrices=False)
                P[k] = np.ascontiguousarray((u * np.maximum(s - LR * mu, 0)) @ vt, dtype=np.float32)
        if t % c['every'] == 0 or t == c['steps']:
            acc = {k: float((forward(P, *S[k][:2])[3].argmax(1) == S[k][2]).mean()) for k in S}
            for k in first:
                if first[k] is None and acc[k] >= .99: first[k] = t
            streak = streak + 1 if min(acc['val'], acc['test']) >= .99 else 0
            if c['patience'] and streak >= c['patience']: break
    return P, first, t, loss, acc


def phase1(job):
    """Train (or load from the cache) the phase-1 network of one seed and source."""
    c, seed, src = job
    path = Path(c['cache']) / f'p1_{src}_{seed}_steps{c["steps"]}.npz'
    if path.exists():
        meta = np.load(path)['meta']
    else:
        rng, S = data(c['p'], seed, FRAC1, 'add')
        P = init(rng, c['p'], c['d'], c['hidden'], np.float32)
        P, first, t, loss, acc = train(c, P, S, *SOURCES[src])
        meta = np.array([np.nan if first[k] is None else first[k] for k in ('train', 'val', 'test')]
                        + [t, acc['test'], fourier_top(P['E']), eff_rank(P['E'])])
        np.savez(path, meta=meta, **P)
    return (seed, src, *[None if np.isnan(x) else int(x) for x in meta[:3]], int(meta[3]), *meta[4:])


def phase2(job):
    c, seed, op, src, how = job
    rng, S = data(c['p'], seed, c['frac2'], op)
    P = init(rng, c['p'], c['d'], c['hidden'], np.float32)      # same fresh draw as scratch
    if src != 'scratch':
        E = np.load(Path(c['cache']) / f'p1_{src}_{seed}_steps{c["steps"]}.npz')['E']
        if how == 'emb_perm': E = E[np.random.default_rng(seed + 2000).permutation(c['p'])]
        P['E'] = np.ascontiguousarray(E, dtype=np.float32)
    E_in = fourier_top(P['E'])
    P, first, t, loss, acc = train(c, P, S, WD2, frozen=how == 'emb_frozen')
    return (seed, op, c['frac2'], src, how, len(S['train'][2]), first['train'], first['val'], first['test'], t,
            loss, acc['train'], acc['val'], acc['test'], E_in, fourier_top(P['E']), eff_rank(P['E']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p', type=int, default=59); ap.add_argument('--d', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=128); ap.add_argument('--frac2', type=float, default=.3)
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--every', type=int, default=100)
    ap.add_argument('--sleep', type=int, default=500); ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--ops', nargs='+', default=['sub', 'mul']); ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--cache', default='/tmp/grokking_transfer_cache'); ap.add_argument('--tag', default='grokking_transfer')
    a = ap.parse_args(); cfg = vars(a); Path(a.cache).mkdir(parents=True, exist_ok=True)
    seeds = range(a.seed0, a.seed0 + a.seeds)
    root = Path(__file__).resolve().parents[1] / 'results'
    with Pool(a.jobs) as pool:
        with (root / f'{a.tag}_phase1.tsv').open('w') as f:
            w = csv.writer(f, delimiter='\t', lineterminator='\n')
            w.writerow('seed source t_train t_val t_test stopped test_acc fourier_top5 eff_rank_E'.split())
            for row in pool.imap(phase1, [(cfg, s, src) for s in seeds for src in SOURCES]):
                w.writerow(row); f.flush(); print('phase1', *row[:6], flush=True)
        jobs = [(cfg, s, op, src, how) for op in a.ops for s in seeds
                for src, how in [('scratch', 'scratch')] + [(src, how) for src in SOURCES for how in INITS]]
        with (root / f'{a.tag}.tsv').open('w') as f:
            w = csv.writer(f, delimiter='\t', lineterminator='\n')
            w.writerow('seed op frac2 source init n_train t_train t_val t_test stopped loss train_acc val_acc test_acc '
                       'fourier_top5_start fourier_top5_end eff_rank_E'.split())
            for row in pool.imap(phase2, jobs):
                w.writerow(row); f.flush(); print('phase2', *row[:9], flush=True)


if __name__ == '__main__':
    main()
