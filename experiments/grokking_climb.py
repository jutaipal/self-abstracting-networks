"""Climbing out: does inverting the objective help the grokking testbed leave the memorising solution,
and does the shape of the climb carry information?

Same network, split, initialisation and full-batch AdamW as grokking_memoriser.py (weight decay 1,
clean labels). Methods:
  wd     no climbing (control; reproduces grokking_memoriser 'wd').
  sleep  grokking_wake_sleep rewrite, lam .6 every 500 steps (control; reproduces 'sleep').
  msleep description-length Fourier sleep, kappa .1 every 500 steps (control; reproduces 'msleep').
  climb  every 500 steps the objective is inverted: normalised gradient ascent on the training
         cross-entropy, each step hp * ||theta|| long, until training accuracy falls below RIM
         (the rim of the memorised fit) or KMAX steps; then descent resumes. (A first version
         stopped where the loss slope began to fall; cross-entropy is unbounded above, so in a
         pilot the slope kept rising and the loss went from 0 to 30-170 within 10% of ||theta||.)
  sam    sharpness-aware minimisation (Foret et al. 2021): each update uses the gradient at
         theta + rho * g/||g||, rho = hp; the difference of the two gradients is the change of
         steepness along a short climb (about rho * Hessian * g/||g||).
For the other methods the same climb is also run every 500 steps on a copy of the weights (step
PROBE) as a probe; training is unaffected. Every climb is logged to <tag>_climbs.tsv.
Run: OPENBLAS_NUM_THREADS=1 python experiments/grokking_climb.py --frac .3 --seeds 5 --jobs 2
"""
import argparse, copy, csv
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from grokking_wake_sleep import init, forward, adamw, sleep, split, NAMES
from grokking_memoriser import conditions, loss_grad_mem, mdl_fourier_sleep

WD, LAM, KMAX, PROBE, RIM = 1., .6, 200, .0005, .9
GRID = {'wd': (0.,), 'sleep': (LAM,), 'msleep': (.1,), 'climb': (.0005, .002), 'sam': (.5, 2.)}


def pnorm(T):
    return float(np.sqrt(sum(float((T[k].astype(np.float64) ** 2).sum()) for k in NAMES)))


def climb(P, a, b, y, Oa, Ob, M, frac):
    """Normalised ascent on the training loss until training accuracy falls below RIM; P is changed
    in place. Returns the losses along the climb and the training accuracy at its end."""
    step = frac * pnorm(P); prof = []
    for k in range(KMAX + 1):
        loss, g, _ = loss_grad_mem(P, a, b, y, Oa, Ob, M); prof.append(loss)
        acc = float((forward(P, a, b)[3].argmax(1) == y).mean())
        if k == KMAX or acc < RIM: break
        s = step / max(pnorm(g), 1e-30)
        for n in NAMES: P[n] += (s * g[n]).astype(P[n].dtype)
    return prof, acc


def run(job):
    c, seed, method, hp = job
    p, steps, every = c['p'], c['steps'], c['every']
    rng, S = split(p, seed, c['frac'])
    P = init(rng, p, c['d'], c['hidden'], np.float32)
    S, y, _, _ = conditions(p, seed, 'clean', S)
    a, b, _ = S['train']; I = np.eye(p, dtype=np.float32); Oa, Ob = I[a], I[b]
    M = np.zeros((len(y), p), np.float32)
    Mo = {k: np.zeros_like(v) for k, v in P.items()}; Vo = {k: np.zeros_like(v) for k, v in P.items()}
    first = {'train': None, 'val': None, 'test': None}; trace = []; climbs = []; streak = 0
    for t in range(1, steps + 1):
        if t % c['sleep'] == 0:
            acc0 = float((forward(P, a, b)[3].argmax(1) == y).mean())
            if method == 'climb': prof, acc1 = climb(P, a, b, y, Oa, Ob, M, hp)
            else: prof, acc1 = climb(copy.deepcopy(P), a, b, y, Oa, Ob, M, PROBE)
            sl = np.diff(prof)
            climbs.append((seed, method, hp, t, len(prof) - 1, prof[0], prof[-1], float(sl.max()) if len(sl) else 0., acc0, acc1))
            if method == 'sleep': sleep(P, a, b, Oa, Ob, hp, 'sleep')
            if method == 'msleep': mdl_fourier_sleep(P, a, b, y, hp)
        loss, g, _ = loss_grad_mem(P, a, b, y, Oa, Ob, M)
        if method == 'sam':
            Q = {k: (P[k] + (hp / max(pnorm(g), 1e-30)) * g[k]).astype(P[k].dtype) for k in NAMES}
            g = loss_grad_mem(Q, a, b, y, Oa, Ob, M)[1]
        adamw(P, g, Mo, Vo, t, WD)
        if t % every == 0 or t == steps:
            acc = {}
            for k, (ak, bk, yk) in S.items():
                acc[k] = float((forward(P, ak, bk)[3].argmax(1) == (y if k == 'train' else yk)).mean())
            for k in first:
                if first[k] is None and acc[k] >= .99: first[k] = t
            trace.append((seed, method, hp, t, loss, acc['train'], acc['val'], acc['test'], pnorm(P)))
            streak = streak + 1 if min(acc['val'], acc['test']) >= .99 else 0
            if c['patience'] and streak >= c['patience']: break
    row = (seed, method, hp, WD, len(y), first['train'], first['val'], first['test'], t, *trace[-1][4:])
    return row, trace, climbs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p', type=int, default=59); ap.add_argument('--d', type=int, default=32)
    ap.add_argument('--hidden', type=int, default=128); ap.add_argument('--frac', type=float, default=.3)
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--every', type=int, default=100)
    ap.add_argument('--sleep', type=int, default=500); ap.add_argument('--patience', type=int, default=5)
    ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed0', type=int, default=0)
    ap.add_argument('--methods', nargs='+', default=list(GRID)); ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--tag', default='grokking_climb')
    a = ap.parse_args(); cfg = vars(a)
    jobs = [(cfg, s, m, hp) for s in range(a.seed0, a.seed0 + a.seeds) for m in a.methods for hp in GRID[m]]
    root = Path(__file__).resolve().parents[1] / 'results'
    with (root / f'{a.tag}.tsv').open('w') as f, (root / f'{a.tag}_trace.tsv').open('w') as g, \
            (root / f'{a.tag}_climbs.tsv').open('w') as h, Pool(a.jobs) as pool:
        w, tw, hw = (csv.writer(x, delimiter='\t', lineterminator='\n') for x in (f, g, h))
        w.writerow('seed method hp wd n_train t_train t_val t_test stopped loss train_acc val_acc test_acc norm'.split())
        tw.writerow('seed method hp step loss train_acc val_acc test_acc norm'.split())
        hw.writerow('seed method hp step climb_steps loss_start loss_end slope_max train_acc_before train_acc_after'.split())
        for row, trace, climbs in pool.imap(run, jobs):
            w.writerow(row); tw.writerows(trace); hw.writerows(climbs)
            for x in (f, g, h): x.flush()
            print(*row[:9], flush=True)


if __name__ == '__main__':
    main()
