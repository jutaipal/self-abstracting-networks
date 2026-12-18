"""Training compute for the fair comparison: FLOPs per sequence, and FLOPs to reach a set point.

Per-sequence cost is measured with torch FlopCounterMode (multiplies and adds counted alike;
elementwise ReLU/pooling and the optimiser update are not counted, so these are floors). All four
arms share one architecture, so their per-sequence cost is the same by construction and the
measurement only confirms it: the difference between arms is entirely how much DATA and how many
EPOCHS each needs, not what a pass costs. That is the opposite of the MR001 result, where the
feature model was also about 1.5e3 times cheaper per sequence at inference.

Training FLOPs for a run = n_train * epochs_to_best * fwd_bwd_per_seq + n_val * fwd_per_seq per
epoch (validation AUROC is evaluated every epoch). Set points are on mean test AUROC over seeds.
"""
import sys, os, csv, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from pathlib import Path
from torch.utils.flop_counter import FlopCounterMode
import run3 as R3

here = Path(__file__).resolve().parent
SET_POINTS = [0.75, 0.80]
NVAL = R3.NVAL

def per_seq(build, bs=64):
    m = build(); x = torch.zeros(bs, 4, 80)
    m.eval()
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad(): m(x)
    fwd = fc.get_total_flops() / bs
    m.train()
    with FlopCounterMode(display=False) as fc:
        m(x).sum().backward()
    return fwd, fc.get_total_flops() / bs

def main():
    fx = R3.motif_filters()
    g = torch.Generator().manual_seed(0)
    rand_fixed = torch.randn(fx.shape, generator=g) * fx.std()
    builds = {'cnn_free': lambda: R3.CompositeCNN(None),
              'cnn_pfm': lambda: R3.CompositeCNN(fx, False),
              'cnn_pfmtrain': lambda: R3.CompositeCNN(fx, True),
              'cnn_randfrozen': lambda: R3.CompositeCNN(rand_fixed, False)}
    cost = {}
    for arm, b in builds.items():
        fwd, fb = per_seq(b)
        cost[arm] = dict(fwd_per_seq=fwd, fwd_bwd_per_seq=fb,
                         trainable=sum(p.numel() for p in b().parameters() if p.requires_grad))
        print(f'{arm:<16} fwd {fwd:.3e}  fwd+bwd {fb:.3e}  trainable {cost[arm]["trainable"]}', flush=True)

    rows = [r for f in ('lc3_0.tsv', 'lc3_1.tsv') for r in csv.DictReader(open(here / f), delimiter='\t')]
    out = []
    for r in rows:
        n, arm, ep = int(r['n_train']), r['arm'], int(r['best_epoch'])
        c = cost[arm]
        fl = ep * (n * c['fwd_bwd_per_seq'] + NVAL * c['fwd_per_seq'])
        out.append({**r, 'train_flops_to_best': f"{fl:.3e}",
                    'fwd_bwd_flops_per_seq': f"{c['fwd_bwd_per_seq']:.3e}",
                    'infer_flops_per_seq': f"{c['fwd_per_seq']:.3e}"})
    with open(here / 'pfm_init_cnn_compute.tsv', 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter='\t'); w.writeheader(); w.writerows(out)

    # cheapest configuration reaching each set point, on mean test AUROC
    print('\nset point   arm              n_train  mean AUROC  train FLOPs')
    summary = {}
    for sp in SET_POINTS:
        for arm in builds:
            hit = None
            for n in R3.SIZES:
                g2 = [r for r in out if r['arm'] == arm and int(r['n_train']) == n]
                mean = sum(float(r['test_auroc']) for r in g2) / len(g2)
                if mean >= sp:
                    hit = (n, mean, sum(float(r['train_flops_to_best']) for r in g2) / len(g2)); break
            summary[f'{sp}|{arm}'] = hit
            s = f'{n:>7}  {hit[1]:.3f}      {hit[2]:.3e}' if hit else '      -      -            -'
            print(f'{sp:<11} {arm:<16} {s}')
    json.dump({k: (None if v is None else dict(n_train=v[0], mean_auroc=round(v[1], 4), train_flops=v[2]))
               for k, v in summary.items()}, open(here / 'pfm_init_cnn_setpoints.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
