"""Training compute for the LEAKAGE-FREE comparison (run4): FLOPs per sequence, FLOPs to set point.

Same accounting as compute_flops.py, applied to lc4_*.tsv instead of lc3_*.tsv. Two differences
from the run3 version:

 1. The fixed block is the dictionary discovered from that training subset alone, so its channel
    count varies with n (8, 34, 78 channels for 4, 17, 39 motifs). conv1 output is held at 128
    channels in every case, so the per-sequence cost should be identical across sizes and arms;
    this script measures each size to confirm rather than assume it.
 2. Discovery is no longer free of the data budget. autoseed ran on the training subset, so its
    cost belongs to the run. It is not FLOP-counted (it is not a torch graph), so wall-clock from
    the run log is reported alongside an arithmetic upper bound.

Per-sequence cost from FlopCounterMode (multiplies and adds alike; elementwise ReLU/pooling and
the optimiser update uncounted, so these are floors). Training FLOPs for a run =
best_epoch * (n_train * fwd_bwd_per_seq + n_val * fwd_per_seq). Set points on mean test AUROC.
"""
import sys, os, csv, json, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from pathlib import Path
from torch.utils.flop_counter import FlopCounterMode
import tss_motif as TM
import run3 as R3

here = Path(os.path.dirname(os.path.abspath(__file__)))
SET_POINTS = [0.75, 0.80]
NVAL = R3.NVAL
DISCOVERY_SECONDS = {2000: 9, 4000: 14, 6000: 28, 8000: 35, 32000: 78}  # run logs, one run per size
SIZES = sorted(DISCOVERY_SECONDS)     # run4 sizes plus the run4b intermediate points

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

def fixed_for(n):
    d = pickle.load(open(here / 'motifs_trainonly' / f'motifs_{n}.pkl', 'rb'))
    return torch.tensor(np.asarray(TM.pwm_filters(list(d['mats']), width=R3.KW, strands=2, scale=0.1),
                                   dtype=np.float32))

def main():
    cost = {}
    for n in SIZES:
        fx = fixed_for(n)
        g = torch.Generator().manual_seed(0)
        rand_fixed = torch.randn(fx.shape, generator=g) * fx.std()
        builds = {'cnn_free': lambda: R3.CompositeCNN(None),
                  'cnn_pfm': lambda: R3.CompositeCNN(fx, False),
                  'cnn_pfmtrain': lambda: R3.CompositeCNN(fx, True),
                  'cnn_randfrozen': lambda: R3.CompositeCNN(rand_fixed, False)}
        for arm, b in builds.items():
            fwd, fb = per_seq(b)
            cost[(n, arm)] = dict(fwd_per_seq=fwd, fwd_bwd_per_seq=fb)
        print(f'n={n:>6} fixed_channels={fx.shape[0]:>3}  fwd {fwd:.3e}  fwd+bwd {fb:.3e}', flush=True)

    rows = [r for f in ('lc4_0.tsv', 'lc4_1.tsv', 'lc4b_0.tsv', 'lc4b_1.tsv')
            for r in csv.DictReader(open(here / f), delimiter='\t')]
    out = []
    for r in rows:
        n, arm, ep = int(r['n_train']), r['arm'], int(r['best_epoch'])
        c = cost[(n, arm)]
        fl = ep * (n * c['fwd_bwd_per_seq'] + NVAL * c['fwd_per_seq'])
        out.append({**r, 'train_flops_to_best': f"{fl:.3e}",
                    'fwd_bwd_flops_per_seq': f"{c['fwd_bwd_per_seq']:.3e}",
                    'infer_flops_per_seq': f"{c['fwd_per_seq']:.3e}",
                    'discovery_seconds': DISCOVERY_SECONDS[n]})
    with open(here / 'pfm_init_cnn_trainonly_compute.tsv', 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), delimiter='\t'); w.writeheader(); w.writerows(out)

    print('\nset point   arm              n_train  mean AUROC  train FLOPs')
    summary = {}
    for sp in SET_POINTS:
        for arm in ('cnn_free', 'cnn_pfm', 'cnn_pfmtrain', 'cnn_randfrozen'):
            hit = None
            for n in SIZES:
                g2 = [r for r in out if r['arm'] == arm and int(r['n_train']) == n]
                mean = sum(float(r['test_auroc']) for r in g2) / len(g2)
                if mean >= sp:
                    hit = (n, mean, sum(float(r['train_flops_to_best']) for r in g2) / len(g2)); break
            summary[f'{sp}|{arm}'] = hit
            s = f'{hit[0]:>7}  {hit[1]:.3f}      {hit[2]:.3e}' if hit else '      -      -            -'
            print(f'{sp:<11} {arm:<16} {s}')
    json.dump({k: (None if v is None else dict(n_train=v[0], mean_auroc=round(v[1], 4), train_flops=v[2]))
               for k, v in summary.items()}, open(here / 'pfm_init_cnn_trainonly_setpoints.json', 'w'), indent=1)

if __name__ == '__main__':
    main()
