"""Intermediate training sizes for the leakage-free comparison, to resolve the 0.75 set-point crossing.

run4.py evaluated n = 2000, 8000, 32000. The 0.75 set point falls between the first two for every
arm, so the grid cannot say how much data the PFM arms actually save. This driver runs the same
pipeline at the intermediate sizes only and writes lc4b_{seed}.tsv, leaving lc4_{seed}.tsv intact.

Everything else is run4's: the same split (seeded on 0), the same training-subset-only discovery
(run4.discover, cached per size), the same four arms and the same training loop.
"""
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from pathlib import Path
import tss_motif as TM
import run3 as R3
import run4 as R4

here = Path(os.path.dirname(os.path.abspath(__file__)))
SIZES_B = [4000, 6000]

def main(seed):
    cache = here / 'motifs_trainonly'; cache.mkdir(exist_ok=True)
    sig, bg = R3.load_seqs(R4.DATA / 'STARRseq_promoter_80bp.seq'), R3.load_seqs(R4.DATA / '80bpshuffled.seq')
    idx = np.concatenate([sig, bg]); lab = np.r_[np.ones(len(sig)), np.zeros(len(bg))].astype(np.float32)
    perm = np.random.default_rng(0).permutation(len(lab))
    te, va, pool = perm[:R3.NTEST], perm[R3.NTEST:R3.NTEST + R3.NVAL], perm[R3.NTEST + R3.NVAL:]
    Xte, yte = R3.onehot(idx[te]), torch.tensor(lab[te])
    Xva, yva = R3.onehot(idx[va]), torch.tensor(lab[va])
    rows = []
    for n in SIZES_B:
        s = pool[:n]
        mats, n_found = R4.discover(idx, lab, s, n, cache)
        fx = torch.tensor(np.asarray(TM.pwm_filters(list(mats), width=R3.KW, strands=2, scale=0.1),
                                     dtype=np.float32))
        g = torch.Generator().manual_seed(seed)
        rand_fixed = torch.randn(fx.shape, generator=g) * fx.std()
        arms = {'cnn_free': lambda: R3.CompositeCNN(None),
                'cnn_pfm': lambda: R3.CompositeCNN(fx, False),
                'cnn_pfmtrain': lambda: R3.CompositeCNN(fx, True),
                'cnn_randfrozen': lambda: R3.CompositeCNN(rand_fixed, False)}
        Xtr, ytr = R3.onehot(idx[s]), torch.tensor(lab[s])
        for arm, build in arms.items():
            torch.manual_seed(seed); m = build()
            v, bep, ran, secs = R3.train(m, Xtr, ytr, Xva, yva, seed)
            row = dict(seed=seed, n_train=n, arm=arm, motifs_found=n_found, motifs_used=len(mats),
                       fixed_channels=int(fx.shape[0]),
                       trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                       val_auroc=round(v, 4), test_auroc=round(R3.auroc(m, Xte, yte), 4),
                       train_auroc=round(R3.auroc(m, Xtr[:10000], ytr[:10000]), 4),
                       best_epoch=bep, epochs_run=ran, seconds=round(secs, 1))
            rows.append(row); print(row, flush=True)
            with open(here / f'lc4b_{seed}.tsv', 'w') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t'); w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    main(int(sys.argv[1]))
