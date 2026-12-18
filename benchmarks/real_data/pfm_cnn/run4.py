"""Leakage-free version of the fair comparison: motifs discovered from the training subset only.

run3.py discovered its 42 motifs on the whole signal file, so validation and test sequences
contributed to the dictionary every PFM arm used. Here autoseed is run separately for each training
size, on that subset's own signal and background reads, and nothing outside the training subset is
seen before the test set is scored. Everything else - architecture, split, optimiser, seeds, early
stopping - is identical to run3.py.

count_threshold is 'auto' rather than the notebook's 100, because a fixed count threshold tuned for
50787 reads finds nothing in a 1000-read subset. At most 42 motifs are kept (by information
content) so the first layer matches run3.py's 84 fixed + 44 free; when fewer are found, the free
block grows to keep the layer at 128 channels.
"""
import sys, os, csv, json, time, copy, tempfile, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from pathlib import Path
from sklearn.metrics import roc_auc_score
import tss_motif as TM
import run3 as R3

here = Path(os.path.dirname(os.path.abspath(__file__)))
DATA = Path(os.environ.get('AUTOSEED_DATA', '.'))
I2B = np.array(list('ACGT'))
MAX_MOTIFS = 42

def write_seq(idx_arr, path):
    with open(path, 'w') as f:
        for row in idx_arr: f.write(''.join(I2B[row]) + '\n')

def ic(c):
    p = c / np.clip(c.sum(0), 1e-9, None)
    return float((2 + (p * np.log2(np.clip(p, 1e-9, None))).sum(0)).sum())

def discover(idx, lab, subset, n, cache):
    """autoseed on the training subset only; cached per size since the subset is seed-independent."""
    f = cache / f'motifs_{n}.pkl'
    if f.exists():
        d = pickle.load(open(f, 'rb')); return d['mats'], d['n_found']
    with tempfile.TemporaryDirectory() as td:
        sp, bp = os.path.join(td, 's.seq'), os.path.join(td, 'b.seq')
        write_seq(idx[subset][lab[subset] == 1], sp); write_seq(idx[subset][lab[subset] == 0], bp)
        t = time.time()
        r = TM.autoseed(sp, bp, min_k=5, max_k=8, top_n=100, max_extension=4,
                        count_threshold='auto', length_cutoff=0.35, mismatches=1,
                        similarity_cutoff=0.20, svg=False, verbose=False)
    mats = [np.clip(np.asarray(m['counts'], float), 0, None) + 1e-3 for m in r['motifs']]
    n_found = len(mats)
    mats = [m for _, m in sorted(zip([-ic(m) for m in mats], mats), key=lambda kv: kv[0])][:MAX_MOTIFS]
    print(f'n={n}: autoseed found {n_found} motifs in {time.time()-t:.0f}s, keeping {len(mats)}', flush=True)
    pickle.dump(dict(mats=mats, n_found=n_found), open(f, 'wb'))
    return mats, n_found

def main(seed):
    cache = here / 'motifs_trainonly'; cache.mkdir(exist_ok=True)
    sig, bg = R3.load_seqs(DATA / 'STARRseq_promoter_80bp.seq'), R3.load_seqs(DATA / '80bpshuffled.seq')
    idx = np.concatenate([sig, bg]); lab = np.r_[np.ones(len(sig)), np.zeros(len(bg))].astype(np.float32)
    perm = np.random.default_rng(0).permutation(len(lab))
    te, va, pool = perm[:R3.NTEST], perm[R3.NTEST:R3.NTEST + R3.NVAL], perm[R3.NTEST + R3.NVAL:]
    Xte, yte = R3.onehot(idx[te]), torch.tensor(lab[te])
    Xva, yva = R3.onehot(idx[va]), torch.tensor(lab[va])
    rows = []
    for n in R3.SIZES:
        s = pool[:n]
        mats, n_found = discover(idx, lab, s, n, cache)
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
            with open(here / f'lc4_{seed}.tsv', 'w') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t'); w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    main(int(sys.argv[1]))
