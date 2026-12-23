"""Deliberately contaminated designs: test sequences placed in the training set.

Fixed training budget n = 4000. A fraction f of the training set is taken from the TEST split (with
labels), the rest from the clean training pool, so f trades clean data for leaked data at constant n.
The dictionary is discovered on that same contaminated training set (autoseed), exactly as an
unwitting pipeline would. Early stopping uses the clean validation split.

Evaluation sets (fixed across f, so rows are comparable):
  clean  = test[4000:]  (6000 reads, never leaked at any f)
  leaked = test[:400]   (in the training set for every f > 0, never at f = 0)
Overfitting signature = leaked AUROC - clean AUROC. Arms: the four CNN arms of run3/run4, a motif-score
logistic regression (features-first, 2*motifs inputs, cannot memorise), a 6-mer logistic regression
(4096 inputs) and a 12-mer hashed-presence logistic regression (2^18 inputs, high memorisation capacity).
"""
import sys, os, csv, time, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, torch
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from pathlib import Path
import tss_motif as TM
import run3 as R3, run4 as R4

here = Path(os.path.dirname(os.path.abspath(__file__)))
N_TRAIN = 4000
FRACS = [0.0, 0.1, 0.25, 0.5, 1.0]
N_LEAKSET, N_CLEAN_FROM = 400, 4000

def kmer_counts(idx, k):
    n, L = idx.shape; code = np.zeros((n, L - k + 1), dtype=np.int64)
    for j in range(k): code = code * 4 + idx[:, j:L - k + 1 + j].astype(np.int64)
    return code

def sparse_kmers(idx, k, dim=None, rc=True):
    parts = [kmer_counts(idx, k)]
    if rc: parts.append(kmer_counts((3 - idx)[:, ::-1], k))
    code = np.concatenate(parts, 1)
    if dim is not None: code = (code * 2654435761) % dim
    rows = np.repeat(np.arange(idx.shape[0]), code.shape[1])
    m = sp.csr_matrix((np.ones(code.size, np.float32), (rows, code.ravel())), shape=(idx.shape[0], dim or 4 ** k))
    m.sum_duplicates(); m.data = np.minimum(m.data, 1.0) if dim else m.data
    return m

def motif_scores(fx, X):
    with torch.no_grad():
        out = torch.nn.functional.conv1d(X, fx.float(), padding=R3.KW // 2)
        return out.max(2).values.numpy()

def main(seed):
    sig, bg = R3.load_seqs(R4.DATA / 'STARRseq_promoter_80bp.seq'), R3.load_seqs(R4.DATA / '80bpshuffled.seq')
    idx = np.concatenate([sig, bg]); lab = np.r_[np.ones(len(sig)), np.zeros(len(bg))].astype(np.float32)
    perm = np.random.default_rng(0).permutation(len(lab))
    te, va, pool = perm[:R3.NTEST], perm[R3.NTEST:R3.NTEST + R3.NVAL], perm[R3.NTEST + R3.NVAL:]
    Xva, yva = R3.onehot(idx[va]), torch.tensor(lab[va])
    clean, leakset = te[N_CLEAN_FROM:], te[:N_LEAKSET]
    Xcl, ycl = R3.onehot(idx[clean]), torch.tensor(lab[clean])
    Xlk, ylk = R3.onehot(idx[leakset]), torch.tensor(lab[leakset])
    cl_np, lk_np = lab[clean], lab[leakset]
    ppool = np.random.default_rng(100 + seed).permutation(pool)
    rows = []
    for f in FRACS:
        k = int(round(f * N_TRAIN))
        s = np.concatenate([te[:k], ppool[:N_TRAIN - k]]).astype(int)
        cache = here / 'cache' / f's{seed}_f{f}'; cache.mkdir(parents=True, exist_ok=True)
        mats, n_found = R4.discover(idx, lab, s, N_TRAIN, cache)
        fx = torch.tensor(np.asarray(TM.pwm_filters(list(mats), width=R3.KW, strands=2, scale=0.1), dtype=np.float32))
        g = torch.Generator().manual_seed(seed)
        rand_fixed = torch.randn(fx.shape, generator=g) * fx.std()
        Xtr, ytr = R3.onehot(idx[s]), torch.tensor(lab[s]); ytr_np = lab[s]
        base = dict(seed=seed, frac=f, n_leaked_in_train=k, motifs_found=n_found)
        def emit(arm, auc_clean, auc_leak, auc_train, extra=None):
            row = dict(**base, arm=arm, auroc_clean=round(auc_clean, 4), auroc_leaked=round(auc_leak, 4),
                       gap=round(auc_leak - auc_clean, 4), auroc_train=round(auc_train, 4), **(extra or {}))
            rows.append(row); print(row, flush=True)
            with open(here / f'contam_{seed}.tsv', 'w') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter='\t'); w.writeheader(); w.writerows(rows)
        arms = {'cnn_free': lambda: R3.CompositeCNN(None), 'cnn_pfm': lambda: R3.CompositeCNN(fx, False),
                'cnn_pfmtrain': lambda: R3.CompositeCNN(fx, True), 'cnn_randfrozen': lambda: R3.CompositeCNN(rand_fixed, False)}
        for arm, build in arms.items():
            torch.manual_seed(seed); m = build()
            v, bep, ran, secs = R3.train(m, Xtr, ytr, Xva, yva, seed)
            emit(arm, R3.auroc(m, Xcl, ycl), R3.auroc(m, Xlk, ylk), R3.auroc(m, Xtr, ytr),
                 dict(best_epoch=bep, val_auroc=round(v, 4)))
        # features-first and k-mer baselines
        S = {n_: motif_scores(fx, X) for n_, X in (('tr', Xtr), ('cl', Xcl), ('lk', Xlk), ('va', Xva))}
        mu, sd = S['tr'].mean(0), S['tr'].std(0) + 1e-6
        lr = LogisticRegression(C=1.0, max_iter=2000).fit((S['tr'] - mu) / sd, ytr_np)
        pr = lambda key: lr.decision_function((S[key] - mu) / sd)
        emit('motif_logreg', roc_auc_score(cl_np, pr('cl')), roc_auc_score(lk_np, pr('lk')), roc_auc_score(ytr_np, pr('tr')),
             dict(val_auroc=round(roc_auc_score(lab[va], pr('va')), 4)))
        for name, kk, dim, C in (('kmer6_logreg', 6, None, 1.0), ('kmer12_logreg', 12, 2 ** 18, 100.0)):
            M = {n_: sparse_kmers(idx[ix], kk, dim) for n_, ix in (('tr', s), ('cl', clean), ('lk', leakset), ('va', va))}
            m_ = LogisticRegression(C=C, max_iter=3000, solver='liblinear').fit(M['tr'], ytr_np)
            emit(name, roc_auc_score(cl_np, m_.decision_function(M['cl'])), roc_auc_score(lk_np, m_.decision_function(M['lk'])),
                 roc_auc_score(ytr_np, m_.decision_function(M['tr'])), dict(val_auroc=round(roc_auc_score(lab[va], m_.decision_function(M['va'])), 4)))

if __name__ == '__main__':
    torch.set_num_threads(1)
    main(int(sys.argv[1]))
