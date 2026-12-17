"""MR001: training compute (FLOPs) needed to reach set points, per training size.
Reuses run.py (generator, MiniAG, predict) and lc.py (data pool, bank, metrics) unchanged.

Set points (on the 2000-sequence test set and the intervention panel; used only to measure, never to select):
  S_func: functional_recovered >= 38 of 40 active motifs
  S_mse : iid_excess <= 1.0 (noise variance is 4)

FLOP accounting (multiply and add each count 1; integer k-mer hashing counted the same way):
  CNN training   : n * F_train per epoch (F_train = forward+backward per sequence, measured with
                   torch FlopCounterMode in train mode) + NV * 2 * F_fwd per epoch for validation
                   (run.predict averages both strands). Elementwise ops (BatchNorm, GELU, softmax)
                   and AdamW updates are not counted by FlopCounterMode.
  Feature methods: k-mer hashing of train+val sequences, bank() score/ridge rounds, and the
                   4-alpha ridge selection, counted analytically from the code paths in lc.py.
CNN training loop is run.fit copied line for line, plus per-epoch metric evaluation and an
early stop after 15 epochs without validation improvement (cap: max(60, 30*6000/n) epochs).
"""
import sys, math, csv, copy
from pathlib import Path
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here)); sys.path.insert(0, str(here.parent))
import numpy as np, torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode
from sklearn.linear_model import Ridge
import run as R, lc
torch.set_num_threads(1)

NV, NT, SIZES = lc.NV, lc.NT, lc.SIZES
FUNC_SET, MSE_SET, PATIENCE = 38, 1.0, 15
FEAT_PER_SEQ = (R.L - R.K + 1) * (2 * R.K + 5 * R.K + 1)  # window @ POW, canon loop (K x 5 ops), min

def cnn_flops():
    m = R.MiniAG(); m.train(); x = torch.zeros(128, 4, R.L)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad(): m(x)
    fwd = fc.get_total_flops() / 128
    with FlopCounterMode(display=False) as fc:
        m(x).sum().backward()
    return fwd, fc.get_total_flops() / 128

def ridge_flops(n, k, npred):
    return 2 * n * k * k + 2 * n * k + k ** 3 / 3 + 2 * npred * k  # gram, X'y, cholesky, predictions

def bank_flops(Xfit, budget, recursive):
    n, nnz = Xfit.shape[0], Xfit.nnz; f = nnz; rounds = 4 if recursive else 1; k = 0  # column sums
    for _ in range(rounds):
        f += 2 * nnz + 2 * n + 3 * R.V  # X'(r - mean), scaling
        k += budget // rounds; f += ridge_flops(n, k, n) + n  # ridge fit, predict, residual
    return f

def main(seed):
    F_FWD, F_TRAIN = cnn_flops(); print('flops/seq fwd', F_FWD, 'fwd+bwd', F_TRAIN, flush=True)
    ids, beta, x, X, t, y, a, b, A, B, d = lc.data(seed, max(SIZES))
    va, te = slice(0, NV), slice(NV, NV + NT); xv, xe = R.tensor(x[va]), R.tensor(x[te]); at, bt = R.tensor(a), R.tensor(b)
    rows, epochs = [], []
    def save():
        for name, rs in [(f'compute_{seed}.tsv', rows), (f'cnn_epochs_{seed}.tsv', epochs)]:
            if not rs: continue
            keys = list(dict.fromkeys(k for r in rs for k in r))
            with open(here / name, 'w') as f:
                w = csv.DictWriter(f, fieldnames=keys, delimiter='\t'); w.writeheader(); w.writerows(rs)
    for n in SIZES:
        tr = slice(NV + NT, NV + NT + n); Xtr, ytr = X[tr], y[tr]; nfit = int(.75 * n)
        for name, rec in [('one_pass64', False), ('recursive64', True)]:
            sel = lc.bank(Xtr, ytr, 64, rec, nfit); q = X[:, sel].toarray()
            m = min([Ridge(alpha=l).fit(q[tr], y[tr]) for l in (1, 5, 20, 80)], key=lambda z: np.mean((z.predict(q[va]) - y[va]) ** 2))
            met = lc.metrics(ids, beta, A, B, d, m.predict(A[:, sel].toarray()), m.predict(B[:, sel].toarray()), m.predict(q[te]), t[te])
            fl = FEAT_PER_SEQ * (n + NV) + bank_flops(Xtr[:nfit], 64, rec) + 4 * ridge_flops(n, 64, NV)
            r = dict(seed=seed, n_train=n, method=name, train_flops=fl, infer_flops_per_seq=FEAT_PER_SEQ + 2 * 64, **met,
                     func_set_flops=fl if met['functional_recovered'] >= FUNC_SET else None,
                     mse_set_flops=fl if met['iid_excess'] <= MSE_SET else None)
            rows.append(r); print(r, flush=True)
        # CNN: run.fit body, unchanged, with per-epoch evaluation and early stop
        cap = max(60, math.ceil(30 * 6000 / n)); torch.manual_seed(seed); m = R.MiniAG()
        xt, yt = R.tensor(x[tr]), y[tr]; yv = y[va]
        r_ = np.random.default_rng(seed); yt_ = torch.tensor(yt, dtype=torch.float32); opt = torch.optim.AdamW(m.parameters(), lr=.002, weight_decay=.001); best = (1e30, None, 0)
        cum = 0.; func_at = mse_at = None; since = 0
        for e in range(cap):
            m.train()
            for i in np.array_split(r_.permutation(len(xt)), math.ceil(len(xt) / 128)):
                z = xt[i]; z = z.flip((1, 2)) if r_.random() < .5 else z; opt.zero_grad(); loss = F.mse_loss(m(z), yt_[i]); loss.backward(); opt.step()
            vloss = float(np.mean((R.predict(m, xv) - yv) ** 2))
            if vloss < best[0]: best = (vloss, copy.deepcopy(m), e + 1); since = 0
            else: since += 1
            cum += n * F_TRAIN + NV * 2 * F_FWD
            met = lc.metrics(ids, beta, A, B, d, R.predict(m, at), R.predict(m, bt), R.predict(m, xe), t[te])
            if func_at is None and met['functional_recovered'] >= FUNC_SET: func_at = cum
            if mse_at is None and met['iid_excess'] <= MSE_SET: mse_at = cum
            epochs.append(dict(seed=seed, n_train=n, epoch=e + 1, cum_train_flops=cum, val_mse=vloss, **met)); print(epochs[-1], flush=True)
            if since >= PATIENCE: break
        bm = best[1]; met = lc.metrics(ids, beta, A, B, d, R.predict(bm, at), R.predict(bm, bt), R.predict(bm, xe), t[te])
        r = dict(seed=seed, n_train=n, method='mini_ag', train_flops=cum, infer_flops_per_seq=2 * F_FWD, **met,
                 func_set_flops=func_at, mse_set_flops=mse_at, best_epoch=best[2], epochs_run=e + 1, epoch_cap=cap)
        rows.append(r); print(r, flush=True); save()

if __name__ == '__main__':
    main(int(sys.argv[1]))
