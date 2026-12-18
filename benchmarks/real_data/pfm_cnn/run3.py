"""Fair test: does supplying discovered motifs help a network that is otherwise identical?

Every arm is the same network - conv1(4 -> 128, w15) / pool4 / conv2(128 -> 64, w7) / pool4 /
fc(320 -> 64) / fc(64 -> 1) - trained with the same optimiser, split, seeds and early stopping.
The arms differ only in what the 128 first-layer channels contain:

  cnn_free        128 trainable channels, randomly initialised        (= the clutter notebook's CNN,
                                                                        widened to 128)
  cnn_pfm         84 frozen channels = 42 autoseed motifs as log-odds, both strands,
                  + 44 trainable channels
  cnn_pfmtrain    the same 84 channels, initialised from the motifs but trainable, + 44 trainable
  cnn_randfrozen  84 FROZEN random channels (matched in scale to the motif filters) + 44 trainable

cnn_randfrozen is the control that separates "the motifs carry information" from "frozen extra
channels change the optimisation". Total first-layer width, depth, head, parameter budget of the
trainable part and compute are matched across arms; the earlier MotifConvClassifier comparison
confounded fixed-vs-free filters with a shallow linear readout against a two-layer network.

Motif filters come from tss_motif.pwm_filters (centre-padded log-odds, reverse complements
appended), scale 0.1.
"""
import sys, os, csv, time, copy, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from sklearn.metrics import roc_auc_score
import tss_motif as TM

here = Path(__file__).resolve().parent; DATA = Path(os.environ.get('AUTOSEED_DATA', '.'))
SIZES = [2000, 8000, 32000]
NTEST = NVAL = 10000
BATCH, LR, MAX_EPOCHS, PATIENCE, W1, KW = 256, 1e-3, 50, 8, 128, 15
B2I = {c: i for i, c in enumerate("ACGT")}

def load_seqs(path, L=80):
    out = []
    for line in open(path):
        s = line.strip().upper()
        if len(s) == L and not set(s) - set("ACGT"): out.append([B2I[c] for c in s])
    return np.array(out, dtype=np.int8)

def onehot(idx):
    X = np.zeros((len(idx), 4, idx.shape[1]), dtype=np.float32); r = np.arange(idx.shape[1])
    for n in range(len(idx)): X[n, idx[n], r] = 1.0
    return torch.from_numpy(X)

def motif_filters():
    mats = [np.clip(np.loadtxt(p), 0, None) + 1e-3 for p in sorted(glob.glob(str(here / 'pfm_autoseed' / '*.pfm')))]
    f = TM.pwm_filters(mats, width=KW, strands=2, scale=0.1)
    return torch.tensor(np.asarray(f, dtype=np.float32))

class CompositeCNN(nn.Module):
    """SeqCNN with the first layer split into a fixed block and a trainable block."""
    def __init__(self, fixed=None, fixed_trainable=False, width=W1, L=80):
        super().__init__()
        nfix = 0 if fixed is None else fixed.shape[0]
        self.nfix = nfix
        if nfix:
            if fixed_trainable: self.fixed = nn.Parameter(fixed.clone())
            else: self.register_buffer('fixed', fixed.clone())
        nfree = width - nfix
        free = torch.empty(nfree, 4, KW)
        nn.init.kaiming_uniform_(free, a=5 ** .5)
        self.free = nn.Parameter(free)
        self.b1 = nn.Parameter(torch.zeros(width))
        self.conv2 = nn.Conv1d(width, 64, 7, padding=3)
        self.fc1 = nn.Linear(64 * (L // 16), 64); self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        w = self.free if self.nfix == 0 else torch.cat([self.fixed, self.free], 0)
        x = F.max_pool1d(F.relu(F.conv1d(x, w, self.b1, padding=KW // 2)), 4)
        x = F.max_pool1d(F.relu(self.conv2(x)), 4)
        return self.fc2(F.relu(self.fc1(x.flatten(1)))).squeeze(1)

def auroc(model, X, y, bs=4096):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs): out.append(model(X[i:i + bs]))
    return roc_auc_score(y.numpy(), torch.cat(out).numpy())

def train(model, Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    bce = nn.BCEWithLogitsLoss(); best = (-1., None, 0); wait = 0; t0 = time.time()
    for epoch in range(MAX_EPOCHS):
        model.train()
        for i in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // BATCH)):
            opt.zero_grad(); bce(model(Xtr[i]), ytr[i]).backward(); opt.step()
        v = auroc(model, Xva, yva)
        if v > best[0]: best = (v, copy.deepcopy(model.state_dict()), epoch + 1); wait = 0
        else:
            wait += 1
            if wait >= PATIENCE: break
    model.load_state_dict(best[1]); return best[0], best[2], epoch + 1, time.time() - t0

def main(seed):
    fx = motif_filters(); print('motif filters', tuple(fx.shape), 'std %.3f' % fx.std(), flush=True)
    sig, bg = load_seqs(DATA / 'STARRseq_promoter_80bp.seq'), load_seqs(DATA / '80bpshuffled.seq')
    idx = np.concatenate([sig, bg]); lab = np.r_[np.ones(len(sig)), np.zeros(len(bg))].astype(np.float32)
    perm = np.random.default_rng(0).permutation(len(lab))          # same split as run2.py
    te, va, pool = perm[:NTEST], perm[NTEST:NTEST + NVAL], perm[NTEST + NVAL:]
    Xte, yte = onehot(idx[te]), torch.tensor(lab[te]); Xva, yva = onehot(idx[va]), torch.tensor(lab[va])
    g = torch.Generator().manual_seed(seed)
    rand_fixed = torch.randn(fx.shape, generator=g) * fx.std()     # scale-matched frozen control
    arms = {'cnn_free':       lambda: CompositeCNN(None),
            'cnn_pfm':        lambda: CompositeCNN(fx, False),
            'cnn_pfmtrain':   lambda: CompositeCNN(fx, True),
            'cnn_randfrozen': lambda: CompositeCNN(rand_fixed, False)}
    rows = []
    for n in SIZES:
        s = pool[:n]; Xtr, ytr = onehot(idx[s]), torch.tensor(lab[s])
        for arm, build in arms.items():
            torch.manual_seed(seed); m = build()
            v, bep, ran, secs = train(m, Xtr, ytr, Xva, yva, seed)
            row = dict(seed=seed, n_train=n, arm=arm,
                       trainable=sum(p.numel() for p in m.parameters() if p.requires_grad),
                       val_auroc=round(v, 4), test_auroc=round(auroc(m, Xte, yte), 4),
                       train_auroc=round(auroc(m, Xtr[:10000], ytr[:10000]), 4),
                       best_epoch=bep, epochs_run=ran, seconds=round(secs, 1))
            rows.append(row); print(row, flush=True)
            with open(here / f'lc3_{seed}.tsv', 'w') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t'); w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    main(int(sys.argv[1]))
