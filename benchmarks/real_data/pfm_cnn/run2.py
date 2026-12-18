"""PFM-based classifier vs plain CNN, with motifs from motifscan (tss_motif).

Changes from the user's notebook comparison:
  - motifs come from tss_motif.autoseed on this dataset (42 de novo motifs) instead of the 8 PFM
    files; the notebook's 8 seeds are also run as a separate arm via tss_motif.build_motifs, so the
    two dictionary sizes can be compared. autoseed replaces the four C binaries the notebook needs.
  - one seeded three-way split (test 10000, val 10000, train pool the rest), identical for every arm
    and size; the notebook used an unseeded random_split, different from the CNN notebook's split
  - AUROC reported and early stopping on validation AUROC (the notebook logged accuracy at 0.5 and
    stopped on validation loss)
  - batch 256, and the learning rate chosen per arm from {1e-3, 1e-2} by validation AUROC at
    n=8000, because at batch 2048 / lr 1e-3 the notebook needed 158 epochs to converge
  - training size swept, since the full 101k comparison is the data-rich regime where the MR001
    learning curve predicts the end-to-end network should win

Arms: pfm_fixed42 / pfm_both42 (42 autoseed motifs, without and with 11 free filters),
pfm_fixed8 (the notebook's 8 seeds), pfm_free (free filters only), seqcnn.
"""
import sys, os, json, time, copy, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch, torch.nn as nn, glob
from pathlib import Path
from sklearn.metrics import roc_auc_score
import models as M

here = Path(__file__).resolve().parent; DATA = Path(os.environ.get('AUTOSEED_DATA', '.'))
SIZES = [2000, 8000, 32000]
NTEST = NVAL = 10000
BATCH, MAX_EPOCHS, PATIENCE, LAMBDA = 256, 50, 8, 0.01
PROBE_N, PROBE_LRS = 8000, [1e-3, 1e-2]
FREE_GROUPS = [{"n": 8, "width": 20}, {"n": 2, "width": 10}]
GAPPED = [{"n": 1, "width1": 4, "width2": 4, "gap": 6}]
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

def pfm_tensor(paths):
    mats = [np.loadtxt(p) for p in paths]
    mats = [np.clip(m, 0, None) + 1e-3 for m in mats]
    Lm = max(m.shape[1] for m in mats)
    out = []
    for m in mats:                                   # centre, pad with background
        p = m / m.sum(0); pad = Lm - p.shape[1]; l = pad // 2
        out.append(np.concatenate([np.full((4, l), .25), p, np.full((4, pad - l), .25)], 1))
    return torch.tensor(np.stack(out).astype(np.float32)), Lm

def auroc(model, X, y, bs=4096):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X), bs): out.append(model(X[i:i + bs]))
    return roc_auc_score(y.numpy(), torch.cat(out).numpy())

def train(model, Xtr, ytr, Xva, yva, seed, use_overlap, lr, max_epochs=MAX_EPOCHS):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    bce = nn.BCEWithLogitsLoss(); best = (-1.0, None, 0); wait = 0; t0 = time.time()
    for epoch in range(max_epochs):
        model.train()
        for i in np.array_split(rng.permutation(len(Xtr)), max(1, len(Xtr) // BATCH)):
            opt.zero_grad()
            if use_overlap:
                logits, af, afree = model(Xtr[i], return_activations=True)
                loss = bce(logits, ytr[i]) + LAMBDA * M.activation_overlap_penalty(af, afree)
            else:
                loss = bce(model(Xtr[i]), ytr[i])
            loss.backward(); opt.step()
            with torch.no_grad():
                if getattr(model, 'free_filters', None) is not None and model.free_mask is not None:
                    model.free_filters.data.mul_(model.free_mask)
        va = auroc(model, Xva, yva)
        if va > best[0]: best = (va, copy.deepcopy(model.state_dict()), epoch + 1); wait = 0
        else:
            wait += 1
            if wait >= PATIENCE: break
    model.load_state_dict(best[1])
    return best[0], best[2], epoch + 1, time.time() - t0

def main(seed):
    P42, L42 = pfm_tensor(sorted(glob.glob(str(here / 'pfm_autoseed' / '*.pfm'))))
    P8, L8 = pfm_tensor(sorted(glob.glob(str(here / 'pfm_motifscan' / '*.pfm'))))
    print(f'autoseed motifs {tuple(P42.shape)}, notebook seeds {tuple(P8.shape)}', flush=True)
    sig, bg = load_seqs(DATA / 'STARRseq_promoter_80bp.seq'), load_seqs(DATA / '80bpshuffled.seq')
    idx = np.concatenate([sig, bg]); lab = np.r_[np.ones(len(sig)), np.zeros(len(bg))].astype(np.float32)
    perm = np.random.default_rng(0).permutation(len(lab))
    te, va, pool = perm[:NTEST], perm[NTEST:NTEST + NVAL], perm[NTEST + NVAL:]
    Xte, yte = onehot(idx[te]), torch.tensor(lab[te]); Xva, yva = onehot(idx[va]), torch.tensor(lab[va])
    print(f'test {len(te)} (pos {yte.mean():.3f})  val {len(va)}  train pool {len(pool)}', flush=True)

    def arms_for(rng_seed):
        rng = np.random.default_rng(rng_seed)
        fi42, fm42, nf = M.make_free_filters(FREE_GROUPS, GAPPED, L42, rng)
        fiF, fmF, _ = M.make_free_filters(FREE_GROUPS, GAPPED, L42, np.random.default_rng(rng_seed))
        return {
            'pfm_fixed42': (lambda: M.MotifConvClassifier(P42, 0, use_floor=True), False),
            'pfm_fixed8':  (lambda: M.MotifConvClassifier(P8, 0, use_floor=True), False),
            'pfm_free':    (lambda: M.MotifConvClassifier(P42, nf, free_init_pwms=fiF, free_mask=fmF,
                                                         use_floor=True, use_only_free_for_loss=True), False),
            'pfm_both42':  (lambda: M.MotifConvClassifier(P42, nf, free_init_pwms=fi42, free_mask=fm42,
                                                         use_floor=True), True),
            'seqcnn':      (lambda: M.SeqCNN(), False),
        }

    # ---- learning-rate probe at PROBE_N, chosen by validation AUROC ----
    sub = pool[:PROBE_N]; Xp, yp = onehot(idx[sub]), torch.tensor(lab[sub]); chosen = {}
    for arm, (build, ov) in arms_for(seed).items():
        scores = {}
        for lr in PROBE_LRS:
            torch.manual_seed(seed); mdl = build()
            v, _, _, _ = train(mdl, Xp, yp, Xva, yva, seed, ov, lr, max_epochs=30)
            scores[lr] = round(v, 4)
        chosen[arm] = max(scores, key=scores.get)
        print(f'probe {arm}: {scores} -> lr {chosen[arm]}', flush=True)
    json.dump(chosen, open(here / f'lr_choice_{seed}.json', 'w'))

    rows = []
    for n in SIZES:
        s = pool if n is None else pool[:n]
        Xtr, ytr = onehot(idx[s]), torch.tensor(lab[s])
        for arm, (build, ov) in arms_for(seed).items():
            torch.manual_seed(seed); mdl = build()
            v, bep, ran, secs = train(mdl, Xtr, ytr, Xva, yva, seed, ov, chosen[arm])
            row = dict(seed=seed, n_train=len(s), arm=arm, lr=chosen[arm],
                       params=sum(p.numel() for p in mdl.parameters() if p.requires_grad),
                       val_auroc=round(v, 4), test_auroc=round(auroc(mdl, Xte, yte), 4),
                       train_auroc=round(auroc(mdl, Xtr[:10000], ytr[:10000]), 4),
                       best_epoch=bep, epochs_run=ran, seconds=round(secs, 1))
            rows.append(row); print(row, flush=True)
            with open(here / f'lc2_{seed}.tsv', 'w') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t'); w.writeheader(); w.writerows(rows)

if __name__ == '__main__':
    main(int(sys.argv[1]))
