"""Leakage audit of STARRseq_promoter_80bp.seq vs 80bpshuffled.seq under the run3/run4 split.

Questions: (1) exact and reverse-complement duplicates; (2) near-duplicates (shared 16-mers) within
and across classes; (3) whether the shuffled file is row-paired with the signal file; (4) how many
test sequences have a near-duplicate in the training pool under the actual split (perm seed 0).
"""
import sys, os, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
import run3 as R3
D = '/home/claude/jutaipal/autoseed/'
sig, bg = R3.load_seqs(D + 'STARRseq_promoter_80bp.seq'), R3.load_seqs(D + '80bpshuffled.seq')
print('loaded', sig.shape, bg.shape)
idx = np.concatenate([sig, bg]); lab = np.r_[np.ones(len(sig)), np.zeros(len(bg))].astype(int)
N = len(idx)

# (1) exact + reverse-complement duplicates
def key(a): return a.tobytes()
rc = (3 - idx)[:, ::-1]
fw = [key(r) for r in idx]; rv = [key(r) for r in rc]
cnt = collections.Counter(fw)
print('exact duplicate sequences within full set: rows involved =', sum(c for c in cnt.values() if c > 1),
      ' distinct duplicated =', sum(1 for c in cnt.values() if c > 1))
sigset = set(fw[:len(sig)]); bgset = set(fw[len(sig):])
print('signal exact dups within signal:', len(sig) - len(sigset), ' shuffled within shuffled:', len(bg) - len(bgset),
      ' signal==shuffled exact:', len(sigset & bgset))
fwset = set(fw)
print('rows whose reverse complement is another (or same) row:', sum(1 for i, k in enumerate(rv) if k in fwset and k != fw[i]),
      ' palindromic:', sum(1 for i, k in enumerate(rv) if k == fw[i]))

# (3) pairing of shuffled with signal: composition per row index
def mono(a): return np.stack([(a == b).sum(1) for b in range(4)], 1)
def dinuc(a): return np.stack([((a[:, :-1] == x) & (a[:, 1:] == y)).sum(1) for x in range(4) for y in range(4)], 1)
same_mono = (mono(sig) == mono(bg)).all(1).mean()
same_di = (dinuc(sig) == dinuc(bg)).all(1).mean()
rand_pair = np.random.default_rng(1).permutation(len(sig))
print(f'row-paired composition: mono identical {same_mono:.4f}, dinuc identical {same_di:.4f}; '
      f'random re-pairing mono identical {(mono(sig) == mono(bg)[rand_pair]).all(1).mean():.4f}')

# (2) near-duplicates by shared 16-mers (both strands; 2 bits/base -> uint32)
K = 16
def kmers(a):
    out = np.zeros((a.shape[0], a.shape[1] - K + 1), dtype=np.uint64)
    for j in range(K): out = (out << np.uint64(2)) | a[:, j:a.shape[1] - K + 1 + j].astype(np.uint64)
    return out
kf, kr = kmers(idx), kmers(rc)
canon = np.minimum(kf, kr[:, ::-1])                # strand-independent 16-mer per window
rows = np.repeat(np.arange(N), canon.shape[1]); vals = canon.ravel()
o = np.argsort(vals, kind='stable'); vals, rows = vals[o], rows[o]
bounds = np.flatnonzero(np.diff(vals)) + 1
starts = np.r_[0, bounds]; ends = np.r_[bounds, len(vals)]
shared = collections.Counter()
MAXG = 200                                          # skip k-mers in huge groups (repeats)
skipped = 0
for s, e in zip(starts, ends):
    g = e - s
    if g < 2: continue
    if g > MAXG: skipped += 1; continue
    r = np.unique(rows[s:e])
    for a in range(len(r)):
        for b in range(a + 1, len(r)): shared[(int(r[a]), int(r[b]))] += 1
print('k-mer groups skipped as repeats (>%d rows):' % MAXG, skipped)
pairs = {p: c for p, c in shared.items() if c >= 1}
print('row pairs sharing >=1 canonical 16-mer:', len(pairs))
for thr in (1, 5, 20, 40):
    sel = [p for p, c in pairs.items() if c >= thr]
    ss = sum(1 for a, b in sel if a < len(sig) and b < len(sig)); bb = sum(1 for a, b in sel if a >= len(sig) and b >= len(sig))
    print(f'  shared >= {thr:>2} 16-mers (of 65): pairs {len(sel):>7}  signal-signal {ss:>6}  shuffled-shuffled {bb:>6}  cross {len(sel)-ss-bb:>6}')

# (4) under the real split
perm = np.random.default_rng(0).permutation(N)
te, va, pool = perm[:R3.NTEST], perm[R3.NTEST:R3.NTEST + R3.NVAL], perm[R3.NTEST + R3.NVAL:]
role = np.zeros(N, int); role[te] = 1; role[va] = 2; role[pool] = 0     # 0 train-pool, 1 test, 2 val
for thr in (1, 5, 20, 40):
    hit = set()
    for (a, b), c in pairs.items():
        if c < thr: continue
        if role[a] == 1 and role[b] == 0: hit.add(a)
        if role[b] == 1 and role[a] == 0: hit.add(b)
    print(f'test sequences with a train-pool near-duplicate (>= {thr} shared 16-mers): {len(hit)} / {len(te)} = {len(hit)/len(te):.4f}')
np.save('pairs_edges.npy', np.array([(a, b, c) for (a, b), c in pairs.items() if c >= 5], dtype=np.int64))
