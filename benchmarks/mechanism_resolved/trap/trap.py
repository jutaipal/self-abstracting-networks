"""MR-TRAP: a staircase benchmark that is a conditional screening challenge.

Motivation. MR001's difficulty is signal strength: rare motifs carry little variance, so the
gap closes with more data (see mini_ag/learning_curve). A trap for holistic learning must instead
be hard for structural reasons, so that more data does not rescue it, while staying solvable in
principle. This generator supplies that.

Structure (independent insertion indicators in v2. Each gated child has zero marginal covariance with the target in population. Incidental word matches need not obey this):

  level 0   R          main effect beta_R                      marginally visible
  level 1   A_1..A_4   gamma_j * A_j * (2R - 1)                zero marginal; full strength inside R=1
  level 2   B_1..B_4   delta_k * B_k * (2(R XOR A_1) - 1)      zero marginal, and still zero inside
                                                               R=1 alone; full strength inside R=1,A_1=0
  control   C_1..C_4   ordinary main effects, p=0.15           ordinary screenable motifs
  null      Z_1..Z_4   no effect                               false-positive control

Each level is invisible to marginal screening until the level above it is used as a CONDITION.
Residualising on the parent does not help: the gated term keeps its +/- symmetry, so the child's
marginal correlation with the residual stays zero. Splitting the data on the parent reveals the
child at full effect size. That makes MR-TRAP a discriminator between two things the repo
currently conflates: recursive discovery on residuals, and abstraction that revises the context
it searches in.

For gradient descent the task is a staircase of leap-1 steps, so it is learnable in principle,
not an impossible target.
"""
import sys, csv, json
from pathlib import Path
here = Path(__file__).resolve().parent
import numpy as np
import observed as R
from sklearn.linear_model import Ridge

NA = NB = NC = NZ = 4
P_GATE, P_CTRL, SIGMA = .5, .15, 2.

def design(seed):
    r = np.random.default_rng(seed)
    ids = np.sort(np.unique(R.canon(np.arange(R.V))))
    ids = r.choice(ids, 1 + NA + NB + NC + NZ, replace=False)
    motifs = (ids[:, None] // R.POW) % 4
    eff = r.choice([-1., 1.], len(ids)) * r.uniform(2.5, 3.5, len(ids))
    eff[-NZ:] = 0.
    prob = np.r_[P_GATE, [P_GATE] * NA, [P_GATE] * NB, [P_CTRL] * NC, [P_CTRL] * NZ]
    return r, ids, motifs, eff, prob

def generate(r, n, motifs, prob):
    """One available 8 bp slot per potential hit. Random placement and strand."""
    slots = len(motifs)
    assert R.K == 7
    x = r.integers(0, 4, (n, 8 * slots), dtype=np.int16); present = np.zeros((n, len(motifs)), np.int8)
    for i in range(n):
        hits = np.flatnonzero(r.random(len(motifs)) < prob)
        for j, s in zip(r.permutation(hits), r.permutation(slots)):
            m = motifs[j]; m = m if r.random() < .5 else 3 - m[::-1]
            p = s * 8 + int(r.integers(0, 2)); x[i, p:p + R.K] = m; present[i, j] = 1
    return x, present

def target(present, eff):
    """y = beta_R*R + sum gamma_j A_j (2R-1) + sum delta_k B_k (2(R xor A_1)-1) + controls."""
    Rv = present[:, 0].astype(float); A = present[:, 1:1 + NA].astype(float)
    B = present[:, 1 + NA:1 + NA + NB].astype(float); C = present[:, 1 + NA + NB:1 + NA + NB + NC].astype(float)
    g1 = 2 * Rv - 1; g2 = 2 * np.logical_xor(Rv > .5, A[:, 0] > .5).astype(float) - 1
    t = eff[0] * Rv + (A * eff[1:1 + NA]).sum(1) * g1 + (B * eff[1 + NA:1 + NA + NB]).sum(1) * g2 + (C * eff[1 + NA + NB:1 + NA + NB + NC]).sum(1)
    return t

def screen(X, y, ids, mask):
    """Marginal screening score used by run.bank, restricted to the sequences in `mask`."""
    Xm = X[mask]; ym = y[mask]; c = np.asarray(Xm.sum(0)).ravel()
    den = np.sqrt(np.maximum(c * (1 - c / max(len(ym), 1)), 1))
    s = np.abs(Xm.T @ (ym - ym.mean())) / den; s[c < 4] = 0
    rank = (-s).argsort().argsort()  # 0 = top-scoring k-mer of all 8192 canonical 7-mers
    return s[ids], rank[ids]

def main(seed, n=24000):
    r, ids, motifs, eff, prob = design(seed)
    x, present = generate(r, n, motifs, prob)
    truth = target(present, eff); y = truth + r.normal(0, SIGMA, n); X = R.matrix(x)
    names = ['R'] + [f'A{j+1}' for j in range(NA)] + [f'B{k+1}' for k in range(NB)] + [f'C{i+1}' for i in range(NC)] + [f'Z{i+1}' for i in range(NZ)]
    Rv, A1 = present[:, 0] > .5, present[:, 1] > .5
    # residual after fitting the marginally visible root, as run.bank would
    q = X[:, ids[:1]].toarray(); resid = y - Ridge(alpha=5).fit(q, y).predict(q)
    views = [('marginal', y, np.ones(n, bool)), ('residual on R', resid, np.ones(n, bool)),
             ('condition R=1', y, Rv), ('condition R=1,A1=0', y, Rv & ~A1)]
    rows = []
    for vname, tgt, mask in views:
        s, rank = screen(X, tgt, ids, mask)
        for j, nm in enumerate(names):
            rows.append(dict(seed=seed, n=n, view=vname, motif=nm, effect=round(float(eff[j]), 2),
                             n_seqs=int(mask.sum()), score=round(float(s[j]), 2), rank_of_8192=int(rank[j])))
    with open(here / f'v2_screening_{seed}.tsv', 'w') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n'); w.writeheader(); w.writerows(rows)
    for vname, _, mask in views:
        sel = [d for d in rows if d['view'] == vname]
        top = lambda g: ' '.join(f"{d['motif']}:{d['rank_of_8192']}" for d in sel if d['motif'][0] in g)
        print(f"{vname:22s} n={int(mask.sum()):6d}  ranks  {top('R')}  |  {top('A')}  |  {top('B')}  |  {top('C')}  |  {top('Z')}", flush=True)
    json.dump(dict(seed=seed, n=n, signal_var=float(truth.var()), noise_var=SIGMA ** 2,
                   effects={nm: round(float(e), 2) for nm, e in zip(names, eff)}), open(here / f'v2_design_{seed}.json', 'w'), indent=1)
    print('signal var %.2f  noise var %.2f' % (truth.var(), SIGMA ** 2))

if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 24000)
