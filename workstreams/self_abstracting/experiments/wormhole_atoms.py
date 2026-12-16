"""Self-abstraction as description-length-greedy selection of rank-one tensor atoms.

Task: a table (a, b) -> c on Z_p, of which a fraction of pairs is observed
(split as in grokking_wake_sleep: fixed 25% test and 15% validation pairs).
Model: logits(a, b, c) = bias_c + sum_k w_k phi_k(a, b, c). Every phi_k is a
rank-one tensor f(a) g(b) h(c) whose factors live in one alphabet:
  bool   {0, 1}: sets, so the atom is a combinatorial rectangle; single pairs,
         rows {a = i} and columns {b = j} are the memoriser's Hasse lattice.
  phase  U(1): phi = Re(f(a) g(b) conj(h(c))); a character of Z_p such as
         exp(2 pi i k (a + b - c) / p) is one atom, and so is a relabelled
         character (multiplication through the discrete logarithm).
  real   R: unit-vector factors, generic tensor structure.
An atom enters only if it pays for itself: the training cross-entropy it saves
(nats, its weight fitted by Newton's method) must exceed its description length
(nats). The model size therefore needs no validation set:
  weight        0.5 ln n
  bool factor   ln(p + 1) + ln C(p, size)
  phase factor  ln 4 if it equals an earlier factor of the atom or its conjugate
                up to a global phase (pointer), else 2 ln p if it is a character
                of Z_p up to a global phase, else p ln p (phases to p levels);
                matched factors are snapped to the exact pointer or character
  real factor   0.5 p ln n
Sleep (pricing): projected power iteration on the residual tensor (one-hot
labels minus softmax over the training pairs) proposes atoms; every block update
is the exact maximiser for its alphabet (best top-k set / unit phase / unit
vector). Bool candidates also include the worst-fitted training pairs and every
row or column with >= SUPPORT examples sharing a label.
Wake: all weights and the class bias are refitted by logistic regression.
Forgetting: while some atom's removal costs less than its description length,
the worst such atom is dropped and the rest refitted. Growth stops when no
candidate pays for itself.
Variants: compete (all alphabets in one pool from the start), reform (each
alphabet grows alone to its stop; the union is then refitted, pruned and grown
with all alphabets) and the single alphabets bool, phase, real.
Run: OPENBLAS_NUM_THREADS=1 python experiments/wormhole_atoms.py --jobs 2
"""
import argparse, csv, time
from math import lgamma, log
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from grokking_wake_sleep import split
from grokking_memoriser import conditions

OPS = {'add': lambda a, b, p: (a + b) % p, 'sub': lambda a, b, p: (a - b) % p,
       'mul': lambda a, b, p: (a * b) % p, 'sq': lambda a, b, p: (a * a + b * b) % p,
       'quad': lambda a, b, p: (a * a + a * b + b * b) % p}
TASKS = ('add', 'sub', 'mul', 'add_exc', 'sq', 'quad', 'rand')
KINDS = ('bool', 'phase', 'real')
RESTARTS, ITERS, KMAX, SUPPORT, SNAP, L2, NPAIRS = 4, 25, 16, 3, .9, 1e-4, 4
TIED_RESTARTS, TIED_ITERS, SHIFT = 6, 100, 1.


def task_data(p, seed, frac, task):
    _, S = split(p, seed, frac)
    if task == 'add_exc':                       # two rows with a constant label, all splits
        S = conditions(p, seed, 'exception', S)[0]
    elif task == 'rand':
        T = np.random.default_rng(seed + 3000).integers(0, p, (p, p))
        S = {k: (a, b, T[a, b]) for k, (a, b, _) in S.items()}
    else:
        S = {k: (a, b, OPS[task](a, b, p)) for k, (a, b, _) in S.items()}
    return S


def feature(atom, a, b):
    kind, f, g, h = atom[:4]
    if kind == 'phase': return np.real((f[a] * g[b])[:, None] * np.conj(h)[None, :])
    return (f[a] * g[b])[:, None] * h[None, :]


def lnC(p, k): return lgamma(p + 1) - lgamma(k + 1) - lgamma(p - k + 1)


def prepare(atom, p, n):
    """Snap phase factors to pointers or characters; return (atom, description length, tag)."""
    kind = atom[0]; cost = .5 * log(n)
    if kind == 'bool':
        return atom, cost + sum(log(p + 1) + lnC(p, int(x.sum())) for x in atom[1:4]), 'set'
    if kind == 'real':
        return atom, cost + 1.5 * p * log(n), 'real'
    out, tags = [], []
    for x in atom[1:4]:
        snapped = None
        for y in out:
            for yy in (y, np.conj(y)):
                z = np.vdot(yy, x) / p                       # |z| = 1 iff x = e^{i t} yy
                if abs(z) >= SNAP: snapped = yy * (z / abs(z)); break
            if snapped is not None: break
        if snapped is not None:
            out.append(snapped); cost += log(4); tags.append('ptr'); continue
        F = np.fft.fft(x); q = int(np.argmax(np.abs(F)))
        if abs(F[q]) >= SNAP * p:                            # x = e^{i t} exp(2 pi i q j / p)
            out.append(np.exp(1j * np.angle(F[q])) * np.exp(2j * np.pi * q * np.arange(p) / p))
            cost += 2 * log(p); tags.append('char')
        else:
            out.append(x); cost += p * log(p); tags.append('free')
    return ('phase', *out), cost, '+'.join(tags)


def bincount(idx, w, p):
    if np.iscomplexobj(w): return np.bincount(idx, w.real, p) + 1j * np.bincount(idx, w.imag, p)
    return np.bincount(idx, w, p)


def best_set(X):
    """Indicator of the non-empty set F maximising sum_{x in F} X_x / sqrt(|F|)."""
    order = np.argsort(-X); v = np.cumsum(X[order]) / np.sqrt(np.arange(1, len(X) + 1))
    f = np.zeros(len(X)); f[order[:int(np.argmax(v)) + 1]] = 1; return f


def block(kind, X, conj):
    """Exact maximiser of Re sum_x u_x X_x (conj=True) or Re sum_x conj(u_x) X_x over the alphabet."""
    if kind == 'phase':
        m = np.maximum(np.abs(X), 1e-300); u = X / m
        return np.where(np.abs(X) > 1e-12, np.conj(u) if conj else u, 1. + 0j)
    if kind == 'real': return X / max(np.linalg.norm(X), 1e-300)
    return best_set(X)


def raw_score(atom, G, a, b):
    """Re sum_i sum_c G[i, c] phi(a_i, b_i, c): first-order gain of the atom."""
    return float(np.sum(G * feature(atom, a, b)))


def block_score(atom, G, a, b):
    """The quantity each block update maximises: raw score, divided by sqrt(set sizes) for bool."""
    s = raw_score(atom, G, a, b)
    return s / np.sqrt(np.prod([x.sum() for x in atom[1:4]])) if atom[0] == 'bool' else s


TIES = (('same', 'same'), ('conj', 'same'), ('same', None), ('conj', None))   # (g from f, h from f)


def price_tied(G, a, b, p, rng, tie, iters=TIED_ITERS):
    """Phase power iteration with factors shared between roles: g = f or conj(f), and h = f
    or free. A shared factor collects the linear coefficients of all its roles and is set to
    their phase (shifted by the current factor, as in shifted higher-order power methods)."""
    f = np.exp(2j * np.pi * rng.random(p)); h = np.exp(2j * np.pi * rng.random(p))
    for _ in range(iters):
        g = f if tie[0] == 'same' else np.conj(f)
        if tie[1] == 'same': h = f
        t = G @ np.conj(h)                                    # per-example coefficient
        A = bincount(a, g[b] * t, p)                          # role a: Re sum f_x A_x
        B = bincount(b, f[a] * t, p)                          # role b: Re sum g_x B_x
        Y = G.T @ (f[a] * g[b])                               # role c: Re sum conj(h_c) Y_c
        X = A + (B if tie[0] == 'same' else np.conj(B))
        if tie[1] == 'same': X = X + np.conj(Y)
        f = block('phase', X + SHIFT * np.abs(X).mean() * np.conj(f), True)
        if tie[1] is None:                                    # free h: exact update
            g = f if tie[0] == 'same' else np.conj(f)
            h = block('phase', G.T @ (f[a] * g[b]), False)
    g = f if tie[0] == 'same' else np.conj(f)
    return ('phase', f, g, f if tie[1] == 'same' else h)


def price(kind, G, a, b, p, rng, track=None):
    """Projected power iteration from RESTARTS random starts; returns the final atoms.
    For phase atoms, TIED_RESTARTS tied starts per pattern in TIES are added."""
    out = [price_tied(G, a, b, p, rng, tie) for tie in TIES for _ in range(TIED_RESTARTS)] if kind == 'phase' and track is None else []
    for _ in range(RESTARTS):
        if kind == 'phase': f, g, h = np.exp(2j * np.pi * rng.random((3, p)))
        elif kind == 'real': f, g, h = (v / np.linalg.norm(v) for v in rng.normal(size=(3, p)))
        else: f, g, h = (np.maximum(rng.random(p) < .5, np.arange(p) == rng.integers(p)).astype(float) for _ in range(3))
        for _ in range(ITERS):
            s = G @ (np.conj(h) if kind == 'phase' else h)
            f = block(kind, bincount(a, g[b] * s, p), True)
            if track is not None: track.append(block_score((kind, f, g, h), G, a, b))
            s = G @ (np.conj(h) if kind == 'phase' else h)
            g = block(kind, bincount(b, f[a] * s, p), True)
            if track is not None: track.append(block_score((kind, f, g, h), G, a, b))
            h = block(kind, G.T @ (f[a] * g[b]), False)
            if track is not None: track.append(block_score((kind, f, g, h), G, a, b))
        out.append((kind, f, g, h))
    return out


def hasse(G, P, a, b, y, p):
    """Bool candidates: supported rows/columns (best label) and the worst-fitted pairs."""
    n = len(y); Y = np.zeros((n, p)); Y[np.arange(n), y] = 1; one = np.ones(p); out = []
    for idx, row in ((a, True), (b, False)):
        O = np.zeros((n, p)); O[np.arange(n), idx] = 1
        sup = O.T @ Y                                        # label counts per (set, class)
        for s, c in zip(*np.nonzero(sup >= SUPPORT)):
            e, ec = np.eye(p)[s], np.eye(p)[c]
            out.append(('bool', e, one, ec) if row else ('bool', one, e, ec))
    loss = -np.log(np.maximum(P[np.arange(n), y], 1e-300))
    for i in np.argsort(-loss)[:NPAIRS]:
        out.append(('bool', np.eye(p)[a[i]], np.eye(p)[b[i]], np.eye(p)[y[i]]))
    return out


def ce_sum(L, y):
    Z = L - L.max(1, keepdims=True)
    return float((np.log(np.exp(Z).sum(1)) - Z[np.arange(len(y)), y]).sum())


def softmax(L):
    Z = np.exp(L - L.max(1, keepdims=True)); return Z / Z.sum(1, keepdims=True)


def fit_weight(L, phi, y):
    """Newton's method on the scalar weight of one new atom; returns (weight, nats saved)."""
    n = len(y); w = 0.; base = cur = ce_sum(L, y)
    for _ in range(40):
        P = softmax(L + w * phi); m1 = (P * phi).sum(1)
        grad = (phi[np.arange(n), y] - m1).sum(); hess = ((P * phi ** 2).sum(1) - m1 ** 2).sum()
        if hess <= 1e-12: break
        step, t = grad / hess, 1.
        while t > 1e-6:
            new = ce_sum(L + (w + t * step) * phi, y)
            if new <= cur: break
            t /= 2
        if t <= 1e-6: break
        w += t * step; done = cur - new < 1e-10; cur = new
        if done: break
    return w, base - cur


def refit(Phis, y, p, x0=None):
    """Logistic regression of all atom weights and the class bias (tiny L2 on scaled weights)."""
    n, K = len(y), len(Phis)
    F = np.stack(Phis) if K else np.zeros((0, n, p)); rms = np.sqrt((F ** 2).mean((1, 2))) + 1e-12
    Fn = F / rms[:, None, None]; Y = np.zeros((n, p)); Y[np.arange(n), y] = 1
    def fg(x):
        w, bias = x[:K], x[K:]
        L = np.tensordot(w, Fn, 1) + bias if K else np.tile(bias, (n, 1))
        P = softmax(L)
        loss = ce_sum(L, y) + .5 * L2 * n * float(w @ w)
        D = P - Y
        return loss, np.concatenate([np.tensordot(Fn, D, axes=([1, 2], [0, 1])) + L2 * n * w, D.sum(0)])
    if x0 is None: x0 = np.zeros(K + p)
    else: x0 = np.concatenate([x0[0] * rms, x0[1]])
    res = minimize(fg, x0, jac=True, method='L-BFGS-B', options={'maxiter': 500})
    return res.x[:K] / rms, res.x[K:]


def logits(atoms, w, bias, a, b):
    L = np.tile(bias, (len(a), 1))
    for at, wk in zip(atoms, w): L += wk * feature(at, a, b)
    return L


class Model:
    def __init__(self, S, p):
        self.S, self.p = S, p; self.a, self.b, self.y = S['train']; self.n = len(self.y)
        self.atoms, self.costs, self.tags, self.Phis = [], [], [], []
        self.w, self.bias = np.zeros(0), np.zeros(p); self.inserted = self.forgotten = 0

    def add(self, atom, cost, tag, phi=None):
        self.atoms.append(atom); self.costs.append(cost); self.tags.append(tag)
        self.Phis.append(feature(atom, self.a, self.b) if phi is None else phi)
        self.w = np.append(self.w, 0.); self.inserted += 1

    def fit(self):
        self.w, self.bias = refit(self.Phis, self.y, self.p, (self.w, self.bias))
        while self.atoms:                                   # forgetting
            L = self.train_logits(); base = ce_sum(L, self.y)
            net = [ce_sum(L - wk * Ph, self.y) - base - c for wk, Ph, c in zip(self.w, self.Phis, self.costs)]
            k = int(np.argmin(net))
            if net[k] >= 0: break
            for lst in (self.atoms, self.costs, self.tags, self.Phis): del lst[k]
            self.w = np.delete(self.w, k); self.forgotten += 1
            self.w, self.bias = refit(self.Phis, self.y, self.p, (self.w, self.bias))

    def train_logits(self):
        L = np.tile(self.bias, (self.n, 1))
        for wk, Ph in zip(self.w, self.Phis): L += wk * Ph
        return L

    def grow(self, kinds, use_hasse, rng):
        self.fit()
        for _ in range(KMAX):
            L = self.train_logits(); P = softmax(L)
            G = -P; G[np.arange(self.n), self.y] += 1
            cands = [at for k in kinds for at in price(k, G, self.a, self.b, self.p, rng)]
            if use_hasse: cands += hasse(G, P, self.a, self.b, self.y, self.p)
            best = None
            for at in cands:
                at, cost, tag = prepare(at, self.p, self.n)
                phi = feature(at, self.a, self.b)
                if not phi.any(): continue
                gain = fit_weight(L, phi, self.y)[1]
                if best is None or gain - cost > best[0]: best = (gain - cost, at, cost, tag, phi)
            if best is None or best[0] <= 0: break
            self.add(*best[1:]); self.fit()
        return self

    def report(self):
        acc = {}
        for k, (a, b, y) in self.S.items():
            acc[k] = float((logits(self.atoms, self.w, self.bias, a, b).argmax(1) == y).mean())
        kinds = [at[0] for at in self.atoms]
        dl = ce_sum(self.train_logits(), self.y) + sum(self.costs)
        return (*(kinds.count(k) for k in KINDS), sum('char' in t for t in self.tags),
                sum('free' in t for t in self.tags), ';'.join(self.tags), dl, acc['train'], acc['val'], acc['test'],
                self.inserted, self.forgotten)


def job(args):
    p, task, frac, seed = args
    S = task_data(p, seed, frac, task); rows = []; singles = {}
    for vi, (name, kinds, hs) in enumerate((('bool', ('bool',), True), ('phase', ('phase',), False),
                                            ('real', ('real',), False), ('compete', KINDS, True))):
        t0 = time.time(); m = Model(S, p).grow(kinds, hs, np.random.default_rng([seed, vi, 7]))
        if name in KINDS: singles[name] = m
        rows.append((task, frac, seed, name, m.n, *m.report(), round(time.time() - t0, 2)))
    t0 = time.time(); m = Model(S, p)
    for s in singles.values():
        for at, c, tg, ph in zip(s.atoms, s.costs, s.tags, s.Phis): m.add(at, c, tg, ph)
    m.inserted = 0; m.grow(KINDS, True, np.random.default_rng([seed, 9, 7]))
    rows.append((task, frac, seed, 'reform', m.n, *m.report(), round(time.time() - t0, 2)))
    return rows


def check():
    """Numerical checks of the pieces above (prints max errors)."""
    rng = np.random.default_rng(0); p = 7
    S = task_data(p, 0, .6, 'add'); a, b, y = S['train']; n = len(y)
    G = rng.normal(size=(n, p))
    for kind in KINDS:                                       # monotone block updates
        tr = []; price(kind, G, a, b, p, rng, tr)
        d = np.diff(np.array(tr).reshape(RESTARTS, -1), axis=1)
        print(f'{kind}: power iteration largest decrease {max(0., -d.min()):.2e}')
    for kind in KINDS:                                       # scores against brute force on the full tensor
        at = price(kind, G, a, b, p, rng)[0]; full = np.zeros((p, p, p))
        for i in range(p):
            for j in range(p): full[i, j] = feature(at, np.array([i]), np.array([j]))[0]
        Gt = np.zeros((p, p, p)); Gt[a, b] = G
        print(f'{kind}: <G, phi> vs brute force error {abs(raw_score(at, G, a, b) - (Gt * full).sum()):.2e}')
    L = rng.normal(size=(n, p)); phi = rng.normal(size=(n, p)); w, gain = fit_weight(L, phi, y)
    ws = np.linspace(w - 1, w + 1, 2001); best = max(ce_sum(L, y) - ce_sum(L + v * phi, y) for v in ws)
    print(f'Newton gain {gain:.6f} vs grid best {best:.6f} (should be >=)')
    Phis = [rng.normal(size=(n, p)) for _ in range(3)]; wv, bv = refit(Phis, y, p)
    Lf = sum(wk * Ph for wk, Ph in zip(wv, Phis)) + bv; P = softmax(Lf); Y = np.eye(p)[y]
    F = np.stack(Phis); rms = np.sqrt((F ** 2).mean((1, 2)))
    gw = np.tensordot(F, P - Y, axes=([1, 2], [0, 1])) + L2 * n * wv * rms ** 2
    print(f'refit gradient at optimum: weights {np.abs(gw).max():.2e}, bias {np.abs((P - Y).sum(0)).max():.2e}')
    p = 59; S = task_data(p, 0, 1., 'add'); a, b, y = S['train'][0], S['train'][1], S['train'][2]
    G = -np.full((len(y), p), 1 / p); G[np.arange(len(y)), y] += 1
    at = max(price('phase', G, a, b, p, np.random.default_rng(1)), key=lambda x: raw_score(x, G, a, b))
    at2, cost, tag = prepare(at, p, len(y))
    print(f'full addition table: phase atom tags {tag}, description {cost:.1f} nats')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p', type=int, default=59); ap.add_argument('--seeds', type=int, default=5)
    ap.add_argument('--tasks', nargs='+', default=list(TASKS))
    ap.add_argument('--fracs', type=float, nargs='+', default=[.02, .05, .1, .2, .3])
    ap.add_argument('--jobs', type=int, default=1); ap.add_argument('--tag', default='wormhole_atoms')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check: return check()
    jobs = [(a.p, t, f, s) for t in a.tasks for f in a.fracs for s in range(a.seeds)]
    root = Path(__file__).resolve().parents[1] / 'results'
    with (root / f'{a.tag}.tsv').open('w') as fh, Pool(a.jobs) as pool:
        w = csv.writer(fh, delimiter='\t', lineterminator='\n')
        w.writerow('task frac seed variant n_train n_bool n_phase n_real n_char n_free tags description_nats '
                   'train_acc val_acc test_acc inserted forgotten seconds'.split())
        for rows in pool.imap(job, jobs):
            w.writerows(rows); fh.flush()
            for r in rows: print(*r[:4], *r[5:8], r[13], r[14], r[15], flush=True)


if __name__ == '__main__':
    main()
