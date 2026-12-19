"""R014. Run from sahu_sequence_map with the pinned autoseed files in INPUT."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
import argparse
import csv
import hashlib
import itertools
import json
import pathlib
import platform

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm

HERE = pathlib.Path(__file__).resolve().parent
OLD = HERE / 'sahu_r011'
CAT = json.loads((OLD / 'motifs.json').read_text())
IDS = [i for i, m in enumerate(CAT) if 'n' not in m['seed'].lower()]
PAIRS = list(itertools.combinations_with_replacement(range(len(IDS)), 2))
LO, HI = np.array(PAIRS).T
WINDOWS = [(i, i) for i in range(11)] + [(0, 2), (3, 5), (6, 10), (11, 20), (0, 20)]
KEYS = [(CAT[IDS[i]]['seed'], CAT[IDS[j]]['seed'], a, b)
        for i, j in PAIRS for a, b in WINDOWS]
RC = str.maketrans('ACGT', 'TGCA')


def canon(s):
    return min(s, s.translate(RC)[::-1])


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def split(root, include_reserve=False):
    info = json.loads((OLD / 'input.json').read_text())
    raw = []
    for key in ['signal', 'background']:
        blob = (root / pathlib.Path(info[key]).name).read_bytes()
        assert hashlib.sha256(blob).hexdigest() == info[key + '_sha256']
        raw.append([s for s in blob.decode().upper().splitlines()
                    if len(s) == 80 and set(s) <= set('ACGT')])
    assert len(raw[0]) == len(raw[1]) == 50787
    excluded = {canon(s) for col in raw for s in col[:6085]}
    seen, pairs = set(), []
    for i in np.random.default_rng(9100).permutation(len(raw[0])):
        a, b = raw[0][i], raw[1][i]
        assert sorted(a) == sorted(b)
        a, b = canon(a), canon(b)
        if a != b and a not in seen and b not in seen:
            pairs.append((int(i), a, b))
            seen.update([a, b])
    assert len(pairs) == 50652
    tab = 'source_row\tsplit\r\n'
    for k, (i, _, _) in enumerate(pairs[:25000]):
        label = 'discover' if k < 15000 else 'confirm' if k < 20000 else 'evaluate' if k < 22000 else 'unused'
        tab += f'{i}\t{label}\r\n'
    blob = tab.encode()
    assert hashlib.sha1(f'blob {len(blob)}\0'.encode() + blob).hexdigest() == '036357d4bcb67022d7cbb9fad7c576d196afa37a'
    hold = [row for row in pairs[25000:] if excluded.isdisjoint(row[1:])]
    groups = dict(discover=pairs[:15000], confirm=hold[:11000], evaluate=hold[11000:])
    if include_reserve:
        groups["reserve"] = [row for row in pairs[22000:25000] if excluded.isdisjoint(row[1:])]
    for label, group in groups.items():
        print(label, len(group), hashlib.sha256(np.array([r[0] for r in group], '<i4').tobytes()).hexdigest())
    return groups


def encode(strings):
    return np.frombuffer(''.join(strings).translate(str.maketrans('ACGT','0123')).encode(),
                         np.uint8).reshape(-1, 80) - 48


def composition(x, k):
    word = np.lib.stride_tricks.sliding_window_view(x, k, axis=1)
    code = 4 ** np.arange(k - 1, -1, -1)
    index = np.minimum(word @ code, (3 - word[:, :, ::-1]) @ code)
    idx = index + np.arange(len(x))[:, None] * 4**k
    return np.bincount(idx.ravel(), minlength=len(x)*4**k).reshape(len(x), -1)


def affinity(x, m):
    a = np.maximum(np.array(m['counts'], float), 0) + .5
    w = np.log2(4 * a / a.sum(0))
    width = w.shape[1]
    n = x.shape[1] - width + 1
    f = np.zeros((len(x), n))
    r = np.zeros_like(f)
    for i in range(width):
        f += w[x[:, i:i+n], i]
        j = width - 1 - i
        r += w[3-x[:, j:j+n], i]
    best = np.maximum(f, r)
    return best.max(1), expit((best - m['threshold'] + 3) * np.log(2))


def soft_pairs(start, end):
    # end[:, t] counts sites ending immediately before base t.
    def unordered(mat):
        return (mat[:, LO, HI] + (LO != HI) * mat[:, HI, LO])
    all_gaps = unordered(end.transpose(0, 2, 1) @ start[:, ::-1].cumsum(1)[:, ::-1])
    exact = np.stack([unordered(end[:, :80-g].transpose(0, 2, 1) @ start[:, g:])
                      for g in range(21)], axis=2)
    windows = np.stack([exact[:, :, a:b+1].sum(2) for a, b in WINDOWS], axis=2)
    return np.log1p(all_gaps), np.log1p(windows.reshape(len(start), -1))


def features(x):
    start = np.zeros((len(x), 80, len(IDS)))
    end = np.zeros_like(start)
    scores = []
    for i, m in enumerate(CAT):
        best, sites = affinity(x, m)
        scores.append(best)
        if i in IDS:
            j = IDS.index(i)
            start[:, :sites.shape[1], j] = sites
            end[:, 81-sites.shape[1]:, j] = sites[:, :-1]
    unspaced, windows = soft_pairs(start, end)
    baseline = np.column_stack([composition(x, 2), composition(x, 3), np.log1p(start.sum(1))])
    return np.column_stack(scores), baseline, unspaced, windows


def contrasts(rows, bg=None):
    chunks = []
    for k in range(0, len(rows), 512):
        seq = [s for row in rows[k:k+512] for s in row[1:]]
        chunks.append(features(encode(seq)))
    score, base, co, space = [np.vstack(v) for v in zip(*chunks)]
    if bg is None:
        bg = np.sort(score[1::2], axis=0)
    tails = np.column_stack([-np.log10((1 + len(b) - np.searchsorted(b, z)) / (1 + len(b)))
                             for b, z in zip(bg.T, score.T)])
    def diff(a):
        return a[::2] - a[1::2]
    return diff(np.column_stack([tails, base])), diff(co), diff(space), bg


def prepare(groups, label, cache):
    cache.mkdir(exist_ok=True, parents=True)
    bg = None if label == 'discover' else np.load(cache/'discover.npz')['bg']
    base, co, space, bg = contrasts(groups[label], bg)
    np.savez(cache / (label + '.npz'), base=base, co=co, space=space, bg=bg)


def fit(x):
    def obj(beta):
        z = x @ beta
        return np.logaddexp(0, -z).sum() + 12.5 * (beta @ beta), 25*beta - expit(-z) @ x
    result = minimize(obj, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options={'ftol':1e-13, 'gtol':1e-7, 'maxiter':1000})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def scores(x, f):
    p = expit(x @ fit(x))
    wx = x.T * (p * (1-p))
    projection = np.linalg.pinv(wx @ x, rcond=1e-9, hermitian=True) @ (wx @ f)
    u = (f - x @ projection) * (1-p[:, None])
    support = np.square((u*u).sum(0)) / np.maximum((u**4).sum(0), 1e-30)
    z = u.sum(0) / np.maximum(u.std(0)*np.sqrt(len(x)), 1e-15)
    return z, support, u


def ranked(z, support, mode):
    result, used = [], set()
    for j in np.argsort(-abs(z), kind='stable'):
        a, b, lo, hi = KEYS[j]
        if (support[j] < 50 or (a,b) in used or
            (mode == 'exact' and lo != hi) or (mode == 'broad' and lo == hi)):
            continue
        result.append(int(j))
        used.add((a,b))
        if len(result) == 12:
            break
    return result


def design(cache, label):
    with np.load(cache/'discover.npz') as d, np.load(cache/(label+'.npz')) as t:
        cols = [t[key] / np.maximum(np.sqrt(np.mean(d[key]**2, axis=0)), 1e-12)
                for key in ['base','co','space']]
    return cols[0], np.column_stack(cols[:2]), cols[2]


def key(j):
    a, b, lo, hi = KEYS[j]
    return dict(index=j, first=a, second=b, min_gap=lo, max_gap=hi)


def discover(cache, out):
    _, x, f = design(cache, 'discover')
    z, support, _ = scores(x, f)
    selected = {mode: ranked(z, support, mode) for mode in ['overall', 'exact', 'broad']}
    selected['signs'] = np.sign(z[selected['overall']]).astype(int).tolist()
    assert len(selected['overall']) > 0
    (out/'locked.json').write_text(json.dumps(selected, indent=2)+'\n')
    write(out/'discovery.tsv', [dict(**key(i), score_z=z[i], effective_pairs=support[i])
                                for i in range(len(z))])
    print(selected, 'eligible', sum(support>=50), 'median', np.median(support))


def holm(p):
    order = np.argsort(p)
    adj = np.empty_like(p)
    adj[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adj


def confirm(cache, out):
    lock = json.loads((out/'locked.json').read_text())
    idx = lock['overall']
    _, x, f = design(cache, 'confirm')
    z, support, u = scores(x, f[:, idx])
    signs = np.array(lock['signs'])
    stat = z * signs
    p = np.where(support >= 50, norm.sf(stat), 1.)
    adj = holm(p)
    centered = (u - u.mean(0)) * signs
    centered /= np.linalg.norm(centered, axis=0)
    rng = np.random.default_rng(9140)
    maxima = []
    for _ in range(50):
        multiplier = rng.integers(0, 2, (100, len(x))) * 2. - 1
        maxima.extend((multiplier @ centered).max(1))
    pmax = (1 + (np.array(maxima)[:, None] >= stat).sum(0)) / 5001
    write(out/'confirmation.tsv', [dict(**key(j), direction=signs[k], score_z=z[k],
          effective_pairs=support[k], p_direction=p[k], p_holm=adj[k], maxT=pmax[k],
          confirmed=int(adj[k]<=.05)) for k,j in enumerate(idx)])
    print('maxT null 95%', np.quantile(maxima,.95), 'confirmed', sum(adj<=.05))


def evaluate(cache, out):
    lock = json.loads((out/'locked.json').read_text())
    with (out/'confirmation.tsv').open() as stream:
        lock['confirmed'] = [int(row['index']) for row in csv.DictReader(stream, delimiter='\t')
                             if int(row['confirmed'])]
    a, b, f = design(cache, 'discover')
    c, d, g = design(cache, 'evaluate')
    predictions = {'baseline': c @ fit(a), 'unspaced': d @ fit(b)}
    attrs = []
    for label in ['overall','exact','broad','confirmed']:
        idx = lock[label]
        beta = fit(np.column_stack([b, f[:,idx]]))
        predictions[label] = np.column_stack([d, g[:,idx]]) @ beta
        for k,j in enumerate(idx):
            component = g[:,j] * beta[b.shape[1]+k]
            removal = np.logaddexp(0, component-predictions[label])-np.logaddexp(0,-predictions[label])
            attrs.append(dict(model=label, **key(j), coefficient=beta[b.shape[1]+k],
                              mean_abs_logit=np.abs(component).mean(), deletion_cost=removal.mean()))
    losses = {name: np.logaddexp(0, -z) for name,z in predictions.items()}
    rows = []
    for label, z in predictions.items():
        ref = 'baseline' if label in ('baseline', 'unspaced') else 'unspaced'
        delta = losses[ref] - losses[label]
        margin = 1.96*delta.std(ddof=1)/np.sqrt(len(z))
        rows.append(dict(model=label, added_windows=len(lock.get(label,[])), pairs=len(z),
                         logloss=losses[label].mean(), accuracy=(z>0).mean(), reference=ref,
                         gain=delta.mean(), low95=delta.mean()-margin, high95=delta.mean()+margin))
    write(out/'prediction.tsv', rows)
    write(out/'attribution.tsv', attrs)
    np.savez(cache/'evaluation_logits.npz', **predictions)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['discover','confirm','evaluate'])
    parser.add_argument('input', type=pathlib.Path)
    parser.add_argument('--out', type=pathlib.Path, default=HERE/'sahu_r014')
    parser.add_argument('--cache', type=pathlib.Path, default=HERE/'cache_r014')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(platform.python_version(), np.__version__, scipy.__version__)
    prepare(split(args.input), args.stage, args.cache)
    {'discover': discover, 'confirm': confirm, 'evaluate': evaluate}[args.stage](args.cache, args.out)
