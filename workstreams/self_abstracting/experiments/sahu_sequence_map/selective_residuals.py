"""R016. Cross-validated reactivation of within-family contrasts."""
import soft_spacing as m
import numpy as np

IDX = [610, 899, 658, 341, 389]
E = np.eye(5)
MEAN = np.column_stack([E[:3].sum(0)/np.sqrt(3), E[3:].sum(0)/np.sqrt(2)])
DIFF = {a+b: (E[ord(a)-65] - E[ord(b)-65])/np.sqrt(2)
        for a,b in ['AB','AC','BC','DE']}
PLANE = [DIFF['AB'], (E[0]+E[1]-2*E[2])/np.sqrt(6)]
SEED = 9160


def spaces():
    bank = {}
    for name, block in [('pool', []), ('AB', [DIFF['AB']]), ('AC', [DIFF['AC']]),
                        ('BC', [DIFF['BC']]), ('ABC', PLANE)]:
        for de in [False, True]:
            key = name + ('+DE' if de else '')
            bank[key] = np.column_stack([MEAN, *block, *([DIFF['DE']] if de else [])])
    return bank


def basis(name):
    """Return a fixed orthogonal completion in the order of the original features."""
    q = spaces()[name]
    basis_cols = list(q.T)
    for e in E:
        v = e.copy()
        for b in basis_cols:
            v -= (v @ b) * b
        if np.linalg.norm(v) > 1e-10:
            basis_cols.append(v / np.linalg.norm(v))
    return q, np.column_stack(basis_cols)[:, q.shape[1]:]


def encode_features(f, name):
    active, memory = basis(name)
    return f @ active, f @ memory


def decode_features(scores, residuals, name):
    active, memory = basis(name)
    return scores @ active.T + residuals @ memory.T


def data(cache, label):
    _, x, f = m.design(cache, label)
    return x, np.ascontiguousarray(f[:, IDX])


def se(x):
    return x.std(ddof=1, axis=0)/np.sqrt(len(x))


def choose(loss, bank, seed):
    means = loss.mean(0)
    best = means.argmin()
    delta = loss - loss[:, [best]]
    error = se(delta)
    names = list(bank)
    passes = np.where(delta.mean(0) <= error)[0]
    choice = min(passes, key=lambda i: (bank[names[i]].shape[1], means[i], names[i]))
    rows = [dict(seed=seed, model=name, dimensions=bank[name].shape[1], loss=means[i],
                 excess=delta[:, i].mean(), paired_se=error[i], eligible=int(i in passes),
                 best=int(i==best), selected=int(i==choice)) for i,name in enumerate(names)]
    return names[choice], rows


def select(x, f, seed):
    bank = spaces()
    loss = np.empty((len(f), len(bank)))
    fold_id = np.random.default_rng(seed).permutation(len(f)) % 5
    for fold in range(5):
        test = fold_id == fold
        train = ~test
        a, b = x[train], x[test]
        for i, q in enumerate(bank.values()):
            h = f @ q
            beta = m.fit(np.column_stack([a, h[train]]))
            z = b @ beta[:x.shape[1]] + h[test] @ beta[x.shape[1]:]
            loss[test, i] = np.logaddexp(0, -z)
    return choose(loss, bank, seed)


def fit_all(x, f, chosen):
    # Each full-space coefficient vector represents an active projection.
    # The R015 comparison has different scaling and hence a different penalty.
    old = MEAN / np.sqrt(((f @ MEAN)**2).mean(0))
    models = dict(unspaced=MEAN[:, :0], pool=MEAN, selected=spaces()[chosen],
                  full=E, R015_pool=old)
    fitted = {}
    for name, q in models.items():
        beta = m.fit(np.column_stack([x, f @ q]))
        fitted[name] = dict(dim=q.shape[1], nuisance=beta[:x.shape[1]].tolist(),
                            spacing=(q @ beta[x.shape[1]:]).tolist())
    return fitted


def lock_model(cache, out):
    x, f = data(cache, 'discover')
    selected, rows = select(x, f, SEED)
    m.write(out/'selection.tsv', rows)
    fitted = fit_all(x, f, selected)
    lock = dict(seed=SEED, selected=selected, feature_ids=IDX, fitted=fitted)
    (out/'locked.json').write_text(m.json.dumps(lock,indent=2)+'\n')
    print('locked:', selected)


def diagnostics(cache, out):
    x, f = data(cache, 'discover')
    rows = []
    for seed in range(SEED+1, SEED+10):
        selected, records = select(x, f, seed)
        print(seed, selected, flush=True)
        rows.extend(records)
    m.write(out/'stability.tsv', rows)
    null_check(x, f, out)


def null_check(x, f, out):
    # Efficient score against directions left out by the pooled fit.
    # Null draws use the same nuisance projection for all replicates.
    a = np.column_stack([x, f @ MEAN])
    p = m.expit(a @ m.fit(a))
    w = p*(1-p)
    v = f @ np.column_stack(list(DIFF.values()))
    rhs = a.T * w
    r = v - a @ (np.linalg.pinv(rhs @ a, rcond=1e-9, hermitian=True) @ (rhs @ v))
    unit = r/np.sqrt(w @ (r*r))
    stat = (1-p) @ unit
    rng = np.random.default_rng(SEED)
    maxima = []
    for _ in range(50):
        y = rng.random((100,len(a))) < p
        maxima.extend(np.abs((y-p) @ unit).max(1))
    cutoff = np.quantile(maxima,.95)
    pmax = (1 + (np.array(maxima)[:, None] >= abs(stat)).sum(0))/5001
    m.write(out/'null.tsv', [dict(contrast=k, score=z, max_abs_p=pval, null95=cutoff)
                             for k,z,pval in zip(DIFF,stat,pmax)])


def summarize(label, x, f, lock):
    loss, rows = {}, []
    for name, fit in lock['fitted'].items():
        z = x @ fit['nuisance'] + f @ fit['spacing']
        loss[name] = np.logaddexp(0,-z)
        rows.append(dict(panel=label, model=name, dimensions=fit['dim'], pairs=len(z),
                         correct=int((z>0).sum()), loss=loss[name].mean()))
    comparisons = []
    for ref, model in [('pool','selected'),('pool','full'),('full','selected'),
                       ('R015_pool','selected'),('R015_pool','full'),
                       ('unspaced','selected')]:
        delta = loss[ref]-loss[model]
        gain = delta.mean()
        half = 1.96*se(delta)
        comparisons.append(dict(panel=label, reference=ref, model=model,
                                gain=gain, low=gain-half, high=gain+half))
    return rows, comparisons


def evaluate(root, cache, out):
    lock = m.json.loads((out/'locked.json').read_text())
    assert lock['feature_ids'] == IDX and lock['seed'] == SEED
    groups = m.split(root, include_reserve=True)
    reserve = groups['reserve']
    assert len(reserve) == 2663
    indices = np.array([r[0] for r in reserve],'<i4')
    assert m.hashlib.sha256(indices.tobytes()).hexdigest() == (
        'f1817f0e54b56ec7955745edf6b67bcfcb0fa363430302b60cfe6e72dc6a90af')
    seen = {s for g in ('discover','confirm','evaluate') for row in groups[g] for s in row[1:]}
    assert all(seen.isdisjoint(row[1:]) for row in reserve)
    m.prepare(groups, 'reserve', cache)
    results, contrasts = [], []
    for label in ['reserve', 'evaluate']:
        rows, changes = summarize(label, *data(cache, label), lock)
        results.extend(rows)
        contrasts.extend(changes)
    m.write(out/'prediction.tsv', results)
    m.write(out/'comparisons.tsv', contrasts)


if __name__ == '__main__':
    parser = m.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['lock','diagnose','evaluate'])
    parser.add_argument('--input', type=m.pathlib.Path)
    parser.add_argument('--cache', type=m.pathlib.Path, default=m.HERE/'cache_r014')
    parser.add_argument('--out', type=m.pathlib.Path, default=m.HERE/'sahu_r016')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == 'evaluate':
        if not args.input:
            parser.error('--input is required for evaluation')
        evaluate(args.input, args.cache, args.out)
    elif args.stage == 'lock':
        lock_model(args.cache, args.out)
    else:
        diagnostics(args.cache, args.out)
