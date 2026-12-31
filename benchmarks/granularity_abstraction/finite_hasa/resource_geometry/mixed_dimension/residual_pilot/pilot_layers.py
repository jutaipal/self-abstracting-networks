"""Unlabelled nested-subspace pilot. No externally fitted models. See README."""
import ast
import csv
import hashlib
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import hadamard

D, TRAIN, VAL, EACH, LIMIT = 1024, 448, 256, 64, 64
POOLED = len(sys.argv) > 2 and sys.argv[2] == "pooled"
SEEDS = range(82001, 82009) if POOLED else range(81001, 81009)
CASES = ("nested", "reverse", "jitter", "thin", "rare", "cross", "single", "matched", "white")
FRACTION, MIN_EXCESS = .95, .05
HASH = {"layer_cake.py": "8324b1312192394d55ebcc793344a81e1f632e6286787004713a9005d335e314",
        "shoulders.py": "5b69bc216e11d62ccde157c2105760d582db20405b1f62a2bc8de0b1aa36787f"}


def upstream(root):
    # Load the pinned regression module and just the standalone peak routine.
    # The rest of shoulders imports unrelated motif/graph dependencies.
    path = Path(root) / "autoseed_graph"
    for file, sha in HASH.items():
        if hashlib.sha256((path / file).read_bytes()).hexdigest() != sha:
            raise ValueError("Wrong upstream revision: " + file)
    spec = importlib.util.spec_from_file_location("layer_cake", path / "layer_cake.py")
    lc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lc)
    tree = ast.parse((path / "shoulders.py").read_bytes())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "fixed_size_peaks"]
    ns = {}
    exec(compile(tree, "shoulders.py", "exec"), ns)
    return ns["fixed_size_peaks"], lc.layer_cake_fit_gaussian


def data(seed, case):
    # Origin shared and known. Membership is sampled IID, no stratification in fitting.
    dims = np.array([2, 8, 32])
    p = np.array([6, 3, 2]) / 11
    if case == "reverse":
        p = p[::-1]
    if case == "rare":
        p = np.array([.66, .31, .03])
    if case in ("single", "matched", "white"):
        dims = np.array([{"single": 8, "matched": 32, "white": D}[case]])
    q = np.linalg.qr(np.random.default_rng([seed, 1]).normal(size=(D, 42)), mode="reduced")[0]

    def draw(n, stream):
        rng = np.random.default_rng([seed, stream])
        labels = (np.repeat(dims, EACH) if stream == 4 else
                  rng.choice(dims, n, p=p) if len(dims) > 1 else np.full(n, dims[0]))
        if case == "white":
            return rng.normal(size=(n, D))/np.sqrt(D), labels
        z = rng.normal(size=(n, 42))
        j = np.arange(42)
        if case == "matched":
            # One full-support Gaussian on the same 32-space. Same population
            # covariance as nested. Only the row distribution distinguishes them.
            var = sum(prob*(j < d)/d for prob, d in zip(p, (2, 8, 32)))
            z *= np.sqrt(var)
        else:
            start = 0
            for d in dims:
                keep = labels == d
                w = ((j >= start) & (j < start+d)).astype(float)
                if case == "thin":
                    w[2:] *= .15
                z[keep] *= w / np.linalg.norm(w)
                if case == "cross":
                    start += d
        x = z @ q.T
        if case == "jitter":
            x += rng.normal(size=x.shape) * (.15/np.sqrt(D))
        return x, labels

    train, _ = draw(TRAIN, 2)
    val, _ = draw(VAL, 3)
    test, target = draw(EACH*len(dims), 4)
    return train, val, test, target


def gaps(x, blocks):
    # Replicated spectral profiles. No guessed number of objects or true ranks.
    result = []
    for a in np.split(x, blocks):
        eig = np.linalg.eigvalsh(a @ a.T)[::-1][:LIMIT+1]
        logeig = np.log(np.maximum(eig, 1.e-10*eig[0]))
        result.append(np.clip(-np.diff(logeig), 0, np.log(100)))
    return np.stack(result)


def proposals(tr, va, seed, routines):
    peaks, regress = routines
    score = tr.mean(0)
    nb = {i: [j for j in (i-1, i+1) if 0 <= j < LIMIT] for i in range(LIMIT)}
    ids = sorted(peaks(dict(enumerate(np.rint(1.e6*score).astype(int))), nb)[0])
    selected = {"gap2": np.flatnonzero(score >= np.log(2)).tolist(), "peaks": ids}
    if POOLED:
        # Compare the same cut dictionary with and without regression.
        ids = [i for i in ids if score[i] >= np.log(1.5)]
        selected["peaks"] = ids
        # Recover the clipped log spectrum up to a vertical offset.
        tr = np.c_[np.zeros(len(tr)), -np.cumsum(tr, axis=1)]
        va = np.c_[np.zeros(len(va)), -np.cumsum(va, axis=1)]
    for name, cols in (("cake", list(range(LIMIT))), ("both", ids)):
        if not cols:
            selected[name] = []
            continue
        pulses = ((np.arange(LIMIT+1)[:, None] <= np.array(cols)[None, :]).astype(float)
                  if POOLED else np.eye(LIMIT)[:, cols])
        fit = regress(np.tile(pulses, (len(tr), 1)), tr.ravel(),
                      np.tile(pulses, (len(va), 1)), va.ravel(),
                      max_layers=12, per_layer_k=1, hypersphere_compress=False,
                      n_null=39, seed=seed)
        selected[name] = sorted(cols[i] for i, w in zip(fit["active_ids"], fit["weights"])
                                if w > 0)
    return selected


def basis(x):
    # The leading prefix spans are nested. Ignore numerical zero eigenvalues.
    e, v = np.linalg.eigh(x @ x.T)
    k = min(LIMIT, np.count_nonzero(e > e[-1]*1.e-10))
    u = x.T @ (v[:, -k:][:, ::-1] / np.sqrt(e[-k:][::-1]))
    np.testing.assert_allclose(u.T @ u, np.eye(k), atol=1.e-7)
    return u


def reached(x, u):
    norm2 = np.sum(x*x, axis=1)
    energy = np.cumsum((x @ u)**2, axis=1)
    return energy >= FRACTION*norm2[:, None]


def rotate(x, rng):
    # Permute rows, then independent signed 16-row orthogonal mixes.
    # No mixing across training, validation and test.
    y = x[rng.permutation(len(x))] * rng.choice([-1., 1.], (len(x), 1))
    return ((hadamard(16)/4.) @ y.reshape(-1, 16, D)).reshape(len(x), D)


def reversible_readout(x, u, cuts):
    # Keep all coordinates and the orthogonal remainder. No row is destroyed.
    rest = x.copy()
    norm2 = np.sum(x*x, axis=1)
    answer = np.zeros(len(x), dtype=int)  # 0 = unresolved
    archive = []
    left = 0
    for k in cuts:
        block = u[:, left:k+1]
        coeff = rest @ block
        rest -= coeff @ block.T
        archive.append((block, coeff))
        done = np.sum(rest*rest, axis=1) <= (1-FRACTION)*norm2
        answer[(answer == 0) & done] = k+1
        left = k+1
    for block, coeff in reversed(archive):
        rest += coeff @ block.T
    np.testing.assert_allclose(rest, x, atol=1.e-10, rtol=1.e-10)
    return answer


def chords(train, test, seed):
    # Matched local baseline with training neighbours, 48 disjoint chords.
    dist = np.sum(train*train, 1)[None, :] - 2*test @ train.T
    rng = np.random.default_rng([seed, 6])
    ids = np.argsort(dist, axis=1)[:, :96]
    ids = np.take_along_axis(ids, rng.random(ids.shape).argsort(axis=1), axis=1)
    u = train[ids[:, ::2]] - train[ids[:, 1::2]]
    u /= np.linalg.norm(u, axis=2, keepdims=True)
    i, j = np.triu_indices(48, k=1)
    return 1/np.mean((u @ u.swapaxes(1, 2))[:, i, j]**2, axis=1)


def predict(train, val, test, seed, routines):
    tr, va = (gaps(train, 1), gaps(val, 1)) if POOLED else (gaps(train, 4), gaps(val, 2))
    sets = proposals(tr, va, seed, routines)
    u = basis(train)
    rng = np.random.default_rng([seed, 5])
    coverage = reached(val, u).mean(0)
    control = rotate(val, rng)
    np.testing.assert_allclose(np.sum(control**2), np.sum(val**2), rtol=1.e-10)
    null = np.mean([reached(z, u).mean(0) for z in
                    [control] + [rotate(val, rng) for _ in range(7)]], axis=0)
    raw = reached(test, u)
    preds = {"chords": ([], chords(train, test, seed)),
             "prefix": ([], np.where(raw.any(1), 1+raw.argmax(1), 0))}
    for method, ranks in sets.items():
        cand = [r for r in ranks if r < u.shape[1]]
        for gated in (False, True):
            # Require extra mass for internal cuts. Preserve the terminal proposal.
            cuts = [r for r in cand if not gated or r == cand[-1]
                    or coverage[r] - null[r] >= MIN_EXCESS]
            if len(cuts):
                hits = raw[:, cuts]
                point = np.where(hits.any(1), np.array(cuts)[hits.argmax(1)]+1, 0)
            else:
                point = np.zeros(len(test), dtype=int)
            if method == "both" and gated:
                np.testing.assert_array_equal(point, reversible_readout(test, u, cuts))
            preds[method + ("+mix" if gated else "")] = ([k+1 for k in cuts], point)
    info = (tr.mean(0), va.mean(0), coverage, null)
    return preds, info


def main():
    routines = upstream(sys.argv[1])
    with open("estimates.tsv", "w", newline="") as e, open("profiles.tsv", "w", newline="") as f:
        w, z = [csv.writer(s, delimiter="\t", lineterminator="\n") for s in (e, f)]
        w.writerow(("seed", "case", "method", "cuts", "target", "individual_estimates"))
        z.writerow(("seed", "case", "rank", "training_gap", "validation_gap", "fraction", "rotated"))
        for seed in SEEDS:
            for case in CASES:
                tr, va, te, truth = data(seed, case)
                estimates, info = predict(tr, va, te, seed, routines)
                for j in range(LIMIT):
                    z.writerow((seed, case, j+1, *(f"{x[j]:.8g}" if j < len(x) else "NA" for x in info)))
                for method, (cuts, values) in estimates.items():
                    for d in np.unique(truth):
                        w.writerow((seed, case, method, ",".join(map(str, cuts)), d,
                                    ",".join(f"{v:.8g}" for v in values[truth == d])))
            f.flush()
            e.flush()
            print("complete", seed, flush=True)


if __name__ == "__main__":
    main()
