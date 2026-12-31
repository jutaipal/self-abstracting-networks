"""Mixed objects in R^1024. Synthetic diagnostic only. Run as in README."""
import ast
import csv
import hashlib
import math
from pathlib import Path
import sys
from typing import Tuple

import numpy as np
from scipy.spatial.distance import pdist, squareform

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pilot import measure  # loads the tour library from argv[1]


SEEDS = range(70101, 70109)
D = 1024
SIZES = (384, 192, 128)
DIMS = (2, 8, 32)
CASES = ("flat", "reverse", "nested", "noise", "thin", "sphere", "null")
WINDOWS = (48, 96)
N_ANCHORS = 12  # per component, chosen without inspecting X
METHODS = ("polygon", "MST", "TwoNN", "MLE16", "PCA95", "chords")
SOURCE_HASH = "c75d7d6aaec67db63df1efb476739e9d5ad16f8051ddeb84b70766b5c69d6ad5"


def pinned_twonn(source):
    # Extract just the two pinned routines without requiring the full SAN package.
    data = Path(source).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_HASH:
        raise ValueError("Expected SAN 6f0118bf intrinsic_dimension.py, see README")
    wanted = ("_chunked_two_nn_ratios", "_fit_twonn_pareto")
    tree = ast.parse(data)
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in wanted]
    ns = dict(np=np, math=math, Tuple=Tuple)
    exec(compile(tree, str(source), "exec"), ns)
    return tuple(ns[f] for f in wanted)


def cloud(seed, case):
    # Same orientation, latent draws, and errors where comparable across conditions.
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.standard_normal((D, 36)), mode="reduced")[0]
    dims = (8, 8, 8) if case == "null" else DIMS
    sizes = SIZES[::-1] if case == "reverse" else SIZES
    groups = np.repeat(np.arange(3), sizes)
    z = rng.standard_normal((len(groups), 33))
    x = np.empty((len(groups), D))
    for g, d in enumerate(dims):
        ids = groups == g
        width = d + int(case == "sphere")
        coord = z[ids, :width].copy()
        weights = np.ones(width)
        if case == "thin":
            weights[2:] = .15
        coord *= weights / np.linalg.norm(weights)
        if case == "sphere":
            coord /= np.linalg.norm(coord, axis=1, keepdims=True)
        x[ids] = coord @ q[:, :width].T
        if case not in ("nested", "null"):
            x[ids] += 5 * q[:, 33 + g]
    if case == "noise":
        x += rng.standard_normal(x.shape) * (.15 / np.sqrt(D))
    return x, groups, dims


def chord_dimension(x):
    # A random matching of disjoint pairs on an already shuffled sample.
    u = x[::2] - x[1::2]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    c = u @ u.T
    np.fill_diagonal(c, 0)
    return len(c) * (len(c) - 1) / np.sum(c*c)


def estimate(x, dist, routines):
    # One randomly ordered, fixed window for all methods. Do not grow its radius.
    ratios, fit = routines
    mu = ratios(x)
    assert len(mu) == len(x)
    near = np.sort(dist, axis=1)[:, 1:17]
    assert np.allclose(mu, near[:, 1]/near[:, 0], atol=1e-7, rtol=1e-7)
    twonn = fit(mu, rng=np.random.default_rng(42))[0]
    mle = 15 / np.log(near[:, -1:] / near[:, :-1]).sum(axis=1).mean()
    sq = dist**2
    col = sq.mean(axis=0)
    gram = -.5 * (sq - col - col[:, None] + col.mean())
    eig = np.linalg.eigvalsh(gram)[::-1]
    pca = 1 + np.searchsorted(eig.cumsum(), .95 * eig.sum())
    sizes = [len(x)//j for j in (8, 4, 2, 1) if len(x)//j >= 12]
    lengths = np.array([measure(np.ascontiguousarray(dist[:n, :n]))[:2] for n in sizes])
    slopes = np.polyfit(np.log(sizes), np.log(lengths), 1)[0]
    graph = [1/(1-a) if 0 <= a < 1 else np.inf for a in slopes]
    out = np.array([*graph, twonn, mle, pca, chord_dimension(x)])
    assert np.isfinite(out[2:]).all() and np.all(out > 0)
    return np.r_[out, slopes]


def sample(seed, case, routines):
    x, group, dims = cloud(seed, case)
    dist = squareform(pdist(x))
    order = np.argsort(dist, axis=1)
    assert np.array_equal(order[:, 0], np.arange(len(x)))
    rng = np.random.default_rng([seed, 991])

    def run(mode, g, anchor, indices):
        ids = rng.permutation(indices)
        assert len(np.unique(ids)) == len(ids)
        estimates = estimate(x[ids], dist[np.ix_(ids, ids)], routines)
        # Use labels only to construct the oracle, stratify evaluation, and score.
        truth = dims[g] if g >= 0 else (8 if case == "null" else 0)
        contamination = np.mean(group[ids] != g) if g >= 0 else np.nan
        return (seed, case, mode, g, truth, anchor, len(ids), contamination, *estimates)

    yield run("pool", -1, -1, np.arange(len(x)))
    for g in range(3):
        members = np.flatnonzero(group == g)
        yield run("oracle", g, -1, members)
        for i in members[:N_ANCHORS]:  # rows IID within a component
            for m in WINDOWS:
                yield run("local", g, int(i), order[i, :m])


def summarize(rows):
    print("Medians by case and scale. Columns are polygon MST TwoNN MLE16 PCA95 chords.")
    print("Bad slopes count as infinite errors. Mixed pools have no scalar target.")
    for case in CASES:
        sub = [r for r in rows if r[1] == case]
        for mode, size in (("pool", 0), ("oracle", 0), ("local", 48), ("local", 96)):
            part = [r for r in sub if r[2] == mode and (not size or r[6] == size)]
            y = np.array([r[4] for r in part])
            e = np.array([r[8:14] for r in part])
            assert len(e) == len(SEEDS)*{"pool": 1, "oracle": 3, "local": 3*N_ANCHORS}[mode]
            def show(label, values):
                print(f"{case:7} {mode:6} {size:2} {label:14}", " ".join(f"{v:6.2f}" for v in values))
            for d in np.unique(y):
                show("d="+str(d) if d else "mixture", np.median(e[y == d], axis=0))
            if np.all(y):
                err = np.abs(e/y[:, None] - 1)
                show("median err %", 100*np.median(err, axis=0))
                show("within 25% %", 100*(err <= .25).mean(axis=0))
            show("invalid count", np.isinf(e).sum(axis=0))
            if mode == "local":
                show("other % g012", [100*np.mean([r[7] for r in part if r[3] == g]) for g in range(3)])


def main():
    routines = pinned_twonn(sys.argv[2])
    assert np.isclose(chord_dimension(np.arange(48.)[:, None]), 1.)
    rows = [row for seed in SEEDS for case in CASES for row in sample(seed, case, routines)]
    with open("raw.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("seed", "case", "mode", "group", "target", "anchor", "n", "other",
                    *METHODS, "alpha_polygon", "alpha_MST"))
        for row in rows:
            w.writerow([*row[:7], *(f"{v:.9g}" for v in row[7:])])
    summarize(rows)


if __name__ == "__main__":
    main()
