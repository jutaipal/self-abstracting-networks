"""Follow-up on fresh draws. Change the neighbourhood rule, hold the chord estimator fixed."""
import csv
import numpy as np
from scipy.spatial.distance import pdist, squareform
from mixed import N_ANCHORS, D, WINDOWS, cloud, chord_dimension

SEEDS = range(70301, 70309)
CASES = ("flat", "nested", "nested_noise", "null")


def indices(dist):
    # Lower ranks are closer, including the point itself at rank zero.
    forward = np.argsort(dist, axis=1, kind="stable")
    rank = np.argsort(forward, axis=1)
    mutual = np.lexsort((dist, np.maximum(rank, rank.T)), axis=1)
    assert np.array_equal(mutual[:, 0], np.arange(len(dist)))
    return forward, mutual


def sample(seed, case):
    x, groups, dims = cloud(seed, "nested" if case == "nested_noise" else case)
    if case == "nested_noise":
        x += np.random.default_rng([seed, 5]).normal(size=x.shape) * (.15 / np.sqrt(D))
    euclidean, mutual = indices(squareform(pdist(x)))
    rng = np.random.default_rng([seed, 13])
    for g, d in enumerate(dims):
        for i in np.flatnonzero(groups == g)[:N_ANCHORS]:
            for m in WINDOWS:
                order = rng.permutation(m)
                for name, ids in (("distance", euclidean), ("reciprocal", mutual)):
                    idx = ids[i, order]
                    assert i in idx and len(np.unique(idx)) == m
                    yield (seed, case, name, g, d, int(i), m,
                           np.mean(groups[idx] != g), chord_dimension(x[idx]))


def main():
    rows = [r for seed in SEEDS for c in CASES for r in sample(seed, c)]
    with open("neighbours.tsv", "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(("seed", "case", "selector", "group", "target", "anchor", "n", "other", "chords"))
        for r in rows:
            w.writerow([*r[:7], *(f"{v:.9g}" for v in r[7:])])
    print("case selector n | other % (groups 0,1,2) | chord medians (0,1,2) | within 25% (0,1,2)")
    for case in CASES:
        for m in WINDOWS:
            for selector in ("distance", "reciprocal"):
                r = [row for row in rows if row[1:3] == (case, selector) and row[6] == m]
                target, other, chord = (np.array([row[i] for row in r]).reshape(len(SEEDS), 3, N_ANCHORS)
                                        for i in (4, 7, 8))
                axes = (0, 2)
                stats = np.r_[100*other.mean(axis=axes), np.median(chord, axis=axes),
                              100*(np.abs(chord/target-1) <= .25).mean(axis=axes)]
                print(f"{case:13} {selector:10} {m}", " ".join(f"{a:6.2f}" for a in stats))


if __name__ == "__main__":
    main()
