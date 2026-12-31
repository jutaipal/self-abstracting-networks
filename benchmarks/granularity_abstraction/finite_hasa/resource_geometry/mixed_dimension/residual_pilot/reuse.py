"""Fresh test of undoing prefix membership. Run as python3 reuse.py /path/to/upstream pooled."""
import csv
import sys
import numpy as np
import pilot_layers as p

SEEDS = range(83001, 83009)
BASES = ("gap2+mix", "peaks+mix", "both+mix")


def membership(x, u, cuts):
    if not cuts:
        return np.zeros(len(x), dtype=int)
    hits = p.reached(x, u)[:, np.array(cuts)-1]
    return np.where(hits.any(1), np.array(cuts)[hits.argmax(1)], 0)


def revise(val, u, cuts):
    # Learn a new dimension for each terminal group without test points or labels.
    assignment = membership(val, u, cuts)
    rules = []
    for i, end in enumerate(cuts):
        group = val[assignment == end]
        edges = np.array([0, *cuts[:i+1]])
        width = np.diff(edges)
        if len(group) < 8:
            rules.append((end, len(group), end, end, "fallback"))
            continue
        projection = group @ u[:, :end]
        energy = np.diff(np.r_[0., np.cumsum(np.sum(projection**2, axis=0))][edges])
        np.testing.assert_allclose(energy.sum(), (projection**2).sum(), rtol=1.e-10)
        # Drop a previous block if energy per axis is below one tenth of the
        # group's average over the entire prefix. Always retain the terminal block.
        use = energy / width >= .1*energy.sum()/end
        use[-1] = True
        reused = int(width[use].sum())
        # Alternative: refit within this group with no earlier block constraint.
        # Numerical support rank on the original rows. No robustness to jitter.
        spectrum = np.linalg.eigvalsh(group @ group.T)
        rank = int((spectrum > 1.e-8*spectrum[-1]).sum())
        rules.append((end, len(group), reused, rank, "".join("1" if v else "0" for v in use)))
    return rules


def main():
    assert p.POOLED
    upstream = p.upstream(sys.argv[1])
    with open("estimates.tsv", "w", newline="") as e, open("rules.tsv", "w", newline="") as f:
        w, z = [csv.writer(s, delimiter="\t", lineterminator="\n") for s in (e, f)]
        w.writerow(("seed", "case", "method", "cuts", "target", "individual_estimates"))
        z.writerow(("seed", "case", "base", "terminal", "val_count", "use_rank", "refit_rank", "mask"))
        for seed in SEEDS:
            for case in p.CASES:
                tr, va, te, truth = p.data(seed, case)
                # Use only frozen training/validation models for membership and revision.
                # Reuse predict() on a small slice of train to get the cut proposals.
                proposals, _ = p.predict(tr, va, tr[:4], seed, upstream)
                u = p.basis(tr)
                for base in BASES:
                    cuts, _ = proposals[base]
                    rules = revise(va, u, cuts)
                    for rule in rules:
                        z.writerow((seed, case, base, *rule))
                    initial = membership(te, u, cuts)
                    for name, col in (("prefix", 0), ("reuse", 2), ("refit", 3)):
                        mapping = {r[0]: r[col] for r in rules}
                        mapping[0] = 0
                        answer = np.array([mapping[i] for i in initial])
                        for d in np.unique(truth):
                            w.writerow((seed, case, base+"/"+name, ",".join(map(str, cuts)), d,
                                        ",".join(map(str, answer[truth == d]))))
            f.flush()
            e.flush()
            print("complete", seed, flush=True)


if __name__ == "__main__":
    main()
