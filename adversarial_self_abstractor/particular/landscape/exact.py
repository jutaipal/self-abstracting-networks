"""Exact population tradeoffs. This module never sees the sampled pilot."""
from itertools import combinations, product
import csv
import numpy as np


def write(name, head, rows):
    with open(name + ".csv", "w", newline="", encoding="utf8") as stream:
        out = csv.writer(stream, lineterminator="\n")
        out.writerow(head.split())
        out.writerows(rows)


def landscape():
    x = np.array(list(product((-1, 1), repeat=8)), dtype=np.int32).T
    truth = x[1] * x[2] * x[3]
    weight = 2 + x[7] * truth  # 3:1 conditional agreement. Sum 512.
    assert weight.sum() == 512
    supports = [s for k in range(1, 4) for s in combinations(range(8), k)]
    rare = [((), 0)] + list(product(supports, range(3)))
    table = []
    for common in range(-1, 8):
        c = int(common != 0) * (1 + int(common >= 0))
        for s, a in rare:
            y = a * x[list(s)].prod(axis=0)
            err = np.abs(y - 2*truth)
            sq = int(weight @ (err*err))
            cat = int(weight @ (err >= 3))
            assert sq % 512 == 0 and cat % 128 == 0
            r = sq // 512
            k = len(s)
            base = 3 + 3*int(common >= 0) + 2*int(k > 0)
            table.append((common, sum(1 << i for i in s), a,
                          base+3*k, base+[0,3,5,6][k], 120*c+r, r, cat//128, int(err.max())))
    t = np.array(table, dtype=np.int32)
    assert t.shape == (2493, 9)
    common, mask, amp = t[:, :3].T
    limits = np.array([4, 3, 0, 3])
    losses = t[:, 5:]
    # Exhaustively reoptimise each nonempty tolerance subset in two languages.
    # Forbid even indirect use of x7 in the rare term in the first exclusion.
    groups = [np.ones(len(t), bool), (mask & 128) == 0, mask != 14]
    frontier, costs = [], []
    for col in [3, 4]:
        bits = t[:, col]
        for j in range(1, 16):
            axes = [i for i in range(4) if j & (1 << i)]
            accept = (losses[:,axes] <= limits[axes]).all(axis=1)
            row = [col, j]
            for group in groups:
                ii = np.flatnonzero(accept & group)
                row.extend([int(bits[ii].min()), int(ii[bits[ii].argmin()])] if len(ii) else ["inf", "-"])
            costs.append(row)
        # Edit graph on structures. Common selector change costs one move.
        # A support toggle costs one. Refit rare amplitude freely.
        # Only determine local status for the original code.
        if col == 3:
            pop = np.array([i.bit_count() for i in range(256)])
            objectives = np.column_stack([bits, losses])
            status = np.empty((len(t), 3), int)
            for i, z in enumerate(objectives):
                dom = (objectives <= z).all(axis=1) & (objectives < z).any(axis=1)
                distance = pop[mask ^ mask[i]] + (common != common[i])
                near = int(distance[dom].min()) if dom.any() else 99
                status[i] = [near > 1, near > 3, not dom.any()]
                if not dom.any():
                    frontier.append([i, *t[i]])
    write("landscape", "id common mask amp bits rankbits mse121 rare_mse cat4 worst local1 local3 global",
          ([i, *t[i], *status[i]] for i in range(len(t))))
    write("subsets", "code_col requirements min id no_proxy id_no_proxy no_triple id_no_triple", costs)
    assert len(frontier) == 6, frontier
    assert costs[2][2::2] == [11, 17, 11]  # mean and rare
    assert costs[6][2::2] == [17, 17, "inf"]
    print("Population codes, local at 1, local at 3, global:", len(t), *status.sum(axis=0))
    print("Global IDs:", *(v[0] for v in frontier))


def budget():
    # For each set of four, exactly four of the 56 triples are contained.
    # Average uniformly over all 56 targets and all admissible four-sets.
    triples = np.array([sum(1 << i for i in a) for a in combinations(range(8),3)])
    cliques = np.array([sum(1 << i for i in a) for a in combinations(range(8),4)])
    inside = (triples[:,None] & cliques) == triples[:,None]
    disjoint = (triples[:,None] & cliques) == 0
    rows = []
    for name, valid in [("aligned", inside), ("absent", np.ones_like(inside)), ("misleading", disjoint)]:
        h = int((valid & inside).sum())
        n = int(valid.sum())
        for q in (0,4,8):
            f = 12-4-q
            numerator = h*52 + (n-h)*f
            assert (numerator*56 > 12*n*52) == (name == "aligned")
            rows.append([name,n,h,q,f,numerator,n*52,12,56])
    write("budget", "cue worlds hits fee fallback num den blind_num blind_den", rows)


if __name__ == "__main__":
    landscape()
    budget()
