"""Integer feasibility on complete catalogues. No least-squares tolerance.
Every assessment carries either a checked assignment or a negative cycle.
"""
from pathlib import Path
from collections import Counter
import json
from fractions import Fraction
import numpy as np

from spectra import load, FRESH, OLD, interval, SCALE


def solve(edge_list, split, k):
    if not edge_list:
        return dict(status="unavailable")
    vertices = sorted({(int(split and j==1),v) for e,_ in edge_list for j,v in enumerate(e)})
    n = len(vertices)
    labels = {v:i for i,v in enumerate(vertices)}
    edges = []
    for (a,b),obs in edge_list:
        i,j = labels[0,a],labels[int(split),b]
        l,h = interval(obs,k)
        edges.append((i,j,h))
        edges.append((j,i,-l))
    src,dst,w = np.array(edges,dtype=np.int64).T
    # At pass j every value represents a walk of at most j arcs.
    assert int(np.abs(w).max())*(n+1) < 2**61
    cost = np.zeros(n,dtype=np.int64)
    trace = []
    for _ in range(n):
        proposals = cost[src]+w
        nxt = cost.copy()
        np.minimum.at(nxt,dst,proposals)
        if np.array_equal(nxt,cost):
            assert np.all(cost[dst]<=cost[src]+w)
            return dict(status="fits",values=cost.tolist())
        parents = np.full(n,-1,dtype=np.int64)
        ix = np.flatnonzero((nxt[dst]<cost[dst]) & (proposals==nxt[dst]))
        # Keep the lowest numbered winning arc to make ties deterministic.
        np.maximum.at(parents,dst[ix],len(w)-ix)
        trace.append(parents)
        last = int(dst[ix[0]])
        cost = nxt
    # A strict improvement on pass n uses n arcs. Any repeated vertex
    # encloses a negative walk, since removing a nonnegative section
    # would have given a walk no dearer on pass n-1.
    steps = []
    seen = {last:0}
    for parents in reversed(trace):
        assert parents[last]>0
        arc = int(len(w)-parents[last])
        assert int(dst[arc]) == last
        steps.append(arc)
        last = int(src[arc])
        if last in seen:
            cycle = list(reversed(steps[seen[last]:]))
            assert all(dst[a]==src[b] for a,b in zip(cycle,cycle[1:]+cycle[:1]))
            weight = sum(int(w[i]) for i in cycle)
            assert weight<0
            return dict(status="inconsistent",weight=weight,arcs=cycle,
                        readings=[edge_list[i//2] for i in cycle])
        seen[last] = len(steps)
    raise AssertionError("Missing negative cycle")


def repeat_examples():
    data = {}
    for kind in ["triangle","chain","diamond"]:
        candidates = []
        for a in FRESH:
            p = Path("spectra",f"{a}_{kind}.jsonl")
            if p.exists():
                candidates.extend(row for row in map(json.loads,p.read_text().splitlines())
                                  if "bands" in row and not row["blended"])
        if not candidates:
            continue
        example = min(candidates,key=lambda row:row["bands"]["4"][2])
        edges,_ = load(example["atom"])
        names = sorted({v for x in edges for v in x})
        example["states"] = [names[i] for i in example["vertices"]]
        example["predicted_nm"] = 1.e7*SCALE/example["predict"]
        data[kind] = example
    return data


def main():
    assert __debug__
    folder = Path("global")
    folder.mkdir(exist_ok=True)
    summary = ["element\tsubset\tlines\tk\tshared\tseparate"]
    for atom in FRESH+OLD:
        edges,_ = load(atom)
        freq = Counter(Fraction(row[0]) for row in edges.values())
        for unique in [False,True]:
            subset = "distinct" if unique else "all"
            items = [(e,r) for e,r in sorted(edges.items())
                     if r[1] and (not unique or freq[Fraction(r[0])]==1)]
            certs = {}
            for k in (1,2,4):
                a,b = (solve(items,split,k) for split in [False,True])
                assert a["status"]!="fits" or b["status"]=="fits"
                certs[k] = dict(shared=a,separate=b)
                summary.append(f"{atom}\t{subset}\t{len(items)}\t{k}\t{a['status']}\t{b['status']}")
            if items:
                (folder/f"{atom}_{subset}.json").write_text(json.dumps(certs,separators=(",",":"))+"\n")
    (folder/"summary.tsv").write_text("\n".join(summary)+"\n")
    (folder/"repeat.json").write_text(json.dumps(repeat_examples(),indent=1)+"\n")
    print("All potential and cycle certificates verified.")


if __name__=="__main__":
    main()
