"""Exploratory minimum contradiction and leave-wavelength-out intervals for C I."""
from fractions import Fraction
from pathlib import Path
import json

import numpy as np
from global_fit import solve
from spectra import load, interval, SCALE

W = Fraction("4038.1932")
K = 4


def network(items):
    vertices = sorted({v for e,r in items for v in e})
    ids = {v:i for i,v in enumerate(vertices)}
    arcs = []
    for (a,b),row in items:
        lo,hi = interval(row,K)
        i,j = ids[a],ids[b]
        arcs.extend([(i,j,hi),(j,i,-lo)])
    return ids,np.asarray(arcs,dtype=np.int64).T


def smallest(items,cap):
    # Exact-length walk DP. A shortest negative closed walk is simple,
    # since a repeated internal vertex would yield a shorter one.
    ids,(src,dst,w) = network(items)
    n = len(ids)
    stop = 2**60
    assert int(abs(w).max())*cap < stop//2
    costs = np.full((n,n),stop,dtype=np.int64)
    np.fill_diagonal(costs,0)
    atlas = [costs]
    minima = []
    for length in range(1,cap+1):
        nxt = np.full_like(costs,stop)
        # Row = destination, column = start.
        old = costs[src]
        np.minimum.at(nxt,dst,np.where(old==stop,stop,old+w[:,None]))
        best = int(nxt.diagonal().min())
        minima.append(None if best==stop else best)
        if best<0:
            start = int(np.argmin(nxt.diagonal()))
            v = start
            total = best
            arcs = []
            for prior in reversed(atlas):
                i = int(np.flatnonzero((dst==v)&(prior[src,start]+w==total))[0])
                arcs.append(i)
                total -= int(w[i])
                v = src[i]
            arcs.reverse()
            assert total==0 and start==v and len({j//2 for j in arcs})==length
            subset = [items[j//2] for j in arcs]
            assert solve(subset,False,K)["status"]=="inconsistent"
            assert solve(subset,True,K)["status"]=="fits"
            assert all(solve(subset[:j]+subset[j+1:],False,K)["status"]=="fits"
                       for j in range(length))
            return dict(minimum_weight_by_length=minima,arcs=arcs,readings=subset,
                        offset_coefficient=sum(1-2*(i%2) for i in arcs))
        atlas.append(nxt)
        costs = nxt
    raise AssertionError("Known negative cycle unavailable")


def upper(items,a,b):
    # Single-source shortest path from a. The remaining constraints fit.
    ids,(src,dst,w) = network(items)
    assert a in ids and b in ids
    stop = 2**60
    assert int(abs(w).max())*len(ids) < stop//2
    costs = np.full(len(ids),stop,dtype=np.int64)
    costs[ids[a]] = 0
    for _ in ids:
        nxt = costs.copy()
        np.minimum.at(nxt,dst,np.where(costs[src]==stop,stop,costs[src]+w))
        if np.array_equal(nxt,costs):
            break
        costs = nxt
    assert costs[ids[a]]==0
    # Distances attain the bound on this connected component.
    inside = costs[src]!=stop
    assert np.array_equal(inside,costs[dst]!=stop)
    assert np.all(costs[dst[inside]]<=costs[src[inside]]+w[inside])
    return None if costs[ids[b]]==stop else int(costs[ids[b]])


def main():
    assert __debug__
    items = [(e,r) for e,r in sorted(load("C")[0].items()) if r[1]]
    known = solve(items,False,K)
    result = smallest(items,len(known["arcs"]))
    # A balanced contradiction is invariant to any common additive offset.
    result["other_witness_offset_coefficient"] = sum(1-2*(i%2) for i in known["arcs"])
    absent = [t for t in items if Fraction(t[1][0])==W]
    train = [t for t in items if t not in absent]
    assert len(absent)==2 and solve(train,False,K)["status"]=="fits"
    records = []
    for t in absent:
        (a,b),row = t
        direct,back = upper(train,a,b),upper(train,b,a)
        assert (direct is None)==(back is None)
        fit = solve(train+[t],False,K)["status"]=="fits"
        lo,hi = interval(row,K)
        assert fit==(direct is None or max(lo,-back)<=min(hi,direct))
        records.append(dict(edge=[a,b],observation=row,observed_bounds=[lo,hi],
                            inferred_bounds=None if direct is None else [-back,direct],
                            inferred_nm=None if direct is None else
                                [1e7*SCALE/direct,1e7*SCALE/(-back)],fits_if_only_this_one_kept=fit))
    result["without_both"] = records
    Path("carbon.json").write_text(json.dumps(result,indent=1)+"\n")
    print("C I shortest contradiction and omitted wavelength bounds verified.")


if __name__=="__main__":
    main()
