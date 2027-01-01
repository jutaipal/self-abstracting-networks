"""Test one observed multigraph. No access to the catalogue or hidden pair."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from discover import vac, library, signs
from prepare import add, path, dump


def incidence(edges, weights):
    """Return oriented incidence B, fundamental cycles C, and ordered nodes."""
    nodes = sorted({v for pair in edges for v in pair})
    index = {v:i for i,v in enumerate(nodes)}
    B = np.zeros((len(edges), len(nodes)), dtype=np.int32)
    forest = defaultdict(list)
    cycles = []
    pos, neg = weights
    for i,(a,b) in enumerate(edges):
        B[i,index[a]] += neg
        B[i,index[b]] += pos
        route = path(forest,a,b)
        if route is None:
            add(forest,a,b,i+1)
        else:
            c = np.zeros(len(edges), dtype=np.int32)
            c[i] = pos
            for k in route:
                c[abs(k)-1] = neg if k>0 else pos
            cycles.append(c)
    C = np.asarray(cycles, dtype=np.int32).reshape(-1,len(edges))
    assert not (C @ B).any()
    return B,C,nodes


def key(x):
    """Canonical signed signature up to reversal. Nonzero entries have modulus one."""
    nz = np.flatnonzero(x)
    if not len(nz):
        return None
    assert np.max(np.abs(x)) == 1
    return tuple(map(int,x if x[nz[0]]>0 else -x))


def signatures(edges, C):
    # Each occurrence of a vertex is independently assignable, even for a self edge.
    columns = defaultdict(list)
    lines, splits = defaultdict(set), defaultdict(set)
    for j,(a,b) in enumerate(edges):
        if (s:=key(C[:,j])) is not None:
            lines[s].add(j)
            columns[a].append(-C[:,j])
            columns[b].append(C[:,j])
    for v,cols in columns.items():
        assert not np.sum(cols, axis=0).any()
        # Touching only bridges has no effect. Complement gives the reverse sign.
        k = len(cols)-1
        if k > 20:
            raise ValueError('Exhaustive search limited to 21 active incidences per vertex')
        bits = (np.arange(1,1<<k)[:,None] >> np.arange(k)) & 1
        for x in np.unique(bits @ np.asarray(cols[:-1]), axis=0):
            if (s:=key(x)) is not None:
                splits[s].add(v)
    assert lines.keys() <= splits.keys()
    return lines,splits


def topology(edges):
    # If the original graph was simple, every new duplicate involves the merger.
    groups = Counter(tuple(sorted(pair)) for pair in edges)
    constraints = [set(t) for t,n in groups.items() if n>1 or t[0]==t[1]]
    possible = set.intersection(*constraints) if constraints else set()
    return len(constraints), next(iter(possible)) if len(possible)==1 else ''


def coordinate(rows, fn):
    air, err = np.array([r[2:] for r in rows],float).T
    def wn(x):
        w = vac(x)
        val = 1e7 * fn(-1.,w)
        np.testing.assert_allclose(val, 1e7/w, rtol=1e-14)
        return val
    return wn(air), (wn(air-err)-wn(air+err))/2


class Model:
    def __init__(self, edges, sig, weights=(1,-1)):
        self.B,self.C,self.nodes = incidence(edges, weights)
        self.lines,self.splits = signatures(edges,self.C)
        self.keys = sorted(self.splits)
        self.cut = float(chi2.ppf(.99, len(self.C))) if self.keys else 0.
        assert np.all(sig>0)
        A = self.C*sig
        self.L = np.linalg.cholesky(A@A.T)
        self.unit = np.empty((0,len(self.C)))
        if self.keys:
            directions = np.linalg.solve(self.L, np.array(self.keys).T).T
            self.unit = directions/np.linalg.norm(directions,axis=1)[:,None]

    def whiten(self, y):
        return np.linalg.solve(self.L,self.C@y)

    def decide(self, z, scale):
        q = float(z@z)
        limit = self.cut*scale**2
        if not self.keys:
            return 'consistent','','',0,0,q,q
        # Compute residual norms directly, avoiding cancellation at large separation.
        miss = z - (self.unit@z)[:,None]*self.unit
        dist = np.einsum('ij,ij->i',miss,miss)
        best = int(np.argmin(dist))
        forced = min(self.splits[self.keys[best]])
        accepted = [self.keys[i] for i in np.flatnonzero(dist<=limit)]
        faults = set().union(*(self.lines.get(k,()) for k in accepted))
        nodes = set().union(*(self.splits[k] for k in accepted))
        if q<=limit:
            reason = 'consistent'
        elif faults:
            reason = 'line_possible'
        elif len(nodes)==1:
            reason = 'located'
        elif nodes:
            reason = 'several_nodes'
        else:
            reason = 'no_fit'
        call = next(iter(nodes)) if reason=='located' else ''
        return reason, call, forced, len(faults),len(nodes),q,float(dist[best])


def score(rows, fn, weights):
    edges = [tuple(r[:2]) for r in rows]
    y,sig = coordinate(rows,fn)
    model = Model(edges,sig,weights)
    z = model.whiten(y)
    for scale in (1,3):
        why,call,forced,faults,nodes,q,d = model.decide(z,scale)
        yield (scale, len(model.C),len(model.keys), *topology(edges), why, call,
               forced, faults,nodes, '%.9g'%q, '%.9g'%d, '%.9g'%(model.cut*scale**2))


def diagnose(folder,out):
    fn,_ = library()
    weights = signs()
    assert weights == (1,-1)
    table = [['case','scale','df','directions','repeated_or_self','topology','status',
              'call','forced','possible_lines','possible_nodes','chi2_null','chi2_best','limit']]
    for f in sorted(folder.glob('*.csv')):
        with f.open() as stream:
            rows = list(csv.reader(stream))
        table.extend((f.stem,*row) for row in score(rows,fn,weights))
    out.mkdir(parents=True, exist_ok=True)
    dump(out,'decisions.csv',table)


if __name__ == '__main__':
    diagnose(*map(Path,sys.argv[1:]))
