"""Locked evaluator. Pairings are inferred only from the frozen design.
No energy-level numbers, calculated wavelengths, geometry or graph order as inputs.
"""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import csv
import json
import os

import numpy as np
from scipy.stats import binom

DATA = Path(os.environ["DATA_DIR"])
OUT = Path("out")
OUT.mkdir(exist_ok=True)
word = json.loads(Path("design.json").read_text())[-1]["word"]
assert sorted(map(abs,word)) == [1,2,3,4]
signs = np.zeros(4,dtype=int)
for j in word:
    signs[abs(j)-1] = 1 if j>0 else -1
# All two-plus/two-minus partitions, counting global reversal only once.
assert sum(signs) == 0
coefs = np.array([[1]+[1 if j==k else -1 for j in range(1,4)] for k in range(1,4)])
chosen = int(np.flatnonzero(np.all(coefs==signs*signs[0],axis=1)).item())
coefs = np.roll(coefs,-chosen,axis=0)
predict = -coefs[:,:3]*coefs[:,3:]


def errors(x):
    # Estimate all three candidate fourth values before revealing it.
    predictions = x[...,:3] @ predict.T
    return np.abs(predictions-x[...,3:4])


def wins(x):
    err = errors(x)
    return (err[...,0] < np.minimum(err[...,1],err[...,2])).sum(axis=-1)


def shuffle(x,rng):
    v = rng.permuted(x,axis=-1)
    assert np.array_equal(np.sort(x,axis=-1),np.sort(v,axis=-1))
    return v


def simulate(seed):
    rng = np.random.default_rng(seed)
    shape = (128,32,4)
    # Vertices have quantized coordinates in independent random panels.
    # The smooth rival interpolates exactly the same samples at (0,0),
    # (0,1), (1,0), (1,1) on a plane with no discrete edge mechanism.
    a,b,c,d = rng.integers(0,1001,size=shape).T
    latent = (np.array([c-a,d-a,c-b,d-b]).T+4000)
    intercept,slope1,slope2 = c-a,d-c,a-b
    cont = 4000+np.array([intercept,intercept+slope1,intercept+slope2,
                         intercept+slope1+slope2]).T
    assert np.array_equal(latent,cont)
    z = rng.normal(size=shape)
    results = {}
    rows = []
    def score(name,x):
        h = wins(x)
        p = binom.sf(h-1,x.shape[1],1/3)
        results[name] = dict(panels=len(h),hits=int(np.sum(p<=0.01)),wins=int(h.sum()))
        rows.append(h)
    for sigma in [5,100,500]:
        noise = np.rint(sigma*z).astype(np.int64)
        x = latent + noise
        assert np.array_equal(x,cont+noise)
        y = shuffle(x,rng)
        # The free model is a mixture of continuous noisy observations
        # assigned exchangeably within each block then identically rounded.
        score(f"edges_{sigma}",x)
        score(f"continuous_additive_{sigma}",cont+noise)
        score(f"exchangeable_{sigma}",y)
        mask = (rng.random((128,32,1))<0.5)
        score(f"half_scrambled_{sigma}",np.where(mask,y,x))
    # A nonlinear edge law on the same vertices and smoothly curved
    # additive alternatives lie outside the proof of the linear rule.
    score("squared_edge",latent**2)
    score("independent_continuous",rng.lognormal(size=shape))
    np.savetxt(OUT/f"panels_{seed}.tsv", np.column_stack(rows), delimiter="\t",
               header="\t".join(results), fmt="%d")
    return results


def parse(atom):
    # Use line classifications solely as categorical identifiers.
    edges = {}
    with open(DATA/f"{atom}I_lines.csv",newline="") as f:
        it = csv.DictReader(f)
        assert it.fieldnames[0]=="obs_wl_vac(nm)"
        for row in it:
            def cell(k):
                return row[k].strip('=" ')
            w = cell("obs_wl_vac(nm)")
            u,v = [tuple(cell(col+"_"+s) for col in ("conf","term","J")) for s in "ik"]
            if not w or not all(u+v) or u==v:
                continue
            assert (u,v) not in edges
            edges[u,v] = (w,cell("line_ref"))
    return edges


def panels(edges):
    # Greedy packing uses identities only. Neither wavelength nor source
    # frequency nor numerical level values enter ordering or selection.
    out = defaultdict(set)
    for u,v in edges:
        out[u].add(v)
    used = set()
    rows = []
    for a,b in combinations(sorted(out),2):
        if a in used or b in used:
            continue
        available = sorted((out[a] & out[b])-used-{a,b})
        if len(available)<2:
            continue
        c,d = available[:2]
        rows.append(((a,c),(a,d),(b,c),(b,d)))
        used.update((a,b,c,d))
    assert len(used)==4*len(rows)
    return rows


def report(x):
    n = len(x)
    k = int(wins(x))
    p = float(binom.sf(k-1,n,1/3)) if n else 1.
    return dict(n=n,wins=k,conditional_tail=p,reject_exchangeability=p<=0.005,
                median_abs_error_cm_inv=(np.median(errors(x),axis=0)/1e6).tolist() if n else None)


def grouped(err,refs):
    # Merge all panels connected by any common line reference. Keep
    # the observed edge values, apply one common rotation per component.
    groups = []
    for i,r in enumerate(refs):
        idx = [j for j,(s,_) in enumerate(groups) if s & r]
        ids = [i]
        for j in reversed(idx):
            s,t = groups.pop(j)
            r = r | s
            ids.extend(t)
        groups.append((r,ids))
    dist = Counter({0:1})
    for _,ix in groups:
        h = [int(np.sum(np.all(err[ix,k,None] < err[ix][:,[(k+1)%3,(k+2)%3]],axis=1))) for k in range(3)]
        new = Counter()
        for t,w in dist.items():
            for v in h:
                new[t+v]+=w
        dist = new
    observed = int((err[:,0]<err[:,1:].min(axis=1)).sum())
    return dict(groups=len(groups),sizes=[len(ix) for _,ix in groups],
                tail=sum(w for t,w in dist.items() if t>=observed)/sum(dist.values()))


def real(atom):
    e = parse(atom)
    panels0 = panels(e)
    raw = []
    seen = Counter(w for w,_ in e.values())
    refs,distinct,freqs = [],[],[]
    for panel in panels0:
        wl = [e[k][0] for k in panel]
        source = [e[k][1] for k in panel]
        # Finite grid in units of 10^-6 reciprocal centimetres.
        y = [round(1.e13/float(w)) for w in wl]
        raw.append([[[list(a),list(b)] for a,b in panel],wl,source,y])
        freqs.append(y)
        distinct.append(all(seen[w]==1 for w in wl))
        refs.append(set(source))
    x = np.asarray(freqs,dtype=np.int64).reshape(-1,4)
    (OUT/f"{atom}_edges.jsonl").write_text("".join(json.dumps(r,separators=(",",":"))+"\n" for r in raw))
    rng = np.random.default_rng(731117)
    null = shuffle(np.repeat(x[None],1024,axis=0),rng)
    nullwins = wins(null)
    np.savetxt(OUT/f"{atom}_shuffles.tsv",nullwins,fmt="%d")
    return dict(classified_observed=len(e),primary=report(x),no_duplicate_wavelength=report(x[distinct]),
                by_reference=grouped(errors(x),refs),
                shuffled_mean_wins=float(nullwins.mean()),
                shuffled_calls=int(np.sum(binom.sf(nullwins-1,len(x),1/3)<=0.005)),
                alternative_wins=[int(np.sum(np.all(errors(x)[:,k,None] <
                    errors(x)[:,[(k+1)%3,(k+2)%3]],axis=1))) for k in range(3)])


if __name__=="__main__":
    assert __debug__
    summary = {str(s):simulate(s) for s in (731021,731063)}
    summary.update({atom:real(atom) for atom in ["H","Fe"]})
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k in ("H","Fe")}))
