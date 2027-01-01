"""Post hoc. Test whether cross-output sharing adds to within-output grouping."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from time import monotonic

from packet import decode
from search import search, select
from sources import load
from translate import _emit, audit, balanced, port, program_parts


def group(terms):
    weights = defaultdict(list)
    for i,g in sorted(terms):
        weights[g].append(port(i))
    result = []
    for g,xs in sorted(weights.items()):
        body = balanced(xs)
        result.append(body if g==1 else ("scale",int(g),body))
    return balanced(result)


def joined(w, path, count):
    n = len(w)
    residual = w.copy()
    factors = []
    for a,b,r,start,k,_,_ in path.entries[:count].tolist():
        targets = path.targets[start:start+k][::-1]
        js = targets//256
        gs = targets%256
        pair = list(zip((a,b),path.ratios[r],strict=True))
        other = list(zip(js.tolist(),gs.tolist(),strict=True))
        if path.transposed:
            residual[js,a] = residual[js,b] = 0
            left,right = other,pair
        else:
            residual[a,js] = residual[b,js] = 0
            left,right = pair,other
        factors.append(("mul",group(left),group((n+j,g) for j,g in right)))
    rows = []
    for j,col in enumerate(residual.T):
        js = col.nonzero()[0]
        if len(js):
            rows.append(("mul",group((int(i),int(col[i])) for i in js),port(n+j)))
    return _emit(balanced(rows+factors),2*n)


def run_one(name, folder, dest):
    ids,w = load(folder,name)
    assert decode((dest/f"{name}_mixed.cgm").read_bytes()).ids == ids
    paths = search(w)
    ledger = []
    seen = set()
    for weight in (.25,1.,1.125,1.25,1.5,2.):
        p,k = select(paths,weight)
        if (p.transposed,k) in seen:
            continue
        seen.add((p.transposed,k))
        g = joined(w,p,k)
        _,gb,mb = program_parts(g)
        ledger.append(dict(source_price=weight,transpose=p.transposed,count=k,
                           graph_bits=gb,math_bits=mb,bits=gb+mb))
    old = json.loads((dest/f"{name}_segments.json").read_text())
    assert ledger[0]["bits"] == old["grouped_whole"]["total_bits"]
    best = min(ledger,key=lambda r:r["bits"])
    graph = joined(w,paths[int(best["transpose"])],best["count"])
    score = audit(graph,w,dest/f"{name}_compact.math.gz")
    assert score["total_bits"] == best["bits"]
    result = dict(candidates=ledger,winner=best,audit=score)
    (dest/f"{name}_combined.json").write_text(json.dumps(result,indent=2)+"\n")
    print(name,ledger[0],best,flush=True)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("dest",type=Path)
    args = ap.parse_args()
    for name in ("worm","fly","gap","all"):
        start = monotonic()
        run_one(name,args.folder,args.dest)
        print(round(monotonic()-start,2),"seconds",flush=True)
