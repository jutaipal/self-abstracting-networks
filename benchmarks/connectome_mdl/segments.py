"""Run SAN's price-sensitive polynomial translator on every edge in small pieces."""
import argparse
from collections import Counter
from functools import lru_cache
from fractions import Fraction
import gzip
import json
from math import log
from pathlib import Path
import time

import numpy as np

from packet import decode
from san.hasa.math_graph_projector import project_graph_to_math
from san.hasa.polynomial_codec import expand_polynomial, program_parts, decode_program
from san.hasa.polynomial_graph import compile_polynomial, _emit
from sources import load
from translate import balanced, port, audit

PRICES = (.25, 1., 2., 4.)


def groups(model):
    # Each segment covers a dense rectangle with <=2 senders and <=2 receivers.
    for i,k,r,js,gains in model.factors:
        order = sorted(zip(gains,js,strict=True))
        for h in range(0,len(order),2):
            side = tuple(j for _,j in order[h:h+2])
            yield (side,(i,k)) if model.transposed else ((i,k),side)
    residual = model.residual.T if model.transposed else model.residual
    for j,row in enumerate(residual.T):
        senders = sorted(map(int,np.flatnonzero(row)), key=lambda i:int(row[i]))
        for h in range(0,len(senders),2):
            yield tuple(senders[h:h+2]),(j,)


def key_for(w, rows, cols):
    return tuple(int(w[i,j]) if i>=0 and j>=0 else 0
                 for i in rows+(-1,)*(2-len(rows)) for j in cols+(-1,)*(2-len(cols)))


def unpack(graph):
    terms = expand_polynomial(graph)
    keys = [tuple(int(t in (i,j+2)) for t in range(4))
            for i in range(2) for j in range(2)]
    assert set(terms).issubset(keys)
    return tuple(terms.get(k,Fraction()) for k in keys)


@lru_cache(maxsize=None)
def compile_piece(values):
    raw = _emit(balanced(("mul",port(h//2,v),port(2+h%2))
                          for h,v in enumerate(values) if v),4)
    ref = np.array(values).reshape(2,2)
    probes = np.array([[int(t in (i,j+2)) for t in range(4)]
                       for i in range(2) for j in range(2)])
    prices = {}
    for p in PRICES:
        result = compile_polynomial(raw,graph_weight=p,math_weight=1.,temperature=4.,
                                    max_orders=4,language="native")
        graph = decode_program(result.code)
        assert unpack(graph) == values
        fn, expr = project_graph_to_math(graph)
        np.testing.assert_allclose(fn(probes).reshape(2,2),ref,rtol=0.,atol=1e-12)
        chosen = result.chosen
        row = dict(g=chosen.graph_bits,m=chosen.math_bits,route=chosen.method,
                   expression=expr,code=result.code,expected_g=result.expected_graph_bits)
        if p==1.:
            # Differentiate the actual finite catalogue, holding the options fixed.
            g = np.array([program_parts(decode_program(s))[1] for s in result.probabilities])
            prob = np.array(list(result.probabilities.values()))
            slope = -log(2)/4*(prob @ (g-result.expected_graph_bits)**2)
            def expected(delta):
                q = prob*np.exp2(-delta*g/4)
                return (q@g)/q.sum()
            diff = (expected(1e-5)-expected(-1e-5))/2e-5
            np.testing.assert_allclose(slope,diff,rtol=1e-6,atol=1e-7)
            row.update(gradient=float(slope),finite_difference=float(diff))
        prices[p] = row
    return prices


def grouped_graph(w):
    # Strong algebraic baseline. Factor equal synapse counts within each output.
    n = len(w)
    outputs = []
    for j,col in enumerate(w.T):
        js = np.flatnonzero(col)
        if not len(js):
            continue
        sums = []
        for gain in np.unique(col[js]):
            body = balanced(port(i) for i in js[col[js]==gain])
            sums.append(body if gain==1 else ("scale",int(gain),body))
        outputs.append(("mul",balanced(sums),port(n+j)))
    return _emit(balanced(outputs),2*n)


def run_one(name,folder,dest):
    ids,w = load(folder,name)
    start = time.monotonic()
    model = decode((dest/f"{name}_mixed.cgm").read_bytes())
    assert ids == model.ids
    seen = np.zeros_like(w)
    histogram = Counter()
    for rows,cols in groups(model):
        key = key_for(w,rows,cols)
        assert sum(v!=0 for v in key)==len(rows)*len(cols)
        for i in rows:
            for j in cols:
                assert not seen[i,j]
                seen[i,j] = 1
        histogram[key] += 1
    np.testing.assert_array_equal(seen,w>0)
    catalogue = [(key,n,compile_piece(key)) for key,n in sorted(histogram.items())]
    result = dict(segments=sum(histogram.values()),distinct=len(histogram),
                  edges=int(seen.sum()),wrong_coefficients=0,prices={})
    for p in PRICES:
        result["prices"][str(p)] = dict(
            local_g=sum(n*r[p]["g"] for k,n,r in catalogue),
            local_m=sum(n*r[p]["m"] for k,n,r in catalogue),
            expected_local_g=sum(n*r[p]["expected_g"] for k,n,r in catalogue),
            changed_from_neutral=sum(n for k,n,r in catalogue if r[p]["code"]!=r[1.]["code"]))
    result["slope_at_one"] = sum(n*r[1.]["gradient"] for k,n,r in catalogue)
    result["finite_difference"] = sum(n*r[1.]["finite_difference"] for k,n,r in catalogue)
    result["grouped_whole"] = audit(grouped_graph(w),w)
    (dest/f"{name}_segments.json").write_text(json.dumps(result,indent=2)+"\n")
    raw = "".join(json.dumps(row,separators=(",",":"))+"\n" for row in catalogue)
    (dest/f"{name}_rules.jsonl.gz").write_bytes(gzip.compress(raw.encode(),mtime=0))
    print(name,result, round(time.monotonic()-start,2),"s",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder",type=Path)
    ap.add_argument("dest",type=Path)
    args = ap.parse_args()
    for name in ("worm","fly","gap","all"):
        run_one(name,args.folder,args.dest)
