"""Whole-map SAN graph -> math. Independently read the emitted text over integers."""
import argparse
import ast
from collections import Counter
import gc
import gzip
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from packet import decode
from san.hasa.math_graph_projector import project_graph_to_math
from san.hasa.polynomial_graph import _emit
from san.hasa.polynomial_codec import program_parts, decode_program
from sources import load


def balanced(terms):
    nodes = list(terms)
    if not nodes:
        return ("const",0)
    while len(nodes)>1:
        nodes = [("add",a,b) for a,b in zip(nodes[::2],nodes[1::2])]+(nodes[-1:] if len(nodes)%2 else [])
    return nodes[0]


def port(i, gain=1):
    var = ("var",int(i))
    return var if gain==1 else ("scale",int(gain),var)


def as_graph(w, model=None):
    """Graph of the scalar bilinear form. Select a receiver by setting z=e_j."""
    n = len(w)
    if model is None:
        residual = w
    else:
        residual = model.residual.T if model.transposed else model.residual
    terms = []
    for j,row in enumerate(residual.T):
        js = np.flatnonzero(row)
        if len(js):
            terms.append(("mul",balanced(port(i,row[i]) for i in js), port(n+j)))
    if model is not None:
        ratios = model.coefficients()
        for a,b,r,js,gs in model.factors:
            off = n if model.transposed else 0
            pair = balanced([port(a+off,ratios[r][0]),port(b+off,ratios[r][1])])
            group = balanced(port(j+n-off,g) for j,g in zip(js,gs,strict=True))
            terms.append(("mul",group,pair) if off else ("mul",pair,group))
    return _emit(balanced(terms), 2*n)


def recover(expression, n):
    """Parse only positive integer literals, xN, +, * and parentheses. No eval."""
    def walk(t):
        if isinstance(t,ast.Constant) and type(t.value) is int and t.value>=0:
            return {(): t.value} if t.value else {}
        if isinstance(t,ast.Name) and t.id.startswith("x") and t.id[1:].isdigit():
            k = int(t.id[1:])
            if k >= 2*n:
                raise ValueError("unbound port")
            return {(k,): 1}
        if not isinstance(t,ast.BinOp):
            raise ValueError("outside reader grammar")
        a,b = walk(t.left),walk(t.right)
        if isinstance(t.op,ast.Add):
            for key,v in b.items():
                a[key] = a.get(key,0)+v
            return a
        if not isinstance(t.op,ast.Mult):
            raise ValueError("outside reader grammar")
        p = {}
        for ka,x in a.items():
            for kb,y in b.items():
                key = tuple(sorted(ka+kb))
                if len(key)>2:
                    raise ValueError("higher degree term")
                p[key] = p.get(key,0)+x*y
        return p
    poly = walk(ast.parse(expression,mode="eval").body)
    w = np.zeros((n,n),dtype=np.int64)
    for (i,j),v in poly.items():
        if not i<n<=j:
            raise ValueError("not bilinear in the two sets of ports")
        w[i,j-n] = v
    return w


def audit(graph, w, save=None):
    code,g,m = program_parts(graph)
    decoded = decode_program(code)
    fn, expression = project_graph_to_math(decoded)
    # Check both the actual exported math and the callable. They use different paths.
    np.testing.assert_array_equal(recover(expression,len(w)),w)
    probes = np.random.default_rng(270102).integers(-17,18,(8,len(w)*2))
    x,z = np.split(probes,2,axis=1)
    np.testing.assert_array_equal(fn(probes),((x@w)*z).sum(axis=1))
    data = expression.encode("ascii")
    if save:
        save.write_bytes(gzip.compress(data,mtime=0))
    return dict(nodes=len(graph.nodes), operations=dict(Counter(t.op for t in graph.nodes)),
                graph_bits=g,math_bits=m,total_bits=g+m,code_sha256=sha256(code.encode()).hexdigest(),
                characters=len(data),expression_sha256=sha256(data).hexdigest(),
                cells_checked=int(w.size),wrong_coefficients=0,wrong_probes=0)


def run_one(name, folder, dest):
    ids,w = load(folder,name)
    report = {}
    for mode in ("direct","neutral","mixed"):
        start = time.monotonic()
        model = None
        if mode!="direct":
            model = decode((dest/f"{name}_{mode}.cgm").read_bytes())
            assert model.ids == ids
        report[mode] = audit(as_graph(w,model),w,
                             dest/f"{name}.math.gz" if mode=="mixed" else None)
        print(name, mode, report[mode]["total_bits"],"bits",round(time.monotonic()-start,2),"s",flush=True)
        gc.collect()
    (dest/f"{name}_ports.txt").write_text("\n".join(ids)+"\n")
    report["price_choice"] = {str(p):min(("direct","neutral","mixed"),
                                 key=lambda m:(p*report[m]["graph_bits"]+report[m]["math_bits"],
                                               report[m]["total_bits"]))
                              for p in (.25,1,2,4)}
    (dest/f"{name}_translation.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("dest",type=Path)
    args = parser.parse_args()
    for name in ("worm","fly","gap","all"):
        run_one(name,args.folder,args.dest)
