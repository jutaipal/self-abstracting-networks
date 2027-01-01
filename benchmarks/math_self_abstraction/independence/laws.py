"""Exhaust two laws on a small term graph. Pass checked assumptions to H-ASA."""
import sys
import json
from collections import deque, Counter
from itertools import product
from math import comb, factorial
from pathlib import Path
import importlib.util


def operation_tables():
    counts, first = Counter(), {}
    for table in product(range(2), repeat=4):
        def op(x,y):
            return table[2*x+y]
        a = all(op(op(i,j),k)==op(i,op(j,k)) for i,j,k in product(range(2), repeat=3))
        c = all(op(i,j)==op(j,i) for i,j in product(range(2), repeat=2))
        key = ("A" if a else "-")+("C" if c else "-")
        counts[key] += 1
        first.setdefault(key, table)
    assert set(counts)=={"AC","A-","-C","--"}
    return dict(counts=counts, witnesses=first)


def frames(path):
    spec = importlib.util.spec_from_file_location("frame_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    def case(assumptions):
        rs = {str(i):mod.ProofRoute(str(i), "identity", req, 0., 0.)
              for i, req in enumerate(assumptions)}
        n, labels, _, edges, _ = mod.analyze_fixed_routes(rs)
        return dict(n=n, assignments=labels, conflicts=edges)
    compatible = case([{"assoc":True},{"comm":True}])
    conflict = case([{"assoc":True},{"assoc":False}])
    assert (compatible["n"], conflict["n"])==(1,2)
    return dict(compatible=compatible, conflict=conflict)


def edges(t):
    """Even edit 2i swaps the ith node, odd 2i+1 rotates the ith internal edge."""
    if isinstance(t, int):
        return [], []
    x,y = t
    swaps, turns = [(y,x)], []
    if isinstance(x, tuple):
        (a,b) = x
        turns.append((a,(b,y)))
    if isinstance(y, tuple):
        (a,b) = y
        turns.append(((x,a),b))
    for i, branch in enumerate(t):
        s, r = edges(branch)
        def put(v):
            return (v,y) if i==0 else (x,v)
        swaps.extend(map(put,s))
        turns.extend(map(put,r))
    return swaps, turns


def actions(t):
    s,r = edges(t)
    out = [None]*(len(s)+len(r))
    out[::2],out[1::2] = s,r
    return out


def closure(starts, allowed):
    paths = dict(starts)
    todo = deque(paths)
    while todo:
        t = todo.popleft()
        for i, nxt in enumerate(actions(t)):
            if i%2 in allowed and nxt not in paths:
                paths[nxt] = paths[t]+(i,)
                todo.append(nxt)
    return paths


def graph(n):
    start = 0
    for k in range(1,n):
        start = (start,k)
    base = {start:()}
    a,c = closure(base,[1]),closure(base,[0])
    once = set(closure(a,[0])) | set(closure(c,[1]))
    paths = closure(base,[0,1])
    shapes = comb(2*n-2,n-1)//n
    assert len(a)==shapes and len(c)==2**(n-1) and len(paths)==factorial(n)*shapes
    return start, paths, dict(assoc=len(a), comm=len(c), either=len(set(a)|set(c)),
                              at_most_one_switch=len(once), mixed=len(paths))


def pack(seq, pair, base):
    out, i = [],0
    while i<len(seq):
        if seq[i:i+2]==pair:
            out.append(base)
            i+=2
        else:
            out.append(seq[i])
            i+=1
    return out


def evaluate(start, paths, pair, q):
    steps, saved = 0,0
    count = len(paths)
    histogram = Counter()
    for goal, path in paths.items():
        encoded = pack(path,pair,q)
        expanded = tuple(j for i in encoded for j in (pair if i==q else (i,)))
        assert path==expanded and len(path)<256
        state = start
        for move in expanded:
            state = actions(state)[move]
        assert state==goal
        steps += len(path)
        saved += len(path)-len(encoded)
        histogram[len(path)] += 1
    # Common 1-bit flag and 8-bit length per proof. One 5-bit definition.
    # The training alphabet has 5 symbols. The test alphabet has 7.
    h = 1+8*count
    return dict(length_histogram=histogram, steps=steps, calls=saved,
                flat_bits=h+steps*3, packed_bits=h+5+3*(steps-saved),
                radix_flat_bits=h+(q**steps-1).bit_length(),
                radix_packed_bits=h+5+((q+1)**(steps-saved)-1).bit_length())


if __name__=="__main__":
    tables = operation_tables()
    src, train, counts = graph(4)
    candidates = list(product(range(5), repeat=2))
    gains = {p:sum(len(t)-len(pack(t,p,5)) for t in train.values()) for p in candidates}
    best = max(candidates,key=gains.get)
    same = max((p for p in candidates if p[0]%2==p[1]%2),key=gains.get)
    cross = max((p for p in candidates if p[0]%2!=p[1]%2),key=gains.get)
    test_start, test, totals = graph(5)
    data = dict(tables=tables, frames=frames(sys.argv[1]), train=counts, test=totals,
                gain_table=[[i,j,v] for (i,j),v in gains.items()], pair=best, same=same,
                training=evaluate(src,train,best,5),
                held_out=evaluate(test_start,test,best,7),
                cross_pair=cross, cross_law=evaluate(test_start,test,cross,7),
                same_law=evaluate(test_start,test,same,7))
    Path(sys.argv[2]).write_text(json.dumps(data,indent=2)+"\n")
