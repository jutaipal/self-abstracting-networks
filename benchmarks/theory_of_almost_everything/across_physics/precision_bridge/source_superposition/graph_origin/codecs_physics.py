"""Compilers for identical tasks and a common primitive set. No test scores here."""
from collections import Counter
from functools import lru_cache
from itertools import permutations,product
from json import loads
from decoder import PORTS,OPS,VOC,FAMILY,GROUPS,SIZES,width,partition,Reader
from terrain import OUT,SEEDS,save,dump


def binary(x,k):
    if not 0<=x<2**k:
        raise ValueError("integer does not fit")
    return format(x,"0"+str(k)+"b") if k else ""


def gamma(n):
    return "0"*(n.bit_length()-1)+format(n,"b")


def translator(record):
    def term(t):
        if isinstance(t,int):
            return "0"+binary(t,1)
        assert t[0]=="d"
        return "1"+term(t[1])+term(t[2])
    t = record["translation"]
    # Value names and operation slots are public (v0..4 and j,k).
    pairs = dict(zip(t["labels"],t["maps"][0]))
    perm = tuple(pairs["v"+str(i)] for i in range(5))
    return "".join(term(t["terms"][s]) for s in ("j","k"))+binary(list(permutations(range(5))).index(perm),7)


def node_order(roots):
    seen = Counter()
    def walk(t):
        if isinstance(t,tuple):
            for child in t[1:]:
                walk(child)
            seen[t] += 1
    for t in roots:
        walk(t)
    return seen


def tok(t,price):
    if not price:
        return binary(VOC.index(t),5)
    if t in OPS:
        return "0"+binary(OPS.index(t),3)
    return "11" if t=="ref" else "10"+binary(PORTS.index(t),4)


def inline(t,price,defs):
    if t in defs:
        return tok("ref",price)+binary(defs.index(t),width(len(defs)))
    if isinstance(t,str):
        return tok(t,price)
    return tok(t[0],price)+"".join(inline(c,price,defs) for c in t[1:])


@lru_cache(None)
def block(roots,method,price):
    seen = node_order(roots)
    if method=="graph":
        slots = list(PORTS)
        code = gamma(len(seen)+1)
        for t in seen:
            code += binary(OPS.index(t[0]),3)
            code += "".join(binary(slots.index(c),width(len(slots))) for c in t[1:])
            slots.append(t)
        return code+"".join(binary(slots.index(t),width(len(slots))) for t in roots)
    if method=="math":
        return "".join(inline(t,price,()) for t in roots)
    repeats = [t for t in seen if seen[t]>1]
    def common(flags):
        defs = []
        code = gamma(1+sum(flags))
        for t,flag in zip(repeats,flags):
            if flag:
                code += inline(t,price,defs)
                defs.append(t)
        return code+"".join(inline(t,price,defs) for t in roots)
    return min((common(s) for s in product((0,1),repeat=len(repeats))),key=len)


def formulae(record,rule,indexed):
    # Lower the frozen primary result. Explicit checks prevent accidentally
    # sending this compiler's restricted vocabulary for a different outcome.
    assert rule["convention"]==[1,1,1,1,0,0] and rule["readout"]=="cos"
    roots = {"Q":("cos","x"),"force":("inv",("sq","r"))}
    # Added assumptions for the full suite, not found in graph discovery.
    roots.update(G=("sqrt","z"),C=("cos",("mul","x",("sqrt","z"))))
    masks = ""
    for key,n in SIZES.items():
        if n==2:
            vector = [1,-1]  # definition of a two-path query
        else:
            vector, = record["cases"][f"ring{n//2}"]["basis"]
        assert set(vector)=={-1,1} and sum(vector)==0
        def diff(a,b):
            return ("sub",("inv",a),("inv",b))
        if indexed:
            masks += "".join(str(int(k>0)) for k in vector)
            spatial = ("sum",diff("a","b"))
        else:
            plus = ["r"+str(i) for i,w in enumerate(vector) if w>0]
            minus = ["r"+str(i) for i,w in enumerate(vector) if w<0]
            chunks = [diff(a,b) for a,b in zip(plus,minus)]
            spatial = chunks[0]
            for part in chunks[1:]:
                spatial = ("add",spatial,part)
        roots[key] = ("cos",("mul",("mul",("mul","m","M"),"t"),spatial))
    return masks,roots


def packet(record,rule,method,indexed,full,price,policy):
    masks,roots = formulae(record,rule,indexed)
    bridge = translator(record)
    header = "".join([str(price),str(full),binary(FAMILY.index(method),2),
                      binary(GROUPS.index(policy),2),str(indexed),"1"])
    payload = ""
    for keys in partition(full,policy):
        group = [roots[k] for k in keys]
        if indexed:
            group = list(dict.fromkeys(group))
        payload += block(tuple(group),method,price)
    bits = header+bridge+masks+payload
    decoded,_,_ = Reader(bits).read()
    assert decoded=={k:roots[k] for g in partition(full,policy) for k in g}
    return bits,len(bridge),len(masks),len(payload)


def main():
    data = loads((OUT/"invariants.json").read_text())
    rules = loads((OUT/"rules.json").read_text())
    results,bitstrings = [],{}
    for seed in SEEDS:
        for full,price,method,policy,indexed in product((0,1),(0,1),FAMILY,GROUPS,(0,1)):
            info = data[str(seed)]
            bits,fee,masks,body = packet(info,rules[str(seed)]["primary"],method,indexed,full,price,policy)
            key = str(len(results))
            bitstrings[key] = bits
            results.append(dict(id=key,seed=seed,full=full,price=price,method=method,policy=policy,
                     indexed=indexed,header=8,translation=fee,assignments=masks,body=body,total=len(bits)))
    dump("packets.json",bitstrings)
    save("lengths.tsv",results)


if __name__=="__main__":
    main()
