"""Induce alternate local languages from repeated subexpressions with free arguments."""
from collections import Counter
from functools import lru_cache
from itertools import product,combinations
from meta_reader import HOLE,holes,width
from codecs_physics import binary,tok,node_order


@lru_cache(None)
def fragments(t):
    # Keep or cut every child recursively. Different cuts are different parameters.
    if isinstance(t,str):
        return (HOLE,t)
    ans = [HOLE]
    for args in product(*(fragments(u) for u in t[1:])):
        if sum(holes(a) for a in args)<=2:
            ans.append((t[0],*args))
    return tuple(ans)


@lru_cache(None)
def arguments(p,t):
    if p==HOLE:
        return (t,)
    if isinstance(p,str) or isinstance(t,str):
        return () if p==t else None
    if p[0]!=t[0]:
        return None
    args = [arguments(a,b) for a,b in zip(p[1:],t[1:])]
    if None in args:
        return None
    return tuple(x for group in args for x in group)


@lru_cache(None)
def definition(p,price):
    if isinstance(p,str):
        return tok("ref" if p==HOLE else p,price)
    return tok(p[0],price)+"".join(definition(a,price) for a in p[1:])


@lru_cache(None)
def derive(t,defs,price):
    if isinstance(t,str):
        return tok(t,price)
    literal = tok(t[0],price)+"".join(derive(a,defs,price) for a in t[1:])
    choices = [literal]
    for i,p in enumerate(defs):
        args = arguments(p,t)
        if args is not None:
            choices.append(tok("ref",price)+binary(i,width(len(defs)))+
                           "".join(derive(a,defs,price) for a in args))
    return min(choices,key=len)


@lru_cache(None)
def invented(roots,price):
    appearances = Counter()
    for t,n in node_order(roots).items():
        for p in fragments(t)[1:]:
            appearances[p] += n
    permitted = [p for p,n in appearances.items() if n>=2]
    best = None
    for count in (1,2):
        for defs in combinations(permitted,count):
            code = str(count-1)+"".join(definition(p,price) for p in defs)
            code += "".join(derive(t,defs,price) for t in roots)
            if best is None or len(code)<len(best):
                best = code
    return best
