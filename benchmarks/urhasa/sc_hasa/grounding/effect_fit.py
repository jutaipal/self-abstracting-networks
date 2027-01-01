"""Choose state experiments and fit transitions with no access to SC."""
from itertools import combinations, product

from san.hasa.urhasa import Language, Op, UrHASA


def bit(x, j):
    return (x>>j)&1


def design(n):
    # A model stores two output bits independently for every (action,field).
    # A pair of models can be identical except at any one table entry.
    # Separating them all is equivalent to covering every input value.
    needed=set(product(range(n),range(2)))
    worlds=range(1<<n)
    for size in range(1,len(worlds)+1):
        for batch in combinations(worlds,size):
            if {(j,bit(q,j)) for q in batch for j in range(n)}==needed:
                return list(batch)
    raise ValueError("no separating design")


def infer(n, transcript):
    table=[]
    remaining=1
    for action in range(2):
        row=[]
        for j in range(n):
            choices=[f for f in product(range(2),repeat=2)
                     if all(f[bit(q,j)]==bit(y[action],j) for q,y in transcript)]
            remaining*=len(choices)
            row.append(choices[0] if len(choices)==1 else None)
        table.append(row)
    return remaining,table


def changed(table):
    if any(f is None for r in table for f in r):
        return None
    return [j for j in range(len(table[0])) if any(tuple(r[j])!=(0,1) for r in table)]


def source(table):
    return Language.finite("effects",(0,1),
        [Op(f"u{i}_{j}",1,lambda x,f=f:f[x])
         for i,row in enumerate(table) for j,f in enumerate(row)])


def identify_effect(n, observe, target):
    log=[[q,observe(q)] for q in design(n)]
    count,table=infer(n,log)
    result=dict(log=log,table=table,remaining=count,changed=changed(table),
                one_state_counts=[infer(n,[r])[0] for r in log],program=None)
    if count==1:
        fitted=UrHASA.fit(source(table),target,max_ops=6,rounds=3,budget=1000)
        if not fitted.forward.missing:
            result.update(program=fitted.forward.encode(),reverse_missing=fitted.backward.missing)
    return result
