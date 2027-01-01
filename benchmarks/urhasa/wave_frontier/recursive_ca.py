"""Every two-step 1D binary elementary CA on every radius-two neighbourhood."""
from collections import Counter
import json
from san.hasa.urhasa import Language,Op
from san.hasa.urhasa.sieve import binary_rules,sieve
from san.hasa.polynomial_codec import _gamma

rules=tuple(binary_rules(1))
def twice(op,row):
    x=[(row>>i)&1 for i in range(5)]
    return op.apply(*(op.apply(*x[i:i+3]) for i in range(3)))

dest={}
for i,op in enumerate(rules):
    code=sum(twice(op,x)<<x for x in range(32))
    assert code==sum((((i>>((x>>1)&7))&1)*2**x) for x in range(32)) or i!=204
    dest.setdefault(code,[]).append(i)
assert next(k for k,v in dest.items() if 90 in v)==sum(((x^(x>>4))&1)<<x for x in range(32))
# 0 + 32 literal bits, 1 + gamma(n-1) + 8 body bits for repeated radius-one.
# Compare the same output signature in the radius-two domain. Equal-work
# scenario represents expensive lookup. Default direct lookup costs one step.
ops=[]
for code,parents in dest.items():
    ops.append(Op('direct'+str(code),5,lambda *x,c=code:(c>>sum(v<<i for i,v in enumerate(x)))&1))
    for p in parents:
        ops.append(Op('repeat'+str(p),5,lambda *x,i=p:twice(rules[i],sum(v<<j for j,v in enumerate(x)))))
lang=Language('radius2',ops,2)
def check(direct):
    _,removed=sieve(lang,{o.name:((33,direct) if o.name.startswith('direct') else
                  (1+len(_gamma(1))+8,4)) for o in ops})
    return sum(k.startswith('direct') for k in removed)
print(json.dumps(dict(distinct=len(dest),fast_direct_removed=check(1),equal_work_removed=check(4),
                      preimages=dest)))
