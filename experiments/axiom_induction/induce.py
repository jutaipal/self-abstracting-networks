"""Exact conditional axiom induction. The learner receives rows and truth values only."""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import comb, gcd
from pathlib import Path
import json
import numpy as np

OUT=Path(__file__).resolve().parent
SEED=18941


class Grammar:
    def __init__(self,degree):
        # Generic variable names, all products up to degree. No distance operations.
        self.terms=[t for k in range(degree+1)
                    for t in combinations_with_replacement(range(3),k)]
        n=len(self.terms)
        weights,bits=[],[]
        for k in (1,2,3):
            for slots in combinations(range(n),k):
                for signs in product((-1,1),repeat=k):
                    w=[0]*n
                    for i,s in zip(slots,signs):
                        w[i]=s
                    weights.append(w)
                    # k codes 0,10,110. Fixed-width subset index, then k signs.
                    bits.append(k+(comb(n,k)-1).bit_length()+k)
        self.w=np.array(weights,dtype=np.int32)
        self.bits=bits

    def values(self,X):
        return np.column_stack([np.prod(X[:,t],axis=1,dtype=np.int32) for t in self.terms])

    def describe(self,i):
        def name(t):
            return "*".join("abc"[j] for j in t) or "1"
        return "".join(("+" if s==1 else "-")+name(t)
                       for s,t in zip(self.w[i],self.terms) if s).lstrip("+")+" >= 0"

    def learn(self,X,y):
        # All fitting observations have small integer coordinates. Exact int32 arithmetic.
        truth=(self.values(X)@self.w.T)>=0
        survivors=np.flatnonzero(np.all(truth[y],axis=0))
        neg=~truth[~y][:,survivors]
        if not np.all(neg.any(axis=1)):
            return None
        # Reject each negative row at least once. Duplicate constraints are immaterial.
        cuts=np.unique(neg,axis=0)
        cuts=cuts[np.argsort(cuts.sum(axis=1),kind="stable")]
        ids=[tuple(int(i) for i in survivors[row]) for row in cuts]
        mask={int(i):int.from_bytes(np.packbits(col,bitorder="little").tobytes(),"little")
              for i,col in zip(survivors,cuts.T)}
        @lru_cache(None)
        def cover(rem):
            if not rem:
                return 1,()  # end bit for list of clauses
            first=(rem&-rem).bit_length()-1
            choices=[]
            for i in ids[first]:
                cost,rest=cover(rem & ~mask[i])
                choices.append((1+self.bits[i]+cost,tuple(sorted((i,)+rest))))
            return min(choices)
        cost,chosen=cover((1<<len(cuts))-1)
        return dict(bits=cost,ids=chosen,clauses=[self.describe(i) for i in chosen],
                    compatible_clauses=len(survivors),dp_states=cover.cache_info().currsize)

    def predict(self,model,X):
        return ((self.values(X)@self.w[list(model["ids"])].T)>=0).all(axis=1)


def fixtures():
    # Directions in (x,y,r) never repeat across shells, even up to scaling.
    xyz=np.array([(x,y,r) for x,y,r in product(range(-11,12),range(-11,12),range(12))
                  if gcd(x,y,r)==1],dtype=np.int32)
    shell=np.max(abs(xyz),axis=1)
    blocks=[shell<=5,(shell>5)&(shell<=7),shell>7]
    rng=np.random.default_rng(SEED)
    x,y,r=xyz.T
    labels=[x*x+y*y<=r*r,abs(x)+abs(y)<=r,np.maximum(abs(x),abs(y))<=r,
            x**4+y**4<=r**4]
    null=labels[0].copy()
    for b in blocks:
        null[b]=rng.permutation(null[b])
    labels.append(null)
    columns=rng.permutation(3)
    return xyz[:,columns],labels,blocks,columns.tolist()


def partitions(n):
    for p in product(range(n),repeat=n):
        if p[0]==0 and all(p[j]<=1+max(p[:j]) for j in range(1,n)):
            yield p


def fit_contexts(grammar,X,ys):
    """Exhaust all Bell partitions with explicit routing. No nested sublanguages."""
    @lru_cache(None)
    def merge(group):
        if any(not np.array_equal(ys[group[0]],ys[j]) for j in group):
            return None  # contradictory labels at exactly the same inputs
        return grammar.learn(X,ys[group[0]])
    records=[]
    for p in partitions(len(ys)):
        k=max(p)+1
        rules=[merge(tuple(i for i,s in enumerate(p) if s==g)) for g in range(k)]
        routing=k+len(p)*(k-1).bit_length()  # k-1 unary ones, terminator, then indices
        cost=routing+sum(r["bits"] for r in rules) if all(rules) else None
        records.append(dict(assignment=p,k=k,routing_bits=routing,total_bits=cost))
    valid=[r for r in records if r["total_bits"] is not None]
    return dict(optimum=min(valid,key=lambda r:r["total_bits"]) if valid else None,
                partitions=records)


def main():
    X,labels,blocks,permutation=fixtures()
    tr,va,te=blocks
    results={}
    for degree in [1,2]:
        gr=Grammar(degree)
        # Lock every theory before checking new directions.
        fitted=[gr.learn(X[tr],y[tr]) for y in labels]
        systems=[fit_contexts(gr,X[tr],[labels[i][tr] for i in ids])
                 for ids in ((0,0,0,0),(0,0,1,1),(0,1,2,0))]
        for f,y in zip(fitted,labels):
            if f is not None:
                for name,mask in zip(("train","confirm","test"),blocks):
                    p=gr.predict(f,X[mask])
                    f[name]=dict(errors=int(np.sum(y[mask]!=p)),
                                 fp=int(np.sum(~y[mask]&p)),fn=int(np.sum(y[mask]&~p)))
                assert f["train"]["errors"]==0
        results[degree]=dict(clause_count=len(gr.w),models=fitted,contexts=systems)
        print(degree,[None if m is None else (m['bits'],m['clauses'],m['test']['errors']) for m in fitted])
        print([w["optimum"] for w in systems])
    out=dict(seed=SEED,columns=permutation,targets=["L2","L1","Linf","L4","shuffle"],
             splits=[int(s.sum()) for s in blocks],results=results)
    (OUT/"laws.json").write_text(json.dumps(out,indent=2)+"\n")
    np.savetxt(OUT/"observations.csv",np.column_stack([X,*labels,va.astype(int)+2*te]),
               fmt="%d",delimiter=",",header="a,b,c,t0,t1,t2,t3,t4,split",comments="")


if __name__=="__main__":
    main()
