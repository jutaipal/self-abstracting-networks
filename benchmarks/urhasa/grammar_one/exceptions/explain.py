"""Exhaustive clause compression and post-hoc mixed-baseline counterexamples."""
from functools import reduce,lru_cache
from operator import or_
from itertools import combinations
import numpy as np
from fit import save
from .rules import OUT,ARR,ORDER,refutations,LANG,tally,LEFT,RIGHT,requirements
from .design import sample,read
from .score import original,canonical_pairs


def compact(model):
    codes=ARR[:,ORDER]@(1<<np.arange(12))
    blocks={}
    bad=refutations()
    for j in model['clauses']:
        before=np.any(bad[:,j][codes],1)
        if before.any():
            mask=int.from_bytes(np.packbits(before).tobytes(),'big')
            blocks.setdefault(mask,[]).append(j)
    union=reduce(or_,blocks)
    counts=[]
    labels=list(blocks)
    for k in range(1,len(blocks)+1):
        valid=[ix for ix in combinations(range(len(labels)),k)
               if reduce(or_,(labels[i] for i in ix))==union]
        counts.append(len(valid))
        if valid:
            break
    representatives=[[blocks[labels[i]][0] for i in ix] for ix in valid]
    best=min(representatives,key=lambda q:(sum(len(LANG[j][0]) for j in q),q))
    print('basis',len(blocks),counts,best,[LANG[j] for j in best])
    return dict(classes=list(blocks.values()),counts=counts,all_minima=representatives,chosen=best,
                rules=[LANG[j] for j in best])


def repair(model):
    x=sample()
    visible=canonical_pairs(original())
    failed=[k for k,v in read('evaluation')['experiments']['86201']['ablations'].items()
            if not v['exact']]
    req,inv=requirements()
    freq=np.bincount(inv.reshape(-1))
    target=np.isin(np.arange(4096),model['triples'])
    @lru_cache(None)
    def exact(selected):
        ok=~refutations()[:,list(selected)].any(1)
        if not ok[target].all():
            return False
        return int(freq[ok[req].all(1)].sum())==len(model['tables'])
    out={}
    for pair in failed:
        held=(visible==int(pair)).any(1)
        yes,no=tally(x[~held])
        pos,neg=yes.sum(0),no.sum(0)
        rows=[]
        for i in np.flatnonzero(held):
            available=np.flatnonzero(x[i]>=0).tolist()
            subsets=[sel for k in range(len(available)+1) for sel in combinations(available,k)]
            z=np.full((len(subsets),12),-1)
            for j,sel in enumerate(subsets):
                z[j,list(sel)]=x[i,list(sel)]
            keep=[]
            for chunk in np.array_split(z,8):
                a,b=tally(chunk)
                accept=((a+pos)>0)&((b+neg)==0)
                const=np.column_stack([accept[:,:12],np.zeros(len(a),bool)])
                accept&=~const[:,LEFT]&~const[:,RIGHT]
                keep.extend(exact(tuple(np.flatnonzero(v))) for v in accept)
            hit=[sel for sel,good in zip(subsets,keep,strict=True) if good]
            rows.append(dict(row=int(i),shortest=hit[0] if hit else None,total=len(hit),
                             subsets=np.packbits(keep).tolist(),available=available,full=keep[-1]))
        out[pair]=rows
        print('repair',pair,[(v['row'],v['shortest'],v['full']) for v in rows])
    return out


if __name__=='__main__':
    model=read('model')
    save(OUT/'explanation.json',dict(basis=compact(model),repairs=repair(model)))
