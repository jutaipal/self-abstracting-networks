"""Post-hoc allocation test at 128 scalars. No outcomes used to choose rows."""
from functools import lru_cache
import numpy as np
from fit import save
from incomplete.checkpoints import read as earlier
from incomplete.space import requirements
from .design import OUT,read
from .rules import fit,refutations,QUESTIONS
from .score import original,count_pairs


def run():
    truth=original()
    model=read('model')
    req,inv=requirements()
    freq=np.bincount(inv.reshape(-1))
    keep=np.isin(np.arange(4096),model['triples'])
    target=np.all(keep[req],1)
    @lru_cache(None)
    def score(c):
        valid=~refutations()[:,list(c)].any(1)
        out=np.all(valid[req],1)
        return [int(freq[target&~out].sum()),int(freq[~target&out].sum())]
    previous={group:{k:score(tuple(fit(np.array(v['visible'])))) for k,v in earlier(group+'_input').items()}
              for group in ('severe','control','schedule','scattered')}
    for name,rows in previous.items():
        print(name,list(rows.values()).count([0,0]),len(rows))
    trials={}
    for s in range(86501,86601):
        rng=np.random.default_rng(s)
        order=rng.permutation(len(truth))
        options=[]
        for i in order:
            cell=1+5*int(rng.integers(3))
            options.append([(int(i),int(j)) for j in [0,4,8,cell,*rng.permutation(QUESTIONS)]])
        # Same candidate cells and budget, different order.
        for name,requests in [('blocked',[q for r in options for q in r]),
                              ('spread',[q for r in zip(*options) for q in r])]:
            mask=np.full_like(truth,-1)
            logged=[]
            for i,j in requests[:128]:
                mask[i,j]=truth[i,j]
                logged.append([i,j,int(mask[i,j])])
            assert (mask>=0).sum()==128 and not count_pairs(mask)
            v=trials.setdefault(str(s),{})
            v[name]=dict(log=logged,errors=score(tuple(fit(mask))))
    for name in ['blocked','spread']:
        print(name,sum(r[name]['errors']==[0,0] for r in trials.values()),
             np.mean([r[name]['errors'] for r in trials.values()],0))
    save(OUT/'budget.json',dict(previous=previous,trials=trials))


if __name__=='__main__':
    run()
