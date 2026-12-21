"""Check where earlier shrinkage starts, including the strongest readout."""
from audit import SEARCH
from fog_cases import generate
import predictive as old
import numpy as np
for p in [x for x in SEARCH if x.case in ("edge","hard120")]:
    for ridge in (1e-5,1e-9):
        old.BASE = ridge
        for mode in ("warm","warm_fixed"):
            rows=[]
            for seed in range(5101,5109):
                train,val,(x,u,y,mu),k,(ids,ang),live,*_ = generate(seed,p)
                w,b,o = old.fit_new(mode,train,None,k,p.tau)
                f=p.families
                pred=old.activate(x,u,w,p.tau)[0]@b+o
                rows.append([np.mean((pred-mu)**2),np.mean(np.abs(w[ids[k:]]-ang[k:])),np.linalg.norm(b[ids[k:]],axis=1).mean(),np.linalg.norm(b[f:][~live],axis=1).mean(),np.mean(np.abs(w[:f]-ang[:f]))])
            print(p.case,mode,ridge,*np.mean(rows,0))
