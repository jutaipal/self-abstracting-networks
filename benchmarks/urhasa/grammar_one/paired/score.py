"""Post-freeze scoring. All 100 trials vary order on one finite archive."""
from collections import Counter
import numpy as np
from fit import save
from exceptions.screen import error
from .design import read,OUT
from .acquire import MODES


def run():
    d=read('choices')
    errors=[error(tuple(c)) for c in d['clauses']]
    print('errors per candidate',errors)
    summary={}
    for k in MODES:
        runs=[r['arms'][k] for r in d['trials'].values()]
        values=np.array([[errors[j] for j in r['path']] for r in runs])
        ok=(values==0).all(2)
        stable=np.logical_and.accumulate(ok[:,::-1],axis=1)[:,::-1]
        budget=np.cumsum([0]+list(map(len,runs[0]['readings'])))
        end=np.where(stable.any(1),budget[stable.argmax(1)],-1)
        u=summary[k]=dict(cost=budget.tolist(),exact=ok.sum(0).tolist(),stable=stable.sum(0).tolist(),
                           missed=values[:,:,0].mean(0).tolist(),extra=values[:,:,1].mean(0).tolist(),
                           complete=int((end>=0).sum()),stable_cost=end.tolist(),
                           mean_conditional=float(end[end>=0].mean()) if (end>=0).any() else None)
        print(k,u['exact'],u['mean_conditional'])
    save(OUT/'scores.json',dict(errors=errors,summary=summary))


if __name__=='__main__':
    run()
