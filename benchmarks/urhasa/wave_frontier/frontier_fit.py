"""Fresh Wave 0 fits. Inputs and score code from optimal-wormhole-theory 79065e8a."""
from pathlib import Path
import json, sys
import numpy as np
from sieve_wave import read, features, columns, fit_sc, ENDPOINTS, INTERVALS
from sieve_fit import score

def run(src,out):
    out.mkdir(exist_ok=False)
    x,day,split,_,ref=read(src,out)
    bank,info,_=features(x,split=='fit')
    widths=[b.shape[1] for b in bank]
    assert widths==[8,8,2,10,10,1,4]
    print(widths,info['features'],flush=True)
    for j,(gas,(_,unit)) in enumerate(ENDPOINTS.items()):
        orig=ref[:,j]
        ix={s:(split==s)&np.isfinite(orig) for s in INTERVALS}
        for seed,shift in [(2719,0),(3571,0),(4513,0),(2719,7),(2719,21)]:
            y=orig.copy()
            for take in ix.values():
                y[take]=np.roll(y[take],shift)
            train=y[ix['fit']]
            rows={}
            for mask in range(64):
                ids=columns([np.arange(sum(widths))[None,:][:,i:i+w] for i,w in
                             zip(np.cumsum([0]+widths),widths)],mask)[0].tolist()
                variants={'':ids}
                if mask&2:
                    variants.update(radius=[i for i in ids if i!=17],excess=[i for i in ids if i!=16])
                for mode,selected in variants.items():
                    z=np.column_stack(bank)[:,selected]
                    p,m=fit_sc(z,ix['fit'],train,day//7,seed)
                    for term in m['terms']:
                        term[1]=[selected[i] for i in term[1]]
                    rows[str(mask)+mode]=dict(model=m,**{s:score(y[t],p[t],unit,train.std(),
                        np.quantile(train,.9)) for s,t in ix.items()})
            key=f'{gas}_{seed}_{shift}'
            (out/(key+'.json')).write_text(json.dumps(rows,separators=(',',':'))+'\n')
            print(key,flush=True)
if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
