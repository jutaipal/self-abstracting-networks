"""Freeze complete packets using only the original nine apparatus trials."""
import json
from pathlib import Path
import sys
import numpy as np
import experiment as ex
import rates


def save(out,name,data):
    (out/name).write_text(json.dumps(data,separators=(',',':'),sort_keys=True)+'\n')


def run(folder,out):
    x,y=ex.read(folder,ex.TRAIN,20)
    models=rates.observed(ex.fit(x,y),x,y)
    save(out,'models.json',models)
    best=rates.optimum(models,'robust')
    assert best is not None
    chosen=next(m for m in models if m['op']==best['op'])
    plans=dict(robust=best,empirical=rates.optimum(models,'empirical'),
               same_zero=rates.fixed(chosen),same_empirical=rates.fixed(chosen,'empirical'),
               constant_speed=rates.fixed(models[2]),persistence=rates.fixed(models[1]),
               zero_predictor=rates.fixed(models[0]),cheap_zero=rates.optimum(models,'zero'))
    for u in [1,4,16,94,940]:
        for strategy in ['robust','empirical']:
            plans[strategy+'_'+str(u)]=rates.optimum(models,strategy,u)
    info=dict(plans=plans,program=ex.source_bits(),files=ex.TRAIN,accepted=len(models),
              feasible={str(e):sum(m['r']<=e for m in models) for e in (250,375,500,1000)})
    save(out,'locked.json',info)
    # Refit the whole predictor bank. The shifted targets leave inputs untouched.
    controls=[]
    for seed in range(ex.SEED,ex.SEED+39):
        rng=np.random.default_rng(seed)
        offsets=rng.integers(10,85,size=len(y))
        z=np.stack([np.roll(a,k) for a,k in zip(y,offsets)])
        bank=ex.fit(x,z)
        m=min(bank,key=lambda v:(v['r'],v['sse'],v['op']))
        controls.append(dict(seed=seed,offsets=offsets.tolist(),best=m,
                             plan=rates.optimum(bank,'robust')))
    save(out,'controls.json',controls)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
