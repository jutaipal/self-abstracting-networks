"""Real series, frozen terms, training-tail prices and common candidate bank."""
import json,sys,time,zipfile
from pathlib import Path
from hashlib import sha256
from dataclasses import replace
import numpy as np
import pandas as pd
from experiment import data
from run import SANSession,SessionBudget,SymbolicASAWorker,Layer1,VIEWS,MissionSpec,Tier0Gatekeeper,rice
from san.hasa.urhasa.conditional import audit

def sources(folder):
    for key,column,unit in [('default','AAA',.01),('vix','vix',.01),
                            ('wind','wind',.1),('wti','DCOILWTICO',.01)]:
        weather=key=='wind'
        wheel,=folder.glob(('vega' if weather else 'arch')+'*.whl')
        path='vega_datasets/_data/seattle-weather.csv' if weather else f'arch/data/{key}/{key}.csv.gz'
        with zipfile.ZipFile(wheel) as z:
            df=pd.read_csv(z.open(path),compression=None if weather else 'gzip',na_values='.')
            dates=pd.to_datetime(df.iloc[:,0])
            assert dates.is_monotonic_increasing and dates.is_unique
            yield key,df[column].to_numpy(float),unit,sha256(z.read(path)).hexdigest()

def trial(x,y,parts,unit,seed,rot,env=None,groups=None):
    tr,va,cal,sc,cf,te=parts
    y=y.copy()
    if rot:
        for m in parts:y[m]=np.roll(y[m],m.sum()//2)
    start=time.process_time()
    layer=Layer1(x,tr)
    views={k:layer.evaluate(t) for k,t in VIEWS.items()}
    prep=time.process_time()-start
    rows=[]
    proposals=[]
    for i,(key,z) in enumerate(views.items()):
        start=time.process_time()
        s=SANSession(z[tr],y[tr],z[va],y[va],seed=seed+i,val_groups=(np.flatnonzero(va)//7 if groups is None else groups[va]),
          task='regression',budget=SessionBudget(max_total_candidates=4,max_rounds=1),
          strategy={'univariate_nl_corr_floor':0.})
        p=SymbolicASAWorker(s,rounds_per_dispatch=1,warm_start_max_features=8).run(
            z[tr],y[tr],z[sc],y[sc],z[cf],cycle_idx=1)
        assert p.n_candidates_searched==24
        base=s._model_bits(s.active_features)+rice(y[sc],p.pred_screen,unit)
        stamp=time.process_time()
        charges=audit(s,z[tr],z[cal],y[cal],x[cal],unit,None if env is None else env[cal])
        rows.append(dict(view=key,n=p.n_candidates_searched,base=base,
            screen=float(np.mean((p.pred_screen-y[sc])**2)**.5),native=0,
            fit_seconds=stamp-start,audit_seconds=time.process_time()-stamp,**charges))
        proposals.append(p)
    plans={}
    for factor in [.95,1.,1.05,1.2]:
        eligible=[i for i,r in enumerate(rows) if r['screen']<=factor*rows[0]['screen']]
        for mode in ['native','conditional','pooled','context','average','rotated']:
            plans[f'{factor}_{mode}']=min(eligible,key=lambda i:(rows[i]['base']+rows[i][mode],
                                       rows[i]['screen'],i),default=None)
    sd=float(y[tr].std())
    mission=MissionSpec('term','one step',primary_metric='mse',catastrophic_threshold=sd)
    for r,p in zip(rows,proposals):
        ev=Tier0Gatekeeper(mission,y[cf],y_screen=y[sc]).evaluate_and_gate(
            replace(p,n_candidates_searched=192),cycle_idx=1)
        z=views[r['view']][te]
        pred=p.predictor_fn(z)
        err=pred-y[te]
        sig=np.maximum(1e-9,p.sigma_fn(z))
        r.update(accepted=bool(ev.accepted),reasons=ev.rejection_reasons,confirm=ev.confirm_mse**.5,
           test=float(np.mean(err**2)**.5),cat=int((abs(err)>sd).sum()),q99=float(np.quantile(abs(err),.99)),
           mae=float(abs(err).mean()),coverage=float(np.mean(abs(err)<=1.96*sig)),
           nll=float(np.mean(.5*np.log(2*np.pi*sig**2)+.5*(err/sig)**2)))
    return dict(rows=rows,plans=plans,prep=prep,n=[int(m.sum()) for m in parts],
                persistence=None if env is not None else float(np.mean((x[te,-1]-y[te])**2)**.5))

if __name__=='__main__':
    folder,out=map(Path,sys.argv[1:])
    out.mkdir()
    for key,a,unit,digest in sources(folder):
        x,y,parts=data(a)
        for seed,rot in [(17011,0),(18211,0),(19403,0),(17011,1)]:
            d=trial(x,y,parts,unit,seed,rot)
            d.update(digest=digest,unit=unit)
            name=f'{key}_{seed}_{rot}'
            (out/(name+'.json')).write_text(json.dumps(d,allow_nan=False)+'\n')
            print(name,d['n'],flush=True)
