"""Fixed search budgets, one-step forecasts, no windows crossing split boundaries."""
import json,sys,time,zipfile
from hashlib import sha256
from pathlib import Path
from dataclasses import replace
import numpy as np
import pandas as pd
from run import fit,Layer1,VIEWS,MissionSpec,Tier0Gatekeeper,rice
from san.hasa.urhasa.stability import measure,choose

def series(folder):
    for package in ['statsmodels','vega']:
        wheel,=folder.glob(package+'*.whl')
        with zipfile.ZipFile(wheel) as z:
            for f in (['co2','elnino'] if package=='statsmodels' else ['seattle','sf']):
                name=(f'statsmodels/datasets/{f}/{f}.csv' if package=='statsmodels'
                      else f'vega_datasets/_data/{f}-temps.csv')
                table=pd.read_csv(z.open(name))
                if f=='co2':
                    dates=pd.to_datetime(table.date.astype(str))
                    a=table.set_index(dates).co2.asfreq('7D').to_numpy()
                elif f=='elnino':
                    assert np.all(np.diff(table.YEAR)==1)
                    a=table.iloc[:,1:].to_numpy().ravel()
                else:
                    a=table.set_index(pd.to_datetime(table.date)).temp.asfreq('h').to_numpy()
                yield f,a,.01 if f=='elnino' else .1,sha256(z.read(name)).hexdigest()

def data(a):
    # Chronological source intervals precede window construction. Last four
    # lags are separated from adjacent splits by the unused boundary rows.
    bounds=np.array([0,35,47,61,74,86,100])*len(a)//100
    chunks=[]
    for lo,hi in zip(bounds,bounds[1:]):
        w=np.lib.stride_tricks.sliding_window_view(a[lo:hi],9)
        w=w[np.isfinite(w).all(1)]
        chunks.append(w)
    chunks[2]=chunks[2][:len(chunks[2])//4*4]
    assert min(map(len,chunks))>=32
    idx=np.repeat(np.arange(6),list(map(len,chunks)))
    w=np.vstack(chunks)
    return w[:,:8],w[:,8],[idx==k for k in range(6)]

def episode(x,y,parts,unit,seed,shift,worker=fit,cap=352):
    tr,va,cal,sc,cf,te=parts
    y=y.copy()
    if shift:
        for m in parts:y[m]=np.roll(y[m],m.sum()//2)
    ix=(tr,va,sc,cf,te)
    group=np.arange(len(y))
    start=time.process_time()
    layer=Layer1(x,tr)
    bank={k:layer.evaluate(t) for k,t in VIEWS.items()}
    prep=time.process_time()-start
    def search(name,i):
        r,p=worker(bank[name],y,ix,group,seed+i,name,unit)
        price=measure(y[cal],p.predictor_fn(bank[name][cal]),unit)
        r.update(bits=price.bits,sse=price.sse,premium=price.premium,worst=price.worst_rmse)
        return r,p
    pairs=[search(k,i) for i,k in enumerate(VIEWS)]+[search('raw',i) for i in range(1,8)]
    rows=[r for r,p in pairs]
    pools={'raw':[0,*range(8,15)],'views':list(range(8))}
    plans={}
    for factor in [.95,1.,1.05,1.2]:
        e=factor*rows[0]['rmse']
        for arm,ids in pools.items():
            for mode in ['native','mean','half','robust','strict']:
                winner=choose([rows[i] for i in ids],e,mode)
                plans[f'{factor}_{arm}_{mode}']=next((i for i in ids if rows[i] is winner),None)
    # Plans frozen before applying native confirmation and test diagnostics.
    sd=float(y[tr].std())
    mission=MissionSpec('time','one step',primary_metric='mse',catastrophic_threshold=sd)
    for r,p in pairs:
        ev=Tier0Gatekeeper(mission,y[cf],y_screen=y[sc]).evaluate_and_gate(
            replace(p,n_candidates_searched=cap),cycle_idx=1)
        xt=bank[r['id']][te]
        pred=p.predictor_fn(xt)
        sig=np.maximum(p.sigma_fn(xt),1e-9)
        err=pred-y[te]
        r.update(accepted=bool(ev.accepted),confirm=ev.confirm_mse**.5,reasons=ev.rejection_reasons,
            test=float(np.mean(err**2)**.5),mae=float(abs(err).mean()),cat=int((abs(err)>sd).sum()),
            q99=float(np.quantile(abs(err),.99)),coverage=float(np.mean(abs(err)<=1.96*sig)),
            nll=float(np.mean(.5*np.log(2*np.pi*sig**2)+.5*(err/sig)**2)),
            test_bits=rice(y[te],pred,unit))
    return dict(plans=plans,rows=rows,n=[int(m.sum()) for m in parts],prep=prep,
                persistence=float(np.mean((x[te,-1]-y[te])**2)**.5))

if __name__=='__main__':
    folder,out=map(Path,sys.argv[1:])
    out.mkdir()
    for name,a,unit,digest in series(folder):
        x,y,parts=data(a)
        for seed,shift in [(10103,False),(11213,False),(12323,False),(10103,True)]:
            d=episode(x,y,parts,unit,seed,shift)
            d.update(digest=digest,unit=unit)
            tag=f'{name}_{seed}_{int(shift)}'
            (out/(tag+'.json')).write_text(json.dumps(d,allow_nan=False)+'\n')
            print(tag,d['n'],[r['n'] for r in d['rows']],flush=True)
