"""Chronological hourly UCI Air Quality. Reuse the input digest from Wave 0."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json,sys,time
import numpy as np
import pandas as pd
from san.hasa.urhasa.intrinsic import Layer1,VIEWS,encode,decode,price,model_bits,select,H,W,P,T
from san.guards.hypersphere import conformal_hypersphere_denoise
from san.session import SANSession,SessionBudget
from san.hasa.orchestrator import SymbolicASAWorker
from san.hasa.gates import Tier0Gatekeeper
from san.hasa.types import MissionSpec
from san.session.engine import eval_feature_spec

def rice(y,p,u):
    q=np.rint(y/u).astype('int64')-np.rint(p/u).astype('int64')
    a=np.where(q>=0,2*q,-2*q-1)
    return min(int(4+len(q)*(k+1)+(a>>k).sum()) for k in range(16))

def load(path):
    assert sha256(path.read_bytes()).hexdigest()=='1f30a53bb00c8e10b487985f54fd7e0c12f6f67aa016ba06115c452c826b3206'
    f=pd.read_csv(path,index_col=0)
    x=f[['PT08.S1(CO)','PT08.S2(NMHC)','PT08.S3(NOx)','PT08.S4(NO2)','PT08.S5(O3)','T','RH','AH']].to_numpy(float)
    keep=np.isfinite(x).all(1)&(x!=-200).all(1)
    day=(np.arange(len(f))-6)//24
    parts=[(day>=a)&(day<b) for a,b in [(0,115),(122,154),(161,231),(238,294),(301,389)]]
    return x[keep],[p[keep] for p in parts],f[keep],day[keep]

def fit(x,y,ix,day,seed,name,unit):
    tr,va,sc,cf,te=ix
    start=time.process_time()
    s=SANSession(x[tr],y[tr],x[va],y[va],seed=seed,val_groups=day[va]//7,
        task='regression',budget=SessionBudget(max_total_candidates=24,max_rounds=2))
    a=SymbolicASAWorker(s,rounds_per_dispatch=2,warm_start_max_features=8)
    p=a.run(x[tr],y[tr],x[sc],y[sc],x[cf],cycle_idx=1)
    elapsed=time.process_time()-start
    assert p.n_candidates_searched<=44
    t=VIEWS[name]
    tree,graph=encode(t)
    assert decode(tree)==decode(graph)==t
    row=dict(id=name,seed=seed,n=p.n_candidates_searched,native=s._model_bits(s.active_features),
             math=len(tree),graph=len(graph),intrinsic=price(t),model=model_bits(s),
             residual=rice(y[sc],p.pred_screen,unit),rmse=float(np.mean((p.pred_screen-y[sc])**2)**.5),
             features=[f.feature_id for f in s.active_features],seconds=elapsed)
    return row,p

def evaluate(y,ix,day,views,seed,unit):
    tr,va,sc,cf,te=ix
    scale=float(y[tr].std())
    mission=MissionSpec('hourly','daily blocks partitioned before fitting',primary_metric='mse',
                        catastrophic_threshold=scale)
    opts=[]
    for i,name in enumerate(VIEWS):
        opts.append(fit(views[name],y,ix,day,seed+i,name,unit))
    raw=[opts[0]]+[fit(views['raw'],y,ix,day,seed+i,'raw',unit) for i in range(1,8)]
    rows=[r for r,p in opts]
    base=rows[0]['rmse']
    plans={}
    for factor in [.95,1.,1.05,1.2]:
        for mode in ['native','intrinsic','math','graph']:
            plans[f'{factor}_{mode}']=select(rows,factor*base,mode)
        plans[f'{factor}_raw']=select([r for r,p in raw],factor*base,'native')
    # Freeze every arm before any confirmation or test evaluation.
    for r,p in opts+raw[1:]:
        gate=Tier0Gatekeeper(mission,y[cf],y_screen=y[sc])
        ev=gate.evaluate_and_gate(replace(p,n_candidates_searched=352),cycle_idx=1)
        pred=p.predictor_fn(views[r['id']][te])
        err=pred-y[te]
        sig=np.maximum(p.sigma_fn(views[r['id']][te]),1e-9)
        r.update(accepted=bool(ev.accepted),reasons=ev.rejection_reasons,
            confirm=ev.confirm_mse**.5,test=float(np.mean(err**2)**.5),
            mae=float(np.mean(abs(err))),bias=float(err.mean()),q99=float(np.quantile(abs(err),.99)),
            cat=int((abs(err)>scale).sum()),coverage=float(np.mean(abs(err)<=1.96*sig)),
            nll=float(np.mean(.5*np.log(2*np.pi*sig**2)+.5*(err/sig)**2)),
            test_bits=rice(y[te],pred,unit))
    allrows=rows+[r for r,p in raw[1:]]
    return dict(n=[int(m.sum()) for m in ix],scale=scale,rows=allrows,
        plans={k:None if r is None else next(i for i,u in enumerate(allrows) if u is r)
               for k,r in plans.items()})

def main(src,out):
    x,parts,f,day=load(src)
    start=time.process_time()
    layer=Layer1(x,parts[0])
    views={k:layer.evaluate(t) for k,t in VIEWS.items()}
    print('preprocess',time.process_time()-start,{k:v.shape for k,v in views.items()},flush=True)
    w=layer.evaluate(W)
    for i in np.linspace(0,len(x)-1,25,dtype=int):
        np.testing.assert_allclose(layer.evaluate(H)[i],conformal_hypersphere_denoise(
            w[i],null_values=w[parts[0]],mode='l2_ball')['compressed'],atol=1e-10)
    # Replacing all later inputs must leave every training view unchanged.
    z=x.copy()
    z[~parts[0]]+=10
    other=Layer1(z,parts[0])
    for k,t in VIEWS.items():
        np.testing.assert_allclose(views[k][parts[0]],other.evaluate(t)[parts[0]],atol=1e-10)
    out.mkdir(exist_ok=False)
    for gas,unit in [('CO',.01),('NO2',.1),('NOx',.1)]:
        y=f[gas+'(GT)'].to_numpy(float)
        ix=[m&np.isfinite(y)&(y!=-200) for m in parts]
        for seed,shift in [(6101,0),(7207,0),(8311,0),(6101,168)]:
            yy=y.copy()
            for m in ix:yy[m]=np.roll(y[m],shift)
            result=evaluate(yy,ix,day,views,seed,unit)
            tag=f'{gas}_{seed}_{shift}'
            (out/(tag+'.json')).write_text(json.dumps(result,allow_nan=False)+'\n')
            print(tag,result['n'],[r['n'] for r in result['rows']],flush=True)

if __name__=='__main__': main(*map(Path,sys.argv[1:]))
