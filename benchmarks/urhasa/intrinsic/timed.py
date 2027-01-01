"""Independent fresh seeds, same site. One CPU-second plus 0.5 per search.
Only completed proposals before the cutoff are eligible. A final overrun is logged.
"""
import sys,json,time
from pathlib import Path
from dataclasses import replace
import numpy as np
from run import load,fit,rice,MissionSpec,Tier0Gatekeeper,Layer1,VIEWS
from san.hasa.urhasa.library_mdl import install
from san.hasa.urhasa.intrinsic import select
CAP=1.5
LIMIT=32

def search(x,y,ix,day,seed,unit,portfolio):
    begin=time.process_time()
    layer=Layer1(x,ix[0])
    order=list(VIEWS)
    if portfolio:
        order=['raw']+list(np.random.default_rng(seed).permutation(order[1:]))
    candidates=[]
    for i in range(LIMIT):
        name=str(order[i%8]) if portfolio else 'raw'
        z=layer.evaluate(VIEWS[name])
        r,p=fit(z,y,ix,day,seed+i,name,unit)
        r['elapsed']=time.process_time()-begin
        if r['elapsed']>CAP:break
        candidates.append((r,p,z))
    assert candidates
    return candidates,time.process_time()-begin

def check(group,y,ix,unit):
    tr,va,sc,cf,te=ix
    scale=y[tr].std()
    mission=MissionSpec('hourly','test temporal transfer',primary_metric='mse',catastrophic_threshold=scale)
    for r,p,z in group:
        gate=Tier0Gatekeeper(mission,y[cf],y_screen=y[sc])
        ev=gate.evaluate_and_gate(replace(p,n_candidates_searched=LIMIT*44),cycle_idx=1)
        pred=p.predictor_fn(z[te])
        err=pred-y[te]
        r.update(accepted=bool(ev.accepted),reasons=ev.rejection_reasons,
             confirm=ev.confirm_mse**.5,test=float(np.mean(err**2)**.5),peak=float(np.max(abs(err))),
             cat=int((abs(err)>scale).sum()),mae=float(np.mean(abs(err))),test_bits=rice(y[te],pred,unit))

def main(src,out):
    x,parts,f,day=load(src)
    out.mkdir(exist_ok=False)
    for gas,unit in [('CO',.01),('NO2',.1),('NOx',.1)]:
        y=f[gas+'(GT)'].to_numpy(float)
        ix=[m&np.isfinite(y)&(y!=-200) for m in parts]
        for seed in [9103,9209,9311]:
            log={}
            order=['raw','portfolio'] if seed!=9209 else ['portfolio','raw']
            for arm in order:
                group,gross=search(x,y,ix,day,seed,unit,arm=='portfolio')
                rows=[r for r,p,z in group]
                e=1.05*rows[0]['rmse']
                native=select(rows,e,'native')
                paid=install([rows],[e])[2][0]
                plans={'native':rows.index(native),'paid':rows.index(paid)}
                check(group,y,ix,unit)
                log[arm]=dict(rows=rows,plans=plans,e=e,gross=gross)
            assert log['raw']['e']==log['portfolio']['e']
            key=f'{gas}_{seed}'
            (out/(key+'.json')).write_text(json.dumps(log,allow_nan=False)+'\n')
            print(key,[(len(log[k]['rows']),round(log[k]['gross'],3)) for k in order],flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
