"""Pinned H-ASA and SC. No changes to the two research libraries."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import process_time as cpu
import json
import sys
import numpy as np
from benchmarks.urhasa.intrinsic import run as upstream
from san.hasa.urhasa.compiled_layer import dispatch,predict_mean,columns
from san.hasa.urhasa.intrinsic import Layer1,VIEWS,X
from sieve_wave import ENDPOINTS,read,fit_sc
from paired_search import BASE,FAMILIES,ROOT,PRICE,name,probes,plans,pick

SEEDS=(10007,10103,10211)
CAP=1.5
rice=upstream.rice

def digest(x):
    return sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest()

def loss(y,p):
    return float(np.sqrt(np.mean((y-p)**2)))

def compact_daily(bank,m,desc,p):
    # Retain referenced families. Reindex ports after deleting unused families.
    refs=columns(ROOT[m],bank)
    active={refs[i][0] for _,indices,_,_ in desc['terms'] for i in indices}
    live=sum(1<<i for i,pair in enumerate(FAMILIES) if active.intersection(pair))
    assert live&m==live
    smaller=columns(ROOT[live],bank)
    z=bank.evaluate(ROOT[live])
    replay=np.full(len(p),desc['intercept'],float)
    for op,ind,w,t in desc['terms']:
        ids=[smaller.index(refs[i]) for i in ind]
        a=z[:,ids[0]]
        if op=='hill2':a=a*a/(1+a*a)
        elif op=='pair_prod':a=a*z[:,ids[1]]
        elif op=='gate':a=a*(z[:,ids[1]]>t)
        else:assert op in ('lin','dormant')
        replay+=a*w
    np.testing.assert_allclose(p,replay,atol=1e-10,rtol=1e-11)
    return live

def hourly(bank,m,y,ix,days,seed):
    # Only additional unions need temporary names in the process-local registry.
    # dispatch looks the recipe up once for features and once for compilation.
    new=m not in BASE
    key=name(m)
    if new:
        assert key not in VIEWS
        VIEWS[key]=ROOT[m]
    try:
        return dispatch(bank,key,y,ix[:4],days,seed)
    finally:
        if new:del VIEWS[key]

def quote(bank,m,slot,case,method):
    daily,y,ix,days,seed,u=case
    tr,va,sc,cf,te=ix
    z=bank.evaluate(ROOT[m])
    model_seed=seed if daily else seed+slot
    live=-1
    if daily:
        pred,desc=fit_sc(z,tr,y[tr],days//7,seed)
        live=compact_daily(bank,m,desc,pred)
        size=desc['bits']+PRICE[live]
        loaded=desc['bits']+PRICE[m]
        n=1
        p,word=None,None
        screen=pred[sc]
    else:
        if method=='restart':
            original,p=upstream.fit(z,y,ix,days,model_seed,'raw',u)
            size=loaded=original['native']
            word=None
        else:
            p,word=hourly(bank,m,y,ix,days,model_seed)
            size=loaded=len(word)
        screen=p.pred_screen
        n=p.n_candidates_searched
        assert 0<n<=44
        pred=None
    row=dict(mask=m,slot=slot,n=int(n),live=live,model=size,loaded=loaded,
             rice=rice(y[sc],screen,u),rmse=loss(y[sc],screen))
    return row,(z,p,word,pred)

def run_arm(x,fit,case,method):
    daily=case[0]
    start=cpu()
    bank=Layer1(x,fit)
    rows,private,clock=[],[],[]
    def ask(m,slot):
        row,payload=quote(bank,m,slot,case,method)
        rows.append(row)
        private.append(payload)
        if method!='oracle':plans(method,rows,daily)
        clock.append(cpu()-start)
        return row
    if method=='oracle':
        for m in range(64):ask(m,m)
        plan={'oracle':pick(rows),'min_count':pick(rows,'small')}
    else:
        probes(method,ask)
        plan=plans(method,rows,daily)
        assert len(rows)==8
        assert sum(r['n'] for r in rows)<=(8 if daily else 352)
    elapsed=cpu()-start
    return rows,private,plan,clock,elapsed

def evaluate(clean,case,row,payload):
    daily,y,ix,days,seed,u=case
    tr,va,sc,cf,te=ix
    z,p,word,pred=payload
    sigma=float(y[tr].std())
    if daily:
        ok=None
        reasons=[]
    else:
        pred=p.predictor_fn(z)
        if word is not None:
            replay=predict_mean(clean,word)
            np.testing.assert_allclose(pred,replay,atol=1e-10,rtol=1e-12)
            for ix0 in (sc,cf,te):assert rice(y[ix0],replay[ix0],u)==rice(y[ix0],pred[ix0],u)
        mission=upstream.MissionSpec('hourly','daily blocks partitioned before fitting',
                      primary_metric='mse',catastrophic_threshold=sigma)
        gate=upstream.Tier0Gatekeeper(mission,y[cf],y_screen=y[sc])
        ev=gate.evaluate_and_gate(replace(p,n_candidates_searched=352),cycle_idx=1)
        ok=bool(ev.accepted)
        reasons=list(ev.rejection_reasons)
    np.testing.assert_allclose(loss(y[sc],pred[sc]),row['rmse'],atol=1e-11,rtol=1e-11)
    assert rice(y[sc],pred[sc],u)==row['rice']
    diff=pred[te]-y[te]
    row.update(confirm=loss(y[cf],pred[cf]),cr=rice(y[cf],pred[cf],u),test=loss(y[te],pred[te]),
         trice=rice(y[te],pred[te],u),big=int((abs(diff)>sigma).sum()),peak=float(max(abs(diff))),
         digest=digest(pred[te]),accepted=ok,reasons=reasons)
    if word is not None:row['program']=word

def verify_fixture(path):
    x,parts,f,day=upstream.load(path)
    y=f['CO(GT)'].to_numpy(float)
    ix=[m&np.isfinite(y)&(y!=-200) for m in parts]
    d=json.loads((Path(upstream.__file__).parent/'trial/CO_6101_0.json').read_text())
    case=False,y,ix,day,6101,.01
    clean=Layer1(x,parts[0])
    count=0
    for method,ref in [('portfolio',d['rows'][:8]),('restart',[d['rows'][0]]+d['rows'][8:])]:
        rows,private,plan,_,_=run_arm(x,parts[0],case,method)
        for r,a,b in zip(rows,private,ref,strict=True):
            evaluate(clean,case,r,a)
            assert r['mask']==BASE[list(VIEWS).index(b['id'])]
            assert (r['n'],r['rice'],r['trice'],r['accepted'])==(b['n'],b['residual'],b['test_bits'],b['accepted'])
            np.testing.assert_allclose([r[k] for k in ('rmse','confirm','test')],
                   [b[k] for k in ('rmse','confirm','test')],atol=1e-10,rtol=1e-11)
            count+=1
    print('Reference CO 6101 verified, including common raw twice',count,flush=True)

def run(path,out,track):
    out.mkdir(exist_ok=True,parents=True)
    daily=track=='daily'
    if daily:
        blocks,days,part,dates,Y=read(path,out)
        x=blocks.mean(1)
        parts=[part==s for s in ('fit','gap','screen','confirm','test')]
        parts[1]=np.zeros(len(part),bool)
    else:
        x,parts,f,days=upstream.load(path)
        Y=f[[g+'(GT)' for g in ENDPOINTS]].to_numpy(float)
    assert np.max(np.sum(parts,axis=0))==1
    fit=parts[0]
    clean=Layer1(x.copy(),fit)
    perturbed=x.copy()
    perturbed[~fit]=7+1.2*x[~fit]
    alt=Layer1(perturbed,fit)
    for k in BASE:
        np.testing.assert_array_equal(clean.evaluate(ROOT[k])[fit],alt.evaluate(ROOT[k])[fit])
    for j,(gas,(_,u)) in enumerate(ENDPOINTS.items()):
        ref=Y[:,j]
        ix=[a&np.isfinite(ref)&(ref!=-200) for a in parts]
        jobs=[(s,0) for s in SEEDS]+[(SEEDS[0],r*(1 if daily else 24)) for r in (7,21)]
        for h,(seed,shift) in enumerate(jobs):
            y=ref.copy()
            for a in ix:y[a]=np.roll(ref[a],shift)
            case=daily,y,ix,days,seed,u
            methods=['portfolio','sieve']
            if (j+h)%2:methods.reverse()
            methods.append('oracle' if daily else 'restart')
            arms={key:run_arm(x,fit,case,key) for key in methods}
            assert len({v[0][0]['rmse'] for v in arms.values()})==1
            frozen={k:v[2].copy() for k,v in arms.items()}
            tag=f'{track}_{gas}_{seed}_{shift}'
            meta=dict(track=track,gas=gas,seed=seed,shift=shift,n=[int(a.sum()) for a in ix])
            result=dict(**meta,plans=frozen,arms={})
            clocks={}
            # Only now reveal confirmation and future labels to the evaluator.
            for key,(rows,private,plan,clock,elapsed) in arms.items():
                for r,p in zip(rows,private,strict=True):evaluate(clean,case,r,p)
                result['arms'][key]=rows
                clocks[key]=dict(stops=clock,cpu=elapsed)
            if daily:
                grid=result['arms']['oracle']
                for key in ('sieve','portfolio'):
                    for r in result['arms'][key]:
                        base=grid[r['mask']]
                        assert all(v==base[k] for k,v in r.items() if k!='slot')
            for kind,record in [('rows',result),('cpu',clocks)]:
                (out/(tag+'.'+kind+'.json')).write_text(json.dumps(record,sort_keys=True,allow_nan=False)+'\n')
            print(tag,[(k,round(v[-1],3)) for k,v in arms.items()],flush=True)

if __name__=='__main__':
    data,out,track=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    if track=='fixture':verify_fixture(data)
    elif track in ('hourly','daily'):run(data,out,track)
    else:raise ValueError(track)
