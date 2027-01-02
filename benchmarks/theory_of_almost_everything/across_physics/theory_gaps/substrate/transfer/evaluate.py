"""Score saved packets and then diagnose errors. Never fit weights on new data."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import experiment as ex
import rates
import language as L
from train import save


def load(out,name):
    return json.loads((out/name).read_text())


def errors(packet,x,y):
    op,r,widths,coeff=L.unpack(packet)
    pred=ex.predictions(x,op,[coeff.get(i,0) for i in range(6)])
    now=x[:,:,0]
    levels=[]
    for a,b in widths:
        q=rates.decoded(pred,a)
        u=rates.decoded(now,b)
        levels.append(np.maximum(abs(q-y),abs(u-now)))
    err=np.stack(levels,axis=-1)
    # Compare vectorized scoring with a receiver that has no access to x.
    # Protocol failure is counted as a miss. Never discard overflow rows.
    out_of_range=(now < -L.ZERO)|(now>=L.ZERO)
    for i,j in np.ndindex(y.shape):
        h=x[i,j].tolist()
        assert pred[i,j]==L.predict(op,coeff,h)
        if out_of_range[i,j]:
            err[i,j,:]=-1
            continue
        s=L.send(packet,h)
        for k in range(3):
            if k:
                s=L.parent(packet,s,k-1)
            z,v=L.receive(packet,s,k)
            assert max(abs(z-y[i,j]),abs(v-h[0]))==err[i,j,k]
    return err,abs(pred-y)


def summary(a,e):
    fail=(a>e)|(a<0)
    return dict(n=a.size,miss=int(fail.sum()),max_error=int(a.max()),
                catastrophic=int(((a>2*e)|(a<0)).sum()),
                complete=int((~fail.any(axis=1)).sum()),overflow=int((a<0).sum()))


def overlap(tx,x):
    from scipy.spatial import cKDTree
    d=cKDTree(tx.reshape(-1,6)).query(x.reshape(-1,6),p=np.inf)[0]
    return dict(exact=int((d==0).sum()),within50=int((d<=50).sum()),n=len(d))


def diagnose(models,plan,tx,ty,x,y):
    # These retrospective calculations cannot change any frozen forecast.
    result={}
    for sample,a,b in [('new',x,y),('union',np.vstack((tx,x)),np.vstack((ty,y)))]:
        m=rates.observed(models,a,b)
        target=next(v for v in m if v['op']==plan['op'])
        result[sample]=dict(best=rates.optimum(m,'empirical'),
                            fixed=rates.fixed(target,'empirical'),
                            smallest_max_raw=min(int(abs(ex.predictions(a,v['op'],v['w'])-b).max()) for v in m),
                            feasible=sum(rates.schedule(v,'empirical') is not None for v in m),
                            fixed_best_errors=[min(c) for c in target['observed']])
    return result


def run(folder,out):
    locked=load(out,'locked.json')
    assert list(ex.source_bits())==locked['program']
    plans=locked['plans']
    main=plans['robust']
    models=load(out,'models.json')
    tx,ty=ex.read(folder,ex.TRAIN,20)
    detail=[]
    aggregate=[]
    diagnostic={}
    for group,files,start in [('train',ex.TRAIN,20),('test',ex.TEST,20),('early',ex.TEST,5)]:
        x,y=ex.read(folder,files,start)
        packets={k:bytes.fromhex(v['packet']) for k,v in plans.items()
                 if k in ['robust','empirical','same_zero','same_empirical',
                          'constant_speed','persistence','zero_predictor','robust_1']}
        forecasts={}
        for method,packet in packets.items():
            a,d=errors(packet,x,y)
            forecasts[method]=a
            if method in ['robust','empirical','constant_speed','persistence']:
                forecasts[method+'_raw']=np.repeat(d[:,:,None],3,axis=2)
        for method,a in forecasts.items():
            for j,e in enumerate(L.TOL):
                tags=dict(group=group,method=method,e=e)
                aggregate.append(dict(**tags,**summary(a[:,:,j],e)))
                for i,f in enumerate(files):
                    detail.append(dict(**tags,file=f,**summary(a[i:i+1,:,j],e)))
        raw=forecasts['robust_raw'][:,:,0]
        err=forecasts['robust']
        bad=raw>main['r']
        covered=(~bad)&(err[:,:,0]>=0)
        assert np.all(err[covered]<=L.TOL)
        if group=='train':
            assert not bad.any() and np.all(forecasts['empirical']<=L.TOL)
        diagnostic[group]=dict(overlap=overlap(tx,x),exceed_radius=int(bad.sum()),
            covered_complete=int(covered.all(axis=1).sum()),forecast_max_per_run=raw.max(axis=1).tolist(),
            files=files,retrospective=diagnose(models,main,tx,ty,x,y))
    for name,rows in [('metrics.csv',aggregate),('runs.csv',detail)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
    save(out,'diagnostic.json',diagnostic)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
