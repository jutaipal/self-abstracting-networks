"""Post hoc diagnostic panel, no tuning or change to the primary experiment."""
from pathlib import Path
import json,sys
import numpy as np
import pandas as pd
from fit import read,DOSE,TIME
from score import observed

def rms(x):
    return np.sqrt(np.mean(x*x))

def auc(scale,event):
    u,ix=np.unique(scale,return_inverse=True)
    good=np.bincount(ix.ravel(),weights=(~event).ravel(),minlength=len(u))
    bad=np.bincount(ix.ravel(),weights=event.ravel(),minlength=len(u))
    if min(good.sum(),bad.sum())==0:
        return np.nan
    return np.dot(bad,np.cumsum(good)-good/2)/(good.sum()*bad.sum())

def metrics(rows):
    V=np.concatenate(rows,axis=1)
    y,p,s=V.transpose(2,0,1)
    e=p-y
    z=e/s
    event=abs(e)>1
    weak=(abs(y)>.05)&(abs(y)<=.2)
    strong=abs(y)>.5
    inverted=y*p<0
    # Standard normal deciles, so no SciPy dependency.
    cut=[-1.281551566,-.841621234,-.524400513,-.253347103,0,.253347103,.524400513,.841621234,1.281551566]
    pit=np.bincount(np.digitize(z,cut).ravel(),minlength=10)/z.size
    return dict(rmse=rms(e),mae=abs(e).mean(),nll=(.5*z**2+np.log(s)+.5*np.log(2*np.pi)).mean(),
        coverage90=(abs(z)<=1.644853627).mean(),pit_total_variation=.5*abs(pit-.1).sum(),
        q99_abs=np.quantile(abs(e),.99),cat_rate=event.mean(),resistance=1-event.mean(),
        worst_resistance=1-event.mean(axis=1).max(),severity=abs(e[event]).mean() if event.any() else np.nan,
        cat_detection_auroc=auc(s,event),weak_rmse=rms(e[weak]),strong_rmse=rms(e[strong]),
        effect_std_ratio=p.std()/y.std(),response_slope=np.mean((p-p.mean())*(y-y.mean()))/np.var(y),
        tail_ratio=np.quantile(abs(p),.95)/np.quantile(abs(y),.95),sign_flip=inverted.mean(),
        flip_up=inverted[y>0].mean(),flip_down=inverted[y<0].mean(),bias_rms=rms(e.mean(axis=1)),
        **{f'pit{i}':v for i,v in enumerate(pit)})

def main(freeze,out):
    js=json.loads((freeze/'log20.json').read_text())
    P=np.load(freeze/'log20.npz')
    ids=js['compounds']
    gs={}
    # Additive f(d)+a*q(t), with q=-.5 or +.5. Diagnose held doses only.
    x=DOSE/.85
    q=(TIME-48)/48.
    K=np.exp(-.5*(x[:,None]-x[None,:])**2)+np.outer(q,q)
    for f in js['folds']:
        t,v,r,a,h=[f[k] for k in ('test','visit','rep','train','kind')]
        Y=observed(ids,r,v,'log',t)
        X=read(ids,r,v,'log',a)
        S=np.broadcast_to(np.maximum(.05,np.sqrt(np.mean(X**2,axis=(1,2),keepdims=True))),Y.shape)
        preds={name:P[f['key']+'_'+name] for name in f['models']}
        if h=='dose':
            B=np.linalg.solve(K[np.ix_(a,a)]+.25*np.eye(len(a)),K[np.ix_(a,t)])
            preds['additive']=np.einsum('st,csg->ctg',B,X)
        for model,est in preds.items():
            u=np.stack((Y,est,S),axis=-1).reshape(len(ids),-1,3)
            gs.setdefault((h,model),[]).append(u)
    frame=pd.DataFrame([dict(task=k,model=m,**metrics(v)) for (k,m),v in gs.items()])
    frame.to_csv(out/'effects.tsv',index=False,sep='\t',float_format='%.10g',na_rep='NA')
    print(frame[frame.task.eq('dose')][['model','rmse','coverage90','cat_rate','sign_flip','effect_std_ratio']])
if __name__=='__main__':
    main(*map(Path,sys.argv[1:3]))
