"""Test for any remaining benefit after a shared affine calibration control."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import choose_feedback as cf
from circular_summary import here,read
from run import write


def one(job):
    scale,seed = job
    x,y,xx,_,vx,tx,eff = cf.deep.challenge(seed,scale)
    _,net = next(cf.deep.train(x,y,cf.deep.start(seed,x.shape[1]),(128,),.004))
    rows = []
    for policy in ('feedback','local','random'):
        options = []
        for name,gain,t,v,p in cf.candidates(xx,vx,tx,net,seed,policy):
            a,b = np.linalg.lstsq(np.column_stack([v,np.ones(len(v))]),y,rcond=None)[0]
            options.append(dict(active=name,gain=gain,steps=t,a=a,b=b,
                                before=np.mean((v-y)**2),after=np.mean((a*v+b-y)**2),
                                prediction=a*p+b))
        controls = [(policy,min(options,key=lambda r:r['after']))]
        if policy=='feedback':
            controls += [('affine',options[0]),('post',min(options,key=lambda r:r['before'])),
                         ('once',min((r for r in options if r['steps']<=1),key=lambda r:r['after']))]
        for mode,row in controls:
            q = row.copy()
            pred = q.pop('prediction')
            rare = eff[:,1]>0
            rows.append(dict(seed=seed,scale=scale,policy=mode,**q,**cf.deep.metrics(pred,eff),
                             rare=np.mean((pred[rare]-eff[rare]@[2.,-3.])**2)))
    return rows


def report():
    data = read('calibrated')
    ref = read('choice').query("policy=='affine'").set_index(['seed','scale']).risk
    rows = []
    for metric in ['risk','rare']:
        piv = data.pivot(index=['seed','scale'],columns='policy',values=metric)
        if metric=='risk':
            np.testing.assert_allclose(ref.sort_index(),piv.affine)
        for control in ['affine','feedback']:
            gain = piv[control].to_numpy()[:,None]-piv
            block = gain.groupby('seed').mean().to_numpy()
            ids = np.random.default_rng(184).integers(len(block),size=(10000,len(block)))
            lo,hi = np.percentile(block[ids].mean(1),[2.5,97.5],axis=0)
            rows.append(pd.DataFrame(dict(metric=metric,reference=control,mean=piv.mean(),
                                         gain=gain.mean(),lo=lo,hi=hi,wins=(gain>0).sum())))
    table = pd.concat(rows)
    table.to_csv(here/'calibrated_summary.tsv',sep='\t',float_format='%.9g')
    print(table.round(6))
    print(data.groupby(['scale','policy']).risk.mean().unstack().round(5))


if __name__=='__main__':
    jobs = [(a,s) for s in range(9701,9733) for a in (1,3,5,10)]
    with ProcessPoolExecutor(6) as pool:
        write('calibrated.tsv',[row for batch in pool.map(one,jobs) for row in batch])
    report()
