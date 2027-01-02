"""Leave one intervention regime out. Horizontal frame is anchored at forecast time."""
from pathlib import Path
import sys,numpy as np,pandas as pd
from scipy.io import loadmat
from six import read
from model import fit,predict,save_book,masks,interval
from inputs import save
AXES=['forward','lateral','vertical','roll','pitch','yaw']
def angular(x):
    q=x.copy();q[...,3:]=(q[...,3:]+180)%360-180
    return q
def position(dat,d):
    yaw={}
    for p in sorted((dat/'opto_data').glob('*/*/*accelStruct.mat')):
        v=loadmat(p,simplify_cells=True)['avgBodyAccelStruct']
        t=v['t'];k=int(np.argmin(abs(t-.012)))
        assert abs(t[k]-.012)<1e-8
        for i,(a,b) in enumerate(zip(v['exprNumMat'],v['movNumMat'])):
            key=f"{p.parent.parent.name.split('_')[0]}_{p.parent.name}_{a}_{b}"
            assert key not in yaw
            yaw[key]=v['anglePosMat'][i,k,2]
    phi=np.asarray([yaw[k] for k in d.id])
    x,y=read(dat,d)
    def aligned(t):
        z=t.copy();c=np.cos(phi)[:,None];s=np.sin(phi)[:,None]
        z[:,:,0]=c*t[:,:,0]+s*t[:,:,1]
        z[:,:,1]=-s*t[:,:,0]+c*t[:,:,1]
        np.testing.assert_allclose(np.linalg.norm(z[:,:,:2],axis=-1),np.linalg.norm(t[:,:,:2],axis=-1),atol=1e-11)
        return z
    return aligned(x),aligned(y)[:,-1]
def run(dat,out):
    d=pd.read_csv('../../../results/motor.csv.gz')
    h,y=position(dat,d)
    r=np.linalg.norm(h[:,:,3:].sum(1),axis=1)
    pred=dict(rate=angular(h[:,-1]*4.5),hold=np.zeros_like(y))
    for k in ['joint','linear','own']:pred[k]=np.full_like(y,np.nan)
    fast=np.zeros(len(d),bool);books=[]
    for label,tr,va,te in masks(d.session.to_numpy(),d.source.to_numpy(),270721):
        assert not set(d.session[te])&set(d.session[tr|va])
        cut=float(np.quantile(r[tr],.9));fast[te]=r[te]>cut
        m,lin=fit(h,y,tr,va,True)
        pred['joint'][te]=angular(predict(m,h[te]))
        pred['linear'][te]=angular(predict(lin,h[te]))
        rec=dict(test=label,cut=cut,train=sorted(set(d.session[tr])),val=sorted(set(d.session[va])),held=sorted(set(d.session[te])),
                 joint=m,linear=lin,own={})
        for i,k in enumerate(AXES):
            a=np.ascontiguousarray(h[:,:,i:i+1]);w,_=fit(a,y[:,i:i+1],tr,va,True)
            rec['own'][k]=w;pred['own'][te,i]=predict(w,a[te]).ravel()
        books.append(rec)
    f=d[['id','session','source','driver']].copy();f['fast']=fast;f['prefix_norm']=r
    for name,z in dict(actual=y,**pred).items():
        assert np.isfinite(z).all()
        for i,k in enumerate(AXES):f[name+'_'+k]=z[:,i]
    f.to_csv(out/'six_predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    save_book(out/'six_models.json.gz',books)
    loss={k:angular(a-y)**2 for k,a in pred.items()}
    result={'axes':AXES,'terms':{q['test']:q['joint']['terms'] for q in books}}
    for g,take in [('all',np.ones(len(d),bool)),('fast',fast),('activation',d.source.eq('activation').values),('silencing',d.source.eq('silencing').values)]:
        summary=dict(n=int(take.sum()),sessions=d.session[take].nunique(),
                     rmse={k:np.sqrt(v[take].mean(0)) for k,v in loss.items()})
        for k in ['rate','own','linear']:
            summary[k]=[interval(loss['joint'][take,i],loss[k][take,i],d.session.values[take],270722+i) for i in range(6)]
        result[g]=summary
        print(g,summary['n'],[(k,np.round([v['skill'] for v in summary[k]],3)) for k in ('rate','own','linear')])
    save(out/'six.json',result)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
