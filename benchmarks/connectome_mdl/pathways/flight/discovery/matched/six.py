"""Six-axis endpoint forecast from prefixes only. No sensory input in this study."""
from pathlib import Path
import sys
import numpy as np, pandas as pd
from scipy.io import loadmat
from model import fit,predict,masks,interval,save_book
from inputs import save

AX=['X','Y','Z','roll','pitch','yaw']
def read(dat,d):
    rec={}
    for p in sorted((dat/'opto_data').glob('*/*/*accelStruct.mat')):
        v=loadmat(p,simplify_cells=True)['avgBodyAccelStruct']
        t=v['t']; times=np.array([0,4,8,12,18,24,30])/1000
        knot=np.argmin(abs(t[:,None]-times[None,:]),axis=0)
        np.testing.assert_allclose(t[knot],times,atol=1e-9)
        assert np.all(np.diff(t)>0)
        angles=v['anglePosMat'][:,knot,:][:,:,[1,0,2]]
        def change(i,j):
            sl=slice(knot[i],knot[j]+1)
            dx=1000*np.trapezoid(v['linearVelMat'][:,sl,:],t[sl],axis=1)
            da=np.degrees(np.angle(np.exp(1j*(angles[:,j]-angles[:,i]))))
            return np.c_[dx,da]
        h=np.stack([change(i,i+1) for i in range(3)],axis=1)
        y=np.stack([change(3,i) for i in range(4,7)],axis=1)
        keys=zip(v['exprNumMat'],v['movNumMat'])
        for i,(exp,mov) in enumerate(keys):
            key=f"{p.parent.parent.name.split('_')[0]}_{p.parent.name}_{exp}_{mov}"
            assert key not in rec
            rec[key]=h[i],y[i]
    h,y=[np.stack(z) for z in zip(*(rec[k] for k in d.id))]
    delta=h.sum(1)+y[:,-1,:]
    delta[:,3:]=(delta[:,3:]+180)%360-180
    np.testing.assert_allclose(delta,d[['v'+str(i) for i in range(32,38)]].values,atol=1e-9)
    assert np.unique(h.reshape(len(h),-1),axis=0).shape[0]==len(d)==1152
    return h,y

def study(dat,out):
    d=pd.read_csv(out/'motor.csv.gz')
    h,y=read(dat,d)
    pred={'hold':np.zeros_like(y),'rate':h[:,-1:,:]*np.array([1.5,3.,4.5])[None,:,None]}
    for k in ['joint','linear','own','gap']:pred[k]=np.full_like(y,np.nan)
    books=[]
    for label,tr,va,te in masks(d.session.values,d.source.values,270621):
        rec=dict(test=str(label),train=d.id[tr].tolist(),val=d.id[va].tolist(),ids=d.id[te].tolist(),models={})
        for tag,x in [('joint',h),('gap',h[:,:2])]:
            x=np.ascontiguousarray(x)
            m,lin=fit(x,y.reshape(len(y),-1),tr,va,True)
            pred[tag][te]=predict(m,x[te]).reshape(-1,3,6)
            rec['models'][tag]=m
            if tag=='joint':
                rec['models']['linear']=lin
                pred['linear'][te]=predict(lin,x[te]).reshape(-1,3,6)
        for i,ax in enumerate(AX):
            x=np.ascontiguousarray(h[:,:,i:i+1])
            m,_=fit(x,y[:,:,i],tr,va,True)
            pred['own'][te,:,i]=predict(m,x[te])
            rec['models'][ax]=m
        print(label,rec['models']['joint']['terms'])
        books.append(rec)
    save_book(out/'six_models.json.gz',books)
    meta=d[['id','session','driver','source']].copy()
    frames=[];log={}
    for j,ms in enumerate([6,12,18]):
        frame=meta.copy();frame['ms']=ms
        for name,z in dict(actual=y,**pred).items():
            assert np.isfinite(z).all()
            for i,ax in enumerate(AX):frame[name+'_'+ax]=z[:,j,i]
        frames.append(frame)
        report={}
        for label in ['all','activation','silencing']:
            ids=(d.source==label).values if label!='all' else np.ones(len(d),bool)
            summary={}
            for i,ax in enumerate(AX):
                def err(z):
                    delta=z[ids,j,i]-y[ids,j,i]
                    if i>=3:delta=(delta+180)%360-180
                    return delta**2
                losses={k:err(v) for k,v in pred.items()}
                summary[ax]={k:dict(rmse=a.mean()**.5,**interval(losses['joint'],a,d.session.values[ids])) for k,a in losses.items()}
                summary[ax]['gap_vs_rate']=interval(losses['gap'],losses['rate'],d.session.values[ids])
            report[label]=summary
            if ms==18:
                for k in ['rate','linear','own','gap_vs_rate']:
                    print(ms,label,k,np.round([v[k]['skill'] for v in summary.values()],3))
        log[str(ms)]=report
    save(out/'six.json',log)
    pd.concat(frames).to_csv(out/'six_predictions.csv.gz',index=False,float_format='%.8g',compression=dict(method='gzip',mtime=0))
if __name__=='__main__':study(*map(Path,sys.argv[1:]))
