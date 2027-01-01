"""Preserve sessions and pulse direction while breaking within-flight pairings."""
import json,gzip,sys
from pathlib import Path
from model import predict,interval,masks
from confirm import restore
from inputs import save
from loop import history
import pandas as pd,numpy as np

def study(folder,out):
    d=pd.read_csv(folder/'magnetic.csv.gz')
    baseline=pd.read_csv(out/'loop_predictions.csv.gz')
    with gzip.open(out/'loop_models.json.gz') as f:
        frozen={(b['axis'],b['test']):b for b in json.load(f)}
    rng=np.random.default_rng(270619)
    report={};traces=[]
    for axis in ['pitch','roll']:
        block=d[d.axis==axis].reset_index(drop=True)
        a,w=[block[[s+str(i) for i in range(7)]].values for s in ['a','w']]
        x=np.stack([a,w,np.tile(np.arange(7)*4,(len(block),1))],axis=-1)
        h=history(x,range(2,6));y=x[:,3:,:2].reshape(-1,2)
        for i,output in enumerate(['angle','wing']):
            preds=[];shuffles=[];labels=[]
            for label,tr,va,te in masks(block.session.values,block.source.values,270611):
                qq=te.repeat(4)
                book=frozen[axis,label]
                for ix,key in [(tr,'train_ids'),(va,'valid_ids'),(te,'test_ids')]:
                    assert list(block.id[ix])==book[key]
                H=h[qq];Y=y[qq,i].reshape(-1,4)
                lab=block[te].reset_index(drop=True)
                replay={}
                for name in ('full','linear','own'):
                    idx,model=restore(book['models'][name+str(i)])
                    stored=baseline[(baseline['mode']=='updated')&(baseline.axis==axis)&(baseline.model==name)].set_index('id').loc[lab.id]
                    estimate=predict(model,H[:,:,idx]).reshape(-1,4)
                    truth=stored[[output+str(t) for t in [12,16,20,24]]].values
                    np.testing.assert_allclose(estimate,truth,rtol=0,atol=1e-10)
                    np.testing.assert_allclose(predict(model,np.ascontiguousarray(H[:,:,idx])).reshape(-1,4),truth,rtol=0,atol=1e-10)
                    np.testing.assert_allclose(stored[output],np.mean((estimate-Y)**2,axis=1),atol=1e-9)
                    replay[name]=estimate
                    if name=='full':
                        assert idx==[0,1,2]
                        m=model
                p=replay['full'];p_lin=replay['linear'];own_pred=replay['own']
                strata=list(lab.groupby(['session','direction','arm']).indices.values())
                # Matrix of source/recipient errors over the same four post-pulse steps.
                I,J=np.concatenate([np.array(np.meshgrid(ids,ids)).reshape(2,-1) for ids in strata],axis=1)
                patch=H.reshape(-1,4,3,3)[I].copy()
                patch[:,:,:,1-i]=H.reshape(-1,4,3,3)[J,:,:,1-i]
                false=predict(m,patch.reshape(-1,3,3)).reshape(-1,4)
                losses=np.full((len(lab),len(lab)),np.nan)
                losses[I,J]=np.mean((false-Y[I])**2,axis=1)
                prm=np.tile(np.arange(len(lab)),(1999,1))
                for ids in strata:prm[:,ids]=ids[np.argsort(rng.random((1999,len(ids))),axis=1)]
                shuffle=losses[np.arange(len(lab)),prm]
                assert np.isfinite(shuffle).all()
                shuffles.append(shuffle)
                row=lab[['id','source','session','arm','direction']].copy()
                row['axis']=axis;row['target']=output
                row['own']=np.mean((own_pred-Y)**2,axis=1);row['joint_linear']=np.mean((p_lin-Y)**2,axis=1)
                row['full']=np.mean((p-Y)**2,axis=1);row['mean_swap']=shuffle.mean(0)
                row['swappable']=np.sum(np.isfinite(losses),axis=1)>1
                preds.append(row);traces.append(row)
            frame=pd.concat(preds,ignore_index=True)
            sh=np.hstack(shuffles).mean(1);obs=frame.full.mean()
            report[axis+'_'+output]=dict(swappable=int(frame.swappable.sum()),total=len(frame),
               fraction=(1+int((sh<=obs).sum()))/2000,skill_vs_swap=1-obs/sh.mean(),null_mean_mse=sh.mean(),
               paired=interval(frame.full.to_numpy(),frame.mean_swap.to_numpy(),frame.session.to_numpy()))
            print(axis,output,report[axis+'_'+output])
    pd.concat(traces,ignore_index=True).to_csv(out/'stress.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    save(out/'stress.json',report)
if __name__=='__main__':study(*map(Path,sys.argv[1:]))
