"""Train on one motor perturbation regime. Evaluate on the other in both directions."""
import numpy as np,pandas as pd,sys
from pathlib import Path
from model import fit,predict,save_book,masks,interval
from inputs import save

def history(states,steps):
    return np.stack([states[:,t-2:t+1] for t in steps],1).reshape(-1,3,states.shape[2])
def run(folder,out):
    d=pd.read_csv(folder/'magnetic.csv.gz')
    books=[];frames=[];rows=[]
    for axis in ('pitch','roll'):
        data=d[d.axis==axis].reset_index(drop=True)
        a,w=[data[[s+str(i) for i in range(7)]].values for s in ['a','w']]
        clock=np.tile(np.arange(7)*4,(len(data),1))
        state=np.stack([a,w,clock],axis=-1)
        h=history(state,range(2,6)); y=state[:,3:,:2].reshape(-1,2)
        for test,tr,va,te in masks(data.session.values,data.source.values,270611):
            targets=state[te,3:,:2]
            desc=dict(axis=axis,test=str(test),train_ids=data.id[tr].tolist(),valid_ids=data.id[va].tolist(),
                    test_ids=data.id[te].tolist(),models={})
            for output in range(2):
                for name,idx in [('full',[0,1,2]),('own',[output,2]),('no_clock',[0,1])]:
                    chosen,linear=fit(h[:,:,idx],y[:,[output]],tr.repeat(4),va.repeat(4),True)
                    desc['models'][name+str(output)]=(idx,chosen)
                    if name=='full':desc['models']['linear'+str(output)]=(idx,linear)
            books.append(desc)
            def step(x,names):
                r=[]
                for i,name in enumerate(names):
                    idx,m=desc['models'][name+str(i)]
                    r.append(predict(m,x[:,:,idx]))
                return np.hstack(r)
            for tag,names in [('full',['full']*2),('linear',['linear']*2),('own',['own']*2),
                              ('no_clock',['no_clock']*2),('cut_feedback',['full','own']),('cut_wing',['own','full'])]:
                frozen=step(h[te.repeat(4)],names).reshape(-1,4,2)
                # For recursion only the first 8 ms and the deterministic clock are supplied.
                prefix=state[te,:3].copy()
                forecast=[]
                for t in range(3,7):
                    z=step(prefix,names)
                    forecast.append(z)
                    prefix=np.concatenate([prefix[:,1:],np.c_[z,np.full(len(z),t*4)][:,None,:]],axis=1)
                auto=np.stack(forecast,1)
                np.testing.assert_allclose(auto[:,0],frozen[:,0],atol=1e-10)
                assert np.isfinite(auto).all()
                for mode,pred in [('updated',frozen),('recursive',auto)]:
                    tbl=data.loc[te,['id','session','source','axis','arm','direction']].copy()
                    tbl['model']=tag;tbl['mode']=mode
                    for j,s in enumerate(['angle','wing']):
                        tbl[s]=np.mean((pred[:,:,j]-targets[:,:,j])**2,axis=1)
                        tbl[s+'_end']=(pred[:,-1,j]-targets[:,-1,j])**2
                        for i in range(4):tbl[s+str(12+4*i)]=pred[:,i,j]
                    frames.append(tbl)
            print(axis,test,tr.sum(),va.sum(),te.sum(),[desc['models']['full'+str(i)][1]['terms'] for i in range(2)],flush=True)
    frame=pd.concat(frames,ignore_index=True)
    assert not frame.duplicated(['id','model','mode']).any()
    frame.to_csv(out/'loop_predictions.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    save_book(out/'loop_models.json.gz',books)
    result={}
    for (ax,mode),block in frame.groupby(['axis','mode']):
        for source in ('all','light','chronic'):
            v=block if source=='all' else block[block.source==source]
            group={k:f.sort_values('id') for k,f in v.groupby('model')}
            report={}
            for name in ('angle','wing','angle_end','wing_end'):
                y=group['full'][name].values
                report[name]={}
                for k,f in group.items():
                    vals=f[name].values
                    report[name][k]=dict(rmse=np.sqrt(vals.mean()),q95=np.sqrt(np.quantile(vals,.95)),maximum=np.sqrt(vals.max()),
                         **interval(y,vals,f.session.values))
            result[f'{ax}_{mode}_{source}']=report
            print(ax,mode,source,'skill vs own',np.round([v['own']['skill'] for v in report.values()],3),'rmse',np.round([v['full']['rmse'] for v in report.values()],2),flush=True)
    save(out/'loop_scores.json',result)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
