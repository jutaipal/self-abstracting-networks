"""Transport both fixed pitch models to a third genetic panel. Do not refit."""
from pathlib import Path
import sys,gzip,json
import pandas as pd,numpy as np
from scipy.io import loadmat
from records_matched import splines
from model import predict,interval
from inputs import save

def restore(pair):
    def tree(z):return tuple(tree(v) for v in z) if type(z)==list else z
    idx,m=pair
    obj={k:np.array(m[k]) for k in ['center','scale','mean','sd','coef','ys','ym']}
    obj['terms']=[tree(t) for t in m['terms']]
    return idx,obj
def heldout(root,folder,out):
    d=loadmat(next((root/'dat/controller_fit_data').glob('b1_chronic_silence_intersection/*Pitch.mat')),simplify_cells=True)
    prior=pd.read_csv(folder/'magnetic.csv.gz')
    devdates=set(v.split('_')[-1] for v in prior.session)
    states=[];meta=[];skip=[]
    times=np.arange(0,25,4)
    for j,(r,s) in enumerate(zip(d['controller_fit_struct_all'],splines(d),strict=True)):
        assert r['c_pitch'][0][3][-2]==j+1
        date=r['rootPath'].replace(chr(92),'/').strip('/').split('_')[-1]
        assert date not in devdates
        np.testing.assert_allclose(r['pulseTiming'],[0,.007])
        key=f"{r['ExprNum']}_{r['MovNum']}"
        wt=(r['fwdFlipTimes']*1000).round(7);at=(s.breaks[:-1]*1000).round(8)
        if min(wt)>0 or (np.diff(wt)<=0).any():
            skip.append(key);continue
        angle=s.coefs[np.searchsorted(at,times,side='right')-1,-1]
        wing=r['deltaPhiFront'][np.searchsorted(wt,times,side='right')-1]
        assert at[0]<=0 and at[-1]>=24
        states.append(np.column_stack([angle-angle[0],wing,times]))
        meta.append(dict(session=date,id=key,driver=r['driver'],effector=r['effector']))
    state=np.stack(states)
    meta=pd.DataFrame(meta)
    assert not meta.id.duplicated().any()
    # Check trajectory overlap against every development trajectory on this grid.
    pre=prior[[f'a{i}' for i in range(7)]].values
    nearest=np.linalg.norm(state[:,None,:,0]-pre[None],axis=-1).min()
    assert nearest>1e-5
    books=[w for w in json.load(gzip.open(folder/'loop_models.json.gz')) if w['axis']=='pitch']
    assert len(books)==2
    result=dict(n=len(meta),sessions=meta.session.nunique(),excluded=skip,nearest_angle_trace=float(nearest),scores={})
    frame=[]
    for mode in ['updated','recursive']:
        preds={}
        for b in books:
            tag='trained_light' if b['test']=='chronic' else 'trained_chronic'
            preds[tag]={}
            for name in ['full','own','linear','no_clock']:
                mods=[restore(b['models'][name+str(i)]) for i in range(2)]
                past=state[:,:3].copy();series=[]
                for t in range(3,7):
                    z=np.hstack([predict(m,past[:,:,idx]) for idx,m in mods])
                    series.append(z)
                    if mode=='recursive':
                        past=np.concatenate([past[:,1:],np.c_[z,np.full(len(z),4*t)][:,None,:]],axis=1)
                    else:past=state[:,t-2:t+1]
                preds[tag][name]=np.stack(series,axis=1)
        preds['mean']={k:.5*(preds['trained_light'][k]+preds['trained_chronic'][k]) for k in preds['trained_light']}
        for key,vals in preds.items():
            for i,signal in enumerate(['angle','wing']):
                target=state[:,3:,i]
                losses={k:np.mean((z[:,:,i]-target)**2,axis=1) for k,z in vals.items()}
                scores={k:dict(rmse=np.sqrt(v.mean()),**interval(losses['full'],v,meta.session.values)) for k,v in losses.items()}
                result['scores'][mode+'_'+key+'_'+signal]=scores
                a=meta.copy();a['model']=key;a['mode']=mode;a['signal']=signal
                for k,z in dict(actual=state[:,3:,:2],**vals).items():
                    for t in range(4):a[k+str(12+t*4)]=z[:,t,i]
                frame.append(a)
                print(mode,key,signal,round(scores['own']['skill'],3),np.round(scores['own']['ci'],3),round(scores['linear']['skill'],3))
    print(result['n'],result['sessions'],skip)
    pd.concat(frame,ignore_index=True).to_csv(out/'independent.csv.gz',index=False,compression=dict(method='gzip',mtime=0))
    save(out/'independent.json',result)
if __name__=='__main__':heldout(*map(Path,sys.argv[1:]))
