"""Whole-manoeuvre evaluation. All horizons re-use a frozen 5 ms model."""
import sys,json,gzip
from pathlib import Path
import numpy as np,pandas as pd
from synth import *
from inputs import parts,save,SEED
AXES=['forward','lateral','vertical','roll','pitch','yaw']
def split(d):
    rng=np.random.default_rng(SEED)
    keys=np.array([z['id'] for z in d])
    label=np.array([z['kind'] for z in d])
    folds=np.full(len(d),-1,int)
    for k,offset in [('evasion',0),('saccade',2)]:
        ix=rng.permutation(np.flatnonzero(label==k))
        folds[ix]=(np.arange(len(ix))+offset)%5
    assert len(set(keys))==135 and (np.bincount(folds)==27).all()
    return folds
def sample(d,ix):return [v for a,v in zip(ix,d) if a]
def heading_matrix(angle):
    frame=Rotation.from_euler('z',angle[:,None]).as_matrix()
    c,s=np.cos(angle),np.sin(angle)
    z=np.zeros_like(c)
    manual=np.stack([c,-s,z,s,c,z,z,z,z+1],axis=-1).reshape(-1,3,3)
    np.testing.assert_allclose(frame,manual,rtol=0,atol=1e-12)
    return frame
def evalbatch(d,mode):
    starts=[np.arange(N,len(z['state'])-MAX+1) if mode=='rolling' else np.array([N]) for z in d]
    rows=collect(d,starts)
    e=rows['e'];ts=rows['t'];p=rows['P'];r=rows['R']
    angle=np.arctan2(r[:,1,0],r[:,0,0])
    frame=heading_matrix(angle)
    lengths=np.array([len(z['state']) for z in d])[e]-ts
    last=MAX if mode=='rolling' else int(lengths.max())
    def gather(name):
        return np.concatenate([z[name][np.minimum(s[:,None]+np.arange(1,last+1),len(z['state']))] for s,z in zip(starts,d)])
    return dict(rows=rows,frame=frame,lengths=lengths,last=last,pt=gather('p'),rt=gather('r'),
                ids=np.array([z['id'] for z in d])[e],kinds=np.array([z['kind'] for z in d])[e])
def forecast(batch,model):
    # After the observation boundary the only recurrent inputs are predictions.
    rows=batch['rows']
    h=rows['h'].copy();R=rows['R'].copy();P=rows['P'].copy()
    omega=h[:,-1,3:]
    velocity=vec(R@transpose(exp(omega)),h[:,-1,:3])
    pp=[];rr=[];clipped=[]
    for step in range(batch['last']):
        if model is None:
            P=P+velocity;R=R@exp(omega);clip=np.zeros(len(h),bool)
        else:
            y,clip=modelstep(model,h,R)
            P=P+vec(R,y[:,:3]);R=R@exp(y[:,3:])
            h=np.concatenate([h[:,1:],y[:,None]],axis=1)
        pp.append(P);rr.append(R);clipped.append(clip)
    return np.stack(pp,1),np.stack(rr,1),np.stack(clipped,1)
def errors(batch,pp,rr):
    # Level heading frame for position, body log rotation for attitude.
    e=transpose(batch['rt'])@rr
    dp=np.einsum('nji,nkj->nki',batch['frame'],pp-batch['pt'])
    rot=logarithm(e.reshape(-1,3,3)).reshape(*dp.shape)
    return np.concatenate([10*dp,np.degrees(rot)],axis=-1)
def runset(test,models,fold,verify):
    result=[];raw={};plate=None
    for mode in ('rolling','prefix'):
        batch=evalbatch(test,mode);rows=batch['rows']
        for label,model in {'constant':None,**models}.items():
            pp,rr,cl=forecast(batch,model)
            if verify and label=='full':
                other=dict(batch,pt=np.zeros_like(pp),rt=np.zeros_like(rr))
                z=forecast(other,model)
                for a,b in zip(z,(pp,rr,cl)):np.testing.assert_array_equal(a,b)
            err=errors(batch,pp,rr)
            assert np.isfinite(err).all()
            times=HORIZONS if mode=='rolling' else ('end',)
            for t in times:
                dt=batch['lengths'] if t=='end' else np.full(len(err),t)
                select=err[np.arange(len(dt)),dt-1]
                used=(np.arange(cl.shape[1])[None,:]<dt[:,None])
                for j,z in enumerate(test):
                    idx=rows['e']==j
                    sq=np.mean(select[idx]**2,axis=0)
                    result.append(dict(fold=fold,id=z['id'],kind=z['kind'],method=label,
                        horizon='end' if t=='end' else str(5*t),n=int(idx.sum()),ms=int(dt[idx][0]*5),
                        clipped=int((cl[idx]&used[idx]).sum()),calls=int(used[idx].sum()),**dict(zip(AXES,sq))))
            if label in ('full','linear','constant','unguided','shuffled'):
                for j,z in enumerate(test):
                    idx=rows['e']==j
                    length=batch['last'] if mode=='rolling' else batch['lengths'][j]
                    path=f"{z['id']:03d}_{label}_{mode}"
                    raw[path]=err[idx,:length].astype('f4')
    return result,raw
def report(frame):
    report={}
    for h in ['5','15','30','end']:
        ff=frame[frame.horizon==h]
        mat={k:v.sort_values('id')[AXES].to_numpy() for k,v in ff.groupby('method')}
        mse={k:v.mean(0) for k,v in mat.items()}
        diffs={}
        # Fixed predictions. Bootstrap complete trajectories rather than frames.
        names=sorted(mat);n=len(mat['full'])
        weights=np.random.default_rng(SEED+1).multinomial(n,np.ones(n)/n,2000)
        for k in names:
            g=1-(weights@mat['full'])/np.maximum(1e-30,weights@mat[k])
            diffs[k]=dict(skill=1-mse['full']/mse[k],lo=np.quantile(g,.025,axis=0),hi=np.quantile(g,.975,axis=0))
        report[h]=dict(rmse={k:np.sqrt(mse[k]) for k in names},gain_against=diffs,
                       clips={k:[int(f.clipped.sum()),int(f.calls.sum())] for k,f in ff.groupby('method')})
    return report
def write_programs(path,programs):
    raw=json.dumps(programs,allow_nan=False,default=lambda x:x.tolist(),separators=(',',':')).encode()
    path.write_bytes(gzip.compress(raw,mtime=0))
def run(root,dest):
    records,_=parts(root/'motion')
    D=blocks(records);folds=split(D)
    with np.load(dest/'prior.npz') as z:
        pri=priors(z['A'],z['G'])
    stats=[];programs=[];arrays={}
    save(dest/'folds.json',[dict(id=z['id'],kind=z['kind'],fold=i) for z,i in zip(D,folds)])
    # Each test fold is untouched by its own model fit. Also transfer between
    # manoeuvre types, using only source-type validation in either direction.
    for k in range(7):
        if k<5:te=folds==k;va=folds==(k+1)%5
        else:
            te=np.array([b['kind']==('saccade' if k==5 else 'evasion') for b in D])
            va=(~te)&(folds==0)
        tr=~(te|va)
        assert not (te&va).any()
        train,valid,test=[sample(D,ix) for ix in (tr,va,te)]
        assert len(set(z['id'] for z in train+valid+test))==len(D)
        frozen=freeze(train,valid,pri)
        models={m:frozen[m] for m in ('full','linear','unguided','shuffled','no_product','memoryless','wings_only','no_opto')}
        programs.append(dict(fold=k,train=[v['id'] for v in train],valid=[v['id'] for v in valid],
                             test=[v['id'] for v in test],models=models))
        scores,files=runset(test,models,k,True)
        stats+=scores
        if k<5:arrays.update(files)
        print(k,len(test),len(frozen['full']['terms']),frozen['full']['lam'],flush=True)
    frame=pd.DataFrame(stats)
    primary=frame[frame.fold<5]
    assert len(primary)==135*9*4 and not primary.duplicated(['id','method','horizon']).any()
    frame.to_csv(dest/'errors.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    write_programs(dest/'programs.json.gz',programs)
    out=dict(seed=SEED,operators=len(TREES),axes=AXES,units=['mm']*3+['deg']*3,overall=report(primary),
             evasion=report(primary[primary.kind=='evasion']),saccade=report(primary[primary.kind=='saccade']),
             to_saccade=report(frame[frame.fold==5]),to_evasion=report(frame[frame.fold==6]))
    save(dest/'summary.json',out)
    # Store compact residuals for all 135 autonomous flights and 30 ms endpoints.
    keep={k:(v if k.endswith('prefix') else v[:,-1]) for k,v in arrays.items()}
    np.savez_compressed(dest/'residuals.npz',**keep)
    for k,r in out['overall'].items():
        print(k,r['rmse']['full'].round(4),'skill',r['gain_against']['constant']['skill'].round(3),
              'lin',r['gain_against']['linear']['skill'].round(3),'no G',r['gain_against']['unguided']['skill'].round(3))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
