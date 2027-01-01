"""Autonomous free runs from frozen increment models, 20 ms prefix only.
Score pose in the experiment's original XYZ frame and local attitude errors.
No heading conversion or ongoing access to measured motion.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import gzip,json,sys
from scipy.spatial.transform import Rotation as Rot
from inputs import save,parts
from synth import priors,blocks,N,DT,modelstep,check_route
AXES=['X','Y','Z','roll','pitch','yaw']
def tupleterm(t):return tuple(tupleterm(z) if type(z)==list else z for z in t)
def restore(m):
    return {k:([tupleterm(t) for t in v] if k=='terms' else np.array(v) if k in
       ['mean','sd','center','scale','coef','B','gain'] else v) for k,v in m.items()}
def free(model,prefix,steps):
    # Prefix contains position and orientation through 20 ms only.
    P,R=prefix
    assert P.shape[1:]==(N+1,3) and R.shape[1:]==(N+1,3,3)
    n=len(P)
    dp=np.einsum('ntji,ntj->nti',R[:,:-1],np.diff(P,axis=1))
    dw=Rot.from_matrix((R[:,:-1].swapaxes(2,3)@R[:,1:]).reshape(-1,3,3)).as_rotvec().reshape(n,N,3)
    h=np.concatenate([dp,dw],axis=2)
    pos=P[:,-1];att=Rot.from_matrix(R[:,-1])
    velocity=P[:,-1]-P[:,-2]
    anchor=Rot.from_rotvec(dw[:,-1])
    pos_sequence=[];rot_sequence=[];clips=[]
    for _ in range(steps):
        if model is None:
            pos=pos+velocity;att=att*anchor;clip=np.zeros(n,bool)
        else:
            prediction,clip=modelstep(model,h,att.as_matrix())
            pos=pos+att.apply(prediction[:,:3]);att=att*Rot.from_rotvec(prediction[:,3:])
            h=np.concatenate([h[:,1:],prediction[:,None,:]],axis=1)
        pos_sequence.append(pos);rot_sequence.append(att.as_matrix());clips.append(clip)
    return np.stack(pos_sequence,1),np.stack(rot_sequence,1),np.stack(clips,1)
def test(root,dest):
    data=blocks(parts(root/'motion')[0])
    folds=json.loads((dest/'folds.json').read_text())
    book=json.load(gzip.open(dest/'increment_models.json.gz'))
    with np.load(dest/'prior.npz') as z:pri=priors(z['A'],z['G'])
    allrows=[];records={}
    for entry in book:
        k=entry['fold'];test=[d for d,info in zip(data,folds) if info['fold']==k]
        assert len(test)==27
        prefix=(np.stack([d['p'][:N+1] for d in test]),np.stack([d['r'][:N+1] for d in test]))
        lengths=[len(d['p'])-N-1 for d in test]
        for key,m in dict(constant=None,**entry['models']).items():
            model=None if m is None else restore(m)
            if m is not None:check_route(model,pri[key])
            pp,rr,cl=free(model,prefix,max(lengths))
            # Prediction slicing uses only the end of each movie. Future data
            # enter exclusively in scoring, with the same origins for all models.
            for j,d in enumerate(test):
                length=lengths[j]
                refp=d['p'][N+1:];refr=Rot.from_matrix(d['r'][N+1:])
                err=10*(pp[j,:length]-refp)
                ang=np.degrees((refr.inv()*Rot.from_matrix(rr[j,:length])).as_rotvec())
                se=np.column_stack([err,ang])**2
                assert np.isfinite(se).all()
                if key in ['full','constant','unguided','linear','shuffled']:
                    records[str(d['id'])+'_'+key]=np.column_stack((pp[j,:length],Rot.from_matrix(rr[j,:length]).as_quat())).astype('f4')
                for tag,index in [('5',1),('15',3),('30',6),('end',length),('all',length)]:
                    row=se[:length].mean(0) if tag=='all' else se[index-1]
                    allrows.append(dict(id=d['id'],kind=d['kind'],fold=k,method=key,horizon=tag,
                        duration=index*5,clipped=int(cl[j,:index].sum()),**dict(zip(AXES,row))))
    frame=pd.DataFrame(allrows)
    assert len(frame)==135*9*5 and not frame.duplicated(['id','method','horizon']).any()
    frame.to_csv(dest/'autonomous.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    np.savez_compressed(dest/'autonomous.npz',**records)
    results={}
    for tag,g in frame.groupby('horizon'):
        metrics={}
        w=np.random.default_rng(270505).multinomial(135,np.ones(135)/135,size=4000)
        mats={name:d.sort_values('id')[AXES].to_numpy() for name,d in g.groupby('method')}
        for name,mat in mats.items():
            gain=1-mats['full'].mean(0)/mat.mean(0)
            quantiles=np.quantile(1-(w@mats['full'])/(w@mat),[.025,.975],axis=0)
            metrics[name]=dict(rmse=np.sqrt(mat.mean(0)),gain=gain,interval=quantiles,
                pos_rmse=np.sqrt(mat[:,:3].sum(1).mean()),attitude_rmse=np.sqrt(mat[:,3:].sum(1).mean()),
                q95=np.sqrt(np.quantile(mat,.95,axis=0)),clips=int(g[g.method==name].clipped.sum()))
        results[tag]=metrics
        print(tag,'n_clip',metrics['full']['clips'],'RMSE',metrics['full']['rmse'].round(3),'skill',
              metrics['constant']['gain'].round(3),'gain vs unguided',metrics['unguided']['gain'].round(3),flush=True)
    save(dest/'autonomous.json',dict(seed=270505,axes=AXES,metrics=results))
if __name__=='__main__':test(*map(Path,sys.argv[1:]))
