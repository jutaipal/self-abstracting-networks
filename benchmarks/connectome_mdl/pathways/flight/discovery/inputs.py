"""Prepare six-axis observations and a separate graph/wing transfer prior."""
from pathlib import Path
import sys,json,hashlib,io,tarfile
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from scipy.io import loadmat
from records import raw
from routes import solve,files
from inspect_flight import PAIR
SEED=270501
STEP=25
DT=.005
def save(p,d):
    p.write_text(json.dumps(d,allow_nan=False,indent=1,default=lambda x:x.tolist())+'\n')
def parts(folder):
    dt,data=raw(folder)
    assert len(data)==272 and np.isclose(dt*STEP,DT)
    originals=[d for d in data if d[1].endswith('_original')]
    pair=[d for d in data if d[1].endswith('_reflected')]
    assert len(originals)==len(pair)==136
    audit=[];res=[]
    for (k,t,q,v),(m,u,p,_) in zip(originals,pair,strict=True):
        assert t.split('_')[0]==u.split('_')[0] and len(q)==len(p)
        np.testing.assert_array_equal(q[:,:3]*[1,-1,1],p[:,:3])
        rot=lambda a:Rotation.from_quat(a[:,[4,5,6,3]])
        np.testing.assert_allclose(abs(np.sum(rot(q).as_quat()*rot(p).as_quat()*[-1,1,-1,1],axis=1)),1,atol=1e-10)
        assert np.isfinite(q).all()
        # Treat stored qvel as a convention check only. Never as an input.
        rr=rot(q)
        dx=np.diff(q[:,:3],axis=0)/dt
        da=(rr[:-1].inv()*rr[1:]).as_rotvec()/dt
        cc=np.diag(np.corrcoef(np.c_[dx,da,v[:-1]].T)[:6,6:])
        pp=q[::STEP,:3];R=rr[::STEP].as_matrix()
        assert len(pp)>=11
        res.append((int(k),t.split('_')[0],pp,R))
        audit.append(dict(id=int(k),mate=int(m),kind=t.split('_')[0],samples=len(q),steps=len(pp)-1,
                  qvel_correlations=cc,quaternion_max_norm_error=np.max(abs(np.linalg.norm(q[:,3:],axis=1)-1))))
    # Reject repeated or contained motion traces, using translation-,
    # orientation- and reflection-invariant 30 ms speed signatures.
    # The raw labels put one duplicated clip into different classes. See overlap.py.
    res=[v for v in res if v[0]!=209]
    for a in audit:a["retained"]=a["id"]!=209
    assert len(res)==135
    sets=[]
    for k,t,p,R in res:
        norm=np.round(np.linalg.norm(np.diff(p,axis=0),axis=1),5)
        s=set(map(tuple,np.lib.stride_tricks.sliding_window_view(norm,6)))
        assert all(not (s & z) for z in sets)
        sets.append(s)
    return res,audit
def makeprior(root,dest):
    d=root/'motion';a=root/'adult'
    for k in ('kf.mat','drivers.xlsx'):
        assert hashlib.sha256((d/k).read_bytes()).hexdigest()==dict(zip(('kf.mat','drivers.xlsx'),
           ('ec0cdee209cbeeee6adf674055768c4c934129421bf3c4895e83f9c25a1ab5f9','3324de680d904ca6cae7d5caa3751bfbf7c61063fe74fe67c22e67f6337fcaa5')))[k]
    lines=pd.read_excel(d/'drivers.xlsx').set_index('Driver line')['Cell types'].to_dict()
    w=loadmat(d/'kf.mat',simplify_cells=True)['kf_data_struct']
    names=['b2','b3','i1','i2']
    controls='SS01062'
    fields=[side+'_'+tag+'_mean_mat' for side in 'LR' for tag in ['AMP','DEV_1','DEV_2']]
    activ={};counts={};labels={};effects={}
    for trial in w:
        line=trial['driver']
        groups=[name for name in names if name+' MN' in str(lines.get(line,'')).split(', ')]
        if not groups and line!=controls:continue
        assert len(groups)<=1
        good=trial['bad_ind']==0
        x=np.stack([trial[k][good] for k in fields],axis=2)
        assert x.shape[1:]==(601,6) and np.isfinite(x).all()
        delta=x[:,100:110].mean(1)-x[:,90:100].mean(1)
        counts[line]=int(good.sum());labels[line]=lines.get(line,'control')
        effects[line]=delta.mean(0)
        if groups:activ.setdefault(groups[0],[]).append(line)
    assert set(activ)==set(names)
    # Interventions are bilateral and three genotypes have additional targets.
    # Use separate side-specific measured changes, divided by pooled channel scale.
    A=np.zeros((6,8))
    for j,name in enumerate(names):
        effect=np.mean([effects[l] for l in activ[name]],0)-effects[controls]
        A[:3,2*j]=effect[:3];A[3:,2*j+1]=effect[3:]
    A/=np.linalg.norm(A,axis=1)[:,None]
    assert hashlib.sha256((a/'flow.tar.gz').read_bytes()).hexdigest()==files['flow.tar.gz']
    domains=['visual','mechanosensory','mechanosensory_proprioceptive']
    selected=sum([PAIR[n] for n in names],[])
    maps={};srcs={}
    with tarfile.open(a/'flow.tar.gz') as tar:
        for f in tar:
            if not ('/motor=wm/' in f.name and f.name.endswith('.parquet')):continue
            dom=f.name.split('sensory=')[1].split('/')[0]
            if dom not in domains:continue
            tab=pd.read_parquet(io.BytesIO(tar.extractfile(f).read()))
            ids,src,dst,o,inc,q,T,depth,check=solve(tab)
            assert check<1e-10
            idx=[list(ids[dst]).index(k) for k in selected]
            M=T[idx];srcs[dom]=ids[src]
            if dom=='visual':
                # Independent copy of the rows from the parent task.
                with np.load('../results/wing12.npz') as z:
                    np.testing.assert_array_equal(ids[src],z['src'])
                    np.testing.assert_allclose(M,z['transfer'][[list(z['dst']).index(k) for k in selected]],atol=1e-13)
            maps[dom]=M/np.linalg.norm(M)
    G=np.hstack([maps[k] for k in domains])
    np.savez_compressed(dest/'prior.npz',G=G,A=A,motor=selected,**srcs)
    save(dest/'prior.json',dict(lines=labels,counts=counts,effect=effects,operators=activ,wing=A,order=selected,
        fields=fields,inputs={k:len(srcs[k]) for k in domains},spectrum=np.linalg.svd(A@G,compute_uv=False)))
    return A,G
if __name__=='__main__':
    root,dest=map(Path,sys.argv[1:])
    from overlap import audit as screen
    duplicates=screen(root/'motion')
    assert [v['episodes'] for v in duplicates]==[[62,209]]
    save(dest/'overlap.json',duplicates)
    rec,audit=parts(root/'motion')
    save(dest/'episodes.json',audit)
    A,G=makeprior(root,dest)
    print(len(rec),np.percentile([x['qvel_correlations'] for x in audit],[0,50],axis=0),np.linalg.svd(A@G,compute_uv=False))
