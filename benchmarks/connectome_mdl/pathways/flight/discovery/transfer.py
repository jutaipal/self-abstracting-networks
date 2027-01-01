"""Test unseen manoeuvre class and perturb the mapping between graph and muscles."""
from pathlib import Path
from itertools import permutations
import gzip,sys,json
import numpy as np,pandas as pd
from scipy.spatial.transform import Rotation as Rot
from synth import blocks,priors,freeze,N
from inputs import parts,save
from replay import free,AXES
def main(root,dest):
    d=blocks(parts(root/'motion')[0])
    with np.load(dest/'prior.npz') as z:A=z['A'];G=z['G']
    pri=priors(A,G)
    # Reassign four whole bilateral pairs, preserving every graph entry and
    # every tethered perturbation. Refit each of the 23 wrong alignments.
    for perm in permutations(range(4)):
        if perm==(0,1,2,3):continue
        index=[2*i+k for i in perm for k in (0,1)]
        pri['perm'+''.join(map(str,perm))]=A@G[index]
    fold=np.array([a['fold'] for a in json.loads((dest/'folds.json').read_text())])
    stats=[];params=[]
    for k in range(7):
        test=fold==k if k<5 else np.array([v['kind']==('evasion' if k==5 else 'saccade') for v in d])
        valid=(fold==((k+1)%5 if k<5 else 0))&~test
        train,va,te=([v for v,flag in zip(d,idx) if flag] for idx in (~(test|valid),valid,test))
        if k>=5:assert not (set([v['kind'] for v in train+va]) & set([v['kind'] for v in te]))
        models=freeze(train,va,pri,verify=False)
        prefix=tuple(np.stack([t[tag][:N+1] for t in te]) for tag in ('p','r'))
        params.append(dict(fold=k,train=[v['id'] for v in train],val=[v['id'] for v in va],
                           test=[v['id'] for v in te],models={k:v for k,v in models.items() if not k.startswith('perm')}))
        for name,model in dict(constant=None,**models).items():
            p,r,clip=free(model,prefix,6)
            diff=p[:,-1]-np.stack([v['p'][10] for v in te])
            att=np.stack([v['r'][10] for v in te])
            ang=(Rot.from_matrix(att).inv()*Rot.from_matrix(r[:,-1])).as_rotvec()
            for v,errors in zip(te,np.square(np.c_[10*diff,np.degrees(ang)])):
                stats.append(dict(fold=k,id=v['id'],kind=v['kind'],method=name,**dict(zip(AXES,errors))))
        print(k,len(te),flush=True)
    df=pd.DataFrame(stats)
    df.to_csv(dest/'transfers.csv.gz',index=False,compression={'method':'gzip','mtime':0})
    earlier=pd.read_csv(dest/'autonomous.csv.gz')
    z=earlier[earlier.horizon=='30'].sort_values(['id','method'])
    q=df[(df.fold<5)&(~df.method.str.startswith('perm'))].sort_values(['id','method'])
    np.testing.assert_allclose(z[AXES],q[AXES],rtol=1e-9,atol=1e-9)
    summary={}
    for tag,F in [('pooled',df[df.fold<5]),('test_evasion',df[df.fold==5]),('test_saccade',df[df.fold==6])]:
        err=F.groupby('method')[AXES].mean()
        scores=(1-err/err.loc['constant'])
        null=scores.loc[scores.index.str.startswith('perm')]
        rank=(null>=scores.loc['full']-1e-12).sum()+1
        rankmean=1+int((null.mean(1)>=scores.loc['full'].mean()-1e-12).sum())
        summary[tag]=dict(skill=scores.to_dict('index'),rank=rank.to_numpy(),rankmean=rankmean)
        print(tag,'skill',scores.loc['full'].to_numpy().round(3),'rank',rank.to_numpy(),rankmean,flush=True)
    save(dest/'transfer.json',summary)
    (dest/'transfer_models.json.gz').write_bytes(gzip.compress(json.dumps(params[5:],default=lambda x:x.tolist(),allow_nan=False,separators=(',',':')).encode(),mtime=0))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
