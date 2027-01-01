"""Hover mechanics and output-aware compression. No kinematic labels fitted."""
from pathlib import Path
import numpy as np
import json,sys
from routes import load,solve
from inspect_flight import PAIR
def hover():
    # World frame with +z up and right-handed small angles. Gains rescaled
    # to unity for a rank calculation. Inputs are deviations around hover.
    A=np.zeros((12,12))
    A[:3,3:6]=A[6:9,9:]=np.eye(3)
    A[3,7]=1;A[4,6]=-1
    B=np.eye(12)[:,[5,9,10,11]]
    ranks={}
    for j,k in enumerate(['no_lift','no_roll','no_pitch','no_yaw','all']):
        term=np.delete(B,j,axis=1) if j<4 else B
        block=[]
        for _ in range(4):
            block.append(term);term=A@term
        ranks[k]=[int(np.linalg.matrix_rank(np.hstack(block[:i]))) for i in range(1,5)]
    assert ranks['all']==[4,8,10,12]
    assert [v[-1] for v in ranks.values()]==[10,8,8,10,12]
    return ranks
def run(root,dest):
    f=next(f for k,f,_,_ in load(root) if k=='wm')
    ids,src,dst,out,inc,q,T,depth,check=solve(f)
    motor=ids[dst];m,n=T.shape
    dnas=[523329,10379];lpt=[557838,11117]
    def matrix(rows,cols):
        return f[f.pre.isin(rows)&f.post.isin(cols)].pivot(index='pre',columns='post',values='weight').reindex(index=rows,columns=cols).fillna(0.).to_numpy()
    upstream=matrix(lpt,dnas)
    downstream=matrix(dnas,sum([PAIR[k] for k in ('b3','i1','i2')],[]))
    assert (np.diag(upstream)>0).all() and (downstream>0).all()
    R=[]
    for left,right in PAIR.values():
        x=(motor==left).astype(float);y=(motor==right).astype(float)
        R.extend([x+y,x-y])
    R=np.stack(R+[R[4]+R[6]+R[8]])
    U,s,V=np.linalg.svd(T,full_matrices=False)
    core=U*s
    proj=R@core
    norm=np.linalg.norm(T)
    readnorm=np.linalg.norm(proj,axis=1)
    tests=[];choice=None;best=None
    for weight in [0,.01,.03,.1,.3,1.,3.,10.,30.,100.]:
        aug=np.vstack([core/norm,proj/readnorm[:,None]*np.sqrt(weight/len(R))])
        dirs=np.linalg.svd(aug,full_matrices=False)[2].T
        dim=0
        for dim in range(1,m+1):
            b=dirs[:,:dim]
            delta=core-(core@b)@b.T
            e=np.linalg.norm(delta)/norm
            err=np.linalg.norm(R@delta,axis=1)/readnorm
            if max(e,err.max())<=.1:break
        assert max(e,err.max())<=.1
        tests.append(dict(weight=weight,width=dim,global_error=e,readout_error=err,worst=err.max()))
        key=(dim,max(e,err.max()),weight)
        if best is None or key<best:
            best=key;choice=len(tests)-1
            left=core@b;right=b.T@V
    delta=T-left@right
    chosen=tests[choice];assert tests[0]['width']==52
    np.testing.assert_allclose(np.linalg.norm(R@delta,axis=1)/readnorm,chosen['readout_error'],atol=1e-12)
    X=np.random.default_rng(270402).normal(size=(n,1024))
    full=T@X;projected=left@(right@X)
    error=np.linalg.norm(full-projected)/np.linalg.norm(full)
    checks=np.linalg.norm(R@(full-projected),axis=1)/np.linalg.norm(R@full,axis=1)
    # A single input can be invisible to the reduced representation.
    j=np.argmax(chosen['readout_error'])
    witness=R[j]@delta
    witness/=np.linalg.norm(witness)
    assert np.linalg.norm(right@witness)<1e-11 and np.linalg.norm(T@witness)>1e-9
    np.savez_compressed(dest/'protected.npz',src=ids[src],dst=motor,left=left,right=right,readouts=R)
    obj=dict(seed=270402,hover=hover(),lpt_to_DNa10=upstream,DNa10_to_motors=downstream,grid=tests,chosen=choice,
        test_error=error,test_readouts=checks,ops=2*chosen['width']*(m+n)-chosen['width']-m,
        unprotected_error=np.linalg.norm(delta[~np.any(R,axis=0)])/np.linalg.norm(T[~np.any(R,axis=0)]),
        witness=[np.linalg.norm(T@witness),np.linalg.norm(left@(right@witness))])
    (dest/'control.json').write_text(json.dumps(obj,allow_nan=False,default=lambda x:x.tolist(),indent=1)+'\n')
    print(upstream,downstream)
    print([(r['weight'],r['width']) for r in tests],choice,chosen,checks.max(),error,obj['ops'])
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
