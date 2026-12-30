"""Finite, read-only synthetic diagnostics for SAN. See README.md for pinned sources."""
import csv, itertools, json, sys
from pathlib import Path
import numpy as np
from sandbox_source import current, old, hyp
from sandbox_source.field import PriorEffortField

out=Path(sys.argv[1] if len(sys.argv)>1 else 'results')
out.mkdir(exist_ok=True)
def record(fname, rows):
    with (out/(fname+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
def avg(rows, field):
    return float(np.mean([x[field] for x in rows]))
def squared(a,b):
    return np.corrcoef(a,b)[0,1]**2
def details(x,y,seed):
    return current.estimate_empirical_projection_detailed(x,y[:,None],axes=('t',),seed=seed,n_null_permutations=64)
def nullcheck():
    rows=[]
    for p in [1,8,32,80]:
        for seed in range(93001,93041):
            rng=np.random.default_rng(seed)
            x=rng.normal(size=(64,p)); y=rng.normal(size=64)
            xt=rng.normal(size=(1024,p)); yt=rng.normal(size=1024)
            a=old.estimate_empirical_projection(x,y[:,None],axes=('t',))['t']**2
            b=np.linalg.lstsq(x-x.mean(0),y-y.mean(),rcond=1e-10)[0]
            assert np.isclose(squared(x@b,y),a)
            r=details(x,y,seed)
            rows.append(dict(p=p,seed=seed,old=a,chance=min(p/63.,1.),old_test=squared(xt@b,yt),
                         new_fit=r.in_sample_exploratory_loadings['t']**2,
                         new_oof=r.cross_fitted_loadings['t']**2,
                         new_test=squared(r.transform(xt),yt),
                         action=r.recommended_action,pvalue=r.null_p_value))
        print('null',p,{k:round(avg(rows[-40:],k),6) for k in ['old','old_test','new_fit','new_oof','new_test']},
              'accept',sum(r['action']=='accept_for_acquisition' for r in rows[-40:]))
    record('null',rows)

def gate():
    # One fixed, weak source among twelve unrelated blocks, with labels shuffled in the control.
    # Rank by absolute out-of-fold correlation, optionally first requiring the controller's two criteria.
    rows=[]
    for seed in range(121001,121201):
        rng=np.random.default_rng(seed)
        x=rng.standard_normal((64,12)); truth=int(rng.integers(12))
        y=.22*x[:,truth]+np.sqrt(1-.22**2)*rng.standard_normal(64)
        y0=rng.permutation(y)
        for null,resp in enumerate([y,y0]):
            reps=[details(x[:,j:j+1],resp,seed) for j in range(12)]
            scores=np.array([abs(r.cross_fitted_loadings['t']) for r in reps])
            passed=np.array([r.null_p_value <= .12 and r.oof_r2_per_axis['t']>=.015 for r in reps])
            order=np.argsort(-scores)
            kept=order[passed[order]][:3]
            spare=np.setdiff1d(np.arange(12),kept)
            fill=np.random.default_rng(seed+73123).choice(spare,size=3-len(kept),replace=False)
            rows.append(dict(seed=seed,null=null,gate_count=len(kept),gate=int(truth in kept),
                             gate_fill=int(truth in np.r_[kept,fill]),rank=int(truth in order[:3]),
                             true_rank=int(np.where(order==truth)[0][0]+1),top_sq=float(scores.max()**2)))
    record('screen',rows)
    for val in [0,1]:
        print('screen',val,{k:avg([r for r in rows if r['null']==val],k) for k in ['gate_count','gate','gate_fill','rank','top_sq']})
def norm(x):
    return x/max(1.e-14,np.linalg.norm(x))
def orient():
    rows=[]
    for seed in range(111001,111501):
        rng=np.random.default_rng(seed)
        g=norm(np.array([1.,1,0,0,0,0]))
        response=np.outer(rng.choice([-1.,1.],size=32),g)
        for law,sd in [('isotropic',np.full(6,.65)),('anisotropic',np.array([.3,.3,1.6,.3,.3,.3]))]:
            a,b=response+rng.standard_normal((2,32,6))*sd
            scatter=(a.T@a+b.T@b)/64
            mats={'raw':scatter,'scalar':scatter-np.eye(6)*np.mean(sd**2),
                  'covariance':scatter-np.diag(sd**2),'replicate':(a.T@b+b.T@a)/64}
            vals={key:float((g@np.linalg.eigh(mat)[1][:,-1])**2) for key,mat in mats.items()}
            assert abs(vals['scalar']-vals['raw'])<1e-10
            rows.append(dict(seed=seed,law=law,**vals))
    record('orientation',rows)
    for law in ['isotropic','anisotropic']:
        print(law,{k:round(avg([r for r in rows if r['law']==law],k),4) for k in mats})
    a=np.arange(1.,7.); z=np.random.default_rng(1901).normal(size=(100,6))
    b=hyp.conformal_hypersphere_denoise(a,null_values=z,mode='l2_ball')['compressed']
    assert np.allclose(norm(a),norm(b))
def vision():
    """Fixed-budget two-measurement synthetic scenario. No model fitting on the test losses."""
    rows=[]
    geom=[]
    d=8
    U=np.zeros((d,2)); U[:4,0]=.5; U[4:,1]=.5
    I=np.eye(d)
    pairs=np.array(list(itertools.combinations(range(12),2)))
    diag=np.diag
    for seed in range(133001,133401):
        rng=np.random.default_rng(seed)
        Z=np.sqrt(2.8)*rng.normal(size=(256,2))@U.T+np.sqrt(.30)*rng.normal(size=(256,d))
        field=PriorEffortField(max_spiked_rank=2).fit(Z)
        plain=norm(U@rng.normal(size=2))
        rare=norm((I-U@U.T)@rng.normal(size=d))
        z0=1.5*plain+1.3*rare
        g=field.sellout_direction(z0)
        pcs=np.linalg.eigh(field.Z_std_.T@field.Z_std_)[1][:,-2:]
        P=I-pcs@pcs.T
        # Stage 12 form with actual SAN field KDE and standardized prior PCs, not the original GMM.
        v=norm(P@(-g))
        control=norm(P@rng.normal(size=d))
        geom.append((v@rare,v@plain,np.linalg.norm(v)))
        V=rng.normal(size=(12,d));V/=np.linalg.norm(V,axis=1,keepdims=True)
        # Last two are near-copies of existing candidates.
        V[-2:]=V[:2]+rng.normal(size=(2,d))*.06
        V[-2:]/=np.linalg.norm(V[-2:],axis=1,keepdims=True)
        M=V[pairs]
        delta=M.transpose(0,2,1)@np.linalg.solve(np.eye(2)+M@M.transpose(0,2,1),M)
        # Pilot labels estimate the direction of the desired scalar functional.
        X=rng.normal(size=(32,d)); e=rng.normal(size=32)
        random_t=norm(rng.normal(size=d)); perturb=norm(rng.normal(size=d))
        for n in (4,32):
            C=np.linalg.inv(d*I+X[:n].T@X[:n])
            for world,t in [('novel',norm(rare+.60*perturb)),
                            ('familiar',norm(plain+.60*perturb)),('unrelated',random_t)]:
                y=X[:n]@t+e[:n]
                m=C@X[:n].T@y
                H=C+np.outer(m,m)
                H=H/np.trace(H)
                alpha=.35*np.trace(C)/(np.trace(C)+m@m)
                # SAN variant: soft-constrain a pilot cue relative to the local pull.
                constrained=field.orthogonalize_against_sellout(norm(m),g)
                # Stage 24A construction with pilot utility and local novelty, same units.
                trade=current.diagnose_prior_uncertainty_tradeoff(norm(m),-g)
                joint=trade.simultaneous_direction
                utility=np.einsum('a,iab,b->i',t,delta,t)
                rec=dict(seed=seed,n=n,world=world,oracle=utility.max(),mix=alpha,
                         cos_rare=v@rare,cos_familiar=v@plain)
                for key,vec in [('base',None),('vision',v),('random_perp',control),
                                ('san_soft',constrained),('joint',joint)]:
                    W=H if vec is None or np.linalg.norm(vec)<1e-9 else (1-alpha)*H+alpha*np.outer(vec,vec)
                    choice=int(np.argmax(np.einsum('iab,ab->i',delta,W)))
                    rec[key]=utility[choice]
                    rec[key+'_pair']='-'.join(str(i) for i in pairs[choice])
                rows.append(rec)
    print('geometry: mean |cos| rare/familiar/length',np.mean(np.abs(geom),axis=0))
    record('vision',rows)
    summary=[]
    for n in (4,32):
        for world in ('novel','familiar','unrelated'):
            g=[r for r in rows if r['n']==n and r['world']==world]
            a=np.array([r['base'] for r in g])
            for key in ['base','vision','random_perp','san_soft','joint','oracle']:
                b=np.array([r[key] for r in g]); diff=b-a
                bt=np.random.default_rng(992).choice(diff,(4000,len(g))).mean(1)
                lo,hi=np.quantile(bt,[.025,.975])
                summary.append(dict(n=n,world=world,policy=key,
                  mean=b.mean(),delta=diff.mean(),lo=lo,hi=hi,
                  win=sum(diff>1e-9),loss=sum(diff< -1e-9),below_01=sum(b<.1)))
            print(n,world,[(r['policy'],round(float(r['mean']),4),round(float(r['delta']),4),
                           '%.4f to %.4f'%(r['lo'],r['hi'])) for r in summary[-6:]])
    record('vision_summary',summary)
if __name__ == '__main__':
    nullcheck()
    orient()
    gate()
    vision()
