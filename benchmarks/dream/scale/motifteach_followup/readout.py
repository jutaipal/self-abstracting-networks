"""Frozen CNN features: orthogonal incremental predictive directions vs ridge.
Train labels only for ordering and coefficient fitting, original validation for
rank selection. Confirmation labels accessed after all fitted predictions; original random labels indexed only then.
"""
import csv,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import pearsonr
from frozen import *
SEED=20261221
RIDGE=np.array([0.,1e-4,1e-3,.01,.1,1.,10.])

def fit_omp(X,y,V,vy):
    # Metric Gram-Schmidt on the coefficient basis, not a penalty on raw
    # contributions. Each increment is exactly orthogonal on training rows.
    n,d=X.shape;G=X.T@X/n;g=X.T@(y-y.mean())/n
    R=np.eye(d);active=np.ones(d,bool);vec=[];sh=[];sel=[]
    for _ in range(d):
        GR=G@R;den=(R*GR).sum(0);valid=active&(den>1e-11)
        if not valid.any():break
        a=np.where(valid,abs(R.T@g)/np.sqrt(np.maximum(den,1e-30)),-np.inf)
        j=int(a.argmax());q=R[:,j]/np.sqrt(den[j])
        # Re-orthogonalise to reduce floating-point error.
        if vec:
            P=np.column_stack(vec);q-=P@(P.T@G@q);q/=np.sqrt(q@G@q)
        vec.append(q);sh.append(float(q@g));sel.append(j);active[j]=False
        R-=q[:,None]*(q@G@R)[None,:]
    B=np.column_stack(vec);s=np.asarray(sh);Z=X@B
    np.testing.assert_allclose(Z.T@Z/n,np.eye(len(s)),rtol=0,atol=5e-7)
    vv=V@B*s;p=np.column_stack([np.full(len(V),y.mean()),y.mean()+np.cumsum(vv,axis=1)])
    loss=np.mean((p-vy[:,None])**2,axis=0)
    k=int(loss.argmin());w=B[:,:k]@s[:k]
    return w,float(y.mean()),dict(order=sel,selected=k,coefs=s.tolist(),
        validation_mse=loss.tolist(),basis_error=float(np.max(abs(Z.T@Z/n-np.eye(len(s)))))),B,s,k

def fit_ridge(X,y,V,vy):
    G=X.T@X/len(X);g=X.T@(y-y.mean())/len(X)
    v,U=np.linalg.eigh(G);v=np.maximum(v,0.)
    w=[];loss=[]
    for lam in RIDGE:
        a=np.divide(U.T@g,v+lam,out=np.zeros_like(v),where=(v+lam)>1e-11)
        p=U@a;w.append(p);loss.append(float(np.mean((vy-y.mean()-V@p)**2)))
    ix=int(np.argmin(loss));return w[ix],float(y.mean()),dict(lam=float(RIDGE[ix]),validation_mse=loss)

def fit_pc(X,y,V,vy):
    v,U=np.linalg.eigh(X.T@X/len(X));z=np.argsort(v)[::-1];v=v[z];U=U[:,z];ok=v>1e-11;v=v[ok];U=U[:,ok]
    B=U/np.sqrt(v)[None,:];s=(X@B).T@(y-y.mean())/len(X)
    p=np.column_stack([np.full(len(V),y.mean()),y.mean()+np.cumsum(V@B*s,axis=1)])
    loss=np.mean((p-vy[:,None])**2,axis=0);k=int(loss.argmin())
    return B[:,:k]@s[:k],float(y.mean()),dict(rank=k,validation_mse=loss.tolist()),B,s,k

def calc_metrics(y,p):
    d=y-p; r=float(pearsonr(y,p).statistic) if np.std(p)>1e-10 else 0.
    return dict(mse=float(np.mean(d*d)),pearson=r,r2=r*r)

def rms(c):
    if c.shape[1]<2:return 0.
    z=c-c.mean(0);sd=np.sqrt(np.sum(z*z,axis=0));ok=sd>1e-10;z=z[:,ok]/sd[ok]
    if z.shape[1]<2:return 0.
    G=z.T@z;return float(np.sqrt(np.mean(G[~np.eye(len(G),dtype=bool)]**2)))

def canonical(x):
    b=bytes(x);r=bytes(3-x[::-1]);return min(b,r)

def main():
    d=load_checkpoint(); mu=d['mu'];sd=d['std']
    a=np.load(PARENT/'scaled.npz');x=a['x'];y=a['y']
    ids=np.random.default_rng(20261220).permutation(300000)[:4096]
    assert hashlib.sha256(ids.astype('<i8').tobytes()).hexdigest()==d['index_sha256']
    vx=x[300000:301024];vy=y[300000:301024].astype(float);ty=y[ids].astype(float)
    # Only sequence inputs of this older holdout are opened for inference.
    confirm=np.load(PARENT/'confirm.npz');fx=confirm['x'][4096:8192];rx=x[322000:324000]
    tkeys=set(map(canonical,x[:320000]));assert not tkeys.intersection(map(canonical,fx)) and not tkeys.intersection(map(canonical,rx))
    assert not set(map(canonical,fx)).intersection(map(canonical,rx))
    xx=np.vstack([x[ids],vx,fx,rx]);p,c=native(xx,d);p=p*sd+mu;c=c*sd
    pT,pV,pF,pR=np.split(p,[4096,5120,9216]);cT,cV,cF,cR=np.split(c,[4096,5120,9216])
    # Reproduce the known baseline metrics on the exact previous validation cohort.
    val=calc_metrics(vy,pV);assert abs(val['mse']-5.2825111603)<1e-5
    mean=cT.mean(0);scale=cT.std(0);assert scale.min()>1e-9
    X=(cT-mean)/scale;V=(cV-mean)/scale;F=(cF-mean)/scale;R=(cR-mean)/scale
    ps={'frozen':(pV,pF,pR)};weights={};logs={};new={}
    # All additional models fit identical labels, independent of eval.
    aa=np.linalg.lstsq(np.c_[np.ones(len(pT)),pT],ty,rcond=None)[0]
    ps['affine']=(aa[0]+aa[1]*pV,aa[0]+aa[1]*pF,aa[0]+aa[1]*pR);logs['affine']=aa.tolist()
    for name,fun in [('ridge',fit_ridge),('pca',fit_pc),('conditional_omp',fit_omp)]:
        result=fun(X,ty,V,vy);w,b,log=result[:3];weights[name]=(w,b);logs[name]=log
        ps[name]=tuple(Z@w+b for Z in (V,F,R))
        if len(result)>3:
            B,s,k=result[3:];new[name]=(B,s,k)
            log['validation_contrib_rms']=rms(V@B[:,:k]*s[:k]);log['confirm_contrib_rms']=rms(F@B[:,:k]*s[:k])
            if name=='conditional_omp':
                # Algebraic falsifier: without truncation, OMP equals ordinary least squares.
                fit=X@B@s
                ols=X@np.linalg.lstsq(X,ty-ty.mean(),rcond=1e-10)[0]
                np.testing.assert_allclose(fit,ols,rtol=1e-6,atol=1e-6)
        print(name,log.get('selected',log.get('rank',log.get('lam'))),'validation mse',calc_metrics(vy,ps[name][0])['mse'],flush=True)
    # Retraining null: shuffled task labels and independent shuffled validation
    # targets; preserve the feature/correlation matrix and the trained catalogue.
    rng=np.random.default_rng(SEED+7);nullpred=[]
    for j in range(19):
        yt=rng.permutation(ty);yv=rng.permutation(vy)
        for name,fun in [('ridge',fit_ridge),('conditional_omp',fit_omp)]:
            w,b,detail=fun(X,yt,V,yv)[:3]
            nullpred.append((j,name,F@w+b,detail.get('selected',float(detail.get('lam',0)))))
    print('All fitted test predictions frozen before reading confirmation/secondary outcomes',flush=True)
    fy=confirm['y'][4096:8192].astype(float);ry=y[322000:324000].astype(float)
    rows=[];paired=[];nullrows=[]
    for name,v in ps.items():
        for split,yy,pp,base in [('validation',vy,v[0],pV),('confirm',fy,v[1],pF),('random',ry,v[2],pR)]:
            q=calc_metrics(yy,pp);rows.append(dict(model=name,split=split,n=len(yy),**q))
            if name!='frozen':
                delta=(yy-pp)**2-(yy-base)**2;av=delta.mean();se=delta.std(ddof=1)/np.sqrt(len(delta))
                paired.append(dict(model=name,split=split,delta_mse=av,low95=av-1.96*se,high95=av+1.96*se))
    for j,name,p,k in nullpred:nullrows.append(dict(rep=j,model=name,selected=k,**calc_metrics(fy,p)))
    for fn,rr in [('readout.tsv',rows),('paired.tsv',paired),('permuted_training.tsv',nullrows)]:
        with open(fn,'w') as f:
            w=csv.DictWriter(f,fieldnames=list(rr[0]),delimiter='\t');w.writeheader();w.writerows(rr)
    logs['frozen_confirm_contrib_rms']=rms(cF);logs['frozen_val_contrib_rms']=rms(cV)
    # Empirical conditional null distribution (not strict causality): permutation training
    # while retaining genuinely label-informed catalogue. 19 reps -> min p=.05.
    for name in ('ridge','conditional_omp'):
        r=next(a['r2'] for a in rows if a['model']==name and a['split']=='confirm')
        z=[a['r2'] for a in nullrows if a['model']==name]
        logs[name]['perm_train_max_r2']=max(z);logs[name]['perm_train_empirical_p']=(1+sum(a>=r for a in z))/(1+len(z))
    Path('readout_details.json').write_text(json.dumps(logs,indent=2)+'\n')
    payload={'feature_mean':mean,'feature_sd':scale,'affine':aa}
    for name,(w,b) in weights.items():payload[name+'_w']=w;payload[name+'_b']=b
    for name,(B,s,k) in new.items():payload[name+'_basis']=B;payload[name+'_increment']=s;payload[name+'_rank']=k
    np.savez_compressed('readout_weights.npz',**payload)
    for a in rows:
        if a['split']=='confirm':print(a,flush=True)
    print('PASS exact Gram-orthogonal train basis and full-path OLS equality; heldout null results written',flush=True)
if __name__=='__main__':main()
