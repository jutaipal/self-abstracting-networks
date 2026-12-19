"""Scale only the span-8 and span-6 biological residuals. The positional PWM
catalogue, shape and weights are frozen. Choose noise using validation only.
No evaluation label file is opened. All trial scores and solver residuals
are retained. Then fit separate scalar observation maps on validation."""
from pathlib import Path
import time,json,gc,csv
import numpy as np
from scipy.special import ndtr
from scipy.optimize import least_squares
from spectrum import estimate
from fast_pooled import FastPooled,solve_trace
ST=time.monotonic()
TRIALS=(1.,4.,16.)
SIZES=(600000,1000000)

def fit_stage(x,xe,y,ve,k,tilt,n,logs):
    op=FastPooled(x,k,tilt)
    ev=FastPooled(xe,k,tilt)
    tau,groups=estimate(op,y,True)
    best=None
    for noise in TRIALS:
        start=time.monotonic()
        b,m,it,rr=solve_trace(op,y,tau,noise)
        p=ev.forward(b)+m
        mse=float(np.mean((p[:len(ve)]-ve)**2))
        trial=dict(n=n,span=k,tilt=bool(tilt),noise=noise,validation_residual_mse=mse,cg_iterations=it,cg_relative_residual=rr,seconds=time.monotonic()-start)
        print(trial,'total',round(time.monotonic()-ST,1),flush=True)
        logs.append(trial)
        if best is None or mse<best[0]:best=mse,b,m,p,noise
    loss,b,m,p,noise=best
    qt=op.forward(b)+m
    # Cross-half estimates and all fitted coefficients are retained for inspection.
    return qt,p,b,m,noise,groups

def calibrate(p,y,ym,ys):
    N=len(y)
    p=np.asarray(p,dtype=float)
    def mse(a):return float(np.mean((a[:N]-y)**2))
    aff=np.linalg.lstsq(np.c_[np.ones(N),p[:N]],y,rcond=None)[0]
    assert aff[1]>0
    q=ndtr((p-ym)/ys)
    b=np.linalg.lstsq(np.c_[np.ones(N),q[:N]],y,rcond=None)[0]
    assert b[1]>0
    def f(v,x):return v[0]+v[1]*ndtr((x-v[2])/v[3])
    r=least_squares(lambda v:f(v,p[:N])-y,[0,20,ym,ys],
        bounds=([-50,0,ym-4*ys,.1*ys],[50,100,ym+4*ys,20*ys]),max_nfev=100)
    assert r.success and r.x[1]>0
    pred={'raw':p,'affine':aff[0]+aff[1]*p,'fixed_cdf':b[0]+b[1]*q,'fit_cdf':f(r.x,p)}
    return pred,dict(affine=aff.tolist(),fixed_cdf_affine=b.tolist(),fixed_cdf_center=ym,
        fixed_cdf_scale=ys,fitted_cdf=r.x.tolist(),val_mse={k:mse(v) for k,v in pred.items()})

def save_preds(raw,cal,fit,logs):
    allp={}
    for name,p in raw.items():
        maps,par=calibrate(p,cal[0],cal[1],cal[2])
        fit[name]=par
        for key,val in maps.items():allp[name+'_'+key]=val
        print(name,par['val_mse'],flush=True)
    np.savez('frozen_predictions.npz',**allp)
    Path('calibration.json').write_text(json.dumps(fit,indent=2)+'\n')
    if logs:
        with open('solver_trials.tsv','w') as f:
            wr=csv.DictWriter(f,fieldnames=list(logs[0]),delimiter='\t');wr.writeheader();wr.writerows(logs)

def main():
    x=np.load('x_train.npy',mmap_mode='r')
    y=np.load('y_train.npy').astype(float)
    ye=np.load('y_validation.npy').astype(float)
    xe=np.load('x_eval.npy',mmap_mode='r')
    base=np.load('base_train.npy',mmap_mode='r')
    pe=np.load('base_eval.npy');p300=np.load('spectrum300_eval.npy')
    assert len(x)==1000000 and len(ye)==20000 and len(xe)==161103
    raw={'positional300':pe,'spectrum300':p300}
    logs=[];cal={};weights={};group_rows=[]
    # Both previously fixed models and all new models use the same calibration
    # set and reference training mean/std. Fitted CDF uses validation exclusively.
    ref=(ye,float(y[:300000].mean()),float(y[:300000].std()))
    save_preds(raw,ref,cal,logs)
    for n in SIZES:
        start=time.monotonic()
        # Mix the original 300k in each half rather than placing in-sample
        # positional predictions predominantly in one spectral variance block.
        order=np.random.default_rng(7829).permutation(n)
        a=x[order];r=y[order]-base[order];ve=ye-pe[:len(ye)]
        q,p,b,m,h,g=fit_stage(a,xe,r,ve,8,False,n,logs)
        weights[f'b8_{n}']=b;weights[f'm8_{n}']=m;weights[f'h8_{n}']=h
        group_rows.extend([dict(n=n,tilt=t,parity=pa,span=s,degree=d,rank=rank,cross_energy=c) for t,pa,s,d,rank,c in g])
        raw[f'spectrum{n//1000}_span8']=pe+p
        rr,pp,b,m,h,g=fit_stage(a,xe,r-q,ve-p[:len(ye)],6,True,n,logs)
        weights[f'b6_{n}']=b;weights[f'm6_{n}']=m;weights[f'h6_{n}']=h
        group_rows.extend([dict(n=n,tilt=t,parity=pa,span=s,degree=d,rank=rank,cross_energy=c) for t,pa,s,d,rank,c in g])
        raw[f'spectrum{n//1000}']=pe+p+pp
        del a,r,q,p,rr,pp;gc.collect()
        np.savez_compressed('scaled_corrections.npz',**weights)
        with open('group_energy.tsv','w') as f:
            wr=csv.DictWriter(f,fieldnames=list(group_rows[0]),delimiter='\t');wr.writeheader();wr.writerows(group_rows)
        save_preds(raw,ref,cal,logs)
        print('Completed n=',n,'seconds',time.monotonic()-start,flush=True)
    print('All fit predictions frozen; no evaluation labels opened.',flush=True)
if __name__=='__main__':main()
