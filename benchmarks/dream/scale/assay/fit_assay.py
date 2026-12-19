"""Predefined matched feature ablations. Fit only on original training labels,
calibrate only on validation labels. Always quality=0 on prediction, even val.
The eval label file is not opened by this script.
"""
import json,time,os
from pathlib import Path
import numpy as np
from scipy.special import ndtr,softmax
from scipy.optimize import minimize,least_squares

N=300000; V=320000; BINS=np.arange(18,dtype=np.float32)
F=np.load('features.npy',mmap_mode='r')
Y=np.load('fit_y.npy').astype(np.float32)
assert F.shape==(461103,134) and len(Y)==V
Ytr=Y[:N];Yv=Y[N:]
mu=F[:N].mean(0,dtype=np.float64).astype(np.float32)
sd=np.maximum(F[:N].std(0,dtype=np.float64),.1).astype(np.float32)
X=np.ones((len(F),F.shape[1]+1),np.float32);X[:,1:]=(F-mu)/sd
A=X[:N]; predX=X[N:]
S=(Ytr==np.rint(Ytr)).astype(np.float32)
sv=(Yv==np.rint(Yv))
ym=float(Ytr.mean()); ys=float(Ytr.std())
preds={}; models={}; stats={}
t=time.monotonic()

def record(name,p,info,params=None):
    p=np.asarray(p,dtype=np.float32); assert p.shape==(len(F)-N,) and np.isfinite(p).all()
    preds[name]=p
    pv=p[:V-N]
    stats[name]=dict(val_mse=float(np.mean((pv-Yv)**2)),val_high_quality_mse=float(np.mean((pv[~sv]-Yv[~sv])**2)),**info)
    if params is not None: models[name]=np.asarray(params).tolist()
    print(name,json.dumps(stats[name]),'seconds',round(time.monotonic()-t,1),flush=True)
    np.savez('predictions.npz',**preds)
    Path('fit_manifest.json').write_text(json.dumps({'ntrain':N,'nvalidation':V-N,'quality_proxy_fraction_train':float(S.mean()),'quality_proxy_fraction_validation':float(sv.mean()),'mixture_statistics':{str(i):{'n':int((S==i).sum()),'mean':float(Ytr[S==i].mean()),'sd':float(Ytr[S==i].std())} for i in [0,1]},'y_mean':ym,'y_std':ys,'fit':stats},indent=2)+'\n')
    Path('models.json').write_text(json.dumps({'feature_mean':mu.tolist(),'feature_std':sd.tolist(),'models':models})+'\n')

def gram(a,y,w=None):
    if w is None: return (a.T@a).astype(np.float64),(a.T@y).astype(np.float64)
    return (a.T@(a*w[:,None])).astype(np.float64),(a.T@(w*y)).astype(np.float64)

def fit_ridge(w,lam=100.):
    g,h=gram(A,Ytr,w)
    R=np.diag([0.]+[lam]*(A.shape[1]-1))
    return np.linalg.solve(g+R,h)

# Reproduce archived predictor exactly, then use freshly fitted readouts for all
# ablations. Archived feature means/std may differ from our refit's standardizer.
old=json.loads(Path('dream_residual_leashed_model.json').read_text())
oldpred=((F[N:]-np.asarray(old['feature_mean']))/np.asarray(old['feature_std']))@np.asarray(old['readout_weight'])+old['readout_bias']
record('archived_pwm',oldpred*old['target_std']+old['target_mean'],{'source':'frozen leashed PWM export'})
base=fit_ridge(None);record('mse_ridge',predX@base,{'ridge_penalty':100},base)
for q in (.5,.25,0.):
    w=1-S*(1-q);coef=fit_ridge(w)
    record('weighted_'+str(q),predX@coef,{'singleton_weight':q,'ridge_penalty':100},coef)
# Shared biological readout + quality-specific nuisance readout. At prediction
# quality channel is ALWAYS zero, so only the high-quality readout is used.
g0,h0=gram(A,Ytr,1-S);g1,h1=gram(A,Ytr,S);D=A.shape[1]
R=np.diag([0.]+[100.]*(D-1));P=np.diag([100.]+[10000.]*(D-1))
coef=np.linalg.solve(np.block([[g0+g1+R,g1],[g1,g1+P]]),np.r_[h0+h1,h1])
record('conditional_ridge',predX@coef[:D],{'main_ridge':100,'quality_interaction_ridge':10000,'quality_intercept_ridge':100},coef)

# Calibration of frozen latent predictions. BHI-style fixed normal CDF uses
# TRAIN label mean/SD. Affine rescaling in validation retains correlation and
# SNV ranking/difference correlation while putting scores back in train units.
def calibration(name,p):
    p=np.asarray(p,float)
    q=ndtr((p-ym)/ys)
    b=np.linalg.lstsq(np.c_[np.ones(V-N),q[:V-N]],Yv,rcond=None)[0]
    assert b[1]>0
    record(name+'_fixed_cdf',b[0]+b[1]*q,{'cdf_center':ym,'cdf_scale':ys,'affine_fit':'validation'},b)
    # Flexible smooth monotone response; fit only validation labels.
    def f(v,x): return v[0]+v[1]*ndtr((x-v[2])/v[3])
    opt=least_squares(lambda v:f(v,p[:V-N])-Yv,[0,20,ym,ys],
         bounds=([-50,0,ym-4*ys,.1*ys],[50,100,ym+4*ys,20*ys]),max_nfev=60)
    record(name+'_fit_cdf',f(opt.x,p),{'cdf_center':float(opt.x[2]),'cdf_scale':float(opt.x[3]),'calibration_fit':'validation','calibration_success':bool(opt.success)},opt.x)
calibration('archived_pwm',preds['archived_pwm'])
calibration('mse_ridge',preds['mse_ridge'])
calibration('conditional_ridge',preds['conditional_ridge'])

# Original LegNet targets: Gaussian-smoothed observed scalar; left and right
# endpoints collect all normal tail probability. This is not the measured
# histogram, only a synthetic target based on the scalar reported label.
edges=np.r_[-np.inf,np.arange(1,18),np.inf]
Q=np.diff(ndtr((edges[None,:]-(Ytr[:,None]+.5))/.5),axis=1).astype(np.float32)
assert np.allclose(Q.sum(1),1)
Qmean=Q@BINS;Qsecond=Q@(BINS**2)
# Low-dimensional ordinal link: one latent linear biological score, separate
# width and intercept for the noisy observation class when requested.
# logits_j = (j*m - j^2/2)/sigma^2. Soft KL gradient via bin moments.
def ordinal(quality):
    D=A.shape[1]
    v0=np.r_[base,np.log(2.),([0.,np.log(2.)] if quality else [])]
    def obj(v):
        w=v[:D].astype(np.float32); m=A@w
        logsd=np.full(N,v[D],np.float32)
        if quality:
            m+=S*np.float32(v[D+1]);logsd+=S*np.float32(v[D+2]-v[D])
        iv=np.exp(-2*logsd)
        z=(m[:,None]*BINS-.5*BINS**2)*iv[:,None]
        # stable log softmax
        z-=z.max(1,keepdims=True);p=np.exp(z);den=p.sum(1);p/=den[:,None]
        val=float((np.log(den)-(Q*z).sum(1)).mean(dtype=np.float64))
        pm=p@BINS; p2=p@(BINS**2)
        g_m=(pm-Qmean)*iv/N
        g_log=-2*iv*(m*(pm-Qmean)-.5*(p2-Qsecond))/N
        reg=1e-4
        g=(A.T@g_m).astype(np.float64)
        val+=.5*reg*float(np.sum(v[1:D]**2));g[1:]+=reg*v[1:D]
        if quality: grad=np.r_[g,g_log[S==0].sum(dtype=np.float64),np.dot(g_m,S),g_log[S==1].sum(dtype=np.float64)]
        else: grad=np.r_[g,g_log.sum(dtype=np.float64)]
        return val,grad
    bounds=[(None,None)]*D+[(np.log(.35),np.log(6.))]+([(None,None),(np.log(.35),np.log(6.))] if quality else [])
    r=minimize(obj,v0,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':80,'ftol':1e-9,'gtol':1e-5})
    p=softmax(((predX@r.x[:D])[:,None]*BINS-.5*BINS**2)*np.exp(-2*r.x[D]),axis=1)@BINS
    record('ordinal_kl'+('_quality' if quality else ''),p,{'loss':float(r.fun),'iterations':int(r.nit),'converged':bool(r.success),'sigma_high_quality':float(np.exp(r.x[D])),'sigma_singleton':float(np.exp(r.x[D+2])) if quality else None},r.x)
ordinal(False); ordinal(True)

# Capacity matched 18-bin output heads: identical logits and regularization,
# compare direct squared error of expected expression against soft-label KL.
# Both with and without the singleton channel. No activity fed at prediction.
def softhead(quality,criterion):
    if quality:
        a=np.column_stack([A,S]); b=np.column_stack([predX,np.zeros(len(predX),np.float32)])
        w0=np.r_[base,0.]
    else:a=A;b=predX;w0=base
    D=a.shape[1]
    w0=w0[:,None]*BINS[None,:]/4
    w0[0]-=.5*BINS**2/4
    reg=1e-5
    count=0
    def obj(v):
        nonlocal count
        w=v.reshape(D,18).astype(np.float32)
        z=a@w;z-=np.max(z,axis=1,keepdims=True)
        p=np.exp(z);den=p.sum(1);p/=den[:,None]
        if criterion=='kl':
            loss=float((np.log(den)-(Q*z).sum(1)).mean(dtype=np.float64))
            delta=(p-Q)/N
        else:
            mean=p@BINS; diff=mean-Ytr
            loss=float(np.mean(diff*diff,dtype=np.float64))/ys**2
            delta=p*(BINS[None,:]-mean[:,None])*(2*diff/(N*ys**2))[:,None]
        grad=(a.T@delta).astype(np.float64)
        vv=v.reshape(D,18);loss+=.5*reg*float(np.sum(vv[1:]**2));grad[1:]+=reg*vv[1:]
        count+=1
        if count%10==0:print('optimizing',criterion,'quality',quality,'eval',count,'objective',loss,'seconds',round(time.monotonic()-t,1),flush=True)
        return loss,grad.ravel()
    r=minimize(obj,w0.ravel().astype(np.float64),jac=True,method='L-BFGS-B',options={'maxiter':55,'ftol':1e-8,'gtol':2e-5})
    pred=softmax(b@r.x.reshape(D,18).astype(np.float32),axis=1)@BINS
    record(criterion+'_18bin'+('_quality' if quality else ''),pred,{'loss':float(r.fun),'iterations':int(r.nit),'converged':bool(r.success),'capacity':D*18,'training_loss':criterion},r.x.reshape(D,18))
for quality in [False,True]:
    for crit in ['mse','kl']:softhead(quality,crit)
print('Fit complete; no evaluation labels opened.',flush=True)
