"""Score original and new fits using the same synthetic private interventions."""
import time
import numpy as np
from predictive import MODES, fit_new
import fog_model as fm
from fog_cases import Setting, generate

PILOT = (Setting("primary"),Setting("rare",tau=1.65),
         Setting("hard4",n=256,ratio=4,rho=.97,tau=1.65),
         Setting("hard120",n=256,ratio=120,rho=.97,tau=1.65),
         Setting("edge",n=1024,ratio=120,rho=.97,tau=1.65),
         Setting("missing",tau=1.65), Setting("null",null=True),
         Setting("permuted",permute=True))


def evaluate(seed,p,modes=MODES):
    train,val,(x,u,y,mu),k,_,live,xp,up,target = generate(seed,p)
    f = p.families
    a = k-f
    use = np.arange(x.shape[1])
    if p.case=="missing":
        # Omit one live unlabelled direction. Keep its effect in the target.
        use = np.delete(use,f+np.flatnonzero(live)[a])
    def subset(data):
        return data[0][:,use],data[1][:,use],data[2]
    train,val = subset(train),subset(val)
    scale = np.mean((y-train[2].mean(0))**2)
    power = np.mean(target**2,axis=(0,2))
    for mode in modes:
        begin = time.perf_counter()
        if mode in fm.MODES:
            w,b,offset,ids,_,_ = fm.fit(mode,train,val,k,p.tau)
            assert np.array_equal(ids,np.arange(len(use)))
        else:
            w,b,offset = fit_new(mode,train,val,k,p.tau)
        seconds = time.perf_counter()-begin
        h = fm.activate(x[:,use],u[:,use],w,p.tau)[0]
        pred = h@b+offset
        at = use[f:]-f
        diff = fm.activate(xp[:,at],up[:,at],w[f:],p.tau)[0]-h[:,f:]
        response = np.zeros((len(x),len(live),y.shape[1]))
        response[:,at] = diff[:,:,None]*b[None,f:,:]
        err = np.mean((response[:,live]-target)**2,axis=(0,2))
        noise = np.mean(response[:,~live]**2)
        cost = noise*(~live).sum()
        def skill(section,charge=0.):
            denominator = power[section].sum()
            return 1-(err[section].sum()+charge)/denominator if denominator>0 else None
        row = dict(case=p.case,seed=seed,mode=mode,n=p.n,seconds=seconds,
                   r2=1-np.mean((pred-y)**2)/scale,excess=np.mean((mu-pred)**2),
                   known=skill(slice(a)),hidden=skill(slice(a,None)),
                   overall=skill(slice(None),cost),net=skill(slice(a,None),cost),
                   null_mse=noise,weak_power=power[a:].mean(),hidden_mse=err[a:].mean(),
                   live_response=np.mean(response[:,live]**2),
                   recovered=int(np.sum(err[a:]<power[a:])),
                   known_motion=np.mean(np.abs(w[f:k])),candidate_motion=np.mean(np.abs(w[k:])))
        for name,z in row.items():
            if name not in ("mode","case") and z is not None and not np.isfinite(z):
                raise FloatingPointError((mode,p.case,seed,name))
        yield row
