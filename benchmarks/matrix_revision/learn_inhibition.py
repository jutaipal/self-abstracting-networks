"""Fit shared, smooth damping gates from noisy held-out prediction losses alone."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from inhibition import components, unroll
from inhibition_cases import batch

MODES = {"scalar":1, "strength":2, "similarity":4, "gated":4}


def objective(params, mode, train):
    x,y,b,q,target = train
    path,_ = unroll(x,y,b,mode,params)
    # Small multi-step penalty makes early prediction errors visible.
    loss = 0.
    for t,wt in ((1,.05),(3,.15),(-1,.8)):
        pred = components(q,b,path[:,t,0],path[:,t,1]).sum(2)
        loss = loss+wt*((pred-target)**2).mean()
    return 1000*loss+.001*((params[0]+6)**2+(params[1:]**2).sum())


def value_grad(params,mode,train):
    # The forward map is analytic near real inputs. No conjugation.
    deriv = [objective(params+1j*1e-20*axis,mode,train).imag/1e-20
             for axis in np.eye(len(params))]
    return objective(params,mode,train),np.asarray(deriv)


def learn():
    train = batch(range(1041,1089),"learn",96)[:5]
    result = {}
    for name,size in MODES.items():
        start = np.zeros(size)
        start[0] = -6.
        opt = minimize(value_grad,start,args=(name,train),method="L-BFGS-B",jac=True,
                       bounds=[(-12.,2.)]+[(-10.,10.)]*(size-1),options={"maxiter":70})
        if not opt.success:
            raise RuntimeError(f"{name}: {opt.message}")
        result[name] = dict(theta=opt.x.tolist(),loss=float(opt.fun),iterations=int(opt.nit))
        print(name,result[name],flush=True)
    return result


if __name__ == "__main__":
    with Path("gates.json").open("x") as f:
        json.dump(learn(),f,indent=2)
        f.write("\n")
