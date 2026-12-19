"""Re-run the 32 perturbed starts from sign.py with a fixed backward connection."""
import numpy as np
import torch
import sign
import obstruction
from run import write


def run():
    torch.set_num_threads(1)
    x,y,p,q = obstruction.problem()
    seeds = np.arange(9601,9633)
    init = np.stack([sign.initial(p,q,'perturbed',s) for s in seeds])
    edits = np.stack([sign.replace(x,y,list(w)) for w in init])
    v = np.array([1.,-1.])/np.sqrt(2.)
    d = x@v
    rng = np.random.default_rng(3912)
    random = rng.normal(size=(len(seeds),2,2))
    random /= np.linalg.norm(random,axis=(1,2),keepdims=True)
    tx,ty = torch.tensor(x),torch.tensor(y)
    for arm,f,rounds in [('ff',None,0),('common',p,1),('inhibit',-p,1),
                         ('contrast',q,1),('reverse',-q,1),('random',random,1),
                         ('repeat',random,3),('bridge',None,0)]:
        fb = None if f is None else torch.tensor(.25*f)
        w = torch.tensor(edits if arm=='bridge' else init,requires_grad=True)
        opt = torch.optim.Adam([w],lr=.01)
        for step in range(257):
            z = tx@w[:,0]
            out = None
            for _ in range(rounds+1):
                h = z if out is None else z+out@fb
                out = h.relu()
                for i in range(1,4):
                    out = (out@w[:,i]).relu()
            risk = (out-ty).square().sum(2).mean(1)
            if step in (0,32,128,256):
                slopes = (out.detach().numpy()@v)@d/(d@d)
                for seed,slope,err in zip(seeds,slopes,risk.detach().numpy()):
                    yield dict(seed=seed,arm=arm,step=step,slope=slope,risk=err,
                               success=int(slope<=-.4))
            if step==256:
                break
            opt.zero_grad()
            (.5*risk.sum()).backward()
            opt.step()


if __name__=='__main__':
    write('feedback_sign.tsv',list(run()))
