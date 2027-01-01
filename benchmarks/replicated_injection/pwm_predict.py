"""Predictors see encoded input rows, a supplied filter bank and noisy labels only."""
import hashlib
import numpy as np
from scipy.special import expit
from scipy.optimize import lsq_linear
from gate import admit


def scan(x, filters):
    """Two-strand valid max pooling, no insertion metadata. NumPy SGEMM blocks."""
    m = len(filters)//2
    kernels = filters.transpose(0,2,1).reshape(2*m,-1).copy()
    out = np.empty((len(x),m),np.float32)
    eye = np.eye(4,dtype=np.float32)
    for i in range(0,len(x),96):
        batch = x[i:i+96]
        windows = np.lib.stride_tricks.sliding_window_view(batch,filters.shape[-1],axis=1)
        design = eye[windows].reshape(len(batch), windows.shape[1], -1)
        scores = np.concatenate([(design @ kernels[k:k+128].T).max(1)
                                 for k in range(0,2*m,128)],axis=1)
        out[i:i+len(batch)] = scores.reshape(len(batch),2,m).max(1)
    return out


def control_bank(filters, seed):
    # Shuffle positions independently within each motif, maintaining both strands.
    g = np.random.default_rng([seed,661])
    f = filters[:len(filters)//2]
    out = np.stack([g.permutation(a,axis=1) for a in f])
    return np.concatenate([out,out[:,::-1,::-1]])


def raw_network(x, y, seed, epochs=12, width=64):
    """CPU end-to-end control, fit solely on x[:len(y)]. No early stopping."""
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    n = len(y)
    offset = y.mean(0)
    sd = np.maximum(1., y.std(0))
    target = torch.as_tensor((y-offset)/sd,dtype=torch.float32)
    one = F.one_hot(torch.as_tensor(x,dtype=torch.int64),4).float().transpose(1,2).contiguous()

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.filters = nn.Parameter(torch.randn(width,4,16)*.12)
            self.head = nn.Sequential(nn.BatchNorm1d(width), nn.Linear(width,y.shape[1]))

        def forward(self,v):
            w = self.filters-self.filters.mean(1,keepdim=True)
            conv = F.conv1d(v, torch.cat([w,w.flip((1,2))]))
            top = conv.reshape(len(v),2,width,-1).amax((1,3))
            return self.head(top)

    net=Net()
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.01)
    loss_history=[]
    for epoch in range(epochs):
        net.train()
        perm=np.random.default_rng([seed,epoch,919]).permutation(n)
        losses=0.
        for i in range(0,n,96):
            idx=perm[i:i+96]
            opt.zero_grad(set_to_none=True)
            loss=F.mse_loss(net(one[idx]),target[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            losses+=float(loss.detach())*len(idx)
        loss_history.append(losses/n)
    net.eval()
    with torch.no_grad():
        answer = torch.cat([net(v) for v in one.split(96)]).numpy()
    digest = hashlib.sha256(b"".join(a.numpy().tobytes() for a in net.state_dict().values())).hexdigest()
    return answer*sd+offset,loss_history,digest


def standard(x,n):
    return (x-x[:n].mean(0))/np.maximum(x[:n].std(0),.01)


def ridge(x,y,penalty):
    n = len(y)
    a=x[:n]
    return np.linalg.solve(a.T@a/n + np.eye(a.shape[1])*penalty,a.T@y/n)


def bank(z, filters, y, base):
    """Write alternative predictor branches. z is an input-only score matrix."""
    n = len(y)
    ceiling = filters[:len(filters)//2].max(1).sum(1)
    x = standard(expit(z-.65*ceiling).astype(float),n)
    mu = y.mean(0)
    yt = y-mu
    pred = {}
    # Matched dictionary baseline grid from PWM500 arm C.
    for lam in (.001,.01,.1,1.,10.):
        pred[f"ridge{lam:g}"] = mu+x@ridge(x,yt,lam)
    # A second encoding uses log odds with a fixed 16-bit offset.
    # Split-half dot product estimates reproducible vector energy.
    h = standard(expit((z-16)*np.log(2)).astype(float),n)
    left,right=np.array_split(np.arange(n),2)
    def reliable(a,b):
        def moment(i):
            return (a[i]-a[i].mean(0)).T@(b[i]-b[i].mean(0))/len(i)
        return np.sum(moment(left)*moment(right),axis=1)
    order=np.argsort(-reliable(h,yt),kind="stable")
    pred["sharp"] = mu+h@ridge(h,yt,.1)
    for count in (8,32,128):
        v=h[:,order[:count]]
        pred[f"top{count}"] = mu+v@ridge(v,yt,.1)
    # Partialling out dominant features before fitting the rest is a separate edit.
    offset=pred["top8"]
    residual=y-offset[:n]
    scale=np.maximum(1.,1.4826*np.median(np.abs(residual-np.median(residual,0)),0))
    weak=np.clip(residual,-3*scale,3*scale)
    tail=np.argsort(-reliable(h,weak),kind="stable")[:96]
    tail_x=h[:,tail]
    pred["tail"] = offset+tail_x@ridge(tail_x,weak,.2)
    # Distinguish combining with an existing model from fully replacing it.
    delta = y-base[:n]
    pred["residual"] = base+h@ridge(h,delta,.5)
    pred["offset"] = np.broadcast_to(mu,base.shape)
    return pred,order


def prediction_menu(raw, filters, y, yv, base, seed, permutations=199):
    """No test labels or truth. Each menu is a separate experimental arm."""
    branches,order=bank(raw,filters,y,base)
    va=slice(len(y),len(y)+len(yv))
    fit={}
    info={}
    keys=list(branches)
    grid=keys[:5]
    best=min(grid,key=lambda k:np.mean((yv-branches[k][va])**2))
    fit["tuned_ridge"]=branches[best]
    info["tuned_ridge"]={"chosen":best}
    fit["raw_net"]=base
    for k in ["top8","sharp","tail","residual","offset"]:
        fit[k]=branches[k]
    best_any=min(keys,key=lambda k:np.mean((yv-branches[k][va])**2))
    fit["best_single"]=branches[best_any]
    info["best_single"]={"chosen":best_any}
    for tag,anchor,allow in [
        ("prior",branches["offset"],[k for k in keys if k not in ("offset","residual")]),
        ("hybrid",base,keys),
    ]:
        g=np.stack([branches[k]-anchor for k in allow],axis=-1)
        sub=g[va].reshape(yv.size,-1)
        naive=lsq_linear(sub,(yv-anchor[va]).ravel(),bounds=(0.,1.),method="bvls")
        if not naive.success:
            raise RuntimeError(naive.message)
        fit[tag+"_stack"]=anchor+g@naive.x
        info[tag+"_stack"]=dict(zip(allow,naive.x.tolist()))
        decision=admit(yv,anchor[va],g[va],reserve=.1,permutations=permutations,seed=seed+791)
        fit[tag+"_safe"]=decision.apply(anchor,g)
        info[tag+"_safe"]=dict(p=decision.permutation_p,lower=decision.lower,
                              weights=dict(zip(allow,decision.weights)))
        if tag=="hybrid":
            # Same rule, but exclude the neural model as a proposal by using
            # the prior-only menu above. Here also record the no-veto ablation.
            no=admit(yv,anchor[va],g[va],reserve=.1)
            fit["hybrid_noveto"]=no.apply(anchor,g)
    return fit,info,order
