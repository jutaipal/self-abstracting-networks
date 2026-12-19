"""Exploratory response feedback on fresh cases. No intervention masks enter fitting."""
import numpy as np
from pathlib import Path
import matrix_run as m

METHODS = ('base','add','residual_gate','shuffle','multiply','no_self','cross','again')


def arrays(seed,cfg,scale,null=False):
    fit,score = m.dataset(seed,'interaction',scale,cfg,'cpu')
    x,y,xv,yv = (a.numpy() for a in fit)
    xt,truth,r,x0,x1,d = (a.numpy() for a in score)
    if null:
        # Use exactly the same examples and noise. Only the scoring code sees the flags.
        (a,b,_),_ = m.latent(seed,cfg.n)
        y = y + a[:,0]*a[:,1] - m.target(a,'interaction')[0]
        yv = yv + b[:,0]*b[:,1] - m.target(b,'interaction')[0]
        truth = truth*(1-2*r.astype(float))
        d = np.zeros_like(d)
    return x,y,xv,yv,xt,truth,r,x0,x1,d


def base(x,y,z):
    """Rank-two response-weighted covariance with both signs."""
    b = (x.T*(y-y.mean()))@x/len(y)
    w,v = np.linalg.eigh((b+b.T)*.5)
    s = np.sum((z@v[:,[0,-1]])**2*w[[0,-1]],axis=1)
    return np.where(s>=0.,1.,-1.)


def gate(x,y,train_base,z,mode,seed):
    """Fit a two-level stump in a direction extracted by one matrix multiply."""
    subtract = mode in ('add','residual_gate')
    response = y-train_base if subtract else y*train_base
    signal = response-response.mean()
    if mode=='shuffle':
        signal=m.rng(seed,221).permutation(signal)
    direction = x.T@signal/len(x)
    h=x@direction
    if mode in ('no_self','cross','again'):
        h=h-(x*x).sum(axis=1)*signal/len(x)
    # Coefficients are always fitted to the same response, even with a shuffled direction.
    order = np.argsort(h)
    t = response[order]
    prefix = np.cumsum(t)
    j = np.arange(8,len(t)-7)
    cost = prefix[j-1]**2/j+(prefix[-1]-prefix[j-1])**2/(len(t)-j)
    best = j[np.argmax(cost)]
    threshold = .5*(h[order[best]]+h[order[best-1]])
    return np.where(z@direction<threshold, t[:best].mean(), t[best:].mean())


def learners(x,y,z,seed):
    # Orient all coordinates using the training mean.
    mu = x.mean(0)
    x,z = (x-mu).astype(float),(z-mu).astype(float)
    train = base(x,y,x)
    ordinary = base(x,y,z)
    out = {'base':ordinary}
    folds = np.array_split(m.rng(seed,222).permutation(len(x)),4)
    oof = np.empty(len(x))
    for idx in folds:
        other = np.ones(len(x),bool)
        other[idx]=False
        oof[idx]=base(x[other],y[other],x[idx])
    for mode in METHODS[1:]:
        if mode=='again':
            # Infer which labels to turn back, then recompute the quadratic matrix once.
            weak = gate(x,y,oof,x,'cross',seed)
            corrected = y*np.where(weak<0,-1.,1.)
            second = base(x,corrected,z)
            out[mode] = second*gate(x,y,oof,z,'cross',seed)
            continue
        correction = gate(x,y,oof if mode=='cross' else train,z,mode,seed)
        if mode=='add':
            out[mode] = ordinary+correction
        elif mode=='residual_gate':
            out[mode] = ordinary*(1+correction)
        else:
            out[mode] = ordinary*correction
    return out


def one(seed,n,scale,null=False):
    cfg = m.Design(n,64 if n==512 else 128,0,0,0,0)
    x,y,xv,yv,xt,truth,r,x0,x1,d = arrays(seed,cfg,scale,null)
    z = np.concatenate([xv,xt,x0,x1])
    out = learners(x,y,z,seed)
    # A guarded version for the null case. Validation never gets the true intervention.
    val = lambda p:np.mean((yv-p[:len(yv)])**2)
    pick = min(('base','cross','again'),key=lambda k:val(out[k]))
    out['guarded'] = out[pick]
    rows=[]
    for name,p in out.items():
        pv,pt,p0,p1 = np.split(p,np.cumsum([len(xv),len(xt),len(x0)]))
        error = (pt-truth)**2
        shift = p1-p0
        rows.append(dict(seed=seed,n=n,scale=scale,null=int(null),arm=name,
                  selected=pick if name=='guarded' else name,
                  mse=error.mean(),rare=error[r].mean(),common=error[~r].mean(),
                  effect=((shift-d)**2).mean()/(1. if null else (d*d).mean()),
                  gain=0. if null else shift@d/(d@d),
                  flipped=((p0*p1)<0).mean(),valid=val(p)))
    return rows


def main():
    root=Path(__file__).resolve().parent/'pilot'
    root.mkdir(exist_ok=True)
    rows=[a for seed in range(24101,24125) for n in (512,2048)
          for scale in m.SCALES for null in (False,True) for a in one(seed,n,scale,null)]
    (root/'product.tsv').write_text(m.tsv(rows))
    out=[]
    for n in (512,2048):
        for scale in m.SCALES:
            for null in (0,1):
                g=[r for r in rows if (r['n'],r['scale'],r['null'])==(n,scale,null)]
                ref=[r for r in g if r['arm']=='base']
                for a in (*METHODS,'guarded'):
                    v=[r for r in g if r['arm']==a]
                    metrics=('mse','rare','common','effect','gain','flipped')
                    summary=dict(n=n,scale=scale,null=null,arm=a,
                          **{k:np.mean([r[k] for r in v]) for k in metrics})
                    diff=np.array([x['mse']-y['mse'] for x,y in zip(ref,v)])
                    lo,hi=np.quantile(m.rng(11,22).choice(diff,(10000,len(diff))).mean(1),[.025,.975])
                    out.append(dict(**summary,vs_base=diff.mean(),lo=lo,hi=hi))
    (root/'product_means.tsv').write_text(m.tsv(out))


if __name__=='__main__':
    main()
