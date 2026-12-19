"""Can alternating discrete and linear projections expose a hidden switch?"""
from pathlib import Path
import numpy as np
import matrix_run as m
from product import base, gate

SIZES = np.arange(2,9)
BASIC = ('product','mean','least_squares')
BANK = tuple('bands_'+str(k) for k in SIZES)


def sample(seed,k,continuous):
    n,d = 2048,128
    states,pool = m.latent(seed,n)
    rng = m.rng(seed,310)
    q = np.linalg.qr(rng.normal(size=(d,d)))[0]
    idx = slice(2,2+k)
    def encode(s,mag,nuisance):
        h = s.astype(float)
        if continuous:
            h[:,idx] *= mag
        return np.column_stack((h,nuisance))@q
    def output(s):
        rare = (s[:,idx]>0).all(1)
        return s[:,0]*s[:,1]*(1.-2.*rare),rare
    data = []
    for j,s in enumerate(states):
        h = encode(s,abs(rng.normal(size=(len(s),k))),rng.normal(size=(len(s),d-16)))
        y,r = output(s)
        if j<2:
            y += rng.normal(scale=.35,size=len(s))
        data.append((h,y,r))
    # Control all features except the sign of the last switch coordinate.
    mask = ((1<<k)-1)<<2
    bit = 1<<(k+1)
    off,on = [],[]
    for i in range(256):
        if (i&mask)!=mask:
            continue
        common = np.intersect1d(pool[i],pool[i-bit])
        ix = rng.choice(common,2**(k+1),replace=False)
        off.extend(i-bit+256*ix)
        on.extend(i+256*ix)
    a,b = m.bits(np.array(off),16),m.bits(np.array(on),16)
    mag = abs(rng.normal(size=(len(a),k)))
    noise = rng.normal(size=(len(a),d-16))
    (x,y,_),(v,yv,_),(t,yt,r) = data
    return (x,y,v,yv),(t,yt,r,encode(a,mag,noise),encode(b,mag,noise),output(b)[0]-output(a)[0])


def splits(h,t,response):
    """Best two levels for each training column. Predictions for the query rows."""
    ix = np.argsort(h,axis=0)
    s = np.take_along_axis(h,ix,axis=0)
    sums = np.cumsum(response[ix],axis=0)
    n = len(h)
    j = np.arange(8,n-7)
    a = sums[j-1]
    b = sums[-1]-a
    objective = a*a/j[:,None]+b*b/(n-j[:,None])
    objective[s[j-1]>=s[j]] = -np.inf
    col = np.arange(h.shape[1])
    pos = np.argmax(objective,axis=0)
    cut = j[pos]
    mid = (s[cut-1,col]+s[cut,col])*.5
    ans = np.where(t<mid,a[pos,col]/cut,b[pos,col]/(n-cut))
    return np.where(np.isfinite(objective[pos,col]),ans,response.mean())


def predict(x,y,v,yv,queries):
    mu = x.mean(0)
    x = x-mu
    z = np.concatenate((v,*queries))-mu
    g = base(x,y,np.concatenate((x,z)))
    train,test = g[:len(x)],g[len(x):]
    response = y*train
    out = {'product':test*gate(x,y,train,z,'no_self',0)}
    weak = (response<0).astype(float)
    weak -= weak.mean()
    mean = x.T@weak
    inverse = np.linalg.solve(x.T@x,x.T)
    coeff = inverse@weak
    w = np.repeat(coeff[:,None],len(SIZES),axis=1)
    for _ in range(8):
        p = x@w
        scaled = p*np.sqrt(SIZES/np.maximum(1.e-12,np.mean(p*p,axis=0)))
        counts = np.clip(np.rint((scaled+SIZES)*.5),0,SIZES)
        discrete = 2*counts-SIZES
        w = inverse@discrete
    directions = np.column_stack((mean,coeff,w))
    levels = splits(x@directions,z@directions,response)
    for name,p in zip(BASIC[1:]+BANK,levels.T):
        out[name] = test*p
    scores = {key:np.mean((p[:len(v)]-yv)**2) for key,p in out.items()}
    chosen = {name:min(keys,key=scores.get) for name,keys in
              [('baseline',BASIC),('expanded',BASIC+BANK)]}
    for name,key in chosen.items():
        out[name] = out[key]
    return out,chosen


def trial(seed,k,continuous):
    fit,(t,y,r,a,b,delta) = sample(seed,k,continuous)
    out,chosen = predict(*fit,(t,a,b))
    rows = []
    for arm,p in out.items():
        val,pred,off,on = np.split(p,np.cumsum([len(fit[-1]),len(t),len(a)]))
        error = (pred-y)**2
        effect = on-off
        rows.append(dict(seed=seed,geometry='continuous' if continuous else 'binary',k=k,
                         arm=arm,pick=chosen.get(arm,arm),mse=error.mean(),rare=error[r].mean(),
                         common=error[~r].mean(),effect=np.mean((effect-delta)**2)/4,
                         gain=(effect@delta)/(delta@delta),valid=np.mean((val-fit[-1])**2)))
    return rows


def main():
    root = Path(__file__).resolve().parent/'bands'
    root.mkdir(exist_ok=True)
    rows = []
    for seed in range(25101,25133):
        for k in (3,4,5):
            for cont in (False,True):
                rows.extend(trial(seed,k,cont))
        if (seed-25100)%4==0:
            print(seed-25100,'/ 32',flush=True)
    (root/'scores.tsv').write_text(m.tsv(rows))
    means,contrasts = [],[]
    metrics = ('mse','rare','common','effect','gain','valid')
    draw = m.rng(11,221).integers(0,32,(20000,32))
    for geometry in ('binary','continuous'):
        for k in (3,4,5,'pooled'):
            g = [r for r in rows if r['geometry']==geometry and k in (r['k'],'pooled')]
            arms = BASIC+BANK+('baseline','expanded')
            scores = {}
            for name in arms:
                vals = [r for r in g if r['arm']==name]
                a = np.array([[r[z] for z in metrics] for r in vals]).reshape(32,-1,len(metrics)).mean(1)
                scores[name] = a
                means.append(dict(geometry=geometry,k=k,arm=name,
                                  **dict(zip(metrics,a.mean(0))),cases=len(vals),
                                  bank_choices=sum(r['pick'] in BANK for r in vals),
                                  correct_width=sum(r['pick']=='bands_'+str(r['k']) for r in vals)))
            delta = scores['baseline']-scores['expanded']
            row = dict(geometry=geometry,k=k,n=32,wins=int((delta[:,0]>0).sum()),
                       losses=int((delta[:,0]<0).sum()))
            for j in (0,1,3):
                key = metrics[j]
                avg = delta[:,j]
                row[key+'_reduction'] = avg.mean()
                row[key+'_lo'],row[key+'_hi'] = np.quantile(avg[draw].mean(1),[.025,.975])
            contrasts.append(row)
    (root/'means.tsv').write_text(m.tsv(means))
    (root/'contrasts.tsv').write_text(m.tsv(contrasts))


if __name__=='__main__':
    main()
