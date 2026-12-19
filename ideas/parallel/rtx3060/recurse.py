"""Exploratory two-round extraction. Only training labels and validation features determine axes."""
import numpy as np
import pandas as pd
from audit import output
from probe import data

K=np.arange(2,9)

def extract(x,inv,h,v,signal):
    w=np.repeat((inv@(signal-signal.mean()))[:,None],len(K),axis=1)
    def count(a):
        return np.clip(np.rint((a+K)/2),0,K).astype(int)
    for _ in range(8):
        p=x@w
        w=inv@(2*count(p*np.sqrt(K/np.maximum(1e-12,(p*p).mean(0))))-K)
    variance=((x@w)**2).mean(0)
    w=w*np.sqrt(K/np.maximum(1e-12,variance))
    pv=v@w
    distances=np.sqrt(np.mean(((pv+K)/2-count(pv))**2,axis=0))
    distances[variance<1.e-12]=1.
    j=int(distances.argmin())
    return count(x@w)[:,j],count(h@w)[:,j],K[j],distances[j]

def fit(x,h,y):
    inv=np.linalg.solve(x.T@x,x.T)
    v=h[:512]
    mat=(x.T*(y-y.mean()))@x
    e,u=np.linalg.eigh((mat+mat.T)/2)
    def carrier(a):
        return (((a@u[:,[0,-1]])**2)@e[[0,-1]]>=0).astype(int)
    g,gh=carrier(x),carrier(h)
    a,b,k,gap=extract(x,inv,h,v,(y*(2*g-1)<0).astype(float))
    def levels(idx,ix,fallback):
        n=np.bincount(idx,minlength=100)
        vals=np.bincount(idx,weights=y,minlength=100)
        return np.where(n[ix]>0,vals[ix]/np.maximum(n[ix],1),fallback)
    parent=levels(a,b,y.mean())
    free=levels(2*a+g,2*b+gh,parent)
    r=y-levels(a,a,y.mean())
    c,d,l,gap2=extract(x,inv,h,v,(np.abs(r)>2*r.std()).astype(float))
    joint=levels(10*a+c,10*b+d,parent)
    # Matched parallel control, same transform on the raw response without subtraction.
    direct=y-y.mean()
    i,j,parallel_k,_=extract(x,inv,h,v,(np.abs(direct)>2*direct.std()).astype(float))
    parallel=levels(10*a+i,10*b+j,parent)
    return np.array([parent,free,joint,parallel]),k,l,gap,gap2,parallel_k

def trial(seed,scale):
    x,h,z,noise=data(seed,scale)
    mu=x.mean(0)
    x,h=x-mu,h-mu
    rng=np.random.default_rng([seed,971])
    yv_noise=rng.normal(0,.35,512)
    a=(z[:,:2]>0).all(1)
    main=2*(a-.25)
    for rule,rare in [('nested',(z[:,:4]>0).all(1)),('independent',(z[:,2:6]>0).all(1)),
                      ('null',np.zeros(len(z),bool))]:
        truth=main-3*(rare-rare.mean())
        y=truth[:2048]+noise
        valid=truth[2048:2560]+yv_noise
        target=truth[2560:]
        mask=rare[2560:]
        for control in (['intact'] if rule=='null' else ['intact','shuffle_child']):
            train=y.copy()
            if control=='shuffle_child':
                for i in [-1,1]:
                    for j in [-1,1]:
                        groups=(z[:2048,0]==i)&(z[:2048,1]==j)
                        train[groups]=rng.permutation(y[groups])
            preds,k,l,gap,gap2,parallel_k=fit(x,h,train)
            scores=((preds[:,:512]-valid)**2).mean(1)
            err=(preds[:,512:]-target)**2
            one=scores[:2].argmin()
            two=scores[:3].argmin()
            direct=3 if scores[3]<scores[one] else one
            row=dict(seed=seed,scale=scale,rule=rule,control=control,k=k,l=l,gap=gap,gap2=gap2,
                     one_pick=one,two_pick=two,direct_pick=direct,parallel_k=parallel_k)
            for name,ix in zip(['parent','free','joint','one','two','parallel','direct'],[0,1,2,one,two,3,direct]):
                row[name]=err[ix].mean()
                if mask.any():
                    row[name+'_rare']=err[ix,mask].mean()
            yield row

if __name__=='__main__':
    rows=[]
    for seed in range(28101,28125):
        for scale in (.45,1.):
            rows.extend(trial(seed,scale))
    assert rows[:5]==list(trial(28101,.45))
    df=pd.DataFrame(rows)
    output(df,'recurse')
    print(df.assign(used=df.two_pick==2).groupby(['rule','scale','control']).agg(
        used=('used','sum'),parent=('parent','mean'),free=('free','mean'),joint=('joint','mean'),
        one=('one','mean'),two=('two','mean'),direct=('direct','mean'),one_rare=('one_rare','mean'),two_rare=('two_rare','mean')).round(5).to_string())
