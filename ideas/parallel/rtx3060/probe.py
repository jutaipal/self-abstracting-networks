"""Fresh NumPy simulation. Hidden states used only for generation, controls and scoring."""
from pathlib import Path
import numpy as np
import pandas as pd
from audit import output

def data(seed,scale):
    rng=np.random.default_rng([seed,378])
    signs=((np.arange(65536)[:,None]>>np.arange(16))%2)*2.-1.
    suffix=np.stack([rng.permutation(256)[:16] for _ in range(256)])
    ids=(np.arange(256)[:,None]+256*suffix).ravel()
    train,test=[rng.permutation(a.ravel()) for a in np.split(ids.reshape(256,16),2,axis=1)]
    assert not np.intersect1d(train,test).size
    z=signs[np.r_[train,test]]
    q=np.linalg.qr(rng.normal(size=(128,128)))[0]
    x=np.column_stack([z,scale*rng.normal(size=(4096,112))])@q
    return x[:2048],x[2048:],z,rng.normal(0,.35,2048)

def decode(x,t,y,k):
    h=x-x.mean(0)
    v=t-x.mean(0)
    mat=(h.T*(y-y.mean()))@h
    a,b=np.linalg.eigh(.5*(mat+mat.T))
    def carrier(h):
        s=((h@b[:,[0,-1]])**2@a[[0,-1]])
        return np.where(s>=0,1.,-1.)
    g,gt=carrier(h),carrier(v)
    weak=(y*g<0).astype(float)
    inv=np.linalg.solve(h.T@h,h.T)
    w=inv@(weak-weak.mean())
    def scale(w):
        return np.sqrt(k/max(np.mean((h@w)**2),1e-12))
    def nearest(p):
        return np.clip(np.rint((p+k)/2),0,k).astype(int)
    for _ in range(8):
        w=inv@(2*nearest((h@w)*scale(w))-k)
    w=w*scale(w)
    p=v@w
    a,b=nearest(h@w),nearest(p)
    # Same information in both alternatives. Constrain or free the sign dependence.
    def fit(i,j,y):
        count=np.bincount(i,minlength=2*(k+1))
        total=np.bincount(i,weights=y,minlength=len(count))
        return np.divide(total,count,out=np.full(len(count),y.mean()),where=count>0)[j]
    product=gt*fit(a,b,y*g)
    free=fit(2*a+(g>0),2*b+(gt>0),y)
    return p,np.sqrt(np.mean(((p+k)/2-b)**2)),product,free

def evaluate(seed,scale):
    x,t,z,noise=data(seed,scale)
    r=(z[:,2:6]>0).all(1)
    parent=(z[:,:2]>0).all(1)
    g=z[:,0]*z[:,1]
    rules={'nested':2*(parent-.25)-3*((z[:,:4]>0).all(1)-.0625),
           'independent':2*(parent-.25)-3*(r-.0625),'interaction':g*(1-2*r)}
    rows=[]
    for rule,y in rules.items():
        k=4 if rule=='interaction' else 2
        target=z[2048:,2:6].sum(1) if k==4 else z[2048:,:2].sum(1)
        for control in ('intact','permuted'):
            observed=y[:2048]+noise
            if control=='permuted':
                # Preserve the common product on interaction, remove both parent and child elsewhere.
                rng=np.random.default_rng([seed,451])
                if rule=='interaction':
                    for sign in (-1.,1.):
                        i=g[:2048]==sign
                        observed[i]=rng.permutation(observed[i])
                else:
                    observed=rng.permutation(observed)
            p,gap,mult,free=decode(x,t,observed,k)
            cos=lambda a: abs(p@a)/max(1.e-12,np.linalg.norm(p)*np.linalg.norm(a))
            rows.append(dict(seed=seed,scale=scale,rule=rule,k=k,control=control,gap=gap,
                             cosine=cos(target),difference_cosine=cos(z[2048:,0]-z[2048:,1]),
                             product_mse=np.mean((mult-y[2048:])**2),free_mse=np.mean((free-y[2048:])**2)))
    return rows

if __name__=='__main__':
    assert evaluate(27101,.45)==evaluate(27101,.45)
    rows=pd.DataFrame([row for seed in range(27101,27125) for scale in (.45,1.) for row in evaluate(seed,scale)])
    output(rows,'probe')
    print(rows.assign(hit=rows.cosine>.99,aligned=rows.gap<.1).groupby(['rule','scale','control']).agg(
        hit=('hit','sum'),aligned=('aligned','sum'),cos=('cosine','mean'),difference=('difference_cosine','mean'),
        product=('product_mse','mean'),free=('free_mse','mean')).round(4).to_string())
