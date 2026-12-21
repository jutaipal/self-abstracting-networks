"""Small-bank conditional readouts. Train, calibrate and test use disjoint rows."""
from itertools import product
from time import perf_counter
import sys
import numpy as np
import pandas as pd
from scipy.special import expit,softmax
from joint import trial,proj,moment,bound,revise,dot,T
from modes import iterate,readout

def discover(x,y):
    h=bound(moment(x,y)).reshape(T,-1)
    h/=np.sqrt(dot(h,h)+1e-9)
    w=softmax(12*h@h.T-1e4*np.eye(T),axis=1)
    q=dot(w,w)
    a=iterate(x,y,(w+q*np.eye(T))/(1+q),k=5)
    s=proj(x,a[-1])
    b=iterate(x,y-s*dot(s,y)/(dot(s,s)+1e-9))
    return a+b+[revise(x,y)],w

def evidence(v,y,bank,kind):
    p=len(bank)
    x=np.stack([proj(v,m) for m in bank],axis=-1)
    scales=np.sqrt((x*x).sum(1,keepdims=True)+1e-8)
    x=x/scales
    masks=np.array(list(product([0.,1.],repeat=p))) if kind=='average' else np.vstack([1-np.eye(p),np.ones(p)])
    z=masks[None,:,:,None]
    # Simultaneous rank-one conditional updates on all regularized Gram matrices
    gram=x.transpose(0,2,1)@x
    a=np.eye(p)+20*z*gram[:,None]*z.swapaxes(-1,-2)
    c=np.broadcast_to(np.eye(p),a.shape).copy()
    ld=np.zeros(a.shape[:2])
    for j in range(p):
        pivot=a[:,:,j:j+1,j:j+1]
        ld+=np.log(pivot[:,:,0,0])
        f=(a[:,:,:,j:j+1]-np.eye(p)[:,j:j+1])/pivot
        c=c-f@c[:,:,j:j+1,:]
        a=a-f@a[:,:,j:j+1,:]
    rhs=z*(x.transpose(0,2,1)@y[:,:,None])[:,None]
    b=20*(c@rhs)
    rss=dot(y,y)-(rhs.swapaxes(-1,-2)@b)[:,:,0,0]
    loge=-.5*(ld+y.shape[1]*np.log(rss+1e-10))
    if kind=='average':
        weights=softmax(loge,axis=1)
    else:
        # Mixture of the full model and one-deletion neighbours
        weights=softmax(loge,axis=1)
    coef=(weights[:,:,None]*b[:,:,:,0]).sum(1)/scales[:,0,:]
    return (np.stack(bank,axis=1)*coef[:,:,None,None]).sum(1)

def predict(v,y,bank,kind):
    if kind in ('average','delete'):return evidence(v,y,bank,kind)
    m=readout(v,y,bank)
    if kind=='energy':
        r=y-proj(v,m)
        gain=(dot(y,y)-dot(r,r))/((r*r).mean(1,keepdims=True)+1e-9)
        m*=expit(.5*gain-len(bank))[:,:,None]
    return m

def run(seed,case):
    cache={}
    def learner(x,y,v,rv,name,order):
        if not cache:
            start=perf_counter()
            cache['five'],cache['w']=discover(x,y)
            cache['common']=perf_counter()-start
            start=perf_counter()
            cache['six']=cache['five']+[iterate(x,y,k=5)[-1]]
            cache['extra']=perf_counter()-start
        size,kind=name.split('_')
        start=perf_counter()
        b=predict(v,rv,cache[size],kind)
        cache[name]=1000*(perf_counter()-start+cache['common']+(cache['extra'] if size=='six' else 0))
        return b,cache['w']
    methods=['five_energy','five_ridge','five_delete','five_average','six_ridge','six_energy','six_average']
    for row in trial(seed,case,methods=methods,learner=learner):
        row['ms']=cache[row['method']]
        yield row

if __name__=='__main__':
    mode=sys.argv[1]
    rows=[]
    for seed in {'pilot':range(7,10),'fresh':range(29001,29017)}[mode]:
        for case in ['mixed','shared','unrelated','aligned','small','perm']:
            rows.extend(run(seed,case))
        print(seed,flush=True)
        df=pd.DataFrame(rows)
        df.to_csv('conditional_'+mode+'.tsv',sep='\t',index=False,float_format='%.9g')
    df.groupby(['case','method']).mean().drop(columns='seed').to_csv('conditional_'+mode+'_means.tsv',sep='\t',float_format='%.6g')
