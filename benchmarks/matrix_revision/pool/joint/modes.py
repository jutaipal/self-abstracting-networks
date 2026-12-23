from joint import T,D,proj,moment,mix,dot,bound,fit,trial
from scipy.special import softmax
import numpy as np
import pandas as pd
import sys

def smooth(m,k=3):
    f=np.eye(D)-m@m/((m*m).sum((1,2))[:,None,None]+1e-12)
    for _ in range(k): f=f@f
    return m-m@f

def iterate(x,y,w=None,steps=16,k=3):
    m=np.zeros((T,D,D))
    bank=[]
    for j in range(steps):
        h=moment(x,y-proj(x,m))
        if w is not None: h=mix(w,h)
        m=smooth(m+.125*h,k)
        if j in (3,steps-1):bank.append(m)
    return bank

def readout(v,y,bank,guard=False):
    # normalize for ridge, inverse via Newton-Schulz
    a=np.stack([proj(v,m) for m in bank],axis=-1)
    scale=np.sqrt((a*a).sum(1,keepdims=True)+1e-8)
    a=a/scale
    eye=np.eye(len(bank))
    g=a.transpose(0,2,1)@a+.05*eye
    z=eye/len(bank)
    for _ in range(10): z=z@(2*eye-g@z)
    coef=(z@(a.transpose(0,2,1)@y[:,:,None]))[:,:,0]
    if guard:
        err=y-(a@coef[:,:,None])[:,:,0]
        var=(err*err).mean(1,keepdims=True)*np.diagonal(z,axis1=1,axis2=2)
        coef*=1/(1+np.exp(3-.5*coef**2/(var+1e-9)))
    coef=coef/scale[:,0,:]
    return (np.stack(bank,axis=1)*coef[:,:,None,None]).sum(1)

def learner(x,y,v,rv,method,order):
    if method in ('local','stack','joint'):return fit(x,y,v,rv,method,order)
    if method=='refit':
        return readout(v,rv,[iterate(x,y)[-1]]),None
    h=bound(moment(x,y)).reshape(T,-1)
    h=h/np.sqrt(dot(h,h)+1e-9)
    w=softmax(12*h@h.T-1e4*np.eye(T),axis=1)
    if method in ('random','scramble'):w=w[order][:,order]
    if method=='restack':
        a=iterate(x,y)[-1]
        bank=[a,mix(w,a)]
    else:
        q=(w*w).sum(1,keepdims=True)
        shared=iterate(x,y,(w+q*np.eye(T))/(1+q),
                       k=5 if method in ('light','open','guard','scramble') else 3)
        a=shared[-1]
        s=proj(x,a)
        r=y-s*dot(s,y)/(dot(s,s)+1e-9)
        private=iterate(x,r)
        b=private[-1]
        bank=[a,b]
        if method=='bank':bank=shared+private+[smooth(a,1),smooth(b,1)]
        if method in ('early','open'):bank=shared+private
    return readout(v,rv,bank,method=='guard'),w

methods=['local','stack','joint','refit','restack','reopen','random','bank','early','light','open','guard','scramble']
if __name__=='__main__':
    mode=sys.argv[1]
    rows=[]
    for seed in {'pilot':range(4,7),'fresh':range(26001,26017)}[mode]:
        for case in ['shared','small','flip','unrelated','aligned','perm']:
            rows.extend(trial(seed,case,methods=methods,learner=learner))
        print(seed,flush=True)
        pd.DataFrame(rows).to_csv('modes_'+mode+'.tsv',sep='\t',index=False,float_format='%.8g')
    pd.DataFrame(rows).groupby(['case','method']).mean().drop(columns='seed').to_csv('modes_'+mode+'_means.tsv',sep='\t',float_format='%.6g')
