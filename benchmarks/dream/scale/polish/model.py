"""Replay the 50-PWM model with exact max-site differentiation and Adam."""
import ctypes as ct
import json
from pathlib import Path
import numpy as np
from scipy.special import expit,softmax

lib=ct.CDLL(str(Path(__file__).with_name('scan.so')))
for fn in [lib.scan,lib.accumulate]:
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5
    fn.restype=None

def prepare(x):
    assert x.dtype==np.uint8 and x.shape[1:]==(80,) and x.max()<4
    both=np.zeros((len(x),192),np.uint8)
    both[:,:80]=x
    both[:,96:176]=3-x[:,::-1]
    bg=np.empty((len(x),84),np.float32)
    for start in range(0,len(x),10000):
        a=x[start:start+10000].astype(np.int32)
        code=a
        for k,off in enumerate([0,4,20],1):
            if k>1:
                code=4*code[:,:-1]+a[:,k-1:]
            size=4**k
            ids=code+np.arange(len(a),dtype=np.int32)[:,None]*size
            bg[start:start+len(a),off:off+size]=np.bincount(ids.ravel(),minlength=len(a)*size).reshape(-1,size)
    return both,bg

def scan(x,off,probs):
    logw=np.ascontiguousarray(np.log(4*probs),np.float32)
    n,m=len(x),len(off)-1
    assert x.dtype==np.uint8 and x.flags.c_contiguous and x.shape==(n,192)
    assert off.dtype==np.int32 and off.flags.c_contiguous and off[0]==0 and off[-1]==len(logw)
    assert logw.shape==(off[-1],4) and np.all((np.diff(off)>0)&(np.diff(off)<=80))
    z=np.empty((n,m),np.float32)
    ids=np.empty((n,m),np.uint8)
    lib.scan(n,m,*(v.ctypes.data for v in [x,off,logw,z,ids]))
    return z.astype(float),ids

def gradient(x,off,ids,grad):
    g=np.ascontiguousarray(grad,np.float64)
    assert g.shape==ids.shape==(len(x),len(off)-1)
    out=np.zeros((off[-1],4))
    lib.accumulate(len(x),len(off)-1,*(v.ctypes.data for v in [x,off,ids,g,out]))
    return out

def dot(a,b):
    return (a*b).sum(1,keepdims=True)

def softback(p,v):
    return p*(v-dot(p,v))

def shape(p,delta,cap=True):
    q=softmax(np.log(p)+delta,axis=1)
    d=q-p
    tv=.5*np.abs(d).sum(1,keepdims=True)
    radius=.1 if cap is True else float(cap)
    scale=np.minimum(1.,radius/np.maximum(tv,1e-12)) if cap else np.ones_like(tv)
    return p+scale*d,q,scale

def back(p,q,scale,v,radius=.1):
    d=q-p
    # v is the gradient with respect to effective probabilities.
    z=scale*(v-(scale<1)*.5*np.sign(d)*dot(d,v)*scale/radius)
    g=softback(q,z)
    return g,softback(p,v-z)+g

class Model:
    def __init__(self):
        m=json.loads(Path('dream_residual_model.json').read_text())
        bank=json.loads(Path('dream_residual_bank.json').read_text())['pfms']
        self.width=np.array(list(map(len,bank)))
        self.off=np.r_[0,self.width.cumsum()].astype(np.int32)
        self.j=np.repeat(np.arange(50),self.width)
        self.log=np.log(np.vstack(bank))
        self.mu=np.array(m['feature_mean'])
        self.std=np.array(m['feature_std'])
        self.ym,self.ys=m['target_mean'],m['target_std']
        self.init=[np.log(np.expm1(m['alpha'])),np.zeros_like(self.log),
                   np.r_[m['readout_weight'],m['readout_bias']]]
        assert self.log.shape==(498,4) and self.mu.shape==(134,)
        np.testing.assert_allclose(self.anchor(self.init[0]),np.vstack(m['pfm_alpha']),atol=3e-7)

    def anchor(self,a):
        return softmax(self.log*np.clip(np.logaddexp(a,0),.05,5)[self.j,None],axis=1)

    def step(self,x,bg,params,y=None,cap=True):
        a,delta,fc=params
        p=self.anchor(a)
        e,q,s=shape(p,delta,cap)
        z,ids=scan(x,self.off,e)
        act=np.expm1(np.clip(z,0,5))
        X=(np.column_stack([act,bg])-self.mu)/self.std
        f=X@fc[:-1]+fc[-1]
        if y is None:
            return self.ym+self.ys*f
        r=(2/len(z))*(f-(y-self.ym)/self.ys)
        gfc=np.r_[X.T@r,r.sum()]
        dz=r[:,None]*(fc[:50]/self.std[:50])*(1+act)*((z>0)&(z<5))
        gd,gp=back(p,q,s,gradient(x,self.off,ids,dz)/e,.2 if cap==.2 else .1)
        ga=np.add.reduceat((gp*self.log).sum(1),self.off[:-1])*expit(a)
        ga*=((np.logaddexp(a,0)>=.05)&(np.logaddexp(a,0)<=5))
        return [ga,gd,gfc]

    def predict(self,x,bg,params,cap=True):
        return np.concatenate([self.step(x[i:i+8192],bg[i:i+8192],params,cap=cap)
                               for i in range(0,len(x),8192)])
