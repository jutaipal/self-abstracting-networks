"""Alternative urH-ASA frame. Remove level and cap setup noise before grouping."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.fft import idct
from san.hasa.urhasa import UrHASA
from .analysis import DT,TOKENS
from .cepstra import SP,AP,decode
from .score import clock


def dynamic_codes(labels,data,arity=6):
    rows,keys=[],[]
    for name,r in labels.items():
        a=data[name]
        c=np.rint(np.array(r['t'])/DT).astype(int)
        ok=(c>=30)&(c+16<len(a))
        y=a[c[ok,None]+np.arange(-30,16)]
        change=np.concatenate([
            y[:,:,:1]/270,
            y[:,:,1:5]/125,
            y[:,:,-3:-2]*1.3,
            y[:,:,-1:]/12],axis=2)
        change=(change-change[:,-8:].mean(1,keepdims=True)).clip(-2,2)
        rows.append(change[:,0:44].reshape(len(y),11,4,-1).mean(2))
        keys.extend(v[0] for v,k in zip(r['cv'],ok) if k)
    z=np.concatenate(rows)
    left=z.reshape(len(z),-1)
    right=np.c_[left,np.diff(z,axis=1).reshape(len(z),-1)*.025]
    result=np.zeros(len(z),int)
    trace=[]
    def visit(ix,depth):
        f=UrHASA.primitives(left[ix],right[ix],minimum=max(4,(len(ix)+arity-1)//arity),floor=.14)
        trace.append(dict(n=len(ix),children=len(f.left),depth=depth,curve=f.curve))
        if len(f.left)==1 or depth>=2:
            result[ix]=len(trace)
        else:
            for k in range(len(f.left)):
                visit(ix[np.array(f.groups)==k],depth+1)
    visit(np.arange(len(z)),0)
    groups=np.unique(result)
    count=np.stack([np.sum(result[np.array(keys)==c,None]==groups,axis=0) for c in TOKENS+'N'])
    if not count.sum(1).min():
        raise ValueError('uncovered articulation')
    return count/count.sum(1,keepdims=True),dict(trace=trace,assignments=result.tolist(),
                            symbols=TOKENS+'N',leaf_counts=count.tolist())


def variations(labels,data):
    # Estimate dispersion of slow movement during phonation, without taking
    # donor audio or transferring the original time series to a new line.
    scales=[]
    for n,r in labels.items():
        x=data[n]
        active=(x[:,-3]>.5)&(x[:,-1]>-7)
        v=gaussian_filter1d(x,4,axis=0)-gaussian_filter1d(x,19,axis=0)
        scales.append(np.median(abs(v[active]),axis=0))
    return np.median(scales,axis=0)


def perform(pred,score,sigma,seed,expressive=True):
    rng=np.random.default_rng(seed)
    y=pred.copy()
    u=clock(score)
    tail=score['end']-u
    # Suppress vocal activity leading into the very first articulation.
    early=u-score['t'][0]
    y[:,-1]-=np.clip((-.112-early)*1300,0,72)
    y[early<-.14,-3]=0
    if expressive:
        def drift(k):
            z=gaussian_filter1d(rng.normal(size=y.shape),k,axis=0)
            return z/np.maximum(z.std(0),1.e-7)
        y+=(.76*drift(9)+.36*drift(2))*sigma
        y[:,-2]+=.075*drift(20)[:,0]-.10*np.sin(2.04*u)
        y[:,-1]+=1.6*np.sin(np.pi*u/score['end'])-2.8*u/score['end']
        y[:,-1]-=np.maximum(.42-tail,0)*8
        # Gentle high-frequency emphasis before synthesis.
        y[:,1]*=1.085
        y[:,2:SP]*=1.085
        y[:,SP]*=.90
        y[:,-3]=pred[:,-3]
        y[early<-.14,-3]=0
    return y
