"""Context regression over full score trajectories and paired-view grouping."""
from collections import defaultdict
import json
import numpy as np
from scipy.sparse import vstack,eye
from scipy.sparse.linalg import splu
from scipy.ndimage import gaussian_filter1d
from san.hasa.urhasa import UrHASA
from .analysis import DT, TOKENS
from .score import clock,design
from .cepstra import SP

MODES=('vowel','group','label','full','context')


def transitions(labels,data):
    views=[]
    codes=[]
    for name,r in labels.items():
        a=data[name]
        # Learn changes in level, voicing and spectral slope jointly, with
        # endpoints on both sides. The summary does not use the transcript.
        centres=np.rint(np.array(r['t'])/DT).astype(int)
        eligible=(centres>=40)&(centres+24<len(a))
        k=centres[eligible,None]+np.arange(-40,24)
        y=a[k].reshape(len(k),8,8,-1).mean(2)
        d=np.concatenate([y[:,:,:8]/170.,y[:,:,-3:-2],y[:,:,-1:]/15.],axis=2)
        views.append(d-.5*(d[:,0:1]+d[:,-1:]))
        codes.extend(x[0] for x,ok in zip(r['cv'],eligible) if ok)
    x=np.concatenate(views)
    # Mild change of temporal weighting. Dependence is intentional.
    left=x.reshape(len(x),-1)
    right=np.c_[left,.065*np.diff(x,axis=1).reshape(len(x),-1)]
    group=np.zeros(len(left),int)
    trace=[]
    def visit(ix,depth):
        f=UrHASA.primitives(left[ix],right[ix],minimum=max(5,(len(ix)+5)//6),floor=.115)
        trace.append(dict(n=len(ix),depth=depth,curve=f.curve,children=len(f.left)))
        if len(f.left)==1 or depth>=2:
            group[ix]=len(trace)
            return
        for i in range(len(f.left)):
            visit(ix[np.array(f.groups)==i],depth+1)
    visit(np.arange(len(left)),0)
    g=np.unique(group)
    counts=np.stack([np.sum(group[np.array(codes)==c,None]==g,axis=0) for c in TOKENS+'N'])
    if not counts.sum(1).min():
        raise ValueError('missing training symbol')
    return counts/counts.sum(1,keepdims=True),dict(leaf_counts=counts.tolist(),trace=trace,
                        symbols=TOKENS+'N',assignments=group.tolist())


class Fit:
    def __init__(self,labels,data,grouping=transitions,modes=MODES):
        self.labels=labels
        if set(labels)!=set(data):
            raise ValueError('different training sets')
        self.codes,self.report=grouping(labels,data)
        self.regressors={}
        stacked=[]
        for name,r in labels.items():
            a=data[name]
            time=np.arange(len(a))*DT
            # Empty margins contain setup noise. Retain one contiguous span.
            valid=(time>=r['t'][0]-.16)&(time<r['t'][-1]+.32)
            stacked.append((time[valid],r,a[valid]))
        y=np.vstack([z[2] for z in stacked])
        for mode in modes:
            x=vstack([design(time,r,self.codes,mode) for time,r,_ in stacked],format='csr')
            lhs=(x.T@x).tocsc()+3.*eye(x.shape[1],format='csc')
            coef=splu(lhs,permc_spec='COLAMD').solve(x.T@y)
            if not np.isfinite(coef).all():
                raise ValueError('fit')
            self.regressors[mode]=coef

    def predict(self,score,mode,time=None):
        if time is None:
            time=clock(score)
        return design(time,score,self.codes,mode)@self.regressors[mode]


def check_split(full,subset,held):
    want={n for n,r in full.items() if r['bank']!=held}
    if (not subset or len(subset)>=len(full) or set(subset)!=want
            or any(r['bank']==held or r!=full[n] for n,r in subset.items())):
        raise ValueError('invalid held bank')


def train(out,held,grouping=transitions):
    full=json.loads((out/'alignment.json').read_text())
    subset={n:r for n,r in full.items() if r['bank']!=held}
    check_split(full,subset,held)
    return Fit(subset,{n:np.load(out/(n+'.cep.npy')) for n in subset},grouping)
