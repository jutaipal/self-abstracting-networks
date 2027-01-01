"""Independent F29 experiment using the entire sequence and no peak detector."""
from pathlib import Path
import sys
import numpy as np
from scipy.cluster.vq import kmeans2,vq
from scipy.spatial.distance import cdist

from san.hasa import Contrast, audit_contrasts
from .whole import BANKS, SEED, load, save, spectrum
from .learn import Model, evaluate

V = 12


def trace(x):
    f,db,vo,noise,_=spectrum(x)
    stable = db>-9
    f = f - f.mean(1,keepdims=True)
    f = f - np.median(f[stable],axis=0)
    return np.c_[f/14,db.clip(-54,6)/9,vo*4,noise**.5*4]


def gram(z,k,lag):
    # Preserve direction and count every overlapping word within the take.
    start = np.arange(len(z)-(k-1)*lag)
    if not len(start):
        raise ValueError("short trajectory")
    codes = z[start[:,None]+lag*np.arange(k)] @ (V**np.arange(k))
    return np.bincount(codes,minlength=V**k)/len(codes)


def describe(z):
    return tuple(np.sqrt(np.concatenate([gram(z,k,l) for l in steps]))
                 for k,steps in [(1,[1]),(2,[1,4,12]),(3,[3]),(2,[20,35])])


class Reader:
    def __init__(self,waves,tags):
        paths = [trace(x) for x in waves]
        self.code = kmeans2(np.concatenate(paths),V,minit='++',seed=SEED,
                            iter=18,missing='raise')[0]
        train=[describe(vq(a,self.code)[0]) for a in paths]
        self.model = Model(train,tags)

    def predict(self,pcm):
        return self.model.predict(describe(vq(trace(pcm),self.code)[0]))


def run(root,out):
    rows,waves=load(root)
    result={}
    for b in BANKS:
        train=[j for j,r in enumerate(rows) if r['bank']!=b]
        test=[j for j,r in enumerate(rows) if r['bank']==b]
        reader=Reader([waves[i] for i in train],[rows[i]['c'] for i in train])
        blind=[]
        for i in test:
            z=vq(trace(waves[i]),reader.code)[0]
            w=np.random.default_rng(SEED+i).permutation(z)
            p,q=describe(z),describe(w)
            if not np.array_equal(p[0],q[0]):
                raise AssertionError('unigram control changed')
            contrast=[Contrast('order',z,w)]
            def check(obs):
                return audit_contrasts(contrast,obs,lambda x:x,required=['order']).passed
            blind.append(dict(original=reader.model.predict(p),
                              shuffled=reader.model.predict(q),
                              unigram_moves=check(lambda a:gram(a,1,1)),
                              pair_moves=check(lambda a:gram(a,2,4)),
                              pair_tv=float(.5*abs(gram(z,2,4)-gram(w,2,4)).sum())))
        truth=[rows[i]['c'] for i in test]
        scores={kind:{k:evaluate(truth,[v[kind][k] for v in blind])
                      for k in ['pooled','labelled','induced']}
                for kind in ['original','shuffled']}
        result[b]=dict(fit=[rows[i]['local'] for i in train],test=[rows[i]['local'] for i in test],
            centre=reader.code.tolist(),scales=reader.model.scales,leaf_names=reader.model.symbol,
            tree=reader.model.trace,observations=blind,scores=scores)
        print(b,reader.model.symbol,[[s['hits'] for s in scores[mode].values()] for mode in scores])
    save(out/'orders.json',result)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
