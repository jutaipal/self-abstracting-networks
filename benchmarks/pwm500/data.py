"""Synthetic panels. Active IDs and insert metadata stay on the simulator side."""
from pathlib import Path
from hashlib import sha256
import numpy as np
import motifteach as mt

DIGEST="2a6c7c24afb0614ed418c9f02b68845adebf38f80f6cebabbcd5de804eaacb59"
M,C,W,L=628,8,16,256

def families(p):
    # Normalized deviations from background, best alignment on either strand.
    x=p.transpose(0,2,1)-.25
    x/=np.sqrt((x*x).sum((1,2),keepdims=True)+1e-12)
    sims=np.zeros((M,M))
    for y in (x,x[:,::-1,::-1]):
        for shift in range(-W+1,W):
            i,j=max(0,shift),max(0,-shift)
            a=x[:,i:W-j].reshape(M,-1)
            b=y[:,j:W-i].reshape(M,-1)
            np.maximum(sims,a@b.T,out=sims)
    labels=np.arange(M)
    for i,j in zip(*np.where(np.triu(sims>=.85,1))):
        labels[labels==labels[j]]=labels[i]
    return labels

class Panel:
    def __init__(self,path,seed):
        if sha256(Path(path).read_bytes()).hexdigest()!=DIGEST:
            raise ValueError('Unexpected JASPAR file or release')
        pool=[(name,m) for name,m in mt.read_motifs(str(path)) if 6<=m.shape[1]<=W]
        self.seed=seed
        g=self.rng(0)
        selection=g.choice(len(pool),M,replace=False)
        self.names=[pool[i][0] for i in selection]
        self.mats=[pool[i][1] for i in selection]
        self.filters=mt.pwm_filters(self.mats,width=W,strands=2)
        self.p=np.full((M,4,W),.25,np.float32)
        self.valid=np.zeros((M,W),bool)
        for i,a in enumerate(self.mats):
            j=(W-a.shape[1])//2
            s=slice(j,j+a.shape[1])
            self.p[i,:,s]=(a+.01)/(a.sum(0)+.04)
            self.valid[i,s]=True
        self.cdf=self.p.cumsum(axis=1)[:,:3,:]
        self.family=families(self.p)
        self.rate=g.permutation(np.repeat([.5,1.5],M//2))/M
        order=g.permutation(M)
        self.kind=np.zeros(M,int)
        self.kind[order[:10]]=2
        self.kind[order[10:500]]=1
        self.weights=np.zeros((M,C),np.float32)
        self.roles=np.full(M,'decoy',dtype='<U8')
        for i,amp in zip(order[:500],np.r_[np.geomspace(120,10,10),np.linspace(1.25,1,490)]):
            k=g.integers(3)
            self.roles[i]=['all','family','private'][k]
            mask=np.arange(C)//[8,4,1][k]==g.integers([1,2,8][k])
            self.weights[i,mask]=amp*g.choice([-1,1])
        # Pair effects among active weak motifs. Several pairs may share a motif.
        self.pairs=g.choice(order[10:500],size=(96,2),replace=False)
        self.inter=g.choice([-3.,3.],(96,C)).astype(np.float32)
    def rng(self,stream):
        return np.random.default_rng([self.seed,stream])
    def save(self,path):
        np.savez_compressed(path,seed=self.seed,names=self.names,weights=self.weights,
            kind=self.kind,roles=self.roles,frequency=self.rate,family=self.family,
            pairs=self.pairs,interaction=self.inter)
    def fill(self,x,rows,slots,ids,g):
        # Each occupied 16-base bin holds one complete site at a random offset.
        rev=g.integers(2,size=len(ids),dtype=np.int8).astype(bool)
        widths=self.valid[ids].sum(1)
        offset=g.integers(W-widths+1)
        pos=np.arange(W)[None,:]
        rel=pos-offset[:,None]
        keep=(rel>=0)&(rel<widths[:,None])
        col=np.where(rev[:,None],widths[:,None]-1-rel,rel)+(W-widths[:,None])//2
        cdf=self.cdf[ids[:,None],:,np.clip(col,0,W-1)]
        b=(g.random((*col.shape,1))>cdf).sum(2)
        b=np.where(rev[:,None],3-b,b)
        flat=x.reshape(-1,W)
        index=rows*(L//W)+slots
        flat[index]=np.where(keep,b,flat[index])
    def block(self,n,g,case,probe=None,counts=None):
        gc=g.uniform(.35,.65,(n,1))
        u=g.random((n,L))
        x=((u>(1-gc)/2).astype(np.uint8)+(u>.5)+(u>(1+gc)/2))
        used=g.random((n,L//W))<.5
        if probe is not None:
            slot=g.integers(L//W,size=n)
            used[np.arange(n),slot]=False
        row,col=np.where(used)
        ids=g.choice(M,size=len(row),p=self.rate)
        if counts is not None:
            counts+=np.bincount(ids,minlength=M)
        self.fill(x,row,col,ids,g)
        features=np.zeros((n,M),np.uint8)
        np.add.at(features,(row,ids),1)
        def labels():
            out=features@self.weights
            if case=='pairs':
                i,j=self.pairs.T
                out+=(features[:,i]*features[:,j])@self.inter
            return out
        y=labels()
        if probe is None:
            return x,y,y+g.standard_normal(y.shape,dtype=np.float32)
        before=x.copy()
        self.fill(x,np.arange(n),slot,probe,g)
        features[np.arange(n),probe]+=1
        return before,x,labels()-y
    def sample(self,n,stream,case,counts=None):
        rng=self.rng(stream)
        parts=[self.block(min(2048,n-i),rng,case,counts=counts) for i in range(0,n,2048)]
        return tuple(np.concatenate(z) for z in zip(*parts))
    def probes(self,reps,case):
        ids=np.repeat(np.arange(M),reps)
        rng=self.rng(4)
        pieces=[self.block(len(z),rng,case,z) for z in np.array_split(ids,(len(ids)+2047)//2048)]
        return tuple(np.concatenate(z) for z in zip(*pieces))

def check_splits(*xs):
    seen=set()
    for x in xs:
        # Exact full-sequence duplicates and reverse complements.
        keys={min(a.tobytes(),(3-a[::-1]).tobytes()) for a in x}
        if len(keys)!=len(x) or not keys.isdisjoint(seen):
            raise ValueError('Repeated or reverse-complemented full sequence')
        seen.update(keys)
