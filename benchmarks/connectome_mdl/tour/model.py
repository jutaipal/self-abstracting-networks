"""Portable interpreter for the exported connectome models. Requires NumPy."""
from pathlib import Path
import gzip
import json
import numpy as np

class Connectome:
    """x and y use the final dimension for the neuron's position in ids."""
    def __init__(self,tag='fly',folder=None):
        if tag not in ['fly','all','worm','gap','worm_mixed']:
            raise ValueError(tag)
        root=Path(folder) if folder else Path(__file__).resolve().parent
        with gzip.open(root/(tag+'.json.gz'),'rt') as f:
            self.data=json.load(f)
        self.ids=self.data['ids']
        self.index={s:i for i,s in enumerate(self.ids)}
        self.classes=self.data['classes']
        self.terms=self.data['terms']
        self.n=len(self.ids)

    def adjacency(self):
        w=np.zeros((self.n,self.n),dtype=np.int64)
        for j,row in enumerate(self.data['incoming']):
            for i,g in row:w[i,j]=g
        return w

    def evaluate(self,x):
        """Execute bound, nested definitions. No call to adjacency or matrix multiply."""
        x=np.asarray(x)
        if x.shape[-1]!=self.n: raise ValueError('Wrong number of inputs')
        def call(blocks,j,args):
            root,nodes=blocks[j]
            vals=[]
            for op,i,*rest in nodes:
                if op=='var':y=args[i]
                elif op=='const':y=i
                elif op=='mul':y=vals[i]*vals[rest[0]]
                elif op=='add':y=vals[i]+vals[rest[0]]
                elif op=='call':y=call(blocks,i,[vals[k] for k in rest])
                else:raise ValueError(op)
                vals.append(y)
            return vals[root]
        z=list(np.moveaxis(x.astype(np.result_type(x.dtype,np.int64),copy=False),-1,0))
        for row in self.data['equations']:
            total=np.zeros_like(z[0])
            for code,keys in row:
                blocks=self.data['blocks'][code]
                total+=call(blocks,len(blocks)-1,[z[k] for k in keys])
            z.append(total)
        return np.stack(z[-self.n:],axis=-1)

    def impulse(self,cell,steps=8,scheme='receiver'):
        """Yield all cells at steps 1..steps. No clamping, nonlinearity or fitting."""
        if scheme not in ['receiver','sender']:raise ValueError(scheme)
        w=self.adjacency()
        d=np.maximum(1,w.sum(axis=int(scheme=='sender')))
        x=np.zeros(self.n)
        x[self.index[str(cell)]]=1
        for _ in range(steps):
            x=self.evaluate(x)/d if scheme=='receiver' else self.evaluate(x/d)
            yield x

if __name__=='__main__':
    for name in ['worm','worm_mixed','gap','fly','all']:
        m=Connectome(name)
        w=m.adjacency()
        for j in range(0,m.n,192):
            k=min(j+192,m.n)
            x=np.zeros((k-j,m.n),dtype=np.int64)
            x[np.arange(k-j),np.arange(j,k)]=1
            np.testing.assert_array_equal(m.evaluate(x),w[j:k])
        x=np.random.default_rng(270117).integers(-11,12,(8,m.n))
        np.testing.assert_array_equal(m.evaluate(x),x@w)
        print(name,len(m.ids),'vertices',np.count_nonzero(w),'nonzero entries, all coefficients verified')
