"""Two peaks, one edit-distance shoulder and shuffled controls."""
import itertools,tempfile
from types import SimpleNamespace
import numpy as np
import local_extension as le

def run(seed,mode):
    a=np.zeros((200,200),bool)
    emb=[]
    for j in range(40):
        i=5*j
        a[i:i+4,i:i+4]=True
        emb.extend(itertools.permutations(range(i,i+4)))
        a[i:i+3,i+4]=True
        if j>=35 and mode!='common_only':
            a[i+3,i+4]=True
            if mode!='adjacent':
                a[i+4,i:i+3]=True
    np.fill_diagonal(a,False)
    rng=np.random.default_rng(seed)
    if mode=='shuffled':
        import extension_fast as c
        mask=np.zeros_like(a)
        for p in emb:mask[np.ix_(p,p)]=True
        a,_=c.shuffle(a,mask,rng,30*int(a.sum()))
    args=SimpleNamespace(depth=5,engine='c',workers=2,draws=199,swaps=10,stratified=True)
    with tempfile.TemporaryDirectory() as folder:
        args.checkpoint=folder
        rows=le.test(a,emb,rng,args)
    print(seed,mode,[(r['kind'],r['path'],r['observed'],round(r['excess'],3),r['p']) for r,_ in rows])

if __name__=='__main__':
    for seed in (731,732):
        for mode in ('separated','adjacent','common_only','shuffled'):run(seed,mode)
