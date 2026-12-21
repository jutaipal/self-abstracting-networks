"""DREAM demo training data only. Group all shared 16-mers on either strand."""
from pathlib import Path
import hashlib,sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

SHA="277090c096efb1592d1b017fffef6d83d96817ae4430109ddc5ba45b66dd8ede"

def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError("Incorrect data")
    left,right="TGCATTTTTTTCACATC","GGTTACGGCTGTT"
    seq,values,idx=[],[],[]
    for i,line in enumerate(path.read_text().splitlines()):
        s,v=line.split()[:2]
        if len(s)==110 and s.startswith(left) and s.endswith(right) and set(s)<=set("ACGT"):
            seq.append(s[len(left):-len(right)])
            values.append(float(v))
            idx.append(i)
    lookup=np.full(256,-1,dtype=int)
    lookup[list(b"ACGT")]=np.arange(4)
    x=lookup[np.frombuffer("".join(seq).encode(),dtype=np.uint8)].reshape(-1,80)
    assert x.shape==(5197,80) and x.min()>=0
    return x,np.asarray(values)[:,None],np.array(idx)

def words(x,k):
    return np.lib.stride_tricks.sliding_window_view(x,k,axis=1)@(4**np.arange(k-1,-1,-1))

def groups(x):
    rev=words(3-x[:,::-1],16)[:,::-1]
    keys=np.minimum(words(x,16),rev).ravel()
    order=keys.argsort()
    hits=keys[order[:-1]]==keys[order[1:]]
    src,dst=order[:-1][hits]//65,order[1:][hits]//65
    graph=coo_matrix((np.ones(len(src)),(src,dst)),shape=(len(x),len(x)))
    _,labels=connected_components(graph,directed=False)
    assert np.all(labels[src]==labels[dst])
    return labels

if __name__=="__main__":
    x,y,idx=load(Path(sys.argv[1]))
    labels=groups(x)
    sizes=np.bincount(labels)
    print(len(x),len(sizes),sizes.max(),sum(sizes==1))
