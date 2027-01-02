"""Finite training certificates. The deployed encoder sees causal keys only."""
from itertools import combinations
import numpy as np
from experiment import envelopes,BUDGET,forecast


def bits(k):
    return int(k-1).bit_length()


def need(x,y):
    # Minimum raw readings before coding, restricted to four measured inputs.
    # Exhaust all raw subsets. Equal rows are indistinguishable to this sensor set.
    rows = []
    for n in range(5):
        for ix in combinations(range(4),n):
            a = x[:,ix] if n else np.zeros((len(x),1),dtype=int)
            k,lo,hi,_ = envelopes(a,y)
            worst = int((hi-lo).max())
            rows.append(dict(inputs=list(ix),count=len(k),error=(worst+1)//2))
    return rows


def scalar(lo,hi,e):
    # Feasible centers for key i lie in [hi[i]-e,lo[i]+e].
    assert np.all(hi-lo<=2*e)
    left,right = hi-e,lo+e
    mask = np.ones(len(lo),bool)
    loc,pts = [],[]
    while mask.any():
        i = int(np.argmin(np.where(mask,right,np.iinfo(np.int64).max)))
        pts.append(int(right[i]))
        loc.append(i)
        mask &= left>right[i]
    p = np.asarray(pts)
    assert np.all(p[np.searchsorted(p,left)]<=right)
    return loc,pts


def packing(lo,hi,e):
    # Each selected key conflicts with every earlier one. Ordering is heuristic.
    if lo.shape[1]==1:
        return scalar(lo[:,0],hi[:,0],e)[0]
    best=[]
    for a,b in [(0,1),(1,0)]:
        for sign in (-1,1,0):
            order=(np.lexsort((sign*lo[:,b],lo[:,a])) if sign else
                   np.argsort((1 if a else -1)*lo.sum(axis=1),kind='stable'))
            keep=[]
            while order.size:
                i=order[0]
                keep.append(int(i))
                apart = ((hi[order,a]-lo[i,a]>2*e)|(hi[i,a]-lo[order,a]>2*e)|
                         (hi[order,b]-lo[i,b]>2*e)|(hi[i,b]-lo[order,b]>2*e))
                order=order[apart]
            if len(keep)>len(best):
                best=keep
    return best


def reduce_cells(index,n,lo,hi):
    a=np.full((n,lo.shape[1]),np.iinfo(np.int64).max)
    b=np.full_like(a,np.iinfo(np.int64).min)
    np.minimum.at(a,index,lo)
    np.maximum.at(b,index,hi)
    center=(a+b)//2
    return center,int((b-center).max())


def grid(lo,hi,width,anchor):
    # Group equal quantized midpoint vectors. Doubling the step can only merge.
    # Ravel in a lossless integer index to avoid slow rowwise Python comparisons.
    coords=((lo+hi)//2-anchor)//width
    maps,centers,radii=[],[],[]
    for j in range(3):
        c=coords//(2**j)
        idx=np.ravel_multi_index((c-c.min(axis=0)).T,tuple(np.ptp(c,axis=0)+1))
        labels,inv=np.unique(idx,return_inverse=True)
        center,r=reduce_cells(inv,len(labels),lo,hi)
        if r>BUDGET[j]:
            return None
        maps.append(inv)
        centers.append(center)
        radii.append(r)
    counts=list(map(len,centers))
    # Fixed-width state is primary, smaller worst relative training radius next.
    cost=(sum(map(bits,counts)),max((4>>j)*r for j,r in enumerate(radii)),sum(counts))
    return cost,maps,centers,radii


def stairs(lo,hi,sign,side,band,axis):
    # Fit strips from the exposed edge of the observed 2D response cloud.
    # Recenter each square along that edge to reduce unused space.
    z=(lo+hi)//2
    q=z[:,[axis,1-axis]]*sign
    ids=np.arange(len(q))
    coarse=np.full(len(q),-1,dtype=int)
    n=0
    while len(ids):
        a=q[ids]
        bot=a[:,0].min()
        low=a[a[:,0]==bot,1].min()
        v=a[(a[:,0]<=bot+band)&(a[:,1]<=low+side),1].max()
        y0=max(v-side,a[a[:,0]<=bot+band,1].min())
        take=(a[:,0]<=bot+side)&(a[:,1]>=y0)&(a[:,1]<=y0+side)
        assert take.any()
        coarse[ids[take]]=n
        n+=1
        if n>16:
            return None
        ids=ids[~take]
    maps,centers,radii=[],[],[]
    labels=coarse
    for e in BUDGET[::-1]:
        center,r=reduce_cells(labels,n,lo,hi)
        if r>e:
            return None
        maps.insert(0,labels)
        centers.insert(0,center)
        radii.insert(0,r)
        # Bisect each parent on both axes. Validate actual interval endpoints.
        if e>BUDGET[0]:
            split=z>center[labels]
            cells,labels=np.unique(4*labels+2*split[:,0]+split[:,1],return_inverse=True)
            n=len(cells)
    counts=list(map(len,centers))
    cost=(sum(map(bits,counts)),max((4>>j)*r for j,r in enumerate(radii)),sum(counts))
    return cost,maps,centers,radii


def choose(lo,hi):
    best=None
    # Budget grid shared across coordinates, centred and edge-anchored variants.
    for width in range(40,105,2):
        for anchor in (np.zeros(lo.shape[1],dtype=int),lo.min(axis=0),
                       np.full(lo.shape[1],-width//2)):
            z=grid(lo,hi,width,anchor)
            if z is not None and (best is None or z[0]<best[0]):
                best=z
                spec=dict(width=width,anchor=anchor.tolist())
    if lo.shape[1]==2:
        for side in (380,387,392,396,400):
            for band in (150,200,250,300,350,400):
                for sign in (-1,1):
                    for axis in (0,1):
                        z=stairs(lo,hi,sign,side,band,axis)
                        if z is not None and (best is None or z[0]<best[0]):
                            best=z
                            spec=dict(side=side,sign=sign,band=band,axis=axis)
    if best is None:
        raise ValueError("no admissible grid in bank")
    score,maps,centers,radii=best
    # One table per level. Map fine ID -> parent -> grandparent.
    edges=[]
    for i in range(2):
        k=np.empty(len(centers[i]),dtype=int)
        k[maps[i]]=maps[i+1]
        assert np.array_equal(k[maps[i]],maps[i+1])
        edges.append(k)
    return spec,maps,centers,edges,radii


def books(codec):
    fine,mid,top=map(np.asarray,codec['centers'])
    f,g=map(np.asarray,codec['parent'])
    return np.stack((fine,mid[f],top[g[f]]),axis=1)


def assign(q,b):
    # Choose one fine symbol by worst normalized discrepancy over the ladder.
    # Every coordinate of q is computed without future access.
    def batch(a):
        dist=np.zeros((len(a),len(b)))
        for j in range(3):
            for d in range(a.shape[1]):
                np.maximum(dist,abs(a[:,d,None]-b[None,:,j,d])*(4>>j),out=dist)
        return dist.argmin(axis=1)
    return np.concatenate([batch(a) for a in np.array_split(q,len(q)//1024+1)])


def project(x,model,d):
    p=forecast(x,model)
    return np.column_stack([p,x[:,1]])[:,:d]


def existing_ids(x,base,exceptions):
    if not exceptions:
        return base
    # Exact exceptions indexed solely by measured length and history.
    ids=base.copy()
    table=np.asarray(exceptions,dtype=np.int64)
    def pack(a):
        assert np.max(np.abs(a))<32768
        return np.ascontiguousarray(a,dtype='<i2').view('<u8').ravel()
    query,stored=pack(x),pack(table[:,:4])
    # Query keys may repeat. Use a sorted lookup for every occurrence.
    perm=np.argsort(stored)
    hit=perm[np.minimum(np.searchsorted(stored[perm],query),len(perm)-1)]
    same=stored[hit]==query
    ids[same]=table[hit[same],4]
    return ids


def fit(x,y,model):
    key,lo,hi,inv=envelopes(x,y)
    if (hi-lo).max()>2*BUDGET[0]:
        raise ValueError("incompatible repeated history")
    spec,maps,centers,edges,radii=choose(lo,hi)
    codec=dict(centers=[c.tolist() for c in centers],parent=[k.tolist() for k in edges])
    b=books(codec)
    predicted=assign(project(key,model,y.shape[1]),b)
    c=b[predicted]
    err=np.maximum(hi[:,None,:]-c,c-lo[:,None,:]).max(axis=2)
    bad=np.any(err>BUDGET,axis=1)
    codec['exceptions']=np.column_stack([key[bad],maps[0][bad]]).tolist()
    actual=existing_ids(key,predicted,codec['exceptions'])
    assert np.all(abs(y[:,None,:]-b[actual[inv]])<=BUDGET[None,:,None])
    results=[]
    for j,e in enumerate(BUDGET):
        w=packing(lo,hi,int(e))
        # Independent certificate check for every pair.
        sep=(hi[w,None,:]-lo[None,w,:]).max(axis=2)>2*e
        assert np.all(sep|sep.T|np.eye(len(w),dtype=bool))
        row=dict(e=int(e),lower=len(w),upper=len(centers[j]),
                 min_bits=bits(len(w)),achieved_bits=bits(len(centers[j])),
                 witness=w,cell_radius=radii[j],
                 train_max=int(np.max(abs(y-b[actual[inv],j,:]))))
        if y.shape[1]==1:
            row['independent_optimum_centers']=scalar(lo[:,0],hi[:,0],int(e))[1]
        results.append(row)
    # Actual numeric payload in a fixed schema. Compiler and code are external.
    # Index tables uint16, centres int16, exceptions 4 int16 + uint16 ID.
    payload=2*(sum(k.size for k in centers)+sum(k.size for k in edges))+10*int(bad.sum())
    return codec,dict(grid=spec,levels=results,keys=len(key),overrides=int(bad.sum()),
                      numeric_table_bytes=payload)
