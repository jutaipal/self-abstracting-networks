"""Fixed-flow multi-output maps. All available adult visual domains, kept separate."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
import sys,io,hashlib,tarfile,ctypes as ct,json
SEED=270303
files={'bridge.csv':'24770406ba3c0916b36d06e839a8a8febccd1551c2a2fefd8063692d757fe6b5',
       'columns.xlsx':'d4af1cacb751036f7e84bfecc9bec79ca010066ac066559c29b566003ec080d3',
       'flow.tar.gz':'397c1c8c5e9141927f27431c5e86c63f627e306836dc4883ca1aeda924aad9b8'}
def load(root):
    for name,sha in files.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    ol=pd.concat([pd.read_excel(root/'columns.xlsx',sheet_name=i) for i in (0,1)])
    bridge=pd.read_csv(root/'bridge.csv')
    photos={int(r[k]):(k,r['column']) for k in ['R7','R8'] for _,r in ol.iterrows() if r[k]>0}
    dn=bridge[bridge.type.str.startswith('DN',na=False)]
    with tarfile.open(root/'flow.tar.gz','r:gz') as tar:
        for e in tar:
            if e.name.endswith('.parquet') and '/sensory=visual/' in e.name:
                yield e.name.split('motor=')[1].split('/')[0],pd.read_parquet(io.BytesIO(tar.extractfile(e).read())),photos,dn
def solve(f):
    ids,ij=np.unique(np.r_[f.pre,f.post],return_inverse=True)
    i,j=np.split(ij,2)
    n=len(ids)
    a=f.weight.to_numpy()
    assert (a>0).all()
    np.testing.assert_allclose(a*10000,np.rint(a*10000),atol=1e-8)
    out=np.bincount(i,weights=a,minlength=n)
    inc=np.bincount(j,weights=a,minlength=n)
    src=np.where(inc==0)[0];dst=np.where(out==0)[0]
    mid=(inc>0)&(out>0)
    np.testing.assert_allclose(inc[mid],out[mid],rtol=0,atol=1e-12)
    q=csr_matrix((a/out[i],(i,j)),shape=(n,n))
    assert q.nnz==len(f) and n*len(dst)<2**31
    assert q.indices.dtype==q.indptr.dtype==np.int32
    solver=ct.CDLL(str(Path('dag.so').resolve())).backward
    solver.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4
    h=np.zeros((n,len(dst)))
    h[dst]=np.eye(len(dst))
    left=solver(n,len(dst),*(v.ctypes.data for v in (q.indptr,q.indices,q.data,h)))
    assert left==0,('graph incomplete',left)
    np.testing.assert_allclose(h.sum(1),1,atol=1e-11,rtol=0)
    t=h[src].T*out[src]
    np.testing.assert_allclose(t.sum(1),inc[dst],atol=1e-11,rtol=0)
    # Independently propagate weighted signals forward as local averages.
    rng=np.random.default_rng(SEED)
    x=rng.standard_normal((len(src),5))
    R=csr_matrix((a/inc[j],(j,i)),shape=(n,n))
    z=np.zeros((n,5));z[src]=x
    y=np.zeros((len(dst),5))
    for step in range(1,300):
        z=R@z
        if not z.any():break
        y+=inc[dst,None]*z[dst]
    else:raise ValueError('unresolved forward dynamics')
    test=np.max(abs(t@x-y))
    assert test<1e-10
    return ids,src,dst,out,inc,q,t,step-1,test
def path(ids,src,dst,out,q,photos,gf):
    # Pick a large single contribution along a path through the giant fibre.
    g=np.where(ids==gf)[0].item()
    cost=q.copy()
    cost.data=-np.log(np.minimum(1,q.data))
    seq=[]
    for mat,ends,weights in [(cost.T,[s for s in src if ids[s] in photos],out),(cost,dst,np.ones_like(out))]:
        ds,prev=dijkstra(mat,indices=g,return_predecessors=True)
        assert np.isfinite(ds[ends]).any()
        end=ends[np.argmin(ds[ends]-np.log(weights[ends]))]
        part=[end]
        while part[-1]!=g:
            pred=prev[part[-1]]
            assert pred>=0 and len(part)<len(ids)
            part.append(pred)
        seq+=part if not seq else part[-2::-1]
    gains=[q[i,j] for i,j in zip(seq,seq[1:])]
    return dict(ids=ids[seq],source=photos[ids[seq[0]]],input_gain=out[seq[0]],fractions=gains,
        path_gain=out[seq[0]]*np.prod(gains))
def approx(t,ids,src,dst,dest,k):
    m,n=t.shape
    u,s,v=np.linalg.svd(t,full_matrices=False)
    E=s@s
    rng=np.random.default_rng(SEED)
    x=rng.standard_normal((n,512));y=t@x
    rows=[]
    def rate(sig,rank):
        return .5*np.log2(1+(s[:rank]/(sig*s[0]))**2).sum()
    for e in [0,.01,.05,.10,.20,.30,.50]:
        r=m if e==0 else int(np.searchsorted(np.cumsum(s**2),E*(1-e**2))+1)
        b=u[:,:r]*s[:r];a=v[:r];z=b@a
        err=np.linalg.norm(t-z)/np.sqrt(E)
        maxcol=np.linalg.norm(t-z,axis=0)/np.linalg.norm(t,axis=0)
        maxrow=np.linalg.norm(t-z,axis=1)/np.linalg.norm(t,axis=1)
        assert err<=e+1e-12
        if e==0:
            mult=np.count_nonzero(t);add=mult-m
        else:mult=r*(n+m);add=mult-r-m
        rows.append(dict(e=e,rank=r,kernel=err,spectral=(s[r]/s[0] if r<m else 0),
            worst_source=maxcol.max(),worst_id=ids[src[maxcol.argmax()]],worst_motor=maxrow.max(),
            stream=np.linalg.norm(y-b@(a@x))/np.linalg.norm(y),
            mul=mult,add=add,bits_per_sample=[rate(sig,r) for sig in [.01,.1,1.]]))
        if e==.1 and dest is not None and k=='ml':
            np.savez_compressed(dest/'middle10.npz',src=ids[src],dst=ids[dst],left=b,right=a)
    return dict(s=s,numerical_rank=np.linalg.matrix_rank(t),levels=rows)
def run(root,dest):
    seen=set();output={};union=set();inputs=set();outputs=set()
    for k,f,photos,dn in load(root):
        assert k not in seen
        seen.add(k)
        ids,src,dst,out,inc,q,t,depth,check=solve(f)
        union.update(ids);inputs.update(ids[src]);outputs.update(ids[dst])
        ix=np.isin(ids,dn.bodyId)
        count=sum(ids[i] in photos for i in src)
        stats=dict(cells=len(ids),edges=len(f),sources=len(src),motors=len(dst),named_DN=int(ix.sum()),R7_R8=count,
             flow=out[src].sum(),max_depth=depth,max_test=check,
             dag_mult=len(src)+np.count_nonzero(np.diff(q.indptr)>1)+int(np.maximum(0,np.diff(q.indptr)-1).sum()),
             dag_add=len(f)-len(ids)+len(src),**approx(t,ids,src,dst,dest,k))
        if k=='ml':
            stats['path']=path(ids,src,dst,out,q,photos,10001)
            p=stats['path']['ids']
            stats['path']['all_routes_gain']=float(t[np.where(ids[dst]==p[-1])[0].item(),np.where(ids[src]==p[0])[0].item()])
        output[k]=stats
        print(k,stats['numerical_rank'],[r['rank'] for r in stats['levels']],stats.get('path',''),flush=True)
    assert len(output)==11
    report=dict(seed=SEED,files=files,unique_cells=len(union),unique_visual=len(inputs),unique_motor=len(outputs),domains=output)
    (dest/'adult.json').write_text(json.dumps(report,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
