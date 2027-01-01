"""What the low-rank model forgets. Synthetic stress tests, no behavioural labels."""
import sys,ctypes as ct
import numpy as np
from pathlib import Path
from routes import solve,load
from larva import write
SEED=270304
def run(root,dest):
    f,photo,dn=next((f,p,d) for k,f,p,d in load(root) if k=='ml')
    ids,src,dst,out,inc,q,t,depth,check=solve(f)
    m,n=t.shape
    u,s,v=np.linalg.svd(t,full_matrices=False)
    assert n==3439 and m==116
    with np.load(dest/'middle10.npz') as z:
        np.testing.assert_array_equal(ids[src],z['src']);np.testing.assert_array_equal(ids[dst],z['dst'])
        t2=z['left']@z['right']
        np.testing.assert_allclose(t2,(u[:,:2]*s[:2])@v[:2],atol=1e-15)
    den=np.linalg.norm(t,axis=0)
    def rank(x,e=.1):
        val=np.linalg.eigvalsh(x@x.T)[::-1]
        return int(np.searchsorted(np.cumsum(val),(1-e*e)*val.sum())+1)
    def idsrc(i):
        return [ids[src[i]],*photo.get(ids[src[i]],('unmatched',''))]
    def describe(i):
        a=t[:,i];z=t2[:,i]
        j=np.argmax(abs(a-z))
        return dict(cell=idsrc(i),relative_error=np.linalg.norm(a-z)/den[i],
            max_gap_cell=ids[dst[j]],full=a[j],two=z[j],norm=den[i])
    # Keep leading modes and add a sparse table of exceptions as needed.
    all_rel=np.sqrt(np.maximum(0,1-np.cumsum((s[:,None]*v)**2,axis=0)/den**2))
    guards=[]
    for e in [.01,.05,.1,.2]:
        num=(all_rel>e).sum(1)
        ops=(2*(m+n)-1)*np.arange(1,m+1)-m+2*m*num
        r=int(np.argmin(ops))+1
        special=np.flatnonzero(all_rel[r-1]>e)
        l=u[:,:r]*s[:r]
        approx=l@v[:r]
        residual=t[:,special]-approx[:,special]
        approx[:,special]+=residual
        rel=np.linalg.norm(t-approx,axis=0)/den
        assert rel.max()<e+1e-12
        guards.append(dict(e=e,modes=r,exceptions=len(special),operations=ops[r-1],max=rel.max(),
                           aggregate=np.linalg.norm(t-approx)/np.linalg.norm(t),
                           plain_rank=int(1+np.flatnonzero(num==0)[0])))
        if e==.1:
            np.savez_compressed(dest/'guarded.npz',src=ids[src],dst=ids[dst],left=l,right=v[:r],ix=special,residual=residual)
    j=np.where(ids[dst]==805010)[0].item()
    cells=np.array([a for a,i in enumerate(ids[src]) if i in photo])
    lead=cells[np.argmax(abs(t[j,cells]-t2[j,cells]))]
    same=np.array([a for a in cells if photo[ids[src[a]]][0]==photo[ids[src[lead]]][0] and
        photo[ids[src[a]]][1][:4]==photo[ids[src[lead]]][1][:4] and a!=lead])
    # Match the identifiable eye side and subtype. Among contrasts within
    # 5% of the reduced response, select the largest exact-model discrepancy.
    matched=same[abs(t2[j,lead]-t2[j,same])<=.05*abs(t2[j,lead])]
    alt=matched[np.argmax(abs(t[j,lead]-t[j,matched]))] if len(matched) else same[np.argmin(abs(t2[j,lead]-t2[j,same]))]
    candidates=[dict(cell=idsrc(i),full=t[j,i],two=t2[j,i]) for i in (lead,alt)]
    # Independent random signs for whole senders, held fixed across outgoing
    # branches. These are sensitivity analyses, not estimates of transmitter type.
    solver=ct.CDLL(str(Path('dag.so').resolve())).backward
    solver.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*4
    h=np.zeros((len(ids),m))
    signed=[]
    for k in range(20):
        sign=np.random.default_rng([SEED,k]).choice([-1.,1.],size=len(ids),p=[.3,.7])
        sign[src]=1
        data=q.data*np.repeat(sign,np.diff(q.indptr))
        h.fill(0);h[dst]=np.eye(m)
        assert solver(len(ids),m,*(a.ctypes.data for a in (q.indptr,q.indices,data,h)))==0
        z=h[src].T*out[src]
        assert (abs(z)<=t+1e-13).all()
        signed.append(dict(draw=k,rank10=rank(z),amplitude=np.linalg.norm(z)/np.linalg.norm(t)))
    centered=t-np.outer(inc[dst],out[src])/out[src].sum()
    result=dict(seed=SEED,rank10=rank(t),rank10_after_subtracting_complete_pooling=rank(centered),
        pooling_error=np.linalg.norm(centered)/np.linalg.norm(t),signed=signed,
        worst=describe(np.argmax(all_rel[1])),fraction_outside=np.mean(all_rel[1]>.1),
        giant_example=describe(np.where(ids[src]==248071)[0].item()),guards=guards,readout=805010,
        matched=len(matched),design=candidates)
    write(dest/'stress.json',result)
    print(result)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
