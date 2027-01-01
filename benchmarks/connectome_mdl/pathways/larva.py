"""Test the entire frozen larval equation and compress its visual impulse response."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.signal import fftconvolve
from maps import get,get_terms
from hierarchy import read,expand,execute
SEED=270301
def write(path,d):
    path.write_text(json.dumps(d,indent=1,allow_nan=False,default=lambda x:x.tolist())+'\n')
def cost(rows):
    return dict(multiply=sum(len(set(g for i,g in r)-{1}) for r in rows),
                add=sum(max(0,len(r)-1) for r in rows))
def rows(w):
    return [[(i,int(col[i])) for i in np.flatnonzero(col)] for col in w.T]
def simulate(w,src,dst,rho,L):
    A=csr_matrix(w.T*rho/np.maximum(w.sum(1),1))
    z=np.eye(len(w))[:,src]
    k=[]
    for l in range(L):
        z=A@z
        k.append(z[dst])
    return np.stack(k)
def main(raw,dest):
    ids,w,a,m=get(raw,'fly')
    src=[i for i,x in enumerate(a) if x[0]=='sensory' and x[2]=='visual']
    dst=[i for i,x in enumerate(a) if x[0]=='DN-VNC']
    n=len(ids); assert (n,len(src),len(dst))==(2952,29,182)
    graph=read('../tour/stats/fly_selected.hier.json.gz')
    np.testing.assert_array_equal(expand(graph),w)
    assert list(ids)==graph['ids']
    model=m['selected']
    terms=list(get_terms(model))
    inputs=[u for u,v in terms]
    outputs=rows(model.residual.T if model.transposed else model.residual)
    for t,(u,v) in enumerate(terms):
        for i,g in v:outputs[i].append((n+t,g))
    def describe(r):return [(ids[i],a[i],int(g)) for i,g in r]
    result=dict(seed=SEED,neurons=n,sources=len(src),sinks=len(dst),edges=np.count_nonzero(w),contacts=int(w.sum()),
        shared=len(inputs),direct=dict(multiply=np.count_nonzero(w>1),add=cost(rows(w))['add']),
        grouped=cost(rows(w)),factored=cost(inputs+outputs),example=[describe(r) for r in terms[153]],
        normalization_multiplies=np.count_nonzero(w.sum(1)))
    rng=np.random.default_rng(SEED)
    test=rng.standard_normal((7,n))
    scale=.9/np.maximum(1,w.sum(1))
    diff=execute(graph,test*scale)-(test*scale)@w
    result['one_step_max']=np.max(abs(diff));assert result['one_step_max']<1e-12
    L=160; B=len(src);C=len(dst)
    drive=rng.standard_normal((4096,B))
    def conv(k):
        # Independent white streams, include the FIR runout and suppress the common one-tick shift.
        return sum(fftconvolve(drive[:,i,None],k[:,:,i],axes=0) for i in range(B))
    for rho in [.9,.65]:
        k=simulate(w,src,dst,rho,L)
        y=conv(k)
        U=np.linalg.eigh(np.einsum('tij,tkj->ik',k,k,optimize=True))[1][:,::-1]
        V=np.linalg.eigh(np.einsum('tij,tik->jk',k,k,optimize=True))[1][:,::-1]
        core=U.T@k@V
        np.testing.assert_allclose(U@core@V.T,k,atol=1e-15)
        E=(k*k).sum()
        tail2=B*rho**(2*(L+1))/(1-rho**2)
        capture=np.cumsum(np.cumsum(np.cumsum(core**2,0),1),2)
        ell,p,q=np.ogrid[1:L+1,1:C+1,1:B+1]
        mult=B*q+ell*p*q+C*p
        add=(B-1)*q+(ell*q-1)*p+(p-1)*C
        grid=[]
        for tol in [.01,.05,.1,.2,.3,.5]:
            mask=(E-capture+tail2)<=tol**2*E
            assert mask.any()
            t,i,j=(int(v)+1 for v in np.unravel_index(np.argmin(np.where(mask,add+mult,np.inf)),mask.shape))
            ix=(t-1,i-1,j-1)
            approx=np.zeros_like(k);approx[:t]=U[:,:i]@core[:t,:i,:j]@V[:,:j].T
            residual=(k-approx)**2
            err=np.sqrt(residual.sum()/E)
            bound=np.sqrt((residual.sum()+tail2)/E)
            assert bound<=tol
            per=np.sqrt(residual.sum((0,1))/np.maximum((k*k).sum((0,1)),1e-45))
            base=int(np.flatnonzero((E-np.cumsum((k*k).sum((1,2)))+tail2)<=tol**2*E)[0]+1)
            grid.append(dict(tolerance=tol,lags=t,output_modes=i,input_modes=j,multiply=mult[ix],add=add[ix],
                kernel=err,upper=bound,stream=np.linalg.norm(y-conv(approx))/np.linalg.norm(y),worst_source=per.max(),
                worst_id=ids[src[per.argmax()]],plain_lags=base))
            if rho==.9 and tol==.1:
                np.savez_compressed(dest/'larva10.npz',src=np.array(ids)[src],dst=np.array(ids)[dst],U=U[:,:i],M=core[:t,:i,:j],V=V[:,:j])
        result[str(rho)]=dict(energy=E,tail_norm_bound=np.sqrt(tail2),active=np.count_nonzero(k.sum((0,2))),
            first_lag=int(np.nonzero(k)[0].min()+1),peak_lag=int((k*k).sum((1,2)).argmax()+1),ranks=grid)
    write(dest/'larva.json',result)
    print(result['factored'],result['0.9'],flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
