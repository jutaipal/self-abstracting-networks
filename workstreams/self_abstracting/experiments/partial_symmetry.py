"""Hidden cyclic order, exact Fourier projection + local symmetry-breaking residuals.
Synthetic regression; direct fitting and dream-teacher selection share the same dictionary.
Independent validation selects model size; clean test estimates prediction of true rules.
OPENBLAS_NUM_THREADS=1 python partial_symmetry.py --seeds 8
"""
import argparse, csv
from pathlib import Path
import numpy as np

N=32

def sample(rng,n):
    z=rng.normal(size=(n,N)); d=np.minimum(np.arange(N),N-np.arange(N))
    k=np.exp(-.5*(d/1.2)**2); k/=np.linalg.norm(k)
    return np.fft.ifft(np.fft.fft(z,axis=1)*np.fft.fft(k),axis=1).real

def discover(x):
    C=np.corrcoef(x.T); _,V=np.linalg.eigh(C); V=V[:,-6:]; best=(np.inf,None)
    for i in range(6):
        for j in range(i):
            z=V[:,i]+1j*V[:,j]; u=abs(z).std()/abs(z).mean()
            if u<best[0]: best=(u,np.argsort(np.angle(z)))
    pos=best[1].copy(); improved=True
    while improved:
        improved=False
        for i in range(N-1):
            for j in range(i+2,N if i else N-1):
                a,b,c,d=pos[i],pos[i+1],pos[j],pos[(j+1)%N]
                if C[a,c]+C[b,d]>C[a,b]+C[c,d]+1e-12:
                    pos[i+1:j+1]=pos[i+1:j+1][::-1]; improved=True
    return pos

def local(x):
    return np.stack([x,x*np.roll(x,-1,axis=1),x*np.roll(x,-2,axis=1)],axis=1).reshape(len(x),-1)

def basis():
    j=np.arange(N); F=[np.ones(N)/np.sqrt(N)]; groups=[('invariant',[0])]
    for k in range(1,N//2):
        groups.append(('harmonic',[len(F),len(F)+1])); F.extend([np.sqrt(2/N)*np.cos(2*np.pi*k*j/N),np.sqrt(2/N)*np.sin(2*np.pi*k*j/N)])
    groups.append(('harmonic',[len(F)])); F.append((-1.)**j/np.sqrt(N))
    return np.stack(F,axis=1),groups

F,FG=basis()

def dictionary(x,mode):
    if mode=='generic':
        i,j=np.triu_indices(N); A=np.column_stack([x,x[:,i]*x[:,j]])
        return A,[('local',[i]) for i in range(A.shape[1])]
    if mode=='universal':
        A,g=dictionary(x,'generic'); B,h=dictionary(x,'harmonic'); off=A.shape[1]
        return np.column_stack([A,B]),g+[(k,[off+i for i in v]) for k,v in h]
    X=local(x); pieces=[]; groups=[]
    for t in range(3):
        P=X[:,t*N:(t+1)*N]
        if mode in ('mixed','harmonic','invariant'):
            h=P@F; n=1 if mode=='invariant' else N; off=sum(a.shape[1] for a in pieces)
            pieces.append(h[:,:n]); groups.extend((k,[off+i for i in g]) for k,g in FG if max(g)<n)
        if mode in ('mixed','local'):
            off=sum(a.shape[1] for a in pieces);pieces.append(P);groups.extend(('local',[off+i]) for i in range(N))
    return np.column_stack(pieces),groups

def ridge(X,y,V,yv,T):
    mu=X.mean(0);sd=X.std(0).clip(1e-8);m=y.mean();A=(X-mu)/sd;B=(V-mu)/sd;C=(T-mu)/sd
    G=A@A.T if A.shape[1]>len(A) else A.T@A
    e,U=np.linalg.eigh(G); rhs=U.T@(y-m if A.shape[1]>len(A) else A.T@(y-m));best=None
    for lam in (.03,.3,3,30,100,300,1000):
        w=U@(rhs/(np.maximum(e,0)+lam));w=A.T@w if A.shape[1]>len(A) else w
        val=np.mean((B@w+m-yv)**2)
        if best is None or val<best[0]:best=(val,C@w+m,w/sd,m-mu@(w/sd))
    return best

def path(X,y,V,yv,T,groups,proposal=None,steps=24):
    mu=X.mean(0);sd=X.std(0).clip(1e-8);A=(X-mu)/sd;B=(V-mu)/sd;C=(T-mu)/sd
    m=y.mean(); G=A.T@A; h=A.T@(y-m)
    Vg=B.T@B/len(B); Vh=B.T@(yv-m)/len(B); v0=np.mean((yv-m)**2)
    if proposal is None: Pgram=G; ph=h
    else:
        P=(proposal[0]-mu)/sd;z=proposal[1]-proposal[1].mean();P=P-P.mean(0)
        Pgram=P.T@P;ph=P.T@z
    # Only wake sufficient statistics and validation moments enter selection.
    val,sel,kinds,w=select_stats(G,h,Vg,Vh,v0,Pgram,ph,groups,steps)
    return val,C[:,sel]@w+m,sel,kinds,len(sel)

def select_stats(G,h,Vg,Vh,v0,Pgram,ph,groups,steps):
    gram=Pgram.copy();g=ph.copy();sel=[];kinds=[];active=np.ones(len(groups),bool)
    aa=np.array([v[0] for _,v in groups]);bb=np.array([v[-1] for _,v in groups]);pair=aa!=bb
    best=(v0,[],[],np.empty(0))
    for _ in range(steps):
        da=gram[aa,aa];db=gram[bb,bb];ab=gram[aa,bb];ga=g[aa];gb=g[bb];det=da*db-ab*ab
        gain=np.divide(ga*ga,da,out=np.zeros_like(ga),where=da>1e-7)
        gain[pair]=np.divide((db*ga*ga+da*gb*gb-2*ab*ga*gb)[pair],det[pair],out=np.zeros(pair.sum()),where=det[pair]>1e-7)/2
        gain[~active]=-1;k=int(np.argmax(gain))
        if gain[k]<=1e-10:break
        kind,idx=groups[k];active[k]=False;sel+=idx;kinds.append(kind)
        Q=gram[:,idx].copy();H=np.linalg.pinv(gram[np.ix_(idx,idx)],rcond=1e-9);g-=Q@H@g[idx];gram-=Q@H@Q.T
        w=np.linalg.solve(G[np.ix_(sel,sel)]+.1*np.eye(len(sel)),h[sel])
        err=v0-2*w@Vh[sel]+w@Vg[np.ix_(sel,sel)]@w
        if err<best[0]:best=(err,sel.copy(),kinds.copy(),w.copy())
    return best

def run(seed,kind,noise):
    rng=np.random.default_rng(seed); nt,nv,ns=160,160,2500
    x=sample(rng,nt+nv+ns); perm=rng.permutation(N); j=np.arange(N);W=np.zeros((3,N))
    if kind in ('exact','partial'):
        W[1]=.9/np.sqrt(N);W[2]=-.6/np.sqrt(N)
    if kind=='partial':
        W[0]=.8*np.cos(2*np.pi*j/4+.4)/np.sqrt(N);W[1,[3,19]]+= [1.2,-1.1];W[2,25]+=.9
    if kind=='local': W[0,[4,17]]= [1,-1.1];W[1,8]=1.4;W[2,24]=-1.2
    clean=local(x)@W.ravel()
    if kind=='nonlocal': clean=x[:,2]*x[:,12]-x[:,9]*x[:,23]+.7*x[:,0]*x[:,17]
    clean=(clean-clean[:nt].mean())/clean[:nt].std();y=clean[:nt]+rng.normal(0,noise,nt);yv=clean[nt:nt+nv]+rng.normal(0,noise,nv);yt=clean[nt+nv:]
    x=x[:,perm];tr=x[:nt];va=x[nt:nt+nv];te=x[nt+nv:];pos=discover(tr);tp=perm[pos];order=np.mean(np.minimum((tp-np.roll(tp,1))%N,(np.roll(tp,1)-tp)%N)==1)
    # Sleep only sees the ridge teacher, sampled on independent Gaussian dreams.
    D=rng.multivariate_normal(tr.mean(0),np.cov(tr.T)+1e-5*np.eye(N),size=384)
    def data(mode,p):return (*[dictionary(a[:,p],mode)[0] for a in (tr,va,te,D)],dictionary(tr[:,p],mode)[1])
    rows=[]
    def report(method,res):
        val,pred,sel,kinds,k=res;rows.append((seed,kind,noise,method,order,np.sqrt(val),np.sqrt(np.mean((pred-yt)**2)),k,kinds.count('invariant'),kinds.count('harmonic'),kinds.count('local')))
    A,B,C,E,g=data('generic',np.arange(N));val,pred,w,b=ridge(A,y,B,yv,C);report('dense_ridge',(val,pred,[],[],A.shape[1]))
    report('generic_sparse',path(A,y,B,yv,C,g))
    for mode in ('invariant','harmonic','local','mixed'):
        A,B,C,E,g=data(mode,pos);report(mode,path(A,y,B,yv,C,g))
    A,B,C,E,g=data('local',pos);_,_,w,b=ridge(A,y,B,yv,C);dream=E@w+b
    A,B,C,E,g=data('mixed',pos);report('sleep',path(A,y,B,yv,C,g,(E,dream)))
    A,B,C,E,g=data('mixed',np.argsort(perm));report('oracle',path(A,y,B,yv,C,g))
    A,B,C,E,g=data('mixed',rng.permutation(N));report('wrong',path(A,y,B,yv,C,g))
    A,B,C,E,g=data('universal',pos);report('universal',path(A,y,B,yv,C,g))
    A,B,C,E,g=data('generic',pos);_,_,w,b=ridge(A,y,B,yv,C);dream=E@w+b
    A,B,C,E,g=data('universal',pos);report('universal_sleep',path(A,y,B,yv,C,g,(E,dream)))
    # Validation-only choice across structural families, including no symmetry.
    eligible={'dense_ridge','generic_sparse','invariant','harmonic','local','mixed','universal'}
    best=min((r for r in rows if r[3] in eligible),key=lambda r:r[5]);rows.append((*best[:3],'gated',*best[4:]))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=8);a=p.parse_args()
    with Path(__file__).with_suffix('.tsv').open('w') as f:
        w=csv.writer(f,delimiter='\t',lineterminator='\n');w.writerow('seed task noise method order_accuracy val_rmse test_rmse coefficients invariant_groups harmonic_groups local_groups'.split())
        for seed in range(a.seeds):
            for kind in ('exact','partial','local','nonlocal'):
                for noise in (.3,1.2):w.writerows(run(seed,kind,noise))
            f.flush();print(seed,flush=True)
if __name__=='__main__':main()
