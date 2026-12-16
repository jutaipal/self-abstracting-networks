"""Discover graph symmetries from unlabeled covariance; select overlapping subgroup orbit atoms.
Synthetic scrambled 5x5 grid, approximate covariance symmetry; direct statistical fitting.
"""
import argparse,csv,itertools
from pathlib import Path
import numpy as np
import networkx as nx
L=5; N=L*L; ID=tuple(range(N)); IJ=np.triu_indices(N); D=N+len(IJ[0])
EDGE=[(a,b) for a in range(N) for b in range(a+1,N) if abs(a//L-b//L)+abs(a%L-b%L)==1]
PAIRS={tuple(t):N+i for i,t in enumerate(zip(*IJ))}
def closure(gens):
    s={ID}; todo=[ID]
    while todo:
        a=todo.pop()
        for b in gens:
            c=tuple(a[i] for i in b)
            if c not in s:s.add(c);todo.append(c)
    return frozenset(s)
def subgroups(G):
    found={frozenset([ID])};todo=list(found)
    while todo:
        H=todo.pop()
        for g in G:
            if g in H:continue
            K=closure(list(H)+[g])
            if K not in found:found.add(K);todo.append(K)
    return sorted(found,key=lambda h:(len(h),sorted(h)))
def automorphisms(C):
    a,b=np.triu_indices(N,1);v=C[a,b];s=np.sort(v);k=np.argmax(np.diff(s));thr=(s[k]+s[k+1])/2
    graph=nx.Graph();graph.add_nodes_from(range(N));graph.add_edges_from(zip(a[v>thr],b[v>thr]))
    if not nx.is_connected(graph):return [ID]
    out=[]
    for m in nx.algorithms.isomorphism.GraphMatcher(graph,graph).isomorphisms_iter():
        out.append(tuple(m[i] for i in range(N)))
        if len(out)>32:return [ID]
    return sorted(out)
def action(g):return np.array(list(g)+[PAIRS[tuple(sorted((g[i],g[j])))] for i,j in zip(*IJ)])
def orbits(H):
    A=np.stack([action(g) for g in H]);seen=set();out=[]
    for i in range(D):
        if i not in seen:
            o=tuple(sorted(set(A[:,i])));seen.update(o);out.append(o)
    return out
def feature(x):return np.column_stack([x,x[:,IJ[0]]*x[:,IJ[1]]])
def dictionaries(G):
    H=subgroups(G);base=orbits([ID]);full=orbits(G)
    def union(*groups):return sorted(set(itertools.chain.from_iterable(groups)))
    return {'raw':base,'full':full,'full_raw':union(base,full),'multi':union(*(orbits(h) for h in H)),
            'single':[union(base,orbits(h)) for h in H if len(h)>1]}
def stats(A,y,B,z):
    mu=A.mean(0);m=y.mean();A=A-mu;B=B-mu
    return A.T@A,A.T@(y-m),B.T@B/len(B),B.T@(z-m)/len(B),np.mean((z-m)**2),mu,m
def fit_path(st,T,atoms,steps=16):
    G,h,V,v,v0,mu,m=st;U=np.zeros((D,len(atoms)))
    for j,o in enumerate(atoms):U[list(o),j]=1/np.sqrt(len(o))
    U/=np.sqrt(np.maximum(np.einsum('ij,ij->j',U,G@U),1e-10))
    C=U.T@G@U;g=U.T@h;C0=C.copy();g0=g.copy();S=[];best=(v0,np.zeros(D),0,0)
    for _ in range(steps):
        d=C.diagonal();gain=np.divide(g*g,d,out=np.zeros_like(g),where=d>1e-8);gain[S]=-1
        j=int(np.argmax(gain))
        if gain[j]<1e-9:break
        S.append(j);q=C[:,j].copy();g-=q*g[j]/d[j];C-=np.outer(q,q)/d[j]
        w=U[:,S]@np.linalg.solve(C0[np.ix_(S,S)]+.0001*np.eye(len(S)),g0[S])
        err=v0-2*w@v+w@V@w
        if err<best[0]:best=(err,w,len(S),sum(len(atoms[i])>1 for i in S))
    err,w,k,shared=best;return err,(T-mu)@w+m,k,shared
def grid_perms():
    r=tuple((i%L)*L+(L-1-i//L) for i in range(N)); f=tuple((i//L)*L+L-1-i%L for i in range(N)); t=tuple((i%L)*L+i//L for i in range(N))
    return closure([r,f]),closure([f]),closure([t])
def verify():
    G,H,K=grid_perms()
    def P(A):return sum(np.eye(N)[list(g)] for g in A)/len(A)
    A,B,C=P(H),P(K),P(closure(list(H)+list(K))); U,s,_=np.linalg.svd(np.column_stack([A,B]),full_matrices=False);U=U[:,s>1e-9];J=U@U.T
    x=np.random.default_rng(42).normal(size=N);parts=[C@x,(J-C)@x,(np.eye(N)-J)@x]
    print('group',len(G),'subgroups',len(subgroups(G)),'commutator',np.linalg.norm(A@B-B@A),'reconstruction',np.linalg.norm(sum(parts)-x),'cross',max(abs(a@b) for a,b in itertools.combinations(parts,2)))
def run(seed,kind,noise):
    rng=np.random.default_rng(seed);G,H,K=grid_perms();cov=np.eye(N)
    for a,b in EDGE:cov[a,b]=cov[b,a]=rng.uniform(.17,.24)
    n,nv,nt=120,200,2000;X=rng.multivariate_normal(np.zeros(N),cov,size=n+nv+nt);U=rng.multivariate_normal(np.zeros(N),cov,size=2400)
    raw=feature(X);w=np.zeros(D)
    def add(H,k,amp):
        O=[o for o in orbits(H) if len(o)>1 and min(o)>=N];ii=rng.choice(len(O),k,replace=False)
        for i in ii:w[list(O[i])]+=rng.choice([-1,1])*amp/np.sqrt(len(O[i]))
    if kind=='full':add(G,4,1.)
    if kind=='mixed':
        add(G,2,.8);add(H,3,1.);add(K,3,1.);w[rng.choice(D,2,replace=False)]+=[1.,-1.]
    if kind=='local':w[rng.choice(D,5,replace=False)]=rng.choice([-1,1],5)
    if kind=='nonsymmetric':w=rng.normal(size=D)/np.sqrt(D)
    y=raw@w;y=(y-y[:n].mean())/y[:n].std();tr=y[:n]+rng.normal(0,noise,n);va=y[n:n+nv]+rng.normal(0,noise,nv);te=y[n+nv:]
    perm=rng.permutation(N);X=X[:,perm];U=U[:,perm];C=np.corrcoef(U.T);learned=automorphisms(C)
    inv=np.argsort(perm);oracle=[tuple(inv[np.asarray(g)[perm]]) for g in G];recovered=int(set(learned)==set(oracle))
    A=feature(X);st=stats(A[:n],tr,A[n:n+nv],va);T=A[n+nv:];ds=dictionaries(learned);r=[]
    def report(method,res):
        v,p,k,s=res;r.append((seed,kind,noise,method,len(learned),recovered,np.sqrt(max(v,0)),np.sqrt(np.mean((p-te)**2)),k,s))
    for mode in ('raw','full','full_raw','multi'):report(mode,fit_path(st,T,ds[mode]))
    report('single',min((fit_path(st,T,atoms) for atoms in ds['single']),key=lambda r:r[0]) if ds['single'] else fit_path(st,T,ds['raw']))
    report('oracle',fit_path(st,T,dictionaries(oracle)['multi']))
    p=rng.permutation(N);inv=np.argsort(p);wrong=[tuple(inv[np.asarray(g)[p]]) for g in learned];report('wrong',fit_path(st,T,dictionaries(wrong)['multi']))
    GG,h,V,v,v0,mu,m=st;ev,vec=np.linalg.eigh(GG);best=None
    for lam in (.1,1,10,30,100,300):
        ww=vec@((vec.T@h)/(np.maximum(ev,0)+lam));err=v0-2*ww@v+ww@V@ww
        if best is None or err<best[0]:best=(err,(T-mu)@ww+m,D,0)
    report('ridge',best)
    z=min((x for x in r if x[3] in ('raw','full','full_raw','single','multi','ridge')),key=lambda x:x[6]);r.append((*z[:3],'gated',*z[4:]));return r
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=8);args=p.parse_args();verify()
    with Path(__file__).with_suffix('.tsv').open('w') as f:
        out=csv.writer(f,delimiter='\t',lineterminator='\n');out.writerow('seed task noise method group_size recovered val_rmse test_rmse coefficients shared_atoms'.split())
        for seed in range(args.seeds):
            for k in ('full','mixed','local','nonsymmetric'):
                for noise in (.3,1.2):out.writerows(run(seed,k,noise))
            f.flush();print(seed,flush=True)
if __name__=='__main__':main()
