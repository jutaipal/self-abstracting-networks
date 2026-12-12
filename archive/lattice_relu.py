"""ReLU -> sampled max/min lattice -> factored ReLU DAG.
Teacher: 27 independently stored three-way min terms, combined by max.
Reconstruction gets ONLY input queries, output values and local derivatives.
The hidden grouping is used only to generate synthetic truth / test results.
A sampled approximation, not a certificate of global equivalence.
"""
import argparse,csv,itertools,math,time
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist


def evaluate(x, coeff, terms):
    v=x@coeff[:,:-1].T+coeff[:,-1]
    # min/max have the exact ReLU realizations a-ReLU(a-b), b+ReLU(a-b).
    ix=np.asarray(terms); local=v[:,ix]
    j=np.argmin(local,axis=2); mins=np.take_along_axis(local,j[:,:,None],axis=2)[:,:,0]
    k=np.argmax(mins,axis=1); rows=np.arange(len(x)); active=ix[k,j[rows,k]]
    # On each affine region, the derivative is the active affine's slope.
    return mins[rows,k], coeff[active]

def node(op,children):
    c=tuple(sorted(set(children),key=repr))
    return c[0] if len(c)==1 else (op,c)

def components(vertices,edges):
    unseen=set(vertices); out=[]
    while unseen:
        todo=[unseen.pop()]; found=set(todo)
        while todo:
            u=todo.pop(); new=unseen & edges[u]; unseen-=new; found|=new; todo+=list(new)
        out.append(found)
    return out

def factor(terms):
    # Exact distributive factorization on read-once components of the term hypergraph.
    # Each term is a set of affine leaves; the DNF is max of min terms.
    terms=set(map(frozenset,terms)); vertices=set().union(*terms)
    if len(terms)==1: return node('min',vertices)
    adj={i:set() for i in vertices}
    for s in terms:
        for i in s: adj[i]|=s-{i}
    cc=components(vertices,adj)
    if len(cc)>1:
        return node('max',[factor([s for s in terms if s<=c]) for c in cc])
    cc=components(vertices,{i:vertices-{i}-adj[i] for i in vertices})
    if len(cc)>1:
        projected=[{s & c for s in terms} for c in cc]
        if all(frozenset() not in p for p in projected) and math.prod(map(len,projected))==len(terms):
            return node('min',[factor(p) for p in projected])
    return node('max',[node('min',s) for s in terms])

def eval_graph(x,coeff,g):
    a=x@coeff[:,:-1].T+coeff[:,-1]; cache={}
    def go(t):
        if isinstance(t,(int,np.integer)):return a[:,t]
        if t not in cache:
            op,ch=t; z=go(ch[0]);
            for c in ch[1:]:
                v=go(c)
                z=z+np.maximum(v-z,0) if op=='max' else z-np.maximum(z-v,0)
            cache[t]=z
        return cache[t]
    return go(g)

def counts(g,d):
    visited=set(); leaves=set(); ops=0; refs=0
    def visit(t):
        nonlocal ops,refs
        if isinstance(t,(int,np.integer)): leaves.add(int(t));return
        if t in visited:return
        visited.add(t); ops+=len(t[1])-1; refs+=len(t[1]);
        for c in t[1]:visit(c)
    visit(g)
    # Proxy: one unit per scalar affine coefficient and per binary operation.
    # Reference indices, exact bit coding, and compiler overhead are not included.
    return len(leaves),ops,len(leaves)*(d+1)+ops

def flat_graph(terms):return node('max',[node('min',s) for s in terms])

def rmse(a,b):return np.sqrt(np.mean((a-b)**2))

def discover(x,y,coeff,tol):
    v=x@coeff[:,:-1].T+coeff[:,-1];
    # Hasse nodes are subsets of affine pieces; removal of a piece generalizes a min term.
    # Candidate terms are sampled upper sets at the observed function value.
    masks=np.unique(v>=y[:,None]-max(tol,1e-9),axis=0)
    terms=[tuple(np.flatnonzero(m)) for m in masks if m.any()]
    good=[]
    for t in terms:
        z=v[:,t].min(axis=1)
        if np.max(z-y)<=max(1e-8,2.0*tol):good.append(frozenset(t))
    # Absorption: max(min(A),min(B))=min(A) if A subset B.
    minimal=[]
    for s in sorted(good,key=lambda t:(len(t),tuple(sorted(t)))):
        if not any(t<=s for t in minimal):minimal.append(s)
    return minimal

def reconstruct(seed,noise,x,y,local,xv,yv,xt,yt,target,original_cost,original_ops,fidelities):
    d=x.shape[1];scale=np.std(y); pieces=np.unique(np.round(local,10),axis=0)
    Z=linkage(pdist(pieces),method='complete') if len(pieces)>1 else None
    options=[]
    for rad in [0,.025,.05,.1,.15,.25,.4,.65,1.0]:
        groups=fcluster(Z,rad,criterion='distance') if rad>0 and Z is not None else np.arange(len(pieces))+1
        p=np.array([pieces[groups==k].mean(axis=0) for k in np.unique(groups)])
        if len(p)>24:continue # bounded approximate search, no exponential enumeration
        for reltol in [0,.01,.025,.05,.08,.12,.2,.3]:
            t=discover(x,y,p,reltol*scale)
            if not t:continue
            g=factor(t); flat=flat_graph(t)
            v=eval_graph(xv,p,g); f=eval_graph(xv,p,flat)
            assert np.max(abs(v-f))<1e-9
            nleaf,nop,cost=counts(g,d); _,fop,fcost=counts(flat,d)
            ve=rmse(v,yv)/np.std(yv)
            options.append((cost,ve,rad,reltol,g,p,nleaf,nop,fop,fcost,len(t)))
    out=[]
    for fidelity in fidelities:
        ok=[o for o in options if o[1]<=fidelity and o[0]<original_cost]
        if not ok:
            out.append([seed,noise,fidelity,len(pieces),0,original_cost,original_cost,original_ops,original_cost,original_ops,rmse(yt,target),rmse(yt,target),0,0,0,0,0,'fallback'])
            continue
        best=min(ok,key=lambda o:(o[0],o[1])); cost,ve,rad,tol,g,p,nleaf,nop,fop,fcost,nt=best
        yp=eval_graph(xt,p,g)
        out.append([seed,noise,fidelity,len(pieces),nleaf,original_cost,cost,nop,fcost,fop,rmse(yt,target),rmse(yp,target),rmse(yp,yt)/np.std(yt),ve,rad,tol,nt,repr(g)])
    return out

def run(seed,noise,n=3500,kind='expanded',fidelities=(.1,.25)):
    r=np.random.default_rng(seed);d=9
    base=np.c_[np.linalg.qr(r.normal(size=(d,d)))[0].T,r.normal(0,.12,size=9)]
    truth_terms=np.array(list(itertools.product(range(3),range(3,6),range(6,9))))
    x=r.normal(size=(n,d)); xv=r.normal(size=(2000,d)); xt=r.normal(size=(10000,d))
    target,_=evaluate(xt,base,truth_terms)
    if kind=='expanded':
        c=base[truth_terms.ravel()].copy();c+=noise*r.normal(size=c.shape)/np.sqrt(d)
        terms=np.arange(len(c)).reshape(-1,3)
        y,local=evaluate(x,c,terms); yv,_=evaluate(xv,c,terms); yt,_=evaluate(xt,c,terms)
        cost,ops=890,80
    else:
        # Fully connected, independently trained conventional ReLU teacher.
        import torch
        torch.set_num_threads(1);torch.manual_seed(seed)
        net=torch.nn.Sequential(torch.nn.Linear(d,48),torch.nn.ReLU(),torch.nn.Linear(48,48),torch.nn.ReLU(),torch.nn.Linear(48,1))
        X=r.normal(size=(1500,d));Y=evaluate(X,base,truth_terms)[0]+noise*r.normal(size=len(X))
        X=torch.tensor(X,dtype=torch.float32);Y=torch.tensor(Y,dtype=torch.float32)
        opt=torch.optim.Adam(net.parameters(),lr=.003)
        for k in range(2400):
            ii=torch.randint(len(X),(128,));loss=(net(X[ii]).flatten()-Y[ii]).square().mean();opt.zero_grad();loss.backward();opt.step()
        del X,Y
        # Obtain local affine pieces from generic automatic differentiation, without any target information.
        net=net.double()
        def probe(q):
            t=torch.tensor(q,dtype=torch.float64,requires_grad=True); y=net(t).flatten(); g=torch.autograd.grad(y.sum(),t)[0].detach().numpy(); y=y.detach().numpy(); return y,np.c_[g,y-np.sum(g*q,axis=1)]
        y,local=probe(x);yv,_=probe(xv);yt,_=probe(xt)
        ops=96;cost=sum(p.numel() for p in net.parameters())+ops
    return reconstruct(seed,noise,x,y,local,xv,yv,xt,yt,target,cost,ops,fidelities)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',type=int,default=5);ap.add_argument('--probes',type=int,default=3500);ap.add_argument('--output',default='lattice_relu.tsv');ap.add_argument('--kind',choices=['expanded','trained'],default='expanded');a=ap.parse_args()
    fields=['seed','noise','fidelity_limit','observed_affine_pieces','retained_affine_pieces','original_cost','factored_cost','factored_relu_ops','flat_cost','flat_relu_ops','teacher_truth_rmse','reconstruction_truth_rmse','test_teacher_nrmse','validation_teacher_nrmse','clustering_radius','relative_tolerance','terms','expression']
    with open(a.output,'w',newline='') as f:
        w=csv.writer(f,delimiter='\t');w.writerow(fields)
        for noise in ([0,.03,.1] if a.kind=='expanded' else [0,.1]):
            for seed in range(a.seeds):
                t=time.perf_counter();rows=run(seed,noise,a.probes,a.kind)
                for row in rows:w.writerow(row)
                f.flush();print([row[:17] for row in rows],round(time.perf_counter()-t,2),flush=True)
