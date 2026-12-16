"""Two successive graph rewrites, followed by new compositional prediction tasks.
Synthetic Gaussian inputs, supplied task gates, unknown primitive directions/counts.
"""
import os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[var]='1'
import argparse, json, csv, math
import numpy as np
import torch
from scipy.stats import t as student
from scipy.spatial.distance import cdist

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

def norm(x): return x / np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def phi(x,u): return ((x@u.T)**2-1)/np.sqrt(2)
def features(x,u,v): return np.tanh(phi(x,u)@v.T)
def make_split(rng,d,g,n,target,noise):
    x=rng.normal(size=(g,n,d)); y=target(x)
    return x,y+rng.normal(size=y.shape)*noise

def learn(A,B,act,seed,steps,groups=None,init=None):
    """Actual graph: one trainable vector per group and one output weight per gate."""
    x,y=map(torch.tensor,A); z,t=map(torch.tensor,B);g,n,d=x.shape
    ids=np.arange(g) if groups is None else groups
    k=int(ids.max())+1; ix=torch.tensor(ids)
    rng=np.random.default_rng(seed)
    if init is None:
        if act=='square':
            M=np.einsum('gni,gn,gnj->gij',A[0],A[1],A[0])/n
            s,u=np.linalg.eigh(M);idx=np.argmax(abs(s),axis=1)
            init=u[np.arange(g),:,idx]; amp=s[np.arange(g),idx]/np.sqrt(2)
        else:
            init=norm(np.einsum('gni,gn->gi',A[0],A[1]));amp=np.ones(g)
    # Initialize gate weights by conditional least squares; avoid losing a
    # signed response merely because the candidate shared unit was reoriented.
    z0=np.einsum('gnd,gd->gn',A[0],init[ids]);h0=(z0*z0-1)/np.sqrt(2) if act=='square' else np.tanh(z0)
    hc=h0-h0.mean(1,keepdims=True);yc=A[1]-A[1].mean(1,keepdims=True)
    amp=(hc*yc).sum(1)/np.maximum((hc*hc).sum(1),1e-12);offset=A[1].mean(1)-amp*h0.mean(1)
    u=torch.tensor(init,requires_grad=True); a=torch.tensor(amp,requires_grad=True)
    b=torch.tensor(offset,requires_grad=True);opt=torch.optim.Adam([u,a,b],lr=.015 if groups is not None else .025)
    def call(xx):
        v=torch.nn.functional.normalize(u,dim=1) if act=='square' else u
        f=torch.einsum('gnd,gd->gn',xx,v[ix])
        f=(f*f-1)/math.sqrt(2) if act=='square' else torch.tanh(f)
        return a[:,None]*f+b[:,None]
    best=np.full(g if groups is None else 1,np.inf);bank=np.zeros((k,d));coef=np.zeros(g);bias=np.zeros(g)
    for i in range(steps+1):
        if i%5==0:
            with torch.no_grad():
                loss=((call(z)-t)**2).mean(1).numpy();v=(torch.nn.functional.normalize(u,dim=1) if act=='square' else u).detach().numpy();aa=a.detach().numpy();bb=b.detach().numpy()
                if groups is None:
                    take=loss<best;best[take]=loss[take];bank[take]=v[take];coef[take]=aa[take];bias[take]=bb[take]
                elif loss.mean()<best[0]:
                    best[0]=loss.mean();bank=v.copy();coef=aa.copy();bias=bb.copy()
        if i<steps:
            opt.zero_grad();((call(x)-y)**2).mean().backward();opt.step()
    return bank,coef,bias,ids

def predict(model,x,act):
    u,a,b,ix=model;z=np.einsum('gnd,gd->gn',x,u[ix]);z=(z*z-1)/np.sqrt(2) if act=='square' else np.tanh(z)
    return a[:,None]*z+b[:,None]

def rewrite(model,A,B,cal,act,seed):
    """Group trained computations by response equivalence on unlabeled inputs;
    jointly refit candidate graph and validate before committing the rewrite."""
    u,a,b,_=model
    h=phi(cal,u) if act=='square' else np.tanh(cal@u.T)
    c=norm((h-h.mean(0)).T);sim=c@c.T;g=len(u)
    olderr=np.mean((predict(model,B[0],act)-B[1])**2,axis=1)
    best=(g,olderr.mean(),model,np.empty((0,u.shape[1])),np.empty((0,u.shape[1])))
    for cut in [.90,.95,.98]:
        groups=[];left=set(range(g))
        while left:
            j=max(sorted(left),key=lambda i:sum(abs(sim[i,k])>=cut for k in left))
            ids=[i for i in sorted(left) if abs(sim[j,i])>=cut]
            # Square responses are sign-invariant; use vector signs to average.
            signs=np.sign(u[ids]@u[j]) if act=='square' else np.sign(sim[j,ids])
            v=(u[ids]*signs[:,None]).mean(0)
            if act=='square':v=norm(v)
            groups.append((ids,v));left.difference_update(ids)
        if len(groups)>=g:continue
        ix=np.empty(g,dtype=int)
        for i,(ids,_) in enumerate(groups):ix[ids]=i
        init=np.array([v for ids,v in groups]); m=learn(A,B,act,seed,120,ix,init)
        err=np.mean((predict(m,B[0],act)-B[1])**2,axis=1)
        if err.mean()<=olderr.mean()+.02 and np.max(err-olderr)<=.20:
            shared=np.array([len(ids)>1 for ids,_ in groups]);key=(len(groups),err.mean())
            if key<best[:2]:best=(*key,m,m[0][shared],init[shared])
    return best[2:]

def design(h):
    i,j=np.triu_indices(h.shape[1]);return np.column_stack((h,h[:,i]*h[:,j]))
def ridge(A,B,fun):
    x,y=A;z,t=B;F=fun(x);V=fun(z);m=F.mean(0);s=F.std(0);s[s<1e-8]=1
    F=(F-m)/s;V=(V-m)/s;mu=y.mean();u,w,v=np.linalg.svd(F,full_matrices=False);q=u.T@(y-mu)
    best=np.inf
    for lam in [.1,1,10,100,1000]:
        a=v.T@(w*q/(w*w+lam));e=np.mean((V@a+mu-t)**2)
        if e<best:best=e;coef=a
    return lambda xx:((fun(xx)-m)/s)@coef+mu,best

def kernel(A,B,fun):
    x,y=A;z,t=B;F=fun(x);V=fun(z);m=F.mean(0);s=np.maximum(F.std(0),1e-8);F=(F-m)/s;V=(V-m)/s
    D=cdist(F,F,'sqeuclidean');Dv=cdist(V,F,'sqeuclidean');scale=max(np.median(D),1e-8);mu=y.mean();best=np.inf
    for gamma in [.25,1,4]:
        K=np.exp(-D*gamma/scale);Kv=np.exp(-Dv*gamma/scale);e,u=np.linalg.eigh(K);q=u.T@(y-mu)
        for lam in [.01,.1,1,10]:
            a=u@(q/(np.maximum(e,0)+lam));err=np.mean((Kv@a+mu-t)**2)
            if err<best:best=err;aa=a;gg=gamma
    return lambda xx:np.exp(-cdist((fun(xx)-m)/s,F,'sqeuclidean')*gg/scale)@aa+mu,best

def run(seed,case):
    rng=np.random.default_rng(seed);d=24;g=24;r=4
    U=norm(rng.normal(size=(12,d)));U[:4]=np.linalg.qr(rng.normal(size=(d,4)))[0].T
    ids=np.r_[np.arange(16)%4,np.arange(4,12)];a=rng.choice([-1,1],g)*rng.uniform(1.5,2.5,g)
    def t1(x):return phi(x.reshape(-1,d),U).reshape(*x.shape[:2],12)[np.arange(g)[:,None],np.arange(x.shape[1])[None,:],ids[:,None]]*a[:,None]
    A=make_split(rng,d,g,384,t1,.65);B=make_split(rng,d,g,192,t1,.65);T=make_split(rng,d,g,512,t1,.65)
    old=learn(A,B,'square',seed,160);cal=rng.normal(size=(512,d));new,shared,extract=rewrite(old,A,B,cal,'square',seed)
    # Second-layer computations are nonlinear functions of first-layer primitives.
    V=np.zeros((12,12));V[:4,:4]=np.linalg.qr(rng.normal(size=(4,4)))[0].T*1.5
    V[4:,4:]=norm(rng.normal(size=(8,8)))*1.5
    if case=='unrelated':V=norm(rng.normal(size=(24,12)))*1.5;ids2=np.arange(g)
    else:ids2=ids
    a2=rng.choice([-1,1],g)*rng.uniform(1.5,2.5,g)
    def t2(x):return features(x.reshape(-1,d),U,V).reshape(*x.shape[:2],len(V))[np.arange(g)[:,None],np.arange(x.shape[1])[None,:],ids2[:,None]]*a2[:,None]
    A2=make_split(rng,d,g,320,t2,.5);B2=make_split(rng,d,g,160,t2,.5);T2=make_split(rng,d,g,512,t2,.5)
    Q=new[0];transform=lambda D:(phi(D[0],Q),D[1]);old2=learn(transform(A2),transform(B2),'tanh',seed+1,200)
    new2,shared2,extract2=rewrite(old2,transform(A2),transform(B2),phi(cal,Q),'tanh',seed+1)
    info=dict(seed=seed,case=case,units1_old=len(old[0]),units1_new=len(new[0]),units2_old=len(old2[0]),units2_new=len(new2[0]),shared2=len(shared2),old1=np.mean((predict(old,T[0],'square')-T[1])**2),new1=np.mean((predict(new,T[0],'square')-T[1])**2),old2=np.mean((predict(old2,transform(T2)[0],'tanh')-T2[1])**2),new2=np.mean((predict(new2,transform(T2)[0],'tanh')-T2[1])**2))
    # Entire stage-two shared bank is learned; third tasks are products of new
    # nonlinear primitives, absent from earlier task outputs. Include private/null.
    G=20;kind=np.repeat([0,1,2],[12,4,4]);pairs=np.array([rng.choice(4,2,replace=False) for _ in range(G)]);perm=rng.permutation(G);kind=kind[perm];pairs=pairs[perm];weights=1/np.arange(1,G+1);weights/=weights.sum()
    def target(x):
        H=features(x.reshape(-1,d),U,V).reshape(*x.shape[:2],len(V));ii=np.arange(G)[:,None];jj=np.arange(x.shape[1])[None,:];p=H[ii,jj,pairs[:,0,None]]*H[ii,jj,pairs[:,1,None]]
        priv=H[:,:,4]*H[:,:,5];return 3*p*(kind==0)[:,None]+3*priv*(kind==1)[:,None]
    A3=make_split(rng,d,G,96,target,.45);B3=make_split(rng,d,G,96,target,.45);C3=make_split(rng,d,G,128,target,.45);T3=make_split(rng,d,G,1024,target,.45);truth=target(T3[0])
    base=lambda x:phi(x,Q);maps={'first_layer':(lambda x:design(base(x)),ridge),'first_layer_kernel':(base,kernel),'all_second_units':(lambda x:design(np.tanh(base(x)@old2[0].T)),ridge),'all_rewritten_units':(lambda x:design(np.tanh(base(x)@new2[0].T)),ridge),'extract_only':(lambda x:design(np.tanh(base(x)@extract2.T)),ridge),'rewrite_shared':(lambda x:design(np.tanh(base(x)@shared2.T)),ridge),'oracle_shared':(lambda x:design(features(x,U,V[:4])),ridge)}
    if case=='unrelated':maps.pop('oracle_shared')
    models={}
    for name,(f,fit) in maps.items():
        if name in ('rewrite_shared','extract_only') and not len(shared2):continue
        models[name]=[fit((A3[0][j],A3[1][j]),(B3[0][j],B3[1][j]),f) for j in range(G)]
    for name in ('rewrite_shared','extract_only','all_second_units','all_rewritten_units'):
        if name in models:models[name+'_adaptive']=[min((models[name][j],models['first_layer_kernel'][j]),key=lambda q:q[1]) for j in range(G)]
    out=[]
    for name,fit in models.items():
        # Independent directional confirmation; all models use the same gate family.
        p=[];test=[]
        for j,(f,e) in enumerate(fit):
            q=f(C3[0][j]);q=q-q.mean();y=C3[1][j]-C3[1][j].mean();den=q@q
            if den<1e-12:p.append(1.)
            else:
                w=q@y/den;res=y-w*q;se=np.sqrt((res@res)/(len(y)-2)/den);p.append(float(student.sf(w/max(se,1e-12),len(y)-2)))
            test.append(f(T3[0][j]))
        acc=np.zeros(G,bool)
        for i,j in enumerate(np.argsort(p)):
            if p[j]>.05/(G-i):break
            acc[j]=True
        pred=np.where(acc[:,None],np.array(test),A3[1].mean(1)[:,None]);risk=np.mean((pred-truth)**2,axis=1);null=np.mean((truth-truth.mean(1)[:,None])**2,axis=1);recovery=(risk<.5*null)&acc
        out.append(dict(**info,method=name,risk=float(weights@risk),test_mse=float(weights@np.mean((pred-T3[1])**2,axis=1)),shared=int(sum(recovery[kind==0])),private=int(sum(recovery[kind==1])),false=int(sum(acc[kind==2]))))
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=31500);p.add_argument('--reps',type=int,default=6);p.add_argument('--case',choices=['shared','unrelated','both'],default='both');p.add_argument('--out',default='recursive.tsv');a=p.parse_args();rows=[]
    for case in ['shared','unrelated'] if a.case=='both' else [a.case]:
        for seed in range(a.seed,a.seed+a.reps):
            rows+=run(seed,case);print(json.dumps(rows[-1]),flush=True)
            with open(a.out,'w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
