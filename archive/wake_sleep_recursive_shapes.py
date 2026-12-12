"""Wake/sleep spline sharing. Run: python wake_sleep_recursive_shapes.py --seeds 4 --steps 100
Groups of learned ridge functions are recursively merged, with independent
splines and ReLUs left as residuals. All costs include direction parameters,
shared shape coefficients and per-member amplitudes. Sleep uses teacher replay.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np, torch, pandas as pd, argparse, time
from wake_sleep_learned_shapes import init, wake, sleep, pred, basis, K,H, truth as oldtruth
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge

def count(s,groups):
    units,b=s
    return 1+sum(len(u) for u,t,c in units)+sum(1 for u,t,c in units if t!=2)+sum(H+(len(g)-1 if len(g)>1 else 0) for g in groups)

def singles(s):return [(i,) for i,(_,t,c) in enumerate(s[0]) if t==2]

def factor(C):
    U,D,V=np.linalg.svd(C,full_matrices=False)
    q=V[0]; a=U[:,0]*D[0]
    return q,a

def tied_wake(s,groups,x,y,steps):
    if not any(len(g)>1 for g in groups):return wake(s,x,y,steps)
    units,b=s; n=len(units); d=x.shape[1]
    U=torch.nn.Parameter(torch.tensor(np.stack([u for u,t,c in units]),dtype=torch.float32)); B=torch.nn.Parameter(torch.tensor(b,dtype=torch.float32))
    coeff=[]; amp=np.ones(n); ix=np.zeros(n,int); T=torch.tensor([t for u,t,c in units]);kn=torch.tensor(K,dtype=torch.float32)
    for i,(_,t,c) in enumerate(units):
        if t!=2:ix[i]=len(coeff);coeff.append(np.pad(c,(0,H-len(c))))
    for g in groups:
        C=np.stack([units[i][2] for i in g]);q,a=factor(C) if len(g)>1 else (C[0],np.ones(1));ix[list(g)]=len(coeff);amp[list(g)]=a;coeff.append(q)
    P=torch.nn.Parameter(torch.tensor(np.stack(coeff),dtype=torch.float32)); A=torch.nn.Parameter(torch.tensor(amp,dtype=torch.float32)); ix=torch.tensor(ix);mask=torch.tensor([any(i in g and len(g)>1 for g in groups) for i in range(n)])
    X=torch.tensor(x,dtype=torch.float32);Y=torch.tensor(y,dtype=torch.float32);opt=torch.optim.Adam([U,B,P,A],lr=.012)
    for _ in range(steps):
        opt.zero_grad();C=P[ix]*torch.where(mask,A,1.)[:,None];z=X@U[:,:-1].T+U[:,-1];a=z*C[:,0]+(torch.relu(z[:,:,None]-kn)*C[None,:,1:]).sum(-1);a=torch.where(T==0,z.relu()*C[:,0],torch.where(T==1,z.square()*C[:,0],a));loss=(a.sum(1)+B-Y).square().mean();loss.backward();opt.step()
    C=(P[ix]*torch.where(mask,A,1.)[:,None]).detach().numpy();return ([(u.astype(float),t,c[:len(old)].astype(float)) for u,(_,t,old),c in zip(U.detach().numpy(),units,C)],float(B.detach()))

def share(s,R,lam,mode='recursive',rng=None):
    """Group lattice traversal: merge entire groups, refit all units to replay.
    Rank-one groups allow scalar amplitudes with independently retained shapes.
    Every merge is evaluated against same original teacher, not accumulated target.
    """
    units,b=s; groups=singles(s); y=pred(s,R); n=len(units); d=R.shape[1]
    if len(groups)<2:return s,groups,0,0.
    A=[basis(R,u,t) for u,t,c in units]; C=[c.copy() for u,t,c in units]; other=[i for i,(_,t,c) in enumerate(units) if t!=2]
    def ls(B):
        B=np.column_stack(B);m=B.mean(0);Z=B-m;yc=y-y.mean();G=Z.T@Z;h=Z.T@yc
        c=np.linalg.solve(G+1e-5*np.eye(len(h)),h);return c,y.mean()-m@c
    def fit(groups,C,iterations=3):
        C=[a.copy() for a in C];qs={};amps={}
        for g in groups:
            if len(g)>1:qs[g],amps[g]=factor(np.stack([C[i] for i in g]))
        for _ in range(iterations):
            # optimise all member amplitudes and independent residual shapes jointly
            cols=[A[i] for i in other];
            for g in groups:
                cols.extend([A[i]@qs[g] for i in g] if len(g)>1 else [A[g[0]]])
            v,b=ls(cols);p=0
            for i in other:C[i]=v[p:p+1];p+=1
            for g in groups:
                if len(g)==1:C[g[0]]=v[p:p+H];p+=H
                else:amps[g]=v[p:p+len(g)];p+=len(g)
            # joint update of common shapes and independent residuals
            cols=[A[i] for i in other]
            for g in groups:cols.append(A[g[0]] if len(g)==1 else sum(a*A[i] for i,a in zip(g,amps[g])))
            v,b=ls(cols);p=0
            for i in other:C[i]=v[p:p+1];p+=1
            for g in groups:
                q=v[p:p+H];p+=H
                if len(g)==1:C[g[0]]=q
                else:
                    norm=max(np.linalg.norm(q),1e-12);qs[g]=q/norm;amps[g]*=norm
                    for i,a in zip(g,amps[g]):C[i]=qs[g]*a
        out=([(u,t,c) for (u,t,_),c in zip(units,C)],b);err=np.mean((pred(out,R)-y)**2);return out,err,C
    def score(s,g,err):return err+lam*count(s,g)/(d+2)
    best=s;err=0.;val=score(best,groups,err);merges=0
    while len(groups)>1:
        pairs=[(i,j) for i in range(len(groups)) for j in range(i+1,len(groups))]
        if mode=='pair_only':pairs=[(i,j) for i,j in pairs if len(groups[i])==len(groups[j])==1]
        if mode=='random':rng.shuffle(pairs);pairs=pairs[:max(1,len(groups)//2)]
        candidate=None
        for i,j in pairs:
            g=[a for k,a in enumerate(groups) if k not in (i,j)]+[tuple(sorted(groups[i]+groups[j]))]
            out,e,c=fit(g,C);v=score(out,g,e)
            if v<val-1e-8 and (candidate is None or v<candidate[0]):candidate=v,out,g,e,c
        if candidate is None:break
        val,best,groups,err,C=candidate;merges+=1
    return best,groups,merges,err

def truth(x,kind):
    if kind=='different':return oldtruth(x,'smooth')
    # four general ridge computations, two shape families, plus rare local exceptions
    z=x[:,[0,2,4,6]]+.55*x[:,[1,3,5,7]];z/=np.sqrt(1+.55**2)
    f=lambda a: np.sin(1.7*a)+.3*np.tanh(2*a)
    h=lambda a: np.exp(-1.3*(a-.4)**2)
    g=1.6*f(z[:,0])-1.2*f(z[:,1])+1.4*h(z[:,2])-.9*h(z[:,3]);r=x[:,0]-.7*x[:,7]-2.;q=x[:,3]+.5*x[:,4]-1.8
    return g+2.4*np.maximum(r,0)-2.5*np.maximum(q,0),(r>0)|(q>0)

def run(seeds,steps):
    rows=[];trace=[]
    for ds,noise in [('shared',.3),('shared',1.),('different',.3),('diabetes',0.)]:
        for seed in range(seeds):
            rng=np.random.default_rng(seed+300)
            if ds=='diabetes':
                data=load_diabetes();x,xt,y,yt=train_test_split(data.data,data.target,test_size=.3,random_state=seed);rare=None
            else:
                x=rng.normal(size=(300,8));xt=rng.normal(size=(4000,8));y,_=truth(x,ds);y+=rng.normal(0,noise,len(y));yt,rare=truth(xt,ds)
            xm=x.mean(0);xs=x.std(0);x=(x-xm)/xs;xt=(xt-xm)/xs;ym=y.mean();ys=y.std();y=(y-ym)/ys;yt=(yt-ym)/ys;d=x.shape[1];cov=np.cov(x.T)+1e-5*np.eye(d);R=[rng.multivariate_normal(np.zeros(d),cov,512) for _ in range(4)]
            def rec(name,s,g,lam):
                e=(pred(s,xt)-yt)*ys;rows.append((ds,noise,seed,name,lam,len(s[0]),len(g),sum(len(a)>1 for a in g),max(map(len,g),default=0),count(s,g),np.sqrt(np.mean(e*e)),np.sqrt(np.mean(e[rare]**2)) if rare is not None else np.nan))
            start=(init(d,24,np.random.default_rng(seed)),0.);rec('relu24',wake(start,x,y,4*steps),[],0)
            direct=wake((init(d,8,np.random.default_rng(seed),2),0.),x,y,4*steps);rec('direct_spline8',direct,singles(direct),0)
            for lam in [.004,.012]:
                for name in ['independent','post_share','pair_only','recursive','random']:
                    s=start;g=[];rr=np.random.default_rng(seed+222)
                    for i in range(4):
                        if i:s=(s[0]+init(d,min(6,max(0,24-len(s[0]))),rr),s[1])
                        s=tied_wake(s,g,x,y,steps);s,info=sleep(s,R[i],lam,'learned_shape',rr);g=singles(s);old=count(s,g)
                        m=0;e=0.
                        if name not in ['independent','post_share'] or (name=='post_share' and i==3):s,g,m,e=share(s,R[i],lam, 'recursive' if name=='post_share' else name,np.random.default_rng(seed*10+i))
                        trace.append((ds,noise,seed,name,lam,i,old,count(s,g),m,max(map(len,g),default=0),e))
                    rec(name,s,g,lam)
            er=(Ridge(alpha=1).fit(x,y).predict(xt)-yt)*ys;rows.append((ds,noise,seed,'ridge',0,0,0,0,0,d+1,np.sqrt(np.mean(er*er)),np.sqrt(np.mean(er[rare]**2)) if rare is not None else np.nan))
            pd.DataFrame(rows,columns='dataset noise seed method lambda units shapes shared_groups largest_group parameters rmse rare_rmse'.split()).to_csv('/mnt/data/wake_sleep_recursive_shapes.tsv',sep='\t',index=False)
            pd.DataFrame(trace,columns='dataset noise seed method lambda cycle before_parameters after_parameters merges largest_group replay_mse'.split()).to_csv('/mnt/data/wake_sleep_recursive_shapes_trace.tsv',sep='\t',index=False)
            print(ds,noise,seed,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=3);p.add_argument('--steps',type=int,default=100);a=p.parse_args();run(a.seeds,a.steps)
