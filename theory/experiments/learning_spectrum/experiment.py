"""Known quadratic family, unknown shared directions; post-hoc vs mid-course rewriting."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import numpy as np
import csv
from pathlib import Path
from scipy.optimize import minimize
D=12; K=8; J=16; N=6000; STEPS=150
I,L=np.triu_indices(D); SCALE=np.where(I==L,1.,np.sqrt(2.)); P=len(I)

def phi(x):
    z=x[:,I]*x[:,L]; z[:,I==L]-=1; return z*SCALE

def atoms(W): return W[:,I]*W[:,L]*SCALE

def matrix(v):
    a=np.zeros((D,D)); a[I,L]=v/SCALE; a[L,I]=v/SCALE; return a

def sample(rng,p,T,sigma):
    counts=rng.multinomial(N,p); data=[]
    for j,n in enumerate(counts):
        x=phi(rng.normal(size=(n,D))); y=x@T[j]+rng.normal(0,sigma[j],n)
        data.append((x.T@x,x.T@y,y@y,n))
    return data

def heads(data,W):
    F=atoms(W); return np.stack([np.linalg.solve(F@G@F.T+.3*np.eye(len(W)),F@h) for G,h,_,_ in data])

def err(data,W,H):
    F=atoms(W); return np.array([s-2*h@v+v@G@v for (G,h,s,n),v in zip(data,H@F)])

def train(A,W,H,weight,steps):
    def loss(par):
        w=par[:K*D].reshape(K,D); h=par[K*D:].reshape(J,K); F=atoms(w); v=h@F
        r=np.stack([G@vv-hh for (G,hh,_,_),vv in zip(A,v)])*weight[:,None]
        f=.5*np.dot(weight,err(A,w,h)); g=h.T@r; gw=np.stack([2*matrix(gg)@ww for gg,ww in zip(g,w)])
        return f+1e-5*(np.sum(w*w)+np.sum(h*h)),np.r_[gw.ravel(),(r@F.T).ravel()]+2e-5*par
    sol=minimize(loss,np.r_[W.ravel(),H.ravel()],jac=True,method='L-BFGS-B',options={'maxiter':steps,'ftol':1e-12,'gtol':1e-8})
    w=sol.x[:K*D].reshape(K,D); w=w/np.maximum(np.linalg.norm(w,axis=1,keepdims=True),1e-12)
    return w,heads(A,w),sol.nfev

def directions(A,W=None,H=None):
    out=[]
    for j,(G,h,_,_) in enumerate(A):
        if W is not None: h=h-G@(H[j]@atoms(W))
        b=np.linalg.solve(G+5*np.eye(P),h); v,U=np.linalg.eigh(matrix(b)); out.extend(U[:,np.argsort(abs(v))[-3:]].T)
    return np.array(out)

def model_directions(W,H):
    out=list(W)
    for v in H@atoms(W):
        e,U=np.linalg.eigh(matrix(v)); out.extend(U[:,np.argsort(abs(e))[-3:]].T)
    return np.array(out)

def select(A,B,candidates,sigma):
    # Greedy conditional joint head fitting, validation scores across contexts.
    # Balanced, noise-normalized criterion; B is selection, not confirmation.
    C=np.asarray(candidates); F=atoms(C); G=np.stack([g for g,_,_,_ in A]); h=np.stack([h for _,h,_,_ in A]); GB=np.stack([g for g,_,_,_ in B]); hb=np.stack([h for _,h,_,_ in B]); n=np.array([n for _,_,_,n in B]); wt=1/(np.maximum(n,1)*sigma**2)
    GA=np.einsum('ip,jpq,kq->jik',F,G,F,optimize=True); HA=h@F.T
    GV=np.einsum('ip,jpq,kq->jik',F,GB,F,optimize=True); HV=hb@F.T
    chosen=[]
    for _ in range(K):
        ix=np.array([chosen+[i] for i in range(len(C)) if i not in chosen]); a=GA[:,ix[:,:,None],ix[:,None,:]]+.3*np.eye(ix.shape[1]); b=HA[:,ix]; beta=np.linalg.solve(a,b[...,None])[...,0]
        score=np.sum(wt[:,None]*(np.einsum('jci,jcik,jck->jc',beta,GV[:,ix[:,:,None],ix[:,None,:]],beta)-2*np.sum(beta*HV[:,ix],axis=-1)),axis=0)
        chosen.append(int(ix[np.argmin(score),-1]))
    return C[chosen]

def trial(seed,alpha,hetero):
    rng=np.random.default_rng(seed); p=np.arange(1,J+1,dtype=float)**(-alpha);p/=p.sum(); U=np.linalg.qr(rng.normal(size=(D,K)))[0].T
    H=np.zeros((J,K));
    for j in range(J):
        H[j,j%K]=rng.choice([-1.,1.])*1.5; H[j,(j+1)%K]=rng.choice([-1.,1.])*.7
    T=H@atoms(U); sigma=np.ones(J)*.7
    if hetero: sigma[:4]=[5,3.5,2.5,1.8]
    A,B,C=[sample(rng,p,T,sigma) for _ in range(3)]; AB=[tuple(a+b for a,b in zip(x,y)) for x,y in zip(A,B)]
    W=rng.normal(size=(K,D));W/=np.linalg.norm(W,axis=1,keepdims=True); h=heads(A,W); wt=np.ones(J)/N; balanced=1/(np.array([n for _,_,_,n in A])*sigma**2*J)
    mid,hm,e=train(A,W,h,wt,STEPS); end,he,e2=train(A,mid,hm,wt,STEPS)
    more,hmore,e3=train(A,end,he,wt,STEPS)
    bw,bh,eb=train(A,W,h,balanced,2*STEPS)
    sw,hs,es=train(A,mid,hm,balanced,STEPS); pw,hp,ep=train(A,end,he,balanced,STEPS)
    data=directions(A); ff=select(A,B,data,sigma); fft,hft,ef=train(A,ff,heads(A,ff),balanced,2*STEPS)
    fhalf,hfh,efh=train(A,ff,heads(A,ff),balanced,STEPS)
    hybrid=select(A,B,np.vstack([model_directions(mid,hm),directions(A,mid,hm),data]),sigma); hy,hh,eh=train(A,hybrid,heads(A,hybrid),balanced,STEPS)
    post=select(A,B,model_directions(end,he),sigma); residual=select(A,B,np.vstack([model_directions(end,he),directions(A,end,he),data]),sigma); rr,hr,er=train(A,residual,heads(A,residual),balanced,STEPS)
    models={'holistic':(end,e+e2),'continue':(more,e+e2+e3),'balanced_holistic':(bw,eb),'switch_balanced':(sw,e+es),'post_balanced':(pw,e+e2+ep),'features_first':(ff,0),'features_first_joint':(fft,ef),'features_first_half':(fhalf,efh),'mid_rewrite':(hy,e+eh),'post_model_only':(post,e+e2),'post_residual':(residual,e+e2),'post_residual_joint':(rr,e+e2+er),'oracle':(U,0)}
    rows=[]
    for name,(w,ev) in models.items():
        coeff=heads(AB,w); pred=coeff@atoms(w); risk=2*np.sum((pred-T)**2,axis=1); align=np.max((U@w.T)**2,axis=1); test=err(C,w,coeff).sum()/N
        rows.append(dict(seed=seed,alpha=alpha,hetero=int(hetero),method=name,risk=p@risk,tail=risk[8:].mean(),test_mse=test,recovered=int(np.sum(align>.8)),rare_recovered=int(np.sum(align[4:]>.8)),evals=ev))
    return rows

if __name__=='__main__':
    rows=[]
    for alpha,hetero in [(1.3,True),(1.3,False),(0.,True)]:
        for seed in range(72100,72108):
            rows+=trial(seed,alpha,hetero)
            print(alpha,hetero,seed,flush=True)
    root=Path(__file__).parent
    with (root/'runs.tsv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter='\t');w.writeheader();w.writerows(rows)
    print('alpha hetero method risk tail test recovered rare_recovered evals')
    for alpha,hetero in [(1.3,1),(1.3,0),(0.,1)]:
        for method in dict.fromkeys(r['method'] for r in rows):
            g=[r for r in rows if (r['alpha'],r['hetero'],r['method'])==(alpha,hetero,method)]
            print(alpha,hetero,method,*[round(np.mean([r[k] for r in g]),5) for k in ('risk','tail','test_mse','recovered','rare_recovered','evals')])
