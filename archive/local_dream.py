"""Local stochastic pathway substitution in a nonlinear directed acyclic graph.
Only NumPy required. All proposals use synthetic Gaussian activity and a frozen
copy of the original circuit. No original dataset or abstraction labels.
"""
import argparse
import numpy as np
D,H,O=8,32,4
N=D+H+O

def initial(seed):
    rng=np.random.default_rng(seed); w=np.zeros((N,N)); shared=rng.normal(0,.55,(2,D)); mix=rng.normal(0,.8,(4,2))
    for j in range(8): w[D+j,:D]=shared[j%2]
    for j in range(4):
        w[D+12+j,D+2*j:D+2*j+2]=mix[j]
        w[D+H+j,D+12+j]=1
    return w

def forward(w,x):
    a=np.zeros((len(x),N)); a[:,:D]=x
    for j in range(D,N):
        z=a[:,:j]@w[j,:j]
        a[:,j]=np.tanh(z) if j<D+H else z
    return a

def clean(w):
    w=w.copy(); live=np.zeros(N,bool); live[-O:]=True
    for j in range(N-1,D-1,-1):
        if live[j]: live[:j]|=w[j,:j]!=0
        else: w[j]=0
    return w

def measures(w):
    w=clean(w); e=int(np.count_nonzero(w)); active=int(np.any(w[D:D+H]!=0,axis=1).sum()); dep=np.zeros(N,int)
    for j in range(D,N):
        p=np.flatnonzero(w[j]); dep[j]=1+dep[p].max() if len(p) else 0
    # Optional reuse reward: count outgoing connections beyond the first from hidden nodes.
    reuse=int(np.maximum(0,np.count_nonzero(w[:,D:D+H],axis=0)-1).sum())
    return e,active,int(dep[-O:].max()),reuse

def run(seed,steps,lam,bias,plastic):
    rng=np.random.default_rng(seed+1000); old=initial(seed); w=old.copy()
    x=rng.normal(size=(384,D)); ref=forward(old,x)[:,-O:]
    def score(w,a):
        e,h,_,reuse=measures(w)
        return np.mean((a[:,-O:]-ref)**2)+lam*(e+h-bias*reuse)
    a=forward(w,x); cost=score(w,a); accepted=0
    for i in range(steps):
        # Refresh dream batch periodically. Never consult the independent tests.
        if i%100==0:
            x=rng.normal(size=(384,D)); ref=forward(old,x)[:,-O:]; a=forward(w,x); cost=score(w,a)
        edges=np.argwhere(w!=0); j,s=edges[rng.integers(len(edges))]; candidate=w.copy(); candidate[j,s]=0
        if plastic and rng.random()<.85:
            # Generic local source substitution. Select from any earlier neuron
            # with nonzero activity, not from known latent feature groups.
            choices=np.flatnonzero(np.mean(a[:,:min(j,D+H)]**2,axis=0)>1e-10); choices=choices[choices!=s]
            if len(choices):
                q=rng.choice(choices); v=a[:,q]; u=a[:,s]
                coefficient=(v@u)/(v@v+1e-12)
                candidate[j,q]+=w[j,s]*coefficient
        candidate=clean(candidate); ca=forward(candidate,x); cc=score(candidate,ca)
        # Equivalent paths may exchange at equal cost, allowing eventual pruning.
        if cc<=cost+1e-12:
            w,a,cost=candidate,ca,cc; accepted+=1
    test=rng.normal(size=(8192,D)); ood=rng.normal(0,2,(8192,D)); e,h,depth,reuse=measures(w)
    rmse=lambda x: np.sqrt(np.mean((forward(w,x)[:,-O:]-forward(old,x)[:,-O:])**2))
    return e,h,int(np.count_nonzero((w!=0)&(old==0))),depth,reuse,rmse(test),rmse(ood),accepted

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=2500); p.add_argument('--seeds',type=int,default=3); p.add_argument('--lambda-cost',type=float,default=.0001); p.add_argument('--reuse-bias',type=float,default=.5); a=p.parse_args()
    print('seed\tmode\tedges\thidden\tnew_edges\tdepth\treuse\tRMSE\tOOD_RMSE\taccepted',flush=True)
    for s in range(a.seeds):
        for mode,plastic,bias in [('prune',False,0),('plastic',True,0),('biased',True,a.reuse_bias)]:
            print(s,mode,*run(s,a.steps,a.lambda_cost,bias,plastic),sep='\t',flush=True)
