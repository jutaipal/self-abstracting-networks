"""Sparse signed epistasis extension of MR001. python experiment.py SEED EPOCHS enriched|natural"""
from base import *
from scipy.stats import norm
import sys
PAIRS=np.array([[0,2],[6,12],[24,36],[1,4],[7,13],[25,37]])
GAMMA=np.array([5.,-5.,6.,0.,0.,0.]); BOOST=np.array([.035,.015,.006]*2)
def gen(r,n,motifs,prob,boost):
    x=r.integers(0,4,(n,L),dtype=np.int16)
    for i in range(n):
        hits=list(np.flatnonzero(r.random(M)<prob))
        for j in np.flatnonzero(r.random(len(PAIRS))<boost):hits.extend(PAIRS[j])
        hits=np.array(list(dict.fromkeys(hits)),dtype=int)
        for j,s in zip(r.permutation(hits),r.permutation(8)):
            a=motifs[j];a=a if r.random()<.5 else 3-a[::-1];p=s*10+int(r.integers(0,4));x[i,p:p+K]=a
    return x

def pairmat(X,pairs):
    return X[:,pairs[:,0]].multiply(X[:,pairs[:,1]]).toarray() if len(pairs) else np.empty((X.shape[0],0))
def design(X,bank,pairs):return np.column_stack([X[:,bank].toarray(),pairmat(X,pairs)])
def fitridge(X,y,bank,pairs):
    F=design(X,bank,pairs);m=min([Ridge(alpha=l).fit(F[:6000],y[:6000]) for l in (.1,1,5,20,80)],key=lambda z:np.mean((z.predict(F[6000:7500])-y[6000:7500])**2))
    return lambda Z:m.predict(design(Z,bank,pairs))
def allpairs(bank):
    u,v=np.triu_indices(len(bank),1);return np.sort(np.column_stack([bank[u],bank[v]]),axis=1)
def discover_pairs(X,y,bank):
    pairs=allpairs(bank);Z=pairmat(X[:4500],pairs);F=np.column_stack([np.ones(4500),X[:4500,bank].toarray()]);Q,_=np.linalg.qr(F);r=y[:4500]-Q@(Q.T@y[:4500]);G=Q.T@Z
    den=np.maximum(np.sum(Z*Z,axis=0)-np.sum(G*G,axis=0),1e-9);score=np.abs(Z.T@r)/np.sqrt(den);score[Z.sum(0)<5]=-np.inf;ix=np.argsort(-score)[:16];cand=pairs[ix[np.isfinite(score[ix])]]
    # Independent split conditional tests, exact under complete correctly specified model and known noise.
    D=np.column_stack([np.ones(1500),design(X[4500:6000],bank,cand)]);b=np.linalg.lstsq(D,y[4500:6000],rcond=None)[0];cov=np.linalg.pinv(D.T@D);se=2*np.sqrt(np.maximum(np.diag(cov),0));P=cov@(D.T@D)
    selected=[]
    for j,p in enumerate(cand):
        k=1+len(bank)+j
        if P[k,k]>1-1e-7 and abs(b[k])>norm.isf(.05/(2*len(cand)))*se[k]:selected.append(p)
    return np.array(selected,dtype=int).reshape(-1,2),cand

def rescue(X,y,bb):
    D=X[:4500];yy=y[:4500];r=yy-Ridge(alpha=1).fit(D[:,bb].toarray(),yy).predict(D[:,bb].toarray());score=np.zeros(V)
    # Search for new words in the context of already learned anchors.
    for k in bb:
        ix=D[:,k].nonzero()[0]
        if len(ix)<12:continue
        Z=D[ix];c=np.asarray(Z.sum(0)).ravel();z=r[ix]-r[ix].mean();s=np.abs(Z.T@z)/np.sqrt(np.maximum(c*(1-c/len(ix)),1));s[c<5]=0;score=np.maximum(score,s)
    score[bb]=-1
    return np.r_[bb,np.argsort(-score)[:16]]

def run(seed,epochs,mode):
    r=np.random.default_rng(seed);ids=r.choice(np.unique(canon(np.arange(V))),M,replace=False);motifs=(ids[:,None]//POW)%4
    beta=r.choice([-1.,1.],M)*r.uniform(2,4,M);beta[5::6]=0;prob=.5*np.arange(1,M+1)**(-1.25);boost=BOOST if mode=='enriched' else np.zeros(6)
    x=gen(r,9500,motifs,prob,boost);X=matrix(x);truepairs=np.sort(ids[PAIRS],axis=1);active=set(map(tuple,truepairs[:3]));truth=X[:,ids]@beta+pairmat(X,truepairs)@GAMMA;y=truth+r.normal(0,2,len(x))
    support=pairmat(X[:6000],truepairs).sum(0).astype(int);print('support',support,flush=True)
    a=gen(r,M*64,motifs,prob,boost);b=a.copy()
    for i in range(len(a)):
        j=i//64;p=int(r.integers(0,L-K+1));m=motifs[j];b[i,p:p+K]=m if r.random()<.5 else 3-m[::-1]
    A,B=matrix(a),matrix(b);aa=A[:,ids].toarray();diff=B[:,ids].toarray()-aa
    q=gen(r,len(PAIRS)*128,motifs,prob,boost);q10=q.copy();q01=q.copy();q11=q.copy()
    for i in range(len(q)):
        u,v=PAIRS[i//128];s,t=r.choice(np.arange(8)*10,2,replace=False);w,z=motifs[u],motifs[v]
        if r.random()<.5:w=3-w[::-1]
        if r.random()<.5:z=3-z[::-1]
        q10[i,s:s+K]=q11[i,s:s+K]=w;q01[i,t:t+K]=q11[i,t:t+K]=z
    qs=[q,q10,q01,q11];Q=[matrix(z) for z in qs];qa=[z[:,ids].toarray() for z in Q]
    rows=[];summaries=[];trace={};empty=np.empty((0,2),int)
    def record(name,fn,bank0=None,pairs=None):
        p=fn(X[7500:],x[7500:]);sd=fn(B,b)-fn(A,a);qd=[fn(z,w) for z,w in zip(Q,qs)];ep=qd[3]-qd[1]-qd[2]+qd[0];sr=[];er=[]
        for j in range(M):
            ix=np.arange(j*64,(j+1)*64);cl=(diff[ix,j]==1)&(np.count_nonzero(diff[ix],axis=1)==1)
            for u,v in PAIRS[:3]:
                if j==u:cl &= aa[ix,v]==0
                if j==v:cl &= aa[ix,u]==0
            cv=sd[ix][cl];effect=float(cv.mean()) if len(cv) else np.nan
            sr.append(dict(seed=seed,mode=mode,method=name,kind='single',rank=j+1,partner=0,true=float(beta[j]),pred=effect,recovery=effect/beta[j] if beta[j] else np.nan,clean_n=len(cv),support=int(X[:6000,ids[j]].sum()),selected=int(ids[j] in bank0) if bank0 is not None else None))
        for j,(u,v) in enumerate(PAIRS):
            ix=np.arange(j*128,(j+1)*128);cl=np.ones(len(ix),bool);other=np.setdiff1d(np.arange(M),[u,v]);
            for k,(s,t) in enumerate([(0,0),(1,0),(0,1),(1,1)]):cl &= (qa[k][ix,u]==s)&(qa[k][ix,v]==t)&np.all(qa[k][ix][:,other]==qa[0][ix][:,other],axis=1)
            cv=ep[ix][cl];effect=float(cv.mean()) if len(cv) else np.nan
            er.append(dict(seed=seed,mode=mode,method=name,kind='pair',rank=u+1,partner=v+1,true=float(GAMMA[j]),pred=effect,recovery=effect/GAMMA[j] if GAMMA[j] else np.nan,clean_n=len(cv),support=int(support[j]),selected=int(tuple(truepairs[j]) in set(map(tuple,pairs))) if pairs is not None else None))
        rows.extend(sr+er);summary=dict(seed=seed,mode=mode,method=name,risk=float(np.mean((p-truth[7500:])**2)),iid_mse=float(np.mean((p-y[7500:])**2)),singles=sum(.5<=z['recovery']<=1.5 for z in sr),pairs=sum(.5<=z['recovery']<=1.5 for z in er),pair_ratio=float(np.mean([z['recovery'] for z in er[:3]])),null_pair_rms=float(np.sqrt(np.mean([z['pred']**2 for z in er[3:]]))),pair_identity_tp=len(set(map(tuple,pairs))&active) if pairs is not None else None,pair_identity_fp=len(set(map(tuple,pairs))-active) if pairs is not None else None)
        summaries.append(summary);print(summary,flush=True);prefix=Path(__file__).parent/f'{mode}_{seed}'
        for suffix,rr in [('rows',rows),('summary',summaries)]:
            with open(str(prefix)+'_'+suffix+'.tsv','w') as f:w=csv.DictWriter(f,fieldnames=rr[0].keys(),delimiter='\t');w.writeheader();w.writerows(rr)
        Path(str(prefix)+'_trace.json').write_text(json.dumps(trace))
    for name,bb in [('onepass',bank(X,y,64,False)),('recursive',bank(X,y,64,True))]:
        fit0=fitridge(X,y,bb,empty);record(name+'_additive',lambda Z,z:fit0(Z),bb,empty)
        pairs,cand=discover_pairs(X,y,bb);trace[name]={'bank':bb.tolist(),'proposed_pairs':cand.tolist(),'accepted_pairs':pairs.tolist()};fit0=fitridge(X,y,bb,pairs);record(name+'_sparse_pairs',lambda Z,z:fit0(Z),bb,pairs)
        pairs=allpairs(bb);fit0=fitridge(X,y,bb,pairs);record(name+'_all_pairs_ridge',lambda Z,z:fit0(Z),bb,None)
    for name,bb in [('wide_recursive80',bank(X,y,80,True)),('conditional_rescue80',rescue(X,y,bank(X,y,64,True)))]:
        pairs,cand=discover_pairs(X,y,bb);trace[name]={'bank':bb.tolist(),'proposed_pairs':cand.tolist(),'accepted_pairs':pairs.tolist()};fit0=fitridge(X,y,bb,pairs);record(name,lambda Z,z:fit0(Z),bb,pairs)
    fit0=fitridge(X,y,ids,truepairs[:3]);record('oracle',lambda Z,z:fit0(Z),ids,truepairs[:3])
    if epochs:
        xt,xv=tensor(x[:6000]),tensor(x[6000:7500]);torch.manual_seed(seed);m,epoch,tr=fit(MiniAG(),xt,y[:6000],xv,y[6000:7500],seed,epochs);trace['mini_ag']={'epoch':epoch,'validation':tr};record('mini_ag',lambda Z,z:predict(m,tensor(z)))
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'enriched')
