"""SIFT training. Only the development prefix is passed to fit()."""
import zlib
import numpy as np
from san.visionary.semantic_composer import SemanticComposer
from inputs import dump

WIDTH=12
STEPS=2
KEEP=4


def parameter_bytes(m):
    return len(zlib.compress(dump(m),9))


def encode(v):
    return zlib.compress(np.asarray(v,dtype='<i8').tobytes(),9)


def series(row):
    x=np.array(row['values'],dtype=np.float64)
    ok=np.ones(len(x),dtype=bool)
    ok[row['missing']]=False
    return x,ok


def inputs(x,idx,h,lags):
    o=idx-h
    return x[o[:,None]-np.array(lags)]-x[o,None]


def design(A,pairs):
    return np.column_stack([A]+[A[:,i]*A[:,j] for i,j in pairs])


def predict(m,x,idx,h):
    origin=x[idx-h]
    if not m['lags']:
        return origin.copy()
    A=inputs(x,idx,h,m['lags'])
    out=origin+m['intercept']
    for b,v in zip(m['coef'],design(A,m['pairs']).T,strict=True):
        out=out+b*v
    return np.rint(np.clip(out,-2**48,2**48))


def fit_eq(X,y,lags,pairs=(),alpha=.002):
    D=design(X,pairs)
    mu=D.mean(0)
    scale=D.std(0).clip(1e-9)
    Z=(D-mu)/scale
    beta=np.linalg.solve(Z.T@Z+np.eye(Z.shape[1])*alpha*len(Z),Z.T@(y-y.mean()))/scale
    return dict(lags=list(map(int,lags)),pairs=list(pairs),coef=beta.tolist(),
                intercept=float(y.mean()-mu@beta))


def proposal(X,y,base,seed):
    # The real SC -> H-ASA injector is a proposal mechanism. It never sees
    # confirmation or future observations. Its internal audit isn't a p-value here.
    std=X.std(0).clip(1e-8)
    sig=max(float(y.std()),1.e-9)
    obj=SemanticComposer().compose_numeric((X-X.mean(0))/std,y/sig,
        base_pred=base/sig,seed=seed,max_common_terms=6,max_context_gates=6,
        max_dormant_recoveries=1)
    terms=[(kind,tuple(map(int,ii))) for kind,ii in obj.stabilizer_.term_specs_]
    accepted=bool(obj.base_injection_accepted_)
    pairs=[ij for kind,ij in terms if kind in ('pair_prod','gate')] if accepted else []
    return pairs,dict(accepted=accepted,terms=terms,
        audit_mse=[float(obj.report_.audit_mse_base),float(obj.report_.audit_mse_injected)])


def screen(X,y,k):
    A=X-X.mean(0)
    A=A/np.linalg.norm(A,axis=0).clip(1e-8)
    r=y-y.mean()
    result=[]
    for _ in range(k):
        scores=np.abs(A.T@r)
        scores[result]=-1
        result.append(int(np.argmax(scores)))
        D=A[:,result]
        r=y-y.mean()-D@np.linalg.lstsq(D,y-y.mean(),rcond=None)[0]
    return [i+1 for i in result]


def split(row,h):
    x,ok=series(row)
    cut=int(.72*len(x))
    depth=min(380,cut//3)
    idx=np.arange(depth+h,cut)
    valid=np.arange(cut+h,len(x))
    return x,idx[ok[idx]&ok[idx-h]],valid[ok[valid]&ok[valid-h]],depth


def local_bank(row,h):
    x,i,_,depth=split(row,h)
    return screen(inputs(x,i,h,range(1,depth+1)),x[i]-x[i-h],WIDTH+6)


def unique(lags,depth):
    return list(dict.fromkeys(int(l) for l in lags if 0<l<=depth))


def fit(row,h,seed,local,bank,hint,rotate=False):
    x,i,v,depth=split(row,h)
    target=x[i]-x[i-h]
    vy=x[v]-x[v-h]
    if rotate:
        # Matched negative control, independent cyclic shifts inside each split.
        target=np.roll(target,len(i)//3)
        vy=np.roll(vy,len(v)//2)
        local=screen(inputs(x,i,h,range(1,depth+1)),target,WIDTH+6)
    shortlist=unique(hint[:3]+bank[:3]+local,depth)[:WIDTH]
    assert len(shortlist)==WIDTH
    X=inputs(x,i,h,shortlist)
    models={'persistence':dict(lags=[],pairs=[],coef=[],intercept=0.)}
    lags=list(range(1,min(24,depth)+1))
    models['ridge']=fit_eq(inputs(x,i,h,lags),target,lags,alpha=.03)
    events=[]
    def add(name,ports,pairs=()):
        models[name]=fit_eq(X[:,ports],target,[shortlist[p] for p in ports],pairs)
    # The two arms can spend the same number of model and injector evaluations.
    # Shortlist slots, not extra trials, pay for prior hypotheses and memory.
    solo=unique(hint[:3]+local,depth)[:WIDTH]
    for width in [1,2,4,8,WIDTH]:
        add('linear'+str(width),list(range(width)))
        models['solo'+str(width)]=fit_eq(inputs(x,i,h,solo[:width]),target,solo[:width])
    def score(m):
        r=vy-(predict(m,x,v,h)-x[v-h])
        return float(np.mean(r*r)),len(encode(r))+parameter_bytes(m)
    def choose(names):
        # Training data propose. Confirmation chooses using error and a parameter penalty.
        def key(n):
            mse,cost=score(models[n])
            return (np.log(max(mse,1e-8))*len(v)+2*len(models[n]['coef']),cost,n)
        return min(names,key=key)
    linear=choose([k for k in models if k.startswith('linear')]+['persistence'])
    no_mem=choose([k for k in models if k.startswith('solo')]+['persistence'])
    base='linear2'
    for s in range(STEPS):
        train_pred=predict(models[base],x,i,h)-x[i-h]
        pairs,ev=proposal(X,target,train_pred,seed+s)
        ports=list(range(KEEP))
        for pair in pairs[:2]:
            ports=list(dict.fromkeys(ports+list(pair)))
        # SC gates nominate operands. Refit bilinear products, not SC coefficients.
        pair_ix=[(ports.index(a),ports.index(b)) for a,b in pairs[:2]]
        name='compose'+str(s)
        add(name,ports,pair_ix)
        ev.update(stage=s,previous=base,proposed=name,validation=score(models[name]),
                  installed=bool(pair_ix and score(models[name])[0]<score(models[base])[0]))
        if ev['installed']:
            base=name
        events.append(ev)
    chosen=choose([linear]+[e['proposed'] for e in events if e['installed']])
    ref=choose(['persistence','ridge'])
    names=dict(sift=chosen,linear=linear,solo=no_mem,reference=ref,ridge='ridge',persistence='persistence')
    return dict(idx=[int(i.min()),int(i.max()),len(i),int(v.min()),int(v.max()),len(v)],
                seed=seed,shortlist=shortlist,bank=bank[:3],hints=hint[:3],
                names=names,events=events,models=models,
                validation={k:score(m) for k,m in models.items()})


def exercise():
    rng=np.random.default_rng(10291)
    X=rng.standard_normal((1024,WIDTH))
    y=X[:,0]*X[:,3]+X[:,1]*.2+rng.normal(size=len(X))*.01
    pairs,ok=proposal(X,y,.2*X[:,1],10291)
    _,null=proposal(X,rng.permutation(y),np.zeros_like(y),10291)
    if not any(set(v)=={0,3} for v in pairs) or null['accepted']:
        raise AssertionError((ok,null))
    return dict(planted=ok,permuted=null)
