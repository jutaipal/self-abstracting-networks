"""Conditional stability of fitted terms in a frozen H-ASA regression."""
import numpy as np

def states(lags):
    """Split by median absolute successive change, rank ties by chronology."""
    if len(lags)%4 or len(lags)<4:raise ValueError('need multiples of four')
    volatility=np.median(abs(np.diff(lags,axis=1)),axis=1)
    order=np.argsort(volatility,kind='stable')
    return np.sort(order.reshape(2,-1),axis=1).reshape(2,2,-1)

def reserve(delta):
    a,b,c,d=map(int,delta)
    return 2*(max(0,a,b)+max(0,c,d))

def audit(session,xfit,xcal,ycal,lagcal,unit,environment=None):
    if session.task!='regression' or session.target_chart!='raw' or unit<=0:
        raise ValueError('raw regression, positive unit required')
    design=session._build_design(xcal,session.active_features)
    mu=session._build_design(xfit,session.active_features).mean(0)
    pred=session.predict(xcal).mean
    np.testing.assert_allclose(design@np.r_[session.weights_,session.bias_],pred,atol=1e-10)
    if not np.isfinite(pred).all():raise ValueError('invalid prediction')
    def rice(p):
        q=np.rint(ycal/unit)-np.rint(p/unit)
        if not np.isfinite(q).all() or np.max(abs(q))>=2**60/len(q):raise OverflowError('rice')
        q=q.astype('int64')
        u=np.where(q>=0,2*q,-2*q-1)
        return min(int(4+len(q)*(k+1)+(u>>k).sum()) for k in range(16))
    if environment is None:
        ix=states(lagcal)
    else:
        env=np.asarray(environment)
        if env.shape!=ycal.shape or len(env)%4 or sorted(np.unique(env,return_counts=True)[1])!=[len(env)//2]*2:
            raise ValueError("need equal, even context sizes")
        ix=np.argsort(env,kind="stable").reshape(2,2,-1)
    def costs(p,index):
        out=[]
        for ids in index.reshape(4,-1):
            q=np.rint(ycal[ids]/unit)-np.rint(p[ids]/unit)
            if not np.isfinite(q).all() or np.max(abs(q))>=2**60/len(q):raise OverflowError('rice')
            q=q.astype('int64')
            u=np.where(q>=0,2*q,-2*q-1)
            out.append(min(int(4+len(q)*(k+1)+(u>>k).sum()) for k in range(16)))
        return np.array(out)
    def ledger(index):
        full=costs(pred,index)
        terms=[]
        for j,(f,w) in enumerate(zip(session.active_features,session.weights_,strict=True)):
            muted=pred-w*(design[:,j]-mu[j])
            terms.append((f.feature_id,(full-costs(muted,index)).tolist()))
        return terms
    terms=ledger(ix)
    placebo=ledger(np.sort((ix.reshape(2,-1)+len(ycal)//3)%len(ycal),axis=1).reshape(ix.shape))
    return dict(terms=terms,conditional=sum(reserve(v) for _,v in terms),
        pooled=sum(2*max(0,a+c,b+d) for _,(a,b,c,d) in terms),
        rotated=sum(reserve(v) for _,v in placebo),
        average=sum(max(0,sum(v)) for _,v in terms),
        context=sum(max(0,a+b)+max(0,c+d) for _,(a,b,c,d) in terms))

def drift(terms):
    """Cost of loss of benefit even if the term stays helpful in every block."""
    return sum(abs(a-b)+abs(c-d) for _,(a,b,c,d) in terms)
