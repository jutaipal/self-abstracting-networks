"""Learn a recurrent six-channel transition from motion, using native urH-ASA terms."""
import numpy as np
from engine import formal,ops
from san.hasa.urhasa import Language,Op,Writer,learn
from san.hasa.urhasa.writer import _search
from san.hasa.urhasa.terms import evaluate,extend
from san.hasa.urhasa.abstract import Code
from scipy.spatial.transform import Rotation
from inputs import DT
N=4
MAX=6
HORIZONS=(1,3,6)
def prev(a):return np.concatenate([a[:,:1],a[:,:-1]],axis=1)
OPS={'lag':(1,prev),'abs':(1,np.abs),'tanh':(1,np.tanh),'diff':(1,lambda a:a-prev(a)),
    'mean2':(1,lambda a:.5*(a+prev(a))),'product':(2,np.multiply)}
NUM={k:Op(k,n,f) for k,(n,f) in OPS.items()}
def nonlinear(t):return any(x in {'abs','tanh','product'} for x in ops(t))
def bank():
    terms=[]
    _,count,hit=_search(6,[tuple(range(6))],[(('unreachable',0),)],formal(OPS,terms).ops,2,20000)
    assert not hit and len(terms)==count
    def canonical(t):
        if type(t)==int:return True
        return (t[0]!='product' or repr(t[1])<=repr(t[2])) and all(canonical(k) for k in t[1:])
    return [t for t in terms if nonlinear(t) and canonical(t)]
TREES=bank()
def compile_program(terms,h):
    def rule(t):return lambda *args:evaluate(t,args,{o.name:o for o in dst.ops})
    dst=formal(OPS);src=Language('terms',tuple(Op('term'+str(j),6,rule(t)) for j,t in enumerate(terms)))
    symbols=lambda n:tuple(range(n))
    writer=learn(src,dst,symbols=symbols,max_ops=2,budget=30000,rounds=4)
    assert not writer.missing
    copy=Writer.decode(writer.encode(),src,dst,symbols=symbols)
    env=extend(Language('numeric',tuple(NUM.values())),copy.program.definitions)
    args=[h[:,:,i] for i in range(6)]
    for j,t in enumerate(terms):
        assert copy.write(('term'+str(j),*range(6)))==t
        np.testing.assert_allclose(evaluate(copy.program.rules[j],args,env),evaluate(t,args,NUM),atol=1e-12)
    return dict(code=writer.encode(),bits=len(writer.encode()),definitions=copy.program.definitions,
                before=writer.history[0].bits,rules=copy.program.rules)
def vec(R,v):return np.einsum('nij,nj->ni',R,v)
def transpose(a):return a.swapaxes(-1,-2)
def logarithm(R):return Rotation.from_matrix(R).as_rotvec()
def exp(w):return Rotation.from_rotvec(w).as_matrix()
def blocks(records):
    out=[]
    for key,kind,p,r in records:
        # Rigid coordinate encoding only. No aerodynamic or neural equations.
        dp=vec(transpose(r[:-1]),np.diff(p,axis=0))
        dw=logarithm(transpose(r[:-1])@r[1:])
        state=np.c_[dp,dw]
        np.testing.assert_allclose(r[:-1]@exp(dw),r[1:],atol=1e-12)
        np.testing.assert_allclose(p[:-1]+vec(r[:-1],dp),p[1:],atol=1e-12)
        out.append(dict(id=key,kind=kind,p=p,r=r,state=state))
    return out
def collect(data,starts):
    # One training row per causal window. Weights sum to one per episode.
    iset=np.repeat(np.arange(len(data)),list(map(len,starts)))
    ts=np.concatenate(starts)
    def gather(name,offset=0):
        return np.concatenate([d[name][t+offset] for d,t in zip(data,starts)])
    h=np.stack([gather('state',t) for t in range(-N,0)],axis=1)
    return dict(e=iset,t=ts,h=h,R=gather('r'),P=gather('p'),Y=gather('state'),
                w=1/np.bincount(iset)[iset]/len(data))
def fitrows(d):return collect(d,[np.arange(N,len(b['state'])) for b in d])
def features(h,r,terms,memory=True):
    f=h.reshape(len(h),-1) if memory else h[:,-1]
    args=[h[:,:,i] for i in range(6)]
    z=[evaluate(t,args,NUM)[:,-1,None] for t in terms]
    return np.hstack([f,r[:,2,:],*z])
def standard(x,w):
    mu=w@x
    sd=np.sqrt(w@((x-mu)**2))
    return mu,np.maximum(sd,1e-9)
def select(H,R,Y,w,linear_fit=False):
    # Weighted multivariate pursuit of features surviving the linear fit.
    F=features(H,R,[])
    F=(F-w@F)*np.sqrt(w[:,None])
    D=features(H,R,TREES)[:,F.shape[1]:]
    D=(D-w@D)*np.sqrt(w[:,None])
    Q=np.linalg.qr(F,mode='reduced')[0]
    D-=Q@(Q.T@D)
    Z=Y*np.sqrt(w[:,None]);Z-=Q@(Q.T@Z)
    selectable=np.ones(len(TREES),bool)
    if linear_fit:selectable=np.array(['product' not in ops(t) for t in TREES])
    price=np.array([len(Code(formal(OPS)).term(t,6)) for t in TREES])
    path=[]
    for _ in range(16):
        norms=np.linalg.norm(D,axis=0)
        ok=selectable&(norms>1e-7)
        val=np.where(ok,np.linalg.norm(D.T@Z,axis=1)/np.maximum(1e-12,norms),-1)
        assert val.max()>0
        tie=np.where(val>=val.max()*(1-1e-9))[0]
        j=tie[price[tie].argmin()]
        path.append(TREES[j]);selectable[j]=False
        u=D[:,j]/norms[j]
        D-=np.outer(u,u@D);Z-=np.outer(u,u@Z)
    return path
def priors(A,G):
    # Sensory port weights are unknown. Use one free orthogonal readout after
    # each fixed bottleneck. Only its gain spectrum is identifiable here.
    rng=np.random.default_rng(270502)
    null=G.copy()
    for row in null:
        for a,b in [(0,3185),(3185,4755),(4755,5870)]:
            row[a:b]=rng.permutation(row[a:b])
    return {'full':A@G,'shuffled':A@null,'no_opto':G,'unguided':np.eye(6),
            'linear':np.eye(6),'no_product':A@G,'memoryless':np.eye(6),'wings_only':A}
def fit(data,prior):
    train=fitrows(data);h,R,y,w=[train[k] for k in ('h','R','Y','w')]
    m,s=standard(y,w)
    H=(h-m)/s;Y=(y-m)/s
    extra=select(H,R,Y,w);reduced=select(H,R,Y,w,True)
    candidates={}
    for name,M in prior.items():
        memory=name!='memoryless'
        path=reduced if name=='no_product' else extra
        sizes=[0] if name in ['linear','memoryless'] else [0,6,16]
        models=[]
        for size in sizes:
            terms=path[:size]
            X=features(H,R,terms,memory)
            center,scale=standard(X,w)
            X=(X-center)/scale
            U,sig,V=np.linalg.svd(X*np.sqrt(w[:,None]),full_matrices=False)
            C=U.T@(Y*np.sqrt(w[:,None]))
            # Align response directions to modes of the frozen matrix by
            # their predictable training energy in the design span.
            B=np.linalg.svd(C,full_matrices=False)[2].T
            gain=np.linalg.svd(M,compute_uv=False)[:6]
            gain/=gain[0]
            assert np.min(gain)>1e-8
            for lam in [1e-7,1e-5,.001,.03,.3]:
                # Effective ridge price for learned encoder along each route.
                shrink=sig[:,None]/(sig[:,None]**2+lam/gain[None,:]**2)
                coef=V.T@(shrink*(C@B))@B.T
                models.append(dict(terms=terms,coef=coef,lam=lam,B=B,center=center,scale=scale,
                                   mean=m,sd=s,gain=gain,memory=memory))
        candidates[name]=models
    return candidates
def check_route(model,M):
    # Recreate the full encoder -> frozen graph -> decoder, including any
    # optogenetic readout, rather than relying on the compact coefficients.
    u,s,vt=np.linalg.svd(M,full_matrices=False)
    C=model['coef'];B=model['B']
    E=(C@B/s[:6])@vt[:6]
    D=u[:,:6]@B.T
    diff=np.max(abs(E@M.T@D-C))
    assert diff<1e-9
    return float(diff)
def modelstep(model,h,R):
    x=features((h-model['mean'])/model['sd'],R,model['terms'],model['memory'])
    pred=((x-model['center'])/model['scale'])@model['coef']
    clipped=(abs(pred)>6).any(1)
    return np.clip(pred,-6,6)*model['sd']+model['mean'],clipped
def one_step_loss(model,val):
    y,_=modelstep(model,val['h'],val['R'])
    return float(val['w']@np.mean(((val['Y']-y)/model['sd'])**2,1))
def freeze(tr,va,pri,verify=True):
    pool=fit(tr,pri)
    val=fitrows(va);frozen={}
    for name,ms in pool.items():
        losses=np.array([one_step_loss(m,val) for m in ms])
        j=min((len(m['terms']),float(losses[i]),i) for i,m in enumerate(ms) if losses[i]<=losses.min()*1.0025)[-1]
        model=ms[j]
        model['loss']=losses
        if verify:
            model['route_max']=check_route(model,pri[name])
            if model['terms']:
                model['writer']=compile_program(model['terms'],(val['h'][:48]-model['mean'])/model['sd'])
        frozen[name]=model
    return frozen
