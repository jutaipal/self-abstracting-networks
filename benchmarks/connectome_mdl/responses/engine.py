"""Bounded urH-ASA tree search with a continuous-response selection layer."""
import numpy as np
from san.hasa.urhasa import Language,Op,Writer,learn
from san.hasa.urhasa.writer import _search
from san.hasa.urhasa.abstract import Code
from san.hasa.urhasa.terms import evaluate, extend

def expression(t):
    return 'x' if type(t)==int else t[0]+'('+','.join(map(expression,t[1:]))+')'

def ops(t):
    if type(t)==int:return ()
    return (t[0],)+sum((ops(c) for c in t[1:]),())

def formal(operations,record=None):
    def constructor(name):
        def make(*args):
            tree=(name,*args)
            if record is not None:record.append(tree)
            return tree
        return make
    return Language('operators',tuple(Op(n,a,constructor(n)) for n,(a,fn) in operations.items()))

class Bank:
    # Use the actual enumerator on a free term algebra, never identify numerical
    # equivalences on test or training floats. An unreachable goal requests all layers.
    def __init__(self,operations,depth=3):
        self.depth=depth; self.operations=operations
        self.target=formal(operations)
        self.env={n:Op(n,a,fn) for n,(a,fn) in operations.items()}
        terms=[]
        answers,self.attempts,exhausted=_search(1,[(0,)],[(('outside',0),)],formal(operations,terms).ops,depth,20000)
        assert not exhausted and not answers and self.attempts==len(terms)
        # Pointwise multiplication commutes. Keep one argument order.
        self.terms=[0]
        known={0}
        for t in terms:
            if all(u in known for u in t[1:]) and (t[0]!='product' or repr(t[1])<=repr(t[2])):
                self.terms.append(t);known.add(t)
        self.tags=[ops(t) for t in self.terms]
        self.prices=np.array([len(Code(self.target).term(t,1)) for t in self.terms])
    def features(self,x,project=lambda v:v):
        cache={0:x}; out=[project(x)]
        for t in self.terms[1:]:
            z=self.env[t[0]].apply(*(cache[u] for u in t[1:]))
            if len(ops(t))<self.depth:cache[t]=z
            out.append(project(z))
        v=np.stack(out,axis=-1)
        assert np.isfinite(v).all()
        return v
    def allow(self,fn):
        return np.array([fn(t) for t in self.tags],bool)
    def replay(self,model,x,project=lambda z:z):
        terms=[self.terms[k] for k in model['index']]
        if not terms:return dict(bits=0,definitions=[],trees=[],applications=0)
        def rule(t):
            return lambda v:evaluate(t,(v,),{o.name:o for o in self.target.ops})
        source=Language('response',tuple(Op('term'+str(k),1,rule(t)) for k,t in enumerate(terms)))
        symbols=lambda n:tuple(range(n))
        writer=learn(source,self.target,symbols=symbols,max_ops=self.depth,budget=20000,rounds=4)
        assert not writer.missing
        w=Writer.decode(writer.encode(),source,self.target,symbols=symbols)
        env=extend(Language('numerical',tuple(self.env.values())),w.program.definitions)
        arr=np.stack([project(evaluate(t,(x,),env)) for t in w.program.rules],axis=-1)
        assert all(w.write(('term'+str(k),0))==t for k,t in enumerate(terms))
        return dict(bits=len(w.encode()),initial_bits=writer.history[0].bits,definitions=w.program.definitions,
                    trees=terms,program=w.encode(),applications=writer.history[-1].attempts),arr

def fit(x,y,xv,yv,bank,restrictions,limit=8,roughness=.0025):
    """Fit a sparse sum of nested features. No test argument.
    Fit by regularised orthogonal matching pursuit. Select a path prefix by
    validation MSE, using the lowest tree cost within 0.25% of the best loss.
    """
    n=len(y);ym=float(y.mean())
    mu=x.mean(0);scale=x.std(0)
    ok=scale>1e-12
    scale[~ok]=1
    z=(x-mu)/scale
    h=z.T@(y-ym)/n
    gram=z.T@z/n
    def path(allowed):
        pool=ok&allowed
        yy=yv-ym
        loss=[float(np.mean(yy**2))]
        costs=[0];chosen=[];coeff=[np.array([])]
        residual=h.copy()
        for _ in range(limit):
            # OMP. Resolve exact numerical ties in favour of a shorter term.
            score=np.where(pool,abs(residual),-1.)
            if score.max()<1e-12:break
            near=np.flatnonzero(score>=score.max()*(1-1e-10))
            k=int(near[np.argmin(bank.prices[near])])
            chosen.append(k)
            pool[k]=False
            sub=gram[np.ix_(chosen,chosen)]
            b=np.linalg.solve(sub+.001*np.eye(len(chosen)),h[chosen])
            residual=h-gram[:,chosen]@b
            b=b/scale[chosen]
            coeff.append(b)
            loss.append(float(np.mean((yy-(xv[:,chosen]-mu[chosen])@b)**2)))
            costs.append(costs[-1]+int(bank.prices[k])+64)
        pick=min((costs[k],k) for k,v in enumerate(loss) if v<=min(loss)*(1+roughness))[1]
        ix=chosen[:pick];beta=coeff[pick]
        return dict(index=ix,terms=[expression(bank.terms[k]) for k in ix],
                    coefficient=beta.tolist(),offset=float(ym-mu[ix]@beta),
                    validation_mse=loss,path=chosen,conditional_cost=costs[pick])
    return {name:path(bank.allow(fn)) for name,fn in restrictions.items()}

def predict(x,m):
    return m['offset']+x[...,m['index']]@np.array(m['coefficient'])

def linear(x,y,xv,yv,xt,penalties=(.00001,.001,.01,.1,1,10)):
    mu=x.mean(0);s=x.std(0);s[s<1e-12]=1
    z=(x-mu)/s;ym=y.mean()
    a=z.T@z/len(y);q=z.T@(y-ym)/len(y)
    options=[]
    for p in penalties:
        b=np.linalg.solve(a+p*np.eye(len(q)),q)/s
        err=np.mean((yv-ym-(xv-mu)@b)**2)
        options.append((err,p,b))
    e,p,b=min(options,key=lambda t:t[0])
    return ym+(xt-mu)@b,dict(coefficient=b.tolist(),penalty=p,offset=float(ym-mu@b))

def metrics(y,p):
    y=np.ravel(y);p=np.ravel(p)
    e=p-y
    return dict(n=len(y),r=float(np.corrcoef(y,p)[0,1]) if p.std()>1e-12 and y.std()>1e-12 else None,
             r2=float(1-e@e/np.sum((y-y.mean())**2)),mae=float(abs(e).mean()),
             rmse=float(np.sqrt(np.mean(e**2))),q95=float(np.quantile(abs(e),.95)),bias=float(e.mean()))

def bootstrap(y,primary,other,groups,seed,draws=1000):
    # Paired cluster resampling, positive is better for primary.
    k,g=np.unique(groups,return_inverse=True)
    delta=(y-other)**2-(y-primary)**2
    n=np.bincount(g);total=np.bincount(g,delta)
    ix=np.random.default_rng(seed).integers(len(k),size=(draws,len(k)))
    stat=total[ix].sum(1)/n[ix].sum(1)
    return dict(mse_gain=float(delta.mean()),lo=float(np.quantile(stat,.025)),hi=float(np.quantile(stat,.975)),groups=len(n))
