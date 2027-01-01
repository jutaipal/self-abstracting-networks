"""Opt-in Layer 1. Conditional on shared kernels, input scale and calibration rows."""
import json
import numpy as np
from ..topology import ReversibleTopologicalPeeler
from ...guards.hypersphere import conformal_hypersphere_denoise
from ..polynomial_codec import _gamma

# Arity determines the end of a prefix tree. All kernels cost the same opcode
# width in both presentations. Nodes carry matrices with aligned rows.
OPS=dict(x=0,mul=2,abs=1,add1=1,div=2,positive=1,white=1,norm=1,
         shrink=1,peel=1,generate=1,concat=2)
X=('x',)
W=('white',X)
P=('peel',X)
def step(x):
    return ('div',x,('add1',('abs',x)))

def cat(*args):
    a,*rest=args
    for b in rest:
        a=('concat',a,b)
    return a

Q=('mul',X,X)
S=('positive',X)
R=step(step(X))
H=('shrink',W)
D=('norm',W)
T=('generate',P)
VIEWS=dict(raw=X,algebra=cat(X,Q),sets=cat(X,S),iteration=cat(X,R),
           radius=cat(X,D),subtract=cat(X,H),topology=cat(X,P,T),
           mixed=cat(X,Q,S,R,D,H,P,T))
WIDTH=(len(OPS)-1).bit_length()

def opcode(k):
    return format(tuple(OPS).index(k),f'0{WIDTH}b')

def encode(t):
    """Tree and postorder DAG with explicit mode, node count and parent IDs."""
    nodes={}
    def visit(u):
        k,*args=u
        if len(args)!=OPS[k]: raise ValueError('bad arity')
        word=opcode(k)+''.join(visit(a) for a in args)
        nodes.setdefault(u,len(nodes))
        return word
    tree='0'+visit(t)
    graph='1'+_gamma(len(nodes))
    for u,i in nodes.items():
        graph+=opcode(u[0])
        for a in u[1:]:
            graph+=format(nodes[a],f'0{max(1,(i-1).bit_length())}b')
    return tree,graph

def decode(word):
    it=iter(word)
    def read(n):
        return int(''.join(next(it,'!') for _ in range(n)),2)
    def head():
        return tuple(OPS)[read(WIDTH)]
    def tree():
        k=head()
        return (k,*(tree() for _ in range(OPS[k])))
    if not read(1):
        t=tree()
    else:
        n=0
        while not read(1): n+=1
        count=(1<<n)+(read(n) if n else 0)
        nodes=[]
        for i in range(count):
            k=head()
            nodes.append((k,*(nodes[read(max(1,(i-1).bit_length()))] for _ in range(OPS[k]))))
        t=nodes[-1]
    if next(it,None) is not None: raise ValueError('trailing bits')
    return t

def price(t):
    return min(map(len,encode(t)))

def model_bits(session):
    """Conditional regression code, ordered feature records and float64 coefficients."""
    bits=len(_gamma(len(session.active_features)+1))+64
    for f in session.active_features:
        record=json.dumps([f.kind,f.indices,f.params],separators=(',',':'),sort_keys=True).encode()
        bits+=len(_gamma(len(record)))+8*len(record)+64
    return bits

class Layer1:
    def __init__(self, x, fit):
        self.fit=np.asarray(fit,dtype=bool)
        x=np.asarray(x,float)
        if x.ndim!=2 or self.fit.shape!=(len(x),) or self.fit.sum()<16 or not np.isfinite(x).all():
            raise ValueError('invalid calibration')
        z=(x-x[self.fit].mean(0))/np.maximum(x[self.fit].std(0),1e-10)
        self.memo={X:z}
        self.peelers={}

    def evaluate(self,t):
        if t in self.memo:return self.memo[t]
        k,*args=t
        a,*other=[self.evaluate(c) for c in args]
        train=a[self.fit]
        if k=='mul':v=a*other[0]
        elif k=='div':v=a/other[0]
        elif k=='abs':v=np.abs(a)
        elif k=='add1':v=1+a
        elif k=='positive':v=(a>0).astype(float)
        elif k=='concat':v=np.column_stack((a,other[0]))
        elif k=='white':
            L=np.linalg.cholesky(np.cov(train,rowvar=False)+np.eye(a.shape[1])*1e-6)
            v=np.linalg.solve(L,(a-train.mean(0)).T).T
        elif k=='norm':v=np.linalg.norm(a,axis=1,keepdims=True)
        elif k=='shrink':
            tau=conformal_hypersphere_denoise(train[0],null_values=train,
                       mode='l2_ball',alpha=.05)['tau']
            v=a*np.maximum(0,1-tau/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12))
        elif k=='peel':
            sample=train[np.linspace(0,len(train)-1,min(len(train),128),dtype=int)]
            p=ReversibleTopologicalPeeler(alpha=.15,gate='bh_fdr',audit_each_topology=True).fit(sample)
            np.testing.assert_allclose(p.reconstruct(),p.X_std_train_,atol=1e-9)
            self.peelers[t]=(p,sample,a)
            z=(a-p.mu_train_)/p.sd_train_
            cols=[np.linalg.norm(z[:,m.dims],axis=1) for m in p.manifolds_]
            v=np.column_stack(cols) if cols else np.empty((len(a),0))
        elif k=='generate':
            p,sample,x=self.peelers[args[0]]
            p.fit_topology_directed_generators(sample)
            v=p.generate_topology_directed_features(x).X_features
        else:raise ValueError(k)
        self.memo[t]=v
        return v

def select(rows,e,mode='intrinsic'):
    """Screen only. Each row contains the actual frozen model and residual costs."""
    eligible=[r for r in rows if r['rmse']<=e]
    if not eligible:return None
    def key(r):
        if mode=='native': total=r['native']+r['residual']
        else: total=r[mode]+r['model']+r['residual']
        return total,r['rmse'],r['id']
    return min(eligible,key=key)
