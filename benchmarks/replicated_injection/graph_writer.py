"""A typed RSGL shadow-program writer and a specialised, audited search kernel."""
from dataclasses import dataclass
import numpy as np
from benchmarks.rsgl_v02 import rsgl_v02_lang as ir
from gate import admit

X = ir.InputField()
MEAN = ir.UnaryOp("nbr_mean",X)
DIFF = ir.UnaryOp("nbr_diff",X)
BASE = ir.LetStage("input",X,
          ir.LetStage("mix",ir.UnaryOp("nbr_mean",ir.VarRef("input")),
          ir.LetStage("out",ir.UnaryOp("sq",ir.VarRef("mix")),ir.VarRef("out"))))
SITES = ("input","mix","out")
MAGNITUDES = (.3,.5,.7,.9,1.1)


def library():
    """All threshold-mask × field products over this finite grammar."""
    fields={"x":X, "mean":MEAN, "diff":DIFF, "max":ir.UnaryOp("nbr_max",X)}
    out=dict(fields)
    for field in ("x","diff"):
        bit=ir.UnaryOp("mask_to_scalar",ir.UnaryOp("threshold_mask",fields[field]))
        out[field+"?"]=bit
        for k,term in fields.items():
            out[field+"?*"+k]=ir.BinaryOp("mul",bit,term)
    return out


GRAMMAR = library()
NAMES = tuple(GRAMMAR)


@dataclass(frozen=True)
class Edit:
    site: str
    feature: str
    magnitude: float

    def program(self,sign,rollback=False):
        if self.site not in SITES or sign not in (-1,1):
            raise ValueError("invalid edit")
        p=ir.inject_at_stage(BASE,self.site,GRAMMAR[self.feature],
              gate_alpha=0. if rollback else 1.,
              adapt_weights=(float(sign*self.magnitude),0.,0.,0.))
        if ir.typecheck_expr(p)!=ir.GType.NODE_SCALAR:
            raise TypeError("expected node-scalar program")
        return p

    def pair(self,g):
        """Exact whole-program differences. Each column is a separately valid AST."""
        run=lambda ast: ir.execute_program(ast,g).value
        b=run(BASE)
        plus=run(self.program(1))-b
        minus=run(self.program(-1))-b
        return np.column_stack([plus,minus])


def packed(a,x):
    n,v=x.shape
    if a.shape!=(n,v,v):
        raise ValueError("bad adjacency shape")
    m=np.zeros((n,v,n,v))
    idx=np.arange(n)
    m[idx,:,idx,:]=a
    return ir.TypedGraph(m.reshape(n*v,n*v),x.ravel(),np.zeros(n*v))


def fields(a,x):
    """Vectorised specialisation of the 14 expressions on disjoint graphs."""
    inv=np.maximum(1.,a.sum(-1))
    mean=(a@x[...,None]).squeeze(-1)/inv
    diff=x-mean
    mx=np.maximum(x,np.where(a>.5,x[:,None,:],-1.e9).max(2))
    base=[x,mean,diff,mx]
    vals=list(base)
    for z in [x,diff]:
        mask=(z>.5).astype(float)
        vals.extend([mask]+[mask*t for t in base])
    return mean,np.stack(vals,axis=-1)


def candidates(a,x):
    """Shape (graphs, nodes, site, expression, amplitude, sign).
    The pre-square argument is bounded here. Abort if IR clipping could matter.
    """
    m,z=fields(a,x)
    before=(a@z)/np.maximum(1.,a.sum(-1))[...,None]
    h=np.stack([before,z,np.zeros_like(z)],axis=2)
    direct=np.stack([np.zeros_like(z),np.zeros_like(z),z],axis=2)
    h=h[...,None,None]
    direct=direct[...,None,None]
    strength=np.array(MAGNITUDES)[:,None]*np.array([1.,-1.])
    trial=m[...,None,None,None,None]+h*strength
    if np.abs(trial).max()>=1.e3 or np.abs(m).max()>=1.e3:
        raise ValueError("specialised kernel cannot assume unclipped squaring")
    return trial**2 - m[...,None,None,None,None]**2 + direct*strength


@dataclass(frozen=True)
class Recipe:
    edit: Edit
    signs: tuple
    gate: float
    lower: float
    p: float | None

    def worlds(self,a,x):
        # Execute on actual typed graphs, including out-of-grammar amplitudes.
        return self.gate*self.edit.pair(packed(a,x)).reshape(*x.shape,2)

    def cold(self,a,x):
        return self.worlds(a,x).mean(-1)

    def few_shot(self,a,x,anchor_a,anchor_x,anchor_y,noise):
        """Bayesian sign for the two *fitted* worlds, given independent anchors."""
        twins=self.worlds(anchor_a,anchor_x)
        loglr=np.sum((anchor_y-twins[...,1])**2-(anchor_y-twins[...,0])**2)/(2*noise**2)
        prob=.5*(1+np.tanh(.5*loglr))
        return self.worlds(a,x) @ np.array([prob,1-prob])


def writer(train,confirm,seed,*,sites=SITES,permutations=99):
    """Train/confirm are tuples (adjacency, scalar inputs, residuals, task IDs).
    No planted type, site, magnitude, directions or test data are available.
    """
    a,x,y,labels=train
    t=np.unique(labels)
    if not np.array_equal(t,np.arange(len(t))):
        raise ValueError("noncontiguous task ids")
    v=candidates(a,x)
    score=2*y[...,None,None,None,None]*v - v*v
    per=np.stack([score[labels==j].sum((0,1)) for j in t])
    joint=per.max(-1).sum(0)
    where=[SITES.index(s) for s in sites]
    i,j,k=np.unravel_index(np.argmax(joint[where]),joint[where].shape)
    i=where[i]
    edit=Edit(SITES[i],NAMES[j],MAGNITUDES[k])
    sign=per[:,i,j,k].argmax(-1)
    av,xv,yv,labels_v=confirm
    if not np.isin(labels_v,t).all():
        raise ValueError("confirmation has untrained task IDs")
    pair=edit.pair(packed(av,xv)).reshape(*xv.shape,2)
    d=np.take_along_axis(pair,sign[labels_v,None,None],axis=2)
    decision=admit(yv,np.zeros_like(yv),d,permutations=permutations,seed=seed,reserve=.1)
    return Recipe(edit,tuple(sign.tolist()),decision.weights[0],decision.lower,decision.permutation_p)


def unrestricted_readout(train, confirm, seed, *, expanded=False):
    """Late-only control. Each task can fit z, z², h*z, constant independently.
    In expanded mode h is the interior pre-square field, giving an exact basis.
    """
    a,x,y,t=train
    av,xv,yv,tv=confirm
    def design(a,x):
        h,z=fields(a,x)
        return np.stack([z,z*z,z*(h if expanded else h*h)[...,None],np.ones_like(z)],axis=-1)
    m=design(a,x)
    coeff=[]
    scores=[]
    for task in np.unique(t):
        u=m[t==task].reshape(-1,len(NAMES),4).transpose(1,0,2)
        yt=y[t==task].ravel()
        gram=u.transpose(0,2,1)@u
        w=np.linalg.solve(gram+.1*np.eye(4),(u.transpose(0,2,1)@yt)[...,None])
        coeff.append(w[...,0])
        scores.append(np.sum((yt-(u@w)[...,0])**2,axis=1))
    idx=int(np.argmin(np.sum(scores,axis=0)))
    coef=np.stack(coeff)[:,idx]
    val=np.einsum("nvf,nf->nv",design(av,xv)[:,:,idx],coef[tv])
    dec=admit(yv,np.zeros_like(yv),val[...,None],permutations=99,seed=seed,reserve=.1)
    def predict(a,x):
        return dec.weights[0]*(design(a,x)[:,:,idx]@coef.mean(0))
    return predict,dec.weights[0],NAMES[idx]
