"""Assignment-aware H-ASA specialist for additive covariate responses.

The two index sets must be supplied. No causal interpretation without exogenous
assignments, stable responses and adequate nuisance controls.
"""
import numpy as np
from .forecast import ForecastGatekeeper
from .types import MissionSpec, PillarProposal


def rank(s,d,n):
    """One common offset is unidentifiable even with all assignments."""
    a=np.eye(n)
    pairs=np.unique(np.column_stack([s,d]),axis=0)
    if pairs.dtype.kind not in "iu" or pairs.min()<0 or pairs.max()>=n:
        raise ValueError("Expected integer indices from 0 to n-1")
    return int(np.linalg.matrix_rank(np.column_stack([a[pairs[:,0]],a[pairs[:,1]]])))


def choose_crossing(n):
    """Maximize rank after one additional cyclic reassignment, breaking ties by shift."""
    i=np.arange(n)
    return max(range(1,n),key=lambda k:rank(np.tile(i,2),np.r_[i,(i+k)%n],n))


def designs(part,n):
    s,d,x,y=part
    a=np.eye(n)
    if not (len(s)==len(d)==len(x)==len(y) and np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Invalid aligned panel")
    base=np.column_stack([np.ones(len(x)),x])
    # Sum-to-zero coding. The common slope belongs to neither indexed family.
    z=(a[:,:-1]-a[:,[-1]])*1.
    us=z[s]*x[:,None]
    ud=z[d]*x[:,None]
    return dict(common=base,source=np.c_[base,us],detector=np.c_[base,ud],
                both=np.c_[base,us,ud])


def decide(train,screen,confirm,n,*,gate_type=ForecastGatekeeper):
    """Each effect must improve over the competing indexed effect on its own."""
    r=rank(train[0],train[1],n)
    if r<2*n-1:
        return "unidentified",{},{}
    xt,xs,xc=[designs(v,n) for v in (train,screen,confirm)]
    coeff={}
    for name,a in xt.items():
        v,_,dimension,_=np.linalg.lstsq(a,train[-1],rcond=None)
        if dimension<a.shape[1]:
            return "unidentified",{},{}
        coeff[name]=v
    details={}
    chosen=[]
    for family,reduced in [("source","detector"),("detector","source")]:
        residual=[]
        increment=[]
        scale=np.std(train[-1]-xt[reduced]@coeff[reduced])
        if scale<=1e-12:
            return "unidentified",{},{}
        for x,y in [(xs,screen[-1]),(xc,confirm[-1])]:
            old=x[reduced]@coeff[reduced]
            residual.append((y-old)/scale)
            increment.append((x["both"]@coeff["both"]-old)/scale)
        gate=gate_type(MissionSpec("attribution","conditional count response",primary_metric="mse"),
                       residual[1],y_screen=residual[0])
        proposal=PillarProposal(family,"2C_symmetry_loss",*increment,struct_bits=float(n-1),
                                n_candidates_searched=4,provenance={"uses_eki":False})
        ev=gate.evaluate_and_gate(proposal,cycle_idx=0)
        details[family]=(ev.accepted,ev.net_mdl_gain_bits,ev.rejection_reasons)
        if ev.accepted:
            chosen.append(family)
    return ("both" if len(chosen)==2 else chosen[0] if chosen else "unresolved"),details,coeff
