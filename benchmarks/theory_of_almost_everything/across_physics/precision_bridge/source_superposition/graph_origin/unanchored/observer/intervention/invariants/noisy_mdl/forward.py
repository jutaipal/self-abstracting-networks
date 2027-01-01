"""Learn both outgoing vectors from pre-event records. No import of the simulator."""
from functools import lru_cache
import numpy as np
from san.hasa.urhasa.empirical import (EmpiricalUrHASA as Search, LANG, CODE, encode_pair,
                                    apply_pair, signed, unpack, quant, lengths)
from data import PAIRS, STEP
from relations import P,parse,affine

# Fixed schema for ten observed ordered pairs. Unseen pairs default to mean table gain.
EDGE = np.array([p for i,j in PAIRS for p in ((i,j),(j,i))])
LOOKUP = np.full((4,4),len(EDGE),int)
LOOKUP[tuple(EDGE.T)] = np.arange(len(EDGE))
GAIN_BITS = 20
SPAN = 8.


def direct(x,ij,geometry,observe):
    i,j = ij.T
    i,j = np.r_[i,j],np.r_[j,i]
    rows = np.tile(np.arange(len(ij)),2)
    ports = [x[rows,i],x[rows,j]]
    if observe:
        ports.extend([geometry[rows,0],geometry[rows,1]])
    return ports,i,j,LOOKUP[i,j]


def response(data):
    _,y,ij,_ = data
    i,j = ij.T
    rows = np.arange(len(y))
    return np.vstack([y[rows,i],y[rows,j]])


def offset(ports,k):
    return 0. if k==0 else ports[k-1]


def shortlist(data,observe):
    """Numerical proposal beam only. Formal terms survive for coding and replay."""
    x,_,ij,g = data
    ports,i,j,idx = direct(x,ij,g,observe)
    y = response(data)
    residual = np.array([y-offset(ports,k) for k in range(len(ports)+1)])
    order = np.argsort(idx)
    residual = residual[:,order].reshape(len(ports)+1,len(EDGE),-1)
    trials = []
    for t,signal in Search.signals(ports):
        z = signal[order].reshape(len(EDGE),-1)
        gram = np.einsum("ij,ij->i",z,z)
        if np.min(gram)<1e-9:
            continue
        xy = np.einsum("ijk,jk->ij",residual,z)
        gains = np.sum(xy**2/gram,axis=1)
        for k,val in enumerate(gains):
            trials.append((k,t,val,gram,xy[k]))
    # At most three signal proposals for each intercept.
    out = []
    for k in range(len(residual)):
        group = [a for a in trials if a[0]==k]
        out.extend(sorted(group,key=lambda a:-a[2])[:3])
    return out


def gain_bank(w):
    # Remove redundant finite predictions only as a proposal heuristic.
    # Include all 12 off-diagonal pairs when comparing their signatures.
    rows = np.array([(a,b) for a in range(4) for b in range(4) if a!=b])
    best = {}
    for t,values in Search.gains(w[rows[:,0]],w[rows[:,1]]):
        if np.max(abs(values))<1e-8:
            continue
        key = tuple(np.round(values/values[np.argmax(abs(values))],11))
        width = len(CODE.term(t,2))
        if key not in best or width<best[key][0]:
            best[key] = width,t
    return [(t,LANG.evaluate(t,w[EDGE[:,0]],w[EDGE[:,1]])+np.zeros(len(EDGE)))
            for width,t in best.values()]


def literal(x):
    return "".join(signed(v,GAIN_BITS,SPAN) for v in x)


def decode(solution,x,ij,geometry):
    kind = solution["kind"]
    ports,i,j,edge = direct(x,ij,geometry,solution["observed"])
    if kind=="zero":
        return np.zeros_like(ports[0])
    if kind=="copy":
        return ports[0]
    gains = unpack(solution["numbers"],GAIN_BITS,SPAN)
    params = solution["parameters"]
    w = parse(params)[:4] if params else np.ones(4)
    z,f = apply_pair(solution["program"],ports,(w[i],w[j]))
    if kind=="table":
        levels = np.r_[gains,gains.mean()][edge]
    elif kind=="typed":
        levels = gains[0]*f
    elif kind=="pooled":
        levels = np.full(len(i),gains[0])
    else:
        raise ValueError(kind)
    return offset(ports,solution["base"])+levels[:,None]*z


def fit(train,select,observe,transfer):
    x,_,ij,g = select
    ports,i,j,edge = direct(x,ij,g,observe)
    y = response(select)
    w = affine(transfer)
    bank = gain_bank(w) if w is not None else []
    records = []
    def entry(kind,k,signal,gain,p,nb,width):
        prog = "" if signal is None else encode_pair(signal,gain)
        numbers = literal(p)
        param = transfer["packet"] if kind=="typed" else ""
        # 3 bits for family, 3 for offset. Program boundaries follow the prefix grammar.
        cost = 3+(3 if prog else 0)+len(prog)+len(numbers)+len(param)
        records.append(dict(kind=kind,base=k,signal=signal,gain=gain,program=prog,numbers=numbers,
                            parameters=param,model=cost,data=int(nb),k=int(width),observed=observe))
    for kind,guess in (("zero",np.zeros_like(y)),("copy",ports[0])):
        bits,rice = lengths(guess[None],y,STEP)
        entry(kind,0,None,None,[],bits[0],rice[0])
    for base,t,_,gram,xy in shortlist(train,observe):
        z = LANG.evaluate(t,*ports)
        def fixed(a):
            return SPAN*quant(a/SPAN,GAIN_BITS)
        table = fixed(xy/gram)
        single = fixed(xy.sum()/gram.sum())
        candidates = [("table",None,table,table),("pooled",None,[single],np.full(len(EDGE),single))]
        for term,f in bank:
            den = gram@(f*f)
            if den<1.e-12:
                continue
            val = fixed((xy@f)/den)
            candidates.append(("typed",term,[val],val*f))
        levels = np.array([row[3] for row in candidates])
        pred = offset(ports,base)+levels[:,edge,None]*z
        bits,rice = lengths(pred,y,STEP)
        for r,(kind,term,p,_) in enumerate(candidates):
            entry(kind,base,t,term,p,bits[r],rice[r])
    def best(price,category=None):
        pool = [r for r in records if category is None or r["kind"]==category]
        return min(pool,key=lambda r:price*r["model"]+r["data"])
    winners = {k:best(1,k) for k in sorted(set(r["kind"] for r in records))}
    for record in winners.values():
        pred = decode(record,x,ij,g)
        score,k = lengths(pred[None],y,STEP)
        assert int(score[0])==record["data"] and int(k[0])==record["k"]
    return dict(best=best(1),double=best(2),by_kind=winners,count=len(records))
