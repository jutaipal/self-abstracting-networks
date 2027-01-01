"""Design-dependent H-ASA matching for sparse two-by-two crosses.

Use disjoint covariate strata only when chronological centering loses over
half the contrast information. Keep time order for replication and serial
diagnostics. The sign calibration needs independent symmetric group scores.
"""
import numpy as np
from scipy.special import gammaincc

from san.guards.kraft import kraft_selection_bits
from .crossed_response import decide_matched, sign_probability


def _groups(x, count, stratify):
    """Split in acquisition order, or deal sorted ranks forward and backward."""
    if not stratify:
        return np.repeat(np.arange(count),np.diff(np.arange(count+1)*len(x)//count))
    ranks = np.arange(len(x)) % (2*count)
    ids = np.empty(len(x), dtype=int)
    ids[np.argsort(x,kind="stable")] = np.minimum(ranks,2*count-1-ranks)
    return ids


def _local(x, count, stratify):
    # Return temperature-centered slopes as linear functions of y.
    g = _groups(x,count,stratify)
    x = x-x.mean()
    size = np.maximum(np.bincount(g,minlength=count),1)
    u = x-(np.bincount(g,x,minlength=count)/size)[g]
    power = np.bincount(g,u*u,minlength=count)
    power[power<=1e-24*(x@x)] = 0.
    return g,u,power


def _design(edges, stratify):
    pieces = []
    for (a,b),count in zip(edges,(12,4,4),strict=True):
        ga,u,p = _local(a[0],count,stratify)
        gb,v,q = _local(b[0],count,stratify)
        total = p+q
        factor = np.divide(1.,total,out=np.zeros(count),where=(p>0)&(q>0))
        pieces.append((ga,u,q*factor,gb,v,p*factor,p*q*factor))
    return pieces


def _information(pieces):
    return float(sum(v[-1].sum() for v in pieces))


def _scores(edges, pieces):
    scores = []
    for ((_,y),(_,z)),(ga,u,w,gb,v,r,info) in zip(edges,pieces,strict=True):
        a = np.bincount(ga,u*(y-y.mean()),minlength=len(info))
        b = np.bincount(gb,v*(z-z.mean()),minlength=len(info))
        scores.append(a*w-b*r)
    return np.concatenate(scores)


def _serial_check(edges):
    """Pooled residual Ljung-Box diagnostic. A pass cannot establish independence."""
    Q,df = 0.,0
    for pair in edges:
        for x,y in pair:
            n = len(x)
            u,v = x-x.mean(),y-y.mean()
            r = v-u*((u@v)/(u@u))
            ss = r@r
            if n<4 or ss<=np.finfo(float).eps*(v@v):
                return None
            lags = np.arange(1,min(n//4,12)+1)
            rho = np.array([r[k:]@r[:-k] for k in lags])/ss
            Q += n*(n+2)*np.sum(rho*rho/(n-lags))
            df += len(lags)
    return float(gammaincc(df/2,Q/2))


def _refine(parts, axis, record):
    result = dict(record, matched=record["accepted"], route="unidentified")
    if not record["identifiable"]:
        return result
    pairs = np.unique(np.column_stack((parts[0][0],parts[0][1])),axis=0)
    shared = int(np.argmax(np.bincount(pairs[:,1-axis].astype(int))))
    edges = []
    for part in parts:
        use = part[1-axis]==shared
        edges.append([(part[2][m],part[3][m]) for m in
                      (use & (part[axis]==0),use & (part[axis]==1))])
    full = sum(record["information"])
    temporal = _information(_design(edges,False))
    result.update(route="time", time_fraction=temporal/full)
    if temporal>=.5*full:
        return result
    design = _design(edges,True)
    stratified = _information(design)
    result["stratified_fraction"] = stratified/full
    if stratified<=temporal:
        return result
    p = sign_probability(_scores(edges,design))
    serial = _serial_check(edges)
    time_ok = record["p_sign"]<=2**(-kraft_selection_bits(4,1))
    balanced_ok = p<=2**-14
    serial_ok = serial is not None and serial>=.001
    accept = record["replicated"] and time_ok and balanced_ok and serial_ok
    result.update(route="stratified", stratified_p=p, serial_p=serial, time_ok=time_ok,
                  stratified_ok=balanced_ok, serial_ok=serial_ok, accepted=bool(accept))
    return result


def decide_stratified(train, screen, confirm, n=2):
    """Opt-in alternative to decide_matched. Same interface and training fits.

    No selection among successful p-values. Partition routing uses only
    assignments and covariates. The 'blocks' field retains the original check.
    """
    parts = (train,screen,confirm)
    call,detail,coeff = decide_matched(*parts,n)
    if call=="unidentified":
        return call, detail, coeff
    result = {k:_refine(parts,i,detail[k]) for i,k in enumerate(("source","detector"))}
    chosen = [k for k,v in result.items() if v["accepted"]]
    return ("both" if len(chosen)==2 else chosen[0] if chosen else "unresolved"),result,coeff


def decide_augmented(train, screen, confirm, n=2):
    """Keep previously detected components. Only fill gaps via stratification.

    Two opportunities on the affected contrast cost one extra bit in a
    union bound, assuming both sign tests are calibrated under the null.
    Evidence from correlated observations remains diagnostic.
    """
    call,detail,coeff = decide_stratified(train,screen,confirm,n)
    if call=="unidentified":
        return call,detail,coeff
    for record in detail.values():
        record["stratified_decision"] = record["accepted"]
        record["accepted"] = record["matched"] or record["accepted"]
    chosen = [k for k,v in detail.items() if v["accepted"]]
    return ("both" if len(chosen)==2 else chosen[0] if chosen else "unresolved"),detail,coeff
