"""Optional conditional slope checks for H-ASA three-edge crossings.

The Welch and residual diagnostics are approximate under estimated filtering.
Time order on each edge must be retained. No test outcomes are inputs.
"""
from copy import copy
import numpy as np
from scipy.special import gammaincc, stdtr

from .stratified_response import decide_augmented

TERMS = ("source", "detector")


def selected(label, term):
    return label in (term, "both")


def label(flags):
    names = [k for k in TERMS if flags[k]]
    return "both" if len(names)==2 else names[0] if names else "unresolved"


def _series(folds):
    raw = []
    lag = power = 0.
    for x,y in folds:
        if len(x)<6:
            return None
        x,y = x-x.mean(),y-y.mean()
        if x@x<=0:
            return None
        b = float((x@y)/(x@x))
        raw.append((x,y,b))
        r = y-b*x
        lag += r[1:]@r[:-1]
        power += r[:-1]@r[:-1]
    if power<=0:
        return None
    rho = float(np.clip(lag/power,-.995,.995))
    filtered = []
    Q = df = 0
    for x,y,_ in raw:
        if abs(rho)>=.2:
            x,y = x[1:]-rho*x[:-1], y[1:]-rho*y[:-1]
            x,y = x-x.mean(), y-y.mean()
        ss = x@x
        if ss<=0:
            return None
        b = (x@y)/ss
        r = y-b*x
        rss = r@r
        if rss<=0:
            return None
        n = len(x)
        lags = np.arange(1,min(n//4,12)+1)
        corr = np.array([r[j:]@r[:-j] for j in lags])/rss
        Q += n*(n+2)*np.sum(corr*corr/(n-lags))
        df += len(lags)
        filtered.append((ss,b,rss,n))
    info = sum(s for s,_,_,_ in filtered)
    slope = sum(s*b for s,b,_,_ in filtered)/info
    error = sum(rss+s*(b-slope)**2 for s,b,rss,_ in filtered)
    dof = sum(n-1 for *_,n in filtered)-1
    return dict(slope=float(slope),variance=float(error/(dof*info)),dof=dof,
                local=np.array([b for _,b,_,_ in filtered]),raw=raw[0][2],
                rho=rho,Q=float(Q),lags=df)


def _comparison(a,b):
    if a is None or b is None or min(a["variance"],b["variance"])<=0:
        return dict(eligible=False,keep=False,identified=False)
    var = a["variance"]+b["variance"]
    df = var**2/(a["variance"]**2/a["dof"]+b["variance"]**2/b["dof"])
    delta = a["slope"]-b["slope"]
    z = delta/np.sqrt(var)
    p = float(2*stdtr(df,-abs(z)))
    serial = float(gammaincc((a["lags"]+b["lags"])/2,(a["Q"]+b["Q"])/2))
    high = max(abs(a["rho"]),abs(b["rho"]))>.5
    old_delta = a["raw"]-b["raw"]
    keep = not high or (p<=.01 and delta*old_delta>0)
    diffs = a["local"]-b["local"]
    stable = bool(np.all(diffs*delta>0))
    add = p<=2.**-16 and stable and serial>=.001
    return dict(identified=True,slopes=[a["slope"],b["slope"]],raw_delta=old_delta,
                differences=diffs.tolist(),rho=[a["rho"],b["rho"]],t=float(z),df=df,p=p,
                serial_p=serial,stable=stable,keep=bool(keep),eligible=bool(add))


def evidence(parts):
    """Pool within-assignment differences only after resetting each split."""
    if len(parts)!=3:
        raise ValueError("Expected train, screen and confirmation")
    keys = None
    slices = []
    for s,d,x,y in parts:
        if not all(a.ndim==1 and len(a)==len(x) for a in (s,d,x,y)):
            raise ValueError("Unaligned observations")
        if not np.isfinite(y).all() or not np.isfinite(x).all():
            raise ValueError("Nonfinite observations")
        if any(a.dtype.kind not in "iu" or a.min()<0 or a.max()>1 for a in (s,d)):
            raise ValueError("Expected two binary assignment indices")
        code = 2*s.astype(int)+d.astype(int)
        cells = tuple(np.flatnonzero(np.bincount(code,minlength=4)))
        if len(cells)!=3 or (keys is not None and cells!=keys):
            return {}
        keys = cells
        slices.append({k:(x[m],y[m]) for k in keys for m in (code==k,)})
    estimates = {k:_series([p[k] for p in slices]) for k in keys}
    result = {}
    for axis,term in enumerate(TERMS):
        stride = 2-axis
        k, = [j for j in keys if j&stride==0 and j+stride in keys]
        result[term] = _comparison(estimates[k],estimates[k+stride])
        result[term]["shared"] = int(k if axis==0 else k//2)
    return result


def decide_from_prior(prior, stats, *, guard=True, additions=True, proposals=None):
    if prior=="unidentified" or not stats:
        return "unidentified"
    flags = {}
    for k in TERMS:
        v = stats[k]
        if selected(prior,k):
            flags[k] = v["keep"] or not guard
        else:
            flags[k] = additions and v["eligible"] and (proposals is None or proposals[k])
    return label(flags)


def decide_innovations(train,screen,confirm,n=2):
    """Same inputs and prediction coefficients as the previous assignment API."""
    prior,_,coef = decide_augmented(train,screen,confirm,n)
    if prior=="unidentified":
        return prior,{},coef
    stats = evidence([train,screen,confirm])
    return decide_from_prior(prior,stats),dict(prior=prior,contrasts=stats),coef


class PeelerComparison:
    """Train-only covariate topology, then native residual interaction recovery.

    Use a separate instance for each training design. Only the two known input
    coordinates are supplied. A repeated run never inherits recovered labels.
    """
    def __init__(self,train,stats):
        from .topology import ReversibleTopologicalPeeler
        self.peelers = {}
        self.geometry = {}
        for axis,k in enumerate(TERMS):
            X,_ = self._input(train,axis,stats[k]["shared"])
            sample = X[np.linspace(0,len(X)-1,min(96,len(X)),dtype=int)]
            model = ReversibleTopologicalPeeler().fit(sample)
            geometry = [m.to_dict() for m in model.manifolds_]
            np.testing.assert_allclose(model.reconstruct(),model.X_std_train_,atol=1e-10)
            before = list(model.dormant_indices_)
            for mid in list(model.signal_components_):
                if not model.unpeel(mid):
                    raise AssertionError("Failed to restore manifold")
            np.testing.assert_allclose(model.reconstruct(),model.X_std_train_,atol=1e-10)
            if sorted(model.dormant_indices_)!=[0,1]:
                raise AssertionError("Missing input after reopening")
            self.peelers[k] = model
            self.geometry[k] = dict(rows=len(sample),manifolds=geometry,dormant=before,
                                    reopened=list(model.dormant_indices_))

    @staticmethod
    def _input(part,axis,shared):
        m = part[1-axis]==shared
        index,x,y = [part[j][m] for j in (axis,2,3)]
        X = np.column_stack((index,x))
        size = np.bincount(index,minlength=2)
        if min(size)==0:
            raise ValueError("Both histories required")
        u = x-(np.bincount(index,x)/size)[index]
        v = y-(np.bincount(index,y)/size)[index]
        if u@u<=0:
            raise ValueError("No temperature variation")
        return X,v-u*((u@v)/(u@u))

    def recover(self,parts,stats):
        if len(parts)!=3:
            raise ValueError("Expected three development splits")
        result = {}
        for axis,k in enumerate(TERMS):
            model = copy(self.peelers[k])
            model.dormant_indices_ = list(model.dormant_indices_)
            model.mask_ = model.mask_.copy()
            inputs = [v for p in parts for v in self._input(p,axis,stats[k]["shared"])]
            report = model.recover_from_dormant(*inputs,retention_budget_B=4,confirm_alpha=.05)
            result[k] = dict(product=any(r.kind=="dormant_pair_prod" for r in report.recovered),
                             report=report.to_dict())
        return result
