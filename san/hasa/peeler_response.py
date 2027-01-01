"""Additive H-ASA adapter for two binary assignment axes and three histories."""
import numpy as np

from .innovation_response import TERMS, decide_innovations, label, selected
from .serial_topology import AdaptiveTopologicalPeeler, SerialTopologicalPeeler

STRICT = 2.**-16
SCARCE = 2.**-12


def _inputs(parts):
    if len(parts)!=3:
        raise ValueError("Expected three development folds")
    pairs = {k:[] for k in TERMS}
    cells = None
    for s,d,x,y in parts:
        if any(u.ndim!=1 or len(u)!=len(x) for u in (s,d,x,y)):
            raise ValueError("Unaligned inputs")
        if any(a.dtype.kind not in "iu" or not np.isin(a,[0,1]).all() for a in (s,d)):
            raise ValueError("Expected two binary assignment indices")
        code = 2*s.astype(int)+d.astype(int)
        occupied = tuple(np.flatnonzero(np.bincount(code,minlength=4)))
        if len(occupied)!=3 or cells is not None and cells!=occupied:
            raise ValueError("Need the same three occupied cells")
        cells = occupied
        for axis,term in enumerate(TERMS):
            a,b = (s,d) if axis==0 else (d,s)
            shared, = np.flatnonzero([len(np.unique(a[b==j]))==2 for j in (0,1)])
            m = b==shared
            pairs[term].append((a[m],x[m],y[m]))
    return pairs


def _information(folds):
    ss = np.zeros(2)
    for a,x,_ in folds:
        for i in (0,1):
            u = x[a==i]
            ss[i] += len(u)*np.var(u)
    return float(ss[0]*ss[1]/ss.sum()) if min(ss)>0 else 0.


def combine(baseline,other):
    if "unidentified" in (baseline,other):
        return "unidentified"
    return label({k:selected(baseline,k) or selected(other,k) for k in TERMS})


class CrossingPeelers:
    """Reuse training geometry only on the same schedule, never across outcomes."""
    def __init__(self,parts):
        pairs = _inputs(parts)
        self.design = {k:[(a.copy(),x.copy()) for a,x,_ in folds] for k,folds in pairs.items()}
        self.information = {k:_information(folds) for k,folds in pairs.items()}
        self.alpha = {k:(SCARCE if 4*v<max(self.information.values()) else STRICT)
                      for k,v in self.information.items()}
        self.models = {}
        for name,cls in (("fixed",SerialTopologicalPeeler),("adaptive",AdaptiveTopologicalPeeler)):
            self.models[name] = {}
            for k,folds in pairs.items():
                a,x,_ = folds[0]
                sample = np.linspace(0,len(x)-1,min(96,len(x)),dtype=int)
                model = cls().fit(np.column_stack([a[sample],x[sample]]))
                for mid in list(model.signal_components_):
                    if not model.unpeel(mid):
                        raise AssertionError("Could not reopen a manifold")
                np.testing.assert_allclose(model.reconstruct(),model.X_std_train_,atol=1e-10)
                self.models[name][k] = model

    def evaluate(self,parts,methods=("fixed","adaptive")):
        pairs = _inputs(parts)
        for k,folds in pairs.items():
            for (a,x,_),(b,z) in zip(folds,self.design[k],strict=True):
                if not (np.array_equal(a,b) and np.array_equal(x,z)):
                    raise ValueError("Create a new fit for a different design")
        calls,details = {},{}
        for name in methods:
            tests = {k:m.crossed_product(pairs[k],self.alpha[k]) for k,m in self.models[name].items()}
            details[name] = tests
            calls[name] = label({k:v["accepted"] for k,v in tests.items()})
            calls[name+"_strict"] = label({k:v["accepted"] and v["p"]<=STRICT for k,v in tests.items()})
        return calls,details


def decide_with_peeler(train,screen,confirm,*,cache=None):
    """Opt in to additional adaptive proposals. Keep the original predictions."""
    base,prior,coef = decide_innovations(train,screen,confirm)
    if base=="unidentified":
        return base,{},coef
    parts = train,screen,confirm
    engine = CrossingPeelers(parts) if cache is None else cache
    calls,diagnostics = engine.evaluate(parts)
    return combine(base,calls["adaptive"]),dict(baseline=base,prior=prior,peelers=calls,
        evidence=diagnostics,information=engine.information,alpha=engine.alpha),coef
