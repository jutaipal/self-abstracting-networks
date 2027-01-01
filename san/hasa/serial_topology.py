"""Optional ordered-data counterparts of ReversibleTopologicalPeeler.

Rows within a series are in time order. A new fold or series starts a new
filter. Generic discovery verifies only on confirmation. The two-history
contrast is a separate, prespecified test and uses all development data.
"""
from itertools import combinations

import numpy as np
from scipy.linalg import toeplitz
from scipy.signal import lfilter
from scipy.special import gammaincc, stdtr

from .topology import ReversibleTopologicalPeeler, DormantRecoveryReport, RecoveredMechanism


def _center(x):
    return x-x.mean()


def _residual(x,y):
    s = x@x
    return y-x*((x@y)/s) if s>0 else y.copy()


def lag_model(r,orders):
    """Training-only Yule-Walker estimates and Gaussian innovation BIC."""
    n = len(r)
    if n<12 or not np.isfinite(r).all() or r@r<=0:
        raise ValueError("Need at least 12 nondegenerate training residuals")
    c = np.array([r[j:]@r[:n-j] for j in range(max(orders)+1)])/n
    best = np.inf
    chosen = None
    for p in orders:
        rhs = c[1:p+1]
        a = np.linalg.solve(toeplitz(c[:p]),rhs) if p else np.empty(0)
        var = c[0]-a@rhs
        if var<=0:
            continue
        score = n*np.log(var)+p*np.log(n)
        if score<best:
            chosen,best = a,score
    if chosen is None:
        raise ValueError("No nonsingular innovation model")
    return chosen


def innovations(x,a):
    """Discard initial lags, re-estimate a separate offset for this segment."""
    if len(x)-len(a)<6:
        raise ValueError("Series too short after lag reset")
    return _center(lfilter(np.r_[1.,-a],[1.],x)[len(a):] if len(a) else x)


def _portmanteau(r):
    n = len(r)
    lags = np.arange(1,min(n//4,12)+1)
    ss = r@r
    if ss<=0:
        return np.inf,len(lags)
    corr = np.array([r[j:]@r[:-j] for j in lags])/ss
    return n*(n+2)*np.sum(corr*corr/(n-lags)),len(lags)


def _slope(segments,a):
    pieces = []
    Q = lags = 0
    for x,y in segments:
        u,v = innovations(x,a),innovations(y,a)
        ss = u@u
        if ss<=0:
            return None
        b = u@v/ss
        r = v-b*u
        q,j = _portmanteau(r)
        Q += q
        lags += j
        pieces.append((ss,b,r@r,len(r)))
    def pooled(rows):
        return sum(s*b for s,b,_,_ in rows)/sum(s for s,*_ in rows)
    slope = pooled(pieces)
    dof = sum(n-1 for *_,n in pieces)-1-len(a)
    rss = sum(e+s*(b-slope)**2 for s,b,e,_ in pieces)
    if dof<=0 or rss<=0:
        return None
    return dict(slope=slope,train=pieces[0][1],later=pooled(pieces[1:]),
                var=rss/(dof*sum(s for s,*_ in pieces)),df=dof,Q=Q,lags=lags)


class SerialTopologicalPeeler(ReversibleTopologicalPeeler):
    """Fixed first-order whitening. The legacy class and defaults are untouched."""
    orders = (1,)

    def _lag(self,x,y):
        r = _residual(_center(x),_center(y))
        return lag_model(r,self.orders)

    def _candidate(self,features,targets,groups):
        # Fit noise after removing this feature in each training series.
        # The product is constructed BEFORE filtering (filtering and
        # multiplication do not commute). Never learn a filter from confirm.
        filters = {}
        results = []
        for fold,(v,r,g) in enumerate(zip(features,targets,groups,strict=True)):
            pieces = []
            for key in np.unique(g):
                select = g==key
                x,y = v[select],r[select]
                if fold==0:
                    if len(x)<12 or np.var(_residual(_center(x),_center(y)))<=0:
                        return None
                    filters[key] = self._lag(x,y)
                a = filters[key]
                if len(x)<len(a)+6:
                    return None
                pieces.append((innovations(x,a),innovations(y,a)))
            xx = sum(x@x for x,y in pieces)
            yy = sum(y@y for x,y in pieces)
            xy = sum(x@y for x,y in pieces)
            if min(xx,yy)<=0:
                return None
            corr = float(np.clip(xy/np.sqrt(xx*yy),-1.,1.))
            results.append(corr)
            if fold==1 and results[0]*corr<=0:
                return None
        # Only confirmation contributes to the significance test.
        df = sum(len(x)-1 for x,y in pieces)-1
        t = corr*np.sqrt(df/max(1.-corr*corr,1e-30))
        q = [_portmanteau(y-x*(xy/xx)) for x,y in pieces]
        serial_p = gammaincc(sum(j for _,j in q)/2,sum(s for s,_ in q)/2)
        return (min(abs(results[0]),abs(results[1])),results[1],corr,
                float(2*stdtr(df,-abs(t))),float(serial_p),tuple(map(len,filters.values())))

    def recover_from_dormant(self,X_train,r_train,X_screen,r_screen,X_confirm,r_confirm,*,
                             retention_budget_B=8,confirm_alpha=.05,
                             include_complementary_pairs=True,max_dormant_for_pairs=24,
                             series=None):
        """Drop-in recovery with optional tuple of series IDs for the three splits.

        Use an independent series per reset. Conditional t p-values are
        approximate under fitted whitening. Inspect serial_diagnostics_.
        """
        if self.mask_ is None:
            raise RuntimeError("Call fit first")
        if retention_budget_B<1 or not 0<confirm_alpha<1:
            raise ValueError("Invalid budget or alpha")
        X = tuple(np.asarray(u,float) for u in (X_train,X_screen,X_confirm))
        y = tuple(np.asarray(r,float).ravel() for r in (r_train,r_screen,r_confirm))
        groups = tuple(np.zeros(len(r),int) for r in y) if series is None else tuple(map(np.asarray,series))
        for m,r,g in zip(X,y,groups,strict=True):
            if m.shape!=(len(r),len(self.mask_)) or g.shape!=r.shape or not len(r):
                raise ValueError("Unaligned observations")
            if not np.isfinite(m).all() or not np.isfinite(r).all():
                raise ValueError("Nonfinite data")
            if g.dtype.kind not in "iu" or not np.array_equal(np.unique(g),np.unique(groups[0])):
                raise ValueError("Need the same integer series labels across splits")
        mu,sd = X[0].mean(axis=0),X[0].std(axis=0)
        z = [(m-mu)/np.where(sd>1e-8,sd,1.) for m in X]
        dormant = list(self.dormant_indices_)
        terms = [("dormant_linear",(j,)) for j in dormant]
        if include_complementary_pairs:
            terms.extend((k,pair) for pair in combinations(dormant[:max_dormant_for_pairs],2)
                         for k in ("dormant_pair_prod","dormant_abs_diff"))
        candidates = []
        self.serial_diagnostics_ = []
        for kind,idx in terms:
            f = [self._eval_dormant_candidate(u,kind,idx) for u in z]
            # Selection depends exclusively on training and screening.
            # Compute validation only after the shortlist has been fixed.
            screen = self._candidate(f[:2],y[:2],groups[:2])
            if screen is not None:
                candidates.append((screen[0],kind,idx,f))
        candidates.sort(key=lambda v:-v[0])
        retained = candidates[:retention_budget_B]
        cutoff = confirm_alpha/max(len(retained),1)
        recovered = []
        for _,kind,idx,f in retained:
            result = self._candidate(f,y,groups)
            if result is None:
                continue
            _,cs,cc,p,serial,orders = result
            ok = bool(cs*cc>0 and p<=cutoff and serial>=.001)
            self.serial_diagnostics_.append(dict(kind=kind,indices=idx,orders=orders,
                                                 p=p,residual_p=serial,accepted=ok))
            if ok:
                recovered.append(RecoveredMechanism(kind,idx,cs,cc,p,cutoff,True))
                for j in idx:
                    self.mask_[j] = True
                    if j in self.dormant_indices_:
                        self.dormant_indices_.remove(j)
        return DormantRecoveryReport(len(dormant),len(retained),retention_budget_B,
                                     confirm_alpha,len(recovered),recovered)

    def crossed_product(self,folds,alpha):
        """Test the single prespecified product in two matched histories.

        Each fold is (binary assignment, covariate, response). The design
        contains separate offsets and one nuisance covariate slope. With
        +1/-1 assignment coding the two slopes on the generated product
        sum to twice its interaction coefficient. This read-only method
        leaves the fitted geometry reusable across interventions.
        """
        if self.mask_ is None or len(self.mask_)!=2 or sorted(self.dormant_indices_)!=[0,1]:
            raise ValueError("Fit two coordinates and reopen them first")
        if len(folds)!=3 or not 0<alpha<1:
            raise ValueError("Need three development periods and positive alpha below one")
        series = [[],[]]
        for group,x,y in folds:
            if group.dtype.kind not in "iu" or group.shape!=x.shape or x.shape!=y.shape or x.ndim!=1:
                raise ValueError("Invalid product input")
            if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isin(group,[0,1]).all():
                raise ValueError("Expected finite values and binary indices")
            product = self._eval_dormant_candidate(np.column_stack([1.-2.*group,x]),
                                                   "dormant_pair_prod",(0,1))
            for k in (0,1):
                m = group==k
                series[k].append((product[m],y[m]))
        unsupported = dict(identified=False,accepted=False)
        fits,coeff = [],[]
        for history in series:
            x,y = history[0]
            if (len(x)<12 or np.var(x)<=0 or np.var(_residual(_center(x),_center(y)))<=0
                    or any(len(v)<6+max(self.orders) for v,_ in history[1:])):
                return unsupported
            a = self._lag(x,y)
            fit = _slope(history,a)
            if fit is None:
                return unsupported
            fits.append(fit)
            coeff.append(a.tolist())
        def total(name):
            return sum(v[name] for v in fits)
        var = total("var")
        df = var**2/sum(v["var"]**2/v["df"] for v in fits)
        t = total("slope")/np.sqrt(var)
        p = float(2*stdtr(df,-abs(t)))
        serial = float(gammaincc(total("lags")/2,total("Q")/2))
        consistent = total("train")*total("later")>0
        return dict(identified=True,accepted=bool(consistent and p<=alpha and serial>=.001),
                    coefficients=coeff,orders=list(map(len,coeff)),alpha=float(alpha),
                    delta=float(total("slope")),train_delta=float(total("train")),
                    later_delta=float(total("later")),consistent=bool(consistent),
                    t=float(t),df=float(df),p=p,residual_p=serial)


class AdaptiveTopologicalPeeler(SerialTopologicalPeeler):
    """Allow white noise and higher-order dependence on the same BIC scale."""
    orders = (0,1,2,4)
