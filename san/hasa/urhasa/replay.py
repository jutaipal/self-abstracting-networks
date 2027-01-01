"""An opt-in urHASA inverse for anonymous, imperfect capture actions.

Observation model: the signed gain is twice the drop in paired disagreement.
Each action has a fixed success rate across its footprint, independent across
attempts. No label, count of arms, hidden order or rate is passed to infer().
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations
from math import isqrt
from operator import add, sub, mul, truediv

from .terms import Language, Op
from .writer import UrHASA, Writer


def _basis(i):
    return tuple(int(i == j) for j in range(7))


def _language(names, rows):
    ops = tuple(Op(n,0,lambda r=r: r) for n,r in zip(names,rows))
    return Language("products", ops + (
        Op("mul",2,lambda a,b: tuple(map(add,a,b))),
        Op("div",2,lambda a,b: tuple(map(sub,a,b)))))


@lru_cache(maxsize=1)
def inverse():
    """Bidirectional search on free Laurent monomials, with two spare ports."""
    latent = _language(("qi","qj","wi","wj","wij"), [_basis(i) for i in range(5)])
    # G = single gain, H = two single gains minus the pair gain.
    observed = _language(("gi","gj","hii","hjj","hij"), [
        (1,0,1,0,0,0,0),(0,1,0,1,0,0,0),(2,0,1,0,0,0,0),
        (0,2,0,1,0,0,0),(1,1,0,0,1,0,0)])
    def ports(n):
        return tuple(_basis(5+i) for i in range(n))
    fit = UrHASA.fit(latent,observed,symbols=ports,max_ops=9,budget=30000,rounds=0)
    fit.require_total()
    return Writer.decode(fit.forward.encode(),latent,observed,symbols=ports)


def probes(size):
    """Request the raw settings used in the synthesized inverse."""
    if not isinstance(size,int) or size < 2:
        raise ValueError("need at least two controls")
    words = {()}
    def visit(rule,i,j):
        op,*args = rule
        if args:
            for child in args:
                visit(child,i,j)
        else:
            key = tuple(i if c=="i" else j for c in op[1:])
            words.add(key)
            words.update((k,) for k in key)
    for i,j in combinations(range(size),2):
        for key in ("qi","qj","wi","wj","wij"):
            visit(inverse().rules[key],i,j)
    return sorted(words,key=lambda x:(len(x),x))


def _eval(t, env):
    if len(t)==1:
        return env[t[0]]
    op = {"mul":mul,"div":truediv}[t[0]]
    return op(_eval(t[1],env),_eval(t[2],env))


class _Undecided(Exception):
    """A scientific outcome, reported explicitly to the caller."""


class _Interval:
    """Exact rational endpoints. Product and quotient inputs are nonnegative."""
    def __init__(self, lo, hi):
        if hi < lo:
            raise _Undecided("inconsistent bounds")
        self.lo, self.hi = F(lo), F(hi)

    def clipped(self):
        return _Interval(max(0,self.lo),min(1,self.hi))

    def __mul__(self,other):
        if min(self.lo,other.lo)<0:
            raise ValueError("negative factor")
        return _Interval(self.lo*other.lo,self.hi*other.hi)

    def __truediv__(self,other):
        if self.lo<0:
            raise ValueError("negative numerator")
        if other.lo<=0:
            raise _Undecided("insufficient gain")
        return _Interval(self.lo/other.hi,self.hi/other.lo)

    def __sub__(self,other):
        return _Interval(self.lo-other.hi,self.hi-other.lo)

    def zero(self,floor):
        # Separate zero from a positive mass of at least floor.
        if self.hi < 0 or (self.lo>0 and self.hi<floor):
            raise _Undecided("inconsistent mass floor")
        if self.hi==0 or self.hi<floor:
            return True
        if self.lo>0:
            return False
        raise _Undecided("unresolved contrast")


def graph(le, separate):
    """Strict covers, refusing to invent a named split under ties or crossing."""
    nodes = range(len(le))
    for i,j in combinations(nodes,2):
        if le[i][j] and le[j][i]:
            raise _Undecided("equivalent handles")
        if le[i][j] or le[j][i]:
            if separate[i][j]:
                raise _Undecided("inconsistent relations")
        elif not separate[i][j]:
            raise _Undecided("crossing footprints")
    if not all(le[i][k] for i in nodes for j in nodes for k in nodes
               if le[i][j] and le[j][k]):
        raise _Undecided("nontransitive")
    parent = []
    for i in nodes:
        above = [j for j in nodes if j!=i and le[i][j]]
        covers = [j for j in above if all(k==j or not le[k][j] for k in above)]
        if len(covers)>1:
            raise _Undecided("multiple parents")
        parent.append(covers[0] if covers else -1)
    if parent.count(-1)!=1:
        raise _Undecided("forest")
    root = parent.index(-1)
    while parent.count(root)==1:
        root = parent.index(root)
    if not parent.count(root):
        raise _Undecided("no fork")
    return parent, root, [i for i in nodes if parent[i]==root]


def infer(size, counts, n, *, floor=F(1,16), perfect=False, width=None):
    """counts maps sorted action tuples to paired mismatch counts.
    Set floor=0 to forbid relying on a lower bound on positive mass.
    width in raw count units, default ceil(sqrt(8n)). perfect is an ablation.
    """
    if not isinstance(n,int) or n<=0 or not 0<=floor<=1:
        raise ValueError("invalid bounds")
    if width is None:
        width = isqrt(8*n-1)+1
    if not isinstance(width,int) or width<0:
        raise ValueError("bad count radius")
    if any(not isinstance(v,int) or not 0<=v<=n for v in counts.values()):
        raise ValueError("invalid counts")
    if any(k not in counts for k in probes(size) if not
           (perfect and len(k)==2 and k[0]==k[1])):
        return {"status":"missing measurements"}
    try:
        return _fit(size, counts, n, F(floor), perfect, width)
    except _Undecided as reason:
        return {"status":str(reason)}


def _fit(size,c,n,floor,perfect,width):
    nodes = range(size)
    pairs = list(combinations(nodes,2))
    rules = inverse().rules
    def band(delta,terms):
        return _Interval(F(2*(delta-terms*width),n),F(2*(delta+terms*width),n)).clipped()
    g = [band(c[()]-c[i,],2) for i in nodes]
    def joint(i,j):
        return band(c[()]-c[i,]-c[j,]+c[i,j],4)
    diag = [joint(i,i) for i in nodes] if not perfect else g
    q,w = [],[]
    for i in nodes:
        env = {"gi":g[i], "hii":diag[i]}
        q.append(_eval(rules["qi"],env).clipped() if not perfect else _Interval(1,1))
        w.append(_eval(rules["wi"],env).clipped() if not perfect else g[i])
        if w[i].lo<=0:
            raise _Undecided("inactive or uncertain")
    le = [[i==j for j in nodes] for i in nodes]
    separate = [[False]*size for _ in nodes]
    for i,j in pairs:
        h = joint(i,j)
        env = {"gi":g[i],"gj":g[j],"hii":diag[i],"hjj":diag[j],"hij":h}
        overlap = _eval(rules["wij"],env).clipped() if not perfect else h
        separate[i][j] = separate[j][i] = overlap.zero(floor)
        # Factor before interval evaluation to avoid charging q_i twice.
        for a,b in ((i,j),(j,i)):
            diff = ((g[a]-h/q[b]).clipped()/q[a]).clipped()
            le[a][b] = diff.zero(floor)
    parent,root,arms = graph(le,separate)
    gap = w[root]
    for i in arms:
        gap = gap-w[i]
    gap = gap.clipped()
    try:
        extra = "zero" if gap.zero(floor) else "positive"
    except _Undecided as reason:
        if str(reason)!="unresolved contrast":
            raise
        extra = "undecided"
    def aslist(xs):
        return [[float(x.lo),float(x.hi)] for x in xs]
    return dict(status="ok",parent=parent,root=root,arms=arms,q=aslist(q),w=aslist(w),
                residual=aslist([gap])[0],extra=extra)


def predict_triples(fit):
    """Plug-in forecast using fitted bands and nesting. No triple data."""
    if fit["status"]!="ok":
        raise ValueError("unresolved boundary")
    p = fit["parent"]
    q,w = ([sum(x)/2 for x in fit[k]] for k in ("q","w"))
    def ancestors(i):
        while i!=-1:
            yield i
            i = p[i]
    chains = [set(ancestors(i)) for i in range(len(p))]
    def shared(group):
        return next((w[i] for i in group if chains[i].issuperset(group)),0.)
    predictions = {}
    for i,j,k in combinations(range(len(p)),3):
        gain = sum(q[a]*w[a] for a in (i,j,k))
        gain -= sum(q[a]*q[b]*shared((a,b)) for a,b in ((i,j),(i,k),(j,k)))
        gain += q[i]*q[j]*q[k]*shared((i,j,k))
        predictions[i,j,k] = max(0.,min(.5,(1-gain)/2))
    return predictions


def nested(size, counts, n, *, width=None):
    """Alternative without a mass floor. Assume nonempty, distinct capture
    sets are nested or disjoint. Use only strictly positive region witnesses.
    A proposed boundary is conditional on this assumption, not a test of it.
    """
    if not isinstance(n,int) or n<=0:
        raise ValueError("invalid sample count")
    if width is None:
        width = isqrt(8*n-1)+1
    if not isinstance(width,int) or width<0:
        raise ValueError("bad count radius")
    if any(not isinstance(v,int) or not 0<=v<=n for v in counts.values()):
        raise ValueError("invalid counts")
    if any(w not in counts for w in probes(size)):
        return {"status":"missing measurements"}
    # Common positive scale factors cancel in the product comparisons.
    nodes = range(size)
    c = counts
    g = [c[()]-c[i,] for i in nodes]
    h = [c[()]-2*c[i,]+c[i,i] for i in nodes]
    if min(g)<=2*width or min(h)<=4*width:
        return {"status":"insufficient gain"}
    if any(h[i]-4*width>g[i]+2*width for i in nodes):
        return {"status":"inconsistent rate"}
    le = [[i==j for j in nodes] for i in nodes]
    separate = [[False]*size for _ in nodes]
    for i,j in combinations(nodes,2):
        shared = c[()]-c[i,]-c[j,]+c[i,j]
        if shared + 4*width < 0:
            return {"status":"negative overlap"}
        def unique(a,b):
            return ((g[a]-2*width)*(h[b]-4*width) >
                    (g[b]+2*width)*(shared+4*width))
        seen = [shared>4*width,unique(i,j),unique(j,i)]
        if all(seen):
            return {"status":"crossing footprints"}
        if sum(seen)<2:
            return {"status":"unresolved contrast"}
        separate[i][j] = separate[j][i] = not seen[0]
        le[i][j],le[j][i] = not seen[1],not seen[2]
    try:
        parent,root,arms = graph(le,separate)
    except _Undecided as reason:
        return {"status":str(reason)}
    return dict(status="ok",parent=parent,root=root,arms=arms)
