"""Optional revision of gate programs discovered by san.hasa.contradiction.

A library is immutable. Learn a new version from independently checked programs,
then start fresh sessions. The experimenter supplies bounds and returns readings.
No simulator or true gate is available to the search or acquisition functions.
"""
from dataclasses import dataclass
import math
import numpy as np

from .contradiction import Discovery

OPS = ("square", "cube", "fold", "wave")
LITERALS = tuple(k for k in range(-8,9) if k)


def _feature(op,t):
    if op=="square":
        return t*t
    if op=="cube":
        return t*t*t
    if op=="fold":
        return np.abs(t-.5)/2
    if op=="wave":
        return np.sin(2*np.pi*t)/(2*np.pi)
    raise ValueError("unknown primitive")


@dataclass(frozen=True)
class Gate:
    """An endpoint-preserving map, optionally applied twice with a tied literal."""
    op: str = "id"
    k: int = 0
    depth: int = 1

    def __post_init__(self):
        if self.op=="id" and self.depth==1 and self.k==0:
            return
        if (self.op not in OPS or self.k not in LITERALS or self.depth not in (1,2)
                or (self.op=="cube" and self.k < -4)):
            raise ValueError("invalid or nonmonotone gate program")

    def __call__(self,b):
        if self.op=="id":
            return b
        z = b
        for _ in range(self.depth):
            # Subtract the chord of a generated feature. All old endpoint
            # observations are invariant to this operation, for any coefficient.
            chord = (1-z)*_feature(self.op,0.) + z*_feature(self.op,1.)
            z = z + (self.k/8.)*(_feature(self.op,z)-chord)
        return z


@dataclass(frozen=True)
class SearchLanguage:
    """At most one reusable production, carrying a replaceable parameter slot."""
    macro: str | None = None

    def __post_init__(self):
        if self.macro is not None and self.macro not in OPS:
            raise ValueError("unknown production")

    def compile(self, mode="learned"):
        if mode not in ("old","flat","learned","full"):
            raise ValueError("unknown search mode")
        programs = [Gate()]
        if mode=="old":
            return tuple(programs)
        for op in OPS:
            for k in LITERALS:
                if op=="cube" and k < -4:
                    continue  # smallest derivative of t+a(t^3-t) would be negative
                programs.append(Gate(op,k))
                if mode=="full" or (mode=="learned" and self.macro==op):
                    programs.append(Gate(op,k,2))
        return tuple(programs)

    def encode(self, programs):
        """Conditional prefix message given number of one-step traces and decoder."""
        header = "0" if self.macro is None else "1"+format(OPS.index(self.macro),"02b")
        parts = [header]
        for g in programs:
            if g.op=="id":
                parts.append("0")
                continue
            if self.macro==g.op:
                code = "10" if g.depth==1 else "110"
            else:
                # Unfold a non-dictionary double call explicitly.
                if self.macro is None:
                    code = ("10" if g.depth==1 else "11")+format(OPS.index(g.op),"02b")
                else:
                    code = ("1110" if g.depth==1 else "1111")+format(OPS.index(g.op),"02b")
            parts.append(code+format(LITERALS.index(g.k),"04b"))
        return "".join(parts)

    @classmethod
    def decode(cls, bits, n):
        i = 0
        def take(size):
            nonlocal i
            part = bits[i:i+size]
            if len(part)!=size or set(part)-set("01"):
                raise ValueError("invalid message")
            i += size
            return int(part,2)
        language = cls(OPS[take(2)] if take(1) else None)
        result = []
        for _ in range(n):
            if not take(1):
                result.append(Gate())
                continue
            if language.macro is None:
                depth = 1+take(1)
                op = OPS[take(2)]
            elif not take(1):
                depth,op = 1,language.macro
            elif not take(1):
                depth,op = 2,language.macro
            else:
                depth,op = 1+take(1),OPS[take(2)]
            result.append(Gate(op,LITERALS[take(4)],depth))
        if i!=len(bits) or language.encode(result)!=bits:
            raise ValueError("trailing data or noncanonical code")
        return language, tuple(result)

    @classmethod
    def abstract(cls, checked):
        """Factor common syntax across different literals, including definition cost."""
        checked = tuple(checked)
        options = [cls()]
        for op in OPS:
            if len({g.k for g in checked if g.op==op}) >= 2:
                options.append(cls(op))
        return min(options,key=lambda lang:len(lang.encode(checked)))


@dataclass(frozen=True)
class Hypothesis:
    rival: int
    gate: Gate


@dataclass(frozen=True)
class Experiment:
    settings: tuple
    kind: str
    considered: int
    score: float
    radius: float | None = None
    guaranteed_split: bool = False


class RevisionSession:
    """Open a closed list of original rivals to executable gate rewrites.

    The original rivals always remain in the initial version space. Only
    observations remove candidates. A singleton needs a separate attempt to
    falsify it. 'confirmed' is relative to this model class and error bound.
    """
    def __init__(self, discovery: Discovery, bounds, *, language=SearchLanguage(),
                 mode="learned", seed=0, budget=512, random_design=False):
        self.discovery = discovery
        self.box = np.array(bounds,dtype=float,copy=True)
        if (self.box.shape!=(discovery.dimensions+1,2) or
                not np.isfinite(self.box).all() or (self.box[:,0]>self.box[:,1]).any()
                or np.any((self.box[1:]<0)|(self.box[1:]>1))):
            raise ValueError("invalid experimental bounds")
        if not isinstance(budget,int) or budget<1:
            raise ValueError("budget must be a positive integer")
        self.budget = budget
        self.random_design = random_design
        self.rng = np.random.default_rng(seed)
        self.library = language
        gates = language.compile(mode)
        self.pool = tuple(Hypothesis(i,g) for i in range(len(discovery.rivals)) for g in gates)
        self.archive = self.pool
        self.history = []
        self.pending = None
        self.confirmed = False
        self.evaluations = 0

    @property
    def status(self):
        if not self.pool:
            return "incompatible" if self.archive else "no_base"
        if len(self.pool)>1:
            return "ambiguous"
        return "confirmed" if self.confirmed else "provisional"

    @property
    def solution(self):
        return self.pool[0] if self.status=="confirmed" else None

    def _points(self,settings):
        z = np.asarray(settings,dtype=float)
        if (z.ndim!=2 or z.shape[1]!=len(self.box) or not len(z)
                or not np.isfinite(z).all() or (z<self.box[:,0]).any() or (z>self.box[:,1]).any()):
            raise ValueError("settings outside the experimental domain")
        return z

    @staticmethod
    def _evaluate(r,x,b):
        return r.graph.eval_batch(np.column_stack((x,b)))

    def predictions(self,settings,programs=None):
        z = self._points(settings)
        programs = self.pool if programs is None else tuple(programs)
        if not programs:
            raise ValueError("no programs to evaluate")
        links = {}
        for j,h in enumerate(programs):
            links.setdefault(h.rival,[]).append((j,h.gate))
        result = np.empty((len(z),len(programs)))
        for index,items in links.items():
            rival = self.discovery.rivals[index]
            b = rival.control(z[:,1:])
            warped = np.stack([g(b) for _,g in items])
            y = self._evaluate(rival,np.tile(z[:,0],len(items)),warped.ravel())
            result[:,[j for j,_ in items]] = y.reshape(warped.shape).T
        if not np.isfinite(result).all():
            raise ArithmeticError("non-finite trial predictions")
        return result

    @staticmethod
    def _separation(pred,radius):
        # Prefer a setting with few close pairs, then a large smallest gap.
        # Only adjacent predictions in sorted order need checking for full separation.
        delta = np.diff(np.sort(pred,axis=1),axis=1)
        minimum = delta.min(axis=1)
        return (np.sum(delta>2*radius,axis=1) + np.sum(delta>radius,axis=1)
                + np.mean(delta/(delta+max(radius,1e-14)),axis=1)
                + minimum/(1+minimum))

    def _challenge(self,z,anchored=False):
        # Challenge even a previously unique solution. Prefer points sensitive
        # to a local gate perturbation that leaves the endpoints unchanged.
        h, = self.pool
        r = self.discovery.rivals[h.rival]
        t = h.gate(r.control(z[:,1:]))
        dx = .25*t*(1-t)
        if anchored:
            # Generate two shadow programs that exactly reproduce the survivor
            # on every prior query and both endpoints. Each factor has modulus
            # <= 1 on [0,1]. These are probes, not additions to the fitted pool.
            past = np.array([point for point,_,_ in self.history])
            for a in h.gate(r.control(past[:,1:])):
                dx *= (t-a)/max(a,1-a)
        return abs(self._evaluate(r,z[:,0],t+dx)-self._evaluate(r,z[:,0],t-dx))

    def propose(self, radius, *, feasible=None):
        radius = float(radius)
        if not math.isfinite(radius) or radius<0:
            raise ValueError("invalid measurement radius")
        return self._propose(radius, feasible, None)

    def propose_ladder(self, radii, *, feasible=None):
        """Prefer the coarsest radius giving guaranteed progress on the sampled settings.

        A sorted adjacent gap > 2r prevents any reading from keeping both sides.
        If even the finest instrument has no such gap, report a heuristic proposal
        at that radius. Use the finest instrument for the final falsification.
        """
        levels = sorted({float(x) for x in radii},reverse=True)
        if not levels or not all(math.isfinite(e) and e>=0 for e in levels):
            raise ValueError("invalid precision ladder")
        if self.random_design:
            raise ValueError("precision selection requires scored settings")
        return self._propose(levels[-1], feasible, levels)

    def propose_counterexample(self, radius, *, feasible=None):
        """Try to break an already confirmed law with history-dependent alternatives."""
        if self.status!="confirmed":
            raise ValueError("need a confirmed program")
        e = float(radius)
        if not math.isfinite(e) or e<0 or self.random_design:
            raise ValueError("a valid radius and scored design are required")
        return self._propose(e,feasible,[e],anchored=True)

    def _propose(self, radius, feasible, levels, anchored=False):
        if self.pending is not None:
            raise ValueError("record the pending result first")
        if not anchored and self.status not in ("ambiguous","provisional"):
            return None
        points = self.rng.uniform(*self.box.T,size=(self.budget,len(self.box)))
        if feasible is not None:
            mask = np.asarray(feasible(points.copy()))
            if mask.dtype!=bool or mask.shape!=(len(points),):
                raise ValueError("invalid feasibility mask")
            points = points[mask]
        for previous,_,_ in self.history:
            points = points[np.any(points!=previous,axis=1)]
        if not len(points):
            return None
        kind = "challenge" if len(self.pool)==1 else "separate"
        considered = len(points)
        guaranteed = False
        if self.random_design:
            points = points[:1]
            scores = np.zeros(1)
        elif kind=="challenge":
            scores = self._challenge(points,anchored)
            self.evaluations += 2*len(points)
        else:
            pred = self.predictions(points)
            self.evaluations += pred.size
            if levels is not None:
                largest = np.diff(np.sort(pred,axis=1),axis=1).max(axis=1)
                for e in levels:
                    ok = largest>2*e
                    if ok.any():
                        radius,guaranteed = e,True
                        pred,points = pred[ok],points[ok]
                        break
            scores = self._separation(pred,radius)
        if not np.isfinite(scores).all():
            raise ArithmeticError("invalid design score")
        j = int(np.argmax(scores))
        if not self.random_design and scores[j]<=0:
            return None
        self.pending = Experiment(tuple(map(float,points[j])),kind,1 if self.random_design else considered,
                                  float(scores[j]),radius if levels is not None else None,guaranteed)
        return self.pending

    def record(self, settings, value, radius):
        """Log a prior measurement or answer the latest proposed query."""
        point = self._points(np.asarray(settings,dtype=float)[None,:])
        y,e = float(value),float(radius)
        if not math.isfinite(y) or not math.isfinite(e) or e<0:
            raise ValueError("invalid observation or radius")
        pending = self.pending
        if pending is not None and not np.array_equal(point[0],pending.settings):
            raise ValueError("observation does not match proposal")
        if pending is not None and pending.radius is not None and e!=pending.radius:
            raise ValueError("observation radius does not match the precision request")
        if not self.pool:
            raise ValueError("no candidates for another observation")
        yhat = self.predictions(point)[0]
        self.evaluations += len(self.pool)
        self.pool = tuple(h for h,v in zip(self.pool,yhat) if abs(v-y)<=e)
        self.confirmed = bool(len(self.pool)==1 and pending and pending.kind=="challenge")
        self.history.append((tuple(map(float,point[0])),y,e))
        self.pending = None
        return self.status
