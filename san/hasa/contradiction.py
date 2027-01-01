"""Opt-in ambiguity discovery for replicated, deterministic binary-arm experiments.

One primary coordinate and zero or more candidate controls. Endpoints are
observed during fitting. The design domain may contain intermediate settings.
A contrast can show that a state is missing without identifying its cause.
"""
from dataclasses import dataclass, replace
from itertools import combinations
import math
import numpy as np

from .math_graph_projector import FiniteMathGraph, GraphOpNode


def _vector(x, name):
    v = np.asarray(x, dtype=float)
    if v.ndim != 1 or not len(v) or not np.isfinite(v).all():
        raise ValueError(f"{name} must be a nonempty finite vector")
    return v


def _radius(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("error radius must be nonnegative and finite")
    return value


@dataclass(frozen=True)
class Panel:
    x: np.ndarray
    controls: np.ndarray
    y: np.ndarray

    def __post_init__(self):
        x, y = _vector(self.x, "x"), _vector(self.y, "y")
        w = np.asarray(self.controls, dtype=float)
        if len(x) != len(y) or w.ndim != 2 or w.shape[0] != len(x):
            raise ValueError("panel lengths differ or controls are not a matrix")
        if not np.isin(w, [0., 1.]).all():
            raise ValueError("fit controls must be binary endpoints")
        for name, a in [("x",x), ("controls",w), ("y",y)]:
            object.__setattr__(self, name, a.copy())


@dataclass(frozen=True)
class Witness:
    x: float
    low: float
    high: float
    minimum_states: int


def conflicts(panel, error):
    """Minimum states per x by greedy stabbing of closed target intervals."""
    e = _radius(error)
    order = np.lexsort((panel.y, panel.x))
    x, y = panel.x[order], panel.y[order]
    out = []
    for ids in np.split(np.arange(len(x)), np.flatnonzero(np.diff(x)) + 1):
        a = y[ids]
        right = a[0]+e
        count = 1
        for v in a[1:]:
            if v-e > right:
                count += 1
                right = v+e
        if count > 1:
            out.append(Witness(float(x[ids[0]]), float(a[0]), float(a[-1]), count))
    return tuple(out)


@dataclass(frozen=True)
class Control:
    operation: str
    columns: tuple
    inverted: bool = False

    def __call__(self, z):
        a = z[:, self.columns[0]]
        if len(self.columns)==2:
            b = z[:, self.columns[1]]
            f = {"product":np.multiply, "minimum":np.minimum,
                 "maximum":np.maximum, "distance":lambda x,y:abs(x-y)}
            a = f[self.operation](a,b)
        return 1-a if self.inverted else a


def _controls(p, interactions):
    for invert in (False,True):
        for i in range(p):
            yield Control("identity",(i,),invert)
        if interactions:
            for pair in combinations(range(p),2):
                for op in ("product","minimum","maximum","distance"):
                    yield Control(op,pair,invert)


def _gate(graph, edge):
    """Multiply one node's output by a new variable and rewire every consumer."""
    fresh = max(n.node_id for n in graph.nodes) + 1
    gate = GraphOpNode(node_id=fresh, op="var", var_idx=1)
    mul = GraphOpNode(node_id=fresh+1, op="mul", inputs=(edge,fresh))
    nodes = []
    for n in graph.nodes:
        if n.node_id == edge:
            nodes.extend((n,gate,mul))
        else:
            args = tuple(mul.node_id if j==edge else j for j in n.inputs)
            nodes.append(replace(n,inputs=args))
    # This derivative is for evaluation only. No fitted graph code length
    # or training error can be inherited as a certificate for the new graph.
    return replace(graph, nodes=nodes, n_inputs=2, max_fan_in=2,
                   root_id=mul.node_id if edge==graph.root_id else graph.root_id,
                   two_part_mdl_bits=math.nan, measured_max_err=math.nan,
                   measured_rmse=math.nan, audit=None)


@dataclass(frozen=True)
class Rival:
    control: Control
    node: int
    graph: FiniteMathGraph
    @property
    def expression(self):
        return self.graph.to_math_expression()

    def predict(self, x, z):
        return self.graph.eval_batch(np.column_stack((x,self.control(z))))


@dataclass(frozen=True)
class Proposal:
    settings: tuple
    predictions: tuple
    radius: float
    evaluations: int

    @property
    def margin(self):
        return float(np.min(np.diff(sorted(self.predictions)))) - 2*self.radius

    def compatible(self, reading):
        if not np.isfinite(reading):
            raise ValueError("non-finite observation")
        return tuple(i for i,v in enumerate(self.predictions) if abs(v-reading)<=self.radius)


@dataclass(frozen=True)
class Discovery:
    dimensions: int
    witnesses: tuple
    rivals: tuple
    controls_tried: int
    discovery_survivors: int
    fits: int

    @property
    def status(self):
        if not self.witnesses:
            return "no_conflict"
        if not self.rivals:
            return "unresolved"
        return "unique_in_library" if len(self.rivals)==1 else "ambiguous"

    def predict_all(self, settings):
        w = np.asarray(settings, dtype=float)
        if w.ndim!=2 or w.shape[1]!=self.dimensions+1 or not np.isfinite(w).all():
            raise ValueError("expected finite (x, controls...) rows")
        if np.any((w[:,1:]<0)|(w[:,1:]>1)):
            raise ValueError("control outside [0,1]")
        if not self.rivals:
            raise ValueError("no predictive rivals")
        out = np.column_stack([r.predict(w[:,0],w[:,1:]) for r in self.rivals])
        if not np.isfinite(out).all():
            raise ArithmeticError("a candidate produced a non-finite prediction")
        return out

    def design(self, bounds, *, radius, seed, budget=4096, feasible=None):
        """Generate one experiment by maximin separation, without a response oracle.

        Budget counts whole settings. A feasibility function may reject settings
        without consulting outcomes. None means no robust full split was found.
        """
        radius = _radius(radius)
        box = np.asarray(bounds, dtype=float)
        if (box.shape != (self.dimensions+1,2) or not np.isfinite(box).all()
                or np.any(box[:,0]>box[:,1]) or np.any(box[1:]<0) or np.any(box[1:]>1)):
            raise ValueError("invalid bounds for (x, controls...)")
        if not isinstance(budget,int) or budget<=0:
            raise ValueError("budget must be a positive integer")
        if len(self.rivals)<2:
            return None
        points = np.random.default_rng(seed).uniform(*box.T,size=(budget,len(box)))
        if feasible is not None:
            ok = np.asarray(feasible(points.copy()))
            if ok.shape!=(budget,) or ok.dtype!=bool:
                raise ValueError("feasible must return a Boolean vector")
            points = points[ok]
        if not len(points):
            return None
        pred = self.predict_all(points)
        gap = np.diff(np.sort(pred,axis=1),axis=1).min(axis=1)
        i = int(np.argmax(gap))
        if gap[i] <= 2*radius:
            return None
        return Proposal(tuple(map(float,points[i])), tuple(map(float,pred[i])),
                        radius, len(points))


def _active(panel, on, e):
    """Collapse replicas before invoking the projector's internal split."""
    if not on.any() or (~on).sum()==0 or np.any(abs(panel.y[~on])>e):
        return None
    x, idx = np.unique(panel.x[on],return_inverse=True)
    if len(x)<20:
        return None
    lo = np.full(len(x),np.inf)
    hi = -lo
    np.minimum.at(lo,idx,panel.y[on])
    np.maximum.at(hi,idx,panel.y[on])
    if np.any(hi-e>lo+e):
        return None
    return x, (lo+hi)/2


def _passes(r, panel, error):
    pred = r.predict(panel.x,panel.controls)
    return bool(np.isfinite(pred).all() and np.max(abs(pred-panel.y))<=error)


def discover(projector, discovery, confirmation, *, error, interactions=True):
    """Identify compatible control functions and generate alternative gate placements.

    The model class assumes one arm is zero, possibly after a known baseline
    subtraction. Keep all indistinguishable explanations. Exact replicate
    conflicts alone cannot assign a physical cause to a hidden state.
    """
    e = _radius(error)
    p = discovery.controls.shape[1]
    if confirmation.controls.shape[1]!=p:
        raise ValueError("candidate control counts differ")
    if np.intersect1d(discovery.x,confirmation.x).size:
        raise ValueError("confirmation must hold out whole x groups")
    witnesses = conflicts(discovery,e)
    if not witnesses or max(w.minimum_states for w in witnesses)>2:
        return Discovery(p,witnesses,(),0,0,0)
    cache = {}
    survivors = []
    tried = 0
    for control in _controls(p,interactions):
        tried += 1
        on = control(discovery.controls).astype(bool)
        key = np.packbits(on).tobytes()
        if key not in cache:
            data = _active(discovery,on,e)
            if data is None:
                continue
            x,y = data
            g = projector.fit_empirical(x[:,None],y).graph
            cache[key] = []
            if g.kind!="operator_dag":
                continue
            for n in g.nodes:
                if n.op!="const":
                    cache[key].append((n.node_id,_gate(g,n.node_id)))
        for edge,gated in cache[key]:
            r = Rival(control,edge,gated)
            if _passes(r,discovery,e):
                survivors.append(r)
    kept = tuple(r for r in survivors if _passes(r,confirmation,e))
    return Discovery(p,witnesses,kept,tried,len(survivors),len(cache))
