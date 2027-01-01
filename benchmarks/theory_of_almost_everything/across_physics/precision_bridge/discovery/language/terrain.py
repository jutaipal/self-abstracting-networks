"""Independent data path. No use of the search grammar to generate targets."""
from pathlib import Path
from collections import defaultdict
import csv
import json
import gzip
import numpy as np
from san.hasa.contradiction import Panel
from san.hasa.math_graph_projector import UniversalMathGraphProjector

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/"out"
EPS = 1e-9
RADIUS = .025+EPS


def read(name):
    path = OLD/name
    op = gzip.open if name.endswith(".gz") else open
    with op(path,"rt") as f:
        yield from csv.DictReader(f,delimiter="\t")


def archived():
    blocks = defaultdict(list)
    for r in read("endpoints.tsv.gz"):
        blocks[r["id"],r["block"]].append(r)
    def panel(token,part):
        rows = blocks[token,part]
        return Panel([float(r["x"]) for r in rows],
                     [[int(c) for c in r["bits"]] for r in rows],
                     [float(r["y"]) for r in rows])
    panels = {r["id"]:r for r in read("panels.tsv")}
    for a in json.loads((OLD/"designs.json").read_text()):
        t = a["id"]
        info = panels[t]
        model = UniversalMathGraphProjector().fit_contradictions(
                    panel(t,"discovery"),panel(t,"confirm"),error=EPS)
        assert [r.expression for r in model.rivals]==[r["formula"] for r in a["codes"]]
        assert [list(r.control.columns) for r in model.rivals]==[r["control"]["columns"] for r in a["codes"]]
        q = a["design"]
        np.testing.assert_array_equal(model.predict_all([q["settings"]])[0],q["predictions"])
        assert q["radius"]==RADIUS
        yield t, model, np.array(a["bounds"]), q["settings"], list(map(int,info["true"].split(",")))


def fresh(seed, family, k):
    # Public endpoint generator from the original pilot. The experimenter
    # receives only its fitted projector result and bounds.
    from worlds import settings
    d,c,_,box,ids,_,_ = settings(seed,family,k)
    model = UniversalMathGraphProjector().fit_contradictions(d,c,error=EPS)
    original = model.design(box,radius=RADIUS,seed=seed+10000)
    if original is None:
        raise ValueError(f"no base design for {seed} {family} {k}")
    return model,box,original.settings,ids


def effective(points,ids,op):
    v = points[:,1:][:,ids]
    if op=="minimum":
        return v.min(axis=1)
    if op in ("product","identity"):
        return v.prod(axis=1)
    raise ValueError(op)


def truth(family,ids,op,position,kind,coef=0.,anchor=0.):
    """Construct an oracle. The session receives scalar readings only."""
    def response(x):
        if family=="phase":
            return np.sin(x/2)**2
        if family=="square":
            return x*x
        raise ValueError(family)
    def oracle(points):
        pts = np.atleast_2d(points)
        x = pts[:,0]
        t = effective(pts,ids,op)
        if kind in ("curved","nested"):
            for _ in range(1+int(kind=="nested")):
                t = (1-coef)*t+coef*t*t
        elif kind=="adversarial":
            t = t+.5*t*(1-t)*(t-anchor)
        elif kind=="fold":
            t = t-coef*np.minimum(t,1-t)/2
        elif kind=="unseen":
            t = (np.expm1(1.7*t)/np.expm1(1.7))
        elif kind!="plain":
            raise ValueError(kind)
        if position=="before":
            return response(t*x)
        if position=="after":
            return t*response(x)
        raise ValueError(position)
    return oracle
