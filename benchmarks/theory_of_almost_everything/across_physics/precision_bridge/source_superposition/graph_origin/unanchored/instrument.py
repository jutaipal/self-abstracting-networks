"""Allowed normalized controls and candidate predictions. No actual world."""
import csv
from functools import partial
from itertools import product
from pathlib import Path
import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Search

EPS = .01
TIMES = (1.,2.,3.,4.,6.,8.,10.,12.)
REFS = (1.,1.5,2.)
# Input order also defines the public command vocabulary for serialization.
ACTIONS = tuple([("probe",j/10) for j in (1,2,3,4)]+
                [("push",j/20) for j in (-6,-4,-3,-2,-1,1,2,3,4,6)]+
                [("coast",j) for j in (.5,1.)])
METERS = tuple(product(TIMES,REFS))
CANDIDATES = Path("candidates.tsv")


def candidates():
    with CANDIDATES.open() as f:
        return [(float(a["scale"]),int(a["harmonic"])) for a in csv.DictReader(f,delimiter="\t")]


def intervals(n=8):
    # A row covers every gain in a closed interval. Preserve sign ambiguity.
    e = np.linspace(.5,1.5,n+1)
    return [(a,b) for a,b in zip(e,e[1:])]+[(-b,-a) for a,b in zip(e,e[1:])]


def step(kind,size,state):
    k,u,d = state
    if d:  # measurement after free travel, no intervention during travel
        return None
    if kind=="probe" and not k:
        return size,u,d
    if kind=="push" and not u:
        return k,size,d
    if kind=="coast" and (k or u):
        return k,u,size
    return None


def cosine(a,b):
    """Enclose cos on the full interval, including any internal extrema."""
    low,high = np.minimum(a,b),np.maximum(a,b)
    x,y = np.cos(low),np.cos(high)
    contains_max = np.ceil(low/(2*np.pi))<=np.floor(high/(2*np.pi))
    contains_min = np.ceil((low-np.pi)/(2*np.pi))<=np.floor((high-np.pi)/(2*np.pi))
    return (np.where(contains_min,-1.,np.minimum(x,y))-1.e-12,
            np.where(contains_max,1.,np.maximum(x,y))+1.e-12)


def read(model,setting,state):
    s,h,g0,g1 = model
    k,u,d = state
    t,b = setting
    if (k or u) and not d:
        return None
    # k is a short impulse from the candidate force at initial radius one.
    a = d*(u-s*k)
    r0,r1 = 1+g0*a,1+g1*a
    if min(r0.min(),r1.min())<.35-1e-12:
        return None
    return cosine(h*s*t*(1/r0-1/b),h*s*t*(1/r1-1/b))


def generate(allowed=("probe","push","coast"),depth=3,n=8):
    cells = [(i,s,h,a,b) for i,(s,h) in enumerate(candidates()) for a,b in intervals(n)]
    labels = [x[0] for x in cells]
    model = np.array([x[1:] for x in cells]).T
    actions = {j:partial(step,*cmd) for j,cmd in enumerate(ACTIONS) if cmd[0] in allowed}
    sensors = {i:partial(read,model,setting) for i,setting in enumerate(METERS)}
    return labels,Search.probes((0.,0.,0.),actions,sensors,depth=depth)


def controls(probe):
    state = (0.,0.,0.)
    for i in probe.word:
        state = step(*ACTIONS[i],state)
        if state is None:
            raise ValueError("invalid word")
    return (*state,*METERS[probe.sensor])


def code(probe):
    # 2-bit length, 4-bit control tokens, 5-bit scalar meter token.
    return format(len(probe.word),"02b")+"".join(format(i,"04b") for i in probe.word)+format(probe.sensor,"05b")
