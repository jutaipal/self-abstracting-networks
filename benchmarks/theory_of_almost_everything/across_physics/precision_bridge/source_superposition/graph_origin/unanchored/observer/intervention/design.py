"""Design using only scalar calibration records, never the particle generator."""
import csv
import gzip
from itertools import combinations
import numpy as np
from bench import EPS,BAND,TRAIN,TEST,NORMALS,PAIRS,rows,dump,save
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Search


def phase():
    # No phase angles. Learn passive two-sample dynamics from parent training triples.
    with gzip.open("../triples.tsv.gz","rt") as f:
        x = np.array([[float(r[k]) for k in ("previous","present","next")]
                      for r in csv.DictReader(f,delimiter="\t")
                      if float(r["noise"])==0 and r["mode"]=="relative" and r["seed"]=="75600"])
    assert len(x)==1024
    a,b = np.linalg.lstsq(x[:,1::-1],x[:,2],rcond=None)[0]
    assert abs(1+b)<1e-10
    # Delay coordinates (current, previous). Proposed mirror reconstructs the
    # previous value on the opposite branch, leaving current unchanged.
    wait = np.array([[a,b],[1.,0.]])
    reflect = np.array([[1.,0.],[a,b]])
    identity = np.eye(2)
    def step(action,state):
        seen,maps = state
        if action=="W":
            return seen,tuple(wait@v for v in maps)
        if action=="S":
            return state
        return True,(maps[0],maps[1] if seen else reflect@maps[1],reflect@maps[2])
    def measure(state):
        # Mean squared change from the initial reading over the calibration ensemble.
        vals = np.array([np.mean(((m[0]-identity[0])@x[:,1::-1].T)**2) for m in state[1]])
        return vals,vals
    actions = {k:lambda s,k=k:step(k,s) for k in "WCS"}
    probes = Search.probes((False,(identity,)*3),actions,{"change":measure},depth=7)
    selected = Search.design(range(3),probes,radius=BAND,max_readings=1)
    i, = selected.indices
    assert not Search.design(range(3),[p for p in probes if p.word.count("C")<=1],
                             radius=BAND).indices
    key = "".join(probes[i].word)
    return dict(a=a,b=b,word=key,gap=selected.gap,cases=["ignore","once","repeat"],
                predicted=probes[i].low.tolist(),words=len(probes))


def gases():
    y = np.array([float(r["pressure"]) for r in rows("calibration.tsv")]).reshape(8,-1)
    # Candidate basis for a normalized quadratic on a sphere. Fit the same
    # smallest feature subset across all calibration preparations.
    n = np.asarray(NORMALS,dtype=float)
    n /= np.linalg.norm(n,axis=1,keepdims=True)
    terms = np.array([np.ones(len(n)),*(n[:,i]**2 for i in (0,1)),
                      *(n[:,i]*n[:,j] for i,j in PAIRS)]).T
    basis = next(c for k in range(1,7) for c in combinations(range(6),k)
                 if np.max(np.abs(terms[TRAIN,:][:,c]@np.linalg.lstsq(
                     terms[TRAIN,:][:,c],y.T,rcond=None)[0]-y.T))<1e-9)
    coeff = np.linalg.lstsq(terms[TRAIN,:][:,basis],y.T,rcond=None)[0].T
    assert np.max(abs(2*coeff-np.rint(2*coeff)))<1e-9
    coeff = np.rint(2*coeff)/2
    pred = coeff@terms[:,basis].T
    assert np.max(abs(pred[:,TRAIN]-y))<1e-9
    assert np.linalg.matrix_rank(y-y.mean(axis=0),tol=1e-9)==3
    sensors = {i:lambda _,i=i:(pred[:,i],pred[:,i]) for i in TEST}
    probes = Search.probes(None,{},sensors,depth=0)
    plan = Search.design(range(len(y)),probes,radius=EPS,max_readings=1)
    chosen, = plan.indices
    j = probes[chosen].sensor
    save("predictions.tsv",[dict(sensor=i,x=int(nx),y=int(ny),z=int(nz),calibration=int(i in TRAIN),
        **{f"case{k}":val for k,val in enumerate(pred[:,i])})
        for i,(nx,ny,nz) in enumerate(NORMALS)])
    return dict(basis=basis,coefficients=coeff.tolist(),sensor=j,normal=NORMALS[j],
                gap=plan.gap,predicted=pred[:,j].tolist(),options=len(TEST))


if __name__=="__main__":
    selected = dict(phase=phase(),gas=gases())
    print(selected)
    dump("plan.json",selected)
