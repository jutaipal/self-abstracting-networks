"""Hold-outs and transport to pre-existing tables. Nothing here changes discovery."""
import csv
import gzip
import json
import numpy as np
from discover import phase,READ
from terrain import SEEDS,OUT,layout,ports,points,distances,observe,save


def table(path):
    with gzip.open(path,"rt") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def tasks(seed,world,rules,graphs):
    law = rules["convention"]
    a,b,c,p,l,k = law
    response = READ[rules["readout"]]
    # Independent radii, interpreted in the acceleration adapter as -dK/dr.
    r = np.random.default_rng(seed*30+7).uniform(.31,2.5,128)
    target = 1/(r*r) if world=="primary" else 2/(r**3)
    yield "force",dict(r=r),target,p/r**(p+1)-l
    for n in (2,3,4):
        _,ops = ports(seed)
        edges,order,_ = layout(seed,n,ops)
        case = graphs["cases"]["ring"+str(n)]
        assert json.loads(json.dumps(edges))==case["edges"]
        v, = case["basis"]
        query = points(seed*30+2*n+4,n,128,outer=True)
        coord = distances(*query[1:],order)
        _,target = observe(seed*30+2*n+5,query,order,world)
        result = response(phase(law,query[0],coord,v))
        features = dict(zip(("m","M","t"),query[0].T))
        features.update({"r"+str(i):val for i,val in enumerate(coord.T)})
        yield "P"+str(2*n),features,target,result


def old(rules):
    x = table("../../out/signals.tsv.gz")
    response = READ[rules["readout"]]
    for role in "QGC":
        rows = [a for a in x if a["role"]==role and a["block"] in ("test","far")]
        u,z,y = np.array([[float(a[k]) for k in ("x","z","y")] for a in rows]).T
        if role=="Q":
            yield "Q",dict(x=u),y,response(u)
        else:
            # Both extensions agree at first order in compactness (1-z)/2.
            # The exact completion and time substitution are extra hypotheses.
            for key,rate in [("_linear",(1+z)/2),("",np.sqrt(z))]:
                result = rate if role=="G" else response(u*rate)
                yield role+key,dict(x=u,z=z),y,result
    rows = [a for a in table("../out/calibration.tsv.gz") if a["part"]=="outer"]
    values = np.array([[float(a[k]) for k in ("m","M","time","r","s","real","imag")] for a in rows])
    arg = phase(rules["convention"],values[:,:3],values[:,3:5],[1,-1])
    features = dict(zip(("m","M","t","r0","r1"),values.T[:5]))
    yield "P2",features,values[:,5],response(arg)
    yield "P2_imag",features,values[:,6],response(np.pi/2-arg)


def main():
    rules = json.loads((OUT/"rules.json").read_text())
    graphs = json.loads((OUT/"invariants.json").read_text())
    summary,raw = [],[]
    def score(seed,kind,items):
        for name,_,y,pred in items:
            err = abs(y-pred)
            summary.append(dict(seed=seed,world=kind,task=name,n=len(y),max_error=float(err.max()),
                                rmse=float(np.mean(err**2)**.5),failures=int(sum(err>1e-9))))
            raw.extend(dict(seed=seed,world=kind,task=name,i=i,observed=t,predicted=a)
                       for i,(t,a) in enumerate(zip(y,pred)))
    for seed in SEEDS:
        for world in ("primary","alternate"):
            score(seed,world,tasks(seed,world,rules[str(seed)][world],graphs[str(seed)]))
    # Frozen rules coincide across seeds. Score historical examples only once.
    first = rules[str(SEEDS[0])]["primary"]
    assert all(v["primary"]==first for v in rules.values())
    score("archive","primary",old(first))
    score("archive","wrong_world",old(rules[str(SEEDS[0])]["alternate"]))
    save("transfer.tsv",summary)
    save("heldout.tsv.gz",raw)


if __name__=="__main__":
    main()
