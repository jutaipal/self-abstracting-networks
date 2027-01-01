"""Finite action composition using H-ASA's two fitted graphs. No lab targets."""
from itertools import product
import numpy as np
from san.hasa.math_graph_projector import UniversalMathGraphProjector
from tables import OUT, SEEDS, read, save, dump

TOL = 1e-9
POWERS = (1,2,3,7)
OPS = ("difference","sum","trapezoid","midpoint","absolute")


def graphs():
    table = read("../out/signals.tsv.gz")
    details,models = [],[]
    for seed in (74101,74102,74103):
        for role in ("Q","G"):
            rows = [r for r in table if int(r["seed"])==seed and r["role"]==role and r["block"]=="fit"]
            assert len(rows)==96
            x = np.array([[float(r["x" if role=="Q" else "z"])] for r in rows])
            y = np.array([float(r["y"]) for r in rows])
            obj = UniversalMathGraphProjector(implicit_n_iters=12).fit_empirical(x,y)
            assert obj.graph.kind!="universal_bd_table"
            details.append(dict(seed=seed,role=role,tier=obj.selected_tier,expression=obj.math_expression))
            models.append(obj.graph.eval_batch)
    save("graphs.tsv",details)
    return models


def scalar(g,x):
    return g(x.reshape(-1,1)).reshape(x.shape)


def clock_tangent(g,r):
    # Clock at z=1 minus the perturbed clock, differentiated at zero compactness.
    # The symmetric derivative uses analytic continuation in the fitted graph only.
    a = 5e-5/r
    def slope(scale):
        return (scalar(g,1+2*scale*a)-scalar(g,1-2*scale*a))/(2*scale*5e-5)
    return (4*slope(.5)-slope(1))/3


def contrasts(r,s,p):
    a,b = r**(-p),s**(-p)
    return (a-b,a+b,.5*p*(s-r)*(a/r+b/s),p*(s-r)*((r+s)*.5)**(-p-1),abs(a-b))


def invariant():
    # No example from a two-mass run. Quotient four path phases by arbitrary
    # local row and column rotations. Fix the first nonzero coefficient to +1.
    local = np.array([[1,1,0,0],[0,0,1,1],[1,0,1,0],[0,1,0,1]])
    words = [w for w in product((-1,0,1),repeat=4) if any(w) and next(v for v in w if v)==1]
    ok = [w for w in words if not (local@w).any()]
    assert len(ok)==1 and np.linalg.matrix_rank(local)==3
    return list(ok[0])


def proposals(x,q):
    m,M,t,r,s = x.T
    abc = list(product(range(3),repeat=3))
    weights = np.array([m**a*M**b*t**c for a,b,c in abc])
    spatial = np.array([arr for p in POWERS for arr in contrasts(r,s,p)])
    scale = (weights[:,None,:]*spatial[None,:,:]).reshape(-1,len(m))
    labels = [(*powers,p,op) for powers in abc for p in POWERS for op in OPS]
    return labels,scalar(q,scale)+1j*scalar(q,np.pi/2-scale)


def main():
    model = graphs()
    train = read(OUT/"calibration.tsv.gz")
    scores,preds,null,checks = [],[],[],[]
    selected = []
    for j,seed in enumerate(SEEDS):
        q,g = model[2*(j%3):2*(j%3)+2]
        rows = [v for v in train if int(v["seed"])==seed]
        x = np.array([[float(a[k]) for k in ("m","M","time","r","s")] for a in rows])
        y = np.array([complex(float(a["real"]),float(a["imag"])) for a in rows])
        fit,sel,test = slice(64),slice(64,96),slice(96,None)
        assert [a["part"] for a in rows]==["fit"]*64+["select"]*32+["outer"]*128
        # The radial power is independently constrained by the fitted clock.
        rad = np.linspace(.4,2.5,65)
        h = clock_tangent(g,rad)
        err = {p:float(max(abs(h-rad**(-p)))) for p in POWERS}
        labels,all_fit = proposals(x[:96],q)
        e = abs(all_fit-y[None,:96])
        keep = (e[:,fit].max(axis=1)<=TOL)&(e[:,sel].max(axis=1)<=TOL)
        joint = [i for i in np.flatnonzero(keep) if err[labels[i][3]]<=TOL]
        assert len(joint)==1
        ix = int(joint[0])
        selected.append(labels[ix])
        for i,(a,b,c,p,op) in enumerate(labels):
            scores.append(dict(seed=seed,m=a,M=b,time=c,power=p,op=op,clock_error=err[p],
                               fit_max=e[i,fit].max(),select_max=e[i,sel].max(),passes=int(keep[i])))
        # Block permutation keeps cos/sin readouts, masses and both arms together
        # within a query. Reassign whole output pairs across independent queries.
        rng = np.random.default_rng(seed+2000)
        eligible = [i for i,l in enumerate(labels) if err[l[3]]<=TOL]
        for k in range(99):
            shuffle = np.r_[rng.permutation(64),64+rng.permutation(32)]
            loss = abs(all_fit[eligible]-y[shuffle]).max(axis=1)
            null.append(dict(seed=seed,draw=k,best_max=loss.min(),passes=int((loss<=TOL).sum())))
        # Test once on data outside training ranges. No choice uses these responses.
        names,P = proposals(x[test],q)
        assert names==labels
        pred = P[ix]
        for a,u in zip(rows[96:],pred):
            preds.append(dict(seed=seed,i=a["i"],re=u.real,im=u.imag))
        fail = np.array([b==0 or a==0 for a,b,_,_,_ in labels])
        checks.append(dict(seed=seed,phase_only=int(sum(keep)),joint=len(joint),
                 clock_max=err[labels[ix][3]],outer_max=max(abs(pred-y[test])),
                 best_no_mass_joint_fit=e[fail].max(axis=1).min(),
                 best_trapezoid_fit=min(e[i].max() for i,l in enumerate(labels) if l[-1]=="trapezoid")))
    assert len(set(selected))==1
    a,b,c,p,op = selected[0]
    dump("law.json",dict(m=a,M=b,time=c,power=p,op=op,invariant=invariant()))
    save("search.tsv.gz",scores)
    save("predictions.tsv.gz",preds)
    save("permutation.tsv.gz",null)
    save("transfer.tsv",checks)


if __name__=="__main__":
    main()
