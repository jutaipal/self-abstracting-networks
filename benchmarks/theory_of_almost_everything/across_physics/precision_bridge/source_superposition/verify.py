"""Rescore saved outputs without importing any search, simulation or design code."""
from pathlib import Path
from collections import Counter
import csv
import gzip
import json
import numpy as np

OUT = Path("out")
assert __debug__


def rows(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(OUT/name,"rt") as f:
        return list(csv.DictReader(f,delimiter="\t"))


def near(a,b,eps=1e-12):
    assert np.max(abs(np.asarray(a)-np.asarray(b)))<eps


def transfer():
    data = rows("calibration.tsv.gz")
    preds = rows("predictions.tsv.gz")
    outer = [r for r in data if r["part"]=="outer"]
    assert len(outer)==len(preds)==1024
    assert len({tuple(r[k] for k in ("m","M","time","r","s")) for r in data})==len(data)
    assert all((float(r["time"])>=3)==(r["part"]=="outer") for r in data)
    errors = []
    for a,b in zip(outer,preds):
        assert (a["seed"],a["i"])==(b["seed"],b["i"])
        errors.append(abs(complex(float(a["real"]),float(a["imag"]))-complex(float(b["re"]),float(b["im"]))))
    assert max(errors)<1e-9
    null = rows("permutation.tsv.gz")
    assert len(null)==792 and all(int(a["passes"])==0 for a in null)
    print("Outer simulations:",len(outer),"max phasor error",max(errors),"permutations:",len(null),"zero passes.")


def ring():
    # Different integration order and rule: integrate height analytically by asinh,
    # then use Gaussian radial integration and composite Simpson in time.
    rr,w = np.polynomial.legendre.leggauss(12)
    r = .073+.005*rr
    weight = .005*w*r/(.03*.5*(.078**2-.068**2))
    def kernel(z):
        return (np.arcsinh((z[:,None]+.015)/r)-np.arcsinh((z[:,None]-.015)/r))@weight
    h = 6.62607015e-34
    m = 1.44316060e-25
    v = h/(m*780.24e-9)
    ts = np.linspace(0,.82,4097)
    weights = np.resize([2.,4.],len(ts))
    weights[0]=weights[-1]=1
    def phi(a,b):
        v = kernel(a)-kernel(b)-kernel(a-.24)+kernel(b-.24)
        return -(2*np.pi/h)*6.67430e-11*1.25*m*2*(weights@v)*ts[1]/3
    for row in rows("ring.tsv"):
        if float(row["delay"]) or float(row["offset"]):
            continue
        z = float(row["rx"])-.5*9.81*ts**2-26*v*ts
        d = (.82-ts)*v
        other = z-52*d
        out = phi(z,other)-6.5*(phi(z+2*d,z-2*d)+phi(other+2*d,other-2*d))
        near(out,float(row["excess"]),1e-10)
    data = rows("observations.tsv")
    assert len(data)==7
    print("Ring quadrature verified. Within two quoted errors:",
          sum(abs(float(row["z"]))<=2 for row in data),"of 7, no apparatus uncertainty.")


def records():
    draws = {(a["seed"],a["index"]):a for a in rows("draws.tsv.gz")}
    settings = rows("experiment.tsv")
    theta = np.array([float(t["phi"]) for t in settings])
    exposures = {p:np.array([float(t["exposure"+p]) for t in settings]) for p in ("3","7")}
    for j,p in enumerate(("3","7")):
        near(exposures[p][j+1],exposures[p][0])
    expect = rows("means.tsv.gz")
    assert len(expect)==7*1024
    vec = lambda a,k:np.array(json.loads(a[k]))
    for r in expect:
        a = draws[r["seed"],r["index"]]
        k = r["world"]
        if k in ("cube","seventh"):
            scale = exposures["3" if k=="cube" else "7"]
            phi = -float(a["strength"])*scale/scale[0]
        else:
            phi = theta
        sin = 0 if k=="product" else -np.sin((phi+vec(a,"error_draw"))/2)
        val = np.column_stack([sin*vec(a,"v"+s)*np.cos(vec(a,"local"+s)) for s in "AB"])
        if k=="bad_visibility":
            val *= .45
        near(val.ravel(),vec(r,"expectations"))
    counts = rows("counts.tsv.gz")
    assert len(counts)==2*len(expect)
    result = Counter()
    for r in counts:
        n = int(r["shots"])
        z = vec(r,"counts").reshape(3,2)
        assert np.all((0<=z)&(z<=n))
        w = ((z-(n-z))/n).sum(axis=1)
        delta = (4*np.log(600)/n)**.5
        checks = [abs(w[0])-delta>1]+[abs(u-w[0])-2*delta>2.2-1.7*np.cos(.15) for u in w[1:]]
        assert list(map(int,checks+[all(checks)]))==[int(r[k]) for k in ("witness","reject3","reject7","all_pass")]
        result[r["shots"],r["world"]] += int(all(checks))
    for r in rows("discrimination.tsv"):
        assert int(r["all_pass"])==result[r["shots"],r["world"]]
    print("Verified",len(expect),"analytic predictions and",len(counts),"finite count records.")


def missing():
    # Compare coherent and preparation-dependent extensions on each edge
    # and on the balanced pair. The same apparatus settings enter both worlds.
    z = np.array([1,-1])
    plus = np.ones(2)/np.sqrt(2)
    data = []
    for r in rows("experiment.tsv"):
        d,l,t = [float(r[k]) for k in ("spacing_m","arm_m","seconds")]
        theta = 6.67430e-11*(2.5e-14)**2*t*(2*np.pi/6.62607015e-34)/np.array([[d,d+l],[d-l,d]])
        phi = z@theta@z
        near(phi,float(r["phi"]))
        local = theta-phi*np.outer(z,z)/4
        for lam in [0.,.25,.5,.75,1.]:
            def prep(a,b):
                pa,pb = a*a,b*b
                mf = (theta@pb)[:,None]+(pa@theta)[None,:]-pa@theta@pb
                return np.outer(a,b)*np.exp(1j*(mf+lam*(theta-mf)-local))
            edge = []
            for basis in np.eye(2):
                for a,b in [(basis,plus),(plus,basis)]:
                    ideal = np.outer(a,b)*np.exp(1j*phi*np.outer(z,z)/4)
                    overlap = np.vdot(ideal,prep(a,b))
                    edge.append(2*abs(overlap)**2-1)
            near(np.array(edge),1.)
            amp = prep(plus,plus)
            # Matrix of H in the lab-corrected frame.
            u = np.exp(1j*phi*np.outer(z,z)/4)
            rotated = amp/u
            direct = (np.vdot(rotated,rotated[::-1,:])+np.vdot(rotated,rotated[:,::-1])).real/2
            conc = 2*abs(np.linalg.det(amp))
            near(direct,np.cos((1-lam)*phi/2))
            near(conc,abs(np.sin(lam*phi/2)))
            data.append(dict(setting=r["setting"],coupling=lam,edge_mean=float(np.mean(edge)),
                             direct_H=float(direct),concurrence=conc))
    with open(OUT/"completion.tsv","w") as f:
        w = csv.DictWriter(f,fieldnames=data[0].keys(),delimiter="\t",lineterminator="\n")
        w.writeheader()
        w.writerows(data)
    print("All 15 diagonal completions agree on all one-delocalized-mass controls.")


if __name__=="__main__":
    transfer()
    ring()
    records()
    missing()
