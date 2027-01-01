"""Follow-up checks on the analytic invariants, independent of decimal selection."""
from pathlib import Path
from decimal import Decimal as D, localcontext
from math import factorial
import json
import numpy as np
from san.hasa.math_graph_projector import UniversalMathGraphProjector

ROOT = Path(__file__).resolve().parent


def trajectory(a,b,ts):
    """Generate f, f' using the ODE, then remove the exponential drift."""
    with localcontext() as ctx:
        ctx.prec = 64
        derivatives = [0,1]
        for _ in range(128):
            derivatives.append(a*derivatives[-1]+b*derivatives[-2])
        p = [D(v)/factorial(i) for i,v in enumerate(derivatives)]
        out = []
        for raw in ts:
            t = D(str(raw))
            f,fp = D(0),D(0)
            for c in reversed(p):
                fp = fp*t+f
                f = f*t+c
            w = (-a*t/2).exp()
            out.append([float(s) for s in (f,fp,w*f,w*(fp-a*f/2))])
    return np.array(out).T


def phase_check(programs):
    train = np.linspace(0,3,96)
    test = np.linspace(3.1,6.5,101)
    results = []
    for _,a,b in programs:
        f,fp,u,up = trajectory(a,b,np.r_[train,test])
        predictor = UniversalMathGraphProjector().fit_empirical(
            u[:len(train),None],up[:len(train)]**2)
        pred = predictor.graph.eval_batch(u[len(train):,None]).ravel()
        results.append(dict(a=a,b=b,raw_max_energy_deviation=float(max(abs(f*f+fp*fp-1))),
                        corrected_max_energy_deviation=float(max(abs(u*u+up*up-1))),
                        expression=predictor.math_expression,
                        corrected_next_arc_error=float(max(abs(pred-up[len(train):]**2)))))
    return results


def radial_check(rounds):
    # Here pi defines a quadrature interval for a post-hoc check only.
    theta = np.linspace(0,np.pi,4097)
    c,s = np.cos(8*theta),np.sin(8*theta)
    results = []
    for r in rounds:
        m = len(r["zero_cosines"])
        for model in r["models"]:
            sign = model[0]
            if sign==0:
                _,h,k = model
                sq = 1/(np.cos(theta)**2+2*h*np.sin(theta)*np.cos(theta)+k*np.sin(theta)**2)
            else:
                w = s.copy()
                for i in range(1,len(model),2):
                    w *= c-model[i]/model[i+1]
                sq = 1+w*sign/(2**(m+1)*(1+32*(m+1)**2))
            time = float(np.sum((sq[1:]+sq[:-1])*0.5*np.diff(theta)))
            results.append(dict(model=model,half_time=time,error=abs(time-np.pi),
                           diagonal_squared=float(2/sq[1024])))
    return results


def main():
    original = json.loads((ROOT/"results.json").read_text())
    extended = json.loads((ROOT/"challenge.json").read_text())
    phase = phase_check(original["discovered"]["pi"]["programs"])
    radial = radial_check(extended["rounds"])
    assert all(row['corrected_next_arc_error']<1e-10 for row in phase)
    assert all(row['error']<1e-10 and abs(row["diagonal_squared"]-2)<1e-10 for row in radial)
    (ROOT/"invariants.json").write_text(json.dumps(dict(phase=phase,radial=radial),indent=2)+"\n")
    print(phase)
    print("Max half-time discrepancy",max(row["error"] for row in radial))


if __name__=="__main__":
    main()
