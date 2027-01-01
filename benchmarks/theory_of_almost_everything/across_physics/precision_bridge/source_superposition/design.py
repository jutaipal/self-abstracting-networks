"""A constrained search using the learned spatial kernel and phase quotient."""
import json
import numpy as np
from tables import OUT,G,HBAR,save,dump

D,DX = 450e-6,250e-6
M = 2.5e-14
VIS,LOCAL,PHASE = .85,.15,.10
A = VIS*np.cos(LOCAL)
# Null tolerance in W for a matched pair. Visibility change plus phase errors.
BOUND = 2*(1-A)+2*PHASE
N = 512
EPS = np.sqrt(4*np.log(6/.01)/N)


def interval(phase):
    # W = -2 a sin(Phi/2), a in [A,1], additive phase error <= PHASE.
    v = -2*np.sin(phase/2)
    return np.minimum(A*v,v)-PHASE,np.maximum(A*v,v)+PHASE


def match(s,t,phi,p,scales):
    # A nuisance with potential C/r^p can have arbitrary strength and winding.
    # Match its contrast by changing hold time and all distances together.
    ratio = scales/s
    control_time = t*ratio**p
    lo,hi = interval(phi)
    low,high = interval(phi*ratio**(p-1))
    distance = np.maximum(lo-high,low-hi)
    margin = (distance-BOUND)/2
    feasible = (control_time>=.2)&(control_time<=6.)&(scales!=s)
    margin[~feasible] = -np.inf
    ix = int(np.argmax(margin))
    if not feasible[ix]:
        return None
    return dict(power=p,scale=scales[ix],time=control_time[ix],phi=phi*ratio[ix]**(p-1),
                gap=distance[ix],margin=margin[ix])


def main():
    law = json.loads((OUT/"law.json").read_text())
    assert law["power"]==1 and law["m"]==law["M"]==law["time"]==1
    invariant = np.array(law["invariant"])
    rates = G*M*M/HBAR/np.array([D,D+DX,D-DX,D])
    base = invariant@rates
    scales = np.linspace(1,2.2,31)
    rows = []
    for s in scales:
        for t in np.arange(2,61)/10:
            phi = base*t/s
            lo,hi = interval(phi)
            witness_margin = max(lo,-hi)-1
            q = [match(s,t,phi,p,scales) for p in (3,7)]
            if None in q:
                continue
            margin = min(witness_margin,q[0]["margin"],q[1]["margin"])
            rows.append(dict(scale=s,time=t,phi=phi,witness_margin=witness_margin,
                    **{k+str(r["power"]):v for r in q for k,v in r.items() if k!="power"},
                    margin=margin))
    # Shorter total time breaks ties. Never consult simulator outcomes.
    best = max(rows,key=lambda r:(r["margin"],-r["time"]-r["time3"]-r["time7"]))
    save("designs.tsv.gz",rows)
    dump("plan.json",dict(best=best,eligible=len(rows),mass=M,base_separation=D,arm=DX,
        vis_min=VIS,local_error=LOCAL,phase_error=PHASE,bound=BOUND,shots_per_correlator=N,
        simultaneous_error=EPS,center_slack=best["margin"]-EPS,
        worst_case_slack=best["margin"]-2*EPS,
        sufficient_n=int(np.floor(16*np.log(6/.01)/best["margin"]**2)+1),
        matched_control_median_margin=float(np.median([r["margin"] for r in rows])),
        fraction_center_clear=np.mean([r["margin"]>EPS for r in rows])))
    report = []
    for i,label in enumerate(("","3","7")):
        s,t = best["scale"+label],best["time"+label]
        phi = best["phi"+label]
        lo,hi = interval(phi)
        report.append(dict(setting=("reference","match3","match7")[i],spacing_m=D*s,
            arm_m=DX*s,closest_m=(D-DX)*s,seconds=t,phi=phi,ideal_W=-2*np.sin(phi/2),
            lower_W=lo,upper_W=hi,exposure3=t/s**3,exposure7=t/s**7))
    save("experiment.tsv",report)


if __name__=="__main__":
    main()
