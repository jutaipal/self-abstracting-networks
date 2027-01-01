"""Post-design checks. Independent integration order and error stress tests."""
import csv
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np

OUT=Path("out")
OLD=Path(__file__).resolve().parents[3]/"precision_bridge/source_superposition"


def alternate(cm, shift, dt):
    # Integrate through the height analytically. Gauss nodes in radius,
    # independent composite Simpson rule on each half of the trajectory.
    x,w = np.polynomial.legendre.leggauss(10)
    radius=.073+.005*x
    scale=.005*w*radius/(.03*.5*(.078**2-.068**2))
    def field(z):
        return (np.arcsinh((z[:,None]+.015)/radius)-np.arcsinh((z[:,None]-.015)/radius))@scale
    def source(z):
        return field(z)-field(z-.24)
    t=np.linspace(0,.82,513)
    weights=np.resize([2.,4.],len(t))
    weights[0]=weights[-1]=1.
    t=np.r_[-t,t]
    weights=np.tile(weights,2)*(.82/512)/3
    mass=1.44316060e-25
    h=6.62607015e-34
    v=h/(780.24e-9*mass)
    high=cm/100+shift-4.905*t**2+9.81*t*dt-26*v*abs(t)
    step=v*(.82-abs(t))
    low=high-52*step
    def narrow(z):
        return source(z+2*step)-source(z-2*step)
    diff=source(high)-source(low)-6.5*(narrow(high)+narrow(low))
    return -1000*mass*1.25*6.67430e-11*2*np.pi/h*(weights@diff)


def run():
    plan=json.loads((OUT/"design.json").read_text())
    heights=plan["heights_cm"]
    l,m,h=heights
    weights=np.array([m-h,h-l,l-m],float)/(h-l)
    assert abs(weights.sum())<1.e-14 and abs(weights@heights)<1.e-14
    primary=np.loadtxt(OUT/"profiles.tsv",skiprows=1)
    error=max(abs(alternate(x,dx,dt)-y) for x,dx,dt,y in primary if x in heights)
    assert error<.0001
    grid=np.array([[dx,dt,*[alternate(cm,dx/1000,dt/1000) for cm in heights]]
                   for dx in range(-5,6) for dt in range(-20,21,5)])
    combined=grid[:,2:]@weights
    np.savetxt(OUT/"validation.tsv",np.column_stack((grid,combined)),delimiter="\t",
               header="offset_mm\tdelay_ms\tleft\tmiddle\tright\tcontrast_mrad",comments="")
    low=.95*combined.min()
    high=1.05*combined.max()
    # Independent shifts for each height, common positive signal scale.
    terms=grid[:,2:]*weights
    uncoupled=[.95*terms.min(axis=0).sum(),1.05*terms.max(axis=0).sum()]
    old=[]
    with (OLD/"measured.tsv").open() as fh:
        for row in csv.DictReader(fh,delimiter="\t"):
            cm=100*float(row["Rx_m"])
            y=1000*float(row["difference_rad"])
            pred=alternate(cm,0.,0.)
            old.append(dict(cm=cm,y=y,sigma=1000*float(row["sigma_rad"]),
                            predicted=pred,observed_minus_predicted=y-pred))
    lo,hi=plan["envelope_mrad"]
    # Curvature of an additive k*x^2 equals -k*(m-l)*(h-m).
    fake=-plan["nominal_mrad"]/((m-l)*(h-m))
    assert abs(weights@(fake*np.square(heights))-plan["nominal_mrad"])<1.e-10
    stress={str(e):dict(affine=[-2*e,2*e],phase=[lo-2*e,hi+2*e],
                        guaranteed=bool(lo>4*e)) for e in (15,24,28,95)}
    # Illustrative planning only. Random standard error and worst-case bias
    # enter separately. Use the weaker of the two geometry screens.
    smallest=min(lo,low,uncoupled[0])
    sigma=max(r["sigma"] for r in old)*np.linalg.norm(weights)
    target=NormalDist().inv_cdf(.90)
    budget={}
    for bias in (0, 15):
        distance=smallest-4*bias
        assert distance>0
        repeats=math.ceil(((5+target)*sigma/distance)**2)
        se=sigma/math.sqrt(repeats)
        budget[str(bias)]=dict(blocks_per_height=repeats,se_mrad=se,reject_above_mrad=2*bias+5*se,
                              power=NormalDist().cdf(distance/se-5))
    report=dict(primary=old,independent_check_max_mrad=error,grid=len(grid),
                finer_shared=[low,high],finer_independent=uncoupled,
                affine_imitation_quadratic_mrad_per_cm2=fake,stress=stress,
                half_amplitude_vs_full_15mrad=bool(lo-.5*hi>60),
                planning_sigma=sigma,planning=budget)
    print(json.dumps(report))
    (OUT/"challenge.json").write_text(json.dumps(report,indent=1)+"\n")


if __name__=="__main__":
    run()
