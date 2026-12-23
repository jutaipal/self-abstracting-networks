"""Numerical check of the small-gate theorem and its symmetric failure case."""
import numpy as np
from joint import NODES,ANGLE
from report import tsv

def check():
    delta=NODES
    prior=np.exp(-.5*(delta/ANGLE)**2)
    prior/=prior.sum()
    var=prior@(delta**2)
    rows=[]
    for s in 2.**-np.arange(11):
        def score(x):return 3*x-2*x**2
        mass=prior*np.exp(score(s*delta))
        motion=s*(mass@delta)/mass.sum()
        gain=np.log(mass.sum())
        rows.append(dict(gate=s,motion=motion,motion_ratio=motion/s**2,limit=3*var,
                         evidence_gain=gain,evidence_ratio=gain/s**2,evidence_limit=2.5*var))
    for key,limit in (("motion_ratio","limit"),("evidence_ratio","evidence_limit")):
        np.testing.assert_allclose(rows[-1][key],rows[-1][limit],rtol=1e-5)
    # Two strongly supported opposite revisions cancel if compressed.
    mass=prior*np.exp(50*delta**2)
    assert abs(mass@delta/mass.sum())<1e-12 and np.log(mass.sum())>5
    return rows

if __name__=="__main__":print(tsv(check()),end="")
