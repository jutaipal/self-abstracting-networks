"""Exhaust all residues in one fibre. No random numbers or outside data."""
import csv
import itertools
from pathlib import Path
import sys
import numpy as np


def coarse(x,depth,mode):
    for _ in range(depth):
        change=np.roll(x%2,1,axis=1) if mode=='coupled' else 0
        x=x//2+change
    return x


def count(a):
    return len(np.unique(a,axis=0))


def check(d,k,mode):
    s=2**k
    residues=np.array(list(itertools.product(range(s),repeat=d)),dtype=np.int64)
    target=np.arange(d)-2
    sites=residues+s*(target-coarse(residues,k,mode))
    assert np.all(coarse(sites,k,mode)==target)
    assert count(sites)==s**d and np.array_equal(sites%s,residues)
    representative=sites%s
    rebuild=representative+s*(target-coarse(representative,k,mode))
    assert np.array_equal(rebuild,sites)
    # Local motion tests. Measure every positive axial offset through one block.
    responses=[]
    for axis in np.eye(d,dtype=np.int64):
        assert np.array_equal(sites+axis-axis,sites)
        assert np.all(coarse(sites+s*axis,k,mode)==target+axis)
        assert np.all(coarse(sites-s*axis,k,mode)==target-axis)
        responses.append(np.hstack([coarse(sites+a*axis,k,mode) for a in range(1,s)]))
    full=count(np.hstack(responses))
    single=count(responses[0])
    unit=count(responses[0][:,:d])
    assert unit>1
    if mode=='floor':
        assert full==s**d and single==s and unit==2
    # Fewer queries than the formal theorem allows. Report any gap.
    return dict(d=d,depth=k,partition=mode,points=len(sites),bits=(len(sites)-1).bit_length(),
                unit_outputs=unit,first_axis_signatures=single,axial_signatures=full,
                axial_shortfall=len(sites)-full)


def main(out):
    rows=[check(d,k,mode) for mode in ['floor','coupled']
          for d in range(1,5) for k in range(1,4)]
    with Path(out).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main(sys.argv[1])
