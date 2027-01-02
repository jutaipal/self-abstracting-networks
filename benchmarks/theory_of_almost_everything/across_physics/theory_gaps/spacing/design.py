"""Only finite design data and primitive operations. No physical constants or files."""
import itertools
import json
from pathlib import Path

import numpy as np
from san.hasa.urhasa.experiment import ExperimentalUrHASA as Engine


def design(max_edges, invariant):
    # Four edge readouts. Observations are columns, world labels are external.
    # Evaluate all 625 choices, including collisions and ties, on an integer grid.
    lo, hi, p, q = np.array(list(itertools.product(range(5), repeat=4))).T
    connected = np.column_stack([10+p-lo,10+q-lo,10+p-hi,10+q-hi])
    # Same observations if the two axes vary on a smooth affine surface.
    smooth = connected[:,[0]] + np.column_stack([0*lo,q-p,lo-hi,q-p+lo-hi])
    free = np.vstack([connected[:,list(ix)] for ix in itertools.permutations(range(4))])
    assert np.array_equal(smooth,connected)
    assert np.array_equal(np.sort(free,axis=1),np.tile(np.sort(connected,axis=1),(24,1)))
    worlds = [connected,smooth,free]

    def append(j,s):
        def apply(state):
            used,values = state
            if used>=j:
                return None
            return j,[y+s*w[:,j] for y,w in zip(values,worlds)]
        return apply

    def read(state):
        # Does the expression vanish universally on the finite development set?
        if state[0]<0:
            return None
        maxima = [int(np.max(np.abs(y))) for y in state[1]]
        answer = [int(m>0) for m in maxima] if invariant else maxima
        return answer,answer

    actions = {s*(j+1):append(j,s) for j in range(4) for s in (1,-1)}
    probes = Engine.probes((-1,[0]*3),actions,{"max_abs":read},depth=max_edges)
    z = Engine.design(["graph","smooth","free"],probes,radius=0)
    assert not z.indices
    result = Engine.design(["shared","shared","free"],probes,radius=0,max_readings=1)
    return dict(depth=max_edges,distinct=len(probes),gap=result.gap,
                word=list(probes[result.indices[0]].word) if result.indices else [],
                origin_identifiable=bool(z.indices))


if __name__=="__main__":
    ranges = [design(d,False) for d in range(1,5)]
    Path("ranges.json").write_text(json.dumps(ranges,indent=2)+"\n")
    table = [design(d,True) for d in range(1,5)]
    print(table)
    assert not any(t["word"] for t in table[:-1]) and len(table[-1]["word"])==4
    Path("design.json").write_text(json.dumps(table,indent=2)+"\n")
