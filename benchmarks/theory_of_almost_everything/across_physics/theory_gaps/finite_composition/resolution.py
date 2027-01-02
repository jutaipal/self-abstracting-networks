"""Exhaust positive 2x2 tables with a common scalar quantization step."""
import itertools
import json
from pathlib import Path
import numpy as np

# Vary the unit without allowing any entry to round to zero.
result = {}
for step in (2,3,4):
    x=np.indices((16,)*4,dtype=np.int64).reshape(4,-1)+step
    a,b,c,d=x
    exact=a*d==b*c
    q=x//step
    qa,qb,qc,qd=q
    coarse=qa*qd==qb*qc
    # The decoder sees the bin, not the original low bits. Use the full
    # interval even in the last bin. Product separation is sufficient.
    lo=q*step
    hi=lo+step-1
    safe=(lo[0]*lo[3]>hi[1]*hi[2]) | (lo[1]*lo[2]>hi[0]*hi[3])
    assert not (safe & exact).any()
    row=dict(total=x.shape[1],true_products=int(exact.sum()),
             spurious_nonproduct=int((exact & ~coarse).sum()),
             hidden_nonproduct=int((~exact & coarse).sum()),
             certified_nonproduct=int(safe.sum()), false_certificates=0)
    result[step]=row
    print(step, row)
Path("out/resolution.json").write_text(json.dumps(result,indent=1)+"\n")
