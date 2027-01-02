"""Sensitivity of the blueprint's entanglement claim to a local noise channel."""
import json
import sys
from pathlib import Path

import numpy as np

# Same phase up to local unitaries. Depolarization commutes with local unitaries.
phase = 6.67430e-11*1e-28*2/1.054571817e-34*(1/2e-4+1/7e-4-2/4.5e-4)
psi = np.array([1,1,1,np.exp(1j*phase)])/2
rho = np.outer(psi,psi.conj())
red = lambda u: np.trace(u.reshape(2,2,2,2),axis1=1,axis2=3)
a = red(rho)
I = np.eye(2)/2
C = np.sin(phase/2)
results = []
for v in [1.,.85,.85/np.cos(phase/2)]:
    # Independent channels D_v(s) = v s + (1-v) I/2 for unit-trace inputs.
    r = v*v*rho+v*(1-v)*(np.kron(a,I)+np.kron(I,a))+(1-v)**2*np.kron(I,I)
    assert np.allclose(np.trace(r),1) and np.min(np.linalg.eigvalsh(r))>=-1e-14
    pt = r.reshape(2,2,2,2).transpose(0,3,2,1).reshape(4,4)
    vals = np.linalg.eigvalsh(pt)
    # The two diagonal Schmidt populations can be smaller than the lower
    # eigenvalue of the partially transposed off-diagonal block.
    expect = [(1-v)**2/4+v*(1+sign*np.cos(phase/2))/2 for sign in (-1,1)]
    expect += [(1-v*v)/4+sign*v*v*C/2 for sign in (-1,1)]
    assert np.max(np.abs(vals-np.sort(expect)))<1e-12
    results.append(dict(shrink=v,interference_visibility=2*abs(red(r)[0,1]),
                        partial_transpose=vals.tolist(),separable=bool(vals.min()>=0)))
assert [q['separable'] for q in results]==[False,True,True]
Path(sys.argv[1]).write_text(json.dumps(dict(phase=phase,concurrence=C,runs=results),indent=2)+'\n')
