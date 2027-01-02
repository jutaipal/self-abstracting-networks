"""Positive ring control and an apparatus-only stress test for the dual-scale rule."""
from pathlib import Path
import json
import sys

import numpy as np
from scipy.stats import ttest_1samp


def ring(phi,edge,cut):
    # Two paths of two bonds each. Only one Hamiltonian for a given flux.
    H = np.zeros((4,4),complex)
    for j in range(4):
        if cut and j==2:
            continue
        H[j,(j+1)%4] = np.exp(1j*phi*(j==edge))
    H = H + H.conj().T
    w,U = np.linalg.eigh(H)
    z = U @ (np.exp(-1j*np.pi*w/2)*U[0,:].conj())
    assert np.isclose(np.linalg.norm(z),1)
    return float(abs(z[2])**2)


def device(seed):
    # Mean latency and energy in arbitrary units as in Controller.lean.
    # No universal debit. Noise shared between readouts within a cell.
    rng = np.random.default_rng(seed)
    rows = []
    for swap in (False,True):
        for distance in (5,25):
            for sham in (False,True):
                noise = rng.uniform(-1,1,size=(100,2,2,2))
                fee = np.zeros((2,2,2))
                fee[1,1,1] = int(not sham)
                for name,base,d in [('latency',100,10),('energy',50,3)]:
                    y = base + d*fee + noise
                    for scale,c in [('additive',y),('log',np.log(y))]:
                        delta = np.diff(np.diff(np.diff(c,axis=1),axis=2),axis=3).ravel()
                        t,p = ttest_1samp(delta,0)
                        rows.append(dict(swap=swap,distance=distance,sham=sham,name=name,
                                         scale=scale,estimate=float(delta.mean()),stat=float(t),
                                         p=float(p)))
    return rows


if __name__=='__main__':
    rows = [dict(cut=cut,phase_pi=f,probabilities=[ring(np.pi*f,e,cut) for e in range(4)])
            for cut in (False,True) for f in (0,.5,1,1.5,2)]
    for r in rows:
        assert np.ptp(r['probabilities'])<1e-12
    assert rows[0]['probabilities'][0]>.999 and max(rows[2]['probabilities'])<1e-25
    assert np.ptp([r['probabilities'][0] for r in rows if r['cut']])<1e-12
    out = dict(ring=rows,controller={j:device(j) for j in [872013,872041]})
    for seed,c in out['controller'].items():
        print(seed, 'max active p',max(r['p'] for r in c if not r['sham']),
              'min sham p',min(r['p'] for r in c if r['sham']))
    Path(sys.argv[1]).write_text(json.dumps(out,indent=2)+'\n')
