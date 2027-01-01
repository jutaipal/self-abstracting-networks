"""Compare the chronological controls with prior files and paired alternatives."""
import hashlib
import json
from pathlib import Path

import numpy as np

from controls import simulate
from experiment import cases, stress, trial, NOISE
from iron import catalog, transfers
from transfer import panels


def main():
    reg,frames = catalog()
    records = {}
    for i,keys in enumerate(transfers(reg,frames)):
        site = keys[0][0]
        p = panels([frames[k] for k in keys],"concurrent")
        verified,stress_count = 0,0
        digest = hashlib.sha256()
        for group,seed,truth,amp,kind,_ in cases(site,i):
            if truth!="common":
                continue
            out = trial(p,kind,seed,truth,amp,group)
            if group in ("original","fresh","unseen"):
                reference = simulate(p,"common",0.,seed)
                alt = trial(p,"gaussian",seed,"source",.55,group)
                for (s,d,x,y),v in zip(out,alt):
                    delta = .55*(-1)**(seed%2)*(1-2*s)*x/np.std(p[0][2])
                    np.testing.assert_allclose(y+delta,v[-1],rtol=1e-12,atol=1e-12)
                verified += 1
            else:
                reference = stress(p,kind,seed)
                stress_count += 1
            for a,b in zip(reference,out,strict=True):
                assert np.array_equal(a[-1],b[-1])
                digest.update(np.asarray(b[-1],dtype="<f8").tobytes())
        assert verified==128 and stress_count==1024
        records[site] = dict(paired=verified,separate=stress_count,digest=digest.hexdigest())
    Path("order.json").write_text(json.dumps(records,indent=1)+"\n")
    print(records)


if __name__=="__main__":
    main()
