"""Additional stress test after locking the real data. No tuning or model selection."""
import sys
from pathlib import Path
import numpy as np
from san.hasa.urhasa import UrHASA
from ..train import write


def run(out):
    result = []
    for seed in range(45100,45228):
        rng = np.random.default_rng(seed)
        null = rng.normal(size=(16,32,3))
        ix = int(rng.integers(8))
        positive = null.copy()
        positive[:,4*ix:4*(ix+1),0] += 4
        row = dict(seed=seed,target=ix)
        for name,x in [('null',null),('planted',positive)]:
            rule = UrHASA.discover_f45(x,np.arange(len(x)),draws=199,seed=seed+10000)
            row[name]=dict(bins=rule.bins,index=rule.index,p=rule.p,flag=rule.supported)
        result.append(row)
    write(out/'controls.json',result)
    print('null alarms',sum(r['null']['flag'] for r in result),
          'planted exact',sum(r['planted']['flag'] and r['planted']['bins']==8 and
                              r['planted']['index']==r['target'] for r in result))


if __name__=='__main__':
    run(Path(sys.argv[1]))
