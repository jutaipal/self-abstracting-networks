"""Pack or replay validation-selected parameter arrays. Run in a scratch directory."""
import sys
from pathlib import Path
import numpy as np
from evaluate_polish import FAST,SLOW,SEEDS

def names():
    for method in SLOW+FAST+['fast_kl_constant']:
        for seed in SEEDS if method in FAST else SEEDS[:1]:
            yield f'{method}_{seed}'

def pack():
    out={}
    for name in names():
        with np.load(name+'.npz') as f:
            for k,v in f.items():
                out[name+'__'+k]=v
    np.savez_compressed('parameters.npz',**out)

def restore(check=False):
    with np.load('parameters.npz') as store:
        for name in names():
            args={key:store[name+'__'+key] for key in ['a','delta','fc','epoch']}
            path=Path(name+'.npz')
            if check or path.exists():
                with np.load(path) as old:
                    for key,v in args.items():
                        np.testing.assert_array_equal(v,old[key])
            else:
                np.savez_compressed(path,**args)

if __name__=='__main__':
    {'pack':pack,'restore':restore,'check':lambda:restore(True)}[sys.argv[1]]()
