"""Freeze numerical interventions before opening any switch worlds."""
import numpy as np
from fit import save
from .simulator import banks,history
from .learn import fit,OUT,response_table

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    fits,inputs={},{}
    for s,abc in banks():
        samples,x,y,pools=history(s,abc)
        rec=fit(samples,x,y,pools[0],s)
        fits[str(s)]=rec
        for k,a in dict(x=x,y=y,pools=pools).items():
            inputs[f'{s}_{k}']=a
        print(s,rec['grammar']['order'],rec['support']['ambiguous'],
              [(k,t.get('margin')) for k,t in rec['tests'].items()],flush=True)
    save(OUT/'frozen.json',dict(fits=fits,gate=response_table()))
    np.savez_compressed(OUT/'inputs.npz',**inputs)
