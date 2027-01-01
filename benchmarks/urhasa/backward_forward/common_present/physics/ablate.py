"""2x2 calculation ablation. The scientific inputs and search spaces stay fixed."""
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import sys
import numpy as np
import compose
import fit
import checks


def wiring(a,b):
    return SimpleNamespace(mode='nested_inject',base_concept=SimpleNamespace(name=a),
         injected_concepts=[SimpleNamespace(name=b)], to_dict=lambda:dict(base=a,child=b))


def algebra(units):
    m = np.array(list(units.values()),dtype=float).T
    y = np.array([0.,1.,0.])
    p, _, rank, _ = np.linalg.lstsq(m,y,rcond=None)
    assert rank == len(units) and np.max(abs(m@p-y)) < 1e-12
    def formula(**values):
        answer = 1.
        for key,k in zip(units,p,strict=True):
            answer = answer*values[key]**k
        return answer
    return formula,dict(exponents=p)


def run(data,out):
    expected = {}
    for name in ('neutrons','dwarfs','clocks'):
        forecast = json.loads((out/(name+'.json')).read_text())
        expected[name]=forecast['composed'] if name=='clocks' else forecast['pred']['selected']
    results=[]
    for sc,ur in product((False,True), repeat=2):
        with ExitStack() as stack:
            if not sc:
                stack.enter_context(patch.object(compose,'bind',wiring))
                stack.enter_context(patch.object(checks,'bind',wiring))
            if not ur:
                stack.enter_context(patch.object(compose,'length',algebra))
                stack.enter_context(patch.object(checks,'length',algebra))
            n,fs,_ = compose.scales()
            a = fit.neutrons(data,n)
            b = fit.dwarfs(data,fs)
            # Re-evaluate the clock test through the same prediction code, using
            # a scratch location and the already frozen neutron inputs.
            from tempfile import TemporaryDirectory
            with TemporaryDirectory() as tmp:
                dest = Path(tmp)
                (dest/'neutrons.json').write_bytes((out/'neutrons.json').read_bytes())
                checks.forecast(data,dest)
                c = json.loads((dest/'clocks.json').read_text())
            pred = dict(neutrons=a['pred']['selected'],dwarfs=b['pred']['selected'],
                        clocks=c['composed'])
            error = {k:float(np.max(np.abs(np.array(v)/expected[k]-1))) for k,v in pred.items()}
            assert max(error.values())<1e-11
            results.append(dict(SC=sc,urHASA=ur,neutron_power=a['chosen_power'],
                dwarf_id=b['chosen'],clock_factor=c['chosen'],max_relative_delta=error,
                predictions=pred))
    fit.write(out/'ablations.json',results)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
