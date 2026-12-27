"""Replay, masking and control tests for the component experiments."""
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import component
import separate
import shrink
from component_summary import STAGES, KINDS


def replay(spec):
    stage,kind = spec
    first,_ = STAGES[stage]
    module = {'components':component,'separated':separate,'shrinkage':shrink}[stage]
    with (Path(stage)/(kind+'.tsv')).open() as f:
        ref = [r for r in csv.reader(f,delimiter='\t') if r[0]==str(first)]
    got = module.evaluate((first,kind),poison=True)
    assert ref and ref == [list(map(str,r)) for r in got], spec
    return spec


def baseline(kind):
    with open('follow/'+kind+'512.tsv') as f:
        expected = {(r['step'],r['arm']):r for r in csv.DictReader(f,delimiter='\t')
                    if r['seed']=='73101'}
    n = 0
    for _,t,a,*values in component.evaluate((73101,kind),poison=True):
        if t in (316,562,1000) and a in ('base','svd','pull','strict','init'):
            ref = expected[str(t),'gate' if a == 'strict' else a]
            np.testing.assert_allclose(np.array(values[:3],float),
                [float(ref[k]) for k in ('rmse','rare','other')],atol=1e-6,rtol=0)
            n += 1
    assert n == 15


def checks():
    rng = np.random.default_rng(317)
    for _ in range(30):
        base,raw,y = rng.normal(size=(3,32,32))
        check = rng.random((32,32)) < .2
        order = rng.permutation(32),rng.permutation(32)
        out = component.calibrate(base,raw,check,y,order)
        for key in ('matched','scrambled'):
            np.testing.assert_allclose(np.linalg.norm(out[key]-base),
                                       np.linalg.norm(out['local']-base),atol=1e-12)
        top,rest = separate.split_scale(base,raw,check,y)
        loss = np.linalg.norm((base+top+rest-y)[check])
        assert loss <= np.linalg.norm((out['global_scale']-y)[check])+1e-10
        identical = component.calibrate(base,base,check,y,order)
        for value in identical.values():
            np.testing.assert_array_equal(value,base)


if __name__ == '__main__':
    checks()
    for k in ('weak','signal','null'):
        baseline(k)
    with ProcessPoolExecutor(4) as pool:
        for spec in pool.map(replay,[(s,k) for s in STAGES for k in KINDS]):
            print('replayed',*spec)
    print('All checks passed')
