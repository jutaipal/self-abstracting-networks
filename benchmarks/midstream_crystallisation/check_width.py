"""Verify nested width initialisation, test masking and saved copies."""
from unittest.mock import patch
import csv
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import width_pilot as w
import width_large as large
import rollback as r


def verify(args):
    big,kind = args
    first = large.FIRST if big else w.FIRST
    run = large.run if big else w.pair
    a,b = run((first,kind),poison=True)
    for rows,ext in ((a,'.tsv'),(b,'_events.tsv')):
        with (w.OUT/(('large_' if big else '')+kind+ext)).open() as f:
            ref = [row for row in csv.reader(f,delimiter='\t') if row[1]==str(first)]
        assert ref==rows and ref,(big,kind,ext)
    return args


def force(sign):
    def rule(y,old,new,weights):
        x = np.full(len(old),sign)
        return x,x
    with patch.object(r,'decide',rule):
        rows,log = r.run((large.FIRST,'weak'),width=7,dataset=large.large_world)
    assert log and all(int(x[8])==int(sign>0) for x in log)
    data = {(x[1],x[2],x[3]):x[4:] for x in rows}
    for (t,m,p),v in data.items():
        if p in ('plain','weighted'):
            assert v==data[(t,'none','none') if sign>0 else (t,m,'always')]


if __name__=='__main__':
    for seed in range(w.FIRST,w.FIRST+w.COUNT):
        a,b = [r.initial_factors(seed,np.random.default_rng(seed),k) for k in (3,7)]
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y[:,:,:3])
    for seed in range(large.FIRST,large.FIRST+large.COUNT):
        a,b = (large.large_world(seed,k) for k in ('weak','null'))
        np.testing.assert_array_equal(np.sign(a[5]),np.sign(b[5]))
        for j in (1,2,3,6,7,8,10):
            np.testing.assert_array_equal(a[j],b[j])
        np.testing.assert_allclose(a[0]-b[0],a[5],atol=1e-12)
        assert [m.sum() for m in a[1:4]]==[2048,768,1280]
    force(1)
    force(-1)
    with ProcessPoolExecutor(3) as pool:
        for big,kind in pool.map(verify,[(big,k) for big in (False,True) for k in r.KINDS]):
            print('replayed',64 if big else 32,kind)
    print('Nested initialisation, paired splits, forced rollback/acceptance and masked replay passed')
