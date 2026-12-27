"""Run alongside archived tables. Exact reproduction assumes the same NumPy/BLAS."""
import csv
from unittest.mock import patch
import numpy as np
import run

world = run.world


def poison(*args):
    data = world(*args)
    y, train, check = data[:3]
    y[~(train | check)] = np.nan
    return data


def verify(seed, n, kind, follow):
    folder = 'follow' if follow else 'results'
    with open(f'{folder}/{kind}{n}.tsv') as f:
        rows = list(csv.reader(f,delimiter='\t'))
    expected = [row for row in rows if row[0] == str(seed)]
    spec = seed, n, kind, follow
    with patch.object(run,'world',poison):
        replay = [list(map(str,row)) for row in run.run(spec)]
    assert expected and replay == expected, spec
    print('OK', spec, len(replay))


if __name__ == '__main__':
    for n, kind in ((512,'signal'),(162,'signal'),(512,'null'),(512,'perm')):
        verify(72101,n,kind,False)
    for kind in ('signal','weak','null'):
        verify(73101,512,kind,True)
    for s in range(72101,72125):
        small, big = (world(s,n,'signal') for n in [162,512])
        assert (small[1] <= big[1]).all()
        for i in [0,2,3,4,5,6,7,8]:
            np.testing.assert_array_equal(small[i],big[i])
    print('OK nested data, split and template checks')
