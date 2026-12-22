import numpy as np
from pathlib import Path
import sys
folder=Path(sys.argv[1])
print('source\tword\toccurrences\tcarriers\tassigned_effect')
for tag in ('sahu','dream'):
    with np.load(folder/(tag+'_uniform.npz')) as a,np.load(folder/(tag+'_markov.npz')) as b:
        for key in ('sites','count','split','words','y','clean','beta'):
            np.testing.assert_array_equal(a[key],b[key])
        np.testing.assert_allclose(a['count']@a['beta'],a['clean'])
        for w,n,m,v in zip(a['words'],a['count'].sum(0),(a['count']>0).sum(0),a['beta']):
            print(tag,w,n,m,v,sep='\t')
