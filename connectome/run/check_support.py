"""Inspect role support of the top shared-input hit without expanding other paths."""
from source import circuit
from local_extension import shared_input_seeds
from extension_fast import extend
import numpy as np

a,_,_=circuit('worm','higher')
a=a>0
emb=list(shared_input_seeds(a))
first=extend(a,emb)[1]
hits=extend(a,first)[549]
ids=np.flatnonzero(np.load('../data/worm.npz')['labels']=='I')
print('distinct sets',len(set(tuple(sorted(p)) for p in hits)))
for j,col in enumerate(zip(*hits)):
 print(j,len(set(col)),sorted(int(ids[i]) for i in set(col)))
from scipy.io import loadmat
names=loadmat('../data/worm.mat',simplify_cells=True)['Neuron_ordered']
for i in (47,55,169,230):print(i,names[i])
