"""Join original cell annotations to the frozen connectome models by ID."""
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat

from packet import decode
from sources import load

RESULTS = Path(__file__).resolve().parent.parent / 'results'
TAGS = ['worm','gap','fly','all']
FLY = ['sensory','ascending','LN','PN','PN-somato','LHN','KC','MBIN','MBON','MB-FBN','MB-FFN','CN','pre-DN-SEZ','pre-DN-VNC','DN-SEZ','DN-VNC','RGN','unassigned']
WORM = ['S','I','M','mixed']
def annotations(folder,ids,tag):
    if tag in ('worm','gap'):
        p=folder/'NeuronTypeOrdered_040903.mat'
        assert hashlib.sha256(p.read_bytes()).hexdigest()=='5baec9fa9ffad32eec0429c962f5d3e1ebb2da35ce612f91499da1dad5c03c17'
        orig=loadmat(folder/'ConnOrdered_040903.mat',simplify_cells=True)['Neuron_ordered']
        labels=loadmat(p,simplify_cells=True)['NeuronType_ordered']
        d={str(i):str(s) for i,s in zip(orig,labels,strict=True)}
        return [[d[i][2:] if len(d[i])==3 else 'mixed',d[i][1],d[i]] for i in ids]
    with ZipFile(folder/'S1.zip') as z:
        records=csv.DictReader(z.read('Supplementary-Data-S1/annotations.csv').decode('utf-8-sig').splitlines())
        lookup={}
        for row in records:
            for key in ('left_id','right_id'):
                id_=row[key].strip()
                if id_=='no pair':continue
                assert id_ not in lookup
                lookup[id_]=[row['celltype'],key[0].upper(),row['additional_annotations']]
    data=[lookup.get(i,['unassigned','','']) for i in ids]
    assert sum(a[0]=='unassigned' for a in data)==346
    return data

def get(folder,tag):
    ids,w=load(folder,tag)
    annotation=annotations(folder,ids,tag)
    models={}
    for mode in ('selected','neutral','mixed'):
        m=decode((RESULTS/f'{tag}_{mode}.cgm').read_bytes())
        assert ids==m.ids and np.array_equal(w,m.adjacency())
        models[mode]=m
    return ids,w,annotation,models

def get_terms(m):
    ratios=m.coefficients()
    for i,k,r,js,gs in m.factors:
        pair=[[i,ratios[r][0]],[k,ratios[r][1]]]
        group=[list(t) for t in zip(js,gs,strict=True)]
        yield [group,pair] if m.transposed else [pair,group]
