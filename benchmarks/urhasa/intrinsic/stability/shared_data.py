"""Snapshots with disjoint group IDs across all five splits."""
import pandas as pd
import numpy as np
import zipfile
from hashlib import sha256
from pathlib import Path

def split(d,x,y,g,unit,seed,proportions=(.4,.55,.70,.85)):
    x=np.asarray(x,float)
    y=np.asarray(y,float)
    assert x.shape==(len(y),8) and np.isfinite(x).all() and np.isfinite(y).all()
    keys,ids=np.unique(np.asarray(g),return_inverse=True)
    ranks=np.random.default_rng(seed).permutation(len(keys))
    partition=np.searchsorted(proportions,(ranks[ids]+.5)/len(keys))
    parts=[partition==i for i in range(5)]
    assert all(m.sum()>=32 for m in parts)
    return x,y,parts,unit,ids

def sources(folder):
    p,=Path(folder).glob('plotnine*.whl')
    with zipfile.ZipFile(p) as z:
        for name in ['midwest','diamonds','txhousing']:
            f='plotnine/data/'+name+'.csv'
            d=pd.read_csv(z.open(f))
            if name=='midwest':
                cols=['area','poptotal','popdensity','popadults','perchsd','percollege','percprof','inmetro']
                values=split(d,d[cols],d.percbelowpoverty,d.state,.01,4139,(.2,.4,.6,.8))
            elif name=='diamonds':
                d=d[(d[['x','y','z']]>0).all(axis=1)].sample(n=4000,random_state=4177).copy()
                for c,levels in [('cut','Fair Good VeryGood Premium Ideal'),('color','J I H G F E D'),
                                 ('clarity','I1 SI2 SI1 VS2 VS1 VVS2 VVS1 IF')]:
                    d[c]=d[c].str.replace(' ','').map({v:i for i,v in enumerate(levels.split())})
                cols=['carat','cut','color','clarity','depth','table','x','y']
                values=split(d,d[cols],d.price,d.carat,1.,4201)
            else:
                # Exclude contemporaneous transaction volume and inventory ratios.
                d=d.dropna(subset=['sales','listings','median']).copy()
                angle=d.month*np.pi/6
                for i in [1,2]:
                    d[f'sin{i}']=np.sin(i*angle)
                    d[f'cos{i}']=np.cos(i*angle)
                cols=['listings','median','month','year','sin1','cos1','sin2','cos2']
                values=split(d,d[cols],d.sales,d.city,1.,4229)
            yield name,values,cols,sha256(z.read(f)).hexdigest()
    with zipfile.ZipFile(Path(folder)/'wine.zip') as z:
        files=['winequality-red.csv','winequality-white.csv']
        d=pd.concat([pd.read_csv(z.open(f),sep=';').assign(white=i) for i,f in enumerate(files)])
        cols=['white','alcohol','volatile acidity','sulphates','density','residual sugar','pH','chlorides']
        g=d.groupby(cols).ngroup()
        yield 'wine',split(d,d[cols],d.quality,g,.1,4241),cols,sha256(b''.join(z.read(f) for f in files)).hexdigest()
