"""Independent SC-only check of the primary endpoint. No symbolic writer."""
import json
from pathlib import Path
import numpy as np
from san.visionary.semantic_composer import SemanticComposer

from compare import direct
from sources import plan,demonstrations
from terrain import trials,oracle,experiments,weights


def direct_test(s,abc,p):
    learned = []
    for i,(x,y) in enumerate(demonstrations(s,abc)):
        fitted = SemanticComposer().compose_numeric(x,y,seed=s*10+i).stabilizer_
        v = np.zeros(len(y))
        specs = []
        for (kind,idx),w in zip(fitted.term_specs_,fitted.term_weights_,strict=True):
            specs.append((kind,list(map(int,idx)),float(w)))
            if round(w):
                assert kind in ('lin','pair_prod')
                v += round(w)*np.prod(x[:,idx],axis=1)
        learned.append(dict(sc_specs=specs,accepted=bool(np.max(abs(v-y))<1.e-8)))
    library = dict(evidence=learned)
    inputs = experiments(s)[:,0]
    grid = np.indices((4,4,4)).reshape(3,-1).T
    pts = np.vstack([inputs,grid])
    values = direct(library,pts)
    t = trials()
    actual = oracle(abc,t,pts).T
    available = set(map(tuple,values[:,len(inputs):]))
    present = np.array([tuple(row) in available for row in actual[:,len(inputs):]])
    counts = (actual[:,:len(inputs),None]==values[None,:,:len(inputs)].transpose(0,2,1)).sum(2)
    w = weights(p,t)['stable']
    exact = w @ (present[:,None]/np.maximum(counts,1))
    unique = w @ (present[:,None]&(counts==1))
    return dict(learned=learned,coverage=int(present.sum()),distinct=len(available),
                exact=exact.tolist(),unique=unique.tolist())


if __name__=='__main__':
    records = {}
    for s,abc,p in plan():
        records[str(s)] = r = direct_test(s,abc,p)
        print(s,r['coverage'],r['distinct'],np.mean(r['exact']),np.mean(r['unique']))
    Path('results/direct.json').write_text(json.dumps(records,allow_nan=False)+'\n')
