import json,glob
import numpy as np
from collections import Counter

def compare(pairs):
    w=Counter()
    for x,y in pairs:
        if x is None or y is None:
            w['missing']+=1
            continue
        w[['win','tie','loss'][1+int(x['test']>y['test'])-int(x['test']<y['test'])]]+=1
        w['pass']+=x['accepted']
        w['base_pass']+=y['accepted']
        w['large']+=x['cat']
        w['base_large']+=y['cat']
    return dict(w)

for shift in [0,168]:
    ds=[json.load(open(f)) for f in sorted(glob.glob('trial/*_'+str(shift)+'.json'))]
    for e in ['0.95','1.0','1.05','1.2']:
        def get(d,k):
            i=d['plans'][e+'_'+k]
            return None if i is None else d['rows'][i]
        print(shift,e,compare([(get(d,'intrinsic'),get(d,'raw')) for d in ds]),
              'graph vs math choices differ',sum(d['plans'][e+'_graph']!=d['plans'][e+'_math'] for d in ds))
    if shift: continue
    for k in ['native','raw','intrinsic']:
        rs=[d['rows'][d['plans']['1.05_'+k]] for d in ds]
        print(k,'mean coverage',np.mean([r['coverage'] for r in rs]),'mean NLL',np.mean([r['nll'] for r in rs]))
    for arm in [list(range(8)),[0]+list(range(8,15))]:
        assert all(sum(d['rows'][i]['n'] for i in arm)==352 for d in ds)
        print('median worker seconds',np.median([sum(d['rows'][i]['seconds'] for i in arm) for d in ds]))
ts=[json.load(open(f)) for f in sorted(glob.glob('timed/*.json'))]
def pick(d,k,mode):
    a=d[k]
    assert all(r['elapsed']<=1.5 for r in a['rows'])
    return a['rows'][a['plans'][mode]]
for arm in ['portfolio','raw']:
    print(arm,'completed',sum(len(d[arm]['rows']) for d in ts))
for mode in ['native','paid']:
    print('CPU',mode,compare([(pick(d,'portfolio',mode),pick(d,'raw','native')) for d in ts]))
