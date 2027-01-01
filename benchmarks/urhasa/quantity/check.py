"""Verify paired counts directly from the archived arrays and write a compact ledger."""
import json
import hashlib

import numpy as np

from evaluate import metrics, DEST
from terrain import SEEDS,PANELS,grammar,rows,digest
from followup import enriched


def ledger():
    counts = {}
    for seed in SEEDS:
        def load(k):
            return json.loads((DEST/f'{seed}_{k}.json').read_text())
        trial = load('diverse')
        assert trial['training_hashes'][1]==load('standard')['training_hashes'][1]
        assert trial['training_hashes'][0]==digest(*enriched(seed)[:2])
        with np.load(DEST/f'{seed}_intervention.npz') as extra, np.load(DEST/f'{seed}_raw.npz') as raw:
            for panel in PANELS:
                x,y,g = rows(seed,panel)
                row = metrics(extra[panel],extra[panel+'_reversed'],y,g,grammar(seed)[1])
                assert trial['test'][panel]==row
                for method in ('writer','direct','standard','no_position','hybrid','diverse','standard_null'):
                    p = extra[panel] if method=='diverse' else raw[panel+'_'+method]
                    calls = np.argmax(p,axis=1).reshape(-1,10)
                    target = y.reshape(-1,10)
                    selected = g!=0
                    ok = (calls==target)[selected]
                    a = ok[:,[1,2]].ravel()
                    b = ok[:,[6,7]].ravel()
                    both = int((a&b).sum())
                    if method=='hybrid':
                        assert np.all(a==b)
                    group = counts.setdefault(panel,{}).setdefault(method,[])
                    group.append(dict(seed=seed,n=len(a),base=int(a.sum()),reverse=int(b.sum()),
                                      both=both,reverse_only=int((b&~a).sum()),
                                      neither=int((~a&~b).sum()),
                                      all_correct=int((calls==target).sum()),all_n=y.size))
    result = {}
    for panel,t in counts.items():
        result[panel] = {}
        for name,items in t.items():
            result[panel][name] = {k:sum(i[k] for i in items) for k in items[0] if k!='seed'}
    summary = json.loads((DEST/'summary.json').read_text())
    primary = result['new20']
    for k in primary:
        if k!='diverse':
            assert abs(summary['mean']['new20'][k]['novel_joint']-
                       primary[k]['both']/primary[k]['n'])<1.e-12
    return {'totals':result,'seeds':counts,'primary_p':summary['two_sided_p']}


if __name__=='__main__':
    r = ledger()
    (DEST/'pairs.json').write_text(json.dumps(r,indent=1)+'\n')
    print(r['totals']['new20'])
    for p in PANELS:
        print(p,[(k,v['both']) for k,v in r['totals'][p].items()])
    files = sorted(p for p in DEST.iterdir() if p.suffix in ('.npz','.json'))
    (DEST/'SHA256SUMS').write_text(''.join(
        hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n' for p in files))
