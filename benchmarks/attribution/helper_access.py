"""Diagnostic ceiling under supplied access to all relevant inputs, with five decoys."""
import argparse, json, gzip
import numpy as np
from helper_panel import panel, load_bank, digest
from helper_compute import one, ROOT, signature
from helper_results import select, summary
from helper_pairs import duplicates

OUT=ROOT/'helper_access.jsonl.gz'
RESULT=ROOT/'helper_access.json'
SEED=949500
N=32
ARMS=['native','helper','open']
KINDS=['pwm','pwm_masked','pwm_null']

def run(k,seed,bank):
    X,y,rm,perm,shift,meta=panel('pwm_null' if k=='pwm_null' else 'pwm',seed,bank)
    # The evaluator supplies a candidate library enriched with the seven relevant
    # inputs and five unrelated columns. It reveals neither supports nor effects.
    idx=perm[perm<12]
    assert len(idx)==12
    if k=='pwm_masked':
        y=y+7.*X[:,0]
        meta.update(kind=k,y_hash=digest(y))
        meta['beta'][0]=9.
    def supplied(x,y):
        return np.flatnonzero(perm<12)
    batch=(X,y,rm,perm,shift,meta)
    order=np.random.default_rng([seed,509,KINDS.index(k)]).permutation(ARMS).tolist()
    a={arm:one(batch,arm,supplied) for arm in order}
    assert all(v['columns']==idx.tolist() and all(v['available']) for v in a.values())
    return dict(panel=meta,arms=a)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bank')
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    bank=load_bank(args.bank)
    if args.save:
        run('pwm',5197,bank)
        with OUT.open('xb') as f:
            for seed in range(SEED,SEED+N):
                for k in KINDS:
                    r=run(k,seed,bank)
                    f.write(gzip.compress((json.dumps(r,separators=(',',':'),allow_nan=False)+'\n').encode(),mtime=0))
                    f.flush()
                print(seed,flush=True)
    rows={k:[] for k in KINDS}
    with gzip.open(OUT,'rt') as f:
        for row in map(json.loads,f):
            k=row['panel']['kind']
            assert row['panel']['seed']==SEED+len(rows[k])
            if not args.save and not rows[k]:
                assert signature(row)==signature(run(k,SEED,bank))
            rows[k].append(row)
    r={}
    for k,items in rows.items():
        assert len(items)==N
        r[k]={str(b):{a:summary([select(v['arms'][a],b) for v in items]) for a in ARMS}
              for b in (160,320,'terminal')}
        r[k]['test_central_duplicates']=sum(duplicates(v['panel']['seed'],bank,v) for v in items)
        print(k,[r[k]['320'][a]['hits_per_class'] for a in ARMS])
    if args.save:
        RESULT.write_text(json.dumps(r,indent=1,sort_keys=True,allow_nan=False)+'\n')
    else:
        assert json.loads(RESULT.read_text())==r
