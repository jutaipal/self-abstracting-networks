"""Follow-up on fresh PWM seeds after diagnosing the main-effect filter."""
from pathlib import Path
import argparse, gzip, json
import numpy as np
from helper_panel import load_bank, panel, digest, N, NTEST
from helper_compute import one, signature, ROOT
from helper_results import select, summary, paired

SEED=949400
SIZE=32
ARMS=['native','helper','open','algorithmic']
TYPES=['pwm','pwm_masked','pwm_null']
FILE=ROOT/'helper_pairs.jsonl.gz'
RESULT=ROOT/'helper_pairs.json'

def screen_pair(X,y):
    # Protect the strongest main effect. Rank products by empirical correlation
    # with the resulting residual. Never condition on the planted column indices.
    Z=X-X.mean(0)
    Z/=np.maximum(np.linalg.norm(Z,axis=0),1e-10)
    yc=y-y.mean()
    score=Z.T@yc
    top=int(np.argmax(np.abs(score)))
    res=yc-Z[:,top]*score[top]
    res-=res.mean()
    n=len(X)
    xx=X*X
    ss=xx.T@xx-(X.T@X)**2/n
    dot=X.T@(X*res[:,None])
    val=np.abs(dot)/np.sqrt(np.maximum(ss,1e-8))
    val[ss<=1e-8]=0.
    val[np.tril_indices(X.shape[1])]=0.
    pool={top}
    for _ in range(2):
        i,j=np.unravel_index(np.argmax(val),val.shape)
        if val[i,j]<=0:break
        pool.update([int(i),int(j)])
        val[i,j]=0.
    for k in np.argsort(-np.abs(Z.T@res),kind='stable'):
        if len(pool)==12:break
        pool.add(int(k))
    return np.array(sorted(pool))

def run(seed,k,bank):
    batch=panel('pwm_null' if k=='pwm_null' else 'pwm',seed,bank)
    X,y,rm,perm,shift,meta=batch
    if k=='pwm_masked':
        y=y+7.*X[:,0]
        meta.update(kind=k,y_hash=digest(y))
        meta['beta'][0]=9.
        batch=(X,y,rm,perm,shift,meta)
    order=np.random.default_rng([seed,81,TYPES.index(k)]).permutation(ARMS).tolist()
    fits={a:one(batch,a,screen_pair) for a in order}
    assert len({tuple(r['columns']) for r in fits.values()})==1
    return dict(panel=meta,arms=fits)

def duplicates(seed,bank,row):
    rng=np.random.default_rng([seed,731])
    pool=rng.choice(len(bank),500,replace=False)
    assert pool.tolist()==row['panel']['selection']
    seq=rng.integers(0,4,size=(N+2048,24),dtype=np.uint8)
    assert digest(seq)==row['panel']['seq_hash']
    cols=seq[:,4:20]
    codes=np.minimum(cols@(4**np.arange(16)),(3-cols[:,::-1])@(4**np.arange(16)))
    return len(np.intersect1d(codes[:-NTEST],codes[-NTEST:]))

def analyse(bank):
    rows={k:[] for k in TYPES}
    with gzip.open(FILE,'rt') as f:
        for line in f:
            r=json.loads(line)
            k=r['panel']['kind']
            assert r['panel']['seed']==SEED+len(rows[k])
            rows[k].append(r)
    assert all(len(v)==SIZE for v in rows.values())
    stats=dict()
    for k,v in rows.items():
        assert all(r['panel']['x_hash']==w['panel']['x_hash'] for r,w in zip(v,rows['pwm']))
        a=stats[k]=dict()
        a['test_central_duplicates']=sum(duplicates(r['panel']['seed'],bank,r) for r in v)
        a['available']=np.sum([r['arms']['native']['available'] for r in v],axis=0).tolist()
        for b in (160,320,'terminal'):
            d={arm:[select(r['arms'][arm],b) for r in v] for arm in ARMS}
            a[str(b)]={arm:summary(q) for arm,q in d.items()}
            if b==320 and k!='pwm_null':
                bo=np.random.default_rng(120270103).integers(0,SIZE,(20000,SIZE))
                a['comparison']=paired(d['helper'],d['native'],bo)
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('bank')
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    bank=load_bank(args.bank)
    if args.save:
        run(5198,'pwm',bank)
        with FILE.open('xb') as f:
            for seed in range(SEED,SEED+SIZE):
                for k in TYPES:
                    r=run(seed,k,bank)
                    f.write(gzip.compress((json.dumps(r,allow_nan=False,separators=(',',':'))+'\n').encode(),mtime=0))
                    f.flush()
                print(seed,flush=True)
    stats=analyse(bank)
    if args.save:
        RESULT.write_text(json.dumps(stats,allow_nan=False,indent=1,sort_keys=True)+'\n')
    else:
        assert json.loads(RESULT.read_text())==stats
        with gzip.open(FILE,'rt') as f:
            for k in TYPES:
                assert signature(json.loads(next(f)))==signature(run(SEED,k,bank))
    for k in TYPES:
        print(k,stats[k]['available'],[(a,stats[k]['320'][a]['hits_per_class']) for a in ARMS])
