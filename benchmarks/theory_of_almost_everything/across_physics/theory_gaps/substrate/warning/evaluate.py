"""Frozen replay and separate hindsight constraints."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
import study as s
import wire


def evaluate(folder,out):
    plans=json.loads((out/'frozen.json').read_text())['plans']
    shifts=json.loads((out/'shifts.json').read_text())
    rows=[]
    audit={}
    train=None
    for group in ['train','test']:
        files,run,h,z,y=s.data(folder,group)
        now=h[:,0,1]
        x=s.features(h)
        # Predictions themselves are evaluated rowwise from the literal program.
        histories=h.tolist()
        assert np.array_equal(x,np.array([[wire.score(row,j) for row in histories] for j in range(12)]))
        keys=h.reshape(len(y),-1)
        if group=='train':
            train=set(map(tuple,keys))
        keys_both=np.column_stack([keys,z])
        check=dict(files=files,n=len(y),history_hits=sum(tuple(a) in train for a in keys),
                   worst_intermediate=int(abs(z-y).max()),levels={})
        audit[group]=check
        for i,e in enumerate(s.TOL):
            p=plans[str(e)]
            j,t=p['rule']
            bad=abs(now-y)>e
            def quality(rule):
                v,k=rule
                flag=x[v]>=k
                return float((flag[bad].mean()+(~flag[~bad]).mean())/2)
            null=[quality(v['rules'][i]) for v in shifts]
            best=s.select(x,now,z,y,e)
            if group=='train':
                assert best==p['plan']
            # Conflicting labels across identical observations, even for arbitrary lookup.
            def ambiguity(a):
                _,index=np.unique(a,axis=0,return_inverse=True)
                idx=index.ravel()
                no=np.bincount(idx,weights=~bad)
                yes=np.bincount(idx,weights=bad)
                lo=np.full(len(no),64)
                hi=np.zeros(len(no),int)
                np.minimum.at(lo,idx,y)
                np.maximum.at(hi,idx,y)
                return dict(mixed=int(((no>0)&(yes>0)).sum()),
                            min_alarm_miss=int(np.minimum(no,yes).sum()),
                            impossible_cells=int(((hi-lo)>2*e).sum()))
            # Even an oracle may be unable to choose a usable prefix or the base.
            errs=np.stack([abs(z//w*w+w//2-y) for w in [32,16,8,4,2,1]])
            check['levels'][e]=dict(history=ambiguity(keys),plus_next=ambiguity(keys_both),
                impossible_any_prefix=int((bad&(errs.min(axis=0)>e)).sum()),
                hindsight=best,shifted_test_balanced=null,balanced=quality((j,t)),
                null_at_least_as_good=sum(v>=quality((j,t)) for v in null))
            packets={'never':s.message(0),'alarm_full':s.message(6,j,t),
                     'last_change':s.message(6,5,e+1),'priced':bytes.fromhex(p['plan']['packet'])}
            packets.update({'always'+str(b):s.message(b) for b in range(1,7)})
            for method,m in packets.items():
                # Only the first stage can decide to request the next measurement.
                first=[wire.start(m,a) for a in histories]
                ask=np.array([b>0 for _,b in first])
                payload=[msg+(wire.update(b,int(z[k])) if b else '') for k,(msg,b) in enumerate(first)]
                bits=np.array(list(map(len,payload)))
                err=abs(np.array([wire.read(m,msg) for msg in payload])-y)
                miss=err>e
                for r,file in enumerate(['all']+files):
                    v=np.ones(len(y),bool) if r==0 else run==r-1
                    def n(a):
                        return int((v&a).sum())
                    fee=s.PROGRAM+8*len(m)+int(bits[v].sum())
                    if not r and group=='train' and method=='priced':
                        assert fee==best['bits'] and n(miss)==best['miss']
                    rows.append(dict(group=group,file=file,e=e,method=method,n=int(v.sum()),
                        actual=n(bad),asks=n(ask),tp=n(ask&bad),fp=n(ask&~bad),
                        rescued=n(bad&~miss),induced=n(~bad&miss),miss=n(miss),
                        worst=int(err[v].max()),severe=n(err>2*e),total_bits=fee))
    s.save(out,'audit.json',audit)
    with (out/'scores.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
