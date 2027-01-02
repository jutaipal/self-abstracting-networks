"""Exhaustive offline policy bank. No deployment job is used for learning."""
from pathlib import Path
from time import process_time as cpu
from collections import defaultdict
import sys
import numpy as np
from load_blocks import jobs,GASES
from load_forms import Layer1,discover,WORK
from check_entry import save

SETTINGS=[(b,k) for b in (48,128) for k in ('abs','105','95')]
FAIL=2**40

def limit(j,raw,k):
    if k=='abs':return int((j.part==1).sum())*30000**2
    return raw[0].sse*int(k)**2//10000

def offer_line(pool,b,e):
    parts=[f'{b},{e}']
    for m in range(64):
        part=str(WORK[m]) if m in pool else '100000000'
        if m in pool:
            part+=';'+';'.join(r.line() for r in pool[m])
        parts.append(part)
    return ' '.join(parts)

def grid(pool,b,e):
    # Sorted integer keys include cumulative work even for abstention.
    raw=WORK[0]
    def candidates(i):
        return [(r.run,r.bits) for r in pool[i] if r.sse<=e]
    eligible=[candidates(i) for i in range(64)]
    def after(i,j):
        paid=raw
        active=eligible[0]
        if i and paid+WORK[i]<=b:
            paid+=WORK[i]
            active=active+eligible[i]
            if j and j!=i and paid+WORK[j]<=b:
                paid+=WORK[j]
                active=active+eligible[j]
        return paid+min([FAIL]+[4096*bits+run for run,bits in active if paid+run<=b])
    return np.array([[after(i,j) for j in range(64)] for i in range(64)],dtype='int64')

def brute(decks):
    # Score every ordered (first, miss, gain) triple, even equivalent stops.
    totals=np.zeros((64,64,64),dtype='int64')
    for deck in decks:
        better=deck[:,0]<deck[0,0]
        totals+=np.where(better[:,None,None],deck[:,None,:],deck[:,:,None])
    best=np.unravel_index(totals.argmin(),totals.shape)
    return [*map(int,best),int(totals[best])]

def train(path,out):
    out.mkdir(exist_ok=False)
    scores,manifest,clocks=[],[],[]
    panels=defaultdict(list)
    rows=defaultdict(list)
    for j in jobs(path,True,manifest):
        t=cpu()
        bank=Layer1(j.x,j.part==0)
        pool={m:discover(bank,j,m) for m in range(64)}
        elapsed=cpu()-t
        clocks.append(dict(job=j.tag(),cpu=elapsed,work=sum(WORK)))
        scores.extend(r.record(j.tag()) for group in pool.values() for r in group)
        for b,k in SETTINGS:
            tag=f'{j.gas}_{b}_{k}'
            e=limit(j,pool[0],k)
            panels[tag].append(grid(pool,b,e))
            rows[tag].append(offer_line(pool,b,e))
        print(j.tag(),len(scores),round(elapsed,3),flush=True)
    assert all(len(x)==6 for x in panels.values())
    save(out/'train.tsv',scores)
    save(out/'development.tsv',manifest)
    save(out/'setup_cpu.tsv',clocks)
    with (out/'problem.txt').open('w') as f,(out/'brute.txt').open('w') as g:
        for tag,panel in panels.items():
            print(tag,'fit',*rows[tag],sep='|',file=f)
            print(tag,*brute(panel),file=g)
if __name__=='__main__':train(*map(Path,sys.argv[1:]))
