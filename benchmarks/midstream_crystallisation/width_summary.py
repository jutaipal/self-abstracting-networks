"""Aggregate paired widths and the independent 64 x 64 follow-up."""
import csv
import numpy as np
import width_pilot as w
import width_large as large
from rollback import METHODS, KINDS, READS

def emit(writer,*values):
    writer.writerow([f'{v:.7g}' if isinstance(v,float) else v for v in values])


def analyse(kind,big,means,pairs):
    n = 64 if big else 32
    first,size = (large.FIRST,large.COUNT) if big else (w.FIRST,w.COUNT)
    seeds = range(first,first+size)
    widths = (7,) if big else w.WIDTHS
    with (w.OUT/(('large_' if big else '')+kind+'.tsv')).open() as f:
        rows = list(csv.DictReader(f,delimiter='\t'))
    arms = sorted(set((r['method'],r['policy']) for r in rows))
    table = {(int(r['width']),int(r['step']),int(r['seed']),r['method'],r['policy']):r for r in rows}
    assert len(rows)==len(table)==len(READS)*size*len(widths)*10
    # The same resampled worlds for every contrast.
    ix = np.random.default_rng(85103).integers(size,size=(10000,size))
    weights = np.stack([(ix==i).mean(1) for i in range(size)],1)
    for t in READS:
        def series(rank,m,p,key):
            return np.array([float(table[rank,t,s,m,p][key]) for s in seeds])
        def contrast(lhs,rhs):
            if t==562:
                return
            for k in ('rare','all'):
                d = series(*lhs,k)-series(*rhs,k)
                lo,hi = np.quantile(weights@d,[.025,.975])
                emit(pairs,n,kind,t,*lhs,*rhs,k,d.mean(),lo,hi,sum(d<0),sum(d==0),size)
        for rank in widths:
            for m,p in arms:
                emit(means,n,kind,rank,t,m,p,*(series(rank,m,p,k).mean() for k in w.HEADER[5:]))
            contrast((rank,'none','none'),(rank,'gd','gd'))
            for m in METHODS:
                for a,b in [('plain','always'),('weighted','always'),('whole','always'),
                            ('plain','none'),('whole','none'),('always','none')]:
                    contrast((rank,m,a),(rank,'none' if b=='none' else m,b))
        if not big:
            for m,p in arms:
                contrast((7,m,p),(3,m,p))


if __name__=='__main__':
    with (w.OUT/'means.tsv').open('w') as f,(w.OUT/'pairs.tsv').open('w') as h:
        a,b = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,h))
        a.writerow(['n','kind','width',*w.HEADER[2:]])
        b.writerow('n kind step width method policy ref_width ref_method ref_policy metric delta lo hi wins ties count'.split())
        for big in (False,True):
            for kind in KINDS:
                analyse(kind,big,a,b)
