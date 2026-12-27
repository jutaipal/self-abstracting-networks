"""Aggregate world-level paired differences. All changes are arm minus reference."""
import csv
import numpy as np
from pathlib import Path

path = Path('repairs')
def emit(writer,*fields):
    writer.writerow([f'{v:.7g}' if isinstance(v,float) else v for v in fields])


def summarise(stage,kind,rows,means,pairs):
    table = {(int(r['seed']),int(r['step']),r['arm']):r for r in rows}
    runs,steps,arms = map(lambda x: sorted(set(x)),zip(*table))
    assert len(rows)==len(table)==len(runs)*len(steps)*len(arms)
    assert len(runs)==(24 if stage=='pilot' else 32)
    targets = ['alternate','plumber','hybrid']
    refs = ['gd','alternate','plumber']
    if stage=='pilot':
        refs += ['fast','once','random','kick','curvature']
    else:
        refs += ['momentum','early_once']
    comparisons = [(a,b) for a in targets for b in refs if a!=b]
    if stage!='pilot':
        comparisons += [(a,'prior') for a in ('prior_alternate','prior_plumber','wrong','hybrid')]
    ix = np.random.default_rng(83410).integers(len(runs),size=(10000,len(runs)))
    for t in steps:
        def series(arm,key):
            return np.array([float(table[s,t,arm][key]) for s in runs])
        for a in arms:
            emit(means,stage,kind,t,a,*(series(a,k).mean() for k in ('all','rare','other','signed','fp','edits')))
        if t not in (316,1000):
            continue
        for a,b in comparisons:
            for k in ('rare','all'):
                d=series(a,k)-series(b,k)
                lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
                emit(pairs,stage,kind,t,a,b,k,d.mean(),lo,hi,sum(d<0),sum(d==0))


if __name__=='__main__':
    with (path/'means.tsv').open('w') as f,(path/'paired.tsv').open('w') as h:
        mw,pw=(csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,h))
        mw.writerow('stage kind step arm all rare other signed fp edits'.split())
        pw.writerow('stage kind step arm reference metric delta lower upper wins ties'.split())
        for kind in ('signal','weak','null','dormant','perm'):
            with (path/(kind+'.tsv')).open() as inp:
                summarise('pilot',kind,list(csv.DictReader(inp,delimiter='\t')),mw,pw)
        with (path/'replicate.tsv').open() as inp:
            rep=list(csv.DictReader(inp,delimiter='\t'))
        for kind in ('signal','weak','null'):
            summarise('replication',kind,[r for r in rep if r['kind']==kind],mw,pw)
    with (path/'check.log').open() as inp:
        rows=[r.split() for r in inp if r.startswith('ms ')]
    for arm in sorted({r[2] for r in rows}):
        print(arm,np.median([float(r[3]) for r in rows if r[2]==arm]))
