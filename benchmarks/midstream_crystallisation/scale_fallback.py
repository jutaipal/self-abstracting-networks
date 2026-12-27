"""Exploratory replay of a policy chosen after inspecting the arm means."""
import csv
from pathlib import Path
import numpy as np

out = Path('scale8')
with (out/'refit.tsv').open() as h:
    accept = {(r['kind'],int(r['seed'])):bool(int(r['accepted'])) for r in csv.DictReader(h,delimiter='\t')}
with (out/'fallback.tsv').open('w') as h:
    w = csv.writer(h,delimiter='\t',lineterminator='\n')
    w.writerow('kind step arm ref n cross within overall catastrophic delta lo hi'.split())
    for k in ('two','four','scramble'):
        with (out/(k+'.tsv')).open() as g:
            data = {(int(r['seed']),int(r['step']),r['arm']):r for r in csv.DictReader(g,delimiter='\t')}
        seeds = sorted(s for kind,s in accept if kind==k)
        ix = np.random.default_rng(88402).integers(len(seeds),size=(10000,len(seeds)))
        for t in (662,1000,1778):
            def policy(a):
                rows = [data[s,t,('refit' if accept[k,s] else 'adaptive') if a=='fallback' else a] for s in seeds]
                return np.array([[float(r[b]) for r in rows] for b in ('cross','within','overall','catastrophic')])
            x = policy('fallback')
            for ref in ('gd','adaptive','refit'):
                d = x[0]-policy(ref)[0]
                w.writerow([k,t,'fallback',ref,len(seeds),*x.mean(1),d.mean(),
                            *np.quantile(d[ix].mean(1),[.025,.975])])
