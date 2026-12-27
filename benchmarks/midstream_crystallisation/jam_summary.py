"""World-paired contrasts. Random site is the expectation over all four interventions."""
from pathlib import Path
import csv
import numpy as np

OUT = Path('logjams')
def summarize(dataset,kind,step,writer):
    with (OUT/(dataset+'.tsv')).open() as h:
        rows = [r for r in csv.DictReader(h,delimiter='\t') if r['kind']==kind and int(r['step'])==step]
    seeds = sorted({int(r['seed']) for r in rows})
    arms = sorted({r['arm'] for r in rows})
    n = len(seeds)
    assert n==(48 if dataset=='confirm' else 64)
    d = {(int(r['seed']),r['arm']):r for r in rows}
    assert len(d)==len(rows)==n*len(arms)
    def col(a,k):
        return np.array([float(d[s,a][k]) for s in seeds])
    stats = {a:np.stack([col(a,k) for k in ('cross','within','all','catastrophic')]) for a in arms}
    stats['uniform'] = np.mean([stats['site'+str(i)] for i in range(4)],axis=0)
    for a in ['motif','treatment','dense']:
        if a not in arms:
            continue
        sites = col(a,'site')
        for i,j in enumerate(sites):
            np.testing.assert_allclose(stats[a][:,i],stats['site'+str(int(j)) if j>=0 else 'gd'][:,i])
        stats[a+'_uniform'] = np.where(sites>=0,stats['uniform'],stats['gd'])
    ix = np.random.default_rng(87601).integers(n,size=(10000,n))
    for a,x in stats.items():
        refs = ['gd']
        if a in ('motif','dense','treatment'):
            refs += [a+'_uniform','residual']
        if a in ('plumber_extra','plumber_wave','local','residual','refit'):
            refs += ['wave','scalar']
        if a=='residual':
            refs += ['uniform','degree','plumber_extra']
        if a=='fallback':
            refs += ['residual']
        if a=='plumber_extra':
            refs += ['random_extra']
        for ref in refs:
            diff = x[0]-stats[ref][0]
            lo,hi = np.quantile(diff[ix].mean(1),[.025,.975])
            writer.writerow([dataset,kind,step,a,ref,n,int(sum(col(a,'site')>=0)) if a in arms else -1,
                             *[f'{v:.7g}' for v in (*x.mean(1),diff.mean(),lo,hi)],
                             sum(diff<0),sum(diff==0)])


if __name__=='__main__':
    with (OUT/'summary.tsv').open('w') as h:
        out = csv.writer(h,delimiter='\t',lineterminator='\n')
        out.writerow('sample kind step arm ref n sites cross within all catastrophic delta lo hi wins ties'.split())
        for k in ('shared','scramble'):
            for t in (662,1000,1778):
                summarize(k,k,t,out)
            summarize('confirm',k,1778,out)
