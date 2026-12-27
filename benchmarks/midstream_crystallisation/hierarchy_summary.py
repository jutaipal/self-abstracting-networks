"""Paired comparisons for hierarchical transfer. No decisions use these scores."""
from hierarchy import *


def summarise(kind,n,means,contrasts):
    with (OUT/(kind+'.tsv')).open() as h:
        rows = list(csv.DictReader(h,delimiter='\t'))
    table = {(int(r['seed']),int(r['step']),r['arm']):r for r in rows}
    assert len(table)==len(rows)==n*len(ARMS)*len(READS)
    ix = np.random.default_rng(90300).integers(n,size=(10000,n))
    seeds = range(90101,90101+n)
    for t in READS:
        metrics = {}
        for a in ARMS:
            metrics[a] = {k:np.array([float(table[s,t,a][k]) for s in seeds]) for k in FIELDS[3:]}
            means.writerow([kind,t,a,n,*[f'{x.mean():.8g}' for x in metrics[a].values()]])
        for a in ARMS:
            if a.startswith('linear'):
                refs = ['linear_weighted','linear_equal']
            else:
                refs = ['early','linear_early','equal']
                if a in ('weighted','equal','early'):
                    refs.append('linear_'+a)
                if a in ('equal','early'):
                    refs.append('weighted')
                if a in ('pulse','delayed'):
                    refs.append('feedback')
            for b in dict.fromkeys(refs):
                if a==b:
                    continue
                for k in ('new','familiar'):
                    d = metrics[a][k]-metrics[b][k]
                    bounds = np.quantile(d[ix].mean(1),[.025,.975])
                    contrasts.writerow([kind,t,k,a,b,n,*[f'{z:.8g}' for z in (d.mean(),*bounds)],
                                        sum(d< -1e-6),sum(abs(d)<=1e-6)])
        if t<=1000:
            for a,b in [('linear_equal','linear_early'),('equal','early')]:
                np.testing.assert_array_equal(metrics[a]['new'],metrics[b]['new'])
        print(kind,t,'complete')


if __name__=='__main__':
    with (OUT/'means.tsv').open('w') as h,(OUT/'contrasts.tsv').open('w') as g:
        a,b = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (h,g))
        a.writerow(['kind','step','arm','n',*FIELDS[3:]])
        b.writerow('kind step metric arm ref n delta lo hi wins ties'.split())
        for name,size in [('shared',16),('scramble',8)]:
            summarise(name,size,a,b)
