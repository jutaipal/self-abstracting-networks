"""Paired world means and within-world comparisons. Run after jam_scale.py."""
import csv
from itertools import combinations
import numpy as np
from jam_scale import STUDIES, READS, K, OUT, END, VISITS


def read(path):
    with path.open() as h:
        return list(csv.DictReader(h,delimiter='\t'))


def report(kind,summary,match,raw):
    first,n,_ = STUDIES[kind]
    seeds = range(first,first+n)
    rows = read(OUT/(kind+'.tsv'))
    d = {(int(r['seed']),int(r['step']),r['arm']):r for r in rows}
    arms = sorted({a for _,_,a in d})
    assert len(d)==len(rows)==n*len(READS)*24 and len(arms)==24
    events = read(OUT/(kind+'_events.tsv'))
    assert len(events)==n*5*len(VISITS)
    sites = read(OUT/(kind+'_sites.tsv'))
    assert [(int(s['seed']),int(s['site'])) for s in sites]==[(s,j) for s in seeds for j in range(K)]
    def features(k):
        return np.array([float(r[k]) for r in sites]).reshape(n,K)
    residual,degree,motif,peak = map(features,['residual','degree','motif','peak'])
    index = np.random.default_rng(88400).integers(n,size=(10000,n))
    for t in READS:
        def scores(a):
            return np.array([[float(d[s,t,a][k]) for s in seeds]
                             for k in ('cross','within','overall','wrong','catastrophic','excess')])
        stats = {a:scores(a) for a in arms}
        outcomes = np.stack([stats['site'+str(i)] for i in range(K)])
        stats['uniform'] = outcomes.mean(0)
        np.testing.assert_array_equal(stats['residual'],outcomes[residual.argmax(1),:,np.arange(n)].T)
        if t==READS[0]:
            for a in ('adaptive','fixed_order'):
                np.testing.assert_array_equal(stats[a],stats['residual'])
        for a,x in (('motif',motif),('peak',peak)):
            stats[a+'_uniform'] = np.where(x.max(1)>0,stats['uniform'],stats['gd'])
        for a,x in stats.items():
            if a.startswith('site'):
                continue
            refs = ['gd']
            if a in ('motif','peak'):
                refs += [a+'_uniform','residual']
            if a in ('adaptive','guard','adaptive_wave','fixed_order'):
                refs += ['residual','random_three']
            if a in ('adaptive','guard','adaptive_wave'):
                refs += ['fixed_order']
            if a in ('guard','adaptive_wave'):
                refs += ['adaptive']
            if a=='residual':
                refs += ['degree','uniform']
            if a in ('adaptive','guard'):
                refs += ['refit','extra']
            if a in ('extra','refit','residual','adaptive'):
                refs += ['wave']
            for ref in refs:
                change = x[0]-stats[ref][0]
                bounds = np.quantile(change[index].mean(1),[.025,.975])
                summary.writerow([kind,t,a,ref,n,*[f'{z:.8g}' for z in (*x.mean(1),change.mean(),*bounds)],
                                  sum(change < -1e-6),sum(abs(change)<=1e-6)])
        # No outcome-based filtering. Compare every eligible pair, then average within each world.
        for control in ('degree','matched'):
            per = []
            for row,s in enumerate(seeds):
                changes = []
                for i,j in combinations(range(K),2):
                    r1,r2 = sorted([residual[row,i],residual[row,j]])
                    if degree[row,i]!=degree[row,j] or (control=='matched' and r2>1.10*r1):
                        continue
                    if abs(motif[row,i]-motif[row,j])<1e-10:
                        continue
                    hi,lo = (i,j) if motif[row,i]>motif[row,j] else (j,i)
                    change = outcomes[hi,0,row]-outcomes[lo,0,row]
                    changes.append(change)
                    raw.writerow([kind,t,control,s,hi,lo,change])
                if changes:
                    per.append(np.mean(changes))
            if per:
                v = np.array(per)
                limits = np.quantile(np.random.default_rng(88401).choice(v,(10000,len(v))).mean(1),[.025,.975])
                loo = (v.sum()-v)/(len(v)-1) if len(v)>1 else np.array([np.nan])
                match.writerow([kind,t,control,len(v),v.mean(),*limits,sum(v<0),np.median(v),loo.min(),loo.max()])
            else:
                match.writerow([kind,t,control,0,'NA','NA','NA',0,'NA','NA','NA'])
    print(kind,'motif active',sum(motif.max(1)>0),'peak active',sum(peak.max(1)>0),
          'restored',sum(r['restored']=='1' for r in events),'of',3*n)
    adaptive = [int(r['site']) for r in events if r['arm']=='adaptive']
    print('adaptive unique sites (mean)',np.mean([len(set(row)) for row in np.reshape(adaptive,(n,3))]))


if __name__=='__main__':
    with (OUT/'summary.tsv').open('w') as a,(OUT/'matched.tsv').open('w') as b,(OUT/'pairs.tsv').open('w') as c:
        writers = [csv.writer(h,delimiter='\t',lineterminator='\n') for h in (a,b,c)]
        for writer,header in zip(writers,['kind step arm ref n cross within overall wrong catastrophic excess delta lo hi wins ties',
                                           'kind step control worlds delta lo hi wins median leave_one_out_min leave_one_out_max','kind step control seed high low delta']):
            writer.writerow(header.split())
        for key in STUDIES:
            report(key,*writers)
