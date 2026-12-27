"""Paired world-level contrasts and offline diagnosis of rollback decisions."""
import csv
import numpy as np
from rollback import OUT, READS, KINDS, SCORE, METHODS


def read(name):
    with (OUT/(name+'.tsv')).open() as f:
        return list(csv.DictReader(f,delimiter='\t'))


def emit(writer,*values):
    writer.writerow([f'{v:.7g}' if isinstance(v,float) else v for v in values])


def summarise(kind,means,pairs,events):
    rows = read(kind)
    log = read(kind+'_events')
    table = {(int(r['seed']),int(r['step']),r['method'],r['policy']):r for r in rows}
    seeds = range(82101,82133)
    arms = sorted(set(k[2:] for k in table))
    assert len(table)==len(rows)==len(seeds)*len(READS)*9
    ix = np.random.default_rng(82177).integers(len(seeds),size=(10000,len(seeds)))
    for t in READS:
        def column(m,p,key):
            if p=='none':
                m='none'
            return np.array([float(table[s,t,m,p][key]) for s in seeds])
        for m,p in arms:
            emit(means,kind,t,m,p,*(column(m,p,k).mean() for k in SCORE[4:]))
        if t not in (316,1000):
            continue
        for m in METHODS:
            comparisons = [(a,b) for a in ('plain','weighted','whole') for b in ('none','always')]
            comparisons += [('weighted','plain'),('plain','whole'),('always','none')]
            for a,b in comparisons:
                for k in ('rare','all'):
                    d = column(m,a,k)-column(m,b,k)
                    lo,hi = np.quantile(d[ix].mean(1),[.025,.975])
                    emit(pairs,kind,t,m,a,b,k,d.mean(),lo,hi,sum(d<0),sum(d==0))
    for m in METHODS:
        for p in ('plain','weighted'):
            data = [r for r in log if r['method']==m and r['policy']==p]
            for key in ('test_change','rare_change'):
                for window in (316,1000):
                    selected = [r for r in data if int(r['step'])<window]
                    rejected = np.array([int(r['restore']) for r in selected],bool)
                    damage = np.array([float(r[key])>0 for r in selected],bool)
                    emit(events,kind,window,m,p,key,len(selected),sum(rejected),sum(damage),
                         sum(damage & rejected),sum(~damage & rejected),sum(damage & ~rejected))


if __name__=='__main__':
    with (OUT/'means.tsv').open('w') as f,(OUT/'pairs.tsv').open('w') as g,(OUT/'decisions.tsv').open('w') as h:
        a,b,c = [csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,g,h)]
        a.writerow(['kind',*SCORE[1:]])
        b.writerow('kind step method policy reference metric delta lower upper wins ties'.split())
        c.writerow('kind by_step method policy metric proposed restored harmful caught false_alarm missed'.split())
        for kind in KINDS:
            summarise(kind,a,b,c)
