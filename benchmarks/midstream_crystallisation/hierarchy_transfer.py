"""Confirm the transfer reversal. Audit endpoint choice using validation pairs of known items."""
import numpy as np
import csv
from hierarchy import OUT, READS, FIELDS
from hierarchy_skip import ARMS

def read(kind):
    with (OUT/(kind+'.tsv')).open() as h:
        rows = list(csv.DictReader(h,delimiter='\t'))
    d = {(int(r['seed']),int(r['step']),r['arm']):r for r in rows}
    seeds = sorted({s for s,t,a in d})
    assert len(d)==len(rows)==len(seeds)*len(READS)*len(set(a for s,t,a in d))
    return d,seeds


def analyze(kind,means,contrasts,choices):
    d,seeds = read(kind)
    n = len(seeds)
    ix = np.random.default_rng(90500).integers(n,size=(10000,n))
    for t in READS:
        def vector(a,k):
            return np.array([float(d[s,t,a][k]) for s in seeds])
        models = ('linear','nonlinear') if kind.startswith('skip') else ('linear_equal','equal')
        first,second = models
        choose = vector(second,'validation')<vector(first,'validation')
        for metric in ('familiar','new'):
            a,b = vector(first,metric),vector(second,metric)
            choices.writerow([kind,t,metric,n,sum(choose),sum((b<a)!=choose),
                              a.mean(),b.mean(),np.where(choose,b,a).mean()])
        if not kind.startswith('skip'):
            continue
        for a in ARMS:
            means.writerow([kind,t,a,n,*[vector(a,k).mean() for k in FIELDS[3:]]])
            if t<=316 and a in ARMS[3:]:
                for k in FIELDS[3:]:
                    np.testing.assert_array_equal(vector(a,k),vector('linear',k))
            for b in models:
                if a==b:
                    continue
                for metric in ('new','familiar'):
                    delta = vector(a,metric)-vector(b,metric)
                    contrasts.writerow([kind,t,metric,a,b,n,delta.mean(),
                        *np.quantile(delta[ix].mean(1),[.025,.975]),sum(delta< -1e-6),sum(abs(delta)<=1e-6)])


if __name__=='__main__':
    with (OUT/'skip_means.tsv').open('w') as f,(OUT/'skip_contrasts.tsv').open('w') as g,(OUT/'choices.tsv').open('w') as h:
        a,b,c = (csv.writer(fd,delimiter='\t',lineterminator='\n') for fd in (f,g,h))
        a.writerow(['kind','step','arm','n',*FIELDS[3:]])
        b.writerow('kind step metric arm ref n delta lo hi wins ties'.split())
        c.writerow('kind step metric n chose_nonlinear disagreements linear nonlinear selected'.split())
        for k in ('shared','skip','scramble','skip_scramble'):
            analyze(k,a,b,c)
