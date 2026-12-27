"""Paired audit of temporary expansion, including confirmation-selected controls."""
import numpy as np
import csv
from fog_escape import FIRST, COUNT, FORK, TRIAL, END, ARMS

def read(name):
    with open(name) as h:
        rows = list(csv.DictReader(h,delimiter='\t'))
    d = {(r['condition'],int(r['seed']),int(r['step']),r['arm']):r for r in rows}
    assert len(rows)==len(d)
    return d

base = read('fog_escape.tsv')
quick = read('fog_immediate.tsv')
seeds = range(FIRST,FIRST+COUNT)
ix = np.random.default_rng(86200).integers(COUNT,size=(10000,COUNT))
trial = FORK+TRIAL
print('condition protocol step arm cross delta lo hi any_wrong remaining_from_stalls newly_wrong')
for kind in ('shared','scramble'):
    def col(d,t,a,k):
        if a.startswith('select_'):
            opt = a[7:]
            keep = col(d,trial,opt,'validation') < col(d,trial,'gd','validation')
            return np.where(keep,col(d,t,opt,k),col(d,t,'gd',k))
        return np.array([float(d[kind,s,t,a][k]) for s in seeds])
    def gd(t,k):
        return col(base,t,'gd',k)
    stalled = ((gd(FORK,'wrong')>0) & (abs(gd(316,'loss')-gd(FORK,'loss'))<1e-5))
    print('#',kind,'stalls by retrospective definition',stalled.sum())
    for d,protocol,arms in [(base,'trial',list(ARMS)+['select_restart','select_random_extra','select_refit']),
                            (quick,'immediate',['gd','random_extra','plumber_extra'])]:
        for t in (trial,END):
            np.testing.assert_allclose(col(d,t,'gd','cross'),gd(t,'cross'),atol=1e-8)
            np.testing.assert_allclose(col(base,t,'guard','cross'),col(base,t,'select_plumber_extra','cross'))
            for a in arms:
                x = col(d,t,a,'cross')
                diff = x-gd(t,'cross')
                bounds = np.quantile(diff[ix].mean(1),[.025,.975])
                bad = col(d,t,a,'wrong')>0
                print(kind,protocol,t,a,*[f'{v:.5f}' for v in (x.mean(),diff.mean(),*bounds)],
                      bad.sum(),(bad & stalled).sum(),(bad & (gd(FORK,'wrong')==0)).sum())
    for a in ARMS:
        print('#',kind,a,'final within, wrong, catastrophic, excess',
              *[round(float(col(base,END,a,k).mean()),6) for k in ('within','wrong','catastrophic','excess')])
