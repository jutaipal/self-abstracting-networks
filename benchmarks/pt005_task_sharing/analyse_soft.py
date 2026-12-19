"""Paired comparisons. Run inside the PT005 directory after soft_share.py."""
import csv
from pathlib import Path
from collections import defaultdict
import night_share as ns
import numpy as np
from scipy.stats import t

def summarise(path):
    with path.open() as f:
        records=list(csv.DictReader(f,delimiter='\t'))
    groups=defaultdict(lambda:defaultdict(dict))
    for r in records:
        cell=groups[r['condition'],int(r['n']),int(r['cal'])][r['method']]
        seed=int(r['seed'])
        assert seed not in cell
        cell[seed]=r
    assert len(groups)==10 and len(records)==2400
    rows=[]
    for (case,n,cal),methods in sorted(groups.items()):
        means={}
        for m,s in methods.items():
            assert sorted(s)==list(range(73001,73049))
            means[m]={k:np.array([float(s[i][k]) for i in sorted(s)]) for k in
                      ('ap','rho','loss','cal_loss','worst_ap','worst_rho','w1','w2','w3','w4')}
            assert all(np.isfinite(x).all() for x in means[m].values())
        for m,b in [('soft','hard'),('soft','scalar'),('soft','hard_loss'),('soft','multi'),
                    ('scalar','hard'),('hard','multi')]:
            a=means[m]
            d={k:a[k]-means[b][k] for k in a}
            row=dict(condition=case,n=n,cal=cal,model=m,reference=b,seeds=len(d['ap']),
                     both_up=int(np.sum((d['ap']>0)&(d['rho']>0))))
            for key,v in a.items():
                row[key]=v.mean()
                if not key[1:].isdigit():
                    delta=d[key]
                    span=t.ppf(.975,len(v)-1)*delta.std(ddof=1)/np.sqrt(len(v))
                    row[key+'_diff']=delta.mean()
                    row[key+'_lo']=delta.mean()-span
                    row[key+'_hi']=delta.mean()+span
            rows.append(row)
    return rows

if __name__=='__main__':
    rows=summarise(Path('pt006.tsv'))
    ns.atomic(Path('pt006_summary.tsv'),ns.tsv(rows))
    for r in rows:
        if (r['model']=='soft' and r['reference']=='hard') or (r['condition']=='mixed' and r['n']==2048):
            print(r['condition'],r['n'],r['cal'],r['model'],r['reference'],r['both_up'],
                  *(f"{r[k+'_diff']:.5f} [{r[k+'_lo']:.5f},{r[k+'_hi']:.5f}]" for k in ('ap','rho','loss')),
                  *(round(r['w'+str(j)],3) for j in range(1,5)))
