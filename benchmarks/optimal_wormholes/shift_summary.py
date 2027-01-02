"""Summarise coverage, including refusals and deterioration below the error cap."""
from pathlib import Path
import sys
from collections import Counter
from statistics import median
from load_test import table
from check_entry import save

def summarise(out):
    records=table(out/'cases.tsv')
    scopes=[('primary',lambda r:r['seed']=='17011' and r['roll']=='0'),
            ('unshifted',lambda r:r['roll']=='0'),('control',lambda r:r['roll']!='0')]
    results=[]
    for name,sel in scopes:
        for B in ('256','128'):
            for cap in ('1000','750','1250'):
                for policy in ('parent','mean','robust','paired','worst'):
                    rows=[r for r in records if sel(r) and r['B']==B and r['eps']==cap and r['policy']==policy]
                    assert len(rows)==(12 if name=='unshifted' else 4)
                    total=lambda key:sum(int(r[key] or '0') for r in rows)
                    results.append(dict(scope=name,B=B,eps=cap,policy=policy,n=len(rows),
                        abstain=len(rows)-total('accepted'),**{k:total(k) for k in
                        ('accepted','removed','pass_cap','violation','crossing','worse','exceeds_bound',
                         'saved','run_saved','paid','exec','big')},
                         test_days=sum(int(r['n']) for r in rows if int(r['accepted']))))
    save(out/'summary.tsv',results)
    future=table(out/'all_future.tsv')
    loss=[r for r in future if r['B']=='256' and r['job'].endswith('_0') and int(r['idx'])>0]
    print('All lossy alternatives, absolute and paired bound exceeded',
        len(loss),sum(int(r['outside']) for r in loss),sum(int(r['paired_outside']) for r in loss))
    quotes={(r['job'],r['idx']):r for r in table(out/'archive.tsv') if r['B']=='256'}
    hist={(r['job'],r['idx']):r for r in future if r['B']=='256'}
    for r in records:
        if r['policy']!='paired' or r['B']!='256' or r['eps']!='1000' or int(r['roll']) or not int(r['removed']):
            continue
        q=quotes[r['job'],r['idx']]
        block=sorted([int(s)-int(q['offset']) for s in q['delta'].split(',')],reverse=True)
        estimated=sum(block[:4])/(4*int(q['per_block'])*1000000)
        observed=(int(hist[r['job'],r['idx']]['test_sse'])-int(hist[r['job'],'0']['test_sse']))/(int(r['n'])*1000000)
        print('Paired',r['job'],'predicted upper excess and measured excess',estimated,observed)
    t=[r for r in table(out/'cpu.tsv') if r['B']=='256']
    print('Median CPU for parent and archive checks in seconds',
          *[median(float(r[k]) for r in t) for k in ('train_cpu','archive_cpu')])
if __name__=='__main__':summarise(Path(sys.argv[1]))
