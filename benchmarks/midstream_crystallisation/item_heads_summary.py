"""Summarize paired worlds. For each comparison negative RMSE differences favour A."""
import runpy
# Load by path as item_heads.so is a C library for ctypes.
config = runpy.run_path('item_heads.py')
FIRST,N,BUDGET,GRID,FIELDS,ladder = (config[k] for k in 'FIRST N BUDGET GRID FIELDS ladder'.split())
import csv
import numpy as np

rows = np.genfromtxt(ladder.OUT/'heads.tsv',names=True,dtype=None,encoding='utf8')
assert len(rows)==N*120+6*60
assert all(np.isfinite(rows[k]).all() for k in FIELDS[6:])


def group(flag,b,d,t,model):
    part = rows[(rows['control']==flag)&(rows['items']==b)&(rows['degree']==d)&
                (rows['step']==t)&(rows['arm']==model)]
    np.testing.assert_array_equal(part['seed'],np.arange(FIRST,FIRST+(6 if flag else N)))
    return part


def emit(flag,t,left,right):
    a,b = [group(flag,*design,t,arm) for design,arm in (left,right)]
    ix = np.random.default_rng(91500).integers(len(a),size=(10000,len(a)))
    line = [flag,t,*left[0],left[1],*right[0],right[1],len(a)]
    for k in ('familiar','new'):
        diff = a[k]-b[k]
        lo,hi = np.quantile(diff[ix].mean(axis=1),[.025,.975])
        line.extend([a[k].mean(),b[k].mean(),diff.mean(),lo,hi,(diff<0).sum()])
        for v in ('known_mse','new_mse'):
            choose = a[v]<b[v]
            line.extend([choose.sum(),(choose!=(diff<0)).sum(),np.where(choose,a[k],b[k]).mean()])
    for k in ('all_new','sign_error','catastrophic','excess'):
        line.extend([a[k].mean(),b[k].mean()])
    out.writerow([f'{v:.8g}' if isinstance(v,float) else v for v in line])


with (ladder.OUT/'heads_summary.tsv').open('w') as f:
    out = csv.writer(f,delimiter='\t',lineterminator='\n')
    header = 'control step bA dA armA bB dB armB n'.split()
    for k in ('familiar','new'):
        header.extend(k+'_'+s for s in ('A B delta lo hi wins known_pickA known_wrong known_rmse '
                                        'new_pickA new_wrong new_rmse').split())
    header.extend(k+'_'+s for k in ('all_new','sign_error','catastrophic','excess') for s in 'AB')
    out.writerow(header)
    for flag in (0,1):
        for t in ladder.STEPS:
            for bd in (BUDGET[3:] if flag else GRID):
                for other in (('linear','local','frozen') if bd in BUDGET[3:] else ('linear',)):
                    emit(flag,t,(bd,'shared'),(bd,other))
            if not flag:
                for arm in ('linear','shared'):
                    for low,high in ((BUDGET[0],BUDGET[2]),(BUDGET[3],BUDGET[5])):
                        emit(flag,t,(high,arm),(low,arm))
