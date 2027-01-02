"""Verify the archived replay, recalculate deadlines, paired intervals and exact tests."""
from pathlib import Path
import argparse, json, gzip, hashlib
from collections import Counter
import numpy as np
from scipy.stats import binomtest
from helper_compute import ARMS,KINDS,BUDGETS,OUTPUT,CAP,COUNT,FIRST,ROUNDS
from helper_panel import SUPPORT, NTEST
from san.advisers import ReasoningHelperAdviser

BASE=Path(__file__).resolve().parent
END=BASE/'helper_results.json'
PRIMARY=('weak','rare','cat_rate','rare_cat_rate')
BOOT_SEED=120270102

def check_archive():
    h=ReasoningHelperAdviser()
    a={}
    before=None
    for tag in ['helper_trials','helper_postfix']:
        obj=json.loads((BASE/(tag+'.json')).read_bytes())
        events=[e for row in obj['rows'] for e in row.get('events',[])]
        replay=0
        for fit,rate,flags in events:
            check=h.audit_context(dict(val_metrics=dict(r2=fit,cat_rate=rate)))
            warn='F45' in check.triggered_failure_modes
            assert warn==(fit>=.7 and rate>.05)
            if tag=='helper_postfix':
                assert warn==('F45' in flags)
            replay+=warn
        rows={(r['task'],r['seed'],r['arm']):r for r in obj['rows']}
        assert len(rows)==600
        if before is None:
            before=rows
        a[tag]=dict(total=len(events),eligible=replay,flagged=sum('F45' in fl for _,_,fl in events),
                    changed_predictions=sum(v['pred_hash']!=before[k]['pred_hash'] for k,v in rows.items()),
                    helper_native_same=sum(v['pred_hash']==rows[t,s,'native']['pred_hash']
                                          for (t,s,arm),v in rows.items() if arm=='helper'))
    return a

def read():
    panels={k:[] for k in KINDS}
    with gzip.open(OUTPUT,'rt') as f:
        for line in f:
            r=json.loads(line)
            p=r['panel']
            k=p['kind']
            assert p['seed']==FIRST+len(panels[k])
            assert sorted(r['arms'])==sorted(ARMS)
            for v in r['arms'].values():
                assert len(v['trace'])<=ROUNDS+1 and v['trace'][-1][3]<=CAP
                assert np.all(np.diff([t[0] for t in v['trace']])>0)
                assert all(u['n']==NTEST and u['n_rare']==p['rare_counts'][2] for u in v['records'])
                assert len(v['columns'])==len(set(v['columns']))==12
                for u in v['records']:
                    if u['position']>=0:
                        tr=v['trace'][u['position']]
                        assert tr[:5]==[u[name] for name in ('cpu','wall','rd','cand','history')]
                        assert tr[-1]==u['labels']
                    valid=[tuple(q) for q in u['support']]
                    expected=[int(not k.endswith('null') and j in valid and .5<=b/w<=1.5)
                              for b,w,j in zip(u['estimates'],p['beta'],SUPPORT)]
                    assert u['hits']==expected
                    assert u['hits'][1]+u['hits'][2]==2*u['weak']
                    assert u['hits'][3]+u['hits'][4]==2*u['rare']
                    assert u['cat_n']/NTEST==u['cat_rate'] and u['rare_cat_n']/u['n_rare']==u['rare_cat_rate']
            panels[k].append(r)
    assert all(len(p)==COUNT for p in panels.values())
    for k,b in [('regular','masked'),('regular','null'),('pwm','pwm_null')]:
        for a,c in zip(panels[k],panels[b]):
            assert a['panel']['x_hash']==c['panel']['x_hash'] and a['panel']['y_hash']!=c['panel']['y_hash']
    return panels

def select(v,b):
    pos=len(v['trace'])-1 if b=='terminal' else max((j for j,t in enumerate(v['trace']) if t[0]<=b*1_000_000),default=-1)
    r=next(z for z in v['records'] if z['position']==pos)
    assert b=='terminal' or r['cpu']<=b*1_000_000
    return r

def mean(a):
    return float(np.mean(a))

def summary(rows):
    d={}
    for key in rows[0]:
        vals=[r[key] for r in rows if r[key] is not None]
        if vals and isinstance(vals[0],(int,float)):
            d[key]=mean(vals)
    d['auc_defined']=sum(r['cat_auc'] is not None for r in rows)
    d['rare_total']=sum(r['n_rare'] for r in rows)
    d['rare_pooled']=sum(r['rare_cat_n'] for r in rows)/d['rare_total']
    if 'shift' in rows[0]:
        d['shift']=summary([r['shift'] for r in rows])
    if 'hits' in rows[0]:
        d['raw_support_recall']=np.mean([r['support_hits'] for r in rows],axis=0).tolist()
        d['hits_per_class']=np.sum([r['hits'] for r in rows],axis=0).tolist()
    return d

def paired(h,n,bo):
    d={}
    for key in PRIMARY:
        diff=np.array([a[key]-b[key] for a,b in zip(h,n)])
        pos,neg=int(np.sum(diff>0)),int(np.sum(diff<0))
        d[key]=dict(delta=mean(diff),higher=pos,lower=neg,ties=COUNT-pos-neg,
                    ci=np.quantile(diff[bo].mean(axis=1),[.025,.975]).tolist(),
                    p=float(binomtest(pos,pos+neg).pvalue) if pos+neg else 1.)
    return d

def analyse():
    panels=read()
    bo=np.random.default_rng(BOOT_SEED).integers(0,COUNT,(20000,COUNT))
    out=dict(replay=check_archive(),primary={},panel={},budget_ms=BUDGETS[-1],bootstrap_seed=BOOT_SEED,
             n=COUNT,path_sha256=hashlib.sha256(OUTPUT.read_bytes()).hexdigest())
    for k,rr in panels.items():
        out['panel'][k]=D={}
        avail=np.array([r['arms']['native']['available'] for r in rr])
        D['available_counts']=avail.sum(axis=0).tolist()
        D['rare_counts']=np.sum([r['panel']['rare_counts'] for r in rr],axis=0).tolist()
        for b in (*BUDGETS,'terminal'):
            v={arm:[select(r['arms'][arm],b) for r in rr] for arm in ARMS}
            base=v['native']
            h=v['helper']
            tab=D[str(b)]={}
            for a,rows in v.items():
                d=tab[a]=summary(rows)
                d['same_native']=sum(m['pred_hash']==n['pred_hash'] for m,n in zip(rows,base))
                d['same_helper']=sum(m['pred_hash']==n['pred_hash'] for m,n in zip(rows,h))
                d['completed']=sum(m['position']==len(r['arms'][a]['trace'])-1 for m,r in zip(rows,rr))
                d['diagnostics']={flag:sum(any(flag in ev[4] for ev in r['arms'][a]['decisions'][:m['history']])
                                      for m,r in zip(rows,rr)) for flag in ['F42','F45']}
            if b==BUDGETS[-1] and not k.endswith('null'):
                out['primary'][k]=paired(h,base,bo)
    tests=sorted([entry for z in out['primary'].values() for entry in z.values()],key=lambda d:d['p'])
    assert len(tests)==12
    padj=0.
    for j,t in enumerate(tests):
        padj=max(padj,min(1.,(len(tests)-j)*t['p']))
        t['holm']=padj
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--save',action='store_true')
    args=p.parse_args()
    out=analyse()
    blob=json.dumps(out,allow_nan=False,sort_keys=True,indent=1)+'\n'
    if args.save:END.write_text(blob)
    else:assert END.read_text()==blob
    print(out['replay'])
    for k,v in out['primary'].items():
        print(k,v)
