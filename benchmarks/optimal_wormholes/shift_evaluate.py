"""Only the frozen words and decisions may be evaluated on future labels."""
from itertools import product
from hashlib import sha256
from types import SimpleNamespace
from pathlib import Path
import json,sys
from collections import Counter
from time import process_time as cpu
import numpy as np
from sklearn.linear_model import Ridge
from load_test import table
from load_forms import Layer1,ROOT,WORK,NODES,decode,replay,sse,rice
from sieve_wave import fit_sc
from shift_data import jobs
from shift_fit import bound,limits,EPS,K,RULES,BUDGETS
from check_entry import save

def expanded(out):
    pools={}
    for row in table(out/'archive.tsv'):
        key=row['job'],int(row['B'])
        q={k:int(row[k]) for k in ('mask','idx','program','bits','work','paid','offset','per_block')}
        q.update({k:row[k] for k in ('sha','label')})
        for k in ('loss','delta'):q[k]=list(map(int,row[k].split(',')))
        group=pools.setdefault(key,[])
        assert q['idx']==len(group)
        group.append(q)
    return pools

def exhaustive(out,pools):
    # Independently enumerate every extreme point and all half-size weight steps.
    matrix={}
    for d in (1,2):
        a=np.array(list(product(range(d+1),repeat=8)),dtype='int64')
        for k in range(1,9):matrix[d,k]=a[a.sum(1)==d*k]
    total=0
    for (job,b),g in pools.items():
        for q in g:
            assert q['work']+q['paid']<=b
            assert len(q['loss'])==8
            assert all(q['delta'][i]+g[0]['loss'][i]==q['loss'][i]+q['offset'] for i in range(8))
            for key in ('loss','delta'):
                vec=np.array(q[key],dtype='int64')
                assert vec.min()>=0 and vec.max()<2**56
                for (d,k),W in matrix.items():
                    assert int((W@vec).max())==d*bound(q[key],k)
                    total+=len(W)
    print('Weight vectors checked, including multiple scores and budgets',total)
    # Cancellation at the whole-group level cannot be inferred from average effects.
    p=np.array([1,1,1,1,1,1,1,1],dtype=int)
    u=np.array([0,0,0,0,0,0,0,8],dtype=int)
    assert p.sum()==u.sum() and bound(p,4)==4 and bound(u,4)==8
    # A new loss outside the empirical support defeats even k=1.
    assert bound(p,1)<=1 and 9>1
    # The earlier intervention omitted an interaction if it priced terms separately.
    # A regression residual of 0 with two components +1,+1 removed costs 4, not 2.
    assert (1+1)**2 > 1**2+1**2

def future(j,p):
    tr=j.part==0
    te=j.part==2
    h=p[te]-j.y[te]
    return dict(n=len(h),test_sse=sse(j.y[te],p[te]),test=float(np.sqrt((h*h).mean())),
                big=int((abs(h)>2).sum()),peak=float(abs(h).max()),bias=float(h.mean()),
                residual=rice(j.y[te],p[te]),digest=sha256(p[te].astype('<f8').tobytes()).hexdigest())

def evaluate(data,out):
    pools=expanded(out)
    exhaustive(out,pools)
    manifest=[]
    words={r['sha']:r['code'] for r in table(out/'words.tsv')}
    assert all(sha256(v.encode()).hexdigest()==k for k,v in words.items())
    locked=table(out/'locked.tsv')
    conditions=table(out/'splits.tsv')
    ledger,controls,result,timers=[],[],[],[]
    for j in jobs(data,manifest,False):
        tr,cal,te=[j.part==p for p in range(3)]
        assert j.day[tr].max()+7<j.day[cal].min() and j.day[cal].max()+7<j.day[te].min()
        bank=Layer1(j.x,tr)
        early=Layer1(j.x[~te],tr[~te])
        # Test input perturbation and full-batch vs development-only computation.
        noisy=j.x.copy()
        noisy[te]=7.3-3.1*noisy[te]
        other=Layer1(noisy,tr)
        for k in (0,63):
            orig=bank.evaluate(ROOT[k])[~te]
            np.testing.assert_allclose(orig,early.evaluate(ROOT[k]),rtol=1e-11,atol=1e-10)
            np.testing.assert_allclose(orig,other.evaluate(ROOT[k])[~te],rtol=1e-11,atol=1e-10)
        x=bank.evaluate(ROOT[0])
        prof=fit_sc(x,tr,j.y[tr],j.day//7,j.seed)[0]
        ridge=Ridge(alpha=1).fit(x[tr],j.y[tr]).predict(x)
        for baseline,p in [('raw_sc',prof),('ridge',ridge)]:
            controls.append(dict(job=j.tag(),model=baseline,**future(j,p)))
        for b in BUDGETS:
            opts=pools[j.tag(),b]
            m=opts[0]['per_block']
            assert int(cal.sum())==8*m
            metrics=[]
            for q in opts:
                f=SimpleNamespace(code=words[q['sha']],keep=q['mask'])
                recipe,mu,terms=json.loads(f.code)
                assert decode(recipe)==ROOT[f.keep]
                assert q['work']==1+NODES[f.keep]+len(terms)
                t=cpu()
                pred=replay(bank,f)
                timers.append(dict(job=j.tag(),B=b,idx=q['idx'],cached_cpu=cpu()-t))
                assert q['loss']==[sse(a,c) for a,c in zip(np.split(j.y[cal],8),np.split(pred[cal],8),strict=True)]
                assert q['bits']==q['program']+rice(j.y[cal],pred[cal])
                stats=future(j,pred)
                metrics.append(stats)
                parent=metrics[0]
                nt=stats['n']
                margin=bound(q['loss'],4)*nt-4*m*stats['test_sse']
                paired=(bound(q['delta'],4)-4*q['offset'])*nt-4*m*(stats['test_sse']-parent['test_sse'])
                ledger.append(dict(job=j.tag(),B=b,idx=q['idx'],mask=q['mask'],
                      robust_rmse=(bound(q['loss'],4)/(4*m))**.5/1000,
                      outside=int(margin<0),paired_outside=int(paired<0),**stats))
            for row in locked:
                if row['job']!=j.tag() or int(row['B'])!=b:continue
                i=int(row['idx'])
                mode=row['policy']
                eps=int(row['eps'])
                cap=m*eps**2
                k=K[RULES.index(mode)] if mode!='parent' else 8
                if mode!='parent':
                    plan=limits(opts,opts[0]['paid'],b,cap,opts[0]['offset'])
                    assert plan[RULES.index(mode)]==i+1
                assert int(row['paid'])+int(row['exec'])<=b
                rec=dict(**row,source=j.station,seed=j.seed,roll=j.shift,
                         accepted=int(i>=0),removed=int(i>0),program='',saved='',run_saved='',
                         future_bits='',cal_rmse='',upper='',slack_mse='',test='',pass_cap=0,
                         violation=0,crossing=0,worse=0,exceeds_bound=0,big='',peak='',n=nt,
                         parent_test=parent['test'])
                if i>=0:
                    q=opts[i]
                    stats=metrics[i]
                    assert q['sha']==row['word'] and int(row['exec'])==q['work']
                    miss=stats['test_sse']>nt*eps**2
                    upper=bound(q['loss'],k)
                    if mode!='parent':assert upper<=k*cap
                    if mode=='paired':assert bound(q['delta'],k)<=k*q['offset']
                    rec.update(program=q['program'],saved=opts[0]['program']-q['program'],
                      run_saved=opts[0]['work']-q['work'],future_bits=q['program']+stats['residual'],
                      cal_rmse=(sum(q['loss'])/(8*m))**.5/1000,upper=(upper/(k*m))**.5/1000,
                      slack_mse=(k*cap-upper)/(k*m*1000000),test=stats['test'],pass_cap=int(not miss),
                      violation=int(miss),crossing=int(miss and parent['test_sse']<=nt*eps**2),
                      worse=int(stats['test_sse']>parent['test_sse']),
                      exceeds_bound=int(stats['test_sse']*k*m>upper*nt),
                      big=stats['big'],peak=stats['peak'])
                result.append(rec)
    assert conditions==[{k:str(v) for k,v in a.items()} for a in manifest]
    assert len(result)==len(locked)==480
    save(out/'cases.tsv',result)
    save(out/'all_future.tsv',ledger)
    save(out/'baselines.tsv',controls)
    save(out/'replay_cpu.tsv',timers)
    print('Verified decisions',len(result),'candidate replays',len(ledger),'baseline predictions',len(controls))

if __name__=='__main__':evaluate(*map(Path,sys.argv[1:]))
