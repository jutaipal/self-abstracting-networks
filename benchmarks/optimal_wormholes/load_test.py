"""Evaluate frozen transfer choices and price an unavailable hindsight oracle."""
from collections import defaultdict
from pathlib import Path
from time import process_time as cpu
from hashlib import sha256
import sys,csv,json
import numpy as np
from sklearn.linear_model import Ridge
from check_entry import save
from paired_search import ROOT
from load_forms import Layer1,discover,replay,WORK,sse,rice
from load_blocks import jobs
from load_train import SETTINGS,limit
from load_route import choose,route
from load_panel import trained

def table(path):
    with path.open() as f:return list(csv.DictReader(f,delimiter='\t'))

def oracle(pool,b,e):
    # An emitted form comes from one source. The extra sibling purchase
    # cannot improve that already known quote when all outcomes are visible.
    return min(
        [choose({0:pool[0]},b,e)]+[choose({0:pool[0],m:g},b,e)
        for m,g in pool.items() if m and WORK[0]+WORK[m]<=b],key=lambda p:p.rank)

def evaluate(data,out):
    frozen={(r['job'],int(r['B']),r['level'],r['method']):r for r in table(out/'locked.tsv')}
    records,scores,manifest,costs=[],[],[],[]
    programs={}
    rules=trained(out)
    for job in jobs(data,False,manifest):
        j=job.early()
        t=cpu()
        early=Layer1(j.x,j.part==0)
        pool={m:discover(early,j,m) for m in range(64)}
        costs.append(dict(job=j.tag(),cpu=cpu()-t))
        scores.extend(r.record(j.tag()) for g in pool.values() for r in g)
        # All methods were frozen before finding or scoring the oracle.
        tr,sc,cf,te=[job.part==i for i in range(4)]
        sigma=job.y[tr].std()
        bank=Layer1(job.x,tr)
        for m in (0,63):
            np.testing.assert_allclose(early.evaluate(ROOT[m]),bank.evaluate(ROOT[m])[tr|sc],
                   rtol=1e-11,atol=1e-10)
        z=bank.evaluate(ROOT[0])
        ridge=Ridge(alpha=1).fit(z[tr],job.y[tr]).predict(z)
        for b,k in SETTINGS:
            e=limit(j,pool[0],k)
            tag=f'{j.gas}_{b}_{k}'
            best=oracle(pool,b,e)
            for method in ('joint','exact','raw','portfolio','withdraw','random','fixed','oracle','ridge'):
                control=method=='ridge'
                pick=None
                if control:
                    ss=sse(job.y[sc],ridge[sc])
                    row=dict(path='',loaded='',paid='',e=e,source='',keep='',bits='',
                             sse=ss,run='',exact='',program='')
                    has=ss<=e
                else:
                    if method=='oracle':
                        pick=best
                    else:
                        lock=frozen[j.tag(),b,k,method]
                        opened={int(m):pool[int(m)] for m in lock['path'].split('/')}
                        pick=choose(opened,b,e,method=='exact')
                        assert all(str(v)==lock[a] for a,v in pick.row().items())
                        if method=='joint':
                            blind=route(j,b,k,method,rules[tag],reader=opened.__getitem__)
                            assert blind.row()==pick.row()
                    assert best.rank<=pick.rank and pick.paid<=b
                    row=pick.row()
                    has=pick.quote is not None
                result=dict(job=j.tag(),site=j.station,gas=j.gas,seed=j.seed,shift=j.shift,
                        B=b,level=k,method=method,**row,cap=(e/sc.sum())**.5/1000,
                        feasible=int(has),optimal=int(has and not control and best.rank==pick.rank),
                        n=int(te.sum()),accepted=0,success=0,confirm='',test='',big='',peak='',
                        test_bits='',core_same='',core_test='',word='',digest='')
                if control or has:
                    if control:
                        p=ridge
                    else:
                        q=pick.quote
                        assert q.run+pick.paid<=b and q.sse<=e and q.keep&q.source==q.keep
                        key=sha256(q.code.encode()).hexdigest()
                        assert programs.setdefault(key,q.code)==q.code
                        result['word']=key
                        p=replay(bank,q)
                        assert sse(job.y[sc],p[sc])==q.sse
                        assert rice(job.y[sc],p[sc])+q.program==q.bits
                        result['test_bits']=q.program+rice(job.y[te],p[te])
                        other=replay(bank,pool[q.keep][0])
                        result['core_same']=int(np.allclose(p,other,rtol=1e-11,atol=1e-10))
                        result['core_test']=float(np.mean((other[te]-job.y[te])**2)**.5)
                    err=p-job.y
                    # Use a common RMSE cap, rescaling the SSE threshold to the new sample size.
                    confirm=sse(job.y[cf],p[cf])*int(sc.sum())<=e*int(cf.sum())
                    passed=sse(job.y[te],p[te])*int(sc.sum())<=e*int(te.sum())
                    result.update(accepted=int(has and confirm),success=int(has and confirm and passed),
                        confirm=float(np.sqrt(np.mean(err[cf]**2))),test=float(np.sqrt(np.mean(err[te]**2))),
                        big=int((abs(err[te])>sigma).sum()),peak=float(max(abs(err[te]))),
                        digest=sha256(p[te].astype('<f8').tobytes()).hexdigest())
                records.append(result)
        print('checked',j.tag(),flush=True)
    assert len(records)==36*6*9
    assert table(out/'transfer.tsv')==[{k:str(v) for k,v in r.items()} for r in manifest]
    save(out/'evaluation.tsv',records)
    save(out/'reference.tsv',scores)
    save(out/'reference_cpu.tsv',costs)
    save(out/'programs.tsv',[dict(sha=k,code=v) for k,v in sorted(programs.items())])
if __name__=='__main__':evaluate(*map(Path,sys.argv[1:]))
