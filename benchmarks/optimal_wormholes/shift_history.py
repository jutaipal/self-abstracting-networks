"""Retrospective checks. Previous Beijing panel and tighter budget prefixes."""
from pathlib import Path
from hashlib import sha256
import sys
from load_blocks import jobs
from load_route import choose
from load_forms import Layer1,discover,replay,WORK,sse
from load_test import table
from shift_fit import bound,limits
from shift_evaluate import expanded
from check_entry import save
import numpy as np

def check_history(path,out,previous=Path('load_results')):
    original={(r['job'],r['method']):r for r in table(previous/'evaluation.tsv')
            if r['B']=='128' and r['level']=='abs' and r['method'] in ('joint','exact')}
    rows=[]
    for job in jobs(path,False,[]):
        j=job.early()
        bank=Layer1(j.x,j.part==0)
        tag=j.tag()
        prior=original[tag,'joint']
        path_ids=[int(v) for v in prior['path'].split('/')]
        pool={m:discover(bank,j,m) for m in path_ids}
        elig=j.part==1
        indices=np.flatnonzero(elig)[sum(elig)%8:]
        blocks=np.split(indices,8)
        cap=30000**2*len(blocks[0])
        e=30000**2*int(elig.sum())
        exact=choose(pool,128,e,True).quote
        loss=choose(pool,128,e).quote
        for method,f in [('joint',loss),('exact',exact)]:
            archived=original[tag,method]
            assert archived['word']==('' if f is None else sha256(f.code.encode()).hexdigest())
        cost=sum(WORK[m] for m in path_ids)+1+2*sum(len(v) for v in pool.values())
        def scores(form):
            p=replay(bank,form)
            return [sse(j.y[ix],p[ix]) for ix in blocks]
        # Compare with the actual full-program fallback on the same paid search.
        # If the exact policy has no feasible choice, use the uncut parent.
        selections={'original':loss,'exact':exact}
        if loss is not None and not loss.exact:
            ref=exact if exact is not None else pool[loss.source][0]
            changes=[x-y for x,y in zip(scores(loss),scores(ref),strict=True)]
            safe=bound(scores(loss),4)<=4*cap
            stable=bound(changes,4)<=0
            selections['cap_else_exact']=loss if safe else exact
            selections['both_else_exact']=loss if safe and stable else exact
            selections['worst_else_exact']=loss if max(scores(loss))<=cap else exact
        else:
            for k in ('cap_else_exact','both_else_exact','worst_else_exact'):selections[k]=loss
        # A fallback is the original exact screen decision, without a robust guarantee.
        full=Layer1(job.x,job.part==0)
        for method,f in selections.items():
            record=dict(job=tag,seed=j.seed,shift=j.shift,method=method,feasible=int(f is not None),
                   lossy=0,accepted=0,success=0,passed_test_only=0,work=cost,confirm='',test='')
            if f is not None:
                assert f.run+cost<=128
                p=replay(full,f)
                a,b=job.part==2,job.part==3
                accept=sse(job.y[a],p[a])<=int(a.sum())*30000**2
                passed=sse(job.y[b],p[b])<=int(b.sum())*30000**2
                record.update(lossy=int(not f.exact),accepted=int(accept),success=int(accept and passed),
                  passed_test_only=int(passed),work=cost+f.run,
                  confirm=float(np.mean((job.y[a]-p[a])**2)**.5),test=float(np.mean((job.y[b]-p[b])**2)**.5))
            if method in ('original','exact'):
                old=original[tag,'joint' if method=='original' else 'exact']
                assert record['success']==int(old['success']) and record['accepted']==int(old['accepted'])
            rows.append(record)
    save(out/'history.tsv',rows)
    for seed,rot in ((13007,0),(14009,0),(13007,28)):
        for key in selections:
            subset=[r for r in rows if r['seed']==seed and r['shift']==rot and r['method']==key]
            print(seed,rot,key,'attempts',len(subset),'lossy, confirmed, success, test alone',
                 *[sum(r[k] for r in subset) for k in ('lossy','accepted','success','passed_test_only')])

def tight(out):
    grids=expanded(out)
    scores={(r['job'],int(r['idx'])):r for r in table(out/'all_future.tsv') if r['B']=='256'}
    rows=[]
    for (job,b),g in grids.items():
        if b!=256 or not job.endswith('_0'):continue
        # The archived eligibility checks need the full size of the enumeration.
        assert g[0]['paid']==WORK[63]+1+2*len(g)
        for B in (108,112,120,128):
            n=(B-WORK[63]-1-g[0]['work'])//2
            assert n>=1
            opts=g[:n]
            paid=WORK[63]+1+2*len(opts)
            ids=limits(opts,paid,B,opts[0]['per_block']*1000000,opts[0]['offset'])
            for mode,choice in zip(('mean','robust','paired','worst'),ids[:4],strict=True):
                score=scores[job,choice-1] if choice else None
                run=opts[choice-1]['work'] if choice else 0
                assert paid+run<=B
                rows.append(dict(job=job,B=B,n=len(opts),method=mode,idx=choice-1,paid=paid,execute=run,
                  passed=int(bool(score) and int(score['test_sse'])<=int(score['n'])*1000000)))
    save(out/'tight.tsv',rows)
    for B in (108,112,120,128):
        s=[r for r in rows if r['B']==B and r['method']=='robust']
        print('Prefix',B,'quotes',sum(r['n'] for r in s),'emitted',sum(r['idx']>=0 for r in s),
              'removed',sum(r['idx']>0 for r in s),'met cap',sum(r['passed'] for r in s))

if __name__=='__main__':
    path,out=map(Path,sys.argv[1:])
    tight(out)
    check_history(path,out)
