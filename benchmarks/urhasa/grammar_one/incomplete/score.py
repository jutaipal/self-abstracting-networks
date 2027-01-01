"""Score sealed policies only after deployment against the replay channel."""
from math import comb
import json
import numpy as np
from fit import save
from .prepare import Replay
from .plan import OUT
from .acquire import arrays,acquire,language,digest
from .space import requirements


def certificate(labels,target,fixed):
    # A separating subset must meet every disagreement with this world.
    # Propagate bad sets to all subsets. Integrate over every random order.
    idx=np.arange(len(labels))
    bad=np.zeros(len(idx),bool)
    bad[(len(idx)-1)^(idx[labels!=labels[target]]^target)]=True
    sizes=np.zeros_like(idx)
    local=np.zeros_like(idx)
    for j in range(fixed):
        view=bad.reshape(-1,2,1<<j)
        view[:,0]|=view[:,1]
        sizes+=(idx>>j)&1
        local+=labels!=labels[idx^(1<<j)]
    counts=np.bincount(sizes[bad],minlength=fixed+1)
    return dict(hindsight=int(sizes[~bad].min()),random_mean=sum(int(v)/comb(fixed,i)
                    for i,v in enumerate(counts)),lower=int(local.max()),witness=int(local.argmax()))


def score_prior(lab,weights,true,steps):
    idx=np.arange(len(lab))
    output=[]
    for i in range(len(steps)+1):
        prob=np.bincount(lab[idx],weights=weights[idx],minlength=int(lab.max())+1)
        prob/=prob.sum()
        tied=np.abs(prob-prob.max())<1.e-12
        output.append(dict(top=float(tied[true]/tied.sum()),mass=float(prob[true]),
                      brier=float(1+prob@prob-2*prob[true]),bits=float(-np.log2(prob[true]))))
        if i<len(steps):
            j=steps[i]['j']
            idx=idx[((idx>>j)&1)==steps[i]['bit']]
    return output


def run():
    results={}
    common=None
    for group in ('severe','scattered','schedule','control'):
        plans=json.loads((OUT/f'{group}_plans.json').read_text())
        masks=json.loads((OUT/f'{group}_input.json').read_text())
        work={}
        with np.load(OUT/f'{group}_plans.npz') as z:
            for key,r in plans.items():
                if r['status']!='ready':
                    work[key]=dict(status=r['status'])
                    continue
                a=arrays(z,key)
                reports={}
                for mode in ('off','on','greedy'):
                    sensor=Replay()
                    record,picked=acquire(r,a,sensor.read,mode)
                    assert all(masks[key]['visible'][i][j]==-1 for i,j,v,t in sensor.logs)
                    assert len(sensor.logs)==record['count']
                    reports[mode]=dict(**record,observations=sensor.logs)
                assert len({t['selected'] for t in reports.values()})==1
                sent=language(a,picked)
                if common is None:
                    common=sent
                # Open all hidden labels for post-hoc scoring and lower bounds.
                truth=Replay()
                code=sum(truth.read(*r['questions'][j])<<i for i,j in enumerate(r['essential']))
                labels=a['labels']
                assert labels[code]==picked
                for mode,m in [('on',a['mass']),('off',np.ones(len(labels)))]:
                    d=reports[mode]
                    d['prefix']=score_prior(labels,m,picked,d['steps'])
                chk=certificate(labels,code,r['fixed'])
                assert chk['lower']==r['worst']
                work[key]=dict(status='ready',acquisition=reports,bounds=chk,world=code,
                          worst=r['worst'],fixed=r['fixed'],n=len(sent),sha=digest(sent))
        ready=[v for v in work.values() if v['status']=='ready']
        results[group]=work
        print(group,len(ready),'of',len(plans),'fixed/worst',*[np.mean([v[k] for v in ready]) for k in ('fixed','worst')])
        for m in ('off','on','greedy'):
            a=[r['acquisition'][m] for r in ready]
            print(m,'actual',np.mean([u['count'] for u in a]),
                  'prior top/one read',([np.mean([v['prefix'][k]['top'] for v in a]) for k in (0,1)] if m!='greedy' else ''))
        print('bounds',*[np.mean([v['bounds'][k] for v in ready]) for k in ('hindsight','random_mean')])
    # This comparator is never used for inducing or choosing measurements.
    from sharing.learn import OUT as REF
    benchmark=np.asarray(json.loads((REF/'blind.json').read_text())['panels'],dtype=np.int8)
    mark=digest(benchmark)
    for work in results.values():
        for v in work.values():
            if v['status']=='ready':
                v['exact']=v['sha']==mark
    print('Exact',sum(v.get('exact',False) for d in results.values() for v in d.values()))
    save(OUT/'acquisition.json',results)
    save(OUT/'recovered.json',common.tolist())


if __name__=='__main__':
    run()
