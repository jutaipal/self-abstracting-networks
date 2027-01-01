"""Guarded post-hoc transfer and a parent-specific urH-ASA planning control."""
import json
from pathlib import Path
import numpy as np
from benchmarks.urhasa.compose_one.compare import average,paired
from san.hasa.urhasa import NoisyLanguage,Schema
from san.hasa.red_plenty import ContinuousKantorovichMixResult
import data
from search import Catalogue,Response,choose
from fit import save
from evaluate import tup,report
from .design import design,hypotheses,identify,distribution
from .assay import languages,sensor
from .freeze import OUT,banks
from .stress import stress_banks,necessary
from .score import evaluate


def gate(names):
    # Input 0 denotes a previously seen child arrangement, input 1 a new one.
    # Align Boolean carriers only. No entries for the novel arrangements.
    bits=(0,1)
    return NoisyLanguage.fit([(n,(0,),1) for n in names],
         [('all',(i,),1) for i in bits]+[('old',(i,),1-i) for i in bits],
         left=Schema(bits,{n:1 for n in names}),right=Schema(bits,{'all':1,'old':1}),
         anchors=((0,0),(1,1)))


def policies(cat,free,tied,known,pool):
    # On this budget each disputed tree has one unobserved context, at its root.
    # Ground each abstract measurement in a numerical request before planning.
    requests = {}
    idx = np.flatnonzero((free>0)&(tied==0))
    for key in sorted({cat.trees[i][0] for i in idx}):
        own = np.array([i for i in idx if cat.trees[i][0]==key])
        mask = tied>0
        mask[own]=True
        p = design(cat,free*mask,tied,known,pool)
        if p['status']=='ask':
            requests[key] = (p,own)
    ordered = sorted(requests,key=lambda n:(not requests[n][0]['unaliased'],
                                            -requests[n][0]['margin'],
                                            requests[n][0]['row'],requests[n][0]['index']))
    shared = gate(['global'])
    local = gate(ordered)
    sp = shared.plan(1).experiment
    lp = local.plan(1).experiment
    assert sp.args==lp.args==(1,) and sp.side==lp.side=='left'
    # A single global gate is testable at any site. Under independent gates
    # urH-ASA ties on guaranteed coverage, preferring unique witnesses before margin.
    return shared,sp,local,lp,requests[lp.name]


def run(group):
    stress = group=='stress'
    plans = json.loads((OUT/f'{group}_plans.json').read_text())
    guarded = json.loads((OUT/f'{group}_guard.json').read_text())['worlds']
    cal = json.loads(Path('results/calibration.json').read_text())
    mix={k:ContinuousKantorovichMixResult(**v['mix']) for k,v in cal['modes'].items()}
    worlds,material,blocks = [],{},[]
    for s,abc in stress_banks() if stress else banks(group):
        ref = plans[f'{s}_0'] if stress else plans[str(s)]
        cat = Catalogue(ref['source'],3)
        for w in range(2):
            obs = plans[f'{s}_{w}']['fit'] if stress else ref['worlds'][w]
            pool = data.pools(s,w)[:5]
            expr = list(map(tup,obs['aliases']['final']))
            a,b,known = hypotheses(cat,obs['grammar'],expr)
            mask,_ = necessary(cat,known,obs['grammar'],a)
            a,b = a*mask,b*mask
            sh,sp,loc,lp,(plan,sites) = policies(cat,a,b,known,pool[0])
            refplan = guarded[len(worlds)]['request']
            assert plan['index']==refplan['index'] and plan['input']==refplan['input']
            def to_prior(values):
                p = distribution(cat,values)
                p[plan['function']]=0.
                return p
            base = to_prior(a)
            pos = [choose(cat,base,rows) for rows in pool[1:]]
            actual = np.stack([rows[[0,j]] for rows,j in zip(pool[1:],pos)])
            output = cat.predict(actual.reshape(-1,3)).reshape(4,2,-1)
            key=f'{s}_{w}_'
            material[key+'points']=actual
            truth = languages(cat,s,w)
            choices = {}
            for name,valid in truth.items():
                j = plan['index']
                answer = sensor(abc,cat.trees[j],np.array([plan['input']]),valid[j])[0]
                choice = identify(plan['free'],False,plan['blocked'],answer)
                assert choice in ('free','joint')
                bit = int(choice=='free')
                global_remaining = sh.observe(sp,bit).world_count
                local_remaining = loc.observe(lp,bit).world_count
                # A zero proves non-closure. A one leaves untested gates unknown.
                decision = 'dependent' if not bit else 'unresolved'
                assert np.all(valid[sites]==bit)
                d = choices[name]=dict(answer=answer,selected=choice,global_remaining=global_remaining,
                    local_remaining=local_remaining,local_decision=decision,local_syntax=len(sites))
                if name.startswith('partial'):
                    continue
                local_a=a.copy()
                if not bit:
                    local_a[sites]=0
                # Keep untested parents as possible in candidate selection.
                prior=to_prior(a if bit else b)
                local=to_prior(local_a)
                oracle=to_prior(valid.astype(float))
                fresh=prior.copy()
                fresh[known]=0.
                ids=np.setdiff1d(np.unique(cat.codes[valid&(cat.sizes==3)]),[plan['function'],*known])
                perm=np.random.default_rng([s,w,131,int(name=='joint')]).permutation(len(ids))
                material[key+name+'_ids']=ids
                material[key+name+'_answers']=output[:,:,ids]
                material[key+name+'_perm']=perm
                modes={}
                for m,mode in enumerate(('random','active')):
                    mx=mix[mode]
                    trials = [dict(before=evaluate(y,base,ids,mx),local=evaluate(y,local,ids,mx),
                              after=evaluate(y,prior,ids,mx,perm),novel=evaluate(y,fresh,ids,mx),
                              oracle=report(Response(y,oracle).score(ids,'off'),slice(None)))
                              for y in output[:,m,:]]
                    modes[mode]=average(trials)
                d.update(n=len(ids),scores=modes)
            mean=average([choices[k]['scores'] for k in ('free','joint')])
            worlds.append(dict(s=s,w=w,probe=plan['index'],parent=lp.name,positions=pos,
                               choices=choices,mean=mean))
        blocks.append(average([z['mean'] for z in worlds[-2:]]))
    means=average(blocks)
    effect={m:paired(np.array([v[m]['after']['on']['exact']-v[m]['after']['off']['exact']
                               for v in blocks])) for m in means}
    save(OUT/f'{group}_transfer.json',dict(worlds=worlds,means=means,effect=effect))
    np.savez_compressed(OUT/f'{group}_transfer.npz',**material)
    print(group,[(m,r['after']['off']['exact'],r['after']['on']['exact']) for m,r in means.items()],
          flush=True)


if __name__=='__main__':
    for group in ('primary','replica','stress'):
        run(group)
