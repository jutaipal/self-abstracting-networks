"""Evaluate unknown functions from one input and final integer, with shared setup."""
import json
from itertools import combinations,product
from pathlib import Path
import numpy as np
from san.hasa.red_plenty import ContinuousKantorovichMixResult
from benchmarks.urhasa.compose_one.compare import paired,average
import data
from fit import save
from search import Catalogue,choose,Response
from evaluate import report
from branch.score import evaluate
from .learn import OUT,infer
from .simulator import banks,legal_functions


def code(bits):
    return ''.join(map(str,bits))


def reset_summary(worlds,records):
    # No arm receives the hidden partition. The estimated classes used by
    # refresh() came from scalar observations and were frozen before reset.
    details=[]
    for label in sorted({w['label'] for w in worlds}):
        live=[w for w in worlds if w['label']==label]
        found=records['trials'][live[0]['id']]['found']
        k=len(set(found))
        ok=[]
        for w in live:
            step=records['resets'][w['id']]
            assert step['inferred']==w['bits']
            assert len(step['observations'])==k
            ok.append(code(step['inferred']))
        # Every random k-site design, granting the same learned groups.
        match=[len({found[j] for j in subset}) for subset in combinations(range(len(found)),k)]
        details.append(dict(label=label,group=found,reads=k,states=ok,
                       random_exact=float(np.mean(np.array(match)==k)),
                       random_guesses=float(np.mean([2.**(m-k) for m in match])),
                       discovery=float(np.mean([len(records['trials'][w['id']]['label']) for w in live]))))
    return details


def run_bank(s,abc,fit,records,pools,worlds,mix,arr):
    cat=Catalogue(fit['bank'],3)
    a,b,old,_=infer(cat,fit)
    tests=fit['tests']
    ban=np.unique([t['function'] for t in tests.values()])
    names=sorted(tests)
    used=np.flatnonzero(a)
    required=np.array([-1 if b[j] else names.index(cat.trees[j][0]) for j in used])
    def prior(bits):
        enabled=np.array([*bits,1])[required]
        p=np.bincount(cat.codes[used],weights=a[used]*enabled,minlength=cat.count)
        p[ban]=0
        return p
    open_prior=prior([1]*len(tests))
    chosen=[choose(cat,open_prior,x) for x in pools]
    points=np.stack([p[[0,i]] for p,i in zip(pools,chosen)])
    # Only now use the true executions for verification and scoring.
    by_signature=legal_functions(s,abc,cat.grid)
    labels={cat.lookup[np.asarray(v,dtype=np.int64).tobytes()]:ts for v,ts in by_signature.items()}
    assert not set(old)&set(labels)
    domain=np.union1d(np.flatnonzero(open_prior),list(labels))
    pred=cat.predict(points.reshape(-1,3),domain).reshape(len(pools),2,-1)
    truth=np.array(list(labels))
    actual=data.oracle(abc,[labels[i][0][1] for i in truth],points.reshape(-1,3))
    np.testing.assert_array_equal(pred[:,:,np.searchsorted(domain,truth)].reshape(-1,len(truth)).T,actual)
    key=str(s)+'_'
    arr.update({key+'coordinates':points,key+'columns':domain,key+'truth':truth,
                key+'answers':actual,key+'probes':ban,key+'old':old,
                key+'coefficients':cat.coeff[domain]})
    reset=reset_summary(worlds,records)
    # Exactly the same outcome distribution for partitions producing the
    # same inferred permissions. Evaluate each distinct setting only once.
    states={}
    for serial,bits in enumerate(product((0,1),repeat=len(tests))):
        k=code(bits)
        assert any(k in rec['states'] for rec in reset)
        target=[j for j,ts in labels.items() if j not in ban and
                any(i is None or bits[i] for i,t in ts)]
        ids=np.searchsorted(domain,target)
        assert not set(target)&set(ban)
        perm=np.random.default_rng([s,serial,177]).permutation(len(ids))
        arr[key+k+'_ids']=ids
        arr[key+k+'_perm']=perm
        p=prior(bits)
        full=p[domain]
        fresh=full.copy()
        fresh[np.isin(domain,old)]=0.
        by_mode={}
        for m,mode in enumerate(('random','active')):
            mx=mix[mode]
            trials=[]
            for y in pred[:,m,:]:
                # All three receive exactly the same input and one integer.
                trials.append(dict(setup=evaluate(y,full,ids,mx,perm),
                                   single=evaluate(y,open_prior[domain],ids,mx),
                                   novelty=evaluate(y,fresh,ids,mx)))
            by_mode[mode]=average(trials)
        states[k]=dict(n=len(ids),scores=by_mode,missing=int((full[ids]==0).sum()),
                       extras=int((fresh>0).sum()-np.count_nonzero(fresh[ids])))
    block=[average([states[k]['scores'] for k in r['states']]) for r in reset]
    return dict(seed=s,abc=abc.tolist(),classes=reset,chosen=chosen,states=states,
                mean=average(block),reset_mean=average([{k:r[k] for k in
                ['reads','random_exact','random_guesses','discovery']} for r in reset]))


def main():
    fits=json.loads((OUT/'frozen.json').read_text())['fits']
    records=json.loads((OUT/'discovery.json').read_text())['records']
    model=json.loads((OUT/'policies.json').read_text())['4']
    cal=json.loads(Path('results/calibration.json').read_text())
    mix={k:ContinuousKantorovichMixResult(**v['mix']) for k,v in cal['modes'].items()}
    arr,groups={},{'primary':[],'replica':[]}
    with np.load(OUT/'inputs.npz') as obs:
        for s,abc in banks():
            pools=obs[f'{s}_pools']
            assert len(np.unique(pools.reshape(-1,3),axis=0))==pools.size//3
            r=run_bank(s,abc,fits[str(s)],records[str(s)],pools[1:5],model['worlds'],mix,arr)
            groups['primary' if s<85700 else 'replica'].append(r)
            print(s,sum(v['n'] for v in r['states'].values()),sum(v['missing'] for v in r['states'].values()),
                  sum(v['extras'] for v in r['states'].values()),flush=True)
    summary={}
    for cohort,rows in groups.items():
        effect=paired(np.array([r['mean']['random']['setup']['on']['exact']-
                                 r['mean']['random']['setup']['off']['exact'] for r in rows]))
        stats=average([q['mean'] for q in rows])
        summary[cohort]=dict(scores=stats,primary=effect,reset=average([q['reset_mean'] for q in rows]))
        print(cohort,effect,[(m,[v['setup'][a]['exact'] for a in ('off','on')]) for m,v in stats.items()])
    save(OUT/'summary.json',summary)
    for cohort,rows in groups.items():
        save(OUT/f'{cohort}.json',rows)
        np.savez_compressed(OUT/f'{cohort}.npz',**{k:a for k,a in arr.items()
                           if int(k.split('_')[0]) in {r['seed'] for r in rows}})


if __name__=='__main__':
    main()
